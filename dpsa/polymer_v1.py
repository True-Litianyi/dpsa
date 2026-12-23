"""
DPSA-Polymer-v1: Pure-Geometry 3-Species Basis + Molecular Graph GNN +
Dead-Zone-Free Matrix-Free O(G^3 m r) Bipartite-Channel Metzler Semigroup.

Key architectural principles:
  1. Pure Geometry Separation:
       phi(x) and psi(y) observe ONLY local 3D physical fields (zero static
       recipe/topology labels), preventing static-label NCE shortcut islands.
  2. Permutation-Invariant Molecular Graph GNN (E_chem):
       Encodes arbitrary polymer bond graphs (AB, ABA, ABC, stars, combs, blends)
       plus 3x3 DPD interaction matrices and feeds them exclusively into Q.
  3. Matrix-Free O(G^3 m r) Bipartite-Channel Metzler Operator:
       Q_off(i -> j) = g_i * B_ij + sum_{k=1}^r lambda_ik * W_kj  (i != j),
       where W_k = softmax(V_k) in Delta^{m-1} (sum_j W_kj == 1) and
       lambda_ik = exp(3.5*tanh(U_ik/3.5) - 1.0) / r > 0.
       Never materializes per-cell (m x m) matrices, eliminates quadratic
       softplus dead zones, and preserves exact simplex mass to ~1e-6 in float32.
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint


def build_3sp_cell_tensor(phi_AB_np, sb_np, bs_np, f_sp):
    """Build (T, G, G, G, 18) centered 3-species density + covalent bond tensor."""
    T, G2, _, _, _ = phi_AB_np.shape
    G = G2 // 2
    dA = (phi_AB_np[..., 0].astype(np.float32) - float(f_sp[0])).reshape(
        T, G, 2, G, 2, G, 2
    ).transpose(0, 1, 3, 5, 2, 4, 6).reshape(T, G, G, G, 8)
    dB = (phi_AB_np[..., 1].astype(np.float32) - float(f_sp[1])).reshape(
        T, G, 2, G, 2, G, 2
    ).transpose(0, 1, 3, 5, 2, 4, 6).reshape(T, G, G, G, 8)
    sb = sb_np.astype(np.float32)[..., None]
    bs = bs_np.astype(np.float32)[..., None]
    return np.concatenate([dA, dB, sb, bs], axis=-1)


def compute_3sp_raw_obs(cells):
    """Compute universal 3-species physical observables for zero-training dual readout."""
    dA = cells[..., 0:8]
    dB = cells[..., 8:16]
    dC = -(dA + dB)
    tot_var = (dA * dA + dB * dB + dC * dC).mean(dim=-1)

    def grad3(f8):
        p = f8.reshape(*cells.shape[:-1], 2, 2, 2)
        gx = (p[..., 1:, :, :] - p[..., :1, :, :]).abs().mean(dim=(-3, -2, -1))
        gy = (p[..., :, 1:, :] - p[..., :, :1, :]).abs().mean(dim=(-3, -2, -1))
        gz = (p[..., :, :, 1:] - p[..., :, :, :1]).abs().mean(dim=(-3, -2, -1))
        return (gx + gy + gz) / 3.0

    iface = 0.5 * (grad3(dA) + grad3(dB) + grad3(dC))
    skewA = (dA ** 3).mean(dim=-1)
    return {
        "TotalVarPhi": tot_var,
        "InterfaceGrad": iface,
        "SkewA <dA^3>": skewA,
        "MD BondStretch <r^2>": cells[..., 17],
    }


def norm_seg_denom(f_sp):
    """Exact pure-demixed theoretical variance ceiling 1 - sum_s f_s^2."""
    f = np.asarray(f_sp, dtype=np.float64)
    return float(max(1e-4, 1.0 - np.sum(f * f)))


def pack_graph_tensors(poly_types_np, poly_edges_np, max_v=28):
    """Pack an arbitrary polymer bond graph into padded (node_feat, adj_norm, mask)."""
    V = len(poly_types_np)
    A = np.zeros((max_v, max_v), dtype=np.float32)
    for u, v in poly_edges_np:
        if u < max_v and v < max_v:
            A[u, v] = 1.0
            A[v, u] = 1.0
    deg = A.sum(axis=-1)
    A_hat = A.copy()
    for i in range(V):
        A_hat[i, i] = 1.0
    d_inv_sqrt = np.where(A_hat.sum(-1) > 0, 1.0 / np.sqrt(np.maximum(A_hat.sum(-1), 1e-6)), 0.0)
    adj_norm = (d_inv_sqrt[:, None] * A_hat) * d_inv_sqrt[None, :]

    nf = np.zeros((max_v, 8), dtype=np.float32)
    n_edges = len(poly_edges_np)
    has_cycle = 1.0 if n_edges >= V else 0.0
    for i in range(V):
        sp = int(poly_types_np[i])
        nf[i, sp] = 1.0
        nf[i, 3] = deg[i] / 4.0
        nf[i, 4] = 1.0 if deg[i] == 1 else 0.0
        nf[i, 5] = 1.0 if deg[i] >= 3 else 0.0
        nf[i, 6] = has_cycle
        nf[i, 7] = 1.0 / max(1.0, float(V))
    mask = np.zeros(max_v, dtype=np.float32)
    mask[:V] = 1.0
    return nf, adj_norm, mask


def pack_global_chem(f_sp, alpha_3x3, mol_frac, add_type, add_len, N_poly):
    """Pack 14D mixture + 3x3 DPD interaction & Flory chi*N physics vector."""
    a_ab, a_bc, a_ac = float(alpha_3x3[0, 1]), float(alpha_3x3[1, 2]), float(alpha_3x3[0, 2])
    c_ab = 0.306 * (a_ab - 25.0) * N_poly
    c_bc = 0.306 * (a_bc - 25.0) * N_poly
    c_ac = 0.306 * (a_ac - 25.0) * N_poly
    add_oh = [1.0 if add_type == 0 else 0.0, 1.0 if add_type == 1 else 0.0, 1.0 if add_type == 2 else 0.0]
    inv_al = (1.0 / max(1.0, float(add_len))) if add_type >= 0 else 0.0
    return np.array([
        float(f_sp[0]), float(f_sp[1]), float(f_sp[2]),
        (a_ab - 50.0) / 20.0, (a_bc - 50.0) / 20.0, (a_ac - 50.0) / 20.0,
        (c_ab - 90.0) / 80.0, (c_bc - 90.0) / 80.0, (c_ac - 90.0) / 80.0,
        float(mol_frac), add_oh[0], add_oh[1], add_oh[2], inv_al,
    ], dtype=np.float32)


class PolymerGraphEncoder(nn.Module):
    """Permutation-invariant 3-layer GNN encoding arbitrary polymer molecular graphs + DPD physics."""

    def __init__(self, node_dim=8, gchem_dim=14, gnn_dim=48, out_dim=48):
        super().__init__()
        self.node_in = nn.Linear(node_dim, gnn_dim)
        self.mp1 = nn.Linear(gnn_dim * 2, gnn_dim)
        self.mp2 = nn.Linear(gnn_dim * 2, gnn_dim)
        self.mp3 = nn.Linear(gnn_dim * 2, gnn_dim)
        self.out_mlp = nn.Sequential(
            nn.Linear(gnn_dim * 2 + gchem_dim, out_dim * 2), nn.SiLU(),
            nn.Linear(out_dim * 2, out_dim), nn.SiLU(),
        )

    def forward(self, nf, adj, mask, gchem):
        h = F.silu(self.node_in(nf))
        m_exp = mask.unsqueeze(-1)
        for mp in (self.mp1, self.mp2, self.mp3):
            agg = torch.bmm(adj, h)
            h = (h + F.silu(mp(torch.cat([h, agg], dim=-1)))) * m_exp
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        h_mean = h.sum(dim=1) / denom
        h_max = (h - (1.0 - m_exp) * 1e4).max(dim=1).values
        return self.out_mlp(torch.cat([h_mean, h_max, gchem], dim=-1))


class DPSAPolymerV1(nn.Module):
    """
    Universal 3-species, multi-topology, two-scale Coupled-Simplex Master Equation
    with matrix-free O(G^3 m r) bipartite-channel Metzler generator.
    """

    def __init__(self, in_dim=18, ctrl_dim=48, m=128, rank=32, hidden=192, node_dim=8, gchem_dim=14):
        super().__init__()
        self.m = m
        self.rank = rank
        self.gnn = PolymerGraphEncoder(node_dim=node_dim, gchem_dim=gchem_dim, out_dim=ctrl_dim)
        self.phi_net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, m),
        )
        self.psi_net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, m),
        )
        self.q_trunk = nn.Sequential(
            nn.Linear(ctrl_dim + 5 * m, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
        )
        self.q_u = nn.Linear(hidden, m * rank)
        self.q_v = nn.Linear(hidden, m * rank)
        self.q_gate = nn.Linear(hidden, m)
        self.q_bias = nn.Parameter(torch.full((m, m), -2.5))
        nn.init.normal_(self.q_u.weight, std=0.02)
        nn.init.zeros_(self.q_u.bias)
        nn.init.normal_(self.q_v.weight, std=0.02)
        nn.init.zeros_(self.q_v.bias)
        nn.init.normal_(self.q_gate.weight, std=0.02)
        nn.init.zeros_(self.q_gate.bias)
        self.register_buffer("eye_mask", 1.0 - torch.eye(m))
        self.register_buffer("psi_mean", torch.ones(1, m))
        self._last_mean_exit = 0.0

    def encode_phi(self, x):
        return F.softmax(self.phi_net(x).float(), dim=-1)

    def encode_psi_raw(self, y):
        return F.softplus(self.psi_net(y).float()) + 1e-4

    def encode_psi(self, y, batch_mean=False):
        raw = self.encode_psi_raw(y)
        if batch_mean:
            return raw / (raw.mean(dim=(0, 1, 2, 3), keepdim=True) + 1e-8)
        return raw / (self.psi_mean.view(1, 1, 1, 1, self.m) + 1e-8)

    def coupled_substep(self, p, u_chem, dt_sub):
        B, G, _, _, m = p.shape
        px_p, px_m = torch.roll(p, -1, 1), torch.roll(p, 1, 1)
        py_p, py_m = torch.roll(p, -1, 2), torch.roll(p, 1, 2)
        pz_p, pz_m = torch.roll(p, -1, 3), torch.roll(p, 1, 3)

        mean6 = (px_p + px_m + py_p + py_m + pz_p + pz_m) / 6.0
        ax_diff = ((px_p - px_m).abs() + (py_p - py_m).abs() + (pz_p - pz_m).abs()) / 3.0
        ax_aniso = (
            (0.5 * (px_p + px_m) - mean6).abs()
            + (0.5 * (py_p + py_m) - mean6).abs()
            + (0.5 * (pz_p + pz_m) - mean6).abs()
        ) / 3.0

        pc = p.view(B, G // 2, 2, G // 2, 2, G // 2, 2, m).mean(dim=(2, 4, 6))
        c_mean6 = (
            torch.roll(pc, -1, 1) + torch.roll(pc, 1, 1)
            + torch.roll(pc, -1, 2) + torch.roll(pc, 1, 2)
            + torch.roll(pc, -1, 3) + torch.roll(pc, 1, 3)
        ) / 6.0
        coarse_up = c_mean6.repeat_interleave(2, 1).repeat_interleave(2, 2).repeat_interleave(2, 3)

        u_exp = u_chem.view(B, 1, 1, 1, -1).expand(B, G, G, G, -1)
        h = self.q_trunk(torch.cat([u_exp, p, mean6, ax_diff, ax_aniso, coarse_up], dim=-1))
        U_raw = self.q_u(h).view(B, G, G, G, m, self.rank)
        V_raw = self.q_v(h).view(B, G, G, G, m, self.rank)
        gate_raw = self.q_gate(h)

        with torch.amp.autocast("cuda", enabled=False):
            p32 = p.float()
            log_lam = 3.5 * torch.tanh(U_raw.float() / 3.5) - 1.0
            lam = torch.exp(log_lam) / float(self.rank)
            W = F.softmax(V_raw.float(), dim=-2)
            gate = 0.05 + 0.95 * torch.sigmoid(gate_raw.float())

            B_off = (F.softplus(self.q_bias.float()) / float(m)) * self.eye_mask
            b_exit = B_off.sum(dim=-1)

            diag_lw = (lam * W).sum(dim=-1)
            exit_lr = lam.sum(dim=-1) - diag_lw
            exit_rate = (gate * b_exit + exit_lr).clamp(min=0.0)
            self._last_mean_exit = float(exit_rate.detach().mean().item())

            dt_v = dt_sub.float().view(B, 1, 1, 1, 1)
            dt_exit = dt_v * exit_rate
            scale = (0.95 * torch.tanh(dt_exit / 0.95)) / (dt_exit + 1e-8)
            p_eff = p32 * (dt_v * scale)

            inflow_base = torch.matmul(p_eff * gate, B_off)
            c_flux = torch.einsum("bxyzi,bxyzir->bxyzr", p_eff, lam)
            inflow_lr = torch.einsum("bxyzr,bxyzjr->bxyzj", c_flux, W) - p_eff * diag_lw
            outflow = p_eff * exit_rate
            return (p32 + inflow_base + inflow_lr - outflow).clamp(min=1e-9)

    def evolve(self, x, nf, adj, mask, gchem, tau):
        p = self.encode_phi(x)
        u_chem = self.gnn(nf, adj, mask, gchem)
        max_tau = float(tau.max().item())
        if max_tau <= 1e-9:
            return p
        n_steps = max(4, int(math.ceil(max_tau / 0.35)))
        dt_sub = tau / float(n_steps)
        for _ in range(n_steps):
            if self.training and torch.is_grad_enabled() and self.m >= 192:
                p = grad_checkpoint(self.coupled_substep, p, u_chem, dt_sub, use_reentrant=False)
            else:
                p = self.coupled_substep(p, u_chem, dt_sub)
        return p

    def loss_batch(self, x, y, nf, adj, mask, gchem, tau, n_subcells=32):
        B, G, _, _, _ = x.shape
        ev = self.evolve(x, nf, adj, mask, gchem, tau).reshape(B, G ** 3, self.m)
        psi = self.encode_psi(y, batch_mean=True).reshape(B, G ** 3, self.m)
        idx = torch.randperm(G ** 3, device=x.device)[:n_subcells]
        ev_f = ev[:, idx, :].reshape(B * n_subcells, self.m)
        psi_f = psi[:, idx, :].reshape(B * n_subcells, self.m)
        M_tot = B * n_subcells
        with torch.amp.autocast("cuda", enabled=False):
            Kmat = (ev_f.float() @ psi_f.float().T).clamp(min=1e-8)
            logits = torch.log(Kmat) - math.log(float(M_tot - 1))
            pos_loss = F.softplus(-torch.diag(logits)).mean()
            neg_mask = ~torch.eye(M_tot, dtype=torch.bool, device=x.device)
            neg_loss = F.softplus(logits[neg_mask]).sum() / float(M_tot)
            return pos_loss + neg_loss

    @torch.no_grad()
    def propagate_protocol(self, x0, nf_1, adj_1, mask_1, stages_gchem, stages_steps,
                           record_every_steps=500, sub_per_snap=2):
        B = x0.shape[0]
        p = self.encode_phi(x0)
        traj = [p]
        nf_b = torch.from_numpy(nf_1).unsqueeze(0).expand(B, -1, -1).to(x0.device)
        adj_b = torch.from_numpy(adj_1).unsqueeze(0).expand(B, -1, -1).to(x0.device)
        msk_b = torch.from_numpy(mask_1).unsqueeze(0).expand(B, -1).to(x0.device)
        for gc_np, n_st in zip(stages_gchem, stages_steps):
            gc_b = torch.from_numpy(gc_np).unsqueeze(0).expand(B, -1).to(x0.device)
            u_chem = self.gnn(nf_b, adj_b, msk_b, gc_b)
            n_snaps = int(round(n_st / record_every_steps))
            dt_sub = torch.full(
                (B, 1), (record_every_steps / 5000.0) / float(sub_per_snap),
                dtype=torch.float32, device=x0.device,
            )
            for _ in range(n_snaps):
                for _ in range(sub_per_snap):
                    p = self.coupled_substep(p, u_chem, dt_sub)
                traj.append(p)
        return traj

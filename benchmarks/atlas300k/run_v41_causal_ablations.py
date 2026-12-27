#!/usr/bin/env python3
"""
DPSA v4.1.0 Strictly Controlled Causal Architecture Ablation & Empirical CK / Calibration Suite.

Answers the core scientific attribution question:
  "How much of DPSA v4.0's performance gain comes specifically from:
    (a) the continuous-time Markov semigroup (vs. Direct Time-Conditioned MLP or Latent Neural ODE),
    (b) the Metzler positivity/conservation constraint (vs. unconstrained linear propagator),
    (c) spectral ANM/GNM & crystal physical descriptors,
    (d) frozen ESM-2 (150M) embeddings, and
    (e) multi-temperature mdCATH-514 joint pretraining?"

All from-scratch variants are trained under STRICTLY IDENTICAL data (1,112 ATLAS train / 39 val / 82 unseen test),
identical k=32 multi-scale graph, identical 9-layer dim=384 geometric transformer encoder, identical optimizer,
learning-rate schedule, random seed (42), and 18-epoch budget.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

DATA_ROOT = os.environ.get("DPSA_DATA_ROOT", "./data")
for _p in (
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    os.path.dirname(os.path.abspath(__file__)),
    os.path.join(DATA_ROOT, "dpsa_lab"),
    os.path.join(DATA_ROOT, "dpsa_v40"),
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from train_v40_dpsa_atlas_large import (
    K_ANM,
    K_LOCAL,
    KIN_TIMES_NS,
    GraphDPSAAtlasSemigroupLarge,
    item_to_gpu,
    load_atlas_proteins,
)

torch.set_float32_matmul_precision("high")


class AblatedSemigroupModel(GraphDPSAAtlasSemigroupLarge):
    """
    Drop-in controlled ablation wrapper around GraphDPSAAtlasSemigroupLarge.
    Preserves the exact 9-layer k=32 geometric transformer encoder and all readout heads,
    swapping ONLY the targeted causal component specified by `variant`.
    """

    def __init__(self, variant: str, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.variant = variant
        dim = kwargs.get("dim", 384)
        m_loc = kwargs.get("m_loc", 16)

        if variant == "no_semigroup_direct_mlp":
            # Direct time-conditioned MLP predicting p(t) independently at each t (NO semigroup rollout!)
            self.direct_time_mlp = nn.Sequential(
                nn.Linear(dim + 3 + 4, dim),
                nn.LayerNorm(dim),
                nn.SiLU(),
                nn.Linear(dim, dim),
                nn.LayerNorm(dim),
                nn.SiLU(),
                nn.Linear(dim, m_loc),
            )
        elif variant == "no_metzler_unconstrained":
            # Unconstrained linear transition operator (no Metzler non-negativity / row-sum=0 guarantee!)
            self.unconstrained_W = nn.Sequential(
                nn.Linear(dim + 2 * m_loc + 3, dim),
                nn.LayerNorm(dim),
                nn.SiLU(),
                nn.Linear(dim, m_loc * m_loc),
            )
            nn.init.normal_(self.unconstrained_W[-1].weight, std=0.01)
            nn.init.zeros_(self.unconstrained_W[-1].bias)
        elif variant == "matched_neural_ode":
            # Continuous-time unconstrained Latent Neural ODE (RK2 midpoint integration on R^{m_loc})
            self.ode_init = nn.Linear(dim + 3, m_loc)
            self.ode_func = nn.Sequential(
                nn.Linear(dim + 2 * m_loc + 3, dim),
                nn.LayerNorm(dim),
                nn.SiLU(),
                nn.Linear(dim, m_loc),
            )
            nn.init.normal_(self.ode_func[-1].weight, std=0.01)
            nn.init.zeros_(self.ode_func[-1].bias)
            self.ode_readout = nn.Linear(m_loc, m_loc)
        elif variant == "no_physics_priors":
            # Replace 24 physical ANM modes with 24 additional learned GNN modes (total 48 learned modes, matched capacity)
            self.extra_gnn_mode_head = nn.Sequential(
                nn.Linear(dim + m_loc, dim),
                nn.SiLU(),
                nn.Linear(dim, self.k_anm * 3),
            )

        self.last_neg_prob_frac = 0.0
        self.last_max_mass_err = 0.0

    def encode_graph(self, node_phys, esm_tok, R0, t0, nbr_idx, c_env, use_ckpt: bool = False):
        if self.variant == "no_physics_priors":
            # Keep only 20D amino-acid one-hot + 4D backbone (phi, psi); zero out 16D GNM/ANM/SASA/contact physics!
            np_clean = node_phys.clone()
            np_clean[:, 24:] = 0.0
            node_phys = np_clean
        elif self.variant == "no_esm2_physics_only":
            # Zero out frozen ESM-2 (150M) embeddings completely (0 frozen parameters used!)
            esm_tok = torch.zeros_like(esm_tok)
        return super().encode_graph(node_phys, esm_tok, R0, t0, nbr_idx, c_env, use_ckpt=use_ckpt)

    def rollout_kinetics(self, h_res, nbr_idx, c_env, times_ns=KIN_TIMES_NS):
        L = h_res.shape[0]
        m = self.m
        if self.variant == "no_semigroup_direct_mlp":
            ce = c_env.unsqueeze(0).expand(L, -1)
            traj = [self.encode_disp(torch.zeros(L, device=h_res.device, dtype=h_res.dtype))]
            for t_ns in times_ns[1:]:
                tn = float(t_ns) / 100.0
                tf = torch.tensor([tn, math.log1p(float(t_ns)) / 5.0, math.sin(math.pi * tn), math.cos(math.pi * tn)],
                                  device=h_res.device, dtype=h_res.dtype).unsqueeze(0).expand(L, -1)
                logits = self.direct_time_mlp(torch.cat([h_res, ce, tf], dim=-1))
                traj.append(F.softmax(logits, dim=-1))
            self.last_neg_prob_frac = 0.0
            self.last_max_mass_err = 0.0
            return torch.stack(traj, dim=0)

        if self.variant == "no_metzler_unconstrained":
            # Unconstrained linear operator (no Metzler positivity or zero-row-sum projection!)
            p = self.encode_disp(torch.zeros(L, device=h_res.device, dtype=h_res.dtype))
            traj = [p]
            ce = c_env.unsqueeze(0).expand(L, -1)
            neg_cnt, tot_cnt, max_merr = 0, 0, 0.0
            for i in range(len(times_ns) - 1):
                dt_tot = float(times_ns[i + 1] - times_ns[i]) / 20.0
                n_sub = max(1, int(math.ceil(dt_tot / 0.5)))
                dt = dt_tot / float(n_sub)
                for _ in range(n_sub):
                    p_nbr = p[nbr_idx[:, :K_LOCAL]].mean(dim=1)
                    W = 0.25 * torch.tanh(self.unconstrained_W(torch.cat([h_res, p, p_nbr, ce], dim=-1)).view(L, m, m))
                    p = (p + dt * torch.einsum("li,lij->lj", p, W)).clamp(-5.0, 5.0)
                    neg_cnt += int((p < -1e-6).sum().item())
                    tot_cnt += int(p.numel())
                    max_merr = max(max_merr, float((p.sum(dim=-1) - 1.0).abs().max().item()))
                traj.append(p)
            self.last_neg_prob_frac = neg_cnt / max(tot_cnt, 1)
            self.last_max_mass_err = max_merr
            return torch.stack(traj, dim=0)

        if self.variant == "matched_neural_ode":
            ce = c_env.unsqueeze(0).expand(L, -1)
            z = self.ode_init(torch.cat([h_res, ce], dim=-1))
            traj = [self.encode_disp(torch.zeros(L, device=h_res.device, dtype=h_res.dtype))]
            for i in range(len(times_ns) - 1):
                dt_tot = float(times_ns[i + 1] - times_ns[i]) / 20.0
                n_sub = max(1, int(math.ceil(dt_tot / 0.5)))
                dt = dt_tot / float(n_sub)
                for _ in range(n_sub):
                    z_nb = z[nbr_idx[:, :K_LOCAL]].mean(dim=1)
                    k1 = torch.tanh(self.ode_func(torch.cat([h_res, z, z_nb, ce], dim=-1)))
                    zm = z + 0.5 * dt * k1
                    zm_nb = zm[nbr_idx[:, :K_LOCAL]].mean(dim=1)
                    k2 = torch.tanh(self.ode_func(torch.cat([h_res, zm, zm_nb, ce], dim=-1)))
                    z = (z + dt * k2).clamp(-8.0, 8.0)
                traj.append(F.softmax(self.ode_readout(z), dim=-1))
            self.last_neg_prob_frac = 0.0
            self.last_max_mass_err = 0.0
            return torch.stack(traj, dim=0)

        p_tr = super().rollout_kinetics(h_res, nbr_idx, c_env, times_ns)
        self.last_neg_prob_frac = float((p_tr < -1e-7).float().mean().item())
        self.last_max_mass_err = float((p_tr.sum(dim=-1) - 1.0).abs().max().item())
        return p_tr

    def predict_ensemble_moments(self, h_res, p_eq, R0, t0, anm_vecs, anm_vals, c_env):
        if self.variant != "no_physics_priors":
            return super().predict_ensemble_moments(h_res, p_eq, R0, t0, anm_vecs, anm_vals, c_env)
        # Purely learned 48 GNN modes with ZERO ANM eigenvector/eigenvalue physical prior!
        L = h_res.shape[0]
        hp = torch.cat([h_res, p_eq], dim=-1)
        dmu_loc = 4.0 * torch.tanh(self.mean_shift_head(hp).float() / 4.0)
        dmu = torch.einsum("lij,lj->li", R0.float(), dmu_loc)
        dmu = dmu - dmu.mean(dim=0, keepdim=True)
        mu_ca = t0.float() + dmu

        u_loc1 = 3.5 * torch.tanh(self.extra_gnn_mode_head(hp).float() / 3.5).view(L, self.k_anm, 3)
        u_loc2 = 3.5 * torch.tanh(self.gnn_mode_head(hp).float() / 3.5).view(L, self.k_gnn, 3)
        B_modes = torch.einsum("lij,lkj->lik", R0.float(), torch.cat([u_loc1, u_loc2], dim=1))
        B_modes = B_modes - B_modes.mean(dim=0, keepdim=True)

        loc_std = F.softplus(self.loc_std_head(hp).float() - 0.5) + 0.05
        pred_rmsf = torch.sqrt(((B_modes ** 2).sum(dim=(1, 2)) + (loc_std ** 2).sum(dim=1)).clamp(min=1e-6))
        h_bridge = self.bridge_proj(h_res)
        return mu_ca, B_modes, loc_std, pred_rmsf, h_bridge


def compute_loss_ablation(
    model: AblatedSemigroupModel,
    g: Dict[str, torch.Tensor],
    gt_pw: float,
    w_1d_A: torch.Tensor,
    D_1d: torch.Tensor,
    pw_hist: List[Tuple[float, float]],
):
    L = g["t0"].shape[0]
    use_ckpt = L > 280
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_r = model.encode_graph(g["node_phys"], g["esm"], g["R0"], g["t0"], g["nbr_idx"], g["c_env"], use_ckpt=use_ckpt)
    with torch.amp.autocast("cuda", enabled=False):
        h_rf = h_r.float()
        p_tr = model.rollout_kinetics(h_rf, g["nbr_idx"], g["c_env"].float(), KIN_TIMES_NS)
        p_eq = p_tr[2:].mean(0)
        mu_ca, B_modes, loc_std, pred_rmsf, _ = model.predict_ensemble_moments(
            h_rf, p_eq, g["R0"].float(), g["t0"].float(), g["anm_vecs"].float(), g["anm_vals"].float(), g["c_env"].float()
        )

    p_tr_f = p_tr.float()
    y_kin = g["kin_disp_mean"][1:]
    p_k = p_tr_f[1:]
    pred_k_mean = (p_k * w_1d_A.view(1, 1, -1)).sum(-1)
    l_kin_h = F.smooth_l1_loss(pred_k_mean, y_kin, beta=0.5)
    # Use proper CRPS for simplex models; pure expectation Huber + L2 mass regularizer for unconstrained linear propagator
    if model.variant == "no_metzler_unconstrained":
        l_kin = l_kin_h + 0.2 * ((p_k.sum(dim=-1) - 1.0) ** 2).mean()
    else:
        t1_c = (p_k * torch.abs(w_1d_A.view(1, 1, -1) - y_kin.unsqueeze(-1))).sum(-1)
        t2_c = 0.5 * torch.einsum("tli,ij,tlj->tl", p_k, D_1d, p_k)
        l_kin = l_kin_h + 0.6 * (t1_c - t2_c).mean()

    gt_mu = g["eq_ca_mean"]
    l_mu_coord = F.smooth_l1_loss(mu_ca, gt_mu, beta=0.5)
    d_mu_nb = torch.sqrt(((mu_ca[g["nbr_idx"]] - mu_ca.unsqueeze(1)) ** 2).sum(-1) + 1e-4)
    d_gt_nb = torch.sqrt(((gt_mu[g["nbr_idx"]] - gt_mu.unsqueeze(1)) ** 2).sum(-1) + 1e-4)
    l_mu = 1.8 * l_mu_coord + 0.9 * F.smooth_l1_loss(d_mu_nb, d_gt_nb, beta=0.5)

    gt_rmsf = g["ref_rmsf"]
    l_rmsf_h = F.smooth_l1_loss(pred_rmsf, gt_rmsf, beta=0.35)
    l_rmsf_log = F.smooth_l1_loss(torch.log1p(pred_rmsf), torch.log1p(gt_rmsf), beta=0.15)
    pm = pred_rmsf - pred_rmsf.mean()
    gm = gt_rmsf - gt_rmsf.mean()
    corr_r = (pm * gm).sum() / (torch.sqrt((pm * pm).sum() + 1e-6) * torch.sqrt((gm * gm).sum() + 1e-6))
    pred_pw = torch.sqrt(2.0 * (pred_rmsf ** 2).mean() + 1e-6)
    gt_pw_t = torch.tensor(gt_pw, device=pred_rmsf.device, dtype=pred_rmsf.dtype)
    l_pw = (
        1.4 * F.smooth_l1_loss(pred_pw, gt_pw_t, beta=0.25)
        + 1.2 * F.smooth_l1_loss(torch.log1p(pred_pw), torch.log1p(gt_pw_t), beta=0.12)
        + 0.8 * F.smooth_l1_loss(pred_rmsf.mean(), gt_rmsf.mean(), beta=0.20)
    )
    if len(pw_hist) >= 6:
        hp = torch.tensor([x[0] for x in pw_hist], device=pred_pw.device, dtype=pred_pw.dtype)
        hg = torch.tensor([x[1] for x in pw_hist], device=pred_pw.device, dtype=pred_pw.dtype)
        l_pw = l_pw + 1.2 * F.smooth_l1_loss(pred_pw - hp, gt_pw_t - hg, beta=0.30).mean()
    l_rmsf = 1.4 * l_rmsf_h + 1.0 * l_rmsf_log + 0.85 * (1.0 - corr_r) + l_pw

    U_md = g["md_pc_vecs"]
    lam_md = g["md_pc_vals"]
    M = torch.einsum("lik,lij->kj", U_md, B_modes)
    proj_var = (M ** 2).sum(dim=-1)
    l_pc_eval = F.smooth_l1_loss(torch.log1p(proj_var), torch.log1p(lam_md), beta=0.25)
    BtB = torch.einsum("lij,lik->jk", B_modes, B_modes)
    tr_norm = (lam_md.sum().clamp(min=2.0)) ** 2
    frob2 = ((BtB ** 2).sum() + (lam_md ** 2).sum() - 2.0 * (lam_md * proj_var).sum()).clamp(min=0.0) / tr_norm
    frob_norm = torch.sqrt(frob2 + 1e-4)
    w4 = torch.tensor([0.45, 0.25, 0.18, 0.12], device=M.device)
    top4_cap = (w4 * (proj_var[:4] / (lam_md[:4] + 0.5)).clamp(max=1.5)).sum()
    l_pc = 0.85 * l_pc_eval + 1.0 * frob_norm + 0.35 * F.relu(0.95 - top4_cap)

    total = 0.55 * l_kin + l_mu + l_rmsf + l_pc
    return total, {"tot": float(total.item()), "pred_pw": float(pred_pw.detach().item())}


@torch.no_grad()
def evaluate_full_suite(model: AblatedSemigroupModel, items: List[Dict[str, Any]], device: torch.device, w_1d_A: torch.Tensor):
    model.eval()
    t0 = time.perf_counter()
    rmsf_rs, mu_rmsds, pc3_caps = [], [], []
    kin5_rs, kin50_rs, kin100_rs, kin100_maes = [], [], [], []
    pw_pr, pw_gt = [], []
    all_pr_rmsf, all_gt_rmsf = [], []
    neg_fracs, mass_errs = [], []
    # Also test kinetic extrapolation at 200 ns (2x beyond training horizon!) for physical boundedness/stability
    extrap200_max = []
    per_prot = []
    times_extrap = np.array([0.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 100.0, 150.0, 200.0], dtype=np.float32)

    for it in items:
        g = item_to_gpu(it, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_r = model.encode_graph(g["node_phys"], g["esm"], g["R0"], g["t0"], g["nbr_idx"], g["c_env"])
        with torch.amp.autocast("cuda", enabled=False):
            h_rf = h_r.float()
            p_tr_ext = model.rollout_kinetics(h_rf, g["nbr_idx"], g["c_env"].float(), times_extrap)
            p_tr = p_tr_ext[:11]
            p_eq = p_tr[2:].mean(0)
            mu_ca, B_modes, _, pred_rmsf, _ = model.predict_ensemble_moments(
                h_rf, p_eq, g["R0"].float(), g["t0"].float(), g["anm_vecs"].float(), g["anm_vals"].float(), g["c_env"].float()
            )
        neg_fracs.append(model.last_neg_prob_frac)
        mass_errs.append(model.last_max_mass_err)
        pr_200 = (p_tr_ext[-1].float() * w_1d_A.unsqueeze(0)).sum(-1).cpu().numpy()
        extrap200_max.append(float(np.max(np.abs(np.nan_to_num(pr_200, nan=999.0, posinf=999.0)))))

        pr = np.nan_to_num(pred_rmsf.cpu().numpy(), nan=0.0, posinf=20.0, neginf=0.0)
        gt = it["ref_rmsf"]
        all_pr_rmsf.append(pr); all_gt_rmsf.append(gt)
        r_rmsf = float(pearsonr(pr, gt)[0]) if np.std(pr) > 1e-6 else 0.0
        rmsf_rs.append(r_rmsf)
        mu_e = float(torch.sqrt(((mu_ca - g["eq_ca_mean"]) ** 2).sum(-1).mean()).item())
        mu_rmsds.append(mu_e)
        M = torch.einsum("lik,lij->kj", g["md_pc_vecs"], B_modes)
        pv = (M ** 2).sum(-1)
        pc3 = float((pv[:3].sum() / g["md_pc_vals"][:3].sum().clamp(min=1e-4)).item())
        pc3_caps.append(pc3)

        w_np = w_1d_A.cpu().numpy()
        p5 = np.nan_to_num((p_tr[1].float().cpu().numpy() * w_np[None, :]).sum(-1), nan=0.0)
        p50 = np.nan_to_num((p_tr[6].float().cpu().numpy() * w_np[None, :]).sum(-1), nan=0.0)
        p100 = np.nan_to_num((p_tr[10].float().cpu().numpy() * w_np[None, :]).sum(-1), nan=0.0)
        k5 = float(pearsonr(p5, it["kin_disp_mean"][1])[0]) if np.std(p5) > 1e-6 else 0.0
        k50 = float(pearsonr(p50, it["kin_disp_mean"][6])[0]) if np.std(p50) > 1e-6 else 0.0
        k100 = float(pearsonr(p100, it["kin_disp_mean"][10])[0]) if np.std(p100) > 1e-6 else 0.0
        k100_mae = float(np.mean(np.abs(p100 - it["kin_disp_mean"][10])))
        kin5_rs.append(k5); kin50_rs.append(k50); kin100_rs.append(k100); kin100_maes.append(k100_mae)

        pwp = float(np.sqrt(2.0 * np.mean(pr ** 2)))
        pw_pr.append(pwp); pw_gt.append(float(it["gt_pw_rmsd"]))
        per_prot.append({
            "name": it["name"], "L": it["L"], "rmsf_r": round(r_rmsf, 4), "mu_rmsd_A": round(mu_e, 4),
            "kin100_r": round(k100, 4), "kin100_mae_A": round(k100_mae, 4),
            "pred_pw": round(pwp, 4), "gt_pw": round(float(it["gt_pw_rmsd"]), 4),
        })

    if device.type == "cuda":
        torch.cuda.synchronize()
    el_s = time.perf_counter() - t0
    glob_r = float(pearsonr(np.concatenate(all_pr_rmsf), np.concatenate(all_gt_rmsf))[0])
    pw_r = float(pearsonr(pw_pr, pw_gt)[0]) if len(pw_pr) > 3 else 0.0
    return {
        "rmsf_r_med": round(float(np.median(rmsf_rs)), 4),
        "rmsf_r_mean": round(float(np.mean(rmsf_rs)), 4),
        "global_rmsf_r": round(glob_r, 4),
        "pw_r": round(pw_r, 4),
        "mu_rmsd_A": round(float(np.mean(mu_rmsds)), 4),
        "pc3_ratio": round(float(np.mean(pc3_caps)), 4),
        "kin5_r": round(float(np.mean(kin5_rs)), 4),
        "kin50_r": round(float(np.mean(kin50_rs)), 4),
        "kin100_r": round(float(np.mean(kin100_rs)), 4),
        "kin100_mae_A": round(float(np.mean(kin100_maes)), 4),
        "neg_prob_pct": round(100.0 * float(np.mean(neg_fracs)), 4),
        "max_mass_err": float(np.max(mass_errs)),
        "extrap200_max_disp_A": round(float(np.max(extrap200_max)), 2),
        "infer_s": round(el_s, 3),
        "per_protein": per_prot,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--variant",
        required=True,
        choices=[
            "eval_v40_full_with_mdcath",
            "full_dpsa_no_mdcath",
            "no_semigroup_direct_mlp",
            "no_metzler_unconstrained",
            "no_physics_priors",
            "no_esm2_physics_only",
            "matched_neural_ode",
        ],
    )
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=os.path.join(DATA_ROOT, "dpsa_v40", "ablations_v41"))
    ap.add_argument("--v40-ckpt", default=os.path.join(DATA_ROOT, "dpsa_v40", "atlas_large_49m_final", "ckpt_dpsa_v40_atlas_large_49m.pt"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    v3_ck_path = os.path.join(DATA_ROOT, "dpsa_v30", "atlas_dpsa", "ckpt_dpsa_atlas_300k.pt")
    if os.path.exists(args.v40_ckpt):
        _ck_grid = torch.load(args.v40_ckpt, map_location="cpu", weights_only=False)
        centers_1d = torch.as_tensor(_ck_grid["centers_1d"], dtype=torch.float32)
        sigma_1d = float(_ck_grid["sigma_1d"])
    elif os.path.exists(v3_ck_path):
        _ck_grid = torch.load(v3_ck_path, map_location="cpu", weights_only=False)
        centers_1d = torch.as_tensor(_ck_grid["centers_1d"], dtype=torch.float32)
        sigma_1d = float(_ck_grid["sigma_1d"])
    else:
        centers_1d = torch.linspace(0.0, math.log1p(12.0), 16, dtype=torch.float32)
        sigma_1d = float((centers_1d[1] - centers_1d[0]).item() * 0.85)
    w_1d_A = torch.expm1(centers_1d.to(device))
    D_1d = torch.abs(w_1d_A.unsqueeze(1) - w_1d_A.unsqueeze(0))

    model = AblatedSemigroupModel(
        args.variant,
        centers_1d=centers_1d, sigma_1d=sigma_1d,
        phys_dim=40, esm_dim=640, dim=384, edge_dim=64, depth=9, n_heads=8, m_loc=16, k_anm=K_ANM, k_gnn_modes=24, bridge_dim=96,
    ).to(device)
    trainable_params = sum(p.numel() for p in model.parameters())
    frozen_params = 0 if args.variant == "no_esm2_physics_only" else 148897421  # facebook/esm2_t30_150M_UR50D exact
    print(f"=== Ablation Variant: {args.variant} | trainable={trainable_params:,} | frozen_esm2={frozen_params:,} ===", flush=True)

    atlas_va = load_atlas_proteins(
        os.path.join(DATA_ROOT, "dpsa_v30", "atlas_train_npz"), os.path.join(DATA_ROOT, "dpsa_v30", "atlas_splits", "atlas_val.csv"),
        os.path.join(DATA_ROOT, "dpsa_v30", "atlas_esm2_cache"), device, max_len=850, is_main=True,
    )
    atlas_te = load_atlas_proteins(
        os.path.join(DATA_ROOT, "dpsa_v30", "atlas_test_npz"), os.path.join(DATA_ROOT, "dpsa_v30", "atlas_splits", "atlas_test.csv"),
        os.path.join(DATA_ROOT, "dpsa_v30", "atlas_esm2_cache"), device, max_len=850, is_main=True,
    )

    if args.variant == "eval_v40_full_with_mdcath":
        ck = torch.load(args.v40_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["s1"], strict=True)
        val_m = evaluate_full_suite(model, atlas_va, device, w_1d_A)
        test_m = evaluate_full_suite(model, atlas_te, device, w_1d_A)
        res = {
            "variant": args.variant, "seed": args.seed, "epochs": "Pretrain(28)+FT(14)",
            "trainable_params": trainable_params, "frozen_esm2_params": frozen_params,
            "total_system_params": trainable_params + frozen_params,
            "val_39": {k: v for k, v in val_m.items() if k != "per_protein"},
            "test_82": test_m,
        }
        out_p = os.path.join(args.out_dir, f"ablation_{args.variant}.json")
        json.dump(res, open(out_p, "w"), indent=2)
        print("RESULT:", json.dumps({k: v for k, v in test_m.items() if k != "per_protein"}, indent=2), flush=True)
        return

    atlas_tr = load_atlas_proteins(
        os.path.join(DATA_ROOT, "dpsa_v30", "atlas_train_npz"), os.path.join(DATA_ROOT, "dpsa_v30", "atlas_splits", "atlas_train.csv"),
        os.path.join(DATA_ROOT, "dpsa_v30", "atlas_esm2_cache"), device, max_len=850, is_main=True,
    )
    print(f"[Data] train={len(atlas_tr)} | val={len(atlas_va)} | test={len(atlas_te)}", flush=True)

    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-4, weight_decay=8e-3)
    accum = 4
    tot_steps = max(1, (args.epochs * len(atlas_tr)) // accum)
    warmup = min(150, max(20, tot_steps // 12))
    def lr_fn(st):
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, tot_steps - warmup))
        return 0.08 + 0.5 * 0.92 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    best_sc, best_sd = -1e9, None
    t_tr0 = time.time()
    pw_hist: List[Tuple[float, float]] = []
    for ep in range(1, args.epochs + 1):
        model.train()
        order = np.random.permutation(len(atlas_tr))
        opt.zero_grad()
        aloss, acnt, sk = 0.0, 0, 0
        for si, idx in enumerate(order):
            it = atlas_tr[idx]
            g = item_to_gpu(it, device)
            loss, st = compute_loss_ablation(model, g, it["gt_pw_rmsd"], w_1d_A, D_1d, pw_hist)
            if not torch.isfinite(loss):
                sk += 1; opt.zero_grad(); continue
            pw_hist.append((st["pred_pw"], float(it["gt_pw_rmsd"])))
            if len(pw_hist) > 24:
                pw_hist.pop(0)
            (loss / accum).backward()
            aloss += st["tot"]; acnt += 1
            if (si + 1) % accum == 0 or (si + 1) == len(order):
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if torch.isfinite(gn):
                    opt.step(); sch.step()
                    with torch.no_grad():
                        for pe, pm in zip(ema.parameters(), model.parameters()):
                            pe.mul_(0.996).add_(pm, alpha=0.004)
                else:
                    sk += 1
                opt.zero_grad()
        if ep % 3 == 0 or ep == 1 or ep == args.epochs:
            vm = evaluate_full_suite(ema, atlas_va, device, w_1d_A)
            sc = vm["rmsf_r_med"] + 0.5 * vm["pw_r"] - 0.15 * vm["mu_rmsd_A"] + 0.20 * vm["kin100_r"]
            mark = ""
            if sc > best_sc:
                best_sc = sc; best_sd = copy.deepcopy(ema.state_dict()); mark = " *BEST*"
            print(
                f"  [{args.variant} ep {ep:2d}/{args.epochs}] loss={aloss/max(acnt,1):.3f} (sk={sk}) | "
                f"val rmsf_r={vm['rmsf_r_med']:.3f} pw_r={vm['pw_r']:.3f} mu={vm['mu_rmsd_A']:.2f}A "
                f"kin100={vm['kin100_r']:.3f} neg={vm['neg_prob_pct']:.1f}% | {time.time()-t_tr0:.0f}s{mark}",
                flush=True,
            )

    train_s = time.time() - t_tr0
    if best_sd is not None:
        ema.load_state_dict(best_sd)
    val_m = evaluate_full_suite(ema, atlas_va, device, w_1d_A)
    test_m = evaluate_full_suite(ema, atlas_te, device, w_1d_A)
    res = {
        "variant": args.variant,
        "seed": args.seed,
        "epochs": args.epochs,
        "n_atlas_train": len(atlas_tr),
        "trainable_params": trainable_params,
        "frozen_esm2_params": frozen_params,
        "total_system_params": trainable_params + frozen_params,
        "train_time_s": round(train_s, 1),
        "val_39": {k: v for k, v in val_m.items() if k != "per_protein"},
        "test_82": test_m,
    }
    out_p = os.path.join(args.out_dir, f"ablation_{args.variant}.json")
    json.dump(res, open(out_p, "w"), indent=2)
    print(f"\n=== FINAL TEST(82) [{args.variant}] ===", flush=True)
    print(json.dumps({k: v for k, v in test_m.items() if k != "per_protein"}, indent=2), flush=True)


if __name__ == "__main__":
    main()

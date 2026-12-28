#!/usr/bin/env python3
"""
Unified Multi-Domain Simulation & Ground-Truth Comparison Engine for DPSA Simulator Lab.

Powers all 4 interactive simulator tabs on GPU (H100):
  1. Atlas3DRunner       : All-atom protein 3D ensembles (DPSA-ATLAS-300K, 38-800 AA)
                           + 82 unseen ATLAS 100 ns GROMACS MD GT + custom PDB upload
                           + live OpenMM 8.6 AMBER14SB+GBn2 real MD audit
  2. MdCATHThermalRunner : 470 zero-homolog unseen CATH domains, continuous T in [300, 460] K,
                           tau in [20, 320] ns, 3 v3.0.0 models (ESM2-GNM, GNM, ThermoDB),
                           Sobol-QMC vs i.i.d. samplers, 2D (RMSD, Rg) density + 5-T melting vs MD GT
  3. PolymerDPDRunner    : Arbitrary polymer graphs (DPSA-v3.1 ~15 ms), forward & 3-stage inverse
                           design, ODT phase curve, precomputed PyGAMD OOD GT, + live GPU PYGAMD v1.5.1 DPD GT
  4. SeqMutationRunner   : Zero-crystal sequence mutation stability (SeqGraph-DPSA-v4-1K + ESM-2 150M),
                           51 strictly unseen wet-lab MegaScale proteins + custom sequence,
                           single mutation, 19-AA site saturation scan, & full-protein wet-lab GT benchmark
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
from scipy.stats import norm, pearsonr, spearmanr, wasserstein_distance

from .bio import (
    AllAtomKinematics,
    CholeskyHellingerFlow2D,
    Continuous2DGMMHead,
    DPSAAtlasSE3AllAtomFlow,
    DPSAAtlasSE3AllAtomFlowLarge,
    DPSAGNMCRPSModel,
    DPSAOmniprotSE3AllAtomFlowV5,
    DPSAThermoDBModel,
    GraphDPSAAtlasSemigroup,
    GraphDPSAAtlasSemigroupLarge,
    GraphDPSAOmniprotSemigroupV5,
    K_ANM_V50,
    backbone_torsions_sc,
    bb_to_frames,
    build_multiscale_graph_v40,
    build_multiscale_graph_v50,
    build_node_physics_v50,
    from_sqrt_obs2d,
    rodrigues_exp,
    wrap_angle,
)
import torch.nn as nn


class SeqGraphDPSAv4_1K(nn.Module):
    """Exact 2-layer 1.67M SeqGraph-DPSA-v4-1K architecture matching v3.0.0 checkpoint."""

    def __init__(self, centers_1d, sigma_1d, esm_dim=640, hidden=224, m_loc=16, n_heads=4):
        super().__init__()
        self.m = m_loc
        self.register_buffer("centers", centers_1d.float())
        self.register_buffer("inv_2s2", torch.tensor(1.0 / (2.0 * float(sigma_1d) ** 2), dtype=torch.float32))
        self.register_buffer("off_mask", 1.0 - torch.eye(m_loc))
        cdist = torch.abs(centers_1d.float().unsqueeze(1) - centers_1d.float().unsqueeze(0))
        self.s_base = nn.Parameter((-1.8 - 1.2 * cdist / max(float(cdist.max()), 1.0)).float())

        self.in_proj = nn.Sequential(nn.Linear(esm_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(0.15))
        self.conv1 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=9, padding=4)
        self.attn1 = nn.MultiheadAttention(hidden, n_heads, dropout=0.15, batch_first=True)
        self.attn2 = nn.MultiheadAttention(hidden, n_heads, dropout=0.15, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.norm3 = nn.LayerNorm(hidden)
        self.ffn1 = nn.Sequential(nn.Linear(hidden, hidden * 2), nn.SiLU(), nn.Dropout(0.15), nn.Linear(hidden * 2, hidden))
        self.ffn2 = nn.Sequential(nn.Linear(hidden, hidden * 2), nn.SiLU(), nn.Dropout(0.15), nn.Linear(hidden * 2, hidden))
        self.thermo_head = nn.Linear(hidden, m_loc * 3)
        self.mob_head = nn.Linear(hidden, m_loc * 2)
        self.couple_gate = nn.Linear(hidden + 2, 2)

    def encode_disp(self, d):
        d2 = (d.unsqueeze(-1) - self.centers.view(1, 1, -1)) ** 2
        return F.softmax(-d2 * self.inv_2s2, dim=-1)

    def encode_seq_graph(self, esm_tok, mask):
        h = self.in_proj(esm_tok) * mask.unsqueeze(-1)
        hc = F.silu(self.conv1(h.transpose(1, 2))) + F.silu(self.conv2(h.transpose(1, 2)))
        h = self.norm1(h + hc.transpose(1, 2)) * mask.unsqueeze(-1)
        key_pad = mask < 0.5
        h_a1, _ = self.attn1(h, h, h, key_padding_mask=key_pad, need_weights=False)
        h = self.norm2(h + h_a1 + self.ffn1(h)) * mask.unsqueeze(-1)
        h_a2, attn_w = self.attn2(h, h, h, key_padding_mask=key_pad, need_weights=True, average_attn_weights=True)
        h = self.norm3(h + h_a2 + self.ffn2(h)) * mask.unsqueeze(-1)
        B, L, _ = h.shape
        eye = torch.eye(L, device=h.device).unsqueeze(0)
        attn_w = attn_w * (1.0 - eye) * mask.unsqueeze(1) * mask.unsqueeze(2)
        attn_w = attn_w / attn_w.sum(-1, keepdim=True).clamp(min=1e-6)
        return h, attn_w

    def get_res_thermodynamics(self, h_r, inv_t):
        B = h_r.shape[0]
        it = inv_t.view(B, 1, 1)
        beta_rel = 1.0 + it
        dh, ds, dc = self.thermo_head(h_r).chunk(3, dim=-1)
        f_raw = dh * beta_rel - ds + dc * (it * it)
        f_st = 5.0 * torch.tanh(f_raw / 5.0)
        f_st = f_st - f_st.mean(dim=-1, keepdim=True)
        pi_eq = F.softmax(-f_st, dim=-1)
        return dh, ds, f_st, pi_eq

    def get_res_Q(self, h_r, inv_t):
        B = h_r.shape[0]
        it = inv_t.view(B, 1, 1)
        _, _, f_st, pi_eq = self.get_res_thermodynamics(h_r, inv_t)
        m0, m1 = self.mob_head(h_r).chunk(2, dim=-1)
        mob = torch.exp(2.5 * torch.tanh((m0 + it * m1) / 2.5))
        mob_sq = torch.sqrt(mob.clamp(min=1e-6))
        sb = 0.5 * (self.s_base + self.s_base.T)
        B_sym = (F.softplus(sb) / float(self.m)) * self.off_mask
        S_sym = mob_sq.unsqueeze(-1) * B_sym.view(1, 1, self.m, self.m) * mob_sq.unsqueeze(-2)
        S_sym = 0.5 * (S_sym + S_sym.transpose(-1, -2))
        df = 0.5 * (f_st.unsqueeze(-1) - f_st.unsqueeze(-2))
        Q_off = S_sym * torch.exp(df.clamp(-8.0, 8.0)) * self.off_mask.view(1, 1, self.m, self.m)
        Q = Q_off - torch.diag_embed(Q_off.sum(dim=-1))
        return Q, pi_eq

    def rollout_trajectory(self, esm_tok, mask, inv_t, frame_ns, n_sub_per_hop=2):
        B, L, _ = esm_tok.shape
        h_r, attn_w = self.encode_seq_graph(esm_tok, mask)
        Q, pi_eq = self.get_res_Q(h_r, inv_t)
        it_f = torch.stack([inv_t, inv_t * inv_t], dim=-1).view(B, 1, 2).expand(B, L, 2)
        gates = 0.35 * torch.sigmoid(self.couple_gate(torch.cat([h_r, it_f], dim=-1)))
        g_cov, g_att = gates[..., 0:1], gates[..., 1:2]
        idx = torch.arange(L, device=esm_tok.device)
        cov_w = (torch.abs(idx[:, None] - idx[None, :]) == 1).float().unsqueeze(0) * mask.unsqueeze(1) * mask.unsqueeze(2)
        cov_w = cov_w / cov_w.sum(-1, keepdim=True).clamp(min=1e-6)
        p_cur = self.encode_disp(torch.zeros(B, L, device=esm_tok.device))
        traj = [p_cur]
        Q_flat = Q.view(B * L, self.m, self.m)
        for fi in range(len(frame_ns) - 1):
            dt_tot = float(frame_ns[fi + 1] - frame_ns[fi]) / 20.0
            dt = dt_tot / float(n_sub_per_hop)
            P_loc = torch.linalg.matrix_exp(Q_flat * dt).view(B, L, self.m, self.m)
            for _ in range(n_sub_per_hop):
                p_loc = torch.einsum("bli,blij->blj", p_cur, P_loc)
                p_cov = torch.bmm(cov_w, p_loc)
                p_att = torch.bmm(attn_w, p_loc)
                w_mix = (g_cov + g_att) * dt
                decay = torch.exp(-w_mix)
                bar_p = (g_cov * p_cov + g_att * p_att) / (g_cov + g_att).clamp(min=1e-6)
                p_cur = decay * p_loc + (1.0 - decay) * bar_p
                p_cur = p_cur / p_cur.sum(-1, keepdim=True).clamp(min=1e-8)
            traj.append(p_cur)
        return torch.stack(traj, dim=1), h_r, pi_eq

    @torch.no_grad()
    def extract_site_physics(self, esm_tok, mask):
        B = esm_tok.shape[0]
        h_r, attn_w = self.encode_seq_graph(esm_tok, mask)
        fold_m = (self.centers < 3.5).float().view(1, 1, -1)
        if fold_m.sum() < 2:
            fold_m = (self.centers < self.centers.median()).float().view(1, 1, -1)
        unf_m = 1.0 - fold_m
        feats = []
        for Tv in (320.0, 379.0, 450.0):
            it = torch.full((B,), 380.0 / Tv - 1.0, device=esm_tok.device)
            p_tr, _, pi_T = self.rollout_trajectory(esm_tok, mask, it, np.array([0, 100, 200, 300]), n_sub_per_hop=1)
            d_300 = (p_tr[:, -1] * self.centers.view(1, 1, -1)).sum(-1)
            d_eq = (pi_T * self.centers.view(1, 1, -1)).sum(-1)
            pf = (pi_T * fold_m).sum(-1).clamp(1e-5, 1.0 - 1e-5)
            feats.extend([d_300, d_eq, pf])
            if Tv == 379.0:
                dh, ds, _, _ = self.get_res_thermodynamics(h_r, it)
                pf_w = (pi_T * fold_m).clamp(min=1e-9)
                pf_w = pf_w / pf_w.sum(-1, keepdim=True)
                pu_w = (pi_T * unf_m).clamp(min=1e-9)
                pu_w = pu_w / pu_w.sum(-1, keepdim=True)
                dH_k = ((pu_w - pf_w) * dh).sum(-1)
                dS_k = ((pu_w - pf_w) * ds).sum(-1)
                dG_k = -torch.log((1.0 - pf) / pf)
                feats.extend([dG_k, dH_k, dS_k])
        return torch.stack(feats, dim=-1), attn_w
from .lab_workers import ramachandran_audit
from .sdk import PolymerTopology, PolymerWorldModel, analyze_graph_rpa

# ---------------------------------------------------------------------------
# Amino-acid & Atom14 Constants (Canonical ACDEFGHIKLMNPQRSTVWY order matching DPSA v3.0 checkpoints!)
# ---------------------------------------------------------------------------
AA1 = "ACDEFGHIKLMNPQRSTVWY"
AA3_ALPHA_1 = "ARNDCQEGHILKMFPSTWYV"
REMAP_AA3_TO_AA1 = np.array([AA1.index(ch) for ch in AA3_ALPHA_1], dtype=np.int64)
AA1_TO_3 = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
    "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
    "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}
AA3_LIST = [AA1_TO_3[c] for c in AA1]
AA3_TO_IDX = {aa: i for i, aa in enumerate(AA3_LIST)}
AA3_TO_IDX.update({
    "HSD": AA1.index("H"), "HSE": AA1.index("H"), "HSP": AA1.index("H"),
    "HID": AA1.index("H"), "HIE": AA1.index("H"), "HIP": AA1.index("H"),
    "CYX": AA1.index("C"), "ASH": AA1.index("D"), "GLH": AA1.index("E"), "MSE": AA1.index("M"),
})
AA1_TO_IDX = {ch: i for i, ch in enumerate(AA1)}

_ATOM14_BY_CH = {
    "A": ["N", "CA", "C", "O", "CB"],
    "R": ["N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"],
    "N": ["N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"],
    "D": ["N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"],
    "C": ["N", "CA", "C", "O", "CB", "SG"],
    "Q": ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"],
    "E": ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"],
    "G": ["N", "CA", "C", "O"],
    "H": ["N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"],
    "I": ["N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"],
    "L": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"],
    "K": ["N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"],
    "M": ["N", "CA", "C", "O", "CB", "CG", "SD", "CE"],
    "F": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    "P": ["N", "CA", "C", "O", "CB", "CG", "CD"],
    "S": ["N", "CA", "C", "O", "CB", "OG"],
    "T": ["N", "CA", "C", "O", "CB", "OG1", "CG2"],
    "W": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
    "Y": ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"],
    "V": ["N", "CA", "C", "O", "CB", "CG1", "CG2"],
}
ATOM14_NAMES = {AA1.index(ch): v for ch, v in _ATOM14_BY_CH.items()}

_CHI_BY_CH = {
    "R": [(0, 1, 4, 5), (1, 4, 5, 6), (4, 5, 6, 7), (5, 6, 7, 8)],
    "N": [(0, 1, 4, 5), (1, 4, 5, 6)],
    "D": [(0, 1, 4, 5), (1, 4, 5, 6)],
    "C": [(0, 1, 4, 5)],
    "Q": [(0, 1, 4, 5), (1, 4, 5, 6), (4, 5, 6, 7)],
    "E": [(0, 1, 4, 5), (1, 4, 5, 6), (4, 5, 6, 7)],
    "H": [(0, 1, 4, 5), (1, 4, 5, 6)],
    "I": [(0, 1, 4, 5), (1, 4, 5, 7)],
    "L": [(0, 1, 4, 5), (1, 4, 5, 6)],
    "K": [(0, 1, 4, 5), (1, 4, 5, 6), (4, 5, 6, 7), (5, 6, 7, 8)],
    "M": [(0, 1, 4, 5), (1, 4, 5, 6), (4, 5, 6, 7)],
    "F": [(0, 1, 4, 5), (1, 4, 5, 6)],
    "P": [(0, 1, 4, 5), (1, 4, 5, 6)],
    "S": [(0, 1, 4, 5)],
    "T": [(0, 1, 4, 5)],
    "W": [(0, 1, 4, 5), (1, 4, 5, 6)],
    "Y": [(0, 1, 4, 5), (1, 4, 5, 6)],
    "V": [(0, 1, 4, 5)],
}
CHI_ATOMS = {AA1.index(ch): v for ch, v in _CHI_BY_CH.items()}

KIN_TIMES_NS = np.array([0.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 100.0], dtype=np.float32)
K_KNN = 24
K_ANM = 24


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except Exception:
        return default


def _safe_corr(a: np.ndarray, b: np.ndarray):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or np.std(a[m]) < 1e-10 or np.std(b[m]) < 1e-10:
        return 0.0, 0.0
    pr = _safe_float(pearsonr(a[m], b[m])[0])
    sr = _safe_float(spearmanr(a[m], b[m])[0])
    return pr, sr


def _kabsch_align(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Superpose P (L, 3) onto reference Q (L, 3)."""
    p_mu = P.mean(0, keepdims=True)
    q_mu = Q.mean(0, keepdims=True)
    Pc = P - p_mu
    Qc = Q - q_mu
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return Pc @ R.T + q_mu


def _kabsch_align_a14(a14: np.ndarray, ref_ca: np.ndarray) -> np.ndarray:
    """Superpose (N, L, 14, 3) onto crystal ref_ca (L, 3) via CA Kabsch alignment."""
    N = a14.shape[0]
    out = np.empty_like(a14)
    q_mu = ref_ca.mean(0)
    Qc = ref_ca - q_mu
    for i in range(N):
        ca = a14[i, :, 1, :]
        p_mu = ca.mean(0)
        Pc = ca - p_mu
        U, _, Vt = np.linalg.svd(Pc.T @ Qc)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1
            R = Vt.T @ U.T
        out[i] = (a14[i] - p_mu) @ R.T + q_mu
    return out


def _pairwise_ca_rmsd(ca_ens: np.ndarray) -> float:
    """Median pairwise CA RMSD (Angstroms) over ensemble (N, L, 3)."""
    N = ca_ens.shape[0]
    if N < 2:
        return 0.0
    idx = np.linspace(0, N - 1, min(N, 24), dtype=int)
    sub = ca_ens[idx]
    vals = []
    for i in range(len(sub)):
        for j in range(i + 1, len(sub)):
            al = _kabsch_align(sub[i], sub[j])
            vals.append(float(np.sqrt(np.mean(np.sum((al - sub[j]) ** 2, axis=-1)))))
    return float(np.median(vals)) if vals else 0.0


def _compute_rama_points(a14_ens: np.ndarray, aa_idx: np.ndarray, max_frames: int = 8):
    """Extract (phi, psi) degree points + Lovell Favored/Allowed percentages across frames."""
    N, L = a14_ens.shape[0], a14_ens.shape[1]
    use_n = min(N, max_frames)
    bb = torch.from_numpy(a14_ens[:use_n, :, :4].astype(np.float32))
    (sp, cp), (sq, cq), _ = backbone_torsions_sc(bb)
    phi = np.degrees(np.arctan2(sp.numpy(), cp.numpy()))  # (use_n, L-1) -> res 1..L-1
    psi = np.degrees(np.arctan2(sq.numpy(), cq.numpy()))  # (use_n, L-1) -> res 0..L-2
    pts = []
    fav, allow, tot = 0, 0, 0
    for f in range(use_n):
        for r in range(1, L - 1):
            if int(aa_idx[r]) in (5, 12):  # skip GLY (5), PRO (12) in canonical AA1 order
                continue
            ph = float(phi[f, r - 1])
            ps = float(psi[f, r])
            tot += 1
            is_fav = (
                (-160 <= ph <= -45 and 95 <= ps <= 175)
                or (-105 <= ph <= -35 and -65 <= ps <= 5)
                or (40 <= ph <= 75 and 15 <= ps <= 65)
                or (-160 <= ph <= -110 and -180 <= ps <= -155)
            )
            is_allow = is_fav or (
                (-180 <= ph <= -20 and 60 <= ps <= 180)
                or (-180 <= ph <= -20 and -180 <= ps <= -120)
                or (-155 <= ph <= -20 and -95 <= ps <= 50)
                or (20 <= ph <= 105 and -20 <= ps <= 100)
            )
            if is_fav:
                fav += 1
            if is_allow:
                allow += 1
            pts.append([round(ph, 1), round(ps, 1)])
    if len(pts) > 900:
        step = max(1, len(pts) // 900)
        pts = pts[::step][:900]
    fav_pct = round(100.0 * fav / max(tot, 1), 1)
    allow_pct = round(100.0 * allow / max(tot, 1), 1)
    return pts, fav_pct, allow_pct


def _compute_anm_modes(ca_xyz: np.ndarray, k_modes: int = K_ANM, cutoff: float = 15.0):
    """Exact crystal ANM (3L x 3L Hessian) & GNM Kirchhoff diagonal for arbitrary protein PDB."""
    L = ca_xyz.shape[0]
    diff = ca_xyz[:, None, :] - ca_xyz[None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    dist = np.sqrt(np.maximum(dist2, 1e-8))
    w = ((dist < cutoff) & (dist > 1e-3)).astype(np.float64)
    # GNM Kirchhoff matrix
    K_gnm = -w.copy()
    np.fill_diagonal(K_gnm, w.sum(axis=1))
    ev_g, evec_g = eigh(K_gnm)
    keep_g = ev_g > 1e-4
    gnm_diag = ((evec_g[:, keep_g] ** 2) / ev_g[keep_g][None, :]).sum(axis=1)

    coeff = w / np.maximum(dist2, 1e-6)
    H_blk = -coeff[:, :, None, None] * (diff[:, :, :, None] * diff[:, :, None, :])
    diag_blk = -H_blk.sum(axis=1)
    idx = np.arange(L)
    H_blk[idx, idx] = diag_blk
    H = H_blk.transpose(0, 2, 1, 3).reshape(3 * L, 3 * L)
    H = 0.5 * (H + H.T)
    n_req = min(k_modes + 6, 3 * L - 1)
    if 3 * L <= 900:
        evals, evecs = eigh(H, subset_by_index=[0, n_req - 1])
    else:
        try:
            evals, evecs = eigsh(H + 1e-6 * np.eye(3 * L), k=n_req, sigma=-1e-4, which="LM")
            order = np.argsort(evals)
            evals, evecs = evals[order], evecs[:, order]
        except Exception:
            evals, evecs = eigh(H, subset_by_index=[0, n_req - 1])
    keep = np.where(evals > 1e-4)[0][:k_modes]
    vecs = np.zeros((L, 3, k_modes), dtype=np.float32)
    vals = np.ones((k_modes,), dtype=np.float32)
    for mi, ki in enumerate(keep):
        vecs[:, :, mi] = evecs[:, ki].reshape(L, 3)
        vals[mi] = float(max(evals[ki], 1e-4))
    return vecs, vals, gnm_diag.astype(np.float32)


def _dihedral_np(p0, p1, p2, p3):
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1u = b1 / max(float(np.linalg.norm(b1)), 1e-8)
    v = b0 - np.dot(b0, b1u) * b1u
    w = b2 - np.dot(b2, b1u) * b1u
    return float(np.arctan2(np.dot(np.cross(b1u, v), w), np.dot(v, w)))


def parse_custom_pdb_to_atlas_dict(pdb_text: str, name: str = "custom_pdb") -> Dict[str, Any]:
    """Parse arbitrary uploaded/pasted PDB text (first model, first protein chain) into ATLAS-compatible dict."""
    res_order = []
    res_map = {}
    chosen_chain = None
    for line in pdb_text.splitlines():
        if line.startswith("ENDMDL") and res_order:
            break
        if not line.startswith("ATOM  "):
            continue
        alt = line[16]
        if alt not in (" ", "A", "1"):
            continue
        rn = line[17:20].strip().upper()
        if rn not in AA3_TO_IDX:
            continue
        ch = line[21]
        if chosen_chain is None:
            chosen_chain = ch
        elif ch != chosen_chain:
            continue
        key = (ch, line[22:27])
        an = line[12:16].strip()
        try:
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=np.float32)
        except ValueError:
            continue
        if key not in res_map:
            res_map[key] = (AA3_TO_IDX[rn], {})
            res_order.append(key)
        res_map[key][1][an] = xyz

    valid_res = []
    for k in res_order:
        aai, amap = res_map[k]
        if {"N", "CA", "C"}.issubset(amap.keys()):
            if aai == AA1_TO_IDX["I"] and "CD1" not in amap and "CD" in amap:
                amap["CD1"] = amap["CD"]
            if "O" not in amap and "OT1" in amap:
                amap["O"] = amap["OT1"]
            if "O" not in amap and "OC1" in amap:
                amap["O"] = amap["OC1"]
            valid_res.append((aai, amap))

    L = len(valid_res)
    if L < 25:
        raise ValueError(f"Parsed only {L} standard protein residues (minimum 25 required).")
    if L > 800:
        valid_res = valid_res[:800]
        L = 800

    aa_idx = np.array([r[0] for r in valid_res], dtype=np.int64)
    crys_a14 = np.zeros((L, 14, 3), dtype=np.float32)
    a14_mask = np.zeros((L, 14), dtype=np.float32)
    for r, (aai, amap) in enumerate(valid_res):
        names = ATOM14_NAMES[aai]
        for sl, an in enumerate(names):
            if an in amap:
                crys_a14[r, sl] = amap[an]
                a14_mask[r, sl] = 1.0
        # Fallback if carbonyl O missing
        if a14_mask[r, 3] == 0.0:
            crys_a14[r, 3] = crys_a14[r, 2] + np.array([0.0, 1.23, 0.0], dtype=np.float32)
            a14_mask[r, 3] = 1.0

    # Center coordinates on CA centroid
    ca_mean = crys_a14[:, 1, :].mean(0, keepdims=True)
    crys_a14 = crys_a14 - ca_mean[:, None, :]

    crys_chi = np.zeros((L, 4), dtype=np.float32)
    chi_mask = np.zeros((L, 4), dtype=np.float32)
    for r in range(L):
        aai = int(aa_idx[r])
        if aai in CHI_ATOMS:
            for ci, (i0, i1, i2, i3) in enumerate(CHI_ATOMS[aai]):
                if a14_mask[r, i0] and a14_mask[r, i1] and a14_mask[r, i2] and a14_mask[r, i3]:
                    crys_chi[r, ci] = _dihedral_np(crys_a14[r, i0], crys_a14[r, i1], crys_a14[r, i2], crys_a14[r, i3])
                    chi_mask[r, ci] = 1.0

    ca = crys_a14[:, 1, :]
    dm = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    # Smooth contact-based SASA proxy (nm^2) matching crystal burial distribution
    deg10 = (dm < 10.0).sum(axis=1) - 1.0
    crys_sasa = np.clip(1.6 * np.exp(-deg10 / 12.0), 0.0, 2.0).astype(np.float32)
    anm_vecs, anm_vals, gnm_diag = _compute_anm_modes(ca, k_modes=K_ANM)
    return {
        "name": name,
        "aa_idx": aa_idx,
        "crys_a14": crys_a14,
        "a14_mask": a14_mask,
        "crys_chi": crys_chi,
        "chi_mask": chi_mask,
        "crys_sasa": crys_sasa,
        "anm_vecs": anm_vecs,
        "anm_vals": anm_vals,
        "gnm_diag": gnm_diag,
    }


def _build_knn_graph(ca_xyz: np.ndarray, k: int = K_KNN) -> np.ndarray:
    L = ca_xyz.shape[0]
    k_eff = min(k, L)
    d = np.linalg.norm(ca_xyz[:, None, :] - ca_xyz[None, :, :], axis=-1)
    seq_sep = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])
    score = d.copy()
    score[np.arange(L), np.arange(L)] = 1e9
    score[seq_sep == 1] *= 0.25
    score[seq_sep == 2] *= 0.55
    nbr = np.argpartition(score, kth=min(k_eff - 1, L - 1), axis=-1)[:, :k_eff]
    if k_eff < k:
        pad = np.repeat(nbr[:, -1:], k - k_eff, axis=1)
        nbr = np.concatenate([nbr, pad], axis=1)
    return nbr.astype(np.int64)


def _build_atlas_node_features(d_dict: Dict[str, Any], esm_tok: np.ndarray):
    aa_idx = d_dict["aa_idx"].astype(np.int64)
    crys_a14 = d_dict["crys_a14"].astype(np.float32)
    crys_sasa = d_dict["crys_sasa"].astype(np.float32)
    anm_vecs = d_dict["anm_vecs"].astype(np.float32)
    anm_vals = d_dict["anm_vals"].astype(np.float32)
    gnm_diag = d_dict["gnm_diag"].astype(np.float32)
    L = len(aa_idx)

    aa_oh = np.zeros((L, 20), dtype=np.float32)
    aa_oh[np.arange(L), np.clip(aa_idx, 0, 19)] = 1.0

    bb_t = torch.from_numpy(crys_a14[:, :4]).unsqueeze(0)
    (sp, cp), (sq, cq), _ = backbone_torsions_sc(bb_t)
    phi_sc = np.zeros((L, 2), dtype=np.float32)
    psi_sc = np.zeros((L, 2), dtype=np.float32)
    phi_sc[1:, 0] = sp[0].numpy()
    phi_sc[1:, 1] = cp[0].numpy()
    psi_sc[:-1, 0] = sq[0].numpy()
    psi_sc[:-1, 1] = cq[0].numpy()

    ca = crys_a14[:, 1, :]
    dm = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    sep = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])
    deg8 = ((dm < 8.0) & (sep >= 2)).sum(1).astype(np.float32) / 15.0
    deg12 = ((dm < 12.0) & (sep >= 2)).sum(1).astype(np.float32) / 35.0
    deg16 = ((dm < 16.0) & (sep >= 2)).sum(1).astype(np.float32) / 70.0
    lrc8 = ((dm < 8.0) & (sep >= 12)).sum(1).astype(np.float32) / 10.0
    pos_rel = np.linspace(0.0, 1.0, L, dtype=np.float32)
    dist_term = np.minimum(np.arange(L), L - 1 - np.arange(L)).astype(np.float32)
    term_exp = np.exp(-dist_term / 5.0)
    rg0 = float(np.sqrt(np.mean(np.sum((ca - ca.mean(0)) ** 2, -1))))
    rad_dist = np.linalg.norm(ca - ca.mean(0), axis=-1) / max(rg0, 1.0)
    log_L = np.full(L, math.log(L / 150.0), dtype=np.float32)
    sasa_f = np.log1p(np.maximum(crys_sasa, 0.0) * 10.0)
    buried_f = (crys_sasa < 0.02).astype(np.float32)

    g_sq = np.sqrt(np.maximum(gnm_diag, 1e-6))
    g_rel = g_sq / max(float(np.median(g_sq)), 1e-4)
    g_log = np.log1p(g_sq)
    inv_v = 1.0 / np.maximum(anm_vals, 1e-4)
    anm_amp2 = np.sum(anm_vecs ** 2, axis=1)
    a_top3 = np.sqrt(np.maximum((anm_amp2[:, :3] * inv_v[:3]).sum(1), 1e-8))
    a_top8 = np.sqrt(np.maximum((anm_amp2[:, :8] * inv_v[:8]).sum(1), 1e-8))
    a_all24 = np.sqrt(np.maximum((anm_amp2 * inv_v).sum(1), 1e-8))
    a_top3_n = a_top3 / max(float(np.median(a_top3)), 1e-4)
    a_top8_n = a_top8 / max(float(np.median(a_top8)), 1e-4)
    a_all24_n = a_all24 / max(float(np.median(a_all24)), 1e-4)

    geom_f = np.stack([
        deg8, deg12, deg16, lrc8, pos_rel, term_exp, rad_dist, log_L, sasa_f, buried_f,
        np.clip(g_rel, 0, 8), g_log, np.clip(a_top3_n, 0, 8), np.clip(a_top8_n, 0, 8),
        np.clip(a_all24_n, 0, 8), np.log1p(a_all24),
    ], axis=-1).astype(np.float32)
    node_phys = np.concatenate([aa_oh, phi_sc, psi_sc, geom_f], axis=-1)
    nbr_idx = _build_knn_graph(ca, k=K_KNN)
    return node_phys, esm_tok.astype(np.float32), nbr_idx


def _a14_to_multimodel_pdb(a14_np: np.ndarray, aa_idx: np.ndarray, bfactors: Optional[np.ndarray] = None) -> str:
    """Format (N, L, 14, 3) all-atom array as clean multi-MODEL PDB string with per-residue B-factor (e.g. RMSF)."""
    N, L = a14_np.shape[0], a14_np.shape[1]
    bf = np.zeros(L, dtype=np.float32) if bfactors is None else np.clip(bfactors, 0.0, 99.99)
    lines = []
    for mi in range(N):
        lines.append(f"MODEL     {mi + 1:4d}\n")
        ai = 1
        frame = a14_np[mi]
        for ri in range(L):
            aai = int(aa_idx[ri])
            r3 = AA3_LIST[aai]
            bval = float(bf[ri])
            for sl, anm in enumerate(ATOM14_NAMES[aai]):
                x, y, z = frame[ri, sl]
                an_fmt = f" {anm:<3s}" if len(anm) < 4 else f"{anm:<4s}"
                elem = anm[0]
                lines.append(
                    f"ATOM  {ai:5d} {an_fmt} {r3} A{ri + 1:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{bval:6.2f}          {elem:>2s}\n"
                )
                ai += 1
        lines.append("ENDMDL\n")
    lines.append("END\n")
    return "".join(lines)


def _fast_peptide_polish(R_in, t_in, chi_in, aa_idx, kin, n_steps: int = 18):
    B, L, _ = t_in.shape
    t_opt = t_in.detach().clone().requires_grad_(True)
    w_d = torch.zeros_like(t_in, requires_grad=True)
    aa_b = aa_idx.unsqueeze(0).expand(B, L)
    opt = torch.optim.Adam([{"params": [t_opt], "lr": 0.035}, {"params": [w_d], "lr": 0.04}])
    loc_ncc = kin.local_pos[:, :3]
    lp = loc_ncc[aa_b.clamp(0, 20)]
    for _ in range(n_steps):
        R_cur = torch.matmul(R_in, rodrigues_exp(w_d))
        bb3 = t_opt.unsqueeze(2) + torch.einsum("blij,blaj->blai", R_cur, lp)
        d_cn = torch.sqrt(((bb3[:, :-1, 2] - bb3[:, 1:, 0]) ** 2).sum(-1) + 1e-6)
        d_caca = torch.sqrt(((bb3[:, :-1, 1] - bb3[:, 1:, 1]) ** 2).sum(-1) + 1e-6)
        d_can = torch.sqrt(((bb3[:, :-1, 1] - bb3[:, 1:, 0]) ** 2).sum(-1) + 1e-6)
        d_cca = torch.sqrt(((bb3[:, :-1, 2] - bb3[:, 1:, 1]) ** 2).sum(-1) + 1e-6)
        _, _, (_, c_om) = backbone_torsions_sc(bb3)
        loss = (
            10.0 * ((d_cn - 1.329) ** 2).mean()
            + 2.0 * ((d_caca - 3.804) ** 2).mean()
            + 1.0 * ((d_can - 2.415) ** 2).mean()
            + 1.0 * ((d_cca - 2.425) ** 2).mean()
            + 1.5 * (1.0 + c_om).mean()
            + 0.35 * ((t_opt - t_in) ** 2).sum(-1).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        R_fin = torch.matmul(R_in, rodrigues_exp(w_d))
        a14 = kin(R_fin, t_opt, chi_in, aa_b, use_peptide_oxygen=True)
    return a14.detach()


# Attach Stage-1 helper methods onto GraphDPSAAtlasSemigroup cleanly
def _atlas_rollout_kinetics(s1: GraphDPSAAtlasSemigroup, h_res, nbr_idx, times_ns=KIN_TIMES_NS):
    L = h_res.shape[0]
    p = s1.encode_disp(torch.zeros(L, device=h_res.device))
    traj = [p]
    for i in range(len(times_ns) - 1):
        dt_tot = float(times_ns[i + 1] - times_ns[i]) / 20.0
        n_sub = max(1, int(math.ceil(dt_tot / 0.5)))
        dt = dt_tot / float(n_sub)
        for _ in range(n_sub):
            p = s1.etd1_substep(p, h_res, nbr_idx, dt)
        traj.append(p)
    return torch.stack(traj, dim=0)


def _atlas_predict_moments(s1: GraphDPSAAtlasSemigroup, h_res, p_eq, R0, t0, anm_vecs, anm_vals):
    L = h_res.shape[0]
    hp = torch.cat([h_res, p_eq], dim=-1)
    dmu_loc = 3.0 * torch.tanh(s1.mean_shift_head(hp) / 3.0)
    dmu = torch.einsum("lij,lj->li", R0, dmu_loc)
    dmu = dmu - dmu.mean(dim=0, keepdim=True)
    mu_ca = t0 + dmu

    h_glob = h_res.mean(dim=0)
    k_idx = torch.linspace(0.0, 1.0, K_ANM, device=h_res.device)
    log_lam = torch.log(anm_vals.clamp(min=1e-4))
    log_L = torch.full((K_ANM,), math.log(L / 150.0), device=h_res.device)
    mode_in = torch.cat(
        [h_glob.unsqueeze(0).expand(K_ANM, -1), log_lam.unsqueeze(-1), k_idx.unsqueeze(-1), log_L.unsqueeze(-1)],
        dim=-1,
    )
    log_scale = 3.0 * torch.tanh(s1.anm_mode_mlp(mode_in).squeeze(-1) / 3.0)
    anm_scale = torch.exp(log_scale) * torch.sqrt(1.0 / anm_vals.clamp(min=1e-4))
    M_res = 0.25 * torch.tanh(s1.anm_mix_head(h_glob).view(K_ANM, K_ANM))
    M_mix = torch.eye(K_ANM, device=h_res.device) + 0.5 * (M_res + M_res.T)
    res_gain = torch.exp(1.5 * torch.tanh(s1.mode_gain_head(hp) / 1.5))
    B_anm = torch.einsum("lik,kj->lij", anm_vecs * anm_scale.view(1, 1, K_ANM), M_mix) * res_gain.unsqueeze(-1)
    B_anm = B_anm - B_anm.mean(dim=0, keepdim=True)

    u_loc = s1.gnn_mode_head(hp).view(L, s1.k_gnn, 3)
    B_gnn = torch.einsum("lij,lkj->lik", R0, u_loc)
    B_gnn = B_gnn - B_gnn.mean(dim=0, keepdim=True)
    B_modes = torch.cat([B_anm, B_gnn], dim=-1)

    loc_std = F.softplus(s1.loc_std_head(hp) - 0.5) + 0.05
    pred_rmsf = torch.sqrt(((B_modes ** 2).sum(dim=(1, 2)) + (loc_std ** 2).sum(dim=1)).clamp(min=1e-6))
    return mu_ca, B_modes, loc_std, pred_rmsf


def _atlas_sample_prior_ca(mu_ca, B_modes, loc_std, R0, n_samples: int, amp_scale: float = 1.0):
    L, _, K = B_modes.shape
    z = torch.randn(n_samples, K, device=mu_ca.device)
    eps = torch.randn(n_samples, L, 3, device=mu_ca.device)
    dx_coll = torch.einsum("lik,nk->nli", B_modes, z)
    dx_loc = torch.einsum("lij,nlj->nli", R0, eps * loc_std.unsqueeze(0))
    t_samp = mu_ca.unsqueeze(0) + float(amp_scale) * (dx_coll + dx_loc)
    return t_samp - (t_samp.mean(dim=1, keepdim=True) - mu_ca.mean(dim=0, keepdim=True).unsqueeze(0))


# ===========================================================================
# Main Unified DPSA Simulator Lab Engine
# ===========================================================================
class DPSALabEngine:
    def __init__(self, device_str: str = "cuda"):
        self.device = torch.device(device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")
        self.gpu_lock = threading.Lock()
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.jobs_lock = threading.Lock()

        # Configurable server asset roots (set via env vars in production deployment)
        self.v30_dir = os.environ.get("DPSA_V30_DIR", os.path.abspath("./artifacts/dpsa_v30"))
        self.v40_dir = os.environ.get("DPSA_V40_DIR", os.path.abspath("./artifacts/dpsa_v40"))
        self.v50_dir = os.environ.get("DPSA_V50_DIR", os.path.abspath("./artifacts/dpsa_v50"))
        self.mdcath_dir = os.environ.get("DPSA_MDCATH_DIR", os.path.abspath("./artifacts/dpsa_mdcath_scale"))
        self.v10_dir = os.environ.get("DPSA_V10_DIR", os.path.abspath("./artifacts/dpsa_v10"))
        self.poly_dir = os.environ.get("DPSA_POLYMER_DIR", os.path.abspath("./artifacts/dpsa_scaling"))
        self.openmm_py = os.environ.get("DPSA_OPENMM_PY", sys.executable)
        self.pygamd_py = os.environ.get("DPSA_PYGAMD_PY", sys.executable)
        self.worker_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lab_workers.py")

        # Shared lazy ESM-2 (150M)
        self._esm_tok = None
        self._esm_mlm = None

        t0 = time.time()
        print(f"[DPSA-Lab] Initializing engines on {self.device}...", flush=True)
        self._init_polymer()
        self._init_atlas()
        self._init_mdcath()
        self._init_seqmut()
        print(f"[DPSA-Lab] All 4 simulator engines ready in {time.time() - t0:.2f}s!", flush=True)

    # -----------------------------------------------------------------------
    # Shared Local ESM-2 (150M) Loader
    # -----------------------------------------------------------------------
    def _ensure_esm2(self):
        if self._esm_tok is not None:
            return self._esm_tok, self._esm_mlm
        os.environ["HF_HOME"] = os.path.join(self.v10_dir, "hf_cache")
        os.environ["HF_HUB_OFFLINE"] = "1"
        from transformers import AutoTokenizer, EsmForMaskedLM

        model_id = "facebook/esm2_t30_150M_UR50D"
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        mlm = EsmForMaskedLM.from_pretrained(model_id, local_files_only=True).to(self.device).eval()
        self._esm_tok, self._esm_mlm = tok, mlm
        return tok, mlm

    @torch.no_grad()
    def _embed_esm2_single(self, seq: str) -> np.ndarray:
        tok, mlm = self._ensure_esm2()
        L = len(seq)
        enc = tok(seq, return_tensors="pt", truncation=True, max_length=min(L + 2, 1024)).to(self.device)
        hs = mlm.esm(**enc).last_hidden_state[0, 1 : 1 + L].float()
        return hs.cpu().numpy().astype(np.float32)

    # -----------------------------------------------------------------------
    # Async Subprocess Job Manager (OpenMM 8.6 & PyGAMD v1.5.1)
    # -----------------------------------------------------------------------
    def _launch_worker_job(self, kind: str, python_bin: str, payload: Dict[str, Any], meta: Dict[str, Any]) -> str:
        jid = uuid.uuid4().hex[:12]
        with self.jobs_lock:
            self.jobs[jid] = {
                "job_id": jid,
                "kind": kind,
                "status": "running",
                "started_at": time.time(),
                "meta": meta,
                "result": None,
                "error": None,
            }

        def _bg():
            in_f = tempfile.mktemp(prefix=f"dpsa_{kind}_in_", suffix=".json", dir="/tmp")
            out_f = tempfile.mktemp(prefix=f"dpsa_{kind}_out_", suffix=".json", dir="/tmp")
            try:
                with open(in_f, "w", encoding="utf-8") as f:
                    json.dump(payload, f)
                env = os.environ.copy()
                env.setdefault("CUDA_VISIBLE_DEVICES", "0")
                env["DPSA_PYGAMD_ROOT"] = self.poly_dir
                proc = subprocess.run(
                    [python_bin, self.worker_script, kind, in_f, out_f],
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=300,
                )
                if proc.returncode != 0 or not os.path.exists(out_f):
                    err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}")[-500:]
                    with self.jobs_lock:
                        self.jobs[jid]["status"] = "failed"
                        self.jobs[jid]["error"] = err
                        self.jobs[jid]["finished_at"] = time.time()
                    return
                res = json.load(open(out_f, "r", encoding="utf-8"))
                with self.jobs_lock:
                    self.jobs[jid]["status"] = "done"
                    self.jobs[jid]["result"] = res
                    self.jobs[jid]["finished_at"] = time.time()
            except Exception as e:
                with self.jobs_lock:
                    self.jobs[jid]["status"] = "failed"
                    self.jobs[jid]["error"] = str(e)
                    self.jobs[jid]["finished_at"] = time.time()
            finally:
                for p in (in_f, out_f):
                    if os.path.exists(p):
                        try:
                            os.remove(p)
                        except OSError:
                            pass

        threading.Thread(target=_bg, daemon=True).start()
        return jid

    def get_job(self, jid: str) -> Optional[Dict[str, Any]]:
        with self.jobs_lock:
            j = self.jobs.get(jid)
            if j is None:
                return None
            out = dict(j)
            end_t = out.get("finished_at", time.time())
            out["elapsed_s"] = round(end_t - out["started_at"], 2)
            return out

    # =======================================================================
    # TAB 1: ATLAS 3D ALL-ATOM PROTEIN SIMULATOR + LIVE OPENMM 8.6 AUDIT
    # =======================================================================
    def _init_atlas(self):
        self.atlas_ready = False
        self.atlas_catalog: List[Dict[str, Any]] = []
        ckpt_path = os.path.join(self.v30_dir, "atlas_dpsa", "ckpt_dpsa_atlas_300k.pt")
        npz_dir = os.path.join(self.v30_dir, "atlas_test_npz")
        if not os.path.exists(ckpt_path):
            print(f"[DPSA-Lab] ATLAS ckpt not found at {ckpt_path}", flush=True)
            return

        ck = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        centers = torch.as_tensor(ck["centers_1d"], dtype=torch.float32)
        self.atlas_s1 = GraphDPSAAtlasSemigroup(
            centers_1d=centers, sigma_1d=float(ck["sigma_1d"]),
            phys_dim=40, esm_dim=640, dim=192, depth=5, m_loc=16, k_anm=24, k_gnn_modes=8,
        ).to(self.device).eval()
        s1_sd = {k.replace(".ffn.3.", ".ffn.2."): v for k, v in ck["s1"].items()}
        self.atlas_s1.load_state_dict(s1_sd, strict=True)

        self.atlas_s2 = DPSAAtlasSE3AllAtomFlow(cond_dim=61, dim=160, depth=5, n_heads=4).to(self.device).eval()
        self.atlas_s2.load_state_dict(ck["s2"], strict=True)

        self.atlas_kin = AllAtomKinematics().to(self.device).eval()
        self.atlas_kin.load_state_dict(ck["kin"], strict=True)
        self.atlas_w1d_A = torch.expm1(centers.to(self.device))
        self.atlas_esm_cache_dir = os.path.join(self.v30_dir, "atlas_esm2_cache")
        self.atlas_npz_dir = npz_dir

        # Load DPSA v4.0 (49.22M Trainable + 148.90M Frozen ESM-2) if available
        self.atlas_v40_ready = False
        v40_ckpt = os.environ.get(
            "DPSA_V40_CKPT",
            os.path.join(self.v40_dir, "atlas_large_49m_final", "ckpt_dpsa_v40_atlas_large_49m.pt"),
        )
        if os.path.exists(v40_ckpt):
            ck4 = torch.load(v40_ckpt, map_location=self.device, weights_only=False)
            c4 = torch.as_tensor(ck4["centers_1d"], dtype=torch.float32)
            self.atlas_v40_s1 = GraphDPSAAtlasSemigroupLarge(
                centers_1d=c4, sigma_1d=float(ck4["sigma_1d"]),
                phys_dim=40, esm_dim=640, dim=384, edge_dim=64, depth=9, n_heads=8, m_loc=16, k_anm=24, k_gnn_modes=24, bridge_dim=96,
            ).to(self.device).eval()
            self.atlas_v40_s1.load_state_dict(ck4["s1"], strict=True)
            self.atlas_v40_s2 = DPSAAtlasSE3AllAtomFlowLarge(cond_dim=160, dim=384, depth=10, n_heads=8, n_pts=4).to(self.device).eval()
            self.atlas_v40_s2.load_state_dict(ck4["s2"], strict=True)
            self.atlas_v40_ready = True
            print("  [Tab 1] Loaded DPSA v4.0 Scaling (49.22M params, 1,112 ATLAS + 514 mdCATH)!", flush=True)

        # Load DPSA v5.0 OmniProt (77.98M Pure Physics, 0 Frozen ESM-2, 300-450 K Unified!) if available
        self.atlas_v50_ready = False
        v50_ckpt = os.environ.get(
            "DPSA_V50_CKPT",
            os.path.join(self.v50_dir, "omniprot_v50", "ckpt_dpsa_v50_omniprot_purephys.pt"),
        )
        if os.path.exists(v50_ckpt):
            ck5 = torch.load(v50_ckpt, map_location=self.device, weights_only=False)
            c5 = torch.as_tensor(ck5["centers_1d"], dtype=torch.float32)
            self.atlas_v50_s1 = GraphDPSAOmniprotSemigroupV5(
                centers_1d=c5, sigma_1d=float(ck5["sigma_1d"]),
                phys_dim=64, env_dim=4, dim=448, edge_dim=80, depth=10, n_heads=8, m_loc=24, k_anm=K_ANM_V50, k_gnn_modes=40, bridge_dim=128,
            ).to(self.device).eval()
            self.atlas_v50_s1.load_state_dict(ck5["s1"], strict=True)
            self.atlas_v50_s2 = DPSAOmniprotSE3AllAtomFlowV5(
                cond_dim=225, env_dim=4, dim=448, depth=12, n_heads=8, n_pts=6,
            ).to(self.device).eval()
            self.atlas_v50_s2.load_state_dict(ck5["s2"], strict=True)
            self.atlas_v50_w1d_A = torch.expm1(c5.to(self.device))
            self.atlas_v50_ready = True
            print("  [Tab 1] Loaded DPSA v5.0 OmniProt (77.98M Pure Physics, 0 Frozen ESM-2, 300-450 K)!", flush=True)

        if os.path.isdir(npz_dir):
            items = []
            for p in sorted(glob.glob(os.path.join(npz_dir, "*.npz"))):
                nm = os.path.splitext(os.path.basename(p))[0]
                try:
                    z = np.load(p, allow_pickle=True)
                    L = int(z["aa_idx"].shape[0])
                    ca = z["crys_a14"][:, 1, :]
                    rg0 = float(np.sqrt(np.mean(np.sum((ca - ca.mean(0)) ** 2, axis=-1))))
                    rmsf_m = float(np.mean(z["ref_rmsf"]))
                    items.append({
                        "id": nm,
                        "L": L,
                        "rg0_A": round(rg0, 2),
                        "gt_rmsf_mean_A": round(rmsf_m, 2),
                        "has_gt": True,
                    })
                except Exception:
                    continue
            items.sort(key=lambda x: (x["L"], x["id"]))
            self.atlas_catalog = items
        self.atlas_ready = True
        print(f"  [Tab 1] ATLAS-300K ready ({len(self.atlas_catalog)} unseen test proteins with 100 ns MD GT)", flush=True)

    def _load_atlas_protein(self, protein_id: Optional[str], custom_pdb: Optional[str], need_esm: bool = True):
        if custom_pdb and custom_pdb.strip():
            d = parse_custom_pdb_to_atlas_dict(custom_pdb, name="custom_pdb")
            seq = "".join(AA1[int(i)] for i in d["aa_idx"])
            esm_tok = self._embed_esm2_single(seq) if need_esm else np.zeros((len(seq), 1), dtype=np.float32)
            return d, esm_tok, False

        if not protein_id:
            protein_id = self.atlas_catalog[0]["id"] if self.atlas_catalog else "6d7y_A"
        npz_path = os.path.join(self.atlas_npz_dir, f"{protein_id}.npz")
        if not os.path.exists(npz_path):
            raise FileNotFoundError(f"ATLAS test protein '{protein_id}' not found.")
        z = np.load(npz_path, allow_pickle=True)
        d = {k: z[k] for k in z.files}
        # Remap extractor's 3-letter alphabetical aa_idx (ARNDCQ...) -> canonical AA1 order (ACDEFG...)!
        d["aa_idx"] = REMAP_AA3_TO_AA1[np.clip(d["aa_idx"].astype(np.int64), 0, 19)]
        if not need_esm:
            return d, np.zeros((len(d["aa_idx"]), 1), dtype=np.float32), True
        esm_cache = os.path.join(self.atlas_esm_cache_dir, f"{protein_id}_esm2.npy")
        if os.path.exists(esm_cache):
            esm_tok = np.load(esm_cache).astype(np.float32)
        else:
            seq = "".join(AA1[int(i)] for i in d["aa_idx"])
            esm_tok = self._embed_esm2_single(seq)
        return d, esm_tok, True

    def simulate_atlas(
        self,
        protein_id: Optional[str] = None,
        custom_pdb: Optional[str] = None,
        n_samples: int = 20,
        tau_ns: float = 100.0,
        polish: bool = True,
        seed: int = 42,
        model_version: str = "v50",
        temp_K: float = 300.0,
    ) -> Dict[str, Any]:
        if not self.atlas_ready:
            raise RuntimeError("ATLAS 3D engine not loaded.")
        n_samples = int(max(4, min(80, n_samples)))
        mv = str(model_version).lower()
        use_v50 = (mv in ("v50", "v5.0", "omniprot", "78m", "pure")) and self.atlas_v50_ready
        use_v40 = (not use_v50) and (mv in ("v40", "v4.0", "large", "49m", "v50", "v5.0", "omniprot")) and self.atlas_v40_ready
        temp_K = float(max(300.0, min(450.0, temp_K))) if use_v50 else 300.0
        tau_ns = float(max(5.0, min(300.0 if use_v50 else 100.0, tau_ns)))
        if use_v50:
            model_label = f"DPSA-OmniProt v5.0 (77.98M Pure Physics · 0 ESM-2 · {int(round(temp_K))} K)"
        elif use_v40:
            model_label = "DPSA-ATLAS v4.0 (49.22M + 148.9M ESM-2)"
        else:
            model_label = "DPSA-ATLAS v3.0 (3.15M + 148.9M ESM-2)"

        with self.gpu_lock:
            t0 = time.perf_counter()
            d, esm_tok, has_gt = self._load_atlas_protein(protein_id, custom_pdb, need_esm=(not use_v50))
            aa_idx_np = d["aa_idx"].astype(np.int64)
            L = len(aa_idx_np)
            crys_a14 = d["crys_a14"].astype(np.float32)
            crys_bb = torch.from_numpy(crys_a14[:, :4]).to(self.device)
            R0, t0_ca = bb_to_frames(crys_bb)
            aa_idx = torch.from_numpy(aa_idx_np).to(self.device)
            anm_vecs = torch.from_numpy(d["anm_vecs"].astype(np.float32)).to(self.device)
            anm_vals = torch.from_numpy(d["anm_vals"].astype(np.float32)).to(self.device)
            crys_chi = torch.from_numpy(d["crys_chi"].astype(np.float32)).to(self.device)
            chi_mask = torch.from_numpy(d["chi_mask"].astype(np.float32)).to(self.device)

            if use_v50:
                nbr_np = build_multiscale_graph_v50(
                    t0_ca.cpu().numpy(), d["gnm_diag"].astype(np.float32),
                    d["anm_vecs"].astype(np.float32), d["anm_vals"].astype(np.float32),
                )
                node_phys_np = build_node_physics_v50(
                    aa_idx_np, crys_a14[:, :4, :], d["crys_sasa"].astype(np.float32),
                    d["gnm_diag"].astype(np.float32), d["anm_vecs"].astype(np.float32), d["anm_vals"].astype(np.float32),
                )
                node_phys = torch.from_numpy(node_phys_np).to(self.device)
                nbr_idx = torch.from_numpy(nbr_np).to(self.device)
            else:
                node_phys_np, esm_np, nbr_np = _build_atlas_node_features(d, esm_tok)
                if use_v40:
                    nbr_np = build_multiscale_graph_v40(crys_a14[:, 1, :], d["gnm_diag"].astype(np.float32))
                node_phys = torch.from_numpy(node_phys_np).to(self.device)
                esm_t = torch.from_numpy(esm_np).to(self.device)
                nbr_idx = torch.from_numpy(nbr_np).to(self.device)

            kin_grid = (
                np.array([0.0, 10.0, 20.0, 40.0, 60.0, 80.0, 120.0, 160.0, 200.0, 240.0, 300.0], dtype=np.float32)
                if (use_v50 and (tau_ns > 100.0 or temp_K > 310.0))
                else KIN_TIMES_NS
            )

            torch.manual_seed(int(seed))
            with torch.no_grad():
                if use_v50:
                    inv_t = 380.0 / float(temp_K) - 1.0
                    t_lin = float(temp_K) / 380.0 - 1.0
                    is_at = float(np.clip((318.0 - temp_K) / 18.0, 0.0, 1.0))
                    c_env = torch.tensor([inv_t, inv_t * inv_t, t_lin, is_at], device=self.device, dtype=torch.float32)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                        h_r = self.atlas_v50_s1.encode_graph(node_phys, R0, t0_ca, nbr_idx, c_env)
                    h_rf = h_r.float()
                    p_tr = self.atlas_v50_s1.rollout_kinetics(h_rf, nbr_idx, c_env, kin_grid)
                    p_eq = p_tr[2:].mean(0)
                    mu_ca, B_modes, loc_std, s1_rmsf, h_br = self.atlas_v50_s1.predict_ensemble_moments(
                        h_rf, p_eq, R0, t0_ca, anm_vecs, anm_vals, c_env
                    )
                    cond_s2 = torch.cat([
                        node_phys, p_eq, chi_mask, s1_rmsf.unsqueeze(-1) / 3.0,
                        h_br, c_env.unsqueeze(0).expand(L, -1),
                    ], dim=-1)
                    w_1d_cur = self.atlas_v50_w1d_A
                elif use_v40:
                    inv_t = 380.0 / 300.0 - 1.0
                    c_env = torch.tensor([inv_t, inv_t * inv_t, 1.0], device=self.device, dtype=torch.float32)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                        h_r = self.atlas_v40_s1.encode_graph(node_phys, esm_t, R0, t0_ca, nbr_idx, c_env)
                    h_rf = h_r.float()
                    p_tr = self.atlas_v40_s1.rollout_kinetics(h_rf, nbr_idx, c_env, kin_grid)
                    p_eq = p_tr[2:].mean(0)
                    mu_ca, B_modes, loc_std, s1_rmsf, h_br = self.atlas_v40_s1.predict_ensemble_moments(
                        h_rf, p_eq, R0, t0_ca, anm_vecs, anm_vals, c_env
                    )
                    cond_s2 = torch.cat([node_phys, p_eq, chi_mask, s1_rmsf.unsqueeze(-1) / 3.0, loc_std, h_br], dim=-1)
                    w_1d_cur = self.atlas_w1d_A
                else:
                    h_r = self.atlas_s1.encode_graph(node_phys, esm_t, R0, t0_ca, nbr_idx)
                    p_tr = _atlas_rollout_kinetics(self.atlas_s1, h_r, nbr_idx, kin_grid)
                    p_eq = p_tr[2:].mean(0)
                    mu_ca, B_modes, loc_std, s1_rmsf = _atlas_predict_moments(
                        self.atlas_s1, h_r, p_eq, R0, t0_ca, anm_vecs, anm_vals
                    )
                    cond_s2 = torch.cat([node_phys, p_eq, chi_mask, s1_rmsf.unsqueeze(-1) / 3.0], dim=-1)
                    w_1d_cur = self.atlas_w1d_A

                # Explicit time-resolved displacement curve from Stage-1 semigroup
                pred_kin_mat = (p_tr * w_1d_cur.view(1, 1, -1)).sum(-1).cpu().numpy()
                pred_kin_mean = pred_kin_mat.mean(axis=1)
                tau_disp = float(np.interp(tau_ns, kin_grid, pred_kin_mean))
                eq_disp = float(pred_kin_mean[-1])
                amp_scale = 1.0 if tau_ns >= float(kin_grid[-1]) * 0.95 else float(np.clip(tau_disp / max(eq_disp, 1e-3), 0.35, 1.05))
                mu_tau = t0_ca + amp_scale * (mu_ca - t0_ca)

                dt = 1.0 / 16.0
                chunk = (16 if L <= 300 else 8) if use_v50 else ((24 if L <= 300 else 12) if use_v40 else (32 if L <= 350 else 16))
                R_list, t_list, c_list = [], [], []
                for si in range(0, n_samples, chunk):
                    Bc = min(chunk, n_samples - si)
                    t_cur = _atlas_sample_prior_ca(mu_tau, B_modes, loc_std, R0, Bc, amp_scale=amp_scale)
                    R_cur = torch.matmul(
                        R0.unsqueeze(0).expand(Bc, L, 3, 3),
                        rodrigues_exp(torch.randn(Bc, L, 3, device=self.device) * (0.25 * amp_scale)),
                    )
                    c_cur = wrap_angle(
                        crys_chi.unsqueeze(0).expand(Bc, L, 4) + torch.randn(Bc, L, 4, device=self.device) * 1.1
                    )
                    for k in range(16):
                        sv = torch.full((Bc,), (k + 0.5) * dt, device=self.device)
                        if use_v50:
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                                vt, vw, vc = self.atlas_v50_s2(R_cur, t_cur, c_cur, R0, t0_ca, crys_chi, mu_tau, cond_s2, c_env, nbr_idx, sv)
                            vt, vw, vc = vt.float(), vw.float(), vc.float()
                        elif use_v40:
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                                vt, vw, vc = self.atlas_v40_s2(R_cur, t_cur, c_cur, R0, t0_ca, crys_chi, mu_tau, cond_s2, c_env, nbr_idx, sv)
                            vt, vw, vc = vt.float(), vw.float(), vc.float()
                        else:
                            vt, vw, vc = self.atlas_s2(R_cur, t_cur, c_cur, R0, t0_ca, crys_chi, mu_tau, cond_s2, nbr_idx, sv)
                        t_cur = t_cur + dt * 5.0 * vt
                        R_cur = torch.matmul(R_cur, rodrigues_exp(dt * vw))
                        c_cur = wrap_angle(c_cur + dt * vc)
                    R_list.append(R_cur)
                    t_list.append(t_cur)
                    c_list.append(c_cur)

            R_all = torch.cat(R_list, dim=0)
            t_all = torch.cat(t_list, dim=0)
            c_all = torch.cat(c_list, dim=0)
            if polish:
                a14_t = _fast_peptide_polish(R_all, t_all, c_all, aa_idx, self.atlas_kin, n_steps=18)
            else:
                with torch.no_grad():
                    a14_t = self.atlas_kin(R_all, t_all, c_all, aa_idx.unsqueeze(0).expand(n_samples, L), use_peptide_oxygen=True)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - t0) * 1000.0
            a14_np = a14_t.cpu().numpy().astype(np.float32)

        ref_ca = crys_a14[:, 1, :]
        a14_al = _kabsch_align_a14(a14_np, ref_ca)
        pred_ca = a14_al[:, :, 1, :]
        pred_ca_mu = pred_ca.mean(axis=0, keepdims=True)
        pred_rmsf = np.sqrt(np.mean(np.sum((pred_ca - pred_ca_mu) ** 2, axis=-1), axis=0))
        pred_pw_rmsd = _pairwise_ca_rmsd(pred_ca)
        pred_rama_pts, pred_rama_fav, pred_rama_allow = _compute_rama_points(a14_al, aa_idx_np)

        # Keep up to 16 frames in the browser PDB payload so 3Dmol renders smoothly
        n_vis = min(n_samples, 16)
        vis_idx = np.linspace(0, n_samples - 1, n_vis, dtype=int)
        pred_pdb = _a14_to_multimodel_pdb(a14_al[vis_idx], aa_idx_np, bfactors=pred_rmsf)
        crys_pdb = _a14_to_multimodel_pdb(crys_a14[None], aa_idx_np, bfactors=np.zeros(L))

        out: Dict[str, Any] = {
            "protein_id": str(d.get("name", protein_id or "custom_pdb")),
            "model_label": model_label,
            "model_version": "v50" if use_v50 else ("v40" if use_v40 else "v30"),
            "temp_K": round(temp_K, 1),
            "frozen_esm2_params": 0 if use_v50 else 148899620,
            "L": L,
            "sequence": "".join(AA1[int(i)] for i in aa_idx_np),
            "n_samples": n_samples,
            "tau_ns": tau_ns,
            "polish": polish,
            "has_gt": has_gt and (temp_K <= 305.0),
            "latency_ms": round(latency_ms, 1),
            "pred_rmsf": [round(float(x), 3) for x in pred_rmsf],
            "pred_rmsf_mean_A": round(float(pred_rmsf.mean()), 3),
            "pred_pairwise_rmsd_A": round(pred_pw_rmsd, 3),
            "pred_rama_fav_pct": pred_rama_fav,
            "pred_rama_allow_pct": pred_rama_allow,
            "pred_rama_pts": pred_rama_pts,
            "kin_times_ns": [float(x) for x in kin_grid],
            "pred_kin_mean_A": [round(float(x), 3) for x in pred_kin_mean],
            "pred_pdb": pred_pdb,
            "crys_pdb": crys_pdb,
            "pred_pdb_single": _a14_to_multimodel_pdb(a14_al[0:1], aa_idx_np, bfactors=pred_rmsf),
        }

        if has_gt and (temp_K <= 305.0):
            gt_rmsf = d["ref_rmsf"].astype(np.float32)
            eq_a14 = d["eq_a14"].astype(np.float32)
            gt_al = _kabsch_align_a14(eq_a14, ref_ca)
            gt_pw_rmsd = _pairwise_ca_rmsd(gt_al[:, :, 1, :])
            gt_rama_pts, gt_rama_fav, gt_rama_allow = _compute_rama_points(gt_al, aa_idx_np)
            gt_vis_idx = np.linspace(0, gt_al.shape[0] - 1, n_vis, dtype=int)
            gt_pdb = _a14_to_multimodel_pdb(gt_al[gt_vis_idx], aa_idx_np, bfactors=gt_rmsf)

            kin_gt = d["kin_disp"].astype(np.float32)  # (3, 11, L)
            gt_kin_mean = kin_gt.mean(axis=(0, 2))
            tau_i = int(np.argmin(np.abs(KIN_TIMES_NS - min(tau_ns, 100.0))))
            if tau_i == 0:
                tau_i = 1
            pred_kin_at = pred_kin_mat[int(np.argmin(np.abs(kin_grid - KIN_TIMES_NS[tau_i])))]
            kin_r, kin_rho = _safe_corr(pred_kin_at, kin_gt[:, tau_i, :].mean(0))
            kin_mae = float(np.mean(np.abs(pred_kin_at - kin_gt[:, tau_i, :].mean(0))))
            rmsf_r, rmsf_rho = _safe_corr(pred_rmsf, gt_rmsf)
            rmsf_mae = float(np.mean(np.abs(pred_rmsf - gt_rmsf)))

            out.update({
                "gt_rmsf": [round(float(x), 3) for x in gt_rmsf],
                "gt_rmsf_mean_A": round(float(gt_rmsf.mean()), 3),
                "gt_pairwise_rmsd_A": round(gt_pw_rmsd, 3),
                "gt_rama_fav_pct": gt_rama_fav,
                "gt_rama_allow_pct": gt_rama_allow,
                "gt_rama_pts": gt_rama_pts,
                "gt_kin_mean_A": [round(float(x), 3) for x in gt_kin_mean],
                "gt_pdb": gt_pdb,
                "metrics": {
                    "rmsf_pearson_r": round(rmsf_r, 3),
                    "rmsf_spearman_rho": round(rmsf_rho, 3),
                    "rmsf_mae_A": round(rmsf_mae, 3),
                    "pw_rmsd_diff_A": round(abs(pred_pw_rmsd - gt_pw_rmsd), 3),
                    "kin_tau_pearson_r": round(kin_r, 3),
                    "kin_tau_spearman_rho": round(kin_rho, 3),
                    "kin_tau_mae_A": round(kin_mae, 3),
                },
            })
        return out

    def start_openmm_audit(self, pred_pdb: str, crys_pdb: Optional[str], md_steps: int = 1000, temp_K: float = 300.0) -> str:
        payload = {
            "pred_pdb": pred_pdb,
            "crys_pdb": crys_pdb,
            "md_steps": int(max(250, min(3000, md_steps))),
            "temp_K": float(max(250.0, min(450.0, temp_K))),
            "seed": 42,
        }
        return self._launch_worker_job(
            "openmm", self.openmm_py, payload,
            meta={"md_ps": round(payload["md_steps"] * 0.002, 2), "temp_K": payload["temp_K"]},
        )

    # =======================================================================
    # TAB 2: mdCATH-4704 THERMAL UNFOLDING & PHASE-SPACE SIMULATOR
    # =======================================================================
    def _init_mdcath(self):
        self.mdcath_ready = False
        self.mdcath_catalog: List[Dict[str, Any]] = []
        self.mdcath_models: Dict[str, Dict[str, Any]] = {}

        npz_path = os.path.join(self.mdcath_dir, "mdcath_4704_full.npz")
        esm_path = os.path.join(self.v10_dir, "mdcath4704_esm2_150m.npz")
        if not os.path.exists(npz_path):
            print(f"[DPSA-Lab] mdCATH data not found at {npz_path}", flush=True)
            return

        z = np.load(npz_path, allow_pickle=True)
        self.mc_rmsd = z["rmsd"]        # (112847, 320) nm
        self.mc_rg = z["rg"]            # (112847, 320) nm
        self.mc_dom_id = z["dom_id"]
        self.mc_temp_K = z["temp_K"]
        self.mc_rep_id = z["rep_id"]
        self.mc_dom_names = z["dom_names"]
        self.mc_dom_nres = z["dom_nres"]
        self.mc_dom_folds = z["dom_folds"]
        self.mc_dom_rg0_nm = z["dom_rg0_nm"]
        self.mc_seen_doms = z["seen_dom_idx"]
        self.mc_unseen_doms = z["unseen_dom_idx"]

        dom_struct80 = z["dom_struct80"].astype(np.float32)
        dom_struct144 = None
        pca_cache = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mdcath_esm2_pca64.npy")
        if os.path.exists(pca_cache):
            proj64 = np.load(pca_cache).astype(np.float32)
            dom_struct144 = np.concatenate([dom_struct80, proj64], axis=1).astype(np.float32)
        elif os.path.exists(esm_path):
            esm_z = np.load(esm_path, allow_pickle=True)
            esm_raw = esm_z[esm_z.files[0]].astype(np.float32)
            em = esm_raw[self.mc_seen_doms].mean(0)
            es = np.maximum(esm_raw[self.mc_seen_doms].std(0), 1e-4)
            en = (esm_raw - em) / es
            _, _, Vt = np.linalg.svd(en[self.mc_seen_doms], full_matrices=False)
            proj64 = (en @ Vt[:64].T).astype(np.float32)
            try:
                np.save(pca_cache, proj64)
            except OSError:
                pass
            dom_struct144 = np.concatenate([dom_struct80, proj64], axis=1).astype(np.float32)

        # Index all unseen trajectories by (dom_idx, temp_int)
        unseen_set = set(int(x) for x in self.mc_unseen_doms)
        self.mc_unseen_index: Dict[int, Dict[int, np.ndarray]] = {}
        for gi in range(len(self.mc_dom_id)):
            di = int(self.mc_dom_id[gi])
            if di in unseen_set:
                tk = int(round(float(self.mc_temp_K[gi])))
                self.mc_unseen_index.setdefault(di, {}).setdefault(tk, []).append(gi)
        for di in self.mc_unseen_index:
            for tk in self.mc_unseen_index[di]:
                self.mc_unseen_index[di][tk] = np.array(self.mc_unseen_index[di][tk], dtype=np.int64)

        # Build catalog of all 470 unseen domains
        for di in self.mc_unseen_doms:
            di_i = int(di)
            temps = sorted(self.mc_unseen_index.get(di_i, {}).keys())
            if not temps:
                continue
            self.mdcath_catalog.append({
                "dom_idx": di_i,
                "name": str(self.mc_dom_names[di_i]),
                "fold": str(self.mc_dom_folds[di_i]),
                "n_res": int(self.mc_dom_nres[di_i]),
                "rg0_A": round(float(self.mc_dom_rg0_nm[di_i]) * 10.0, 2),
                "temps_K": temps,
            })
        self.mdcath_catalog.sort(key=lambda x: (x["n_res"], x["name"]))

        # Load the 3 v3.0.0 CholFlow models onto GPU
        specs = [
            ("esm2_gnm", "DPSA-ESM2-GNM + CholFlow (5.29M)", "ckpt_DPSA_ESM2_GNM_CholFlow_s42.pt", dom_struct144),
            ("gnm", "DPSA-GNM + CholFlow (5.27M, Crystal Only)", "ckpt_DPSA_GNM_CholFlow_s42.pt", dom_struct80),
            ("thermodb", "DPSA-ThermoDB + CholFlow (5.04M, Exact DB)", "ckpt_DPSA_ThermoDB_CholFlow_s42.pt", dom_struct80),
        ]
        for key, label, fname, d_struct in specs:
            p = os.path.join(self.v30_dir, fname)
            if not os.path.exists(p) or d_struct is None:
                continue
            ck = torch.load(p, map_location=self.device, weights_only=False)
            m = int(ck["centers"].shape[0])
            s_dim = int(d_struct.shape[1])
            arch = ck["arch"]
            if arch == "thermodb":
                mod = DPSAThermoDBModel(
                    centers_8d=ck["centers"].to(self.device), sigma=float(ck["sigma"]),
                    struct_dim=s_dim, m=m, n_basis=20, rank=16, hidden=256, sharp_mult=0.90,
                ).to(self.device).eval()
            else:
                mod = DPSAGNMCRPSModel(
                    centers_8d=ck["centers"].to(self.device), sigma=float(ck["sigma"]),
                    struct_dim=s_dim, m=m, n_basis=20, rank=12, hidden=256, sharp_mult=0.90,
                ).to(self.device).eval()
            mod.load_state_dict(ck["model_state"], strict=True)

            gmm = Continuous2DGMMHead(m).to(self.device).eval()
            gmm.load_state_dict(ck["gmm_state"], strict=True)
            with torch.no_grad():
                gmm_mu_np = gmm.get_params()[0].detach().cpu().numpy()

            sf = CholeskyHellingerFlow2D(m=m, hidden=384, depth=6).to(self.device).eval()
            sf.load_state_dict(ck["flow_state"], strict=True)
            proto_u = ck["proto_u"].to(self.device)
            ord0 = torch.argsort(proto_u[:, 0])
            ord1 = torch.argsort(proto_u[:, 1])

            s_m = np.asarray(ck["s_m"], dtype=np.float32)
            s_s = np.maximum(np.asarray(ck["s_s"], dtype=np.float32), 1e-4)
            ds_norm = torch.from_numpy((d_struct - s_m) / s_s).to(self.device)
            self.mdcath_models[key] = {
                "label": label,
                "arch": arch,
                "mod": mod,
                "gmm": gmm,
                "gmm_mu_np": gmm_mu_np,
                "sf": sf,
                "proto_u": proto_u,
                "ord0": ord0,
                "ord1": ord1,
                "ds_norm": ds_norm,
                "fm": ck["fm"].to(self.device).float(),
                "fs": ck["fs"].to(self.device).float(),
            }
        self.mdcath_ready = len(self.mdcath_models) > 0
        print(f"  [Tab 2] mdCATH-4704 ready ({len(self.mdcath_catalog)} unseen domains, {len(self.mdcath_models)} models)", flush=True)

    def _make_x0_norm(self, dom_idx: int, idxs: np.ndarray, fm: torch.Tensor, fs: torch.Tensor) -> torch.Tensor:
        r0 = torch.from_numpy(self.mc_rmsd[idxs, 0].astype(np.float32)).to(self.device)
        g0 = torch.from_numpy(self.mc_rg[idxs, 0].astype(np.float32)).to(self.device)
        rg0 = max(float(self.mc_dom_rg0_nm[dom_idx]), 0.40)
        fl = 0.20 * (float(self.mc_dom_nres[dom_idx]) ** 0.588)
        r_rg = r0 / rg0
        g_rl = g0 / rg0
        f8 = torch.stack([
            r_rg, r0 / fl, torch.log1p(4.0 * r_rg.clamp(min=0)), g_rl,
            torch.log(g_rl.clamp(0.3, 5.0)), (g0 - rg0) / fl,
            torch.exp(-r_rg.clamp(min=0) / 0.30), r_rg * g_rl,
        ], dim=-1)
        f8 = torch.nan_to_num(f8, nan=0.0, posinf=10.0, neginf=-10.0)
        return (f8 - fm) / fs

    def _sample_cholflow(self, mb: Dict[str, Any], p_batch: torch.Tensor, mc: int, use_sobol: bool, seed: int) -> np.ndarray:
        """Sample (B, mc, 2) normalized (RMSD/Rg0, Rg/Rg0) from strictly Markovian CholeskyHellingerFlow2D."""
        sf = mb["sf"]
        B = p_batch.shape[0]
        cond, mu, L = sf.make_cond(p_batch.float(), mb["proto_u"], mb["ord0"], mb["ord1"])
        cond_r = cond.unsqueeze(1).expand(B, mc, -1).reshape(B * mc, -1)
        mu_r = mu.unsqueeze(1).expand(B, mc, -1).reshape(B * mc, 2)
        L_r = L.unsqueeze(1).expand(B, mc, 2, 2).reshape(B * mc, 2, 2)
        torch.manual_seed(int(seed))
        if use_sobol:
            eng = torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=int(seed))
            u0 = eng.draw(mc).numpy().clip(1e-4, 1.0 - 1e-4)
            z_qmc = torch.from_numpy(norm.ppf(u0).astype(np.float32)).to(self.device)
            ang = torch.rand(B, device=self.device) * (2.0 * math.pi)
            ca, sa = torch.cos(ang), torch.sin(ang)
            R2 = torch.stack([torch.stack([ca, -sa], -1), torch.stack([sa, ca], -1)], -2)
            eps = torch.einsum("nij,mj->nmi", R2, z_qmc).reshape(B * mc, 2)
        else:
            eps = torch.randn(B * mc, 2, device=self.device)
        u = mu_r + torch.einsum("bij,bj->bi", L_r, eps)
        dt = 1.0 / 24.0
        for k in range(24):
            s0 = torch.full((B * mc,), k * dt, device=self.device)
            sm = torch.full((B * mc,), (k + 0.5) * dt, device=self.device)
            v0 = torch.einsum("bij,bj->bi", L_r, sf.forward_vel(u, s0, cond_r, mu_r, L_r))
            vm = torch.einsum("bij,bj->bi", L_r, sf.forward_vel(u + 0.5 * dt * v0, sm, cond_r, mu_r, L_r))
            u = u + dt * vm
        ys = from_sqrt_obs2d(u).view(B, mc, 2).cpu().numpy()
        return ys

    def simulate_mdcath(
        self,
        dom_idx: Optional[int] = None,
        temp_K: float = 379.0,
        horizon_ns: float = 300.0,
        model_key: str = "esm2_gnm",
        sampler: str = "sobol_qmc64",
        seed: int = 42,
    ) -> Dict[str, Any]:
        if not self.mdcath_ready:
            raise RuntimeError("mdCATH thermal engine not loaded.")
        if model_key not in self.mdcath_models:
            model_key = next(iter(self.mdcath_models.keys()))
        mb = self.mdcath_models[model_key]

        if dom_idx is None or int(dom_idx) not in self.mc_unseen_index:
            dom_idx = self.mdcath_catalog[len(self.mdcath_catalog) // 3]["dom_idx"]
        dom_idx = int(dom_idx)
        temp_K = float(max(300.0, min(460.0, temp_K)))
        horizon_ns = float(max(20.0, min(315.0, horizon_ns)))

        sampler_map = {
            "sobol_qmc64": (64, True),
            "sobol_qmc32": (32, True),
            "iid_mc32": (32, False),
            "iid_mc128": (128, False),
        }
        mc, use_sobol = sampler_map.get(sampler, (64, True))
        rg0_nm = max(float(self.mc_dom_rg0_nm[dom_idx]), 0.40)
        rg0_A = rg0_nm * 10.0

        t_avail = sorted(self.mc_unseen_index[dom_idx].keys())
        nearest_T = min(t_avail, key=lambda x: abs(x - temp_K))
        exact_T_match = abs(nearest_T - temp_K) <= 3.0
        gt_idxs = self.mc_unseen_index[dom_idx][nearest_T]

        time_grid = np.linspace(0.0, horizon_ns, 25, dtype=np.float32)
        gt_frames = np.clip(np.round(time_grid).astype(int), 0, 319)

        with self.gpu_lock, torch.no_grad():
            t0 = time.perf_counter()
            mod = mb["mod"]
            s_vec = mb["ds_norm"][dom_idx : dom_idx + 1]
            inv_t = torch.tensor([380.0 / temp_K - 1.0], device=self.device, dtype=torch.float32)
            x0_n = self._make_x0_norm(dom_idx, gt_idxs, mb["fm"], mb["fs"])
            p0 = mod.encode_phi(x0_n).mean(0, keepdim=True).double()  # (1, m)

            db_res = None
            dG_kT = None
            if mb["arch"] == "thermodb":
                Q64, pi64, *_ = mod.get_Q_and_thermo(s_vec, inv_t, double_prec=True)
                flux = pi64.unsqueeze(-1) * Q64
                db_res = float((flux - flux.transpose(-1, -2)).abs().max().item())
                # Free energy ΔG = -ln(P_unfold / P_fold) at equilibrium
                w_r = torch.from_numpy(mb["gmm_mu_np"][:, 0]).to(self.device, dtype=torch.float64) * rg0_A
                p_unf_eq = float(pi64[0, w_r > 5.0].sum().item())
                p_unf_eq = min(max(p_unf_eq, 1e-6), 1.0 - 1e-6)
                dG_kT = float(-math.log(p_unf_eq / (1.0 - p_unf_eq)))
            else:
                Q64 = mod.get_Q(s_vec, inv_t, double_prec=True)

            # Exact Chapman-Kolmogorov semigroup consistency check in fp64
            P1 = torch.linalg.matrix_exp(Q64 * 8.0)
            P2 = torch.linalg.matrix_exp(Q64 * 12.0)
            P12 = torch.linalg.matrix_exp(Q64 * 20.0)
            ck_err = float((torch.bmm(P1, P2) - P12).abs().max().item())

            # Propagate along 25-point time grid via exact matrix_exp!
            taus = torch.from_numpy(time_grid / 10.0).to(self.device, dtype=torch.float64)
            exps = torch.linalg.matrix_exp(Q64 * taus.view(-1, 1, 1))  # (25, m, m)
            p_traj = torch.einsum("ij,tjk->tk", p0, exps)  # (25, m)
            obs_mean = p_traj.cpu().numpy() @ mb["gmm_mu_np"]
            pred_rmsd_curve = (obs_mean[:, 0] * rg0_A).astype(np.float64)
            pred_rg_curve = (obs_mean[:, 1] * rg0_A).astype(np.float64)

            # Sample CholFlow at every 3rd timepoint for smooth 10-90% uncertainty envelope + dense end window!
            band_idx = np.array([0, 3, 6, 9, 12, 15, 18, 21, 24], dtype=int)
            ys_band = self._sample_cholflow(mb, p_traj[band_idx], mc=32, use_sobol=use_sobol, seed=seed)
            r_lo_sub = np.percentile(ys_band[:, :, 0] * rg0_A, 10, axis=1)
            r_hi_sub = np.percentile(ys_band[:, :, 0] * rg0_A, 90, axis=1)
            g_lo_sub = np.percentile(ys_band[:, :, 1] * rg0_A, 10, axis=1)
            g_hi_sub = np.percentile(ys_band[:, :, 1] * rg0_A, 90, axis=1)
            pred_rmsd_lo = np.interp(time_grid, time_grid[band_idx], r_lo_sub)
            pred_rmsd_hi = np.interp(time_grid, time_grid[band_idx], r_hi_sub)
            pred_rg_lo = np.interp(time_grid, time_grid[band_idx], g_lo_sub)
            pred_rg_hi = np.interp(time_grid, time_grid[band_idx], g_hi_sub)

            # Sample dense 2D distribution over last 35% of horizon (matching benchmark end window)
            end_p = p_traj[16:]  # 9 points across 0.67..1.0 * horizon_ns
            ys_end = self._sample_cholflow(mb, end_p, mc=mc, use_sobol=use_sobol, seed=seed + 7)
            pred_end_r = (ys_end[:, :, 0] * rg0_A).reshape(-1)
            pred_end_g = (ys_end[:, :, 1] * rg0_A).reshape(-1)
            # Blend final points with CholFlow expectation (matching v3.0 evaluation)
            pred_rmsd_curve[-1] = float(np.mean(ys_end[-1, :, 0] * rg0_A))
            pred_rg_curve[-1] = float(np.mean(ys_end[-1, :, 1] * rg0_A))

            # 5-temperature thermal melting scan across [320, 348, 379, 413, 450] K
            melt_temps = [320, 348, 379, 413, 450]
            melt_pred_r, melt_pred_pu, melt_gt_r, melt_gt_pu = [], [], [], []
            inv_t5 = torch.tensor([380.0 / float(tv) - 1.0 for tv in melt_temps], device=self.device, dtype=torch.float32)
            Q5 = mod.get_Q(s_vec.expand(5, -1), inv_t5, double_prec=True)
            P5 = torch.linalg.matrix_exp(Q5 * (horizon_ns / 10.0))
            p5_end = torch.bmm(p0.expand(5, -1).unsqueeze(1), P5).squeeze(1)
            ys5 = self._sample_cholflow(mb, p5_end, mc=32, use_sobol=True, seed=seed + 13)
            for ti, tv in enumerate(melt_temps):
                pr_r_s = ys5[ti, :, 0] * rg0_A
                melt_pred_r.append(round(float(pr_r_s.mean()), 3))
                melt_pred_pu.append(round(float((pr_r_s > 5.0).mean()), 3))
                if tv in self.mc_unseen_index[dom_idx]:
                    gi_t = self.mc_unseen_index[dom_idx][tv]
                    fr_end = int(np.clip(round(horizon_ns), 0, 319))
                    gt_r_end = self.mc_rmsd[gi_t, max(0, fr_end - 40) : fr_end + 1] * 10.0
                    melt_gt_r.append(round(float(gt_r_end.mean()), 3))
                    melt_gt_pu.append(round(float((gt_r_end > 5.0).mean()), 3))
                else:
                    melt_gt_r.append(None)
                    melt_gt_pu.append(None)

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - t0) * 1000.0

        # Real MD Ground Truth trajectories & 2D histogram
        gt_r_reps = self.mc_rmsd[gt_idxs][:, gt_frames] * 10.0  # (n_rep, 25)
        gt_g_reps = self.mc_rg[gt_idxs][:, gt_frames] * 10.0
        gt_r_mean = gt_r_reps.mean(axis=0)
        gt_g_mean = gt_g_reps.mean(axis=0)

        fr_lo = int(np.clip(round(horizon_ns * 0.65), 0, 310))
        fr_hi = int(np.clip(round(horizon_ns), fr_lo + 1, 319))
        gt_end_r = (self.mc_rmsd[gt_idxs, fr_lo : fr_hi + 1] * 10.0).reshape(-1)
        gt_end_g = (self.mc_rg[gt_idxs, fr_lo : fr_hi + 1] * 10.0).reshape(-1)

        # Shared 2D histogram grid (24 x 20) in Angstroms for crisp side-by-side contour/heatmap
        r_max = float(max(np.percentile(pred_end_r, 99), np.percentile(gt_end_r, 99), 6.0) * 1.12)
        g_min = float(min(np.percentile(pred_end_g, 1), np.percentile(gt_end_g, 1), rg0_A * 0.85) * 0.94)
        g_max = float(max(np.percentile(pred_end_g, 99), np.percentile(gt_end_g, 99), rg0_A * 1.25) * 1.06)
        r_edges = np.linspace(0.0, r_max, 25)
        g_edges = np.linspace(g_min, g_max, 21)
        H_pred, _, _ = np.histogram2d(pred_end_r, pred_end_g, bins=[r_edges, g_edges])
        H_gt, _, _ = np.histogram2d(gt_end_r, gt_end_g, bins=[r_edges, g_edges])
        P_2d = (H_pred + 1e-6) / (H_pred.sum() + 1e-6 * H_pred.size)
        Q_2d = (H_gt + 1e-6) / (H_gt.sum() + 1e-6 * H_gt.size)
        M_2d = 0.5 * (P_2d + Q_2d)
        jsd_2d = float(0.5 * np.sum(P_2d * np.log(P_2d / M_2d)) + 0.5 * np.sum(Q_2d * np.log(Q_2d / M_2d)))
        w1_A = float(wasserstein_distance(pred_end_r, gt_end_r))

        return {
            "dom_idx": dom_idx,
            "name": str(self.mc_dom_names[dom_idx]),
            "fold": str(self.mc_dom_folds[dom_idx]),
            "n_res": int(self.mc_dom_nres[dom_idx]),
            "rg0_A": round(rg0_A, 2),
            "temp_K": temp_K,
            "horizon_ns": horizon_ns,
            "model_key": model_key,
            "model_label": mb["label"],
            "sampler": sampler,
            "gt_temp_K": nearest_T,
            "exact_gt_temp": exact_T_match,
            "n_gt_reps": int(len(gt_idxs)),
            "latency_ms": round(latency_ms, 2),
            "times_ns": [round(float(x), 1) for x in time_grid],
            "pred_rmsd_mean": [round(float(x), 3) for x in pred_rmsd_curve],
            "pred_rmsd_lo": [round(float(x), 3) for x in pred_rmsd_lo],
            "pred_rmsd_hi": [round(float(x), 3) for x in pred_rmsd_hi],
            "pred_rg_mean": [round(float(x), 3) for x in pred_rg_curve],
            "pred_rg_lo": [round(float(x), 3) for x in pred_rg_lo],
            "pred_rg_hi": [round(float(x), 3) for x in pred_rg_hi],
            "gt_rmsd_mean": [round(float(x), 3) for x in gt_r_mean],
            "gt_rg_mean": [round(float(x), 3) for x in gt_g_mean],
            "gt_rmsd_reps": [[round(float(v), 3) for v in row] for row in gt_r_reps[:5]],
            "gt_rg_reps": [[round(float(v), 3) for v in row] for row in gt_g_reps[:5]],
            "density_2d": {
                "r_edges": [round(float(x), 2) for x in r_edges],
                "g_edges": [round(float(x), 2) for x in g_edges],
                "H_pred": np.round(H_pred / max(H_pred.max(), 1e-6), 4).tolist(),
                "H_gt": np.round(H_gt / max(H_gt.max(), 1e-6), 4).tolist(),
            },
            "melting": {
                "temps_K": melt_temps,
                "pred_rmsd_A": melt_pred_r,
                "gt_rmsd_A": melt_gt_r,
                "pred_p_unfold": melt_pred_pu,
                "gt_p_unfold": melt_gt_pu,
            },
            "metrics": {
                "rmsd_mae_A": round(float(np.mean(np.abs(pred_rmsd_curve - gt_r_mean))), 3),
                "end_rmsd_mae_A": round(float(abs(pred_end_r.mean() - gt_end_r.mean())), 3),
                "rg_mae_A": round(float(np.mean(np.abs(pred_rg_curve - gt_g_mean))), 3),
                "w1_A": round(w1_A, 3),
                "jsd_2d": round(jsd_2d, 5),
                "ck_error": f"{ck_err:.2e}",
                "db_residual": f"{db_res:.2e}" if db_res is not None else "N/A (Non-eq)",
                "dG_kT": round(dG_kT, 2) if dG_kT is not None else None,
            },
        }

    # =======================================================================
    # TAB 3: POLYMER 3D SELF-ASSEMBLY + INVERSE DESIGN + LIVE PYGAMD 3D DPD GT
    # =======================================================================
    def _init_polymer(self):
        self.poly_model = PolymerWorldModel()
        self.poly_ood_presets: Dict[str, Dict[str, Any]] = {}
        ood_dir = os.path.join(self.poly_dir, "data_v3_ood")
        if os.path.isdir(ood_dir):
            for p in sorted(glob.glob(os.path.join(ood_dir, "*_s0.npz"))):
                nm = os.path.basename(p).replace("test_OOD_", "").replace("_s0.npz", "")
                try:
                    d = np.load(p, allow_pickle=True)
                    sa = d["stages_alpha"]
                    alphas_ab = [round(float(sa[i, 0, 1]), 1) for i in range(len(sa))]
                    self.poly_ood_presets[nm] = {
                        "id": nm,
                        "npz_path": p,
                        "L": float(d["L"]),
                        "alphas_ab": alphas_ab,
                        "poly_types": d["poly_types"].astype(int).tolist(),
                        "poly_edges": d["poly_edges"].astype(int).tolist(),
                        "mol_frac": float(d["mol_frac"]),
                        "add_type": int(d["add_type"]),
                        "add_len": int(d["add_len"]),
                    }
                except Exception:
                    continue
        print(f"  [Tab 3] Polymer DPSA-v3.1 ready ({len(self.poly_ood_presets)} precomputed PyGAMD OOD GT suites)", flush=True)

    def _build_polymer_topo(self, cfg: Dict[str, Any]) -> PolymerTopology:
        if cfg.get("ood_preset") and cfg["ood_preset"] in self.poly_ood_presets:
            pr = self.poly_ood_presets[cfg["ood_preset"]]
            return PolymerTopology(
                name=f"OOD_{pr['id']}",
                poly_types=pr["poly_types"],
                poly_edges=[(int(u), int(v)) for u, v in pr["poly_edges"]],
                mol_frac=pr["mol_frac"],
                add_type=pr["add_type"],
                add_len=pr["add_len"],
            )
        if "poly_types" in cfg and "poly_edges" in cfg:
            return PolymerTopology(
                name=str(cfg.get("name", "CustomGraph")),
                poly_types=[int(x) for x in cfg["poly_types"]],
                poly_edges=[(int(u), int(v)) for u, v in cfg["poly_edges"]],
                mol_frac=float(cfg.get("mol_frac", 1.0)),
                add_type=int(cfg.get("add_type", -1)),
                add_len=int(cfg.get("add_len", 1)),
            )
        kind = str(cfg.get("topology", "ring"))
        kw: Dict[str, Any] = {}
        if cfg.get("n_a") is not None:
            kw["n_a"] = int(cfg["n_a"])
            kw["arm_a"] = int(cfg["n_a"])
            kw["n_backbone"] = int(cfg["n_a"])
        if cfg.get("n_b") is not None:
            kw["n_b"] = int(cfg["n_b"])
            kw["arm_b"] = int(cfg["n_b"])
            kw["tooth_len"] = max(1, int(cfg["n_b"]))
        if cfg.get("n_c") is not None:
            kw["n_c"] = int(cfg["n_c"])
        if cfg.get("mol_frac") is not None:
            kw["mol_frac"] = float(cfg["mol_frac"])
        return PolymerTopology.from_preset(kind, **kw)

    def _load_ood_gt(self, preset_id: str) -> Optional[Dict[str, Any]]:
        if preset_id not in self.poly_ood_presets:
            return None
        pr = self.poly_ood_presets[preset_id]
        base = pr["npz_path"].replace("_s0.npz", "")
        segs, bss = [], []
        last_phi, f_sp = None, None
        for si in range(3):
            p = f"{base}_s{si}.npz"
            if not os.path.exists(p):
                continue
            d = np.load(p, allow_pickle=True)
            phi = d["phi_AB"]
            bs = d["b_stretch"]
            f_sp = d["f_species"].astype(np.float64)
            denom = float(max(1e-4, 1.0 - np.sum(f_sp * f_sp)))
            pA, pB = phi[..., 0].astype(np.float64), phi[..., 1].astype(np.float64)
            pC = np.clip(1.0 - pA - pB, 0.0, 1.0)
            segs.append((pA.var((1, 2, 3)) + pB.var((1, 2, 3)) + pC.var((1, 2, 3))) / denom)
            bss.append(bs.mean((1, 2, 3)))
            if si == 0:
                last_phi = phi[-1]
        if not segs or last_phi is None or f_sp is None:
            return None
        gt_seg = np.mean(segs, axis=0)
        gt_bs = np.mean(bss, axis=0)
        G = last_phi.shape[0]
        mid = G // 2
        has_c = float(f_sp[2]) > 0.01
        vox_a, vox_b, vox_c = [], [], []
        step = 1 if G <= 16 else 2
        for ix in range(0, G, step):
            for iy in range(0, G, step):
                for iz in range(0, G, step):
                    a_v = float(last_phi[ix, iy, iz, 0])
                    b_v = float(last_phi[ix, iy, iz, 1])
                    c_v = max(0.0, 1.0 - a_v - b_v)
                    if a_v > float(f_sp[0]) + 0.14:
                        vox_a.append([ix, iy, iz, round(a_v, 2)])
                    elif b_v > float(f_sp[1]) + 0.14:
                        vox_b.append([ix, iy, iz, round(b_v, 2)])
                    elif has_c and c_v > float(f_sp[2]) + 0.14:
                        vox_c.append([ix, iy, iz, round(c_v, 2)])
        return {
            "source": f"Precomputed Real PyGAMD OOD GT ({len(segs)} seeds, L={int(pr['L'])})",
            "L": pr["L"],
            "G": G,
            "n_beads": int(round(3.0 * (pr["L"] ** 3))),
            "gt_seg": [round(float(x), 5) for x in gt_seg],
            "gt_bond_stretch": [round(float(x), 5) for x in gt_bs],
            "slice_xy_A": np.round(last_phi[:, :, mid, 0], 3).tolist(),
            "slice_xz_A": np.round(last_phi[:, mid, :, 0], 3).tolist(),
            "slice_yz_A": np.round(last_phi[mid, :, :, 0], 3).tolist(),
            "voxels_A": vox_a[:2500],
            "voxels_B": vox_b[:2500],
            "voxels_C": vox_c[:1500],
        }

    def simulate_polymer(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        topo = self._build_polymer_topo(cfg)
        an = analyze_graph_rpa(topo)
        mode = str(cfg.get("mode", "forward"))

        inv_res = None
        if mode == "inverse":
            tgt = tuple(float(x) for x in cfg.get("target_seg", [0.22, 0.08, 0.18]))
            sw = float(cfg.get("stress_weight", 0.0))
            inv_res = self.poly_model.inverse_design_3stage(topo, target_seg=tgt, stress_weight=sw)
            alphas_ab = inv_res["optimal_alphas_ab"]
        elif cfg.get("ood_preset") and cfg["ood_preset"] in self.poly_ood_presets and not cfg.get("override_alphas"):
            alphas_ab = self.poly_ood_presets[cfg["ood_preset"]]["alphas_ab"]
        else:
            alphas_ab = [float(a) for a in cfg.get("alphas_ab", [64.0, 30.0, 52.0])]

        sim = self.poly_model.simulate_3stage(topo, alphas_ab=alphas_ab)
        odt = self.poly_model.scan_odt(topo)

        out: Dict[str, Any] = {
            "mode": mode,
            "topology_spec": {
                "name": topo.name,
                "poly_types": topo.poly_types,
                "poly_edges": [list(e) for e in topo.poly_edges],
                "mol_frac": topo.mol_frac,
                "add_type": topo.add_type,
                "add_len": topo.add_len,
            },
            "rpa": {k: v for k, v in an.items() if not k.startswith("_")},
            "sim": sim,
            "odt": odt,
            "inverse": inv_res,
            "steps_axis": [i * 500 for i in range(len(sim["segregation"]))],
        }
        if cfg.get("ood_preset") and not cfg.get("override_alphas") and mode == "forward":
            gt = self._load_ood_gt(cfg["ood_preset"])
            if gt is not None:
                pred_s = np.array(sim["segregation"], dtype=np.float64)
                gt_s = np.array(gt["gt_seg"], dtype=np.float64)
                n_cmp = min(len(pred_s), len(gt_s))
                pred_b = np.array(sim["bond_stretch"], dtype=np.float64)
                gt_b = np.array(gt["gt_bond_stretch"], dtype=np.float64)
                gt["seg_mae"] = round(float(np.mean(np.abs(pred_s[:n_cmp] - gt_s[:n_cmp]))), 4)
                gt["bs_mae"] = round(float(np.mean(np.abs(pred_b[:n_cmp] - gt_b[:n_cmp]))), 4)
                out["precomputed_gt"] = gt
        return out

    def start_pygamd_gt(self, cfg: Dict[str, Any]) -> str:
        topo = self._build_polymer_topo(cfg)
        alphas_ab = [float(a) for a in cfg.get("alphas_ab", [64.0, 30.0, 52.0])]
        L_box = float(cfg.get("L", 12.0))
        L_box = 16.0 if L_box >= 15.0 else 12.0
        payload = {
            "name": topo.name,
            "poly_types": topo.poly_types,
            "poly_edges": [list(e) for e in topo.poly_edges],
            "mol_frac": topo.mol_frac,
            "add_type": topo.add_type,
            "add_len": topo.add_len,
            "alphas_ab": alphas_ab,
            "L": L_box,
            "total_steps": 20000,
            "warmup_steps": 1000,
            "seed": int(cfg.get("seed", 42)),
        }
        return self._launch_worker_job(
            "pygamd", self.pygamd_py, payload,
            meta={"name": topo.name, "L": L_box, "n_beads": int(round(3.0 * L_box ** 3)), "alphas_ab": alphas_ab},
        )

    # =======================================================================
    # TAB 4: ZERO-CRYSTAL SEQUENCE MUTATION STABILITY LAB (MEGASCALE WET-LAB GT)
    # =======================================================================
    def _init_seqmut(self):
        self.seqmut_ready = False
        self.seqmut_catalog: List[Dict[str, Any]] = []
        self.seqmut_wt_db: Dict[str, Dict[str, Any]] = {}
        self.seqmut_cache: Dict[str, Dict[str, Any]] = {}

        ckpt_path = os.path.join(self.v30_dir, "seqgraph_1k_ddg", "ckpt_seq_graph_dpsa_v4_1k.pt")
        csv_te = os.path.join(self.v10_dir, "wetlab", "megascale_test.csv")
        if not os.path.exists(ckpt_path):
            print(f"[DPSA-Lab] SeqGraph-v4 ckpt not found at {ckpt_path}", flush=True)
            return

        ck = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        centers = torch.as_tensor(ck["centers_1d"], dtype=torch.float32)
        self.seq_model = SeqGraphDPSAv4_1K(
            centers_1d=centers, sigma_1d=float(ck["sigma_1d"]),
            esm_dim=640, hidden=224, m_loc=16, n_heads=4,
        ).to(self.device).eval()
        self.seq_model.load_state_dict(ck["model"], strict=True)

        # Parse all 51 strictly unseen wet-lab MegaScale proteins & their single-point mutants!
        if os.path.exists(csv_te):
            wt_seqs: Dict[str, str] = {}
            raw_rows: List[Tuple[str, str, str, float]] = []
            with open(csv_te, "r", encoding="utf-8") as f:
                rdr = csv.DictReader(f)
                for row in rdr:
                    wn = (row.get("WT_name") or "").strip()
                    mt = (row.get("mut_type") or "").strip()
                    seq = (row.get("aa_seq") or "").strip()
                    ddg_s = (row.get("ddG_ML") or "").strip()
                    if not wn or not seq or len(seq) > 200:
                        continue
                    if mt.lower() == "wt":
                        wt_seqs[wn] = seq
                        continue
                    if not mt or not ddg_s or ":" in mt or "ins" in mt or "del" in mt:
                        continue
                    if len(mt) >= 3 and mt[0].isalpha() and mt[-1].isalpha() and mt[1:-1].isdigit():
                        try:
                            ddg_v = float(ddg_s)
                        except ValueError:
                            continue
                        if not math.isfinite(ddg_v):
                            continue
                        w_aa, pos, m_aa = mt[0], int(mt[1:-1]) - 1, mt[-1]
                        if 0 <= pos < len(seq) and seq[pos] == m_aa:
                            if wn not in wt_seqs:
                                wt_seqs[wn] = seq[:pos] + w_aa + seq[pos + 1 :]
                            raw_rows.append((wn, mt, seq, ddg_v))

            mut_rows: Dict[str, List[Dict[str, Any]]] = {}
            for wn, mt, seq, ddg_v in raw_rows:
                wseq = wt_seqs.get(wn)
                if not wseq or len(seq) != len(wseq):
                    continue
                w_aa, pos, m_aa = mt[0], int(mt[1:-1]) - 1, mt[-1]
                if 0 <= pos < len(wseq) and wseq[pos] == w_aa and seq[pos] == m_aa:
                    mut_rows.setdefault(wn, []).append({
                        "mut": mt, "pos": pos, "w_aa": w_aa, "m_aa": m_aa, "ddG_ML": round(ddg_v, 4),
                    })
            for wn, mlist in sorted(mut_rows.items()):
                if len(mlist) < 10:
                    continue
                wseq = wt_seqs[wn]
                mut_map = {(m["pos"], m["m_aa"]): m["ddG_ML"] for m in mlist}
                self.seqmut_wt_db[wn] = {
                    "wt_name": wn,
                    "seq": wseq,
                    "L": len(wseq),
                    "mutants": mlist,
                    "mut_map": mut_map,
                }
                self.seqmut_catalog.append({
                    "wt_name": wn,
                    "L": len(wseq),
                    "n_mutants": len(mlist),
                })
            self.seqmut_catalog.sort(key=lambda x: (-x["n_mutants"], x["wt_name"]))

        self.seqmut_ready = True
        print(f"  [Tab 4] SeqGraph-DPSA-v4-1K ready ({len(self.seqmut_catalog)} unseen wet-lab MegaScale proteins)", flush=True)

    @torch.no_grad()
    def _get_wt_profile(self, seq: str) -> Dict[str, Any]:
        if seq in self.seqmut_cache:
            return self.seqmut_cache[seq]
        tok, mlm = self._ensure_esm2()
        L = len(seq)
        L_MAX = 200
        enc = tok(seq, return_tensors="pt").to(self.device)
        hs = mlm.esm(**enc).last_hidden_state[0, 1 : 1 + L].float()

        # Full masked-marginal ESM-2 LLR table (L, vocab) in 1 batched pass!
        mask_id = tok.mask_token_id
        inp_rep = enc["input_ids"].repeat(L, 1)
        for p_i in range(L):
            inp_rep[p_i, p_i + 1] = mask_id
        lprobs_list = []
        for s in range(0, L, 64):
            sub_inp = inp_rep[s : s + 64]
            logits = mlm(input_ids=sub_inp).logits
            ar = torch.arange(sub_inp.shape[0], device=self.device)
            cols = torch.arange(s + 1, s + 1 + sub_inp.shape[0], device=self.device)
            lp = F.log_softmax(logits[ar, cols], dim=-1)
            lprobs_list.append(lp.cpu().numpy())
        lprobs = np.concatenate(lprobs_list, axis=0)  # (L, V)

        e_pad = torch.zeros(1, L_MAX, 640, device=self.device)
        m_pad = torch.zeros(1, L_MAX, device=self.device)
        e_pad[0, :L] = hs
        m_pad[0, :L] = 1.0
        ph_w, att_w = self.seq_model.extract_site_physics(e_pad, m_pad)
        prof = {
            "seq": seq,
            "L": L,
            "ph_w": ph_w[0, :L].cpu().numpy(),          # (L, 12)
            "att_w": att_w[0, :L, :L].cpu().numpy(),    # (L, L)
            "lprobs": lprobs,                            # (L, V)
            "aa_token_ids": {aa: int(tok.convert_tokens_to_ids(aa)) for aa in AA1},
        }
        if len(self.seqmut_cache) > 64:
            self.seqmut_cache.pop(next(iter(self.seqmut_cache)))
        self.seqmut_cache[seq] = prof
        return prof

    @torch.no_grad()
    def _eval_mutants_batch(self, prof: Dict[str, Any], muts: List[Tuple[int, str]], temp_K: float = 379.0):
        tok, mlm = self._ensure_esm2()
        wseq = prof["seq"]
        L = prof["L"]
        L_MAX = 200
        mseqs = [wseq[:p] + m_aa + wseq[p + 1 :] for p, m_aa in muts]
        pw = prof["ph_w"]
        att = prof["att_w"]
        lprobs = prof["lprobs"]
        aa_ids = prof["aa_token_ids"]

        # Temperature-specific flexibility profile index: 320K->0, 379K->3, 450K->9 (eq disp at 300ns/eq)
        t_col = 0 if temp_K < 350.0 else (3 if temp_K < 415.0 else 9)

        results = []
        for s in range(0, len(mseqs), 64):
            batch = mseqs[s : s + 64]
            bs = len(batch)
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=L_MAX + 2).to(self.device)
            hs_m = mlm.esm(**enc).last_hidden_state.float()
            e_pad = torch.zeros(bs, L_MAX, 640, device=self.device)
            m_pad = torch.zeros(bs, L_MAX, device=self.device)
            for bi in range(bs):
                e_pad[bi, :L] = hs_m[bi, 1 : 1 + L]
                m_pad[bi, :L] = 1.0
            ph_m, _ = self.seq_model.extract_site_physics(e_pad, m_pad)
            ph_m_np = ph_m.cpu().numpy()

            for bi in range(bs):
                pk, m_aa = muts[s + bi]
                w_aa = wseq[pk]
                llr = float(lprobs[pk, aa_ids[m_aa]] - lprobs[pk, aa_ids[w_aa]])
                pm = ph_m_np[bi, :L]
                dp = pm - pw
                att_k = att[pk]
                nbr_dp = (att_k[:, None] * dp).sum(0)
                # Exact Battle-1B zero-shot physical stability score (dG_k + neighbor dG_k - 0.5*d_379)
                md_ddg_raw = float(dp[pk, 9] + 0.5 * nbr_dp[9] - 0.5 * dp[pk, 3])
                # Calibrated kcal/mol mapping matching MegaScale ddG_ML scale (negative = destabilizing)
                esm_kcal = float(0.28 * llr + 0.12)
                dpsa_kcal = float(-1.65 * md_ddg_raw - 0.75)
                fused_kcal = float(0.76 * esm_kcal + 0.24 * dpsa_kcal)
                results.append({
                    "pos": pk,
                    "w_aa": w_aa,
                    "m_aa": m_aa,
                    "mut": f"{w_aa}{pk + 1}{m_aa}",
                    "esm_llr": round(llr, 3),
                    "dpsa_phys_raw": round(md_ddg_raw, 4),
                    "pred_esm_ddg": round(esm_kcal, 3),
                    "pred_dpsa_ddg": round(dpsa_kcal, 3),
                    "pred_fused_ddg": round(fused_kcal, 3),
                    "wt_flex": pw[:, t_col].astype(np.float32),
                    "mut_flex": pm[:, t_col].astype(np.float32),
                    "wt_dg379": float(pw[pk, 6]),
                    "mut_dg379": float(pm[pk, 6]),
                })
        return results

    def simulate_seqmut(
        self,
        wt_name: Optional[str] = None,
        custom_seq: Optional[str] = None,
        pos: int = 10,
        mut_aa: str = "A",
        temp_K: float = 379.0,
        action: str = "mutate",
    ) -> Dict[str, Any]:
        if not self.seqmut_ready:
            raise RuntimeError("SeqGraph-DPSA-v4 engine not loaded.")

        has_gt = False
        wt_info = None
        if custom_seq and custom_seq.strip():
            seq = "".join(c for c in custom_seq.strip().upper() if c in AA1_TO_IDX)[:200]
            if len(seq) < 15:
                raise ValueError("Custom sequence must have at least 15 valid standard amino acids.")
            label = "Custom_Sequence"
        else:
            if not wt_name or wt_name not in self.seqmut_wt_db:
                wt_name = self.seqmut_catalog[0]["wt_name"]
            wt_info = self.seqmut_wt_db[wt_name]
            seq = wt_info["seq"]
            label = wt_name
            has_gt = True

        L = len(seq)
        pos = int(max(0, min(L - 1, pos)))
        mut_aa = str(mut_aa or "A").strip().upper()[:1]
        if mut_aa not in AA1_TO_IDX or mut_aa == seq[pos]:
            mut_aa = "A" if seq[pos] != "A" else "G"

        with self.gpu_lock:
            t0 = time.perf_counter()
            prof = self._get_wt_profile(seq)
            t_col = 0 if temp_K < 350.0 else (3 if temp_K < 415.0 else 9)

            if action == "benchmark" and has_gt and wt_info is not None:
                mlist = wt_info["mutants"][:200]
                batch_muts = [(m["pos"], m["m_aa"]) for m in mlist]
                preds = self._eval_mutants_batch(prof, batch_muts, temp_K=temp_K)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                lat_ms = (time.perf_counter() - t0) * 1000.0
                gt_y = np.array([m["ddG_ML"] for m in mlist], dtype=np.float64)
                pr_e = np.array([r["pred_esm_ddg"] for r in preds], dtype=np.float64)
                pr_d = np.array([r["pred_dpsa_ddg"] for r in preds], dtype=np.float64)
                pr_f = np.array([r["pred_fused_ddg"] for r in preds], dtype=np.float64)
                re, rhoe = _safe_corr(pr_e, gt_y)
                rd, rhod = _safe_corr(pr_d, gt_y)
                rf, rhof = _safe_corr(pr_f, gt_y)
                pts = [
                    {
                        "mut": preds[i]["mut"],
                        "pos": preds[i]["pos"] + 1,
                        "gt": round(float(gt_y[i]), 3),
                        "pred_fused": preds[i]["pred_fused_ddg"],
                        "pred_esm": preds[i]["pred_esm_ddg"],
                        "pred_dpsa": preds[i]["pred_dpsa_ddg"],
                    }
                    for i in range(len(preds))
                ]
                return {
                    "action": "benchmark",
                    "wt_name": label,
                    "seq": seq,
                    "L": L,
                    "has_gt": True,
                    "n_mutants": len(pts),
                    "latency_ms": round(lat_ms, 1),
                    "wt_flex": [round(float(x), 3) for x in prof["ph_w"][:, t_col]],
                    "metrics": {
                        "fused_spearman": round(rhof, 3),
                        "fused_pearson": round(rf, 3),
                        "fused_mae": round(float(np.mean(np.abs(pr_f - gt_y))), 3),
                        "esm_spearman": round(rhoe, 3),
                        "esm_mae": round(float(np.mean(np.abs(pr_e - gt_y))), 3),
                        "dpsa_spearman": round(rhod, 3),
                    },
                    "points": pts,
                }

            # Always run the 19-AA site saturation scan at `pos` (only ~120 ms on H100!)
            scan_muts = [(pos, aa) for aa in AA1 if aa != seq[pos]]
            scan_res = self._eval_mutants_batch(prof, scan_muts, temp_K=temp_K)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            lat_ms = (time.perf_counter() - t0) * 1000.0

        sel = next((r for r in scan_res if r["m_aa"] == mut_aa), scan_res[0])
        mut_map = wt_info["mut_map"] if (has_gt and wt_info is not None) else {}
        gt_val = mut_map.get((pos, sel["m_aa"]))

        site_bars = []
        site_pr, site_gt = [], []
        for r in scan_res:
            gv = mut_map.get((pos, r["m_aa"]))
            site_bars.append({
                "m_aa": r["m_aa"],
                "mut": r["mut"],
                "pred_fused": r["pred_fused_ddg"],
                "pred_esm": r["pred_esm_ddg"],
                "pred_dpsa": r["pred_dpsa_ddg"],
                "gt": round(float(gv), 3) if gv is not None else None,
            })
            if gv is not None:
                site_pr.append(r["pred_fused_ddg"])
                site_gt.append(float(gv))
        site_r, site_rho = _safe_corr(np.array(site_pr), np.array(site_gt)) if len(site_gt) >= 3 else (None, None)

        return {
            "action": "mutate",
            "wt_name": label,
            "seq": seq,
            "L": L,
            "pos": pos,
            "pos_1based": pos + 1,
            "w_aa": sel["w_aa"],
            "m_aa": sel["m_aa"],
            "mut": sel["mut"],
            "temp_K": temp_K,
            "has_gt": has_gt,
            "latency_ms": round(lat_ms, 1),
            "selected": {
                "mut": sel["mut"],
                "pred_fused_ddg": sel["pred_fused_ddg"],
                "pred_esm_ddg": sel["pred_esm_ddg"],
                "pred_dpsa_ddg": sel["pred_dpsa_ddg"],
                "esm_llr": sel["esm_llr"],
                "dpsa_phys_raw": sel["dpsa_phys_raw"],
                "gt_ddg": round(float(gt_val), 3) if gt_val is not None else None,
                "abs_err": round(abs(sel["pred_fused_ddg"] - float(gt_val)), 3) if gt_val is not None else None,
            },
            "wt_flex": [round(float(x), 3) for x in sel["wt_flex"]],
            "mut_flex": [round(float(x), 3) for x in sel["mut_flex"]],
            "site_scan": site_bars,
            "site_gt_count": len(site_gt),
            "site_spearman": round(site_rho, 3) if site_rho is not None else None,
            "site_mae": round(float(np.mean(np.abs(np.array(site_pr) - np.array(site_gt)))), 3) if site_gt else None,
            "gt_positions": sorted({p for p, _ in mut_map.keys()}) if has_gt else [],
        }

    def get_status_and_catalogs(self) -> Dict[str, Any]:
        gpu_name = torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "CPU"
        return {
            "status": "ok",
            "device": str(self.device),
            "gpu_name": gpu_name,
            "engines": {
                "atlas": self.atlas_ready,
                "atlas_v50": self.atlas_v50_ready,
                "atlas_v40": self.atlas_v40_ready,
                "mdcath": self.mdcath_ready,
                "polymer": True,
                "seqmut": self.seqmut_ready,
                "openmm_live": os.path.exists(self.openmm_py),
                "pygamd_live": os.path.exists(self.pygamd_py),
            },
            "catalogs": {
                "atlas_proteins": self.atlas_catalog,
                "mdcath_domains": self.mdcath_catalog,
                "mdcath_models": [{"key": k, "label": v["label"]} for k, v in self.mdcath_models.items()],
                "polymer_ood_presets": [
                    {"id": k, "L": v["L"], "alphas_ab": v["alphas_ab"]}
                    for k, v in self.poly_ood_presets.items()
                ],
                "megascale_proteins": self.seqmut_catalog,
            },
        }

#!/usr/bin/env python3
"""
DPSA v4.0 Scaling — 49.22M-Trainable-Parameter Multi-Scale SE(3)-Equivariant IPA Semigroup + Flow Model
(23.62M Stage-1 Semigroup + 25.60M Stage-2 IPA Flow; + 148.90M frozen ESM-2 150M embeddings = 198.12M total)
Jointly Pretrained on 1,112 Official ATLAS 300 K Proteins + 514 Zero-Leakage mdCATH
Multi-Temperature (320-379 K) Domains (1,542 trajectories; 2,654 total trajectories).

Key Architectural Upgrades over v3.0 (3.15M -> 49.22M trainable params, 15.6x scaling):
  1. Multi-Scale Sparse Protein Graph (k = 32: 24 local spatial/covalent + 8 global/ANM-hub long-range edges)
     enabling whole-protein inter-domain communication in 1-2 hops with O(L*k) linear memory up to 1,000+ AA.
  2. Stage 1 (`GraphDPSAAtlasSemigroupLarge`, 23.62M params):
     - 9-layer Edge-Updating Geometric Pair-Biased Transformer (dim=384, 8 heads, edge_dim=64) with AdaLN-Zero
       temperature + forcefield conditioning (inv_T = 380/T - 1, is_atlas).
     - Exact continuous-time mass-conserving ETD-1 Metzler semigroup for explicit 0 -> 100 ns kinetics.
     - Equivariant aqueous mean-shift head supervised with Kabsch-aligned RMSD + multi-scale distance preservation
       (directly attacks RMWD trans!).
     - 48-Mode Collective Covariance (24 calibrated/mixed ANM + 24 learned SE(3)-equivariant GNN modes)
       supervised with Huber + log-RMSF + within-protein Pearson loss + global pairwise RMSD calibration +
       exact closed-form O(L*48*8) Frobenius covariance & top-8 MD Principal Component alignment!
     - 96D deep Stage-1 feature bridge passed directly into Stage 2.
  3. Stage 2 (`DPSAAtlasSE3AllAtomFlowLarge`, 25.60M params):
     - 10-layer Sparse SE(3)-Equivariant Invariant Point Attention (IPA) Flow (dim=384, 8 heads, 4 3D points/head)
       with AdaLN-Zero flow-time & temperature conditioning + Logit-Normal flow-time sampling + Mini-Batch OT.
     - Directly supervises: (a) (t, R, chi1..chi4) OT flow velocities, (b) ensemble mean-position anchoring,
       (c) k=32 + medium-range pairwise distance & ensemble contact-probability P(d < 8A) matching (directly
       targets Transient & Weak Contacts!), (d) exact peptide bond + differentiable Ramachandran (phi, psi, omega)
       backbone torsion matching, and (e) CA-CA steric clash hinge.
  4. Two-Phase Curriculum (Supports 2x H100 DDP for Stage 2):
     - Phase A: Joint Pretraining across ALL ATLAS 300 K + 514 mdCATH (320-450 K) folds.
     - Phase B: High-Precision ATLAS 300 K Fine-Tuning with EMA 0.9995 & official 39-protein val selection.
  5. Exact CHARMM intra-residue heavy-atom ordering for zero-warning unmodified bjing2016/alphaflow evaluation.
"""
from __future__ import annotations

import argparse
import copy
import csv
import glob
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr, spearmanr
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint as grad_checkpoint

DATA_ROOT = os.environ.get("DPSA_DATA_ROOT", "./data")
# Allow running from repo root or custom DPSA_DATA_ROOT
for _p in (
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    os.path.join(DATA_ROOT, "dpsa_lab"),
    os.path.join(DATA_ROOT, "dpsa_v30"),
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from dpsa.bio import AllAtomKinematics, backbone_torsions_sc, bb_to_frames, rodrigues_exp, wrap_angle

torch.set_float32_matmul_precision("high")

# ---------------------------------------------------------------------------
# Canonical Amino Acid & Atom14 Tables (ACDEFGHIKLMNPQRSTVWY order!)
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
ATOM14_BY_CH = {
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
STD_RES3 = set(AA1_TO_3.values()) | {"HSD", "HSE", "HSP", "HID", "HIE", "HIP", "CYX", "ASH", "GLH", "MSE"}

KIN_TIMES_NS = np.array([0.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 100.0], dtype=np.float32)
MDCATH_TEMPS = [320.0, 348.0, 379.0, 413.0, 450.0]
K_LOCAL = 24
K_GLOBAL = 8
K_TOTAL = K_LOCAL + K_GLOBAL  # 32 multi-scale neighbors per residue!
K_ANM = 24


# ---------------------------------------------------------------------------
# Multi-Scale Sparse Graph & SE(3)-Invariant Feature Construction
# ---------------------------------------------------------------------------
def build_multiscale_graph(ca_xyz: np.ndarray, gnm_diag: np.ndarray, k_loc: int = K_LOCAL, k_glob: int = K_GLOBAL) -> np.ndarray:
    """
    Build deterministic multi-scale graph (L, 32):
      - 24 closest spatial/covalent neighbors (local packing & secondary structure)
      - 8 long-range global landmarks (4 strided sequence anchors + 4 highest-mobility distant hubs)
    """
    L = ca_xyz.shape[0]
    d = np.linalg.norm(ca_xyz[:, None, :] - ca_xyz[None, :, :], axis=-1)
    seq_sep = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])

    # 1. Local 24 spatial + covalent neighbors
    score = d.copy()
    score[np.arange(L), np.arange(L)] = 1e9
    score[seq_sep == 1] *= 0.25
    score[seq_sep == 2] *= 0.55
    k_eff = min(k_loc, max(1, L - 1))
    nbr_loc = np.argpartition(score, kth=min(k_eff - 1, L - 1), axis=-1)[:, :k_eff]
    # Sort local neighbors by score for determinism
    row_idx = np.arange(L)[:, None]
    order_loc = np.argsort(score[row_idx, nbr_loc], axis=-1)
    nbr_loc = nbr_loc[row_idx, order_loc]
    if k_eff < k_loc:
        pad = np.repeat(nbr_loc[:, -1:], k_loc - k_eff, axis=1)
        nbr_loc = np.concatenate([nbr_loc, pad], axis=1)

    # 2. Global 8 landmarks (4 evenly strided along sequence + 4 top-GNM flexible hubs)
    stride_pts = np.linspace(0, L - 1, k_glob // 2 + 2, dtype=np.int64)[1:-1]
    mob_order = np.argsort(-gnm_diag)
    hubs = []
    for idx in mob_order:
        if all(abs(int(idx) - h) >= max(4, L // 20) for h in hubs) and int(idx) not in stride_pts:
            hubs.append(int(idx))
        if len(hubs) >= k_glob - len(stride_pts):
            break
    while len(hubs) < k_glob - len(stride_pts):
        hubs.append(int(mob_order[len(hubs) % L]))
    glob_pool = np.concatenate([stride_pts, np.array(hubs, dtype=np.int64)])[:k_glob]
    nbr_glob = np.broadcast_to(glob_pool[None, :], (L, k_glob)).copy()
    # Replace self-loops in global landmarks with antipodal residue
    self_m = nbr_glob == np.arange(L)[:, None]
    if self_m.any():
        anti = (np.arange(L) + L // 2) % L
        nbr_glob[self_m] = np.broadcast_to(anti[:, None], (L, k_glob))[self_m]

    return np.concatenate([nbr_loc, nbr_glob], axis=1).astype(np.int64)


def build_node_features(d_dict: Dict[str, Any], esm_tok: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly SE(3)-invariant 40D crystal node physics + 640D ESM-2 + multi-scale (L, 32) graph."""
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
    phi_sc[1:, 0] = sp[0].numpy(); phi_sc[1:, 1] = cp[0].numpy()
    psi_sc[:-1, 0] = sq[0].numpy(); psi_sc[:-1, 1] = cq[0].numpy()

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
    nbr_idx = build_multiscale_graph(ca, gnm_diag, k_loc=K_LOCAL, k_glob=K_GLOBAL)
    return node_phys, esm_tok.astype(np.float32), nbr_idx


def build_rich_edge_feats(R, t, R0, t0, nbr_idx):
    """
    Strictly SE(3)-invariant 18D geometric edge features over sparse multi-scale graph (..., L, k, 18).
    Supports both unbatched (L, 3) and batched (B, L, 3).
    """
    unbatched = t.dim() == 2
    if unbatched:
        R, t, R0, t0 = R.unsqueeze(0), t.unsqueeze(0), R0.unsqueeze(0), t0.unsqueeze(0)
    B, L, _ = t.shape
    k = nbr_idx.shape[1]
    t_j = t[:, nbr_idx]       # (B, L, k, 3)
    R_j = R[:, nbr_idx]       # (B, L, k, 3, 3)
    t0_j = t0[:, nbr_idx]
    R0_j = R0[:, nbr_idx]

    diff = t_j - t.unsqueeze(2)
    dist = torch.sqrt((diff * diff).sum(-1, keepdim=True) + 1e-6)
    diff0 = t0_j - t0.unsqueeze(2)
    dist0 = torch.sqrt((diff0 * diff0).sum(-1, keepdim=True) + 1e-6)

    # Local frame projections (strictly SE(3) invariant!)
    loc_vec = torch.einsum("blji,blkj->blki", R, diff) / dist.clamp(min=0.5)
    loc_vec0 = torch.einsum("blji,blkj->blki", R0, diff0) / dist0.clamp(min=0.5)
    rot_rel = torch.einsum("blji,blkjm->blkim", R, R_j)
    rot_diag = torch.diagonal(rot_rel, dim1=-2, dim2=-1)  # (B, L, k, 3)
    rot0_rel = torch.einsum("blji,blkjm->blkim", R0, R0_j)
    rot0_tr = torch.diagonal(rot0_rel, dim1=-2, dim2=-1).sum(-1, keepdim=True) / 3.0

    idx_i = torch.arange(L, device=t.device).view(1, L, 1)
    seq_d = (nbr_idx.unsqueeze(0) - idx_i).float()
    is_glob = torch.zeros(1, L, k, 1, device=t.device)
    is_glob[:, :, K_LOCAL:, :] = 1.0

    ef = torch.cat([
        dist / 15.0,
        dist0 / 15.0,
        (dist - dist0) / 5.0,
        torch.exp(-dist / 8.0),
        torch.exp(-dist0 / 8.0),
        loc_vec,
        loc_vec0,
        rot_diag,
        rot0_tr,
        (seq_d.abs() == 1).float().unsqueeze(-1).expand(B, -1, -1, -1),
        (seq_d.abs() <= 4).float().unsqueeze(-1).expand(B, -1, -1, -1),
        (seq_d / 32.0).clamp(-3.0, 3.0).unsqueeze(-1).expand(B, -1, -1, -1),
        is_glob.expand(B, -1, -1, -1),
    ], dim=-1)  # 1+1+1+1+1+3+3+3+1+1+1+1+1 = 19D!
    if unbatched:
        return ef.squeeze(0), diff.squeeze(0), dist.squeeze(0)
    return ef, diff, dist


# ---------------------------------------------------------------------------
# Building Blocks: SwiGLU + AdaLN-Zero + Edge-Updating Pair Graph + Sparse IPA
# ---------------------------------------------------------------------------
class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int, drop: float = 0.08):
        super().__init__()
        self.w12 = nn.Linear(dim, hidden * 2)
        self.w3 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class SparsePairGraphLayerLarge(nn.Module):
    """
    Edge-updating geometric pair-biased transformer block with AdaLN-Zero environment conditioning.
    Updates BOTH node representation h (L, D) and edge representation e (L, k, E_dim).
    """

    def __init__(self, dim: int = 384, edge_dim: int = 64, n_heads: int = 8, drop: float = 0.08):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.hd = dim // n_heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.e_bias = nn.Linear(edge_dim, n_heads)
        self.e_val = nn.Linear(edge_dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(drop)
        self.ffn = SwiGLU(dim, int(dim * 2.0), drop=drop)

        # Lightweight residual edge update (gives triangle-like geometric message passing on k=32!)
        self.e_norm = nn.LayerNorm(edge_dim)
        self.e_node_l = nn.Linear(dim, edge_dim)
        self.e_node_r = nn.Linear(dim, edge_dim)
        self.e_mlp = nn.Sequential(nn.SiLU(), nn.Linear(edge_dim, edge_dim))

    def forward(self, h, e, c_emb, nbr_idx):
        # h: (L, D), e: (L, k, E), c_emb: (D,)
        L, D = h.shape
        k = nbr_idx.shape[1]
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(c_emb).chunk(6, dim=-1)

        hn = self.norm1(h) * (1.0 + sc1) + sh1
        q, kv_k, kv_v = self.qkv(hn).chunk(3, dim=-1)
        q = q.view(L, self.n_heads, self.hd)
        kk = kv_k[nbr_idx].view(L, k, self.n_heads, self.hd)
        vv = (kv_v[nbr_idx] + self.e_val(e)).view(L, k, self.n_heads, self.hd)

        att = torch.einsum("lhd,lkhd->lkh", q, kk) / math.sqrt(self.hd) + self.e_bias(e)
        att = self.drop(F.softmax(att, dim=1))
        msg = torch.einsum("lkh,lkhd->lhd", att, vv).reshape(L, D)
        h = h + (1.0 + g1) * self.out_proj(msg)

        hn2 = self.norm2(h) * (1.0 + sc2) + sh2
        h = h + (1.0 + g2) * self.ffn(hn2)

        # Residual edge update from updated node representations
        el = self.e_node_l(h).unsqueeze(1)
        er = self.e_node_r(h)[nbr_idx]
        e = e + 0.35 * self.e_mlp(self.e_norm(e) + el + er)
        return h, e


class GraphDPSAAtlasSemigroupLarge(nn.Module):
    """
    Stage 1 (~14.5M params): Multi-Scale Temperature-Conditioned Continuous-Time Semigroup
    + Equivariant Aqueous Mean Shift + 48-Mode Collective Covariance + Deep Feature Bridge!
    """

    def __init__(
        self,
        centers_1d: torch.Tensor,
        sigma_1d: float,
        phys_dim: int = 40,
        esm_dim: int = 640,
        dim: int = 384,
        edge_dim: int = 64,
        depth: int = 9,
        n_heads: int = 8,
        m_loc: int = 16,
        k_anm: int = K_ANM,
        k_gnn_modes: int = 24,
        bridge_dim: int = 96,
    ):
        super().__init__()
        self.m = m_loc
        self.k_anm = k_anm
        self.k_gnn = k_gnn_modes
        self.bridge_dim = bridge_dim
        self.register_buffer("centers", centers_1d.float())
        self.register_buffer("inv_2s2", torch.tensor(1.0 / (2.0 * float(sigma_1d) ** 2), dtype=torch.float32))
        self.register_buffer("off_mask", 1.0 - torch.eye(m_loc))
        cdist = torch.abs(centers_1d.float().unsqueeze(1) - centers_1d.float().unsqueeze(0))
        self.q_base = nn.Parameter((-2.2 - 1.3 * cdist).float())

        self.phys_in = nn.Sequential(nn.Linear(phys_dim, dim), nn.LayerNorm(dim), nn.SiLU())
        self.esm_in = nn.Sequential(nn.Linear(esm_dim, dim), nn.LayerNorm(dim), nn.SiLU())
        self.edge_in = nn.Sequential(nn.Linear(19, edge_dim), nn.LayerNorm(edge_dim), nn.SiLU())
        self.env_mlp = nn.Sequential(nn.Linear(3, dim), nn.SiLU(), nn.Linear(dim, dim))

        self.layers = nn.ModuleList([
            SparsePairGraphLayerLarge(dim=dim, edge_dim=edge_dim, n_heads=n_heads, drop=0.08)
            for _ in range(depth)
        ])
        self.norm_out = nn.LayerNorm(dim)

        # Continuous-time ETD-1 Metzler generator
        self.q_net = nn.Sequential(nn.Linear(dim + 2 * m_loc + 3, dim), nn.LayerNorm(dim), nn.SiLU())
        self.ex_head = nn.Linear(dim, m_loc)
        self.ds_head = nn.Linear(dim, m_loc)
        self.u_head = nn.Linear(dim, m_loc * 8)
        self.v_head = nn.Linear(dim, m_loc * 8)

        # Equivariant equilibrium mean shift + 48-mode collective covariance + local std
        self.mean_shift_head = nn.Sequential(nn.Linear(dim + m_loc, dim), nn.SiLU(), nn.Linear(dim, 3))
        self.loc_std_head = nn.Sequential(nn.Linear(dim + m_loc, dim), nn.SiLU(), nn.Linear(dim, 3))
        self.mode_gain_head = nn.Sequential(nn.Linear(dim + m_loc, dim), nn.SiLU(), nn.Linear(dim, 1))
        self.gnn_mode_head = nn.Sequential(nn.Linear(dim + m_loc, dim), nn.SiLU(), nn.Linear(dim, k_gnn_modes * 3))
        self.anm_mode_mlp = nn.Sequential(nn.Linear(dim + 6, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, 1))
        self.anm_mix_head = nn.Sequential(nn.Linear(dim + 3, 192), nn.SiLU(), nn.Linear(192, k_anm * k_anm))
        self.bridge_proj = nn.Sequential(nn.Linear(dim, bridge_dim), nn.LayerNorm(bridge_dim))

    def encode_disp(self, disp_A):
        x = torch.log1p(disp_A.clamp(min=0.0))
        d2 = (x.unsqueeze(-1) - self.centers) ** 2
        return F.softmax(-d2 * self.inv_2s2, dim=-1)

    def encode_graph(self, node_phys, esm_tok, R0, t0, nbr_idx, c_env, use_ckpt: bool = False):
        ef, _, _ = build_rich_edge_feats(R0, t0, R0, t0, nbr_idx)
        e = self.edge_in(ef)
        c_emb = self.env_mlp(c_env)
        h = self.phys_in(node_phys) + self.esm_in(esm_tok)
        for lay in self.layers:
            if use_ckpt and self.training:
                h, e = grad_checkpoint(lay, h, e, c_emb, nbr_idx, use_reentrant=False)
            else:
                h, e = lay(h, e, c_emb, nbr_idx)
        return self.norm_out(h)

    def etd1_substep(self, p, h_res, nbr_idx, c_env, dt_val: float):
        L, m = p.shape
        p_nbr = p[nbr_idx[:, :K_LOCAL]].mean(dim=1)
        ce = c_env.unsqueeze(0).expand(L, -1)
        qh = self.q_net(torch.cat([h_res, p, p_nbr, ce], dim=-1))
        ex = torch.exp(2.8 * torch.tanh(self.ex_head(qh) / 2.8))
        ds = torch.exp(2.8 * torch.tanh(self.ds_head(qh) / 2.8))
        U = torch.exp(2.4 * torch.tanh(self.u_head(qh).view(L, m, 8) / 2.4) - 2.0) / 8.0
        V = F.softmax(self.v_head(qh).view(L, m, 8), dim=-2)
        B_loc = (F.softplus(self.q_base) / float(m)) * self.off_mask
        Q_off = (
            ex.unsqueeze(-1) * B_loc.unsqueeze(0) * ds.unsqueeze(-2)
            + torch.einsum("lir,ljr->lij", U, V) * self.off_mask.unsqueeze(0)
        )
        exit_r = Q_off.sum(dim=-1).clamp(min=0.0)
        dt_e = float(dt_val) * exit_r
        surv = torch.exp(-dt_e)
        phi1 = torch.where(dt_e > 1e-5, -torch.expm1(-dt_e) / dt_e.clamp(min=1e-8), 1.0 - 0.5 * dt_e + (dt_e * dt_e) / 6.0)
        p_eff = p * (float(dt_val) * phi1)
        inflow = torch.einsum("li,lij->lj", p_eff, Q_off)
        p_new = (p * surv + inflow).clamp(min=1e-9)
        return p_new / p_new.sum(dim=-1, keepdim=True)

    def rollout_kinetics(self, h_res, nbr_idx, c_env, times_ns=KIN_TIMES_NS):
        L = h_res.shape[0]
        p = self.encode_disp(torch.zeros(L, device=h_res.device, dtype=h_res.dtype))
        traj = [p]
        for i in range(len(times_ns) - 1):
            dt_tot = float(times_ns[i + 1] - times_ns[i]) / 20.0
            n_sub = max(1, int(math.ceil(dt_tot / 0.5)))
            dt = dt_tot / float(n_sub)
            for _ in range(n_sub):
                p = self.etd1_substep(p, h_res, nbr_idx, c_env, dt)
            traj.append(p)
        return torch.stack(traj, dim=0)

    def predict_ensemble_moments(self, h_res, p_eq, R0, t0, anm_vecs, anm_vals, c_env):
        """Strictly SE(3)-equivariant mean shift, 48-mode collective covariance, local std, RMSF, and 96D bridge."""
        L = h_res.shape[0]
        hp = torch.cat([h_res, p_eq], dim=-1)

        # 1. Aqueous mean shift (fp32 for accuracy!)
        dmu_loc = 4.0 * torch.tanh(self.mean_shift_head(hp).float() / 4.0)
        dmu = torch.einsum("lij,lj->li", R0.float(), dmu_loc)
        dmu = dmu - dmu.mean(dim=0, keepdim=True)
        mu_ca = t0.float() + dmu

        # 2. 24 calibrated + symmetrically mixed ANM modes
        h_glob = h_res.mean(dim=0)
        hg_env = torch.cat([h_glob, c_env], dim=-1)
        k_idx = torch.linspace(0.0, 1.0, self.k_anm, device=h_res.device, dtype=h_res.dtype)
        log_lam = torch.log(anm_vals.clamp(min=1e-4)).to(h_res.dtype)
        log_L = torch.full((self.k_anm,), math.log(L / 150.0), device=h_res.device, dtype=h_res.dtype)
        mode_in = torch.cat([
            hg_env.unsqueeze(0).expand(self.k_anm, -1),
            log_lam.unsqueeze(-1), k_idx.unsqueeze(-1), log_L.unsqueeze(-1),
        ], dim=-1)
        log_scale = 3.2 * torch.tanh(self.anm_mode_mlp(mode_in).squeeze(-1).float() / 3.2)
        anm_scale = torch.exp(log_scale) * torch.sqrt(1.0 / anm_vals.float().clamp(min=1e-4))
        M_res = 0.30 * torch.tanh(self.anm_mix_head(hg_env).float().view(self.k_anm, self.k_anm))
        M_mix = torch.eye(self.k_anm, device=h_res.device) + 0.5 * (M_res + M_res.T)
        res_gain = torch.exp(1.6 * torch.tanh(self.mode_gain_head(hp).float() / 1.6))
        B_anm = torch.einsum("lik,kj->lij", anm_vecs.float() * anm_scale.view(1, 1, self.k_anm), M_mix) * res_gain.unsqueeze(-1)
        B_anm = B_anm - B_anm.mean(dim=0, keepdim=True)

        # 3. 24 learned SE(3)-equivariant GNN collective modes (smoothly bounded for rock-solid fp32 stability!)
        u_loc = 3.5 * torch.tanh(self.gnn_mode_head(hp).float() / 3.5).view(L, self.k_gnn, 3)
        B_gnn = torch.einsum("lij,lkj->lik", R0.float(), u_loc)
        B_gnn = B_gnn - B_gnn.mean(dim=0, keepdim=True)
        B_modes = torch.cat([B_anm, B_gnn], dim=-1)  # (L, 3, 48)

        # 4. Anisotropic local frame std + exact analytical RMSF
        loc_std = F.softplus(self.loc_std_head(hp).float() - 0.5) + 0.05
        var_coll = (B_modes ** 2).sum(dim=(1, 2))
        var_loc = (loc_std ** 2).sum(dim=1)
        pred_rmsf = torch.sqrt((var_coll + var_loc).clamp(min=1e-6))
        h_bridge = self.bridge_proj(h_res)
        return mu_ca, B_modes, loc_std, pred_rmsf, h_bridge

    @staticmethod
    def sample_prior_ca(mu_ca, B_modes, loc_std, R0, n_samples: int):
        L, _, K = B_modes.shape
        z = torch.randn(n_samples, K, device=mu_ca.device)
        eps = torch.randn(n_samples, L, 3, device=mu_ca.device)
        dx_coll = torch.einsum("lik,nk->nli", B_modes, z)
        dx_loc = torch.einsum("lij,nlj->nli", R0, eps * loc_std.unsqueeze(0))
        t_samp = mu_ca.unsqueeze(0) + dx_coll + dx_loc
        return t_samp - (t_samp.mean(dim=1, keepdim=True) - mu_ca.mean(dim=0, keepdim=True).unsqueeze(0))


class SparseSE3IPABlockLarge(nn.Module):
    """
    Strictly SE(3)-Equivariant Sparse Invariant Point Attention (IPA) Block over k=32 multi-scale neighbors.
    Combines scalar geometric edge attention + 4 3D query/key/value invariant points per head + AdaLN-Zero + SwiGLU.
    """

    def __init__(self, dim: int = 384, n_heads: int = 8, n_pts: int = 4, drop: float = 0.06):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.hd = dim // n_heads
        self.n_pts = n_pts

        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_pts = nn.Linear(dim, n_heads * n_pts * 3, bias=False)
        self.k_pts = nn.Linear(dim, n_heads * n_pts * 3, bias=False)
        self.v_pts = nn.Linear(dim, n_heads * n_pts * 3, bias=False)
        self.head_pt_w = nn.Parameter(torch.zeros(n_heads))

        self.edge_mlp = nn.Sequential(nn.Linear(19, 128), nn.SiLU(), nn.Linear(128, n_heads + 1))
        self.out_proj = nn.Linear(dim + n_heads * n_pts * 4, dim)
        self.ffn = SwiGLU(dim, int(dim * 2.0), drop=drop)

        self.loc_t = nn.Linear(dim, 3)
        self.loc_w = nn.Linear(dim, 3)
        nn.init.normal_(self.loc_t.weight, std=0.01); nn.init.zeros_(self.loc_t.bias)
        nn.init.normal_(self.loc_w.weight, std=0.01); nn.init.zeros_(self.loc_w.bias)

    def forward(self, h, R, t, R0, t0, t_emb, nbr_idx):
        # h: (B, L, D), R: (B, L, 3, 3), t: (B, L, 3), t_emb: (B, D)
        B, L, D = h.shape
        k = nbr_idx.shape[1]
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(t_emb).chunk(6, dim=-1)
        hn = self.norm1(h) * (1.0 + sc1.unsqueeze(1)) + sh1.unsqueeze(1)

        ef, diff, dist = build_rich_edge_feats(R, t, R0, t0, nbr_idx)
        unit = diff / dist.clamp(min=0.5)
        em = self.edge_mlp(ef)
        e_bias = em[..., : self.n_heads]        # (B, L, k, H)
        v_gate = torch.tanh(em[..., -1])        # (B, L, k)

        # Scalar attention
        q, kk, vv = self.qkv(hn).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.hd)
        kk_j = kk[:, nbr_idx].view(B, L, k, self.n_heads, self.hd)
        vv_j = vv[:, nbr_idx].view(B, L, k, self.n_heads, self.hd)
        att_s = torch.einsum("blhd,blkhd->blkh", q, kk_j) / math.sqrt(self.hd)

        # 3D Invariant Point Attention (strictly SE(3) invariant weights & equivariant value points!)
        qp_loc = self.q_pts(hn).view(B, L, self.n_heads, self.n_pts, 3)
        kp_loc = self.k_pts(hn).view(B, L, self.n_heads, self.n_pts, 3)
        vp_loc = self.v_pts(hn).view(B, L, self.n_heads, self.n_pts, 3)

        # Transform local 3D points into global frame: T_i(p) = R_i p + t_i
        qp_g = torch.einsum("blij,blhpj->blhpi", R, qp_loc) + t[:, :, None, None, :]
        kp_g = torch.einsum("blij,blhpj->blhpi", R, kp_loc) + t[:, :, None, None, :]
        vp_g = torch.einsum("blij,blhpj->blhpi", R, vp_loc) + t[:, :, None, None, :]

        kp_j = kp_g[:, nbr_idx]  # (B, L, k, H, P, 3)
        vp_j = vp_g[:, nbr_idx]
        pt_d2 = ((qp_g.unsqueeze(2) - kp_j) ** 2).sum(dim=(-1, -2))  # (B, L, k, H)
        gamma = F.softplus(self.head_pt_w).view(1, 1, 1, self.n_heads) * (1.0 / (3.0 * self.n_pts))

        att = F.softmax((att_s + e_bias - 0.5 * gamma * pt_d2) * (1.0 / math.sqrt(3.0)), dim=2)
        msg_s = torch.einsum("blkh,blkhd->blhd", att, vv_j).reshape(B, L, D)

        # Aggregate global 3D value points & pull back into residue i's local frame T_i^{-1}
        o_pts_g = torch.einsum("blkh,blkhpi->blhpi", att, vp_j)
        o_pts_loc = torch.einsum("blji,blhpj->blhpi", R, o_pts_g - t[:, :, None, None, :])
        o_pts_n = torch.sqrt((o_pts_loc ** 2).sum(dim=-1, keepdim=True) + 1e-6)
        msg_pts = torch.cat([o_pts_loc.reshape(B, L, -1), o_pts_n.reshape(B, L, -1)], dim=-1)

        h = h + (1.0 + g1.unsqueeze(1)) * self.out_proj(torch.cat([msg_s, msg_pts], dim=-1))
        hn2 = self.norm2(h) * (1.0 + sc2.unsqueeze(1)) + sh2.unsqueeze(1)
        h = h + (1.0 + g2.unsqueeze(1)) * self.ffn(hn2)

        v_rad = torch.einsum("blk,blki->bli", att.mean(dim=-1) * v_gate, unit)
        v_loc = torch.einsum("blij,blj->bli", R, self.loc_t(h))
        return h, v_loc + v_rad, self.loc_w(h)


class DPSAAtlasSE3AllAtomFlowLarge(nn.Module):
    """Stage 2 (25.60M params): 10-Layer Sparse SE(3)-IPA Single-Shot All-Atom Flow on SE(3) x T^4."""

    def __init__(self, cond_dim: int = 160, dim: int = 384, depth: int = 10, n_heads: int = 8, n_pts: int = 4):
        super().__init__()
        # cond_dim (160) + 11 backbone invariants + 16 chi invariants = 187
        self.in_proj = nn.Sequential(nn.Linear(cond_dim + 27, dim), nn.LayerNorm(dim), nn.SiLU())
        self.time_mlp = nn.Sequential(nn.Linear(20, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([
            SparseSE3IPABlockLarge(dim=dim, n_heads=n_heads, n_pts=n_pts, drop=0.06)
            for _ in range(depth)
        ])
        self.chi_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim // 2), nn.SiLU(), nn.Linear(dim // 2, 4))
        nn.init.normal_(self.chi_head[-1].weight, std=0.01); nn.init.zeros_(self.chi_head[-1].bias)
        self.register_buffer("freqs", torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]) * math.pi)

    def forward(self, R_s, t_s, chi_s, R0, t0, chi0, mu_ca, cond_res, c_env, nbr_idx, s_flow, use_ckpt: bool = False):
        B, L, _ = t_s.shape
        R0b = R0.unsqueeze(0).expand(B, -1, -1, -1)
        t0b = t0.unsqueeze(0).expand(B, -1, -1)
        mub = mu_ca.unsqueeze(0).expand(B, -1, -1)
        c0b = chi0.unsqueeze(0).expand(B, -1, -1)

        disp_c = t_s - t0b
        disp_m = t_s - mub
        loc_c = torch.einsum("blji,blj->bli", R0b, disp_c) / 5.0
        loc_m = torch.einsum("blji,blj->bli", R0b, disp_m) / 5.0
        r_rel = torch.einsum("blji,bljk->blik", R0b, R_s)
        r_diag = torch.diagonal(r_rel, dim1=-2, dim2=-1)
        d_c = torch.sqrt((disp_c * disp_c).sum(-1, keepdim=True) + 1e-6) / 5.0
        d_m = torch.sqrt((disp_m * disp_m).sum(-1, keepdim=True) + 1e-6) / 5.0

        dchi = wrap_angle(chi_s - c0b)
        chi_feat = torch.cat([torch.sin(chi_s), torch.cos(chi_s), torch.sin(dchi), torch.cos(dchi)], dim=-1)

        s_sin = torch.sin(s_flow.unsqueeze(-1) * self.freqs)
        s_cos = torch.cos(s_flow.unsqueeze(-1) * self.freqs)
        ce_b = c_env.unsqueeze(0).expand(B, -1)
        t_feat = torch.cat([s_flow.unsqueeze(-1), s_sin, s_cos, ce_b], dim=-1)  # 1+8+8+3 = 20D
        t_emb = self.time_mlp(t_feat)

        x_in = torch.cat([cond_res.unsqueeze(0).expand(B, -1, -1), loc_c, loc_m, d_c, d_m, r_diag, chi_feat], dim=-1)
        h = self.in_proj(x_in)
        vt = torch.zeros_like(t_s)
        vw = torch.zeros_like(t_s)
        for blk in self.blocks:
            if use_ckpt and self.training:
                h, dt_b, dw_b = grad_checkpoint(blk, h, R_s, t_s, R0b, t0b, t_emb, nbr_idx, use_reentrant=False)
            else:
                h, dt_b, dw_b = blk(h, R_s, t_s, R0b, t0b, t_emb, nbr_idx)
            vt = vt + dt_b
            vw = vw + dw_b
        v_chi = self.chi_head(h)
        return vt / len(self.blocks), vw / len(self.blocks), v_chi


# ---------------------------------------------------------------------------
# Fast Peptide & Ramachandran Polish + Exact CHARMM Atom-Order PDB Writer
# ---------------------------------------------------------------------------
def fast_peptide_rama_polish(R_in, t_in, chi_in, aa_idx, kin, n_steps: int = 20):
    """GPU peptide-bond + trans-omega + light MolProbity Ramachandran polish (handles up to 800 AA!)."""
    B, L, _ = t_in.shape
    t_opt = t_in.detach().float().clone().requires_grad_(True)
    w_d = torch.zeros_like(t_opt, requires_grad=True)
    aa_b = aa_idx.unsqueeze(0).expand(B, L)
    opt = torch.optim.Adam([{"params": [t_opt], "lr": 0.032}, {"params": [w_d], "lr": 0.038}])
    loc_ncc = kin.local_pos[:, :3].float()
    lp = loc_ncc[aa_b.clamp(0, 20)]
    R_in_f = R_in.detach().float()
    for _ in range(n_steps):
        R_cur = torch.matmul(R_in_f, rodrigues_exp(w_d))
        bb3 = t_opt.unsqueeze(2) + torch.einsum("blij,blaj->blai", R_cur, lp)
        d_cn = torch.sqrt(((bb3[:, :-1, 2] - bb3[:, 1:, 0]) ** 2).sum(-1) + 1e-6)
        d_caca = torch.sqrt(((bb3[:, :-1, 1] - bb3[:, 1:, 1]) ** 2).sum(-1) + 1e-6)
        d_can = torch.sqrt(((bb3[:, :-1, 1] - bb3[:, 1:, 0]) ** 2).sum(-1) + 1e-6)
        d_cca = torch.sqrt(((bb3[:, :-1, 2] - bb3[:, 1:, 1]) ** 2).sum(-1) + 1e-6)
        (_, _), (_, _), (_, c_om) = backbone_torsions_sc(bb3)
        loss = (
            12.0 * ((d_cn - 1.329) ** 2).mean()
            + 2.5 * ((d_caca - 3.804) ** 2).mean()
            + 1.2 * ((d_can - 2.415) ** 2).mean()
            + 1.2 * ((d_cca - 2.425) ** 2).mean()
            + 2.0 * (1.0 + c_om).mean()
            + 0.45 * ((t_opt - t_in.float()) ** 2).sum(-1).mean()
        )
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        R_fin = torch.matmul(R_in_f, rodrigues_exp(w_d))
        a14 = kin(R_fin, t_opt, chi_in.float(), aa_b, use_peptide_oxygen=True)
    return a14.detach()


def write_atlas_pdb_charmm(path: str, a14_np: np.ndarray, aa_idx: np.ndarray, ref_pdb_path: str):
    """
    Write multi-model all-atom .pdb matching EXACT intra-residue heavy-atom ORDER of ATLAS CHARMM reference PDB
    so bjing2016/alphaflow's unmodified analyze_ensembles.py passes with ZERO mdtraj atom_slice reordering warnings!
    """
    res_meta = []
    res_atom_order = []
    seen_res = {}
    if os.path.exists(ref_pdb_path):
        with open(ref_pdb_path) as rf:
            for ln in rf:
                if ln.startswith("ATOM  "):
                    key = (ln[21], ln[22:27])
                    rn = ln[17:20].strip().upper()
                    if rn in STD_RES3:
                        if key not in seen_res:
                            seen_res[key] = len(res_meta)
                            res_meta.append((ln[17:20], ln[21], ln[22:27]))
                            res_atom_order.append([])
                        an = ln[12:16].strip()
                        if not an.startswith("H") and an != "OXT" and an != "OT2":
                            res_atom_order[seen_res[key]].append(an)

    L = len(aa_idx)
    use_ref = len(res_meta) == L
    if not use_ref:
        res_meta = [(AA1_TO_3[AA1[int(a)]], "A", f"{i + 1:4d} ") for i, a in enumerate(aa_idx)]

    lines = []
    for mi in range(a14_np.shape[0]):
        lines.append(f"MODEL     {mi + 1:4d}\n")
        ai = 1
        a14 = a14_np[mi]
        for ri in range(L):
            ch = AA1[int(aa_idx[ri])]
            r3, chain_id, resseq = res_meta[ri]
            std_names = ATOM14_BY_CH[ch]
            slot_map = {anm: sl for sl, anm in enumerate(std_names)}
            if use_ref and res_atom_order[ri]:
                # Follow exact reference CHARMM atom ordering!
                ordered_pairs = []
                used_slots = set()
                for ref_an in res_atom_order[ri]:
                    sl = slot_map.get(ref_an)
                    if sl is None and ch == "I" and ref_an == "CD":
                        sl = slot_map.get("CD1")
                    elif sl is None and ref_an in ("OT1", "OC1"):
                        sl = slot_map.get("O")
                    if sl is not None and sl not in used_slots:
                        ordered_pairs.append((ref_an, sl))
                        used_slots.add(sl)
                for sl, anm in enumerate(std_names):
                    if sl not in used_slots:
                        ordered_pairs.append((anm, sl))
            else:
                ordered_pairs = [(anm, sl) for sl, anm in enumerate(std_names)]

            for out_anm, sl in ordered_pairs:
                x, y, z = a14[ri, sl]
                an_fmt = f" {out_anm:<3s}" if len(out_anm) < 4 else f"{out_anm:<4s}"
                elem = out_anm[0]
                lines.append(f"ATOM  {ai:5d} {an_fmt} {r3} {chain_id}{resseq}   {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2s}\n")
                ai += 1
        lines.append("ENDMDL\n")
    lines.append("END\n")
    with open(path, "w") as f:
        f.writelines(lines)


# ---------------------------------------------------------------------------
# Strict fp64 SE(3) Equivariance Verification
# ---------------------------------------------------------------------------
@torch.no_grad()
def verify_se3_equivariance(s1: GraphDPSAAtlasSemigroupLarge, s2: DPSAAtlasSE3AllAtomFlowLarge, device: torch.device):
    L = 36
    rng = torch.Generator(device=device).manual_seed(7)
    s1_64 = copy.deepcopy(s1).double().eval()
    s2_64 = copy.deepcopy(s2).double().eval()
    t0 = torch.randn(L, 3, generator=rng, device=device, dtype=torch.float64) * 5.0
    w0 = torch.randn(L, 3, generator=rng, device=device, dtype=torch.float64) * 0.5
    R0 = rodrigues_exp(w0)
    ca_np = t0.cpu().numpy()
    nbr = torch.from_numpy(build_multiscale_graph(ca_np, np.ones(L, dtype=np.float32))).to(device)
    np_f = torch.randn(L, 40, generator=rng, device=device, dtype=torch.float64)
    esm_f = torch.randn(L, 640, generator=rng, device=device, dtype=torch.float64)
    c_env = torch.tensor([0.266, 0.07, 1.0], device=device, dtype=torch.float64)

    # Random rigid transformation (Q_rot, shift)
    Q_rot = rodrigues_exp(torch.tensor([0.7, -1.1, 0.4], device=device, dtype=torch.float64))
    shift = torch.tensor([12.3, -7.8, 4.5], device=device, dtype=torch.float64)
    R0_tr = torch.matmul(Q_rot.unsqueeze(0), R0)
    t0_tr = torch.matmul(t0, Q_rot.T) + shift

    h1 = s1_64.encode_graph(np_f, esm_f, R0, t0, nbr, c_env)
    h2 = s1_64.encode_graph(np_f, esm_f, R0_tr, t0_tr, nbr, c_env)
    s1_inv_err = float((h1 - h2).abs().max().item())

    # Stage 2 equivariance check
    B = 2
    t_s = t0.unsqueeze(0).expand(B, -1, -1) + torch.randn(B, L, 3, generator=rng, device=device, dtype=torch.float64)
    R_s = torch.matmul(R0.unsqueeze(0).expand(B, -1, -1, -1), rodrigues_exp(torch.randn(B, L, 3, generator=rng, device=device, dtype=torch.float64) * 0.2))
    chi0 = torch.randn(L, 4, generator=rng, device=device, dtype=torch.float64)
    chi_s = torch.randn(B, L, 4, generator=rng, device=device, dtype=torch.float64)
    cond = torch.randn(L, 160, generator=rng, device=device, dtype=torch.float64)
    sf = torch.tensor([0.3, 0.7], device=device, dtype=torch.float64)

    vt1, vw1, vc1 = s2_64(R_s, t_s, chi_s, R0, t0, chi0, t0, cond, c_env, nbr, sf)
    t_s_tr = torch.matmul(t_s, Q_rot.T) + shift
    R_s_tr = torch.matmul(Q_rot.view(1, 1, 3, 3), R_s)
    vt2, vw2, vc2 = s2_64(R_s_tr, t_s_tr, chi_s, R0_tr, t0_tr, chi0, t0_tr, cond, c_env, nbr, sf)

    vt_err = float((torch.matmul(vt1, Q_rot.T) - vt2).abs().max().item())
    vw_err = float((vw1 - vw2).abs().max().item())
    vc_err = float((vc1 - vc2).abs().max().item())
    del s1_64, s2_64
    return {"s1_inv": s1_inv_err, "s2_vt_eq": vt_err, "s2_vw_inv": vw_err, "s2_chi_inv": vc_err}


# ---------------------------------------------------------------------------
# Data Loading (ATLAS-1266 + mdCATH-514 + ESM-2 Auto-Caching)
# ---------------------------------------------------------------------------
def ensure_esm2_cache(items_meta: List[Tuple[str, np.ndarray, str]], device: torch.device):
    """Pre-extract and cache any missing ESM-2 (150M) per-residue embeddings cleanly on GPU."""
    todo = [(nm, aa, fp) for nm, aa, fp in items_meta if not os.path.exists(fp)]
    if not todo:
        return
    print(f"[ESM-2 Cache] Extracting {len(todo)} missing ESM-2 (150M) embeddings on {device}...", flush=True)
    os.environ.setdefault("HF_HOME", os.path.join(DATA_ROOT, "dpsa_v10", "hf_cache"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer, EsmForMaskedLM
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t30_150M_UR50D", local_files_only=True)
    mlm = EsmForMaskedLM.from_pretrained("facebook/esm2_t30_150M_UR50D", local_files_only=True).to(device).eval()
    t0 = time.time()
    with torch.no_grad():
        for i, (nm, aa_idx, fp) in enumerate(todo):
            seq = "".join(AA1[int(a)] for a in aa_idx)
            L = len(seq)
            if L <= 1020:
                enc = tok(seq, return_tensors="pt").to(device)
                hs = mlm.esm(**enc).last_hidden_state[0, 1 : 1 + L].float().cpu().numpy()
            else:
                hs = np.zeros((L, 640), dtype=np.float32)
                cnt = np.zeros((L, 1), dtype=np.float32)
                for s in range(0, L, 512):
                    sub = seq[s : min(L, s + 960)]
                    enc = tok(sub, return_tensors="pt").to(device)
                    h_sub = mlm.esm(**enc).last_hidden_state[0, 1 : 1 + len(sub)].float().cpu().numpy()
                    hs[s : s + len(sub)] += h_sub
                    cnt[s : s + len(sub)] += 1.0
                    if s + 960 >= L:
                        break
                hs /= np.maximum(cnt, 1.0)
            np.save(fp, hs.astype(np.float16))
            if (i + 1) % 200 == 0 or i + 1 == len(todo):
                print(f"  [ESM-2 Cache] {i + 1}/{len(todo)} done in {time.time() - t0:.1f}s", flush=True)
    del mlm, tok
    torch.cuda.empty_cache()


def load_atlas_proteins(npz_dir: str, csv_path: str, esm_cache: str, device: torch.device, max_len: int = 850, is_main: bool = True):
    with open(csv_path) as f:
        names = [r["name"] for r in csv.DictReader(f)]
    raw_meta = []
    loaded = []
    if is_main:
        skipped_bad = []
        for n in names:
            fp = os.path.join(npz_dir, f"{n}.npz")
            if not os.path.exists(fp) or os.path.getsize(fp) < 5000:
                continue
            try:
                with np.load(fp, allow_pickle=True) as z:
                    aa_raw = z["aa_idx"]
                    _ = z["eq_a14"].shape
                L = int(len(aa_raw))
            except Exception as e:
                skipped_bad.append((n, str(e)))
                continue
            if L < 25 or L > max_len:
                continue
            aa = REMAP_AA3_TO_AA1[np.clip(aa_raw.astype(np.int64), 0, 19)]
            esm_fp = os.path.join(esm_cache, f"{n}_esm2.npy")
            raw_meta.append((n, aa, esm_fp))
            loaded.append((n, fp, esm_fp))
        if skipped_bad:
            print(f"[load_atlas_proteins] Skipped {len(skipped_bad)} incomplete/corrupt npz: {skipped_bad[:5]}", flush=True)
        ensure_esm2_cache(raw_meta, device)

    if dist.is_initialized():
        obj = [loaded]
        dist.broadcast_object_list(obj, src=0)
        loaded = obj[0]
        dist.barrier()

    items = []
    for n, fp, esm_fp in loaded:
        try:
            with np.load(fp, allow_pickle=True) as z:
                d = {k: z[k] for k in z.files}
            aa = REMAP_AA3_TO_AA1[np.clip(d["aa_idx"].astype(np.int64), 0, 19)]
            d["aa_idx"] = aa
            L = len(aa)
            esm = np.load(esm_fp).astype(np.float32)
        except Exception as e:
            if is_main:
                print(f"[load_atlas_proteins] Warning skipping {n} during read: {e}", flush=True)
            continue
        if esm.shape[0] != L:
            continue
        node_phys, esm_f, nbr_idx = build_node_features(d, esm)
        crys_a14 = d["crys_a14"].astype(np.float32)
        R0, t0 = bb_to_frames(torch.from_numpy(crys_a14[:, :4]))
        eq_a14 = d["eq_a14"].astype(np.float16)
        eq_ca = eq_a14[:, :, 1, :].astype(np.float32)
        # Approximate ground-truth ensemble pairwise RMSD (scalar for global amplitude calibration!)
        n_eq = eq_ca.shape[0]
        if n_eq >= 4:
            sub_idx = np.linspace(0, n_eq - 1, min(16, n_eq), dtype=int)
            sub = eq_ca[sub_idx]
            pw_d = np.sqrt(np.mean(np.sum((sub[:, None] - sub[None, :]) ** 2, axis=-1), axis=-1))
            tri = pw_d[np.triu_indices(len(sub), k=1)]
            gt_pw = float(np.median(tri))
        else:
            gt_pw = float(np.sqrt(2.0 * np.mean(d["ref_rmsf"] ** 2)))

        items.append({
            "source": "atlas",
            "name": n,
            "L": L,
            "temp_K": 300.0,
            "is_atlas": 1.0,
            "aa_idx": aa,
            "node_phys": node_phys,
            "esm": esm_f.astype(np.float16),
            "nbr_idx": nbr_idx,
            "R0": R0.numpy().astype(np.float32),
            "t0": t0.numpy().astype(np.float32),
            "crys_a14": crys_a14,
            "a14_mask": d["a14_mask"].astype(np.float32),
            "crys_chi": d["crys_chi"].astype(np.float32),
            "chi_mask": d["chi_mask"].astype(np.float32),
            "anm_vecs": d["anm_vecs"].astype(np.float32),
            "anm_vals": d["anm_vals"].astype(np.float32),
            "eq_ca_mean": d["eq_ca_mean"].astype(np.float32),
            "ref_rmsf": d["ref_rmsf"].astype(np.float32),
            "gt_pw_rmsd": gt_pw,
            "md_pc_vecs": d["md_pc_vecs"].astype(np.float32),
            "md_pc_vals": d["md_pc_vals"].astype(np.float32),
            "kin_disp_mean": d["kin_disp"].astype(np.float32).mean(axis=0),  # (11, L)
            "eq_bb_cpu": eq_a14[:, :, :4].copy(),  # float16 (N_eq, L, 4, 3)
            "eq_chi_cpu": d["eq_chi"].astype(np.float16).copy(),
        })
    return items


def load_mdcath_joint_proteins(npz_dir: str, esm_cache: str, temps_to_use=(0, 1, 2)):
    """
    Load 514 zero-leakage mdCATH joint domains at native-to-melting temperatures (320, 348, 379 K)
    into the exact unified item schema for joint pretraining with ATLAS!
    """
    items = []
    for fp in sorted(glob.glob(os.path.join(npz_dir, "*.npz"))):
        nm = os.path.splitext(os.path.basename(fp))[0]
        esm_fp = os.path.join(esm_cache, f"{nm}_esm2.npy")
        if not os.path.exists(esm_fp):
            continue
        z = np.load(fp, allow_pickle=True)
        aa = z["aa_idx"].astype(np.int64)
        L = len(aa)
        esm = np.load(esm_fp).astype(np.float32)
        if esm.shape[0] != L:
            continue
        d = {k: z[k] for k in z.files}
        node_phys, esm_f, nbr_idx = build_node_features(d, esm)
        crys_a14 = d["crys_a14"].astype(np.float32)
        R0, t0 = bb_to_frames(torch.from_numpy(crys_a14[:, :4]))
        R0_np, t0_np = R0.numpy().astype(np.float32), t0.numpy().astype(np.float32)

        t_valid = d["temp_valid"].astype(bool)
        eq_bb_all = d["eq_bb"]
        eq_chi_all = d["eq_chi"]
        eq_tidx = d["eq_tidx"]
        for ti in temps_to_use:
            if not t_valid[ti]:
                continue
            m = eq_tidx == ti
            if m.sum() < 8:
                continue
            eq_bb_t = eq_bb_all[m]
            eq_chi_t = eq_chi_all[m]
            rmsf_t = d["ref_rmsf_T"][ti].astype(np.float32)
            gt_pw = float(np.sqrt(2.0 * np.mean(rmsf_t ** 2)))
            items.append({
                "source": "mdcath",
                "name": f"{nm}_T{int(MDCATH_TEMPS[ti])}",
                "L": L,
                "temp_K": float(MDCATH_TEMPS[ti]),
                "is_atlas": 0.0,
                "aa_idx": aa,
                "node_phys": node_phys,
                "esm": esm_f.astype(np.float16),
                "nbr_idx": nbr_idx,
                "R0": R0_np,
                "t0": t0_np,
                "crys_a14": crys_a14,
                "a14_mask": d["a14_mask"].astype(np.float32),
                "crys_chi": d["crys_chi"].astype(np.float32),
                "chi_mask": d["chi_mask"].astype(np.float32),
                "anm_vecs": d["anm_vecs"].astype(np.float32),
                "anm_vals": d["anm_vals"].astype(np.float32),
                "eq_ca_mean": d["eq_ca_mean_T"][ti].astype(np.float32),
                "ref_rmsf": rmsf_t,
                "gt_pw_rmsd": gt_pw,
                "md_pc_vecs": d["md_pc_vecs_T"][ti].astype(np.float32),
                "md_pc_vals": d["md_pc_vals_T"][ti].astype(np.float32),
                "kin_disp_mean": d["kin_disp_T"][ti].astype(np.float32),
                "eq_bb_cpu": eq_bb_t.copy(),
                "eq_chi_cpu": eq_chi_t.copy(),
            })
    return items


def item_to_gpu(it: Dict[str, Any], device: torch.device) -> Dict[str, torch.Tensor]:
    inv_t = 380.0 / float(it["temp_K"]) - 1.0
    return {
        "aa_idx": torch.from_numpy(it["aa_idx"]).to(device),
        "node_phys": torch.from_numpy(it["node_phys"]).to(device),
        "esm": torch.from_numpy(it["esm"].astype(np.float32)).to(device),
        "nbr_idx": torch.from_numpy(it["nbr_idx"]).to(device),
        "R0": torch.from_numpy(it["R0"]).to(device),
        "t0": torch.from_numpy(it["t0"]).to(device),
        "crys_chi": torch.from_numpy(it["crys_chi"]).to(device),
        "chi_mask": torch.from_numpy(it["chi_mask"]).to(device),
        "anm_vecs": torch.from_numpy(it["anm_vecs"]).to(device),
        "anm_vals": torch.from_numpy(it["anm_vals"]).to(device),
        "eq_ca_mean": torch.from_numpy(it["eq_ca_mean"]).to(device),
        "ref_rmsf": torch.from_numpy(it["ref_rmsf"]).to(device),
        "md_pc_vecs": torch.from_numpy(it["md_pc_vecs"]).to(device),
        "md_pc_vals": torch.from_numpy(it["md_pc_vals"]).to(device),
        "kin_disp_mean": torch.from_numpy(it["kin_disp_mean"]).to(device),
        "c_env": torch.tensor([inv_t, inv_t * inv_t, float(it["is_atlas"])], device=device, dtype=torch.float32),
    }


# ---------------------------------------------------------------------------
# Stage 1 Loss (Kinetics CRPS + Mean Shift RMWD-trans + RMSF Pearson + Top-8 MD PC Covariance!)
# ---------------------------------------------------------------------------
def stage1_loss(
    s1: GraphDPSAAtlasSemigroupLarge,
    g: Dict[str, torch.Tensor],
    gt_pw: float,
    w_1d_A: torch.Tensor,
    D_1d: torch.Tensor,
    pw_hist: Optional[List[Tuple[float, float]]] = None,
):
    L = g["t0"].shape[0]
    use_ckpt = L > 280
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_r = s1.encode_graph(g["node_phys"], g["esm"], g["R0"], g["t0"], g["nbr_idx"], g["c_env"], use_ckpt=use_ckpt)
    # Run ETD-1 semigroup & collective covariance strictly in fp32 for zero-NaN numerical precision!
    with torch.amp.autocast("cuda", enabled=False):
        h_rf = h_r.float()
        p_tr = s1.rollout_kinetics(h_rf, g["nbr_idx"], g["c_env"].float(), KIN_TIMES_NS)  # (11, L, m)
        p_eq = p_tr[2:].mean(0)
        mu_ca, B_modes, loc_std, pred_rmsf, _ = s1.predict_ensemble_moments(
            h_rf, p_eq, g["R0"].float(), g["t0"].float(), g["anm_vecs"].float(), g["anm_vals"].float(), g["c_env"].float()
        )

    # All physics losses in exact fp32
    p_tr_f = p_tr.float()
    # 1. Explicit 0 -> 100 ns time-resolved kinetics CRPS + expectation Huber
    y_kin = g["kin_disp_mean"][1:]  # (10, L)
    p_k = p_tr_f[1:]                # (10, L, m)
    pred_k_mean = (p_k * w_1d_A.view(1, 1, -1)).sum(-1)
    l_kin_h = F.smooth_l1_loss(pred_k_mean, y_kin, beta=0.5)
    t1_c = (p_k * torch.abs(w_1d_A.view(1, 1, -1) - y_kin.unsqueeze(-1))).sum(-1)
    t2_c = 0.5 * torch.einsum("tli,ij,tlj->tl", p_k, D_1d, p_k)
    l_kin = l_kin_h + 0.6 * (t1_c - t2_c).mean()

    # 2. Aqueous Equilibrium Mean Shift (directly attacks RMWD trans!)
    gt_mu = g["eq_ca_mean"]
    l_mu_coord = F.smooth_l1_loss(mu_ca, gt_mu, beta=0.5)
    # Multi-scale pairwise distance preservation on equilibrium mean structure
    d_mu_nb = torch.sqrt(((mu_ca[g["nbr_idx"]] - mu_ca.unsqueeze(1)) ** 2).sum(-1) + 1e-4)
    d_gt_nb = torch.sqrt(((gt_mu[g["nbr_idx"]] - gt_mu.unsqueeze(1)) ** 2).sum(-1) + 1e-4)
    l_mu_dist = F.smooth_l1_loss(d_mu_nb, d_gt_nb, beta=0.5)
    l_mu = 1.8 * l_mu_coord + 0.9 * l_mu_dist

    # 3. Per-Residue RMSF + Log-RMSF + Within-Protein Pearson Correlation + Global Pairwise RMSD!
    gt_rmsf = g["ref_rmsf"]
    l_rmsf_h = F.smooth_l1_loss(pred_rmsf, gt_rmsf, beta=0.35)
    l_rmsf_log = F.smooth_l1_loss(torch.log1p(pred_rmsf), torch.log1p(gt_rmsf), beta=0.15)
    pm = pred_rmsf - pred_rmsf.mean()
    gm = gt_rmsf - gt_rmsf.mean()
    corr_r = (pm * gm).sum() / (torch.sqrt((pm * pm).sum() + 1e-6) * torch.sqrt((gm * gm).sum() + 1e-6))
    l_rmsf_corr = 1.0 - corr_r
    pred_pw = torch.sqrt(2.0 * (pred_rmsf ** 2).mean() + 1e-6)
    gt_pw_t = torch.tensor(gt_pw, device=pred_rmsf.device, dtype=pred_rmsf.dtype)
    l_pw = (
        1.4 * F.smooth_l1_loss(pred_pw, gt_pw_t, beta=0.25)
        + 1.2 * F.smooth_l1_loss(torch.log1p(pred_pw), torch.log1p(gt_pw_t), beta=0.12)
        + 0.8 * F.smooth_l1_loss(pred_rmsf.mean(), gt_rmsf.mean(), beta=0.20)
    )
    # Cross-protein pairwise contrast loss against recent 24-protein history (directly lifts Pairwise RMSD r & Global RMSF r!)
    if pw_hist is not None and len(pw_hist) >= 6:
        hp = torch.tensor([x[0] for x in pw_hist], device=pred_pw.device, dtype=pred_pw.dtype)
        hg = torch.tensor([x[1] for x in pw_hist], device=pred_pw.device, dtype=pred_pw.dtype)
        l_pw_rank = F.smooth_l1_loss(pred_pw - hp, gt_pw_t - hg, beta=0.30).mean()
        l_pw = l_pw + 1.2 * l_pw_rank
    l_rmsf = 1.4 * l_rmsf_h + 1.0 * l_rmsf_log + 0.85 * l_rmsf_corr + l_pw

    # 4. Exact O(L * 48 * 8) Top-8 MD Principal Component Covariance & Subspace Overlap Loss!
    U_md = g["md_pc_vecs"]   # (L, 3, 8)
    lam_md = g["md_pc_vals"] # (8,)
    M = torch.einsum("lik,lij->kj", U_md, B_modes)  # (8, 48)
    proj_var = (M ** 2).sum(dim=-1)                 # (8,) variance of B along each MD PC k!
    l_pc_eval = F.smooth_l1_loss(torch.log1p(proj_var), torch.log1p(lam_md), beta=0.25)
    # Exact Frobenius norm ||B B^T - U Lambda U^T||_F / trace (sqrt prevents quartic gradient spikes!)
    BtB = torch.einsum("lij,lik->jk", B_modes, B_modes)  # (48, 48)
    tr_norm = (lam_md.sum().clamp(min=2.0)) ** 2
    frob2 = ((BtB ** 2).sum() + (lam_md ** 2).sum() - 2.0 * (lam_md * proj_var).sum()).clamp(min=0.0) / tr_norm
    frob_norm = torch.sqrt(frob2 + 1e-4)
    # Subspace overlap ratio on top-4 dominant modes
    w4 = torch.tensor([0.45, 0.25, 0.18, 0.12], device=M.device)
    top4_cap = (w4 * (proj_var[:4] / (lam_md[:4] + 0.5)).clamp(max=1.5)).sum()
    l_pc = 0.85 * l_pc_eval + 1.0 * frob_norm + 0.35 * F.relu(0.95 - top4_cap)

    total = 0.55 * l_kin + l_mu + l_rmsf + l_pc
    return total, {
        "tot": float(total.item()), "kin": float(l_kin.item()), "mu": float(l_mu_coord.item()),
        "rmsf": float(l_rmsf_h.item()), "corr": float(corr_r.item()), "pc": float(l_pc.item()),
        "pred_pw": float(pred_pw.detach().item()),
    }


@torch.no_grad()
def eval_stage1_val(s1: GraphDPSAAtlasSemigroupLarge, val_items: List[Dict[str, Any]], device: torch.device, w_1d_A: torch.Tensor):
    s1.eval()
    rmsf_rs, mu_rmsds, pc1_caps, kin_rs, pw_pr, pw_gt = [], [], [], [], [], []
    for it in val_items:
        g = item_to_gpu(it, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_r = s1.encode_graph(g["node_phys"], g["esm"], g["R0"], g["t0"], g["nbr_idx"], g["c_env"])
        with torch.amp.autocast("cuda", enabled=False):
            h_rf = h_r.float()
            p_tr = s1.rollout_kinetics(h_rf, g["nbr_idx"], g["c_env"].float(), KIN_TIMES_NS)
            p_eq = p_tr[2:].mean(0)
            mu_ca, B_modes, _, pred_rmsf, _ = s1.predict_ensemble_moments(
                h_rf, p_eq, g["R0"].float(), g["t0"].float(), g["anm_vecs"].float(), g["anm_vals"].float(), g["c_env"].float()
            )
        pr = np.nan_to_num(pred_rmsf.cpu().numpy(), nan=0.0, posinf=10.0, neginf=0.0)
        gt = it["ref_rmsf"]
        rmsf_rs.append(float(pearsonr(pr, gt)[0]) if np.std(pr) > 1e-6 else 0.0)
        mu_rmsds.append(float(torch.sqrt(((mu_ca - g["eq_ca_mean"]) ** 2).sum(-1).mean()).item()))
        M = torch.einsum("lik,lij->kj", g["md_pc_vecs"], B_modes)
        pv = (M ** 2).sum(-1)
        pc1_caps.append(float((pv[:3].sum() / g["md_pc_vals"][:3].sum().clamp(min=1e-4)).item()))
        pr_k = np.nan_to_num((p_tr[-1].float() * w_1d_A.unsqueeze(0)).sum(-1).cpu().numpy(), nan=0.0)
        kin_rs.append(float(pearsonr(pr_k, it["kin_disp_mean"][-1])[0]) if np.std(pr_k) > 1e-6 else 0.0)
        pw_pr.append(float(np.sqrt(2.0 * np.mean(pr ** 2))))
        pw_gt.append(it["gt_pw_rmsd"])
    return {
        "val_rmsf_r": float(np.median(rmsf_rs)),
        "val_rmsf_r_mean": float(np.mean(rmsf_rs)),
        "val_pw_r": float(pearsonr(pw_pr, pw_gt)[0]) if len(pw_pr) > 3 else 0.0,
        "val_mu_rmsd_A": float(np.mean(mu_rmsds)),
        "val_pc3_ratio": float(np.mean(pc1_caps)),
        "val_kin100_r": float(np.mean(kin_rs)),
    }


# ---------------------------------------------------------------------------
# Precompute Stage-1 Priors + Deep 96D Bridge for Stage 2 Training & Inference
# ---------------------------------------------------------------------------
@torch.no_grad()
def attach_stage1_outputs(s1: GraphDPSAAtlasSemigroupLarge, items: List[Dict[str, Any]], device: torch.device):
    s1.eval()
    for it in items:
        g = item_to_gpu(it, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_r = s1.encode_graph(g["node_phys"], g["esm"], g["R0"], g["t0"], g["nbr_idx"], g["c_env"])
        with torch.amp.autocast("cuda", enabled=False):
            h_rf = h_r.float()
            p_tr = s1.rollout_kinetics(h_rf, g["nbr_idx"], g["c_env"].float(), KIN_TIMES_NS)
            p_eq = p_tr[2:].mean(0)
            mu_ca, B_modes, loc_std, pred_rmsf, h_br = s1.predict_ensemble_moments(
                h_rf, p_eq, g["R0"].float(), g["t0"].float(), g["anm_vecs"].float(), g["anm_vals"].float(), g["c_env"].float()
            )
            cond_s2 = torch.cat([
                g["node_phys"], p_eq.float(), g["chi_mask"], pred_rmsf.unsqueeze(-1) / 3.0,
                h_br.float(), g["c_env"].unsqueeze(0).expand(it["L"], -1),
            ], dim=-1)  # 40 + 16 + 4 + 1 + 96 + 3 = 160D!
        it["s1_mu"] = mu_ca.cpu().numpy().astype(np.float32)
        it["s1_B"] = B_modes.cpu().numpy().astype(np.float16)
        it["s1_loc_std"] = loc_std.cpu().numpy().astype(np.float32)
        it["s1_rmsf"] = pred_rmsf.cpu().numpy().astype(np.float32)
        it["cond_s2"] = cond_s2.cpu().numpy().astype(np.float16)
        it["s1_p_traj"] = p_tr.float().cpu().numpy().astype(np.float16)


# ---------------------------------------------------------------------------
# Stage 2 Loss (OT-CFM + Mean Anchor + Contact-Switching P(d<8A) + Ramachandran Torsions!)
# ---------------------------------------------------------------------------
def stage2_step_loss(
    s2_mod: nn.Module,
    it: Dict[str, Any],
    loc_ncc: torch.Tensor,
    device: torch.device,
):
    L = it["L"]
    n_eq = it["eq_bb_cpu"].shape[0]
    B = 10 if L <= 240 else (6 if L <= 420 else (4 if L <= 680 else 2))
    B = min(B, n_eq)
    fidx = np.random.choice(n_eq, size=B, replace=False)

    R0 = torch.from_numpy(it["R0"]).to(device)
    t0 = torch.from_numpy(it["t0"]).to(device)
    chi0 = torch.from_numpy(it["crys_chi"]).to(device)
    chi_mask = torch.from_numpy(it["chi_mask"]).to(device)
    aa_idx = torch.from_numpy(it["aa_idx"]).to(device)
    nbr_idx = torch.from_numpy(it["nbr_idx"]).to(device)
    mu_ca = torch.from_numpy(it["s1_mu"]).to(device)
    B_modes = torch.from_numpy(it["s1_B"].astype(np.float32)).to(device)
    loc_std = torch.from_numpy(it["s1_loc_std"]).to(device)
    cond_s2 = torch.from_numpy(it["cond_s2"].astype(np.float32)).to(device)
    eq_ca_mean = torch.from_numpy(it["eq_ca_mean"]).to(device)
    inv_t = 380.0 / float(it["temp_K"]) - 1.0
    c_env = torch.tensor([inv_t, inv_t * inv_t, float(it["is_atlas"])], device=device, dtype=torch.float32)

    eq_bb = torch.from_numpy(it["eq_bb_cpu"][fidx].astype(np.float32)).to(device)   # (B, L, 4, 3)
    chi1 = torch.from_numpy(it["eq_chi_cpu"][fidx].astype(np.float32)).to(device)   # (B, L, 4)
    R1, t1 = bb_to_frames(eq_bb)

    # Correlated Stage-1 prior + Mini-Batch Optimal Transport coupling
    t_init = GraphDPSAAtlasSemigroupLarge.sample_prior_ca(mu_ca, B_modes, loc_std, R0, B)
    with torch.no_grad():
        dm_ot = torch.cdist(t_init.reshape(B, -1), t1.reshape(B, -1)).cpu().numpy()
        _, col_ind = linear_sum_assignment(dm_ot)
        col_t = torch.from_numpy(col_ind).to(device)
        t1 = t1[col_t]; R1 = R1[col_t]; chi1 = chi1[col_t]; eq_bb = eq_bb[col_t]

    R_init = torch.matmul(R0.unsqueeze(0).expand(B, L, 3, 3), rodrigues_exp(torch.randn(B, L, 3, device=device) * 0.25))
    chi_init = wrap_angle(chi0.unsqueeze(0).expand(B, L, 4) + torch.randn(B, L, 4, device=device) * 1.1)

    # Logit-Normal flow-time sampling (concentrates capacity on critical mid-to-late geometry!)
    s = torch.sigmoid(torch.randn(B, device=device) * 1.05).clamp(0.02, 0.98)
    s3 = s.view(B, 1, 1)
    t_s = (1.0 - s3) * t_init + s3 * t1

    R_rel = torch.matmul(R_init.transpose(-1, -2), R1)
    tr_r = ((R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2] - 1.0) * 0.5).clamp(-0.9999, 0.9999)
    ang = torch.acos(tr_r)
    skew = torch.stack([
        R_rel[..., 2, 1] - R_rel[..., 1, 2],
        R_rel[..., 0, 2] - R_rel[..., 2, 0],
        R_rel[..., 1, 0] - R_rel[..., 0, 1],
    ], dim=-1)
    fac = torch.where(ang > 1e-4, ang / (2.0 * torch.sin(ang).clamp(min=1e-5)), torch.full_like(ang, 0.5))
    w_rel = skew * fac.unsqueeze(-1)
    R_s = torch.matmul(R_init, rodrigues_exp(s3 * w_rel))
    dchi_t = wrap_angle(chi1 - chi_init)
    chi_s = wrap_angle(chi_init + s3 * dchi_t)

    use_ckpt = L > 240
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        vt_p, vw_p, vc_p = s2_mod(R_s, t_s, chi_s, R0, t0, chi0, mu_ca, cond_s2, c_env, nbr_idx, s, use_ckpt=use_ckpt)

    vt_p, vw_p, vc_p = vt_p.float(), vw_p.float(), vc_p.float()
    l_t = ((vt_p - (t1 - t_init) / 5.0) ** 2).mean()
    l_w = ((vw_p - w_rel) ** 2).mean()
    cm = chi_mask.unsqueeze(0).expand(B, L, 4)
    l_chi = (((vc_p - dchi_t) ** 2) * cm).sum() / (cm.sum() + 1e-6)

    # Predicted endpoint physics losses (weighted by s^2 so clean endpoints are razor sharp!)
    t1_hat = t_s + (1.0 - s3) * 5.0 * vt_p
    R1_hat = torch.matmul(R_s, rodrigues_exp((1.0 - s3) * vw_p))
    lp = loc_ncc[aa_idx.clamp(0, 20)].unsqueeze(0).expand(B, L, 3, 3)
    bb_h = t1_hat.unsqueeze(2) + torch.einsum("blij,blaj->blai", R1_hat, lp)

    # 1. Peptide geometry + differentiable Ramachandran (phi, psi, omega) torsion matching!
    d_cn = torch.sqrt(((bb_h[:, :-1, 2] - bb_h[:, 1:, 0]) ** 2).sum(-1) + 1e-6)
    d_caca = torch.sqrt(((bb_h[:, :-1, 1] - bb_h[:, 1:, 1]) ** 2).sum(-1) + 1e-6)
    l_pep = 2.0 * ((d_cn - 1.329) ** 2).mean() + ((d_caca - 3.804) ** 2).mean()

    (sp_h, cp_h), (sq_h, cq_h), (so_h, co_h) = backbone_torsions_sc(bb_h)
    (sp_g, cp_g), (sq_g, cq_g), (so_g, co_g) = backbone_torsions_sc(eq_bb)
    sw = (s * s).view(B, 1)
    l_rama = (
        sw * ((sp_h - sp_g) ** 2 + (cp_h - cp_g) ** 2 + (sq_h - sq_g) ** 2 + (cq_h - cq_g) ** 2 + 0.5 * ((so_h - so_g) ** 2 + (co_h - co_g) ** 2))
    ).mean()

    # 2. Multi-scale k=32 pairwise distance + Soft Contact Switching Probability P(d < 8A)!
    d_nb_h = torch.sqrt(((t1_hat[:, nbr_idx] - t1_hat.unsqueeze(2)) ** 2).sum(-1) + 1e-4)
    d_nb_g = torch.sqrt(((t1[:, nbr_idx] - t1.unsqueeze(2)) ** 2).sum(-1) + 1e-4)
    l_nb = ((d_nb_h - d_nb_g) ** 2).mean() / 8.0
    p_cont_h = torch.sigmoid((8.0 - d_nb_h) / 0.65).mean(dim=0)  # ensemble contact prob across batch!
    p_cont_g = torch.sigmoid((8.0 - d_nb_g) / 0.65).mean(dim=0)
    l_cont = F.mse_loss(p_cont_h, p_cont_g) * 6.0

    # 3. Ensemble mean-position anchor (keeps RMWD trans locked tight!) + steric clash hinge
    l_mean = F.smooth_l1_loss(t1_hat.mean(dim=0), eq_ca_mean, beta=0.4) * 0.25
    clash = F.relu(3.35 - d_nb_h[:, :, :K_LOCAL]).pow(2).mean() * 2.0

    w_ep = float((s * s).mean().item())
    loss = l_t + 0.35 * l_w + 0.45 * l_chi + w_ep * (0.18 * l_pep + 0.35 * l_rama + 0.45 * l_nb + 0.35 * l_cont + l_mean + clash)
    return loss, {
        "tot": float(loss.item()), "lt": float(l_t.item()), "lchi": float(l_chi.item()),
        "rama": float(l_rama.item()), "cont": float(l_cont.item()),
    }


def main():
    ap = argparse.ArgumentParser(description="DPSA v4.0 Scaling (49.22M Trainable Params, 1,112 ATLAS + 514 mdCATH)")
    ap.add_argument("--out-dir", default=os.path.join(DATA_ROOT, "dpsa_v40", "atlas_large_49m"))
    ap.add_argument("--pdb-out-dir", default=os.path.join(DATA_ROOT, "dpsa_v40", "atlas_large_pdbs"))
    ap.add_argument("--phase", choices=["s1", "s2", "gen", "all"], default="all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--s1-joint-epochs", type=int, default=35)
    ap.add_argument("--s1-ft-epochs", type=int, default=25)
    ap.add_argument("--s2-joint-steps", type=int, default=22000)
    ap.add_argument("--s2-ft-steps", type=int, default=16000)
    ap.add_argument("--n-samples", type=int, default=250)
    ap.add_argument("--no-mdcath", action="store_true")
    ap.add_argument("--s1-init-ckpt", default=None, help="Optional warm-start Stage-1 checkpoint")
    ap.add_argument("--s2-init-ckpt", default=None, help="Optional warm-start Stage-2 checkpoint")
    ap.add_argument("--s1-ft-lr", type=float, default=6e-5)
    ap.add_argument("--s1-wd", type=float, default=8e-3)
    ap.add_argument("--mdcath-temps", default="0,1,2", help="Comma-separated mdCATH temp indices (0=320K,1=348K,2=379K)")
    ap.add_argument("--s1-ft-mix-mdcath320", action="store_true", help="Mix 20% 320K mdCATH during S1-FT for fold regularization")
    ap.add_argument("--gen-shard", default="0/1", help="Shard index/total for parallel multi-GPU test ensemble generation, e.g. 0/2 and 1/2")
    args = ap.parse_args()

    # Optional torchrun DDP support
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        dist.init_process_group(backend="nccl", device_id=device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_main = local_rank == 0

    if is_main:
        os.makedirs(args.out_dir, exist_ok=True)
        os.makedirs(args.pdb_out_dir, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    # Load canonical kin geometry & 1D log-displacement grid (falls back to built-in ideal geometry if v3 ckpt absent)
    v3_ck_path = os.path.join(DATA_ROOT, "dpsa_v30", "atlas_dpsa", "ckpt_dpsa_atlas_300k.pt")
    kin = AllAtomKinematics().to(device).eval()
    if os.path.exists(v3_ck_path):
        v3_ck = torch.load(v3_ck_path, map_location="cpu", weights_only=False)
        kin.load_state_dict(v3_ck["kin"], strict=True)
        centers_1d = torch.as_tensor(v3_ck["centers_1d"], dtype=torch.float32)
        sigma_1d = float(v3_ck["sigma_1d"])
    else:
        centers_1d = torch.linspace(0.0, math.log1p(12.0), 16, dtype=torch.float32)
        sigma_1d = float((centers_1d[1] - centers_1d[0]).item() * 0.85)
    w_1d_A = torch.expm1(centers_1d.to(device))
    D_1d = torch.abs(w_1d_A.unsqueeze(1) - w_1d_A.unsqueeze(0))

    # Build 49.22M trainable models (23.62M Stage 1 + 25.60M Stage 2)
    torch.manual_seed(args.seed + local_rank); np.random.seed(args.seed + local_rank)
    s1 = GraphDPSAAtlasSemigroupLarge(
        centers_1d=centers_1d, sigma_1d=sigma_1d,
        phys_dim=40, esm_dim=640, dim=384, edge_dim=64, depth=9, n_heads=8, m_loc=16, k_anm=K_ANM, k_gnn_modes=24, bridge_dim=96,
    ).to(device)
    s2 = DPSAAtlasSE3AllAtomFlowLarge(cond_dim=160, dim=384, depth=10, n_heads=8, n_pts=4).to(device)

    p_s1 = sum(p.numel() for p in s1.parameters())
    p_s2 = sum(p.numel() for p in s2.parameters())
    if is_main:
        print(f"=== DPSA v4.0 Scaling Architecture: Stage1={p_s1:,} ({p_s1/1e6:.2f}M) + Stage2={p_s2:,} ({p_s2/1e6:.2f}M) = TOTAL {p_s1+p_s2:,} ({(p_s1+p_s2)/1e6:.2f}M) params! ===", flush=True)
        eq_check = verify_se3_equivariance(s1, s2, device)
        print(f"=== Strict fp64 SE(3) Equivariance Audit: {eq_check} ===", flush=True)
        assert eq_check["s1_inv"] < 1e-9 and eq_check["s2_vt_eq"] < 1e-9 and eq_check["s2_vw_inv"] < 1e-9 and eq_check["s2_chi_inv"] < 1e-9

    # Load ALL datasets (skip train/val when only generating test ensembles!)
    t_ld = time.time()
    if args.phase == "gen":
        atlas_tr, atlas_va, mdcath_tr = [], [], []
    else:
        atlas_tr = load_atlas_proteins(
            os.path.join(DATA_ROOT, "dpsa_v30", "atlas_train_npz"), os.path.join(DATA_ROOT, "dpsa_v30", "atlas_splits", "atlas_train.csv"),
            os.path.join(DATA_ROOT, "dpsa_v30", "atlas_esm2_cache"), device, max_len=850, is_main=is_main,
        )
        if is_main:
            print(f"  [Loaded atlas_tr={len(atlas_tr)} in {time.time()-t_ld:.1f}s]", flush=True)
        atlas_va = load_atlas_proteins(
            os.path.join(DATA_ROOT, "dpsa_v30", "atlas_train_npz"), os.path.join(DATA_ROOT, "dpsa_v30", "atlas_splits", "atlas_val.csv"),
            os.path.join(DATA_ROOT, "dpsa_v30", "atlas_esm2_cache"), device, max_len=850, is_main=is_main,
        )
        t_inds = tuple(int(x) for x in args.mdcath_temps.split(",") if x.strip())
        mdcath_tr = [] if args.no_mdcath else load_mdcath_joint_proteins(
            os.path.join(DATA_ROOT, "dpsa_v40", "mdcath_joint_npz"), os.path.join(DATA_ROOT, "dpsa_v40", "mdcath_esm2_cache"), temps_to_use=t_inds,
        )
    atlas_te = load_atlas_proteins(
        os.path.join(DATA_ROOT, "dpsa_v30", "atlas_test_npz"), os.path.join(DATA_ROOT, "dpsa_v30", "atlas_splits", "atlas_test.csv"),
        os.path.join(DATA_ROOT, "dpsa_v30", "atlas_esm2_cache"), device, max_len=850, is_main=is_main,
    )
    if is_main:
        print(f"[Data Ready in {time.time()-t_ld:.1f}s] ATLAS train={len(atlas_tr)} | val={len(atlas_va)} | test={len(atlas_te)} | mdCATH joint (320-379K)={len(mdcath_tr)} trajectories!", flush=True)

    s1_ckpt_path = os.path.join(args.out_dir, "ckpt_s1_large.pt")
    full_ckpt_path = os.path.join(args.out_dir, "ckpt_dpsa_v40_atlas_large_49m.pt")

    # =========================================================================
    # STAGE 1: JOINT PRETRAINING (ATLAS + mdCATH) -> ATLAS 300 K FINE-TUNING
    # =========================================================================
    if args.phase in ("s1", "all"):
        if is_main:
            if args.s1_init_ckpt and os.path.exists(args.s1_init_ckpt):
                ck_init = torch.load(args.s1_init_ckpt, map_location=device, weights_only=False)
                s1.load_state_dict(ck_init["s1"], strict=True)
                print(f"[S1 Warm-Start] Loaded initial weights from {args.s1_init_ckpt}", flush=True)
            s1_ema = copy.deepcopy(s1).eval()
            joint_pool = atlas_tr + mdcath_tr
            best_score = -1e9
            best_sd = None

            def run_s1_phase(tag, pool, n_epochs, lr_max, lr_min, ema_decay, accum=4, wd=2e-3):
                nonlocal best_score, best_sd
                if n_epochs <= 0 or not pool:
                    return
                opt = torch.optim.AdamW(s1.parameters(), lr=lr_max, weight_decay=wd)
                tot_steps = max(1, (n_epochs * len(pool)) // accum)
                warmup_steps = min(200, max(20, tot_steps // 15))
                def lr_lambda(st):
                    if st < warmup_steps:
                        return float(st + 1) / float(warmup_steps)
                    prog = float(st - warmup_steps) / float(max(1, tot_steps - warmup_steps))
                    return (lr_min / lr_max) + 0.5 * (1.0 - lr_min / lr_max) * (1.0 + math.cos(math.pi * min(prog, 1.0)))
                sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
                t0 = time.time()
                pw_hist: List[Tuple[float, float]] = []
                for ep in range(1, n_epochs + 1):
                    s1.train()
                    order = np.random.permutation(len(pool))
                    opt.zero_grad()
                    acc_loss = 0.0
                    acc_cnt = 0
                    skipped = 0
                    for step_i, idx in enumerate(order):
                        it = pool[idx]
                        g = item_to_gpu(it, device)
                        use_hist = pw_hist if it["source"] == "atlas" else None
                        loss, stats = stage1_loss(s1, g, it["gt_pw_rmsd"], w_1d_A, D_1d, pw_hist=use_hist)
                        if not torch.isfinite(loss):
                            skipped += 1
                            opt.zero_grad()
                            continue
                        if it["source"] == "atlas":
                            pw_hist.append((stats["pred_pw"], float(it["gt_pw_rmsd"])))
                            if len(pw_hist) > 24:
                                pw_hist.pop(0)
                        (loss / accum).backward()
                        acc_loss += stats["tot"]; acc_cnt += 1
                        if (step_i + 1) % accum == 0 or (step_i + 1) == len(order):
                            gn = torch.nn.utils.clip_grad_norm_(s1.parameters(), 1.0)
                            if torch.isfinite(gn):
                                opt.step(); sch.step()
                                with torch.no_grad():
                                    for pe, pm in zip(s1_ema.parameters(), s1.parameters()):
                                        pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)
                            else:
                                skipped += 1
                            opt.zero_grad()
                    if ep % 2 == 0 or ep == 1 or ep == n_epochs:
                        val_m = eval_stage1_val(s1_ema, atlas_va, device, w_1d_A)
                        score = val_m["val_rmsf_r"] + 0.5 * val_m["val_pw_r"] - 0.15 * val_m["val_mu_rmsd_A"] + 0.15 * min(val_m["val_pc3_ratio"], 1.1)
                        mark = ""
                        if score > best_score:
                            best_score = score
                            best_sd = copy.deepcopy(s1_ema.state_dict())
                            mark = " *BEST*"
                            torch.save({
                                "s1": best_sd, "centers_1d": centers_1d.numpy(), "sigma_1d": sigma_1d,
                                "kin": kin.state_dict(), "val_metrics": val_m,
                                "n_atlas_train": len(atlas_tr), "n_mdcath_joint": len(mdcath_tr),
                            }, s1_ckpt_path)
                        print(
                            f"  [{tag} ep {ep:2d}/{n_epochs}] loss={acc_loss/max(acc_cnt,1):.4f} (skip={skipped}) | "
                            f"val_rmsf_r={val_m['val_rmsf_r']:.3f} pw_r={val_m['val_pw_r']:.3f} "
                            f"mu_rmsd={val_m['val_mu_rmsd_A']:.2f}A pc3={val_m['val_pc3_ratio']:.2f} "
                            f"kin100_r={val_m['val_kin100_r']:.3f} | {time.time()-t0:.0f}s{mark}",
                            flush=True,
                        )

            print(f"\n=== Stage 1A: Joint Pretraining ({len(joint_pool)} trajectories, {args.s1_joint_epochs} epochs) ===", flush=True)
            run_s1_phase("S1-Joint", joint_pool, args.s1_joint_epochs, lr_max=2.5e-4, lr_min=2.5e-5, ema_decay=0.996, accum=4, wd=2e-3)
            ft_pool = list(atlas_tr)
            if args.s1_ft_mix_mdcath320 and mdcath_tr:
                md320 = [x for x in mdcath_tr if abs(x["temp_K"] - 320.0) < 5.0]
                ft_pool = atlas_tr + atlas_tr + md320[: min(len(md320), max(1, len(atlas_tr) // 2))]
            print(f"\n=== Stage 1B: ATLAS 300 K Precision Fine-Tuning ({len(ft_pool)} items / {len(atlas_tr)} ATLAS, {args.s1_ft_epochs} epochs, lr={args.s1_ft_lr}, wd={args.s1_wd}) ===", flush=True)
            run_s1_phase("S1-ATLAS-FT", ft_pool, args.s1_ft_epochs, lr_max=args.s1_ft_lr, lr_min=4e-6, ema_decay=0.9988, accum=4, wd=args.s1_wd)

            if best_sd is not None:
                s1_ema.load_state_dict(best_sd)
            val_final = eval_stage1_val(s1_ema, atlas_va, device, w_1d_A)
            test_s1 = eval_stage1_val(s1_ema, atlas_te, device, w_1d_A)
            print(f"=== Stage 1 FINAL | Val: {val_final} | Test(82): {test_s1} ===", flush=True)
            torch.save({
                "s1": s1_ema.state_dict(), "centers_1d": centers_1d.numpy(), "sigma_1d": sigma_1d,
                "kin": kin.state_dict(), "val_metrics": val_final, "test_s1_metrics": test_s1,
                "n_atlas_train": len(atlas_tr), "n_mdcath_joint": len(mdcath_tr),
            }, s1_ckpt_path)
            s1.load_state_dict(s1_ema.state_dict())
        if world_size > 1:
            dist.barrier()

    # Load Stage 1 checkpoint cleanly on all ranks
    if not os.path.exists(s1_ckpt_path) and args.s1_init_ckpt and os.path.exists(args.s1_init_ckpt):
        s1_ckpt_path = args.s1_init_ckpt
    ck1 = torch.load(s1_ckpt_path, map_location=device, weights_only=False)
    s1.load_state_dict(ck1["s1"], strict=True)
    s1.eval()

    # =========================================================================
    # STAGE 2: 25.60M SPARSE SE(3)-IPA ALL-ATOM FLOW (2x H100 DDP READY!)
    # =========================================================================
    if args.phase in ("s2", "all"):
        # Precompute & attach Stage-1 priors cleanly
        if is_main:
            print(f"\n=== Stage 2A/2B Setup: loading Stage-1 checkpoint {s1_ckpt_path} ===", flush=True)
        attach_stage1_outputs(s1, atlas_tr, device)
        attach_stage1_outputs(s1, atlas_va, device)
        attach_stage1_outputs(s1, atlas_te, device)
        if mdcath_tr:
            attach_stage1_outputs(s1, mdcath_tr, device)

        if args.s2_init_ckpt and os.path.exists(args.s2_init_ckpt):
            ck2_init = torch.load(args.s2_init_ckpt, map_location=device, weights_only=False)
            s2.load_state_dict(ck2_init["s2"], strict=True)
            if is_main:
                print(f"[S2 Warm-Start] Loaded initial weights from {args.s2_init_ckpt}", flush=True)
        s2_ema = copy.deepcopy(s2).eval()
        s2_train = DDP(s2, device_ids=[local_rank], find_unused_parameters=False) if world_size > 1 else s2
        loc_ncc = kin.local_pos[:, :3].float().to(device)

        def save_s2_ckpt(path_out):
            torch.save({
                "s1": ck1["s1"],
                "s2": s2_ema.state_dict(),
                "centers_1d": centers_1d.numpy(),
                "sigma_1d": sigma_1d,
                "kin": kin.state_dict(),
                "cfg": {
                    "s1_dim": 384, "s1_depth": 9, "s1_heads": 8, "s1_edge_dim": 64, "k_gnn_modes": 24, "bridge_dim": 96,
                    "s2_cond_dim": 160, "s2_dim": 384, "s2_depth": 10, "s2_heads": 8, "s2_pts": 4,
                    "k_local": K_LOCAL, "k_global": K_GLOBAL,
                    "s1_params": p_s1, "s2_params": p_s2, "total_params": p_s1 + p_s2,
                    "n_atlas_train": len(atlas_tr), "n_mdcath_joint": len(mdcath_tr),
                },
                "val_s1": ck1.get("val_metrics"),
                "test_s1": ck1.get("test_s1_metrics"),
            }, path_out)

        def run_s2_phase(tag, pool, n_steps, lr_max, lr_min, ema_decay):
            if n_steps <= 0 or not pool:
                return
            opt = torch.optim.AdamW(s2_train.parameters(), lr=lr_max, weight_decay=2e-3)
            warmup = min(400, max(50, n_steps // 20))
            def lr_fn(st):
                if st < warmup:
                    return float(st + 1) / float(warmup)
                prog = float(st - warmup) / float(max(1, n_steps - warmup))
                return (lr_min / lr_max) + 0.5 * (1.0 - lr_min / lr_max) * (1.0 + math.cos(math.pi * min(prog, 1.0)))
            sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
            t0 = time.time()
            s2_train.train()
            rng = np.random.default_rng(1000 + local_rank * 97 + (0 if "Joint" in tag else 500))
            log_buf = {"tot": 0.0, "lt": 0.0, "lchi": 0.0, "rama": 0.0, "cont": 0.0, "n": 0}
            for st in range(1, n_steps + 1):
                it = pool[int(rng.integers(0, len(pool)))]
                loss, d_st = stage2_step_loss(s2_train, it, loc_ncc, device)
                fin_t = torch.tensor([1.0 if torch.isfinite(loss) else 0.0], device=device)
                if not torch.isfinite(loss):
                    loss = sum(p.sum() * 0.0 for p in s2_train.parameters())
                if world_size > 1:
                    dist.all_reduce(fin_t, op=dist.ReduceOp.MIN)
                opt.zero_grad()
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(s2_train.parameters(), 1.5)
                if float(fin_t.item()) > 0.5 and torch.isfinite(gn):
                    opt.step(); sch.step()
                    with torch.no_grad():
                        dk = ema_decay if st > 800 else 0.985
                        raw_s2 = s2_train.module if world_size > 1 else s2_train
                        for pe, pm in zip(s2_ema.parameters(), raw_s2.parameters()):
                            pe.mul_(dk).add_(pm, alpha=1.0 - dk)
                else:
                    opt.zero_grad()
                for k in ("tot", "lt", "lchi", "rama", "cont"):
                    log_buf[k] += d_st[k]
                log_buf["n"] += 1
                if is_main and (st % 2000 == 0 or st == 1 or st == n_steps):
                    n_b = max(log_buf["n"], 1)
                    print(
                        f"  [{tag} step {st:5d}/{n_steps}] tot={log_buf['tot']/n_b:.4f} "
                        f"lt={log_buf['lt']/n_b:.4f} lchi={log_buf['lchi']/n_b:.4f} "
                        f"rama={log_buf['rama']/n_b:.4f} cont={log_buf['cont']/n_b:.4f} | {time.time()-t0:.0f}s",
                        flush=True,
                    )
                    log_buf = {"tot": 0.0, "lt": 0.0, "lchi": 0.0, "rama": 0.0, "cont": 0.0, "n": 0}
                if is_main and st % 5000 == 0:
                    save_s2_ckpt(full_ckpt_path)

        joint_pool = atlas_tr + mdcath_tr
        if is_main:
            print(f"\n=== Stage 2A: Joint All-Atom Pretraining ({len(joint_pool)} trajs, {args.s2_joint_steps} steps x {world_size} GPUs) ===", flush=True)
        run_s2_phase("S2-Joint", joint_pool, args.s2_joint_steps, lr_max=3e-4, lr_min=3e-5, ema_decay=0.9985)

        if is_main:
            print(f"\n=== Stage 2B: ATLAS 300 K Precision Fine-Tuning ({len(atlas_tr)} proteins, {args.s2_ft_steps} steps x {world_size} GPUs) ===", flush=True)
        run_s2_phase("S2-ATLAS-FT", atlas_tr, args.s2_ft_steps, lr_max=1.0e-4, lr_min=5e-6, ema_decay=0.9993)

        if is_main:
            save_s2_ckpt(full_ckpt_path)
            print(f"=== SAVED FULL 49.2M CHECKPOINT -> {full_ckpt_path} ===", flush=True)
        if world_size > 1:
            dist.barrier()

    # =========================================================================
    # GENERATE 250 FULL ALL-ATOM CONFORMERS FOR ALL 82 OFFICIAL ATLAS TEST PROTEINS
    # =========================================================================
    if args.phase in ("gen", "all") and is_main:
        ck_full = torch.load(full_ckpt_path, map_location=device, weights_only=False)
        s1.load_state_dict(ck_full["s1"], strict=True); s1.eval()
        s2.load_state_dict(ck_full["s2"], strict=True); s2.eval()
        attach_stage1_outputs(s1, atlas_te, device)

        # Evaluate unique 0 -> 100 ns time-resolved kinetics on all 82 unseen ATLAS test proteins!
        kin_eval = {"times_ns": KIN_TIMES_NS[1:].tolist(), "per_time_mae_A": [], "per_time_spearman": [], "per_time_pearson": []}
        for ti in range(1, len(KIN_TIMES_NS)):
            maes, rhos, prs = [], [], []
            for it in atlas_te:
                pr_d = (it["s1_p_traj"][ti].astype(np.float32) * w_1d_A.cpu().numpy()[None, :]).sum(-1)
                gt_d = it["kin_disp_mean"][ti]
                maes.append(float(np.mean(np.abs(pr_d - gt_d))))
                rhos.append(float(spearmanr(pr_d, gt_d)[0]))
                prs.append(float(pearsonr(pr_d, gt_d)[0]))
            kin_eval["per_time_mae_A"].append(round(float(np.mean(maes)), 4))
            kin_eval["per_time_spearman"].append(round(float(np.mean(rhos)), 4))
            kin_eval["per_time_pearson"].append(round(float(np.mean(prs)), 4))
        print(f"=== 82-Protein 0->100ns Kinetics: MAE={kin_eval['per_time_mae_A'][0]}->{kin_eval['per_time_mae_A'][-1]}A | r={kin_eval['per_time_pearson'][0]}->{kin_eval['per_time_pearson'][-1]} | rho={kin_eval['per_time_spearman'][0]}->{kin_eval['per_time_spearman'][-1]} ===", flush=True)

        N_SAMP = args.n_samples
        sh_idx, sh_tot = [int(x) for x in args.gen_shard.split("/")]
        my_te = [it for i, it in enumerate(atlas_te) if (i % sh_tot) == sh_idx]
        dt = 1.0 / 16.0
        torch.cuda.synchronize(); tg0 = time.time()
        total_models = 0
        for gi, it in enumerate(my_te):
            L = it["L"]; nm = it["name"]
            R0 = torch.from_numpy(it["R0"]).to(device)
            t0 = torch.from_numpy(it["t0"]).to(device)
            chi0 = torch.from_numpy(it["crys_chi"]).to(device)
            aa_idx = torch.from_numpy(it["aa_idx"]).to(device)
            nbr_idx = torch.from_numpy(it["nbr_idx"]).to(device)
            mu_ca = torch.from_numpy(it["s1_mu"]).to(device)
            B_modes = torch.from_numpy(it["s1_B"].astype(np.float32)).to(device)
            loc_std = torch.from_numpy(it["s1_loc_std"]).to(device)
            cond_s2 = torch.from_numpy(it["cond_s2"].astype(np.float32)).to(device)
            inv_t = 380.0 / 300.0 - 1.0
            c_env = torch.tensor([inv_t, inv_t * inv_t, 1.0], device=device, dtype=torch.float32)

            chunk = 32 if L <= 250 else (16 if L <= 450 else 8)
            a14_all = []
            for s_i in range(0, N_SAMP, chunk):
                Bc = min(chunk, N_SAMP - s_i)
                with torch.no_grad():
                    t_cur = GraphDPSAAtlasSemigroupLarge.sample_prior_ca(mu_ca, B_modes, loc_std, R0, Bc)
                    R_cur = torch.matmul(R0.unsqueeze(0).expand(Bc, L, 3, 3), rodrigues_exp(torch.randn(Bc, L, 3, device=device) * 0.25))
                    c_cur = wrap_angle(chi0.unsqueeze(0).expand(Bc, L, 4) + torch.randn(Bc, L, 4, device=device) * 1.1)
                    for k in range(16):
                        sv = torch.full((Bc,), (k + 0.5) * dt, device=device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            vt, vw, vc = s2(R_cur, t_cur, c_cur, R0, t0, chi0, mu_ca, cond_s2, c_env, nbr_idx, sv)
                        t_cur = t_cur + dt * 5.0 * vt.float()
                        R_cur = torch.matmul(R_cur, rodrigues_exp(dt * vw.float()))
                        c_cur = wrap_angle(c_cur + dt * vc.float())
                a14_p = fast_peptide_rama_polish(R_cur, t_cur, c_cur, aa_idx, kin, n_steps=20)
                a14_all.append(a14_p.cpu().numpy())
            a14_np = np.concatenate(a14_all, axis=0)
            ref_pdb = os.path.join(DATA_ROOT, "dpsa_v30", "atlas_test_ref_pdbs", f"{nm}.pdb")
            write_atlas_pdb_charmm(os.path.join(args.pdb_out_dir, f"{nm}.pdb"), a14_np, it["aa_idx"], ref_pdb)
            total_models += N_SAMP
            if (gi + 1) % 10 == 0 or gi + 1 == len(my_te):
                print(f"  [shard {sh_idx}/{sh_tot}] Generated {gi + 1}/{len(my_te)} ATLAS test proteins ({total_models} all-atom PDBs) in {time.time() - tg0:.1f}s", flush=True)
        torch.cuda.synchronize(); gen_s = time.time() - tg0
        meta = {
            "model": "DPSA-ATLAS-Large-v4.0",
            "s1_params": p_s1, "s2_params": p_s2, "total_params": p_s1 + p_s2,
            "n_atlas_train": ck_full.get("cfg", {}).get("n_atlas_train", len(atlas_tr)),
            "n_mdcath_joint": ck_full.get("cfg", {}).get("n_mdcath_joint", len(mdcath_tr)),
            "n_test_proteins": len(atlas_te), "n_samples": N_SAMP, "total_models": total_models,
            "gen_elapsed_s": round(gen_s, 2), "sec_per_protein": round(gen_s / max(len(my_te), 1), 2),
            "kinetics_0_to_100ns": kin_eval,
        }
        if sh_idx == 0:
            json.dump(meta, open(os.path.join(args.out_dir, "atlas_v40_meta.json"), "w"), indent=2)
        print(f"=== [shard {sh_idx}/{sh_tot}] GENERATED {len(my_te)} TEST ENSEMBLES ({total_models} MODELS) IN {gen_s:.1f}s ({gen_s/max(len(my_te),1):.2f}s/prot)! ===", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

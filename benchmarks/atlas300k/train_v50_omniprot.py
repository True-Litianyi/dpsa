#!/usr/bin/env python3
"""
DPSA v5.0 (`DPSA-OmniProt-v5.0`) — Unified Pure-Physics Full-Temperature (300-450 K)
All-Atom Protein Semigroup + Sparse SE(3)-IPA Flow Foundation Model.

Driven directly by v4.1.0 controlled ablation, calibration & failure-case discoveries:
  1. ZERO Frozen ESM-2 Backbone (`0` frozen parameters; ~73M pure trainable physics weights,
     2.7x smaller total system than v4.0's 198.1M while eliminating high-D sequence overfitting
     discovered in v4.1.0's `no_esm2_physics_only` ablation: Cross-Prot PW r 0.748 -> 0.813!).
  2. Pure 64D Crystal + Multi-Scale Spectral ANM/GNM/Hinge-Strain Physics + k=40 Multi-Scale Graph
     (24 local spatial/covalent + 8 strided sequence + 8 soft-ANM hinge landmarks).
  3. Individual-Replicate Proper CRPS Kinetics Supervision over 24 log-spaced bins (0 -> 22 A)
     fixing v4.1.0's long-horizon 90%-PI under-dispersion (replaces replicate-mean CRPS!).
  4. Wide-Range (+-8.5 A) Equivariant Mean-Shift + 64 Collective Modes (24 ANM + 40 GNN) +
     Flexibility-Aware Reweighting (directly attacking large-hinge RMWD outliers like 6p5x_B, 7c45_A).
  5. Explicit Long-Range Non-Local Transient Contact-Switching & Fluctuation Variance Supervision
     in Stage 2 (directly attacking Transient Contacts J & RMWD trans!).
  6. Unified Full-Temperature Dual-Domain Training & Evaluation:
     - ALL ~1,253 ATLAS 300 K proteins + ~2,000+ leak-checked full-length (50-500 AA) mdCATH
       domains across ALL 5 temperatures (320, 348, 379, 413, 450 K) = >10,000 3D MD trajectories!
     - ONE single checkpoint evaluated on BOTH official unmodified `bjing2016/alphaflow` ATLAS-82
       AND zero-homolog unseen full-length mdCATH 320-450 K 3D unfolding!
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

DATA_ROOT = os.environ.get("DPSA_DATA_ROOT", "./data")
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(THIS_DIR))
for _p in (REPO_ROOT, THIS_DIR, os.path.join(DATA_ROOT, "dpsa_lab"), os.path.join(DATA_ROOT, "dpsa_v40"), os.path.join(DATA_ROOT, "dpsa_v50")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from dpsa.bio import (
    K_ANM_V50,
    K_LOCAL_V50,
    AllAtomKinematics,
    DPSAOmniprotSE3AllAtomFlowV5,
    GraphDPSAOmniprotSemigroupV5,
    backbone_torsions_sc,
    bb_to_frames,
    build_multiscale_graph_v50,
    build_node_physics_v50,
    rodrigues_exp,
    wrap_angle,
)
from train_v40_dpsa_atlas_large import (
    AA1,
    REMAP_AA3_TO_AA1,
    fast_peptide_rama_polish,
    write_atlas_pdb_charmm,
)

torch.set_float32_matmul_precision("high")

ATLAS_KIN_TIMES_NS = np.array([0.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 100.0], dtype=np.float32)
MDCATH_KIN_TIMES_NS = np.array([0.0, 10.0, 20.0, 40.0, 60.0, 80.0, 120.0, 160.0, 200.0, 240.0, 300.0], dtype=np.float32)
MDCATH_TEMPS = [320.0, 348.0, 379.0, 413.0, 450.0]


def make_env_vec(temp_K: float, is_atlas: float) -> np.ndarray:
    inv_t = 380.0 / float(temp_K) - 1.0
    t_lin = float(temp_K) / 380.0 - 1.0
    return np.array([inv_t, inv_t * inv_t, t_lin, float(is_atlas)], dtype=np.float32)


def load_atlas_v50(npz_dir: str, split_csv: str, max_len: int = 850) -> List[Dict[str, Any]]:
    from concurrent.futures import ThreadPoolExecutor
    with open(split_csv, "r", encoding="utf-8") as f:
        names = [r["name"].strip() for r in csv.DictReader(f) if r.get("name")]

    def _load_one(nm: str) -> Optional[Dict[str, Any]]:
        fp = os.path.join(npz_dir, f"{nm}.npz")
        if not os.path.exists(fp):
            return None
        d = np.load(fp, allow_pickle=True)
        aa_raw = d["aa_idx"].astype(np.int64)
        L = len(aa_raw)
        if L < 30 or L > max_len:
            return None
        aa_idx = REMAP_AA3_TO_AA1[np.clip(aa_raw, 0, 19)]
        crys_a14 = d["crys_a14"].astype(np.float32)
        crys_bb = crys_a14[:, :4, :]
        R0_t, t0_t = bb_to_frames(torch.from_numpy(crys_bb).unsqueeze(0))
        R0 = R0_t[0].numpy().astype(np.float32)
        t0 = t0_t[0].numpy().astype(np.float32)
        anm_vecs = d["anm_vecs"].astype(np.float32)
        anm_vals = d["anm_vals"].astype(np.float32)
        gnm_diag = d["gnm_diag"].astype(np.float32)
        crys_sasa = d["crys_sasa"].astype(np.float32)
        nbr_idx = build_multiscale_graph_v50(t0, gnm_diag, anm_vecs, anm_vals)
        node_phys = build_node_physics_v50(aa_idx, crys_bb, crys_sasa, gnm_diag, anm_vecs, anm_vals)

        ref_rmsf = d["ref_rmsf"].astype(np.float32)
        gt_pw = float(np.sqrt(2.0 * np.mean(ref_rmsf ** 2)))
        kin_reps = d["kin_disp"].astype(np.float32)
        eq_bb = d["eq_a14"][:, :, :4, :].astype(np.float16)
        eq_chi = d["eq_chi"].astype(np.float16)
        return {
            "name": nm,
            "L": L,
            "temp_K": 300.0,
            "is_atlas": 1.0,
            "is_unseen": False,
            "aa_idx": aa_idx,
            "node_phys": node_phys,
            "nbr_idx": nbr_idx,
            "R0": R0,
            "t0": t0,
            "crys_chi": d["crys_chi"].astype(np.float32),
            "chi_mask": d["chi_mask"].astype(np.float32),
            "anm_vecs": anm_vecs,
            "anm_vals": anm_vals,
            "eq_ca_mean": d["eq_ca_mean"].astype(np.float32),
            "ref_rmsf": ref_rmsf,
            "gt_pw_rmsd": gt_pw,
            "md_pc_vecs": d["md_pc_vecs"].astype(np.float32),
            "md_pc_vals": d["md_pc_vals"].astype(np.float32),
            "kin_disp_reps": kin_reps,
            "kin_disp_mean": kin_reps.mean(0),
            "kin_times_ns": ATLAS_KIN_TIMES_NS,
            "eq_bb_cpu": eq_bb.copy(),
            "eq_chi_cpu": eq_chi.copy(),
        }

    with ThreadPoolExecutor(max_workers=12) as ex:
        return [x for x in ex.map(_load_one, names) if x is not None]


def load_mdcath_v50(npz_dir: str, split: str = "train", temps_to_use=(0, 1, 2, 3, 4), max_domains: Optional[int] = None) -> List[Dict[str, Any]]:
    from concurrent.futures import ThreadPoolExecutor
    files = sorted(glob.glob(os.path.join(npz_dir, "*.npz")))

    def _load_dom(fp: str) -> List[Dict[str, Any]]:
        d = np.load(fp, allow_pickle=True)
        is_u = bool(d["is_unseen"])
        if split == "train" and is_u:
            return []
        if split == "unseen" and not is_u:
            return []
        nm = str(d["name"])
        aa_idx = d["aa_idx"].astype(np.int64)
        L = len(aa_idx)
        crys_a14 = d["crys_a14"].astype(np.float32)
        crys_bb = crys_a14[:, :4, :]
        R0_t, t0_t = bb_to_frames(torch.from_numpy(crys_bb).unsqueeze(0))
        R0 = R0_t[0].numpy().astype(np.float32)
        t0 = t0_t[0].numpy().astype(np.float32)
        anm_vecs = d["anm_vecs"].astype(np.float32)
        anm_vals = d["anm_vals"].astype(np.float32)
        gnm_diag = d["gnm_diag"].astype(np.float32)
        crys_sasa = d["crys_sasa"].astype(np.float32)
        nbr_idx = build_multiscale_graph_v50(t0, gnm_diag, anm_vecs, anm_vals)
        node_phys = build_node_physics_v50(aa_idx, crys_bb, crys_sasa, gnm_diag, anm_vecs, anm_vals)
        temp_valid = d["temp_valid"].astype(bool)
        rep_valid_T = d["rep_valid_T"].astype(bool)
        eq_bb_all = d["eq_bb"]
        eq_chi_all = d["eq_chi"]
        eq_tidx = d["eq_tidx"]
        out_dom: List[Dict[str, Any]] = []
        for ti in temps_to_use:
            if not temp_valid[ti]:
                continue
            v_reps = np.where(rep_valid_T[ti])[0]
            if len(v_reps) == 0:
                continue
            sel = eq_tidx == ti
            if int(sel.sum()) < 8:
                continue
            rmsf_t = d["ref_rmsf_T"][ti].astype(np.float32)
            gt_pw = float(np.sqrt(2.0 * np.mean(rmsf_t ** 2)))
            kin_reps = d["kin_disp_reps_T"][ti, v_reps].astype(np.float32)
            out_dom.append({
                "name": f"{nm}_{int(MDCATH_TEMPS[ti])}K",
                "dom_name": nm,
                "L": L,
                "temp_K": float(MDCATH_TEMPS[ti]),
                "is_atlas": 0.0,
                "is_unseen": is_u,
                "aa_idx": aa_idx,
                "node_phys": node_phys,
                "nbr_idx": nbr_idx,
                "R0": R0,
                "t0": t0,
                "crys_chi": d["crys_chi"].astype(np.float32),
                "chi_mask": d["chi_mask"].astype(np.float32),
                "anm_vecs": anm_vecs,
                "anm_vals": anm_vals,
                "eq_ca_mean": d["eq_ca_mean_T"][ti].astype(np.float32),
                "ref_rmsf": rmsf_t,
                "gt_pw_rmsd": gt_pw,
                "md_pc_vecs": d["md_pc_vecs_T"][ti].astype(np.float32),
                "md_pc_vals": d["md_pc_vals_T"][ti].astype(np.float32),
                "kin_disp_reps": kin_reps,
                "kin_disp_mean": kin_reps.mean(0),
                "kin_times_ns": MDCATH_KIN_TIMES_NS,
                "eq_bb_cpu": eq_bb_all[sel].copy(),
                "eq_chi_cpu": eq_chi_all[sel].copy(),
            })
        return out_dom

    items: List[Dict[str, Any]] = []
    n_doms = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        for dom_list in ex.map(_load_dom, files):
            if not dom_list:
                continue
            if max_domains is not None and n_doms >= max_domains:
                break
            items.extend(dom_list)
            n_doms += 1
    return items


def item_to_gpu_v50(it: Dict[str, Any], device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        "aa_idx": torch.from_numpy(it["aa_idx"]).to(device),
        "node_phys": torch.from_numpy(it["node_phys"]).to(device),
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
        "kin_disp_reps": torch.from_numpy(it["kin_disp_reps"]).to(device),
        "kin_disp_mean": torch.from_numpy(it["kin_disp_mean"]).to(device),
        "c_env": torch.from_numpy(make_env_vec(it["temp_K"], it["is_atlas"])).to(device),
    }


@torch.no_grad()
def verify_se3_v50(s1: GraphDPSAOmniprotSemigroupV5, s2: DPSAOmniprotSE3AllAtomFlowV5, device: torch.device) -> Dict[str, float]:
    L = 44
    rng = torch.Generator(device=device).manual_seed(7)
    s1_64 = copy.deepcopy(s1).double().eval()
    s2_64 = copy.deepcopy(s2).double().eval()
    t0 = torch.randn(L, 3, generator=rng, device=device, dtype=torch.float64) * 5.0
    R0 = rodrigues_exp(torch.randn(L, 3, generator=rng, device=device, dtype=torch.float64) * 0.5)
    nbr = torch.from_numpy(build_multiscale_graph_v50(t0.cpu().numpy(), np.ones(L, dtype=np.float32))).to(device)
    np_f = torch.randn(L, 64, generator=rng, device=device, dtype=torch.float64)
    c_env = torch.tensor([0.266, 0.071, -0.211, 1.0], device=device, dtype=torch.float64)

    Q_rot = rodrigues_exp(torch.tensor([0.7, -1.1, 0.4], device=device, dtype=torch.float64))
    shift = torch.tensor([12.3, -7.8, 4.5], device=device, dtype=torch.float64)
    R0_tr = torch.matmul(Q_rot.unsqueeze(0), R0)
    t0_tr = torch.matmul(t0, Q_rot.T) + shift

    h1 = s1_64.encode_graph(np_f, R0, t0, nbr, c_env)
    h2 = s1_64.encode_graph(np_f, R0_tr, t0_tr, nbr, c_env)
    s1_inv = float((h1 - h2).abs().max().item())

    B = 2
    t_s = t0.unsqueeze(0).expand(B, -1, -1) + torch.randn(B, L, 3, generator=rng, device=device, dtype=torch.float64)
    R_s = torch.matmul(R0.unsqueeze(0).expand(B, -1, -1, -1), rodrigues_exp(torch.randn(B, L, 3, generator=rng, device=device, dtype=torch.float64) * 0.2))
    chi0 = torch.randn(L, 4, generator=rng, device=device, dtype=torch.float64)
    chi_s = torch.randn(B, L, 4, generator=rng, device=device, dtype=torch.float64)
    cond = torch.randn(L, 225, generator=rng, device=device, dtype=torch.float64)
    sf = torch.tensor([0.3, 0.7], device=device, dtype=torch.float64)

    vt1, vw1, vc1 = s2_64(R_s, t_s, chi_s, R0, t0, chi0, t0, cond, c_env, nbr, sf)
    t_s_tr = torch.matmul(t_s, Q_rot.T) + shift
    R_s_tr = torch.matmul(Q_rot.view(1, 1, 3, 3), R_s)
    vt2, vw2, vc2 = s2_64(R_s_tr, t_s_tr, chi_s, R0_tr, t0_tr, chi0, t0_tr, cond, c_env, nbr, sf)
    vt1_rot = torch.matmul(vt1, Q_rot.T)
    return {
        "s1_inv": s1_inv,
        "s2_vt_eq": float((vt2 - vt1_rot).abs().max().item()),
        "s2_vw_inv": float((vw2 - vw1).abs().max().item()),
        "s2_chi_inv": float((vc2 - vc1).abs().max().item()),
    }


# ---------------------------------------------------------------------------
# Stage 1 Loss: Individual-Replicate Proper CRPS + Wide Mean-Shift + Flex-Weighted 64-Mode Cov
# ---------------------------------------------------------------------------
def stage1_loss_v50(
    s1: GraphDPSAOmniprotSemigroupV5,
    it: Dict[str, Any],
    g: Dict[str, torch.Tensor],
    w_1d_A: torch.Tensor,
    D_1d: torch.Tensor,
    pw_hist: List[Tuple[float, float]],
):
    L = it["L"]
    use_ckpt = L > 260
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_r = s1.encode_graph(g["node_phys"], g["R0"], g["t0"], g["nbr_idx"], g["c_env"], use_ckpt=use_ckpt)
    with torch.amp.autocast("cuda", enabled=False):
        h_rf = h_r.float()
        p_tr = s1.rollout_kinetics(h_rf, g["nbr_idx"], g["c_env"].float(), it["kin_times_ns"])  # (11, L, 24)
        p_eq = p_tr[2:].mean(0)
        mu_ca, B_modes, loc_std, pred_rmsf, _ = s1.predict_ensemble_moments(
            h_rf, p_eq, g["R0"].float(), g["t0"].float(), g["anm_vecs"].float(), g["anm_vals"].float(), g["c_env"].float()
        )

    # 1. Exact Individual-Replicate Proper Analytic Simplex CRPS (restores true 90%-PI calibration!)
    p_k = p_tr.float()[1:]                        # (10, L, m)
    y_reps = g["kin_disp_reps"][:, 1:, :]         # (R, 10, L)
    y_mean = g["kin_disp_mean"][1:]               # (10, L)
    pred_k_mean = (p_k * w_1d_A.view(1, 1, -1)).sum(-1)
    l_kin_h = F.smooth_l1_loss(pred_k_mean, y_mean, beta=0.5)
    # Term 1 averaged across ALL individual replicates R (strictly proper scoring rule for marginal replicate dist!)
    t1_c = (p_k.unsqueeze(0) * torch.abs(w_1d_A.view(1, 1, 1, -1) - y_reps.unsqueeze(-1))).sum(-1).mean(dim=0)
    t2_c = 0.5 * torch.einsum("tli,ij,tlj->tl", p_k, D_1d, p_k)
    l_kin = 0.35 * l_kin_h + 1.15 * (t1_c - t2_c).mean()

    # 2. Wide-Range Aqueous / Thermal Equilibrium Mean Shift (directly attacks RMWD trans!)
    gt_mu = g["eq_ca_mean"]
    l_mu_coord = F.smooth_l1_loss(mu_ca, gt_mu, beta=0.45)
    d_mu_nb = torch.sqrt(((mu_ca[g["nbr_idx"]] - mu_ca.unsqueeze(1)) ** 2).sum(-1) + 1e-4)
    d_gt_nb = torch.sqrt(((gt_mu[g["nbr_idx"]] - gt_mu.unsqueeze(1)) ** 2).sum(-1) + 1e-4)
    l_mu_dist = F.smooth_l1_loss(d_mu_nb, d_gt_nb, beta=0.45)
    l_mu = 2.4 * l_mu_coord + 1.1 * l_mu_dist

    # 3. RMSF + Log-RMSF + Within-Protein Pearson + Global Pairwise RMSD Calibration
    gt_rmsf = g["ref_rmsf"]
    l_rmsf_h = F.smooth_l1_loss(pred_rmsf, gt_rmsf, beta=0.35)
    l_rmsf_log = F.smooth_l1_loss(torch.log1p(pred_rmsf), torch.log1p(gt_rmsf), beta=0.15)
    pm = pred_rmsf - pred_rmsf.mean()
    gm = gt_rmsf - gt_rmsf.mean()
    corr_r = (pm * gm).sum() / (torch.sqrt((pm * pm).sum() + 1e-6) * torch.sqrt((gm * gm).sum() + 1e-6))
    pred_pw = torch.sqrt(2.0 * (pred_rmsf ** 2).mean() + 1e-6)
    gt_pw_t = torch.tensor(it["gt_pw_rmsd"], device=pred_rmsf.device, dtype=pred_rmsf.dtype)
    l_pw = (
        1.5 * F.smooth_l1_loss(pred_pw, gt_pw_t, beta=0.25)
        + 1.3 * F.smooth_l1_loss(torch.log1p(pred_pw), torch.log1p(gt_pw_t), beta=0.12)
        + 0.9 * F.smooth_l1_loss(pred_rmsf.mean(), gt_rmsf.mean(), beta=0.20)
    )
    if len(pw_hist) >= 6:
        hp = torch.tensor([x[0] for x in pw_hist], device=pred_pw.device, dtype=pred_pw.dtype)
        hg = torch.tensor([x[1] for x in pw_hist], device=pred_pw.device, dtype=pred_pw.dtype)
        l_pw = l_pw + 1.3 * F.smooth_l1_loss(pred_pw - hp, gt_pw_t - hg, beta=0.30).mean()
    l_rmsf = 1.4 * l_rmsf_h + 1.0 * l_rmsf_log + 0.85 * (1.0 - corr_r) + l_pw

    # 4. Exact O(L * 64 * 8) Top-8 MD PC Covariance Alignment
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

    # Flexibility-aware reweighting (directly targets large-hinge outliers without destabilizing rigid proteins!)
    w_flex = 1.0 + 0.35 * max(0.0, min((float(it["gt_pw_rmsd"]) - 2.5) / 4.0, 1.5))
    total = w_flex * (0.65 * l_kin + l_mu + l_rmsf + l_pc)
    return total, {"tot": float(total.item()), "pred_pw": float(pred_pw.detach().item())}


@torch.no_grad()
def eval_stage1_v50(s1: GraphDPSAOmniprotSemigroupV5, items: List[Dict[str, Any]], device: torch.device, w_1d_A: torch.Tensor) -> Dict[str, float]:
    s1.eval()
    rmsf_rs, mu_rmsds, pc3_caps, kin_rs, pw_pr, pw_gt, all_pr, all_gt, cov90_end = [], [], [], [], [], [], [], [], []
    w_np = w_1d_A.cpu().numpy()
    for it in items:
        g = item_to_gpu_v50(it, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_r = s1.encode_graph(g["node_phys"], g["R0"], g["t0"], g["nbr_idx"], g["c_env"])
        with torch.amp.autocast("cuda", enabled=False):
            h_rf = h_r.float()
            p_tr = s1.rollout_kinetics(h_rf, g["nbr_idx"], g["c_env"].float(), it["kin_times_ns"])
            p_eq = p_tr[2:].mean(0)
            mu_ca, B_modes, _, pred_rmsf, _ = s1.predict_ensemble_moments(
                h_rf, p_eq, g["R0"].float(), g["t0"].float(), g["anm_vecs"].float(), g["anm_vals"].float(), g["c_env"].float()
            )
        pr = np.nan_to_num(pred_rmsf.cpu().numpy(), nan=0.0, posinf=20.0, neginf=0.0)
        gt = it["ref_rmsf"]
        all_pr.append(pr); all_gt.append(gt)
        rmsf_rs.append(float(pearsonr(pr, gt)[0]) if np.std(pr) > 1e-6 else 0.0)
        mu_rmsds.append(float(torch.sqrt(((mu_ca - g["eq_ca_mean"]) ** 2).sum(-1).mean()).item()))
        M = torch.einsum("lik,lij->kj", g["md_pc_vecs"], B_modes)
        pv = (M ** 2).sum(-1)
        pc3_caps.append(float((pv[:3].sum() / g["md_pc_vals"][:3].sum().clamp(min=1e-4)).item()))

        p_end = p_tr[-1].float().cpu().numpy()
        pr_k = (p_end * w_np[None, :]).sum(-1)
        kin_rs.append(float(pearsonr(pr_k, it["kin_disp_mean"][-1])[0]) if np.std(pr_k) > 1e-6 else 0.0)
        # Quick 90%-PI empirical coverage at final kinetic horizon against all individual replicates!
        cdf = np.cumsum(p_end, axis=-1); cdf[:, -1] = 1.0
        q05 = np.array([np.interp(0.05, cdf[i], w_np) for i in range(len(cdf))])
        q95 = np.array([np.interp(0.95, cdf[i], w_np) for i in range(len(cdf))])
        yr = it["kin_disp_reps"][:, -1, :]
        cov90_end.append(float(np.mean((yr >= q05[None, :]) & (yr <= q95[None, :]))))

        pw_pr.append(float(np.sqrt(2.0 * np.mean(pr ** 2))))
        pw_gt.append(it["gt_pw_rmsd"])
    return {
        "rmsf_r_med": round(float(np.median(rmsf_rs)), 4),
        "global_rmsf_r": round(float(pearsonr(np.concatenate(all_pr), np.concatenate(all_gt))[0]), 4),
        "pw_r": round(float(pearsonr(pw_pr, pw_gt)[0]) if len(pw_pr) > 3 else 0.0, 4),
        "mu_rmsd_A": round(float(np.mean(mu_rmsds)), 4),
        "pc3_ratio": round(float(np.mean(pc3_caps)), 4),
        "kin_end_r": round(float(np.mean(kin_rs)), 4),
        "cov90_end_pct": round(100.0 * float(np.mean(cov90_end)), 1),
    }


@torch.no_grad()
def attach_stage1_v50(s1: GraphDPSAOmniprotSemigroupV5, items: List[Dict[str, Any]], device: torch.device):
    s1.eval()
    for it in items:
        g = item_to_gpu_v50(it, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_r = s1.encode_graph(g["node_phys"], g["R0"], g["t0"], g["nbr_idx"], g["c_env"])
        with torch.amp.autocast("cuda", enabled=False):
            h_rf = h_r.float()
            p_tr = s1.rollout_kinetics(h_rf, g["nbr_idx"], g["c_env"].float(), it["kin_times_ns"])
            p_eq = p_tr[2:].mean(0)
            mu_ca, B_modes, loc_std, pred_rmsf, h_br = s1.predict_ensemble_moments(
                h_rf, p_eq, g["R0"].float(), g["t0"].float(), g["anm_vecs"].float(), g["anm_vals"].float(), g["c_env"].float()
            )
            cond_s2 = torch.cat([
                g["node_phys"], p_eq.float(), g["chi_mask"], pred_rmsf.unsqueeze(-1) / 3.0,
                h_br.float(), g["c_env"].unsqueeze(0).expand(it["L"], -1),
            ], dim=-1)  # 64 + 24 + 4 + 1 + 128 + 4 = 225D!
        it["s1_mu"] = mu_ca.cpu().numpy().astype(np.float32)
        it["s1_B"] = B_modes.cpu().numpy().astype(np.float16)
        it["s1_loc_std"] = loc_std.cpu().numpy().astype(np.float32)
        it["s1_rmsf"] = pred_rmsf.cpu().numpy().astype(np.float32)
        it["cond_s2"] = cond_s2.cpu().numpy().astype(np.float16)
        it["s1_p_traj"] = p_tr.float().cpu().numpy().astype(np.float16)


# ---------------------------------------------------------------------------
# Stage 2 Loss: OT-CFM + Long-Range Transient Contact Switching & Variance + Strong Mean Anchor
# ---------------------------------------------------------------------------
def stage2_step_loss_v50(s2_mod: nn.Module, it: Dict[str, Any], loc_ncc: torch.Tensor, device: torch.device):
    L = it["L"]
    n_eq = it["eq_bb_cpu"].shape[0]
    B = 14 if L <= 220 else (10 if L <= 380 else (6 if L <= 620 else 4))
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
    c_env = torch.from_numpy(make_env_vec(it["temp_K"], it["is_atlas"])).to(device)

    eq_bb = torch.from_numpy(it["eq_bb_cpu"][fidx].astype(np.float32)).to(device)
    chi1 = torch.from_numpy(it["eq_chi_cpu"][fidx].astype(np.float32)).to(device)
    R1, t1 = bb_to_frames(eq_bb)

    # Correlated 64-mode Stage-1 prior + Mini-Batch Optimal Transport coupling
    t_init = GraphDPSAOmniprotSemigroupV5.sample_prior_ca(mu_ca, B_modes, loc_std, R0, B)
    with torch.no_grad():
        dm_ot = torch.cdist(t_init.reshape(B, -1), t1.reshape(B, -1)).cpu().numpy()
        _, col_ind = linear_sum_assignment(dm_ot)
        col_t = torch.from_numpy(col_ind).to(device)
        t1 = t1[col_t]; R1 = R1[col_t]; chi1 = chi1[col_t]; eq_bb = eq_bb[col_t]

    R_init = torch.matmul(R0.unsqueeze(0).expand(B, L, 3, 3), rodrigues_exp(torch.randn(B, L, 3, device=device) * 0.25))
    chi_init = wrap_angle(chi0.unsqueeze(0).expand(B, L, 4) + torch.randn(B, L, 4, device=device) * 1.1)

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

    use_ckpt = L > 200
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        vt_p, vw_p, vc_p = s2_mod(R_s, t_s, chi_s, R0, t0, chi0, mu_ca, cond_s2, c_env, nbr_idx, s, use_ckpt=use_ckpt)

    vt_p, vw_p, vc_p = vt_p.float(), vw_p.float(), vc_p.float()
    l_t = ((vt_p - (t1 - t_init) / 5.0) ** 2).mean()
    l_w = ((vw_p - w_rel) ** 2).mean()
    cm = chi_mask.unsqueeze(0).expand(B, L, 4)
    l_chi = (((vc_p - dchi_t) ** 2) * cm).sum() / (cm.sum() + 1e-6)

    t1_hat = t_s + (1.0 - s3) * 5.0 * vt_p
    R1_hat = torch.matmul(R_s, rodrigues_exp((1.0 - s3) * vw_p))
    lp = loc_ncc[aa_idx.clamp(0, 20)].unsqueeze(0).expand(B, L, 3, 3)
    bb_h = t1_hat.unsqueeze(2) + torch.einsum("blij,blaj->blai", R1_hat, lp)

    d_cn = torch.sqrt(((bb_h[:, :-1, 2] - bb_h[:, 1:, 0]) ** 2).sum(-1) + 1e-6)
    d_caca = torch.sqrt(((bb_h[:, :-1, 1] - bb_h[:, 1:, 1]) ** 2).sum(-1) + 1e-6)
    l_pep = 2.0 * ((d_cn - 1.329) ** 2).mean() + ((d_caca - 3.804) ** 2).mean()

    (sp_h, cp_h), (sq_h, cq_h), (so_h, co_h) = backbone_torsions_sc(bb_h)
    (sp_g, cp_g), (sq_g, cq_g), (so_g, co_g) = backbone_torsions_sc(eq_bb)
    sw = (s * s).view(B, 1)
    l_rama = (
        sw * ((sp_h - sp_g) ** 2 + (cp_h - cp_g) ** 2 + (sq_h - sq_g) ** 2 + (cq_h - cq_g) ** 2 + 0.5 * ((so_h - so_g) ** 2 + (co_h - co_g) ** 2))
    ).mean()

    # Local + Global k=40 pairwise distance & contact probability + contact fluctuation variance!
    d_nb_h = torch.sqrt(((t1_hat[:, nbr_idx] - t1_hat.unsqueeze(2)) ** 2).sum(-1) + 1e-4)
    d_nb_g = torch.sqrt(((t1[:, nbr_idx] - t1.unsqueeze(2)) ** 2).sum(-1) + 1e-4)
    l_nb = ((d_nb_h - d_nb_g) ** 2).mean() / 8.0

    # Non-local (|i-j| >= 6) Transient Contact-Switching & Fluctuation Variance Loss (directly attacks Transient Contacts J!)
    with torch.no_grad():
        dm0 = torch.cdist(t0, t0)
        dm_g_min = torch.cdist(t1, t1).amin(dim=0)
        idx_r = torch.arange(L, device=device)
        nonloc_m = ((idx_r[:, None] - idx_r[None, :]).abs() >= 6) & ((dm0 < 13.5) | (dm_g_min < 9.5))
        pi_idx, pj_idx = nonloc_m.nonzero(as_tuple=True)
        if len(pi_idx) > 4096:
            sel_p = torch.randperm(len(pi_idx), device=device)[:4096]
            pi_idx, pj_idx = pi_idx[sel_p], pj_idx[sel_p]
    if len(pi_idx) > 16:
        dp_h = torch.sqrt(((t1_hat[:, pi_idx] - t1_hat[:, pj_idx]) ** 2).sum(-1) + 1e-4)  # (B, P)
        dp_g = torch.sqrt(((t1[:, pi_idx] - t1[:, pj_idx]) ** 2).sum(-1) + 1e-4)
        c_h = torch.sigmoid((8.0 - dp_h) / 0.55)
        c_g = torch.sigmoid((8.0 - dp_g) / 0.55)
        p_h, p_g = c_h.mean(dim=0), c_g.mean(dim=0)
        # Match BOTH contact occupancy p_ij (Weak Contacts) AND contact-switching variance Var(c_ij) (Transient Contacts)!
        v_h = ((c_h - p_h.unsqueeze(0)) ** 2).mean(dim=0)
        v_g = ((c_g - p_g.unsqueeze(0)) ** 2).mean(dim=0)
        # Plus ensemble distance mean & spread on transient-prone pairs
        l_cont = 6.0 * F.mse_loss(p_h, p_g) + 10.0 * F.mse_loss(v_h, v_g) + 0.15 * F.smooth_l1_loss(dp_h.mean(0), dp_g.mean(0), beta=0.5)
    else:
        c_h = torch.sigmoid((8.0 - d_nb_h) / 0.55)
        c_g = torch.sigmoid((8.0 - d_nb_g) / 0.55)
        l_cont = 6.0 * F.mse_loss(c_h.mean(0), c_g.mean(0))

    # Stronger aqueous mean-position anchor (directly lowers RMWD trans!) + clash hinge
    l_mean = F.smooth_l1_loss(t1_hat.mean(dim=0), eq_ca_mean, beta=0.35) * 0.55
    clash = F.relu(3.35 - d_nb_h[:, :, :K_LOCAL_V50]).pow(2).mean() * 2.0

    w_ep = float((s * s).mean().item())
    w_flex = 1.0 + 0.25 * max(0.0, min((float(it["gt_pw_rmsd"]) - 2.5) / 4.0, 1.5))
    loss = w_flex * (l_t + 0.35 * l_w + 0.45 * l_chi + w_ep * (0.18 * l_pep + 0.35 * l_rama + 0.45 * l_nb + 0.55 * l_cont + l_mean + clash))
    return loss, {"tot": float(loss.item()), "lt": float(l_t.item()), "lchi": float(l_chi.item()), "rama": float(l_rama.item()), "cont": float(l_cont.item())}


@torch.no_grad()
def evaluate_mdcath_unseen_3d(
    s1: GraphDPSAOmniprotSemigroupV5,
    s2: DPSAOmniprotSE3AllAtomFlowV5,
    kin: AllAtomKinematics,
    md_unseen: List[Dict[str, Any]],
    device: torch.device,
    n_samples: int = 16,
) -> Dict[str, Any]:
    """Evaluate ONE unified v5.0 checkpoint on zero-homolog unseen mdCATH 320-450 K 3D all-atom unfolding!"""
    s1.eval(); s2.eval()
    attach_stage1_v50(s1, md_unseen, device)
    dt = 1.0 / 16.0
    per_temp: Dict[int, Dict[str, List[float]]] = {int(T): {"ca_rmsd_mae": [], "rg_mae": [], "rmsf_r": [], "pred_rmsd": [], "gt_rmsd": []} for T in MDCATH_TEMPS}
    for it in md_unseen:
        L = it["L"]; Ti = int(it["temp_K"])
        R0 = torch.from_numpy(it["R0"]).to(device)
        t0 = torch.from_numpy(it["t0"]).to(device)
        chi0 = torch.from_numpy(it["crys_chi"]).to(device)
        nbr_idx = torch.from_numpy(it["nbr_idx"]).to(device)
        mu_ca = torch.from_numpy(it["s1_mu"]).to(device)
        B_modes = torch.from_numpy(it["s1_B"].astype(np.float32)).to(device)
        loc_std = torch.from_numpy(it["s1_loc_std"]).to(device)
        cond_s2 = torch.from_numpy(it["cond_s2"].astype(np.float32)).to(device)
        c_env = torch.from_numpy(make_env_vec(it["temp_K"], 0.0)).to(device)

        t_cur = GraphDPSAOmniprotSemigroupV5.sample_prior_ca(mu_ca, B_modes, loc_std, R0, n_samples)
        R_cur = torch.matmul(R0.unsqueeze(0).expand(n_samples, L, 3, 3), rodrigues_exp(torch.randn(n_samples, L, 3, device=device) * 0.25))
        c_cur = wrap_angle(chi0.unsqueeze(0).expand(n_samples, L, 4) + torch.randn(n_samples, L, 4, device=device) * 1.1)
        for k in range(16):
            sv = torch.full((n_samples,), (k + 0.5) * dt, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                vt, vw, vc = s2(R_cur, t_cur, c_cur, R0, t0, chi0, mu_ca, cond_s2, c_env, nbr_idx, sv)
            t_cur = t_cur + dt * 5.0 * vt.float()
            R_cur = torch.matmul(R_cur, rodrigues_exp(dt * vw.float()))
            c_cur = wrap_angle(c_cur + dt * vc.float())

        ca_gen = t_cur.cpu().numpy()  # (N, L, 3)
        ca_gt = it["eq_bb_cpu"][:, :, 1, :].astype(np.float32)  # (N_gt, L, 3)
        ca_ref = it["t0"]

        pr_rmsd = float(np.sqrt(((ca_gen - ca_ref[None]) ** 2).sum(-1).mean(-1)).mean())
        gt_rmsd = float(np.sqrt(((ca_gt - ca_ref[None]) ** 2).sum(-1).mean(-1)).mean())
        pr_rg = float(np.sqrt(((ca_gen - ca_gen.mean(1, keepdims=True)) ** 2).sum(-1).mean(-1)).mean())
        gt_rg = float(np.sqrt(((ca_gt - ca_gt.mean(1, keepdims=True)) ** 2).sum(-1).mean(-1)).mean())
        pr_rmsf = np.sqrt(((ca_gen - ca_gen.mean(0, keepdims=True)) ** 2).sum(-1).mean(0))
        gt_rmsf = it["ref_rmsf"]
        r_f = float(pearsonr(pr_rmsf, gt_rmsf)[0]) if np.std(pr_rmsf) > 1e-6 else 0.0

        b = per_temp[Ti]
        b["ca_rmsd_mae"].append(abs(pr_rmsd - gt_rmsd))
        b["rg_mae"].append(abs(pr_rg - gt_rg))
        b["rmsf_r"].append(r_f)
        b["pred_rmsd"].append(pr_rmsd)
        b["gt_rmsd"].append(gt_rmsd)

    summary = {"n_trajs_evaluated": len(md_unseen), "per_temperature": {}}
    all_pr, all_gt, all_mae, all_rg, all_rf = [], [], [], [], []
    for Ti in [int(T) for T in MDCATH_TEMPS]:
        b = per_temp[Ti]
        if not b["ca_rmsd_mae"]:
            continue
        all_pr.extend(b["pred_rmsd"]); all_gt.extend(b["gt_rmsd"])
        all_mae.extend(b["ca_rmsd_mae"]); all_rg.extend(b["rg_mae"]); all_rf.extend(b["rmsf_r"])
        summary["per_temperature"][f"{Ti}K"] = {
            "n_domains": len(b["ca_rmsd_mae"]),
            "ca_rmsd_mae_A": round(float(np.mean(b["ca_rmsd_mae"])), 3),
            "rg_mae_A": round(float(np.mean(b["rg_mae"])), 3),
            "within_prot_rmsf_r": round(float(np.mean(b["rmsf_r"])), 3),
            "mean_pred_rmsd_A": round(float(np.mean(b["pred_rmsd"])), 2),
            "mean_gt_rmsd_A": round(float(np.mean(b["gt_rmsd"])), 2),
            "cross_dom_spearman": round(float(spearmanr(b["pred_rmsd"], b["gt_rmsd"])[0]), 3),
        }
    summary["overall"] = {
        "ca_rmsd_mae_A": round(float(np.mean(all_mae)), 3),
        "rg_mae_A": round(float(np.mean(all_rg)), 3),
        "within_prot_rmsf_r": round(float(np.mean(all_rf)), 3),
        "pooled_3d_rmsd_spearman": round(float(spearmanr(all_pr, all_gt)[0]), 4),
    }
    return summary


def main():
    ap = argparse.ArgumentParser(description="DPSA v5.0 OmniProt (~73M Pure-Physics, 0 Frozen ESM-2, 300-450 K Unified)")
    ap.add_argument("--out-dir", default=os.path.join(DATA_ROOT, "dpsa_v50", "omniprot_v50"))
    ap.add_argument("--pdb-out-dir", default=os.path.join(DATA_ROOT, "dpsa_v50", "atlas_v50_pdbs"))
    ap.add_argument("--mdcath-dir", default=os.path.join(DATA_ROOT, "dpsa_v50", "mdcath_v50_npz"))
    ap.add_argument("--phase", choices=["s1", "s2", "gen", "mdcath_eval", "all"], default="all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--s1-joint-epochs", type=int, default=16)
    ap.add_argument("--s1-ft-epochs", type=int, default=22)
    ap.add_argument("--s2-joint-steps", type=int, default=24000)
    ap.add_argument("--s2-ft-steps", type=int, default=20000)
    ap.add_argument("--n-samples", type=int, default=250)
    ap.add_argument("--gen-shard", default="0/1")
    args = ap.parse_args()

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

    # Load canonical AllAtomKinematics geometry (uses exact CHARMM crystal geometry from v4.0 if present)
    kin = AllAtomKinematics().to(device).eval()
    v4_ck_p = os.path.join(DATA_ROOT, "dpsa_v40", "atlas_large_49m_final", "ckpt_dpsa_v40_atlas_large_49m.pt")
    if os.path.exists(v4_ck_p):
        kin.load_state_dict(torch.load(v4_ck_p, map_location="cpu", weights_only=False)["kin"], strict=True)

    # 24 log-spaced displacement bins covering 0 -> 22 A (handles both 300 K & 450 K unfolding cleanly!)
    centers_1d = torch.linspace(0.0, math.log1p(22.0), 24, dtype=torch.float32)
    sigma_1d = float((centers_1d[1] - centers_1d[0]).item() * 0.90)
    w_1d_A = torch.expm1(centers_1d.to(device))
    D_1d = torch.abs(w_1d_A.unsqueeze(1) - w_1d_A.unsqueeze(0))

    torch.manual_seed(args.seed + local_rank)
    np.random.seed(args.seed + local_rank)
    s1 = GraphDPSAOmniprotSemigroupV5(
        centers_1d=centers_1d, sigma_1d=sigma_1d,
        phys_dim=64, env_dim=4, dim=448, edge_dim=80, depth=10, n_heads=8, m_loc=24, k_anm=K_ANM_V50, k_gnn_modes=40, bridge_dim=128,
    ).to(device)
    s2 = DPSAOmniprotSE3AllAtomFlowV5(cond_dim=225, env_dim=4, dim=448, depth=12, n_heads=8, n_pts=6).to(device)

    p_s1 = sum(p.numel() for p in s1.parameters())
    p_s2 = sum(p.numel() for p in s2.parameters())
    if is_main:
        print(f"=== DPSA v5.0 OmniProt (PURE PHYSICS, 0 FROZEN ESM-2!): Stage1={p_s1:,} ({p_s1/1e6:.2f}M) + Stage2={p_s2:,} ({p_s2/1e6:.2f}M) = TOTAL {p_s1+p_s2:,} ({(p_s1+p_s2)/1e6:.2f}M) ===", flush=True)
        eq_chk = verify_se3_v50(s1, s2, device)
        print(f"=== Strict fp64 SE(3) Equivariance Audit: {eq_chk} ===", flush=True)
        assert eq_chk["s1_inv"] < 1e-9 and eq_chk["s2_vt_eq"] < 1e-9 and eq_chk["s2_vw_inv"] < 1e-9 and eq_chk["s2_chi_inv"] < 1e-9

    t_ld = time.time()
    atlas_te = load_atlas_v50(os.path.join(DATA_ROOT, "dpsa_v30", "atlas_test_npz"), os.path.join(DATA_ROOT, "dpsa_v30", "atlas_splits", "atlas_test.csv"))
    atlas_tr, atlas_va, md_tr, md_unseen = [], [], [], []
    if args.phase in ("s1", "s2", "all"):
        atlas_tr = load_atlas_v50(os.path.join(DATA_ROOT, "dpsa_v30", "atlas_train_npz"), os.path.join(DATA_ROOT, "dpsa_v30", "atlas_splits", "atlas_train.csv"))
        atlas_va = load_atlas_v50(os.path.join(DATA_ROOT, "dpsa_v30", "atlas_train_npz"), os.path.join(DATA_ROOT, "dpsa_v30", "atlas_splits", "atlas_val.csv"))
        md_tr = load_mdcath_v50(args.mdcath_dir, split="train", temps_to_use=(0, 1, 2, 3, 4))
    if args.phase in ("s1", "mdcath_eval", "all"):
        md_unseen = load_mdcath_v50(args.mdcath_dir, split="unseen", temps_to_use=(0, 1, 2, 3, 4))

    # Split mdCATH unseen cleanly: never select on test; use a small 25-domain mdCATH-train holdout or monitor only!
    md_val_monitor = md_tr[:100] if len(md_tr) > 500 else []
    if is_main:
        n_md_doms = len({x["dom_name"] for x in md_tr})
        n_md_u_doms = len({x["dom_name"] for x in md_unseen})
        print(
            f"[Data Ready in {time.time()-t_ld:.1f}s] ATLAS train={len(atlas_tr)} | val={len(atlas_va)} | test={len(atlas_te)} "
            f"| mdCATH train={len(md_tr)} trajs ({n_md_doms} doms, 320-450K) | mdCATH unseen={len(md_unseen)} trajs ({n_md_u_doms} doms)",
            flush=True,
        )
        if args.phase in ("s1", "all"):
            manifest = {
                "atlas_train_names": sorted([x["name"] for x in atlas_tr]),
                "atlas_val_names": sorted([x["name"] for x in atlas_va]),
                "atlas_test_names": sorted([x["name"] for x in atlas_te]),
                "mdcath_train_domains": sorted(list({x["dom_name"] for x in md_tr})),
                "mdcath_train_n_trajs": len(md_tr),
                "mdcath_unseen_domains": sorted(list({x["dom_name"] for x in md_unseen})),
                "mdcath_unseen_n_trajs": len(md_unseen),
            }
            with open(os.path.join(args.out_dir, "v50_data_manifest.json"), "w", encoding="utf-8") as mf:
                json.dump(manifest, mf, indent=2)

    s1_ckpt_path = os.path.join(args.out_dir, "ckpt_s1_v50_omniprot.pt")
    full_ckpt_path = os.path.join(args.out_dir, "ckpt_dpsa_v50_omniprot_purephys.pt")

    # =========================================================================
    # STAGE 1: UNIFIED FULL-TEMPERATURE (300-450 K) PURE-PHYSICS SEMIGROUP
    # =========================================================================
    if args.phase in ("s1", "all"):
        if is_main:
            s1_ema = copy.deepcopy(s1).eval()
            best_score = -1e9
            best_sd = None

            def run_s1_phase(tag, atlas_pool, md_pool, md_cap_per_ep, n_epochs, lr_max, lr_min, ema_decay, wd):
                nonlocal best_score, best_sd
                if n_epochs <= 0:
                    return
                opt = torch.optim.AdamW(s1.parameters(), lr=lr_max, weight_decay=wd)
                ep_len = len(atlas_pool) + min(len(md_pool), md_cap_per_ep)
                accum = 4
                tot_steps = max(1, (n_epochs * ep_len) // accum)
                warmup = min(200, max(30, tot_steps // 15))
                def lr_fn(st):
                    if st < warmup:
                        return float(st + 1) / float(warmup)
                    prog = float(st - warmup) / float(max(1, tot_steps - warmup))
                    return (lr_min / lr_max) + 0.5 * (1.0 - lr_min / lr_max) * (1.0 + math.cos(math.pi * min(prog, 1.0)))
                sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
                t0 = time.time()
                rng = np.random.default_rng(args.seed + (0 if "Joint" in tag else 777))
                pw_hist: List[Tuple[float, float]] = []

                for ep in range(1, n_epochs + 1):
                    s1.train()
                    # Balance ATLAS 300 K + stratified random subsample of ALL 5-T mdCATH each epoch!
                    if md_pool and md_cap_per_ep > 0:
                        m_idx = rng.choice(len(md_pool), size=min(len(md_pool), md_cap_per_ep), replace=False)
                        ep_items = list(atlas_pool) + [md_pool[int(i)] for i in m_idx]
                    else:
                        ep_items = list(atlas_pool)
                    order = rng.permutation(len(ep_items))
                    opt.zero_grad()
                    aloss, acnt, sk = 0.0, 0, 0
                    for si, idx in enumerate(order):
                        it = ep_items[int(idx)]
                        g = item_to_gpu_v50(it, device)
                        loss, st = stage1_loss_v50(s1, it, g, w_1d_A, D_1d, pw_hist)
                        if not torch.isfinite(loss):
                            sk += 1; opt.zero_grad(); continue
                        pw_hist.append((st["pred_pw"], float(it["gt_pw_rmsd"])))
                        if len(pw_hist) > 24:
                            pw_hist.pop(0)
                        (loss / accum).backward()
                        aloss += st["tot"]; acnt += 1
                        if (si + 1) % accum == 0 or (si + 1) == len(order):
                            gn = torch.nn.utils.clip_grad_norm_(s1.parameters(), 1.0)
                            if torch.isfinite(gn):
                                opt.step(); sch.step()
                                with torch.no_grad():
                                    for pe, pm in zip(s1_ema.parameters(), s1.parameters()):
                                        pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)
                            else:
                                sk += 1
                            opt.zero_grad()
                    if ep % 2 == 0 or ep == 1 or ep == n_epochs:
                        vm = eval_stage1_v50(s1_ema, atlas_va, device, w_1d_A)
                        sc = (
                            vm["rmsf_r_med"]
                            + 0.55 * vm["pw_r"]
                            + 0.35 * vm["global_rmsf_r"]
                            - 0.18 * vm["mu_rmsd_A"]
                            + 0.15 * min(vm["pc3_ratio"], 1.1)
                            + 0.15 * vm["kin_end_r"]
                            - 0.20 * abs(vm["cov90_end_pct"] / 100.0 - 0.90)
                        )
                        mark = ""
                        if sc > best_score:
                            best_score = sc
                            best_sd = copy.deepcopy(s1_ema.state_dict())
                            mark = " *BEST*"
                            torch.save({
                                "s1": best_sd, "centers_1d": centers_1d.numpy(), "sigma_1d": sigma_1d,
                                "kin": kin.state_dict(), "val_metrics": vm,
                                "n_atlas_train": len(atlas_tr), "n_mdcath_trajs": len(md_tr),
                            }, s1_ckpt_path)
                        print(
                            f"  [{tag} ep {ep:2d}/{n_epochs}] loss={aloss/max(acnt,1):.3f} (sk={sk}) | "
                            f"val39 rmsf={vm['rmsf_r_med']:.3f} glob={vm['global_rmsf_r']:.3f} pw={vm['pw_r']:.3f} "
                            f"mu={vm['mu_rmsd_A']:.2f}A k100={vm['kin_end_r']:.3f} cov90={vm['cov90_end_pct']:.1f}% | {time.time()-t0:.0f}s{mark}",
                            flush=True,
                        )

            # Phase 1A: Broad Unified Pretraining (all ATLAS + 3,000 5-T mdCATH trajs/epoch)
            print(f"\n=== Stage 1A: Unified Joint Pretraining (ATLAS={len(atlas_tr)} + 3,000/ep from {len(md_tr)} 5-T mdCATH, {args.s1_joint_epochs} eps) ===", flush=True)
            run_s1_phase("S1-Unified", atlas_tr, md_tr, 3000, args.s1_joint_epochs, lr_max=2.4e-4, lr_min=4e-5, ema_decay=0.996, wd=8e-3)

            if best_sd is not None:
                s1.load_state_dict(best_sd)
                s1_ema.load_state_dict(best_sd)

            # Phase 1B: Balanced High-Precision Dual-Domain Fine-Tuning (all ATLAS 300 K + 600 5-T mdCATH/ep to preserve 320-450K melting!)
            print(f"\n=== Stage 1B: Dual-Domain Precision Fine-Tuning (ATLAS={len(atlas_tr)} + 600/ep 5-T mdCATH, {args.s1_ft_epochs} eps) ===", flush=True)
            run_s1_phase("S1-DualFT", atlas_tr, md_tr, 600, args.s1_ft_epochs, lr_max=7e-5, lr_min=4e-6, ema_decay=0.9988, wd=1e-2)

            if best_sd is not None:
                s1_ema.load_state_dict(best_sd)
            val_fin = eval_stage1_v50(s1_ema, atlas_va, device, w_1d_A)
            test_fin = eval_stage1_v50(s1_ema, atlas_te, device, w_1d_A)
            md_u_s1 = eval_stage1_v50(s1_ema, md_unseen, device, w_1d_A) if md_unseen else {}
            print(f"=== Stage 1 FINAL | Val(39): {val_fin} | ATLAS Test(82): {test_fin} | mdCATH Unseen(5T): {md_u_s1} ===", flush=True)
            torch.save({
                "s1": s1_ema.state_dict(), "centers_1d": centers_1d.numpy(), "sigma_1d": sigma_1d,
                "kin": kin.state_dict(), "val_metrics": val_fin, "test_atlas_s1": test_fin, "test_mdcath_s1": md_u_s1,
                "n_atlas_train": len(atlas_tr), "n_mdcath_trajs": len(md_tr),
            }, s1_ckpt_path)
            s1.load_state_dict(s1_ema.state_dict())
        if world_size > 1:
            dist.barrier()

    ck1 = torch.load(s1_ckpt_path, map_location=device, weights_only=False)
    s1.load_state_dict(ck1["s1"], strict=True)
    s1.eval()

    # =========================================================================
    # STAGE 2: 38M SPARSE SE(3)-IPA ALL-ATOM FLOW (2x H100 DDP!)
    # =========================================================================
    if args.phase in ("s2", "all"):
        if is_main:
            print(f"\n=== Stage 2 Setup: attaching Stage-1 priors from {s1_ckpt_path} ===", flush=True)
        attach_stage1_v50(s1, atlas_tr, device)
        attach_stage1_v50(s1, atlas_va, device)
        attach_stage1_v50(s1, atlas_te, device)
        if md_tr:
            attach_stage1_v50(s1, md_tr, device)

        s2_ema = copy.deepcopy(s2).eval()
        s2_train = DDP(s2, device_ids=[local_rank], find_unused_parameters=False) if world_size > 1 else s2
        loc_ncc = kin.local_pos[:, :3].float().to(device)

        def save_full(path_out):
            torch.save({
                "s1": ck1["s1"],
                "s2": s2_ema.state_dict(),
                "centers_1d": centers_1d.numpy(),
                "sigma_1d": sigma_1d,
                "kin": kin.state_dict(),
                "cfg": {
                    "version": "v5.0.0", "pure_physics": True, "frozen_esm2_params": 0,
                    "phys_dim": 64, "env_dim": 4, "k_local": K_LOCAL_V50, "k_global": 16,
                    "s1_dim": 448, "s1_depth": 10, "s1_heads": 8, "s1_edge_dim": 80, "m_loc": 24, "k_gnn_modes": 40, "bridge_dim": 128,
                    "s2_cond_dim": 225, "s2_dim": 448, "s2_depth": 12, "s2_heads": 8, "s2_pts": 6,
                    "s1_params": p_s1, "s2_params": p_s2, "total_params": p_s1 + p_s2,
                    "n_atlas_train": len(atlas_tr), "n_mdcath_trajs": len(md_tr),
                },
                "val_s1": ck1.get("val_metrics"),
                "test_atlas_s1": ck1.get("test_atlas_s1"),
                "test_mdcath_s1": ck1.get("test_mdcath_s1"),
            }, path_out)

        def run_s2_phase(tag, p_atlas, n_steps, lr_max, lr_min, ema_decay):
            if n_steps <= 0:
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
            rng = np.random.default_rng(2000 + local_rank * 131 + (0 if "Joint" in tag else 500))
            buf = {"tot": 0.0, "lt": 0.0, "lchi": 0.0, "rama": 0.0, "cont": 0.0, "n": 0}
            for st in range(1, n_steps + 1):
                use_at = (not md_tr) or (float(rng.random()) < p_atlas)
                pool = atlas_tr if use_at else md_tr
                it = pool[int(rng.integers(0, len(pool)))]
                loss, ds = stage2_step_loss_v50(s2_train, it, loc_ncc, device)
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
                    buf[k] += ds[k]
                buf["n"] += 1
                if is_main and (st % 2000 == 0 or st == 1 or st == n_steps):
                    nb = max(buf["n"], 1)
                    print(
                        f"  [{tag} step {st:5d}/{n_steps}] tot={buf['tot']/nb:.4f} lt={buf['lt']/nb:.4f} "
                        f"lchi={buf['lchi']/nb:.4f} rama={buf['rama']/nb:.4f} cont={buf['cont']/nb:.4f} | {time.time()-t0:.0f}s",
                        flush=True,
                    )
                    buf = {"tot": 0.0, "lt": 0.0, "lchi": 0.0, "rama": 0.0, "cont": 0.0, "n": 0}
                if is_main and st % 5000 == 0:
                    save_full(full_ckpt_path)

        # Phase 2A: 50% ATLAS 300K + 50% mdCATH 320-450K joint all-atom pretraining
        if is_main:
            print(f"\n=== Stage 2A: Unified 300-450K All-Atom Pretraining ({args.s2_joint_steps} steps x {world_size} GPUs) ===", flush=True)
        run_s2_phase("S2-Joint", 0.50, args.s2_joint_steps, lr_max=2.8e-4, lr_min=3e-5, ema_decay=0.9985)

        # Phase 2B: 78% ATLAS 300K + 22% mdCATH 320-450K dual-domain precision fine-tuning
        if is_main:
            print(f"\n=== Stage 2B: Dual-Domain Precision Fine-Tuning ({args.s2_ft_steps} steps x {world_size} GPUs) ===", flush=True)
        run_s2_phase("S2-DualFT", 0.78, args.s2_ft_steps, lr_max=9e-5, lr_min=5e-6, ema_decay=0.9993)

        if is_main:
            save_full(full_ckpt_path)
            print(f"=== SAVED FULL DPSA v5.0 CHECKPOINT -> {full_ckpt_path} ===", flush=True)
        if world_size > 1:
            dist.barrier()

    # =========================================================================
    # GENERATE 250 ALL-ATOM CONFORMERS FOR ALL 82 OFFICIAL ATLAS TEST PROTEINS
    # =========================================================================
    if args.phase in ("gen", "all") and is_main:
        ck_f = torch.load(full_ckpt_path, map_location=device, weights_only=False)
        s1.load_state_dict(ck_f["s1"], strict=True); s1.eval()
        s2.load_state_dict(ck_f["s2"], strict=True); s2.eval()
        attach_stage1_v50(s1, atlas_te, device)

        # Evaluate 0 -> 100 ns kinetics + 90%-PI calibration across all 82 unseen ATLAS test proteins!
        w_np = w_1d_A.cpu().numpy()
        kin_eval = {"times_ns": ATLAS_KIN_TIMES_NS[1:].tolist(), "per_time_mae_A": [], "per_time_spearman": [], "per_time_pearson": [], "cov90_3rep_pct": []}
        for ti in range(1, len(ATLAS_KIN_TIMES_NS)):
            maes, rhos, prs, c90s = [], [], [], []
            for it in atlas_te:
                p_t = it["s1_p_traj"][ti].astype(np.float32)
                pr_d = (p_t * w_np[None, :]).sum(-1)
                gt_d = it["kin_disp_mean"][ti]
                maes.append(float(np.mean(np.abs(pr_d - gt_d))))
                rhos.append(float(spearmanr(pr_d, gt_d)[0]))
                prs.append(float(pearsonr(pr_d, gt_d)[0]))
                cdf = np.cumsum(p_t, axis=-1); cdf[:, -1] = 1.0
                q05 = np.array([np.interp(0.05, cdf[i], w_np) for i in range(len(cdf))])
                q95 = np.array([np.interp(0.95, cdf[i], w_np) for i in range(len(cdf))])
                yr = it["kin_disp_reps"][:, ti, :]
                c90s.append(float(np.mean((yr >= q05[None, :]) & (yr <= q95[None, :]))))
            kin_eval["per_time_mae_A"].append(round(float(np.mean(maes)), 4))
            kin_eval["per_time_spearman"].append(round(float(np.mean(rhos)), 4))
            kin_eval["per_time_pearson"].append(round(float(np.mean(prs)), 4))
            kin_eval["cov90_3rep_pct"].append(round(100.0 * float(np.mean(c90s)), 2))
        print(
            f"=== ATLAS-82 0->100ns Kinetics: MAE={kin_eval['per_time_mae_A'][0]}->{kin_eval['per_time_mae_A'][-1]}A | "
            f"r={kin_eval['per_time_pearson'][-1]} | 90%-PI cov={kin_eval['cov90_3rep_pct'][0]}%->{kin_eval['cov90_3rep_pct'][-1]}% ===",
            flush=True,
        )

        N_SAMP = args.n_samples
        sh_idx, sh_tot = [int(x) for x in args.gen_shard.split("/")]
        my_te = [it for i, it in enumerate(atlas_te) if (i % sh_tot) == sh_idx]
        dt = 1.0 / 16.0
        torch.cuda.synchronize(); tg0 = time.time()
        total_models = 0
        for gi, it in enumerate(my_te, 1):
            L, nm = it["L"], it["name"]
            R0 = torch.from_numpy(it["R0"]).to(device)
            t0 = torch.from_numpy(it["t0"]).to(device)
            chi0 = torch.from_numpy(it["crys_chi"]).to(device)
            aa_idx = torch.from_numpy(it["aa_idx"]).to(device)
            nbr_idx = torch.from_numpy(it["nbr_idx"]).to(device)
            mu_ca = torch.from_numpy(it["s1_mu"]).to(device)
            B_modes = torch.from_numpy(it["s1_B"].astype(np.float32)).to(device)
            loc_std = torch.from_numpy(it["s1_loc_std"]).to(device)
            cond_s2 = torch.from_numpy(it["cond_s2"].astype(np.float32)).to(device)
            c_env = torch.from_numpy(make_env_vec(300.0, 1.0)).to(device)

            chunk = 24 if L <= 250 else (12 if L <= 450 else 6)
            a14_all = []
            for s_i in range(0, N_SAMP, chunk):
                Bc = min(chunk, N_SAMP - s_i)
                with torch.no_grad():
                    t_cur = GraphDPSAOmniprotSemigroupV5.sample_prior_ca(mu_ca, B_modes, loc_std, R0, Bc)
                    R_cur = torch.matmul(R0.unsqueeze(0).expand(Bc, L, 3, 3), rodrigues_exp(torch.randn(Bc, L, 3, device=device) * 0.25))
                    c_cur = wrap_angle(chi0.unsqueeze(0).expand(Bc, L, 4) + torch.randn(Bc, L, 4, device=device) * 1.1)
                    for k in range(16):
                        sv = torch.full((Bc,), (k + 0.5) * dt, device=device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            vt, vw, vc = s2(R_cur, t_cur, c_cur, R0, t0, chi0, mu_ca, cond_s2, c_env, nbr_idx, sv)
                        t_cur = t_cur + dt * 5.0 * vt.float()
                        R_cur = torch.matmul(R_cur, rodrigues_exp(dt * vw.float()))
                        c_cur = wrap_angle(c_cur + dt * vc.float())
                a14_all.append(fast_peptide_rama_polish(R_cur, t_cur, c_cur, aa_idx, kin, n_steps=20).cpu().numpy())
            a14_np = np.concatenate(a14_all, axis=0)
            ref_pdb = os.path.join(DATA_ROOT, "dpsa_v30", "atlas_test_ref_pdbs", f"{nm}.pdb")
            write_atlas_pdb_charmm(os.path.join(args.pdb_out_dir, f"{nm}.pdb"), a14_np, it["aa_idx"], ref_pdb)
            total_models += N_SAMP
            if gi % 10 == 0 or gi == len(my_te):
                print(f"  [shard {sh_idx}/{sh_tot}] Generated {gi}/{len(my_te)} ATLAS-82 ensembles ({total_models} PDBs) in {time.time()-tg0:.1f}s", flush=True)
        torch.cuda.synchronize(); gen_s = time.time() - tg0
        if sh_idx == 0:
            json.dump({
                "model": "DPSA-OmniProt-v5.0", "pure_physics": True,
                "s1_params": p_s1, "s2_params": p_s2, "total_params": p_s1 + p_s2, "frozen_esm2_params": 0,
                "gen_elapsed_s": round(gen_s, 2), "sec_per_protein": round(gen_s / max(len(my_te), 1), 2),
                "kinetics_0_to_100ns": kin_eval,
            }, open(os.path.join(args.out_dir, "atlas_v50_meta.json"), "w"), indent=2)
        print(f"=== [shard {sh_idx}/{sh_tot}] DONE ({gen_s:.1f}s) ===", flush=True)

    # =========================================================================
    # ZERO-HOMOLOG UNSEEN mdCATH 320-450 K 3D ALL-ATOM UNFOLDING BENCHMARK
    # =========================================================================
    if args.phase in ("mdcath_eval", "all") and is_main and md_unseen:
        ck_f = torch.load(full_ckpt_path, map_location=device, weights_only=False)
        s1.load_state_dict(ck_f["s1"], strict=True); s1.eval()
        s2.load_state_dict(ck_f["s2"], strict=True); s2.eval()
        md_res = evaluate_mdcath_unseen_3d(s1, s2, kin, md_unseen, device, n_samples=16)
        json.dump(md_res, open(os.path.join(args.out_dir, "mdcath_unseen_5T_3d_eval.json"), "w"), indent=2)
        print("=== UNSEEN mdCATH 320-450 K 3D ALL-ATOM BENCHMARK ===", flush=True)
        print(json.dumps(md_res, indent=2), flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

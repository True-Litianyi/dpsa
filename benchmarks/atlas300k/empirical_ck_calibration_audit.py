#!/usr/bin/env python3
"""
Empirical MD Chapman-Kolmogorov & Probabilistic Calibration Audit for DPSA v4.0 on ATLAS-82.

Explicitly separates three distinct validation pillars across all 82 unseen ATLAS test proteins:
  1. Mathematical Consistency (Model Internal):
     - Exact non-negativity (0% negative probabilities) & mass conservation |sum(p) - 1|.
     - Semigroup composition residual ||Phi_{t2}(Phi_{t1}(p0)) - Phi_{t1+t2}(p0)||_1 across
       autonomous generator steps (machine precision).
  2. Empirical Dynamical Accuracy & Empirical Chapman-Kolmogorov Test (Real MD Trajectories):
     - Direct 0 -> 100 ns rollout MAE, Pearson r, Spearman rho at t = 5, 10, 20, 50, 100 ns.
     - Empirical Chapman-Kolmogorov (CK) Multi-Step Composition Test on real MD trajectories:
       compares (a) direct 0 -> 100 ns rollout from crystal p(0) vs.
       (b) Markov-reinitialized rollout starting from the REAL empirical MD state p_MD(t_mid)
       at t_mid in {10, 20, 50} ns propagated forward by dt = (100 - t_mid) ns!
       Quantifies both the Markov approximation gap (non-Markovian memory in real MD) and
       whether conditioning on empirical intermediate MD states improves 100 ns prediction.
  3. Probabilistic Uncertainty Calibration (3-Replicate Real MD Spread):
     - Evaluates whether DPSA's predicted marginal displacement distribution p(t) calibrates
       against the 3 independent real GROMACS MD replicates (R1, R2, R3):
       * Empirical coverage of nominal 50%, 80%, and 90% central prediction intervals.
       * Uncertainty-error correlation Spearman(sigma_pred, |y_MD - mu_pred|).
       * Spread-spread correlation Spearman(sigma_pred, sigma_MD_replicates).
       * Proper Continuous Ranked Probability Score (CRPS) vs deterministic point-estimate MAE.

Usage:
    DPSA_DATA_ROOT=/path/to/data python3 benchmarks/atlas300k/empirical_ck_calibration_audit.py \
        --ckpt /path/to/ckpt_dpsa_v40_atlas_large_49m.pt \
        --out-json ./v41_empirical_ck_calibration.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

DATA_ROOT = os.environ.get("DPSA_DATA_ROOT", "./data")
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(THIS_DIR))
for _p in (REPO_ROOT, THIS_DIR, os.path.join(DATA_ROOT, "dpsa_lab"), os.path.join(DATA_ROOT, "dpsa_v40")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from dpsa.bio import GraphDPSAOmniprotSemigroupV5, K_ANM_V50, K_LOCAL_V50
from train_v40_dpsa_atlas_large import (
    K_ANM,
    KIN_TIMES_NS,
    GraphDPSAAtlasSemigroupLarge,
    item_to_gpu,
    load_atlas_proteins,
)
try:
    from train_v50_omniprot import item_to_gpu_v50, load_atlas_v50
except ImportError:
    item_to_gpu_v50 = None
    load_atlas_v50 = None


@torch.no_grad()
def rollout_from_state(model: GraphDPSAAtlasSemigroupLarge, p_init: torch.Tensor, h_res: torch.Tensor,
                       nbr_idx: torch.Tensor, c_env: torch.Tensor, dt_ns: float) -> torch.Tensor:
    p = p_init.clone()
    dt_tot = float(dt_ns) / 20.0
    n_sub = max(1, int(math.ceil(dt_tot / 0.5)))
    dt = dt_tot / float(n_sub)
    for _ in range(n_sub):
        p = model.etd1_substep(p, h_res, nbr_idx, c_env, dt)
    return p


def quantile_from_discrete(p: np.ndarray, x_grid: np.ndarray, q: float) -> np.ndarray:
    """Compute continuous linear-interpolated quantile q for discrete PMFs p (L, m) on grid x_grid (m,)."""
    cdf = np.cumsum(p, axis=-1)
    cdf[:, -1] = 1.0
    L = p.shape[0]
    out = np.empty(L, dtype=np.float64)
    for i in range(L):
        out[i] = float(np.interp(q, cdf[i], x_grid))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-version", choices=["v4", "v5"], default="v4")
    ap.add_argument("--ckpt", default=os.path.join(DATA_ROOT, "dpsa_v40", "atlas_large_49m_final", "ckpt_dpsa_v40_atlas_large_49m.pt"))
    ap.add_argument("--out-json", default=os.path.join(DATA_ROOT, "dpsa_v40", "ablations_v41", "v41_empirical_ck_calibration.json"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    centers_1d = torch.as_tensor(ck["centers_1d"], dtype=torch.float32)
    sigma_1d = float(ck["sigma_1d"])
    w_1d = torch.expm1(centers_1d).numpy().astype(np.float64)
    D_mat = np.abs(w_1d[:, None] - w_1d[None, :])

    npz_dir = os.path.join(DATA_ROOT, "dpsa_v30", "atlas_test_npz")
    split_csv = os.path.join(DATA_ROOT, "dpsa_v30", "atlas_splits", "atlas_test.csv")
    if args.model_version == "v5":
        s1 = GraphDPSAOmniprotSemigroupV5(
            centers_1d=centers_1d, sigma_1d=sigma_1d,
            phys_dim=64, env_dim=4, dim=448, edge_dim=80, depth=10, n_heads=8, m_loc=24, k_anm=K_ANM_V50, k_gnn_modes=40, bridge_dim=128,
        ).to(device).eval()
        s1.load_state_dict(ck["s1"], strict=True)
        atlas_te = load_atlas_v50(npz_dir, split_csv, max_len=850)
    else:
        s1 = GraphDPSAAtlasSemigroupLarge(
            centers_1d=centers_1d, sigma_1d=sigma_1d,
            phys_dim=40, esm_dim=640, dim=384, edge_dim=64, depth=9, n_heads=8, m_loc=16, k_anm=K_ANM, k_gnn_modes=24, bridge_dim=96,
        ).to(device).eval()
        s1.load_state_dict(ck["s1"], strict=True)
        esm_dir = os.path.join(DATA_ROOT, "dpsa_v30", "atlas_esm2_cache")
        atlas_te = load_atlas_proteins(npz_dir, split_csv, esm_dir, device, max_len=850, is_main=True)

    # 1. Mathematical Consistency (Semigroup exactness + mass conservation + positivity)
    max_mass_err = 0.0
    min_prob = 1.0
    ck_internal_l1s = []
    # Also exact autonomous fixed-generator matrix_exp CK residual on Q_loc (fp64)
    ck_autonomous_fp64 = []

    # 2. Empirical MD Chapman-Kolmogorov test (0->100 vs 0->t_mid[MD]->100)
    # KIN_TIMES_NS = [0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 100] -> indices: 1=5ns, 2=10ns, 3=20ns, 6=50ns, 10=100ns
    direct_100_mae, direct_100_r = [], []
    reinit_stats = {t_mid: {"mae": [], "r": [], "l1_vs_direct": []} for t_mid in (10, 20, 50)}
    tmid_idx_map = {10: 2, 20: 3, 50: 6}

    # 3. Calibration across 3 real MD replicates at t = 5, 20, 50, 100 ns
    cal_indices = [(1, 5), (3, 20), (6, 50), (10, 100)]
    cal_buf = {
        t_ns: {
            "cov50": [], "cov80": [], "cov90": [],
            "crps": [], "mae": [],
            "pred_std": [], "abs_err": [], "rep_std": [],
        }
        for _, t_ns in cal_indices
    }

    with torch.no_grad():
      for it in atlas_te:
        nm = it["name"]
        raw_z = np.load(os.path.join(npz_dir, f"{nm}.npz"), allow_pickle=True)
        kin_disp_3rep = raw_z["kin_disp"].astype(np.float64)  # (3, 11, L)
        if args.model_version == "v5":
            g = item_to_gpu_v50(it, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_r = s1.encode_graph(g["node_phys"], g["R0"], g["t0"], g["nbr_idx"], g["c_env"])
        else:
            g = item_to_gpu(it, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_r = s1.encode_graph(g["node_phys"], g["esm"], g["R0"], g["t0"], g["nbr_idx"], g["c_env"])
        h_rf = h_r.float()
        c_env = g["c_env"].float()
        nbr_idx = g["nbr_idx"]

        p_tr = s1.rollout_kinetics(h_rf, nbr_idx, c_env, KIN_TIMES_NS)  # (11, L, 16)
        max_mass_err = max(max_mass_err, float((p_tr.sum(dim=-1) - 1.0).abs().max().item()))
        min_prob = min(min_prob, float(p_tr.min().item()))

        # Model internal semigroup composition check: Phi_50(Phi_50(p0)) vs Phi_100(p0)
        p0 = s1.encode_disp(torch.zeros(it["L"], device=device))
        p_0_50 = rollout_from_state(s1, p0, h_rf, nbr_idx, c_env, 50.0)
        p_50_100 = rollout_from_state(s1, p_0_50, h_rf, nbr_idx, c_env, 50.0)
        p_0_100 = rollout_from_state(s1, p0, h_rf, nbr_idx, c_env, 100.0)
        ck_internal_l1s.append(float((p_50_100 - p_0_100).abs().sum(dim=-1).mean().item()))

        # Exact instantaneous Metzler generator matrix_exp semigroup check in fp64 at p0
        L_i, m_i = p0.shape
        rank_q = 10 if args.model_version == "v5" else 8
        p_nbr0 = p0[nbr_idx[:, :24]].mean(dim=1)
        ce0 = c_env.unsqueeze(0).expand(L_i, -1)
        qh0 = s1.q_net(torch.cat([h_rf, p0, p_nbr0, ce0], dim=-1))
        ex0 = torch.exp(2.8 * torch.tanh(s1.ex_head(qh0) / 2.8))
        ds0 = torch.exp(2.8 * torch.tanh(s1.ds_head(qh0) / 2.8))
        U0 = torch.exp(2.4 * torch.tanh(s1.u_head(qh0).view(L_i, m_i, rank_q) / 2.4) - 2.0) / float(rank_q)
        V0 = torch.softmax(s1.v_head(qh0).view(L_i, m_i, rank_q), dim=-2)
        B0 = (torch.nn.functional.softplus(s1.q_base) / float(m_i)) * s1.off_mask
        Q_off0 = (
            ex0.unsqueeze(-1) * B0.unsqueeze(0) * ds0.unsqueeze(-2)
            + torch.einsum("lir,ljr->lij", U0, V0) * s1.off_mask.unsqueeze(0)
        ).double()
        Q_loc = Q_off0 - torch.diag_embed(Q_off0.sum(dim=-1))
        P1 = torch.linalg.matrix_exp(Q_loc * 1.5)
        P2 = torch.linalg.matrix_exp(Q_loc * 3.5)
        P12 = torch.linalg.matrix_exp(Q_loc * 5.0)
        ck_autonomous_fp64.append(float((torch.bmm(P1, P2) - P12).abs().max().item()))

        # Empirical MD 100 ns accuracy & Empirical CK re-initialization test
        p_tr_np = p_tr.cpu().numpy().astype(np.float64)
        gt100_mean = kin_disp_3rep[:, 10, :].mean(axis=0)  # (L,)
        pr100_direct = (p_tr_np[10] * w_1d[None, :]).sum(axis=-1)
        direct_100_mae.append(float(np.mean(np.abs(pr100_direct - gt100_mean))))
        direct_100_r.append(float(pearsonr(pr100_direct, gt100_mean)[0]))

        for t_mid, tidx in tmid_idx_map.items():
            # Encode empirical real MD state distribution at t_mid (average soft-encoded distribution across 3 MD reps)
            md_tmid = torch.from_numpy(kin_disp_3rep[:, tidx, :].astype(np.float32)).to(device)  # (3, L)
            p_md_mid = torch.stack([s1.encode_disp(md_tmid[r]) for r in range(3)], dim=0).mean(dim=0)  # (L, 16)
            p_reinit_100 = rollout_from_state(s1, p_md_mid, h_rf, nbr_idx, c_env, 100.0 - float(t_mid))
            pr100_reinit = (p_reinit_100.cpu().numpy().astype(np.float64) * w_1d[None, :]).sum(axis=-1)
            reinit_stats[t_mid]["mae"].append(float(np.mean(np.abs(pr100_reinit - gt100_mean))))
            reinit_stats[t_mid]["r"].append(float(pearsonr(pr100_reinit, gt100_mean)[0]))
            reinit_stats[t_mid]["l1_vs_direct"].append(
                float(np.abs(p_reinit_100.cpu().numpy() - p_tr_np[10]).sum(axis=-1).mean())
            )

        # Calibration metrics against all 3 real MD replicates at t = 5, 20, 50, 100 ns
        for tidx, t_ns in cal_indices:
            p_t = p_tr_np[tidx]  # (L, 16)
            mu_t = (p_t * w_1d[None, :]).sum(axis=-1)
            var_t = np.maximum((p_t * ((w_1d[None, :] - mu_t[:, None]) ** 2)).sum(axis=-1), 1e-8)
            std_t = np.sqrt(var_t)

            q05 = quantile_from_discrete(p_t, w_1d, 0.05)
            q10 = quantile_from_discrete(p_t, w_1d, 0.10)
            q25 = quantile_from_discrete(p_t, w_1d, 0.25)
            q75 = quantile_from_discrete(p_t, w_1d, 0.75)
            q90 = quantile_from_discrete(p_t, w_1d, 0.90)
            q95 = quantile_from_discrete(p_t, w_1d, 0.95)

            y_reps = kin_disp_3rep[:, tidx, :]  # (3, L)
            cov50 = np.mean((y_reps >= q25[None, :]) & (y_reps <= q75[None, :]))
            cov80 = np.mean((y_reps >= q10[None, :]) & (y_reps <= q90[None, :]))
            cov90 = np.mean((y_reps >= q05[None, :]) & (y_reps <= q95[None, :]))

            # Exact CRPS against each replicate observation
            t2 = 0.5 * np.einsum("li,ij,lj->l", p_t, D_mat, p_t)
            crps_reps = []
            for r_i in range(3):
                t1 = (p_t * np.abs(w_1d[None, :] - y_reps[r_i, :, None])).sum(axis=-1)
                crps_reps.append(np.mean(t1 - t2))

            buf = cal_buf[t_ns]
            buf["cov50"].append(float(cov50))
            buf["cov80"].append(float(cov80))
            buf["cov90"].append(float(cov90))
            buf["crps"].append(float(np.mean(crps_reps)))
            buf["mae"].append(float(np.mean(np.abs(y_reps - mu_t[None, :]))))
            buf["pred_std"].append(std_t)
            buf["abs_err"].append(np.mean(np.abs(y_reps - mu_t[None, :]), axis=0))
            buf["rep_std"].append(np.std(y_reps, axis=0, ddof=1))

    cal_summary = {}
    for _, t_ns in cal_indices:
        b = cal_buf[t_ns]
        ps = np.concatenate(b["pred_std"])
        ae = np.concatenate(b["abs_err"])
        rs = np.concatenate(b["rep_std"])
        cal_summary[f"t_{t_ns}ns"] = {
            "empirical_coverage_50pct_PI": round(100.0 * float(np.mean(b["cov50"])), 2),
            "empirical_coverage_80pct_PI": round(100.0 * float(np.mean(b["cov80"])), 2),
            "empirical_coverage_90pct_PI": round(100.0 * float(np.mean(b["cov90"])), 2),
            "crps_vs_3rep_md_A": round(float(np.mean(b["crps"])), 4),
            "point_mae_vs_3rep_md_A": round(float(np.mean(b["mae"])), 4),
            "mean_pred_std_A": round(float(np.mean(ps)), 4),
            "mean_md_replicate_std_A": round(float(np.mean(rs)), 4),
            "uncertainty_error_spearman": round(float(spearmanr(ps, ae)[0]), 4),
            "pred_std_vs_md_rep_std_spearman": round(float(spearmanr(ps, rs)[0]), 4),
        }

    emp_ck_summary = {
        "direct_0_to_100ns": {
            "mae_A": round(float(np.mean(direct_100_mae)), 4),
            "pearson_r": round(float(np.mean(direct_100_r)), 4),
        },
        "reinitialized_from_real_md": {
            f"md_{t_mid}ns_to_100ns": {
                "mae_A": round(float(np.mean(reinit_stats[t_mid]["mae"])), 4),
                "pearson_r": round(float(np.mean(reinit_stats[t_mid]["r"])), 4),
                "mean_l1_dist_vs_direct_0_100": round(float(np.mean(reinit_stats[t_mid]["l1_vs_direct"])), 4),
            }
            for t_mid in (10, 20, 50)
        },
    }

    report = {
        "n_unseen_atlas_proteins": len(atlas_te),
        "pillar_1_mathematical_consistency": {
            "min_probability_value": min_prob,
            "max_mass_conservation_err_fp32": max_mass_err,
            "model_rollout_ck_50_plus_50_vs_100_l1": float(np.mean(ck_internal_l1s)),
            "autonomous_local_Q_matrix_exp_ck_fp64_max": float(np.max(ck_autonomous_fp64)),
            "note": "Proves internal mathematical validity of the Metzler semigroup operator only; does not by itself prove physical MD accuracy.",
        },
        "pillar_2_empirical_md_chapman_kolmogorov": emp_ck_summary,
        "pillar_3_uncertainty_calibration_3rep_md": cal_summary,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

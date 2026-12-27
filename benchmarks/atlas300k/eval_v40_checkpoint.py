#!/usr/bin/env python3
"""
Level-2 Independent Reproduction Script: From Published Pretrained Checkpoint to Official AlphaFlow Metrics.

Performs end-to-end single-GPU (or sharded multi-GPU) verification from the released checkpoint
`ckpt_dpsa_v40_atlas_large_49m.pt`:
  1. Verifies exact SHA256 checksum of the downloaded checkpoint (unless `--skip-sha256` is passed).
  2. Verifies exact trainable parameter counts (Stage 1: 23,619,544; Stage 2: 25,601,194; Total: 49,220,738).
  3. Runs strict fp64 SE(3) equivariance verification on both stages (< 1e-9).
  4. Evaluates 0 -> 100 ns continuous-time semigroup kinetics across all 82 official `atlas_test_82.csv` proteins.
  5. Generates 250 CHARMM-atom-ordered all-atom PDB conformers per protein (20,500 models total).
  6. Optionally invokes unmodified `bjing2016/alphaflow` (pinned commit `0408d7c89dac444a43a9089d7427ce470b0a5e67`)
     `scripts/analyze_ensembles.py` and `scripts/print_analysis.py` to reproduce the 13 official ATLAS metrics.

Usage:
    # Step A: Checkpoint-only structural & SE(3) verification (no ATLAS test files needed, <10s):
    python3 benchmarks/atlas300k/eval_v40_checkpoint.py \
        --ckpt checkpoints/ckpt_dpsa_v40_atlas_large_49m.pt \
        --verify-only

    # Step B: Full Level-2 reproduction across all 82 unseen ATLAS test proteins:
    python3 benchmarks/atlas300k/eval_v40_checkpoint.py \
        --ckpt checkpoints/ckpt_dpsa_v40_atlas_large_49m.pt \
        --atlas-test-npz ./data/atlas_test_npz \
        --esm-cache ./data/atlas_esm2_cache \
        --ref-pdb-dir ./data/atlas_test_ref_pdbs \
        --pdb-out-dir ./outputs/dpsa_v40_pdbs \
        --alphaflow-repo ./external/alphaflow \
        --atlas-raw-dir ./data/atlas_test_raw
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(THIS_DIR))
for _p in (REPO_ROOT, THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dpsa.bio import AllAtomKinematics, rodrigues_exp, wrap_angle
from train_v40_dpsa_atlas_large import (
    K_ANM,
    KIN_TIMES_NS,
    DPSAAtlasSE3AllAtomFlowLarge,
    GraphDPSAAtlasSemigroupLarge,
    attach_stage1_outputs,
    fast_peptide_rama_polish,
    load_atlas_proteins,
    verify_se3_equivariance,
    write_atlas_pdb_charmm,
)

EXPECTED_CKPT_SHA256 = "d2936781cad75d183c53546090442302616e82fac78c2c5c1298750473ab5f66"
PINNED_ALPHAFLOW_COMMIT = "0408d7c89dac444a43a9089d7427ce470b0a5e67"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Level-2 Independent Reproduction for DPSA v4.0 (49.22M) on ATLAS-82.")
    ap.add_argument("--ckpt", required=True, help="Path to ckpt_dpsa_v40_atlas_large_49m.pt")
    ap.add_argument("--skip-sha256", action="store_true", help="Skip SHA256 verification (for custom retrained ckpts)")
    ap.add_argument("--verify-only", action="store_true", help="Only verify SHA256, param counts, and fp64 SE(3) equivariance")
    ap.add_argument("--atlas-test-npz", default="./data/atlas_test_npz")
    ap.add_argument("--split-csv", default=os.path.join(REPO_ROOT, "benchmarks", "splits", "atlas_test_82.csv"))
    ap.add_argument("--esm-cache", default="./data/atlas_esm2_cache")
    ap.add_argument("--ref-pdb-dir", default="./data/atlas_test_ref_pdbs")
    ap.add_argument("--pdb-out-dir", default="./outputs/dpsa_v40_pdbs")
    ap.add_argument("--out-json", default="./outputs/dpsa_v40_level2_repro.json")
    ap.add_argument("--n-samples", type=int, default=250)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard", default="0/1", help="Optional shard idx/total for multi-GPU generation")
    ap.add_argument("--alphaflow-repo", default=None, help="Optional path to cloned bjing2016/alphaflow repo")
    ap.add_argument("--atlas-raw-dir", default=None, help="Path to raw unpacked ATLAS test dir (required with --alphaflow-repo)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 1. SHA256 verification
    digest = sha256_file(args.ckpt)
    print(f"[1/5] Checkpoint SHA256: {digest}", flush=True)
    if not args.skip_sha256:
        assert digest == EXPECTED_CKPT_SHA256, f"SHA256 mismatch! Expected {EXPECTED_CKPT_SHA256}, got {digest}"
        print("      PASS: Matches published v4.0.0 release SHA256.", flush=True)

    # 2. Load checkpoint & verify exact parameter counts
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    centers_1d = torch.as_tensor(ck["centers_1d"], dtype=torch.float32)
    sigma_1d = float(ck["sigma_1d"])
    s1 = GraphDPSAAtlasSemigroupLarge(
        centers_1d=centers_1d, sigma_1d=sigma_1d,
        phys_dim=40, esm_dim=640, dim=384, edge_dim=64, depth=9, n_heads=8, m_loc=16, k_anm=K_ANM, k_gnn_modes=24, bridge_dim=96,
    ).to(device).eval()
    s2 = DPSAAtlasSE3AllAtomFlowLarge(cond_dim=160, dim=384, depth=10, n_heads=8, n_pts=4).to(device).eval()
    kin = AllAtomKinematics().to(device).eval()
    s1.load_state_dict(ck["s1"], strict=True)
    s2.load_state_dict(ck["s2"], strict=True)
    kin.load_state_dict(ck["kin"], strict=True)

    p_s1 = sum(p.numel() for p in s1.parameters())
    p_s2 = sum(p.numel() for p in s2.parameters())
    assert p_s1 == 23619544 and p_s2 == 25601194, f"Unexpected parameter count: {p_s1} + {p_s2}"
    print(f"[2/5] Architecture loaded: Stage1={p_s1:,} + Stage2={p_s2:,} = {p_s1 + p_s2:,} trainable (+148,897,421 frozen ESM-2 150M).", flush=True)

    # 3. Strict fp64 SE(3) equivariance verification
    eq = verify_se3_equivariance(s1, s2, device)
    assert eq["s1_inv"] < 1e-9 and eq["s2_vt_eq"] < 1e-9 and eq["s2_vw_inv"] < 1e-9 and eq["s2_chi_inv"] < 1e-9
    print(f"[3/5] Strict fp64 SE(3) Equivariance PASS: {eq}", flush=True)

    if args.verify_only:
        print("Verify-only mode complete. All checkpoint integrity & SE(3) assertions passed.")
        return 0

    # 4. Load 82 unseen ATLAS test proteins & evaluate 0->100ns kinetics + generate 250 conformers/protein
    os.makedirs(args.pdb_out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    atlas_te = load_atlas_proteins(args.atlas_test_npz, args.split_csv, args.esm_cache, device, max_len=850, is_main=True)
    attach_stage1_outputs(s1, atlas_te, device)
    w_1d_A = torch.expm1(centers_1d).numpy()

    kin_eval = {"times_ns": KIN_TIMES_NS[1:].tolist(), "per_time_mae_A": [], "per_time_spearman": [], "per_time_pearson": []}
    for ti in range(1, len(KIN_TIMES_NS)):
        maes, rhos, prs = [], [], []
        for it in atlas_te:
            pr_d = (it["s1_p_traj"][ti].astype(np.float32) * w_1d_A[None, :]).sum(-1)
            gt_d = it["kin_disp_mean"][ti]
            maes.append(float(np.mean(np.abs(pr_d - gt_d))))
            rhos.append(float(spearmanr(pr_d, gt_d)[0]))
            prs.append(float(pearsonr(pr_d, gt_d)[0]))
        kin_eval["per_time_mae_A"].append(round(float(np.mean(maes)), 4))
        kin_eval["per_time_spearman"].append(round(float(np.mean(rhos)), 4))
        kin_eval["per_time_pearson"].append(round(float(np.mean(prs)), 4))
    print(f"[4/5] 82-Protein 0->100ns Kinetics: MAE={kin_eval['per_time_mae_A'][0]}->{kin_eval['per_time_mae_A'][-1]}A | r={kin_eval['per_time_pearson'][-1]:.4f}", flush=True)

    sh_idx, sh_tot = [int(x) for x in args.shard.split("/")]
    my_te = [it for i, it in enumerate(atlas_te) if (i % sh_tot) == sh_idx]
    dt = 1.0 / 16.0
    if device.type == "cuda":
        torch.cuda.synchronize()
    tg0 = time.perf_counter()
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
        inv_t = 380.0 / 300.0 - 1.0
        c_env = torch.tensor([inv_t, inv_t * inv_t, 1.0], device=device, dtype=torch.float32)

        chunk = 32 if L <= 250 else (16 if L <= 450 else 8)
        a14_all = []
        for s_i in range(0, args.n_samples, chunk):
            Bc = min(chunk, args.n_samples - s_i)
            with torch.no_grad():
                t_cur = GraphDPSAAtlasSemigroupLarge.sample_prior_ca(mu_ca, B_modes, loc_std, R0, Bc)
                R_cur = torch.matmul(R0.unsqueeze(0).expand(Bc, L, 3, 3), rodrigues_exp(torch.randn(Bc, L, 3, device=device) * 0.25))
                c_cur = wrap_angle(chi0.unsqueeze(0).expand(Bc, L, 4) + torch.randn(Bc, L, 4, device=device) * 1.1)
                for k in range(16):
                    sv = torch.full((Bc,), (k + 0.5) * dt, device=device)
                    with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        vt, vw, vc = s2(R_cur, t_cur, c_cur, R0, t0, chi0, mu_ca, cond_s2, c_env, nbr_idx, sv)
                    t_cur = t_cur + dt * 5.0 * vt.float()
                    R_cur = torch.matmul(R_cur, rodrigues_exp(dt * vw.float()))
                    c_cur = wrap_angle(c_cur + dt * vc.float())
            a14_all.append(fast_peptide_rama_polish(R_cur, t_cur, c_cur, aa_idx, kin, n_steps=20).cpu().numpy())
        a14_np = np.concatenate(a14_all, axis=0)
        ref_pdb = os.path.join(args.ref_pdb_dir, f"{nm}.pdb")
        write_atlas_pdb_charmm(os.path.join(args.pdb_out_dir, f"{nm}.pdb"), a14_np, it["aa_idx"], ref_pdb)
        if gi % 10 == 0 or gi == len(my_te):
            print(f"  [shard {sh_idx}/{sh_tot}] {gi}/{len(my_te)} proteins generated ({time.perf_counter() - tg0:.1f}s)", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    gen_s = time.perf_counter() - tg0
    summary = {
        "ckpt_sha256": digest,
        "trainable_params": p_s1 + p_s2,
        "frozen_esm2_params": 148897421,
        "se3_equivariance_fp64": eq,
        "n_test_proteins": len(my_te),
        "n_samples_per_protein": args.n_samples,
        "gen_elapsed_s": round(gen_s, 2),
        "sec_per_protein": round(gen_s / max(len(my_te), 1), 2),
        "kinetics_0_to_100ns": kin_eval,
        "pinned_alphaflow_commit": PINNED_ALPHAFLOW_COMMIT,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[5/5] Generated {len(my_te)} ensembles in {gen_s:.1f}s ({gen_s/max(len(my_te),1):.2f}s/prot). Saved {args.out_json}", flush=True)

    # Optional: directly invoke unmodified bjing2016/alphaflow analysis
    if args.alphaflow_repo and args.atlas_raw_dir and sh_tot == 1:
        commit = subprocess.check_output(["git", "-C", args.alphaflow_repo, "rev-parse", "HEAD"], text=True).strip()
        print(f"[AlphaFlow Eval] Upstream commit: {commit} (pinned: {PINNED_ALPHAFLOW_COMMIT})", flush=True)
        out_pkl = os.path.join(os.path.dirname(os.path.abspath(args.out_json)), "alphaflow_analysis.pkl")
        subprocess.check_call([
            sys.executable, os.path.join(args.alphaflow_repo, "scripts", "analyze_ensembles.py"),
            "--atlas_dir", args.atlas_raw_dir,
            "--pdbdir", args.pdb_out_dir,
            "--out", out_pkl,
        ])
        subprocess.check_call([
            sys.executable, os.path.join(args.alphaflow_repo, "scripts", "print_analysis.py"),
            out_pkl,
        ])
    return 0


if __name__ == "__main__":
    sys.exit(main())

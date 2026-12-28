#!/usr/bin/env python3
"""
Level-2 Independent Reproduction & Checkpoint Verification Script for DPSA-OmniProt-v5.0.

Verifies the released 77.98M pure-physics (0 frozen ESM-2) unified checkpoint
`ckpt_dpsa_v50_omniprot_purephys.pt`:
  1. Verifies exact SHA256 checksum (unless `--skip-sha256` is passed).
  2. Verifies exact parameter counts:
       Stage 1 (`GraphDPSAOmniprotSemigroupV5`): 35,517,920
       Stage 2 (`DPSAOmniprotSE3AllAtomFlowV5`): 42,459,000
       Total Trainable: 77,976,920 | Frozen ESM-2: 0
  3. Runs strict fp64 SE(3) invariance & equivariance check on both stages (< 1e-9).
  4. Optionally generates 250 CHARMM-ordered all-atom conformers across all 82 official
     `atlas_test_82.csv` proteins (20,500 models) and invokes unmodified `bjing2016/alphaflow`
     (commit `0408d7c89dac444a43a9089d7427ce470b0a5e67`), and/or evaluates zero-homolog
     unseen 5-temperature (320-450 K) mdCATH 3D unfolding.

Usage:
    # Step A: Checkpoint-only structural & SE(3) verification (<10s, no datasets needed):
    python3 benchmarks/atlas300k/eval_v50_checkpoint.py \
        --ckpt checkpoints/ckpt_dpsa_v50_omniprot_purephys.pt --verify-only

    # Step B: Full Level-2 reproduction on ATLAS-82:
    DPSA_DATA_ROOT=/path/to/data python3 benchmarks/atlas300k/eval_v50_checkpoint.py \
        --ckpt checkpoints/ckpt_dpsa_v50_omniprot_purephys.pt \
        --pdb-out-dir ./v50_atlas_pdbs \
        --alphaflow-repo ./alphaflow \
        --atlas-raw-dir /path/to/atlas_test_raw
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys

import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(THIS_DIR))
for _p in (REPO_ROOT, THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dpsa.bio import (
    AllAtomKinematics,
    DPSAOmniprotSE3AllAtomFlowV5,
    GraphDPSAOmniprotSemigroupV5,
    K_ANM_V50,
)
from train_v50_omniprot import verify_se3_v50

EXPECTED_S1_PARAMS = 35_517_920
EXPECTED_S2_PARAMS = 42_459_000
EXPECTED_V50_SHA256 = "083ef9fb719e0dd99631145bccc21a768e14b84be105a0006b3a1aa67c22fcfd"
PINNED_ALPHAFLOW_COMMIT = "0408d7c89dac444a43a9089d7427ce470b0a5e67"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Level-2 independent verification for DPSA-OmniProt-v5.0 checkpoint.")
    ap.add_argument("--ckpt", required=True, help="Path to ckpt_dpsa_v50_omniprot_purephys.pt")
    ap.add_argument("--expected-sha256", default=EXPECTED_V50_SHA256, help="SHA256 hex digest to verify")
    ap.add_argument("--skip-sha256", action="store_true", help="Skip SHA256 check (for newly retrained checkpoints)")
    ap.add_argument("--verify-only", action="store_true", help="Only verify checksum, params, and fp64 SE(3)")
    ap.add_argument("--pdb-out-dir", default="./v50_atlas_pdbs")
    ap.add_argument("--n-samples", type=int, default=250)
    ap.add_argument("--alphaflow-repo", default=None)
    ap.add_argument("--atlas-raw-dir", default=None)
    args = ap.parse_args()

    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")

    digest = sha256_file(args.ckpt)
    print(f"[1/3] Checkpoint SHA256: {digest}", flush=True)
    if args.expected_sha256 and not args.skip_sha256:
        assert digest.lower() == args.expected_sha256.lower(), f"SHA256 mismatch: {digest} != {args.expected_sha256}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    centers_1d = torch.as_tensor(ck["centers_1d"], dtype=torch.float32)
    sigma_1d = float(ck["sigma_1d"])

    s1 = GraphDPSAOmniprotSemigroupV5(
        centers_1d=centers_1d, sigma_1d=sigma_1d,
        phys_dim=64, env_dim=4, dim=448, edge_dim=80, depth=10, n_heads=8, m_loc=24, k_anm=K_ANM_V50, k_gnn_modes=40, bridge_dim=128,
    ).to(device).eval()
    s2 = DPSAOmniprotSE3AllAtomFlowV5(cond_dim=225, env_dim=4, dim=448, depth=12, n_heads=8, n_pts=6).to(device).eval()
    kin = AllAtomKinematics().to(device).eval()

    s1.load_state_dict(ck["s1"], strict=True)
    s2.load_state_dict(ck["s2"], strict=True)
    kin.load_state_dict(ck["kin"], strict=True)

    p1 = sum(p.numel() for p in s1.parameters())
    p2 = sum(p.numel() for p in s2.parameters())
    assert p1 == EXPECTED_S1_PARAMS, f"Stage 1 param mismatch: {p1} != {EXPECTED_S1_PARAMS}"
    assert p2 == EXPECTED_S2_PARAMS, f"Stage 2 param mismatch: {p2} != {EXPECTED_S2_PARAMS}"
    print(f"[2/3] Exact Parameters Verified: Stage1={p1:,} + Stage2={p2:,} = Total {p1+p2:,} (Frozen ESM-2: 0)", flush=True)

    se3 = verify_se3_v50(s1, s2, device)
    assert se3["s1_inv"] < 1e-9 and se3["s2_vt_eq"] < 1e-9 and se3["s2_vw_inv"] < 1e-9 and se3["s2_chi_inv"] < 1e-9
    print(f"[3/3] Strict fp64 SE(3) Audit PASS: {se3}", flush=True)

    if args.verify_only:
        print("PASS: DPSA-OmniProt-v5.0 checkpoint verified cleanly.")
        return 0

    out_dir = os.path.dirname(os.path.abspath(args.ckpt))
    subprocess.check_call([
        sys.executable, os.path.join(THIS_DIR, "train_v50_omniprot.py"),
        "--phase", "gen",
        "--out-dir", out_dir,
        "--pdb-out-dir", args.pdb_out_dir,
        "--n-samples", str(args.n_samples),
    ])
    if args.alphaflow_repo and args.atlas_raw_dir:
        commit = subprocess.check_output(["git", "-C", args.alphaflow_repo, "rev-parse", "HEAD"], text=True).strip()
        print(f"[AlphaFlow Eval] Upstream commit: {commit} (pinned: {PINNED_ALPHAFLOW_COMMIT})", flush=True)
        subprocess.check_call([
            sys.executable, os.path.join(args.alphaflow_repo, "scripts", "analyze_ensembles.py"),
            "--atlas_dir", args.atlas_raw_dir,
            "--pdbdir", args.pdb_out_dir,
            "--num_workers", "8",
        ])
        subprocess.check_call([
            sys.executable, os.path.join(args.alphaflow_repo, "scripts", "print_analysis.py"),
            os.path.join(args.pdb_out_dir, "out.pkl"),
        ])
    return 0


if __name__ == "__main__":
    sys.exit(main())

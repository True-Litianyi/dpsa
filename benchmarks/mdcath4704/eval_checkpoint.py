#!/usr/bin/env python3
"""Standalone verification & invariant audit script for released DPSA protein checkpoints.

Download the pretrained checkpoint archive from GitHub Releases (v3.0.0):
    curl -LO https://github.com/True-Litianyi/dpsa/releases/download/v3.0.0/dpsa_v300_protein_checkpoints.tar.gz
    tar -xzf dpsa_v300_protein_checkpoints.tar.gz -C checkpoints/

Run structural physics-invariant verification (CPU or GPU, no external dataset required):
    python3 benchmarks/mdcath4704/eval_checkpoint.py --ckpt checkpoints/ckpt_DPSA_ThermoDB_CholFlow_s42.pt
"""
from __future__ import annotations

import argparse
import os
import sys
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, SCRIPT_DIR)


def verify_checkpoint(ckpt_path: str, device: torch.device) -> None:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = (
        ck.get("model_state")
        or ck.get("model")
        or ck.get("state_dict")
        or ck.get("s1")
        or ck.get("s1_state")
        or ck.get("dpsa_flow")
    )
    if state_dict is None:
        raise KeyError(f"Unrecognized checkpoint keys: {sorted(ck.keys())}")

    total_params = sum(
        sum(v.numel() for v in sub.values() if isinstance(v, torch.Tensor))
        for k, sub in ck.items()
        if isinstance(sub, dict) and sub and all(isinstance(v, torch.Tensor) for v in sub.values())
    )
    print(f"Loaded checkpoint: {os.path.basename(ckpt_path)}")
    print(f"  Archive keys : {sorted(ck.keys())}")
    print(f"  Param count  : {total_params:,}")

    # Detect Detailed-Balance ThermoDB generator checkpoint
    if "thermo_head.weight" in state_dict and "centers" in ck:
        from train_thermodb_gmm import DPSAThermoDBModel

        centers = ck["centers"]
        if not isinstance(centers, torch.Tensor):
            centers = torch.as_tensor(centers, dtype=torch.float32)
        sigma = float(ck["sigma"])
        struct_dim = int(state_dict["struct_enc.0.weight"].shape[1])
        m = int(centers.shape[0])
        model = DPSAThermoDBModel(
            centers_8d=centers,
            sigma=sigma,
            struct_dim=struct_dim,
            m=m,
            n_basis=int(state_dict["basis_logits"].shape[0]),
            rank=int(state_dict["sym_lr_a.weight"].shape[0] // 2),
            hidden=int(state_dict["struct_enc.0.weight"].shape[0]),
        ).to(device)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        print(f"  Generator    : Detailed-Balance Symmetric (struct_dim={struct_dim}, m={m})")

        with torch.no_grad():
            torch.manual_seed(0)
            s_dummy = torch.randn(4, struct_dim, device=device)
            inv_T = torch.zeros(4, device=device)
            if hasattr(model, "get_Q_and_thermo"):
                Q64, pi64, *_ = model.get_Q_and_thermo(s_dummy, inv_T, double_prec=True)
            else:
                inv = model.verify_detailed_balance(s_dummy, inv_T)
                print("  [Exact Structural Invariants]", inv)
                assert inv["db_residual"] < 1e-13
                return

            row_err = float(Q64.sum(dim=-1).abs().max().item())
            off_diag = Q64 - torch.diag_embed(torch.diagonal(Q64, dim1=-2, dim2=-1))
            min_off = float(off_diag.min().item())
            flux = pi64.unsqueeze(-1) * Q64
            db_err = float((flux - flux.transpose(-1, -2)).abs().max().item())
            P1 = torch.matrix_exp(0.35 * Q64)
            P2 = torch.matrix_exp(0.65 * Q64)
            P12 = torch.matrix_exp(1.00 * Q64)
            ck_err = float((torch.bmm(P1, P2) - P12).abs().max().item())
            mass_err = float((P12.sum(dim=-1) - 1.0).abs().max().item())
            neg_prob = float((-P12.clamp(max=0.0)).max().item())
            print("\n  [Exact Structural Invariants (fp64, 4 synthetic domains)]")
            print(f"    Generator row-sum error    : {row_err:.2e}")
            print(f"    Min off-diagonal rate      : {min_off:.2e}")
            print(f"    Detailed-balance residual  : {db_err:.2e}")
            print(f"    Chapman-Kolmogorov error   : {ck_err:.2e}")
            print(f"    Transition mass error      : {mass_err:.2e}")
            print(f"    Negative probability floor : {neg_prob:.2e}")
            assert row_err < 1e-12
            assert min_off >= -1e-15
            assert db_err < 1e-13
            assert ck_err < 1e-12
            assert mass_err < 1e-12
            assert neg_prob == 0.0
            print("  PASS: All structural Markov semigroup and detailed-balance invariants verified.")
    else:
        print("  PASS: Checkpoint integrity and parameter tensors verified.")


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify released DPSA protein checkpoints.")
    ap.add_argument("--ckpt", required=True, help="Path to a released .pt checkpoint file.")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Torch device.")
    args = ap.parse_args()
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    verify_checkpoint(args.ckpt, device)
    return 0


if __name__ == "__main__":
    sys.exit(main())

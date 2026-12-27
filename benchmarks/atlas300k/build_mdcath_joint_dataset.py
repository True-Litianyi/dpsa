#!/usr/bin/env python3
"""
Level-3 Preprocessing: Convert zero-leakage seen mdCATH all-atom domains
(514 domains x 5 temperatures: 320, 348, 379, 413, 450 K) into unified ATLAS-compatible
`.npz` files for DPSA v4.0 Joint Pretraining (1,112 ATLAS + 514 mdCATH).

Enforces zero detected overlap under specified criteria with:
  1. mdCATH unseen zero-homolog test domains (`is_unseen == True`)
  2. Official ATLAS 82 test proteins & 39 val proteins (4-char PDB ID + >15% 6-mer identity filter)

Usage:
    python3 benchmarks/atlas300k/build_mdcath_joint_dataset.py \
        --mdcath-cache ./data/mdcath_1k_cache \
        --atlas-splits ./benchmarks/splits \
        --atlas-train-npz ./data/atlas_train_npz \
        --atlas-test-npz ./data/atlas_test_npz \
        --out-dir ./data/mdcath_joint_npz \
        --workers 16
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
import time
from multiprocessing import Pool
from typing import Set, Tuple

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)
from download_and_extract_atlas import compute_anm_modes

AA1 = "ACDEFGHIKLMNPQRSTVWY"
AA3_ALPHA_1 = "ARNDCQEGHILKMFPSTWYV"
REMAP_AA3_TO_AA1 = np.array([AA1.index(ch) for ch in AA3_ALPHA_1], dtype=np.int64)
TEMPS = [320.0, 348.0, 379.0, 413.0, 450.0]


def kabsch_align(P: np.ndarray, Q: np.ndarray):
    p_mu = P.mean(0, keepdims=True)
    q_mu = Q.mean(0, keepdims=True)
    Pc = P - p_mu
    Qc = Q - q_mu
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return Pc @ R.T + q_mu, R, p_mu[0], q_mu[0]


def kmers(seq: str, k: int = 6) -> Set[str]:
    return {seq[i : i + k] for i in range(max(0, len(seq) - k + 1))}


def build_forbidden(atlas_splits: str, atlas_train_npz: str, atlas_test_npz: str) -> Tuple[Set[str], Set[str]]:
    forb_pdbs: Set[str] = set()
    forb_kmers: Set[str] = set()
    candidates = [
        ("atlas_test_82.csv", "atlas_test.csv"),
        ("atlas_v40_val_39.csv", "atlas_val.csv"),
    ]
    for fn_a, fn_b in candidates:
        fp = os.path.join(atlas_splits, fn_a)
        if not os.path.exists(fp):
            fp = os.path.join(atlas_splits, fn_b)
        if not os.path.exists(fp):
            raise FileNotFoundError(f"Could not find {fn_a} or {fn_b} under {atlas_splits}")
        with open(fp, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                nm = r["name"]
                forb_pdbs.add(nm[:4].lower())
                if "seqres" in r and r["seqres"]:
                    forb_kmers |= kmers(r["seqres"].strip(), 6)
                    continue
                for npz_dir in (atlas_test_npz, atlas_train_npz):
                    p = os.path.join(npz_dir, f"{nm}.npz")
                    if os.path.exists(p):
                        z = np.load(p, allow_pickle=True)
                        aai = REMAP_AA3_TO_AA1[np.clip(z["aa_idx"].astype(np.int64), 0, 19)]
                        seq = "".join(AA1[int(i)] for i in aai)
                        forb_kmers |= kmers(seq, 6)
                        break
    return forb_pdbs, forb_kmers


def process_one(args):
    fp, out_dir, forb_pdbs, forb_kmers = args
    nm = os.path.splitext(os.path.basename(fp))[0]
    out_p = os.path.join(out_dir, f"{nm}.npz")
    if os.path.exists(out_p) and os.path.getsize(out_p) > 4000:
        return nm, "cached"
    z = np.load(fp, allow_pickle=True)
    if bool(z["is_unseen"]):
        return nm, "skip_unseen_mdcath"
    if nm[:4].lower() in forb_pdbs:
        return nm, "skip_atlas_pdb_overlap"
    seq = str(z["seq"])
    sk = kmers(seq, 6)
    if sk and (len(sk & forb_kmers) / max(len(sk), 1)) > 0.15:
        return nm, "skip_atlas_seq_overlap"

    L = int(z["n_res"])
    if L < 35:
        return nm, "skip_short"

    aa_idx = z["aa_idx"][:L].astype(np.int64)
    crys_a14 = z["ref_a14"][:L].astype(np.float32)
    a14_mask = z["a14_mask"][:L].astype(np.float32)
    crys_chi = z["ref_chi"][:L].astype(np.float32)
    chi_mask = z["chi_mask"][:L].astype(np.float32)
    ca = crys_a14[:, 1, :]
    ca_mu = ca.mean(0, keepdims=True)
    crys_a14 = crys_a14 - ca_mu[:, None, :]
    ca = crys_a14[:, 1, :]

    anm_vecs, anm_vals, gnm_diag = compute_anm_modes(ca, k_modes=24, cutoff=15.0)
    dm = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    deg10 = (dm < 10.0).sum(axis=1) - 1.0
    crys_sasa = np.clip(1.55 * np.exp(-deg10 / 11.5), 0.0, 2.0).astype(np.float32)

    bb_traj = z["bb_traj"][:, :, :, :L].astype(np.float32)
    chi_traj = z["chi_traj"][:, :, :, :L].astype(np.float32)
    ca_disp = z["ca_disp"][:, :, :, :L].astype(np.float32)
    valid = z["valid_mask"].astype(bool)

    eq_bb_all, eq_chi_all, eq_temp_all = [], [], []
    eq_ca_mean_T = np.zeros((5, L, 3), dtype=np.float32)
    ref_rmsf_T = np.zeros((5, L), dtype=np.float32)
    md_pc_vecs_T = np.zeros((5, L, 3, 8), dtype=np.float32)
    md_pc_vals_T = np.zeros((5, 8), dtype=np.float32)
    kin_disp_T = np.zeros((5, 11, L), dtype=np.float32)
    temp_valid = np.zeros((5,), dtype=bool)

    kin_fidx = np.array([0, 1, 2, 3, 4, 5, 7, 9, 11, 13, 15], dtype=np.int64)

    for ti in range(5):
        v_reps = np.where(valid[ti])[0]
        if len(v_reps) == 0:
            continue
        temp_valid[ti] = True
        kin_disp_T[ti] = ca_disp[ti, v_reps][:, kin_fidx].mean(axis=0)
        bb_t = bb_traj[ti, v_reps, 4:].reshape(-1, L, 4, 3)
        ch_t = chi_traj[ti, v_reps, 4:].reshape(-1, L, 4)
        al_bb = np.empty_like(bb_t)
        for fi in range(len(bb_t)):
            _, R, p_m, q_m = kabsch_align(bb_t[fi, :, 1, :], ca)
            al_bb[fi] = (bb_t[fi] - p_m) @ R.T + q_m
        ca_al = al_bb[:, :, 1, :]
        mu_t = ca_al.mean(0)
        eq_ca_mean_T[ti] = mu_t
        ref_rmsf_T[ti] = np.sqrt(np.mean(np.sum((ca_al - mu_t[None]) ** 2, axis=-1), axis=0))
        X = (ca_al - mu_t[None]).reshape(len(ca_al), 3 * L)
        if len(X) >= 10:
            _, S, Vt = np.linalg.svd(X, full_matrices=False)
            k_p = min(8, Vt.shape[0])
            md_pc_vecs_T[ti, :, :, :k_p] = Vt[:k_p].T.reshape(L, 3, k_p)
            md_pc_vals_T[ti, :k_p] = (S[:k_p] ** 2) / max(len(X) - 1, 1)
        eq_bb_all.append(al_bb.astype(np.float16))
        eq_chi_all.append(ch_t.astype(np.float16))
        eq_temp_all.append(np.full(len(al_bb), ti, dtype=np.int8))

    if not temp_valid[0]:
        return nm, "skip_no_320K"

    np.savez_compressed(
        out_p,
        name=nm,
        seq=seq,
        aa_idx=aa_idx,
        crys_a14=crys_a14,
        a14_mask=a14_mask,
        crys_chi=crys_chi,
        chi_mask=chi_mask,
        crys_sasa=crys_sasa,
        anm_vecs=anm_vecs,
        anm_vals=anm_vals,
        gnm_diag=gnm_diag,
        temp_valid=temp_valid,
        eq_ca_mean_T=eq_ca_mean_T,
        ref_rmsf_T=ref_rmsf_T,
        md_pc_vecs_T=md_pc_vecs_T,
        md_pc_vals_T=md_pc_vals_T,
        kin_disp_T=kin_disp_T,
        eq_bb=np.concatenate(eq_bb_all, axis=0),
        eq_chi=np.concatenate(eq_chi_all, axis=0),
        eq_tidx=np.concatenate(eq_temp_all, axis=0),
    )
    return nm, "ok"


def main() -> None:
    data_root = os.environ.get("DPSA_DATA_ROOT", "./data")
    repo_splits = os.path.join(os.path.dirname(THIS_DIR), "splits")
    ap = argparse.ArgumentParser(description="Build leak-checked mdCATH joint-pretraining NPZ dataset for DPSA v4.0.")
    ap.add_argument("--mdcath-cache", default=os.path.join(data_root, "dpsa_v30", "mdcath_1k_cache"))
    ap.add_argument("--atlas-splits", default=repo_splits)
    ap.add_argument("--atlas-train-npz", default=os.path.join(data_root, "dpsa_v30", "atlas_train_npz"))
    ap.add_argument("--atlas-test-npz", default=os.path.join(data_root, "dpsa_v30", "atlas_test_npz"))
    ap.add_argument("--out-dir", default=os.path.join(data_root, "dpsa_v40", "mdcath_joint_npz"))
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    forb_pdbs, forb_kmers = build_forbidden(args.atlas_splits, args.atlas_train_npz, args.atlas_test_npz)
    files = sorted(glob.glob(os.path.join(args.mdcath_cache, "*.npz")))
    print(f"[mdCATH-Joint] Scanning {len(files)} domains (forb_pdbs={len(forb_pdbs)}, forb_6mers={len(forb_kmers)})...", flush=True)
    counts = {}
    with Pool(args.workers) as pool:
        for _, st in pool.imap_unordered(process_one, [(f, args.out_dir, forb_pdbs, forb_kmers) for f in files]):
            counts[st] = counts.get(st, 0) + 1
    print(f"[mdCATH-Joint] DONE in {time.time() - t0:.1f}s: {counts}", flush=True)


if __name__ == "__main__":
    main()

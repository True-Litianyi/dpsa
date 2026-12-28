#!/usr/bin/env python3
"""
Level-3 Preprocessing: Download Official ATLAS 300 K MD Archives & Extract DPSA Training/Test `.npz` Files.

Supports three reproducible modes:
  1. `--mode download`   : Download `<name>_analysis.zip` directly from the official ATLAS MD Database
                           for every protein listed in a split CSV (e.g., `benchmarks/splits/atlas_v40_train_1112.csv`,
                           `atlas_v40_val_39.csv`, or `atlas_test_82.csv`).
  2. `--mode train_zips` : Convert downloaded `<name>_analysis.zip` archives into compact `.npz` files
                           containing crystal atom14 coordinates, sidechain chi1..chi4, crystal SASA,
                           11-frame 0..100 ns kinetic displacements across R1/R2/R3, 90 equilibrium conformers,
                           exact RMSF, aqueous mean CA position, top-24 crystal ANM modes, GNM inverse-Laplacian
                           diagonal, and top-8 real MD PCA modes.
  3. `--mode test_raw`   : Convert unpacked `<name>/` directories (each with `<name>.pdb` + `R1..R3.xtc`) into `.npz`.

Requirements:
    numpy, scipy, mdtraj>=1.10

Usage:
    # Step 1: Download official ATLAS archives
    python3 benchmarks/atlas300k/download_and_extract_atlas.py \
        --mode download \
        --split-csv benchmarks/splits/atlas_test_82.csv \
        --raw-dir ./data/atlas_test_zips

    # Step 2: Extract DPSA .npz files
    python3 benchmarks/atlas300k/download_and_extract_atlas.py \
        --mode train_zips \
        --raw-dir ./data/atlas_test_zips \
        --out-dir ./data/atlas_test_npz \
        --workers 12
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import shutil
import tempfile
import time
import urllib.request
import zipfile
from multiprocessing import Pool
from typing import Tuple

import numpy as np

ATLAS_BASE_URL = "https://www.dsimb.inserm.fr/ATLAS/database/ATLAS"

AA3_TO_IDX = {
    "ALA": 0, "ARG": 1, "ASN": 2, "ASP": 3, "CYS": 4,
    "GLN": 5, "GLU": 6, "GLY": 7, "HIS": 8, "ILE": 9,
    "LEU": 10, "LYS": 11, "MET": 12, "PHE": 13, "PRO": 14,
    "SER": 15, "THR": 16, "TRP": 17, "TYR": 18, "VAL": 19,
    "HSD": 8, "HSE": 8, "HSP": 8, "HID": 8, "HIE": 8, "HIP": 8,
    "CYX": 4, "ASH": 3, "GLH": 6, "MSE": 12,
}

ATOM14_NAMES = {
    0: ["N", "CA", "C", "O", "CB"],
    1: ["N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"],
    2: ["N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"],
    3: ["N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"],
    4: ["N", "CA", "C", "O", "CB", "SG"],
    5: ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"],
    6: ["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"],
    7: ["N", "CA", "C", "O"],
    8: ["N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"],
    9: ["N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"],
    10: ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"],
    11: ["N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"],
    12: ["N", "CA", "C", "O", "CB", "CG", "SD", "CE"],
    13: ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"],
    14: ["N", "CA", "C", "O", "CB", "CG", "CD"],
    15: ["N", "CA", "C", "O", "CB", "OG"],
    16: ["N", "CA", "C", "O", "CB", "OG1", "CG2"],
    17: ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"],
    18: ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"],
    19: ["N", "CA", "C", "O", "CB", "CG1", "CG2"],
}

CHI_ATOMS = {
    1: [(0, 1, 4, 5), (1, 4, 5, 6), (4, 5, 6, 7), (5, 6, 7, 8)],
    2: [(0, 1, 4, 5), (1, 4, 5, 6)],
    3: [(0, 1, 4, 5), (1, 4, 5, 6)],
    4: [(0, 1, 4, 5)],
    5: [(0, 1, 4, 5), (1, 4, 5, 6), (4, 5, 6, 7)],
    6: [(0, 1, 4, 5), (1, 4, 5, 6), (4, 5, 6, 7)],
    8: [(0, 1, 4, 5), (1, 4, 5, 6)],
    9: [(0, 1, 4, 5), (1, 4, 5, 7)],
    10: [(0, 1, 4, 5), (1, 4, 5, 6)],
    11: [(0, 1, 4, 5), (1, 4, 5, 6), (4, 5, 6, 7), (5, 6, 7, 8)],
    12: [(0, 1, 4, 5), (1, 4, 5, 6), (4, 5, 6, 7)],
    13: [(0, 1, 4, 5), (1, 4, 5, 6)],
    14: [(0, 1, 4, 5), (1, 4, 5, 6)],
    15: [(0, 1, 4, 5)],
    16: [(0, 1, 4, 5)],
    17: [(0, 1, 4, 5), (1, 4, 5, 6)],
    18: [(0, 1, 4, 5), (1, 4, 5, 6)],
    19: [(0, 1, 4, 5)],
}

KIN_FRAME_IDX = [0, 50, 100, 200, 300, 400, 500, 600, 700, 800, 1000]
K_ANM = 24


def compute_dihedrals_batch(coords: np.ndarray, aa_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    T, L, _, _ = coords.shape
    chi = np.zeros((T, L, 4), dtype=np.float32)
    cmask = np.zeros((L, 4), dtype=np.float32)
    for r in range(L):
        quads = CHI_ATOMS.get(int(aa_idx[r]), [])
        for k, (i0, i1, i2, i3) in enumerate(quads):
            p0, p1, p2, p3 = coords[:, r, i0], coords[:, r, i1], coords[:, r, i2], coords[:, r, i3]
            b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
            b1u = b1 / np.maximum(np.linalg.norm(b1, axis=-1, keepdims=True), 1e-8)
            v = b0 - np.sum(b0 * b1u, axis=-1, keepdims=True) * b1u
            w = b2 - np.sum(b2 * b1u, axis=-1, keepdims=True) * b1u
            x = np.sum(v * w, axis=-1)
            y = np.sum(np.cross(b1u, v) * w, axis=-1)
            chi[:, r, k] = np.arctan2(y, x)
            cmask[r, k] = 1.0
    return chi, cmask


def compute_anm_modes(ca_xyz: np.ndarray, k_modes: int = K_ANM, cutoff: float = 15.0):
    """Exact Anisotropic Network Model (ANM) Hessian eigenvectors & GNM inverse-Laplacian diagonal."""
    from scipy.linalg import eigh
    from scipy.sparse.linalg import eigsh

    L = ca_xyz.shape[0]
    diff = ca_xyz[:, None, :] - ca_xyz[None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    dist = np.sqrt(np.maximum(dist2, 1e-8))

    seq_sep = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])
    w = np.where((dist < cutoff) & (dist > 1e-3), np.exp(-dist2 / (2.0 * 6.5 * 6.5)) + 0.15 * (dist < 13.0), 0.0)
    w = w + np.where(seq_sep == 1, 2.5, 0.0) + np.where(seq_sep == 2, 0.6, 0.0)
    np.fill_diagonal(w, 0.0)

    K_gnm = np.diag(w.sum(axis=1)) - w
    evals_g, evecs_g = eigh(K_gnm)
    pos_g = evals_g > 1e-5
    gnm_diag = (evecs_g[:, pos_g] ** 2) @ (1.0 / evals_g[pos_g])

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


def extract_one(job):
    import mdtraj

    name, src_path, out_npz, is_zip, delete_zip = job
    if os.path.exists(out_npz) and os.path.getsize(out_npz) > 5000:
        if delete_zip and is_zip and os.path.exists(src_path):
            os.remove(src_path)
        return name, True, "cached"

    tmp_dir = None
    try:
        if is_zip:
            tmp_dir = tempfile.mkdtemp(prefix=f"atl_{name}_")
            with zipfile.ZipFile(src_path, "r") as zf:
                for m in zf.namelist():
                    if m.endswith(".pdb") or m.endswith("_R1.xtc") or m.endswith("_R2.xtc") or m.endswith("_R3.xtc"):
                        zf.extract(m, tmp_dir)
            base_dir = tmp_dir
        else:
            base_dir = src_path

        pdb_path = os.path.join(base_dir, f"{name}.pdb")
        ref = mdtraj.load(pdb_path)
        aa_idx_list, res_list = [], []
        for res in ref.top.residues:
            rn = res.name.strip().upper()
            if rn in AA3_TO_IDX:
                anames = {a.name for a in res.atoms}
                if {"N", "CA", "C"}.issubset(anames):
                    aa_idx_list.append(AA3_TO_IDX[rn])
                    res_list.append(res)
        L = len(res_list)
        if L < 20:
            return name, False, f"too_short({L})"
        aa_idx = np.array(aa_idx_list, dtype=np.int64)

        a14_idx = np.full((L, 14), -1, dtype=np.int64)
        a14_mask = np.zeros((L, 14), dtype=np.float32)
        ca_atom_indices = []
        for r, res in enumerate(res_list):
            amap = {a.name: a.index for a in res.atoms}
            if aa_idx[r] == 9 and "CD1" not in amap and "CD" in amap:
                amap["CD1"] = amap["CD"]
            if "O" not in amap and "OT1" in amap:
                amap["O"] = amap["OT1"]
            if "O" not in amap and "OC1" in amap:
                amap["O"] = amap["OC1"]
            for k, an in enumerate(ATOM14_NAMES[int(aa_idx[r])]):
                if an in amap:
                    a14_idx[r, k] = amap[an]
                    a14_mask[r, k] = 1.0
            ca_atom_indices.append(amap["CA"])
        ca_atom_indices = np.array(ca_atom_indices, dtype=np.int64)

        def gather_a14(xyz_nm):
            T = xyz_nm.shape[0]
            out = np.zeros((T, L, 14, 3), dtype=np.float32)
            valid = a14_idx >= 0
            out[:, valid] = xyz_nm[:, a14_idx[valid]] * 10.0
            return out

        t_reps = []
        for rep in (1, 2, 3):
            xp = os.path.join(base_dir, f"{name}_R{rep}.xtc")
            tr = mdtraj.load(xp, top=pdb_path)
            tr.superpose(ref, atom_indices=ca_atom_indices)
            t_reps.append(tr)

        crys_a14 = gather_a14(ref.xyz)[0]
        ca_center = crys_a14[:, 1, :].mean(axis=0, keepdims=True)
        crys_a14 = (crys_a14 - ca_center[:, None, :]) * a14_mask[:, :, None]

        heavy_idx = [a.index for a in ref.top.atoms if a.element is not None and a.element.symbol != "H"]
        ref_heavy = ref.atom_slice(heavy_idx)
        sasa_atom = mdtraj.shrake_rupley(ref_heavy, probe_radius=0.28)[0]
        sc_sasa = np.zeros((L,), dtype=np.float32)
        res_id_map = {res.index: i for i, res in enumerate(res_list)}
        for ai, a in enumerate(ref_heavy.top.atoms):
            if a.name not in ("CA", "C", "N", "O", "OXT", "OT1", "OT2"):
                ri = res_id_map.get(a.residue.index, -1)
                if ri >= 0:
                    sc_sasa[ri] += sasa_atom[ai]

        kin_a14 = np.zeros((3, len(KIN_FRAME_IDX), L, 14, 3), dtype=np.float32)
        eq_list, all_ca_xyz = [], []
        for ri, tr in enumerate(t_reps):
            nf = tr.n_frames
            kidx = [min(k, nf - 1) for k in KIN_FRAME_IDX]
            ka = gather_a14(tr.xyz[kidx])
            ka = (ka - ca_center[None, :, None, :]) * a14_mask[None, :, :, None]
            kin_a14[ri] = ka

            eidx = np.linspace(0, nf - 1, 30, dtype=np.int64)
            ea = gather_a14(tr.xyz[eidx])
            ea = (ea - ca_center[None, :, None, :]) * a14_mask[None, :, :, None]
            eq_list.append(ea)

            ca_sub = tr.xyz[::2, ca_atom_indices, :] * 10.0 - ca_center[None, :, :]
            all_ca_xyz.append(ca_sub)

        eq_a14 = np.concatenate(eq_list, axis=0)
        all_ca = np.concatenate(all_ca_xyz, axis=0)
        eq_ca_mean = all_ca.mean(axis=0).astype(np.float32)
        ref_rmsf = np.sqrt(np.mean(np.sum((all_ca - eq_ca_mean[None, :, :]) ** 2, axis=-1), axis=0)).astype(np.float32)
        kin_disp = np.linalg.norm(kin_a14[:, :, :, 1, :] - crys_a14[None, None, :, 1, :], axis=-1).astype(np.float32)

        crys_chi, chi_mask = compute_dihedrals_batch(crys_a14[None], aa_idx)
        crys_chi = crys_chi[0]
        eq_chi, _ = compute_dihedrals_batch(eq_a14, aa_idx)
        anm_vecs, anm_vals, gnm_diag = compute_anm_modes(crys_a14[:, 1, :])

        ca_flat = (all_ca - eq_ca_mean[None, :, :]).reshape(all_ca.shape[0], 3 * L)
        cov_tr = (ca_flat @ ca_flat.T) / float(all_ca.shape[0])
        ev_d, U_d = np.linalg.eigh(cov_tr)
        top_k = min(8, len(ev_d))
        md_pc_vals = np.maximum(ev_d[-top_k:][::-1], 1e-6).astype(np.float32)
        md_pc_vecs = np.zeros((L, 3, 8), dtype=np.float32)
        for pi in range(top_k):
            v = ca_flat.T @ U_d[:, -1 - pi]
            vn = np.linalg.norm(v)
            if vn > 1e-6:
                md_pc_vecs[:, :, pi] = (v / vn).reshape(L, 3)

        np.savez_compressed(
            out_npz + ".tmp.npz",
            name=name,
            aa_idx=aa_idx,
            crys_a14=crys_a14.astype(np.float32),
            a14_mask=a14_mask.astype(np.float32),
            crys_chi=crys_chi.astype(np.float32),
            chi_mask=chi_mask.astype(np.float32),
            crys_sasa=sc_sasa.astype(np.float32),
            kin_a14=kin_a14.astype(np.float16),
            kin_disp=kin_disp.astype(np.float32),
            eq_a14=eq_a14.astype(np.float16),
            eq_chi=eq_chi.astype(np.float16),
            eq_ca_mean=eq_ca_mean.astype(np.float32),
            ref_rmsf=ref_rmsf.astype(np.float32),
            anm_vecs=anm_vecs.astype(np.float32),
            anm_vals=anm_vals.astype(np.float32),
            gnm_diag=gnm_diag.astype(np.float32),
            md_pc_vecs=md_pc_vecs.astype(np.float32),
            md_pc_vals=md_pc_vals.astype(np.float32),
        )
        os.replace(out_npz + ".tmp.npz", out_npz)
        if delete_zip and is_zip and os.path.exists(src_path):
            os.remove(src_path)
        return name, True, f"L={L} rmsf={ref_rmsf.mean():.2f}A"
    except Exception as e:
        return name, False, str(e)[:120]
    finally:
        if tmp_dir and os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)


def download_from_csv(split_csv: str, raw_dir: str, workers: int = 8) -> None:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    os.makedirs(raw_dir, exist_ok=True)
    with open(split_csv, "r", encoding="utf-8") as f:
        names = [r["name"].strip() for r in csv.DictReader(f) if r.get("name")]
    print(f"[ATLAS Download] Downloading {len(names)} archives from {ATLAS_BASE_URL} -> {raw_dir} (workers={workers})", flush=True)

    def _dl_one(nm: str):
        out_zip = os.path.join(raw_dir, f"{nm}_analysis.zip")
        if os.path.exists(out_zip) and os.path.getsize(out_zip) > 100_000:
            return nm, "cached", ""
        url = f"{ATLAS_BASE_URL}/{nm}/{nm}_analysis.zip"
        part = out_zip + ".part"
        try:
            urllib.request.urlretrieve(url, part)
            os.replace(part, out_zip)
            return nm, "ok", ""
        except Exception as e:
            if os.path.exists(part):
                try:
                    os.remove(part)
                except OSError:
                    pass
            return nm, "fail", str(e)[:80]

    ok, skipped, failed = 0, 0, []
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = [ex.submit(_dl_one, nm) for nm in names]
        for i, fut in enumerate(as_completed(futs), 1):
            nm, st, msg = fut.result()
            if st == "ok":
                ok += 1
            elif st == "cached":
                skipped += 1
            else:
                failed.append((nm, msg))
            if i % 10 == 0 or i == len(names):
                print(f"  [{i}/{len(names)}] downloaded={ok}, cached={skipped}, failed={len(failed)}", flush=True)
    if failed:
        print(f"[ATLAS Download] Failed ({len(failed)}): {failed[:10]}", flush=True)


def main() -> None:
    data_root = os.environ.get("DPSA_DATA_ROOT", "./data")
    ap = argparse.ArgumentParser(description="Download and extract official ATLAS 300 K MD trajectories to DPSA .npz format.")
    ap.add_argument("--mode", choices=["download", "test_raw", "train_zips", "download_and_extract"], required=True)
    ap.add_argument("--split-csv", default=None, help="CSV manifest (required for --mode download)")
    ap.add_argument("--raw-dir", default=os.path.join(data_root, "atlas_raw"))
    ap.add_argument("--out-dir", default=os.path.join(data_root, "atlas_npz"))
    ap.add_argument("--delete-zips", action="store_true", help="Delete source *_analysis.zip after successful extraction")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    if args.mode == "download":
        if not args.split_csv:
            raise ValueError("--split-csv is required for --mode download")
        download_from_csv(args.split_csv, args.raw_dir, workers=args.workers)
        return

    if args.mode == "download_and_extract":
        from concurrent.futures import ThreadPoolExecutor, as_completed
        if not args.split_csv:
            raise ValueError("--split-csv is required for --mode download_and_extract")
        os.makedirs(args.raw_dir, exist_ok=True)
        os.makedirs(args.out_dir, exist_ok=True)
        with open(args.split_csv, "r", encoding="utf-8") as f:
            names = [r["name"].strip() for r in csv.DictReader(f) if r.get("name")]
        pending = [nm for nm in names if not os.path.exists(os.path.join(args.out_dir, f"{nm}.npz"))]
        print(f"[ATLAS Stream] {len(pending)} pending / {len(names)} total -> {args.out_dir} (workers={args.workers})", flush=True)
        t0 = time.time()

        def _stream_one(nm: str):
            out_npz = os.path.join(args.out_dir, f"{nm}.npz")
            if os.path.exists(out_npz):
                return nm, True, "cached"
            out_zip = os.path.join(args.raw_dir, f"{nm}_analysis.zip")
            part = out_zip + ".part"
            url = f"{ATLAS_BASE_URL}/{nm}/{nm}_analysis.zip"
            try:
                if not (os.path.exists(out_zip) and os.path.getsize(out_zip) > 100_000):
                    urllib.request.urlretrieve(url, part)
                    os.replace(part, out_zip)
                return extract_one((nm, out_zip, out_npz, True, True))
            except Exception as e:
                for p in (part, out_zip):
                    if os.path.exists(p):
                        try:
                            os.remove(p)
                        except OSError:
                            pass
                return nm, False, str(e)[:100]

        ok = 0
        with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
            futs = [ex.submit(_stream_one, nm) for nm in pending]
            for i, fut in enumerate(as_completed(futs), 1):
                nm, s, msg = fut.result()
                if s:
                    ok += 1
                else:
                    print(f"  [FAIL] {nm}: {msg}", flush=True)
                if i % 10 == 0 or i == len(pending):
                    print(f"  [ATLAS {i}/{len(pending)}] ok={ok} elapsed={time.time()-t0:.0f}s", flush=True)
        print(f"EXTRACTED (download_and_extract): {ok}/{len(pending)} in {time.time()-t0:.1f}s -> {args.out_dir}", flush=True)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    if args.mode == "test_raw":
        names = sorted([d for d in os.listdir(args.raw_dir) if os.path.isdir(os.path.join(args.raw_dir, d))])
        jobs = [(n, os.path.join(args.raw_dir, n), os.path.join(args.out_dir, f"{n}.npz"), False, False) for n in names]
    else:
        zips = sorted(glob.glob(os.path.join(args.raw_dir, "*_analysis.zip")))
        jobs = [(os.path.basename(zp)[:-13], zp, os.path.join(args.out_dir, f"{os.path.basename(zp)[:-13]}.npz"), True, args.delete_zips) for zp in zips]

    t0 = time.time()
    ok = 0
    with Pool(args.workers) as pool:
        for n, s, msg in pool.imap_unordered(extract_one, jobs):
            if s:
                ok += 1
            else:
                print(f"  [FAIL] {n}: {msg}", flush=True)
    print(f"EXTRACTED ({args.mode}): {ok}/{len(jobs)} in {time.time() - t0:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
DPSA v5.0 — Full-Length Variable-Length (50-500 AA, ALL 5 Temperatures 320-450 K)
Zero-Leakage mdCATH All-Atom Streamer & Converter.

Produces compact, zero-padding, ATLAS-unified per-domain `.npz` files containing:
  - Full crystal atom14 coordinates, sidechain chi1..chi4, crystal contact-burial SASA,
    exact top-24 crystal ANM modes & GNM inverse-Laplacian diagonal
  - ALL 5 temperatures (320, 348, 379, 413, 450 K):
    * Individual replicate kinetic displacements `kin_disp_reps_T` (5, 3, 11, L) for proper
      multi-replicate CRPS uncertainty calibration!
    * Equilibrium aligned backbone `eq_bb` & sidechain `eq_chi` across replicates (`frames 4..15`)
    * Per-temperature equilibrium CA mean `eq_ca_mean_T`, exact `ref_rmsf_T`, and top-8 real MD PCs
  - Strict zero-leakage filtering BEFORE streaming:
    * Every training domain is strictly in `mdcath4704_split_4234_470.json` seen split (0 CATH H-superfamily overlap with unseen 470)
    * 0 PDB4 overlap and <=15% 6-mer sequence overlap against official `atlas_val.csv` & `atlas_test.csv`
"""
from __future__ import annotations

import argparse
import csv
import glob
import http.client
import io
import json
import multiprocessing
import os
import signal
import socket
import sys
import time
import urllib.parse
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Set, Tuple

import h5py
import numpy as np

socket.setdefaulttimeout(18)

DATA_ROOT = os.environ.get("DPSA_DATA_ROOT", "./data")
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (THIS_DIR, os.path.join(DATA_ROOT, "dpsa_v30"), os.path.join(DATA_ROOT, "dpsa_v40")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from download_and_extract_atlas import compute_anm_modes
except ImportError:
    from extract_v30_atlas_remote import compute_anm_modes

TEMPS = (320, 348, 379, 413, 450)
REPS = (0, 1, 2)
# 16 frames spanning 0..300 ns (11 kinetic slices indexed below!)
FRAME_IDX = np.array([0, 10, 20, 40, 60, 80, 100, 120, 150, 180, 200, 220, 240, 260, 280, 300], dtype=np.int32)
KIN_FIDX = np.array([0, 1, 2, 3, 4, 5, 7, 9, 11, 13, 15], dtype=np.int64)
AA1 = "ACDEFGHIKLMNPQRSTVWY"
AA3_ALPHA_1 = "ARNDCQEGHILKMFPSTWYV"
REMAP_AA3_TO_AA1 = np.array([AA1.index(ch) for ch in AA3_ALPHA_1], dtype=np.int64)
AA1_TO_IDX = {a: i for i, a in enumerate(AA1)}
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "HSD": "H", "HSE": "H", "HSP": "H", "HID": "H", "HIE": "H", "HIP": "H", "CYX": "C",
    "ASH": "D", "GLH": "E", "MSE": "M",
}
ATOM14_NAMES = {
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
CHI_ATOMS = {
    "A": [], "G": [],
    "R": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "NE"), ("CG", "CD", "NE", "CZ")],
    "N": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1")],
    "D": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1")],
    "C": [("N", "CA", "CB", "SG")],
    "Q": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "OE1")],
    "E": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "OE1")],
    "H": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "ND1")],
    "I": [("N", "CA", "CB", "CG1"), ("CA", "CB", "CG1", "CD1")],
    "L": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
    "K": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "CE"), ("CG", "CD", "CE", "NZ")],
    "M": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "SD"), ("CB", "CG", "SD", "CE")],
    "F": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
    "P": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD")],
    "S": [("N", "CA", "CB", "OG")],
    "T": [("N", "CA", "CB", "OG1")],
    "W": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
    "Y": [("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")],
    "V": [("N", "CA", "CB", "CG1")],
}


def kmers(seq: str, k: int = 6) -> Set[str]:
    return {seq[i : i + k] for i in range(max(0, len(seq) - k + 1))}


def build_atlas_forbidden(atlas_splits: str, atlas_train_npz: str, atlas_test_npz: str) -> Tuple[Set[str], Set[str]]:
    forb_pdbs: Set[str] = set()
    forb_kmers: Set[str] = set()
    for fn_a, fn_b in (("atlas_test_82.csv", "atlas_test.csv"), ("atlas_v40_val_39.csv", "atlas_val.csv")):
        fp = os.path.join(atlas_splits, fn_a)
        if not os.path.exists(fp):
            fp = os.path.join(atlas_splits, fn_b)
        with open(fp, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                nm = r["name"].strip()
                forb_pdbs.add(nm[:4].lower())
                if r.get("seqres"):
                    forb_kmers |= kmers(r["seqres"].strip(), 6)
                    continue
                for nd in (atlas_test_npz, atlas_train_npz):
                    p = os.path.join(nd, f"{nm}.npz")
                    if os.path.exists(p):
                        z = np.load(p, allow_pickle=True)
                        aai = REMAP_AA3_TO_AA1[np.clip(z["aa_idx"].astype(np.int64), 0, 19)]
                        forb_kmers |= kmers("".join(AA1[int(i)] for i in aai), 6)
                        break
    return forb_pdbs, forb_kmers


class KeepAliveRangeFile(io.RawIOBase):
    def __init__(self, url: str, block_size: int = 262144):
        self.block_size = block_size
        cur_url = url
        self.conn = None
        for _ in range(8):
            u = urllib.parse.urlparse(cur_url)
            conn = http.client.HTTPSConnection(u.netloc, timeout=22) if u.scheme == "https" else http.client.HTTPConnection(u.netloc, timeout=22)
            path = u.path + ("?" + u.query if u.query else "")
            conn.request("HEAD", path, headers={"User-Agent": "dpsa-v50/5.0"})
            resp = conn.getresponse()
            resp.read()
            if resp.status in (301, 302, 303, 307, 308):
                cur_url = urllib.parse.urljoin(cur_url, resp.getheader("Location"))
                conn.close()
                continue
            if resp.status != 200:
                conn.close()
                raise RuntimeError(f"HEAD HTTP {resp.status}")
            self.size = int(resp.getheader("Content-Length"))
            self.u = u
            self.path = path
            self.conn = conn
            break
        if self.conn is None:
            raise RuntimeError("Too many redirects")
        self.pos = 0
        self.cache = {}

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET: self.pos = offset
        elif whence == io.SEEK_CUR: self.pos += offset
        elif whence == io.SEEK_END: self.pos = self.size + offset
        return self.pos

    def _reconnect(self):
        try: self.conn.close()
        except Exception: pass
        self.conn = http.client.HTTPSConnection(self.u.netloc, timeout=22) if self.u.scheme == "https" else http.client.HTTPConnection(self.u.netloc, timeout=22)

    def _get_block(self, bidx: int) -> bytes:
        if bidx not in self.cache:
            s = bidx * self.block_size
            e = min(self.size - 1, s + self.block_size - 1)
            for attempt in range(3):
                try:
                    self.conn.request("GET", self.path, headers={"Range": f"bytes={s}-{e}", "Connection": "keep-alive", "User-Agent": "dpsa-v50/5.0"})
                    resp = self.conn.getresponse()
                    data = resp.read()
                    if resp.status not in (200, 206):
                        raise RuntimeError(f"GET HTTP {resp.status}")
                    break
                except Exception:
                    self._reconnect()
                    if attempt == 2:
                        raise
            if len(self.cache) > 192:
                self.cache.pop(next(iter(self.cache)))
            self.cache[bidx] = data
        return self.cache[bidx]

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        n = min(len(b), self.size - self.pos)
        out = memoryview(b)[:n]
        written = 0
        while written < n:
            bidx = (self.pos + written) // self.block_size
            boff = (self.pos + written) % self.block_size
            blk = self._get_block(bidx)
            take = min(n - written, len(blk) - boff)
            out[written : written + take] = blk[boff : boff + take]
            written += take
        self.pos += written
        return written

    def close(self):
        try:
            if self.conn: self.conn.close()
        except Exception: pass
        super().close()


def parse_pdb_atom14(pdb_bytes):
    text = pdb_bytes.decode("utf-8", errors="ignore") if isinstance(pdb_bytes, (bytes, bytearray)) else str(pdb_bytes)
    res_order, res_atoms, res_names = [], {}, {}
    atom_i = 0
    for line in text.splitlines():
        if line.startswith("ATOM  "):
            aname = line[12:16].strip()
            rname = line[17:20].strip()
            rid = (line[21], line[22:27].strip())
            if rid not in res_atoms:
                res_order.append(rid); res_atoms[rid] = {}; res_names[rid] = rname
            if aname not in res_atoms[rid]:
                res_atoms[rid][aname] = atom_i
            atom_i += 1
    a14_idx, a14_msk, chi_q, chi_m, seq = [], [], [], [], []
    for rid in res_order:
        d = res_atoms[rid]; aa = AA3_TO_1.get(res_names[rid], "A")
        if "N" not in d or "CA" not in d or "C" not in d:
            continue
        if aa == "I" and "CD1" not in d and "CD" in d: d["CD1"] = d["CD"]
        if "O" not in d and "OT1" in d: d["O"] = d["OT1"]
        if "O" not in d and "OC1" in d: d["O"] = d["OC1"]
        row_i = [0] * 14; row_m = [False] * 14
        name_to_slot = {}
        for sl, nm in enumerate(ATOM14_NAMES[aa]):
            if nm in d:
                row_i[sl] = d[nm]; row_m[sl] = True; name_to_slot[nm] = sl
        cq = np.zeros((4, 4), dtype=np.int8); cm = np.zeros(4, dtype=np.bool_)
        for ci, quad in enumerate(CHI_ATOMS[aa]):
            if all(q in d and q in name_to_slot for q in quad):
                cq[ci] = [name_to_slot[q] for q in quad]; cm[ci] = True
        a14_idx.append(row_i); a14_msk.append(row_m); chi_q.append(cq); chi_m.append(cm); seq.append(aa)
    return (
        np.array(a14_idx, dtype=np.int32), np.array(a14_msk, dtype=np.bool_),
        np.array(chi_q, dtype=np.int8), np.array(chi_m, dtype=np.bool_), "".join(seq),
    )


def compute_dihedrals_atom14(coords_a14, chi_q, chi_m):
    F_n, L, _, _ = coords_a14.shape
    out = np.zeros((F_n, L, 4), dtype=np.float32)
    for ci in range(4):
        idx_r = np.where(chi_m[:, ci])[0]
        if len(idx_r) == 0:
            continue
        q = chi_q[idx_r, ci]
        p0 = coords_a14[:, idx_r, q[:, 0]].astype(np.float64)
        p1 = coords_a14[:, idx_r, q[:, 1]].astype(np.float64)
        p2 = coords_a14[:, idx_r, q[:, 2]].astype(np.float64)
        p3 = coords_a14[:, idx_r, q[:, 3]].astype(np.float64)
        b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
        b1_u = b1 / np.maximum(np.linalg.norm(b1, axis=-1, keepdims=True), 1e-8)
        v = b0 - np.sum(b0 * b1_u, axis=-1, keepdims=True) * b1_u
        w = b2 - np.sum(b2 * b1_u, axis=-1, keepdims=True) * b1_u
        out[:, idx_r, ci] = np.arctan2(np.sum(np.cross(b1_u, v) * w, axis=-1), np.sum(v * w, axis=-1)).astype(np.float32)
    return out


def kabsch_align_atom14(a14_traj, ref_ca):
    ref_c = ref_ca - ref_ca.mean(axis=0, keepdims=True)
    F_n = a14_traj.shape[0]
    out = np.empty_like(a14_traj, dtype=np.float32)
    for fi in range(F_n):
        ca = a14_traj[fi, :, 1, :].astype(np.float64)
        mu = ca.mean(axis=0, keepdims=True)
        P = ca - mu
        U, _, Vt = np.linalg.svd(P.T @ ref_c.astype(np.float64))
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1.0
            R = Vt.T @ U.T
        out[fi] = ((a14_traj[fi].astype(np.float64) - mu.reshape(1, 1, 3)) @ R.T).astype(np.float32)
    return out


def pack_v50_npz(
    out_p: str, name: str, seq: str, is_unseen: bool, aa_idx: np.ndarray,
    crys_a14: np.ndarray, a14_mask: np.ndarray, crys_chi: np.ndarray, chi_mask: np.ndarray,
    bb_traj: np.ndarray, chi_traj: np.ndarray, ca_disp: np.ndarray, valid_mask: np.ndarray,
):
    L = len(aa_idx)
    ca = crys_a14[:, 1, :].astype(np.float32)
    ca_mu = ca.mean(0, keepdims=True)
    crys_a14 = ((crys_a14 - ca_mu[:, None, :]) * a14_mask[:, :, None]).astype(np.float32)
    ca = crys_a14[:, 1, :]

    anm_vecs, anm_vals, gnm_diag = compute_anm_modes(ca, k_modes=24, cutoff=15.0)
    dm = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    deg10 = (dm < 10.0).sum(axis=1) - 1.0
    crys_sasa = np.clip(1.55 * np.exp(-deg10 / 11.5), 0.0, 2.0).astype(np.float32)

    eq_bb_all, eq_chi_all, eq_temp_all = [], [], []
    eq_ca_mean_T = np.zeros((5, L, 3), dtype=np.float32)
    ref_rmsf_T = np.zeros((5, L), dtype=np.float32)
    md_pc_vecs_T = np.zeros((5, L, 3, 8), dtype=np.float32)
    md_pc_vals_T = np.zeros((5, 8), dtype=np.float32)
    kin_disp_T = np.zeros((5, 11, L), dtype=np.float32)
    kin_disp_reps_T = np.zeros((5, 3, 11, L), dtype=np.float32)
    rep_valid_T = valid_mask.astype(np.bool_)
    temp_valid = np.zeros((5,), dtype=np.bool_)

    for ti in range(5):
        v_reps = np.where(rep_valid_T[ti])[0]
        if len(v_reps) == 0:
            continue
        temp_valid[ti] = True
        for ri in v_reps:
            kin_disp_reps_T[ti, ri] = ca_disp[ti, ri, KIN_FIDX]
        kin_disp_T[ti] = ca_disp[ti, v_reps][:, KIN_FIDX].mean(axis=0)

        bb_t = bb_traj[ti, v_reps, 4:].reshape(-1, L, 4, 3).astype(np.float32)
        ch_t = chi_traj[ti, v_reps, 4:].reshape(-1, L, 4).astype(np.float32)
        # Re-center each aligned frame onto crystal CA mean (already aligned to ref_ca_c)
        ca_al = bb_t[:, :, 1, :]
        mu_t = ca_al.mean(0)
        eq_ca_mean_T[ti] = mu_t
        ref_rmsf_T[ti] = np.sqrt(np.mean(np.sum((ca_al - mu_t[None]) ** 2, axis=-1), axis=0))
        X = (ca_al - mu_t[None]).reshape(len(ca_al), 3 * L)
        if len(X) >= 10:
            _, S, Vt = np.linalg.svd(X, full_matrices=False)
            k_p = min(8, Vt.shape[0])
            md_pc_vecs_T[ti, :, :, :k_p] = Vt[:k_p].T.reshape(L, 3, k_p)
            md_pc_vals_T[ti, :k_p] = (S[:k_p] ** 2) / max(len(X) - 1, 1)
        eq_bb_all.append(bb_t.astype(np.float16))
        eq_chi_all.append(ch_t.astype(np.float16))
        eq_temp_all.append(np.full(len(bb_t), ti, dtype=np.int8))

    if not temp_valid[0] or not eq_bb_all:
        return False

    np.savez_compressed(
        out_p + ".tmp.npz",
        name=name,
        seq=seq,
        is_unseen=np.bool_(is_unseen),
        aa_idx=aa_idx.astype(np.int64),
        crys_a14=crys_a14,
        a14_mask=a14_mask.astype(np.float32),
        crys_chi=crys_chi.astype(np.float32),
        chi_mask=chi_mask.astype(np.float32),
        crys_sasa=crys_sasa,
        anm_vecs=anm_vecs.astype(np.float32),
        anm_vals=anm_vals.astype(np.float32),
        gnm_diag=gnm_diag.astype(np.float32),
        temp_valid=temp_valid,
        rep_valid_T=rep_valid_T,
        eq_ca_mean_T=eq_ca_mean_T,
        ref_rmsf_T=ref_rmsf_T,
        md_pc_vecs_T=md_pc_vecs_T,
        md_pc_vals_T=md_pc_vals_T,
        kin_disp_T=kin_disp_T,
        kin_disp_reps_T=kin_disp_reps_T,
        eq_bb=np.concatenate(eq_bb_all, axis=0),
        eq_chi=np.concatenate(eq_chi_all, axis=0),
        eq_tidx=np.concatenate(eq_temp_all, axis=0),
    )
    os.replace(out_p + ".tmp.npz", out_p)
    return True


class _DomTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise _DomTimeout("domain_timeout")


def worker_process(task):
    dom_name, is_unseen, out_dir, v30_cache_dir, mirror_host = task
    out_p = os.path.join(out_dir, f"{dom_name}.npz")
    if os.path.exists(out_p) and os.path.getsize(out_p) > 4000:
        return dom_name, "cached", is_unseen

    # Fast-path: convert existing v3.0 1k cache directly (zero network!)
    v30_fp = os.path.join(v30_cache_dir, f"{dom_name}.npz")
    if os.path.exists(v30_fp) and os.path.getsize(v30_fp) > 10000:
        try:
            z = np.load(v30_fp, allow_pickle=True)
            L = int(z["n_res"])
            ok = pack_v50_npz(
                out_p, dom_name, str(z["seq"]), bool(is_unseen),
                z["aa_idx"][:L], z["ref_a14"][:L], z["a14_mask"][:L],
                z["ref_chi"][:L], z["chi_mask"][:L],
                z["bb_traj"][:, :, :, :L], z["chi_traj"][:, :, :, :L],
                z["ca_disp"][:, :, :, :L], z["valid_mask"],
            )
            return dom_name, ("ok_v30" if ok else "skip_v30"), is_unseen
        except Exception as e:
            return dom_name, f"err_v30:{str(e)[:40]}", is_unseen

    # Direct HTTP 206 Range Request streaming from compsciencelab/mdCATH (full variable length 50-500 AA!)
    signal.signal(signal.SIGALRM, _alarm_handler)
    urls = [
        f"https://{mirror_host}/datasets/compsciencelab/mdCATH/resolve/main/data/mdcath_dataset_{dom_name}.h5",
        f"https://huggingface.co/datasets/compsciencelab/mdCATH/resolve/main/data/mdcath_dataset_{dom_name}.h5",
    ]
    for url in urls:
        hf = None
        signal.alarm(220)
        try:
            hf = KeepAliveRangeFile(url, block_size=262144)
            with h5py.File(hf, "r") as f:
                k = list(f.keys())[0]
                g = f[k]
                L = int(g.attrs["numResidues"])
                if L < 48 or L > 510:
                    return dom_name, "skip_len", is_unseen
                a14_idx, a14_msk, chi_q, chi_m, seq = parse_pdb_atom14(g["pdbProteinAtoms"][()])
                if len(a14_idx) != L:
                    return dom_name, "skip_a14", is_unseen
                a14_flat = a14_idx.reshape(-1)

                c0_raw = g["320"]["0"]["coords"][0][a14_flat].reshape(L, 14, 3).astype(np.float32)
                adj = float(np.linalg.norm(c0_raw[1:, 1] - c0_raw[:-1, 1], axis=-1).mean())
                scale_A = 10.0 if adj < 1.5 else 1.0
                ref_a14 = c0_raw * scale_A
                ref_ca = ref_a14[:, 1, :]
                ref_ca_c = ref_ca - ref_ca.mean(axis=0, keepdims=True)
                ref_a14_c = ref_a14 - ref_ca.mean(axis=0, keepdims=True).reshape(1, 1, 3)
                ref_a14_c[~a14_msk] = 0.0
                ref_chi = compute_dihedrals_atom14(ref_a14_c[None], chi_q, chi_m)[0]

                bb_all = np.zeros((5, 3, len(FRAME_IDX), L, 4, 3), dtype=np.float16)
                chi_all = np.zeros((5, 3, len(FRAME_IDX), L, 4), dtype=np.float16)
                ca_disp = np.zeros((5, 3, len(FRAME_IDX), L), dtype=np.float32)
                valid_mask = np.zeros((5, 3), dtype=np.bool_)

                for ti, Tv in enumerate(TEMPS):
                    ts = str(Tv)
                    if ts not in g:
                        continue
                    for ri, rep_i in enumerate(REPS):
                        rs = str(rep_i)
                        if rs not in g[ts]:
                            continue
                        cd = g[ts][rs]["coords"]
                        if cd.shape[0] <= FRAME_IDX[-1]:
                            continue
                        raw_fr = np.stack([cd[int(fi)][a14_flat] for fi in FRAME_IDX], axis=0)
                        raw_fr = raw_fr.reshape(len(FRAME_IDX), L, 14, 3).astype(np.float32) * scale_A
                        if not np.isfinite(raw_fr).all():
                            continue
                        aligned = kabsch_align_atom14(raw_fr, ref_ca_c)
                        aligned[:, ~a14_msk] = 0.0
                        chis = compute_dihedrals_atom14(aligned, chi_q, chi_m)
                        disp = np.linalg.norm(aligned[:, :, 1, :] - ref_ca_c[None, :, :], axis=-1)
                        bb_all[ti, ri] = aligned[:, :, :4, :].astype(np.float16)
                        chi_all[ti, ri] = chis.astype(np.float16)
                        ca_disp[ti, ri] = disp
                        valid_mask[ti, ri] = True

                if valid_mask.sum() < 12 or not valid_mask[0].any():
                    return dom_name, "skip_incomplete", is_unseen

                aa_idx = np.array([AA1_TO_IDX.get(ch, 0) for ch in seq], dtype=np.int64)
                ok = pack_v50_npz(
                    out_p, dom_name, seq, bool(is_unseen),
                    aa_idx, ref_a14_c, a14_msk, ref_chi, chi_m,
                    bb_all, chi_all, ca_disp, valid_mask,
                )
                return dom_name, ("ok_stream" if ok else "skip_pack"), is_unseen
        except Exception as e:
            last_err = str(e)[:45]
        finally:
            signal.alarm(0)
            if hf is not None:
                hf.close()
    return dom_name, f"err:{last_err}", is_unseen


def main() -> None:
    ap = argparse.ArgumentParser(description="Stream & convert full-length (50-500 AA, 5-T) zero-leakage mdCATH for DPSA v5.0.")
    ap.add_argument("--out-dir", default=os.path.join(DATA_ROOT, "dpsa_v50", "mdcath_v50_npz"))
    ap.add_argument("--v30-cache", default=os.path.join(DATA_ROOT, "dpsa_v30", "mdcath_1k_cache"))
    ap.add_argument("--mdcath-meta", default=os.path.join(DATA_ROOT, "dpsa_mdcath_scale", "mdcath_4704_full.npz"))
    ap.add_argument("--atlas-splits", default=os.path.join(DATA_ROOT, "dpsa_v30", "atlas_splits"))
    ap.add_argument("--atlas-train-npz", default=os.path.join(DATA_ROOT, "dpsa_v30", "atlas_train_npz"))
    ap.add_argument("--atlas-test-npz", default=os.path.join(DATA_ROOT, "dpsa_v30", "atlas_test_npz"))
    ap.add_argument("--max-seen", type=int, default=2200, help="Target leak-checked seen domains (50-500 AA)")
    ap.add_argument("--max-unseen", type=int, default=160, help="Target zero-homolog unseen domains (50-500 AA)")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--mirror-host", default="huggingface.co")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    forb_pdbs, forb_kmers = build_atlas_forbidden(args.atlas_splits, args.atlas_train_npz, args.atlas_test_npz)
    meta = np.load(args.mdcath_meta, allow_pickle=True)
    dom_names = [str(x) for x in meta["dom_names"]]
    dom_seqs = [str(x) for x in meta["dom_seqs"]]
    dom_nres = meta["dom_nres"].astype(np.int32)
    seen_set = set(meta["seen_dom_idx"].tolist())
    unseen_set = set(meta["unseen_dom_idx"].tolist())

    v30_have = {fn[:-4] for fn in os.listdir(args.v30_cache) if fn.endswith(".npz")} if os.path.isdir(args.v30_cache) else set()
    v50_have = {fn[:-4] for fn in os.listdir(args.out_dir) if fn.endswith(".npz")}

    # Filter seen domains strictly BEFORE downloading (zero PDB4 & <=15% 6-mer overlap with ATLAS val/test!)
    seen_cands, unseen_cands = [], []
    skip_leak = 0
    for i, nm in enumerate(dom_names):
        L = int(dom_nres[i])
        if L < 50 or L > 500:
            continue
        if i in unseen_set:
            unseen_cands.append((nm, L))
        elif i in seen_set:
            if nm[:4].lower() in forb_pdbs:
                skip_leak += 1
                continue
            sk = kmers(dom_seqs[i], 6)
            if sk and (len(sk & forb_kmers) / float(len(sk))) > 0.15:
                skip_leak += 1
                continue
            seen_cands.append((nm, L))

    # Deterministic length-stratified ordering: cached/v30 first, then interleaved across [50-150, 151-250, 251-500]!
    rng = np.random.default_rng(2026)
    def prioritize(cands, limit):
        cached = [x for x in cands if x[0] in v50_have or x[0] in v30_have]
        fresh = [x for x in cands if x[0] not in v50_have and x[0] not in v30_have]
        b1 = [x for x in fresh if x[1] <= 150]
        b2 = [x for x in fresh if 150 < x[1] <= 260]
        b3 = [x for x in fresh if x[1] > 260]
        for b in (b1, b2, b3):
            rng.shuffle(b)
        inter = []
        idx = 0
        while len(inter) < len(fresh):
            added = False
            for b in (b1, b2, b3):
                if idx < len(b):
                    inter.append(b[idx]); added = True
            if not added:
                break
            idx += 1
        return (cached + inter)[:limit]

    pick_seen = prioritize(seen_cands, args.max_seen)
    pick_unseen = prioritize(unseen_cands, args.max_unseen)
    # Process unseen evaluation domains first so zero-homolog 5-T evaluation set is ready immediately!
    tasks = [(nm, True, args.out_dir, args.v30_cache, args.mirror_host) for nm, _ in pick_unseen]
    tasks += [(nm, False, args.out_dir, args.v30_cache, args.mirror_host) for nm, _ in pick_seen]

    print(
        f"[mdCATH-v5.0 Streamer] eligible_seen={len(seen_cands)} (skipped_atlas_leak={skip_leak}) | "
        f"selected: seen={len(pick_seen)}, unseen={len(pick_unseen)} | v30_reusable={len(v30_have)} | workers={args.workers}",
        flush=True,
    )

    t0 = time.time()
    counts = {}
    n_seen_ok, n_unseen_ok = 0, 0
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = [ex.submit(worker_process, t) for t in tasks]
        for done_i, fut in enumerate(as_completed(futs), 1):
            nm, st, is_u = fut.result()
            counts[st] = counts.get(st, 0) + 1
            if st in ("cached", "ok_v30", "ok_stream"):
                if is_u: n_unseen_ok += 1
                else: n_seen_ok += 1
            if done_i % 50 == 0 or done_i == len(tasks):
                el = time.time() - t0
                rate = done_i / max(el / 60.0, 1e-4)
                print(
                    f"  [{done_i:4d}/{len(tasks)}] seen_ok={n_seen_ok} unseen_ok={n_unseen_ok} "
                    f"| rate={rate:.1f} dom/min | {el:.0f}s | {counts}",
                    flush=True,
                )
    print(f"[mdCATH-v5.0 DONE] seen_ok={n_seen_ok}, unseen_ok={n_unseen_ok} in {time.time()-t0:.1f}s | {counts}", flush=True)


if __name__ == "__main__":
    main()

# DPSA Reproducibility Benchmark Script (portable paths; set working directory or override ./data paths)
"""
DPSA v1.0.0 — Pillar #1 + Pillar #3B Multi-Protein 3D Backbone + Per-Residue RMSF Extractor:
  Streams 150 diverse real full-length CATH domains (50-96 AA; 120 from seen_dom_idx + 30 from strict
  zero-homolog unseen_dom_idx in mdcath_4704_full.npz) directly from compsciencelab/mdCATH via HTTP 206
  Range Requests (using ./anaconda3/bin/python with h5py).
  For each domain x 5 temps (320, 348, 379, 413, 450 K) x 3 replicates (0, 1, 2):
    - Full 3D backbone heavy-atom coordinates (N, CA, C, O) at 16 strided frames spanning 0..300 ns,
      Kabsch-aligned to crystal frame 0 (in Angstroms), padded to L_max = 96!
    - Time-resolved per-residue CA deviation from native crystal structure (16, L_max) in Angstroms!
    - Official mdCATH per-residue RMSF (L_max,) in Angstroms!
    - Per-residue crystal & time-resolved secondary structure DSSP (H/E/C)!
    - Crystal residue contact matrix, per-residue GNM diagonal, AA sequence indices & 80D struct vector!
"""
import io, os, sys, time, math, json, http.client, urllib.parse
from concurrent.futures import ProcessPoolExecutor, as_completed
import h5py
import numpy as np

TEMPS = (320, 348, 379, 413, 450)
REPS = (0, 1, 2)
FRAME_IDX = np.array([0, 10, 20, 40, 60, 80, 100, 120, 150, 180, 200, 220, 240, 260, 280, 300], dtype=np.int32)
L_MAX = 96
AA1 = "ACDEFGHIKLMNPQRSTVWY"
AA1_TO_IDX = {a: i for i, a in enumerate(AA1)}
AA3_TO_1 = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I",
            "LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V"}


class KeepAliveRangeFile(io.RawIOBase):
    def __init__(self, url, block_size=131072):
        self.block_size = block_size
        cur_url = url; self.conn = None
        for _ in range(8):
            u = urllib.parse.urlparse(cur_url)
            conn = http.client.HTTPSConnection(u.netloc, timeout=25) if u.scheme == "https" else http.client.HTTPConnection(u.netloc, timeout=25)
            path = u.path + ("?" + u.query if u.query else "")
            conn.request("HEAD", path, headers={"User-Agent": "dpsa-v10/1.0"})
            resp = conn.getresponse(); resp.read()
            if resp.status in (301, 302, 303, 307, 308):
                cur_url = urllib.parse.urljoin(cur_url, resp.getheader("Location"))
                conn.close(); continue
            if resp.status != 200:
                conn.close(); raise RuntimeError(f"HEAD HTTP {resp.status}")
            self.size = int(resp.getheader("Content-Length"))
            self.u = u; self.path = path; self.conn = conn; break
        if self.conn is None: raise RuntimeError("Too many redirects")
        self.pos = 0; self.cache = {}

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
        self.conn = http.client.HTTPSConnection(self.u.netloc, timeout=25) if self.u.scheme == "https" else http.client.HTTPConnection(self.u.netloc, timeout=25)

    def _get_block(self, bidx):
        if bidx not in self.cache:
            s = bidx * self.block_size; e = min(self.size - 1, s + self.block_size - 1)
            for attempt in range(4):
                try:
                    self.conn.request("GET", self.path, headers={"Range": f"bytes={s}-{e}", "Connection": "keep-alive", "User-Agent": "dpsa-v10/1.0"})
                    resp = self.conn.getresponse(); data = resp.read()
                    if resp.status not in (200, 206): raise RuntimeError(f"GET HTTP {resp.status}")
                    break
                except Exception:
                    self._reconnect()
                    if attempt == 3: raise
            self.cache[bidx] = data
            if len(self.cache) > 96: self.cache.pop(next(iter(self.cache)))
        return self.cache[bidx]

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0: return 0
        out = bytearray(); cur = self.pos; rem = n
        while rem > 0:
            bi = cur // self.block_size; off = cur % self.block_size
            blk = self._get_block(bi); take = min(rem, len(blk) - off)
            out.extend(blk[off:off+take]); cur += take; rem -= take
        b[:len(out)] = out; self.pos += len(out); return len(out)

    def close(self):
        try:
            if self.conn is not None: self.conn.close()
        except Exception: pass
        super().close()


def parse_pdb_backbone(pdb_raw):
    """Return ordered per-residue atom indices (L, 4) for [N, CA, C, O] and 1-letter AA list."""
    pdb_str = pdb_raw.decode("utf-8", errors="ignore") if isinstance(pdb_raw, bytes) else str(pdb_raw)
    res_order = []
    res_atoms = {}
    res_aa = {}
    atom_i = 0
    for line in pdb_str.splitlines():
        if line.startswith("ATOM  ") or line.startswith("HETATM"):
            aname = line[12:16].strip()
            resname = line[17:20].strip().upper()
            chain = line[21]
            resseq = line[22:27].strip()
            rkey = (chain, resseq)
            if rkey not in res_atoms:
                res_order.append(rkey); res_atoms[rkey] = {}; res_aa[rkey] = AA3_TO_1.get(resname, "X")
            if aname in ("N", "CA", "C", "O") and aname not in res_atoms[rkey]:
                res_atoms[rkey][aname] = atom_i
            atom_i += 1
    bb_idx, seq = [], []
    for rk in res_order:
        d = res_atoms[rk]
        if all(k in d for k in ("N", "CA", "C", "O")):
            bb_idx.append([d["N"], d["CA"], d["C"], d["O"]])
            seq.append(res_aa[rk])
    return np.array(bb_idx, dtype=np.int32), "".join(seq)


def dssp_to_int(dssp_mat):
    """Map DSSP chars -> 0=Coil, 1=Helix(H/G/I), 2=Sheet(E/B)."""
    F_n, L = dssp_mat.shape
    out = np.zeros((F_n, L), dtype=np.int8)
    for fi in range(F_n):
        row = dssp_mat[fi]
        for ri in range(L):
            ch = row[ri].decode("utf-8", errors="ignore") if isinstance(row[ri], bytes) else str(row[ri])
            if ch in ("H", "G", "I"): out[fi, ri] = 1
            elif ch in ("E", "B"): out[fi, ri] = 2
    return out


def kabsch_align_bb(bb_traj, ref_ca):
    """
    Kabsch-align backbone trajectory bb_traj (F, L, 4, 3) onto ref_ca (L, 3) using CA atoms (index 1).
    Returns aligned bb_traj (F, L, 4, 3) centered on ref_ca centroid.
    """
    ref_c = ref_ca - ref_ca.mean(axis=0, keepdims=True)
    F_n, L, _, _ = bb_traj.shape
    out = np.empty_like(bb_traj, dtype=np.float32)
    for fi in range(F_n):
        ca = bb_traj[fi, :, 1, :].astype(np.float64)
        mu = ca.mean(axis=0, keepdims=True)
        P = ca - mu
        H = P.T @ ref_c.astype(np.float64)
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1.0
            R = Vt.T @ U.T
        pts = (bb_traj[fi].astype(np.float64) - mu.reshape(1, 1, 3)) @ R.T
        out[fi] = pts.astype(np.float32)
    return out


def extract_domain_3d(task):
    dom_name, dom_orig_idx, is_unseen, struct80, fold_str = task
    url = f"https://huggingface.co/datasets/compsciencelab/mdCATH/resolve/main/data/mdcath_dataset_{dom_name}.h5"
    for retry in range(2):
        hf = None
        try:
            hf = KeepAliveRangeFile(url, block_size=131072)
            with h5py.File(hf, "r") as f:
                k = list(f.keys())[0]; g = f[k]
                n_res = int(g.attrs["numResidues"])
                if n_res < 48 or n_res > L_MAX:
                    return (dom_name, "skip_len", None)
                bb_idx, seq = parse_pdb_backbone(g["pdbProteinAtoms"][()])
                if len(bb_idx) != n_res:
                    return (dom_name, "skip_bb", None)
                bb_flat = bb_idx.reshape(-1)

                # Reference crystal frame (320 K rep 0 frame 0)
                c0_raw = g["320"]["0"]["coords"][0][bb_flat].reshape(n_res, 4, 3).astype(np.float32)
                adj = float(np.linalg.norm(c0_raw[1:, 1] - c0_raw[:-1, 1], axis=-1).mean())
                scale_A = 10.0 if adj < 1.5 else 1.0  # ensure Angstroms!
                ref_bb = c0_raw * scale_A
                ref_ca = ref_bb[:, 1, :]
                ref_ca_c = ref_ca - ref_ca.mean(axis=0, keepdims=True)
                ref_bb_c = ref_bb - ref_ca.mean(axis=0, keepdims=True).reshape(1, 1, 3)

                # Per-residue GNM inverse-Laplacian diagonal & contact degree
                dmat = np.linalg.norm(ref_ca_c[:, None, :] - ref_ca_c[None, :, :], axis=-1)
                nat_m = (np.abs(np.arange(n_res)[:, None] - np.arange(n_res)[None, :]) >= 4) & (dmat < 8.0)
                cov_m = np.abs(np.arange(n_res)[:, None] - np.arange(n_res)[None, :]) == 1
                A = (nat_m | cov_m).astype(np.float64)
                Lmat = np.diag(A.sum(1)) - A
                ev, ec = np.linalg.eigh(Lmat)
                inv_ev = np.where(ev > 1e-6, 1.0 / np.maximum(ev, 1e-6), 0.0)
                gnm_diag = np.diag((ec * inv_ev[None, :]) @ ec.T).astype(np.float32)
                deg_nat = nat_m.sum(1).astype(np.float32)
                # Relative contact order per residue
                seq_sep = np.abs(np.arange(n_res)[:, None] - np.arange(n_res)[None, :]).astype(np.float32)
                res_rco = (nat_m * seq_sep).sum(1) / (np.maximum(deg_nat, 1.0) * float(n_res))

                # Extract 5 temps x 3 reps
                bb_all = np.zeros((5, 3, len(FRAME_IDX), L_MAX, 4, 3), dtype=np.float16)
                ca_disp = np.zeros((5, 3, len(FRAME_IDX), L_MAX), dtype=np.float32)
                rmsf_all = np.zeros((5, 3, L_MAX), dtype=np.float32)
                dssp_all = np.zeros((5, 3, len(FRAME_IDX), L_MAX), dtype=np.int8)
                rmsd_all = np.zeros((5, 3, len(FRAME_IDX)), dtype=np.float32)
                rg_all = np.zeros((5, 3, len(FRAME_IDX)), dtype=np.float32)
                valid_mask = np.zeros((5, 3), dtype=np.bool_)

                for ti, Tv in enumerate(TEMPS):
                    ts = str(Tv)
                    if ts not in g: continue
                    for ri, rep_i in enumerate(REPS):
                        rs = str(rep_i)
                        if rs not in g[ts]: continue
                        rgp = g[ts][rs]
                        cd = rgp["coords"]
                        if cd.shape[0] <= FRAME_IDX[-1]:
                            continue
                        # Read ONLY the 16 strided keyframes!
                        raw_frames = np.stack([cd[int(fi)][bb_flat] for fi in FRAME_IDX], axis=0)
                        raw_frames = raw_frames.reshape(len(FRAME_IDX), n_res, 4, 3).astype(np.float32) * scale_A
                        if not np.isfinite(raw_frames).all():
                            continue
                        aligned = kabsch_align_bb(raw_frames, ref_ca_c)
                        disp = np.linalg.norm(aligned[:, :, 1, :] - ref_ca_c[None, :, :], axis=-1)  # (16, L)
                        rmsf_r = rgp["rmsf"][:].astype(np.float32)
                        if rmsf_r.max() < 2.0 and float(disp[-1].mean()) > 3.0:
                            rmsf_r = rmsf_r * 10.0  # ensure Angstroms if nm
                        dssp_r = dssp_to_int(rgp["dssp"][FRAME_IDX])
                        rmsd_r = rgp["rmsd"][FRAME_IDX].astype(np.float32)
                        rg_r = rgp["gyrationRadius"][FRAME_IDX].astype(np.float32)
                        if rmsd_r.max() < 3.5 and float(disp[-1].mean()) > 4.0:
                            rmsd_r = rmsd_r * 10.0; rg_r = rg_r * 10.0
                        else:
                            # mdCATH rmsd/gyrationRadius are in nm -> convert to Angstroms cleanly
                            if float(rg_r[0]) < 4.0:
                                rmsd_r = rmsd_r * 10.0; rg_r = rg_r * 10.0

                        bb_all[ti, ri, :, :n_res] = aligned.astype(np.float16)
                        ca_disp[ti, ri, :, :n_res] = disp
                        rmsf_all[ti, ri, :n_res] = rmsf_r[:n_res]
                        dssp_all[ti, ri, :, :n_res] = dssp_r[:, :n_res]
                        rmsd_all[ti, ri] = rmsd_r
                        rg_all[ti, ri] = rg_r
                        valid_mask[ti, ri] = True

                if valid_mask.sum() < 12:
                    return (dom_name, "skip_incomplete", None)

                ref_pad = np.zeros((L_MAX, 4, 3), dtype=np.float32); ref_pad[:n_res] = ref_bb_c
                gnm_pad = np.zeros(L_MAX, dtype=np.float32); gnm_pad[:n_res] = gnm_diag
                deg_pad = np.zeros(L_MAX, dtype=np.float32); deg_pad[:n_res] = deg_nat
                rco_pad = np.zeros(L_MAX, dtype=np.float32); rco_pad[:n_res] = res_rco
                aa_pad = np.full(L_MAX, 20, dtype=np.int8)
                for idx_r, ch in enumerate(seq):
                    aa_pad[idx_r] = AA1_TO_IDX.get(ch, 20)
                adj_pad = np.zeros((L_MAX, L_MAX), dtype=np.uint8)
                adj_pad[:n_res, :n_res] = nat_m.astype(np.uint8)

                return (dom_name, "ok", {
                    "name": dom_name, "orig_idx": int(dom_orig_idx), "is_unseen": bool(is_unseen),
                    "n_res": n_res, "fold": fold_str, "seq": seq, "struct80": struct80.astype(np.float32),
                    "ref_bb": ref_pad, "bb_traj": bb_all, "ca_disp": ca_disp, "rmsf": rmsf_all,
                    "dssp": dssp_all, "rmsd": rmsd_all, "rg": rg_all, "valid_mask": valid_mask,
                    "gnm_diag": gnm_pad, "deg_nat": deg_pad, "res_rco": rco_pad, "aa_idx": aa_pad,
                    "nat_adj": adj_pad,
                })
        except Exception as e:
            if retry == 1:
                return (dom_name, f"err:{str(e)[:60]}", None)
        finally:
            if hf is not None: hf.close()


def main():
    z = np.load("./data/mdcath4704/mdcath_4704_full.npz", allow_pickle=True)
    dom_names = z["dom_names"]; dom_nres = z["dom_nres"]; dom_folds = z["dom_folds"]
    dom_struct80 = z["dom_struct80"]; seen_idx = set(z["seen_dom_idx"].tolist()); unseen_idx = set(z["unseen_dom_idx"].tolist())

    # Pick balanced 150 train candidates (target >=120 ok) & 42 unseen candidates (target >=30 ok) with 50 <= L <= 96
    rng = np.random.default_rng(42)
    cand_seen = [i for i in sorted(seen_idx) if 50 <= int(dom_nres[i]) <= L_MAX]
    cand_unseen = [i for i in sorted(unseen_idx) if 50 <= int(dom_nres[i]) <= L_MAX]
    rng.shuffle(cand_seen); rng.shuffle(cand_unseen)
    print(f"Eligible 50-{L_MAX} AA domains: seen={len(cand_seen)}, unseen={len(cand_unseen)}", flush=True)

    pick_seen = cand_seen[:132]
    pick_unseen = cand_unseen[:36]
    tasks = [(str(dom_names[i]), int(i), False, dom_struct80[i], str(dom_folds[i])) for i in pick_seen] + \
            [(str(dom_names[i]), int(i), True, dom_struct80[i], str(dom_folds[i])) for i in pick_unseen]

    t0 = time.time(); ok_recs = []; fails = {}
    with ProcessPoolExecutor(max_workers=14) as ex:
        futs = [ex.submit(extract_domain_3d, t) for t in tasks]
        for fut in as_completed(futs):
            dn, st, rec = fut.result()
            if st == "ok":
                ok_recs.append(rec)
                if len(ok_recs) % 15 == 0:
                    n_u = sum(1 for r in ok_recs if r["is_unseen"])
                    print(f"  Extracted {len(ok_recs)}/{len(tasks)} (unseen={n_u}) in {time.time()-t0:.1f}s", flush=True)
            else:
                fails[st] = fails.get(st, 0) + 1

    ok_recs.sort(key=lambda r: (r["is_unseen"], r["name"]))
    n_s = sum(1 for r in ok_recs if not r["is_unseen"])
    n_u = sum(1 for r in ok_recs if r["is_unseen"])
    out_path = "./data/dpsa_v10/mdcath_150dom_3d_rmsf.npz"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(
        out_path,
        dom_names=np.array([r["name"] for r in ok_recs]),
        orig_idx=np.array([r["orig_idx"] for r in ok_recs], dtype=np.int32),
        is_unseen=np.array([r["is_unseen"] for r in ok_recs], dtype=np.bool_),
        n_res=np.array([r["n_res"] for r in ok_recs], dtype=np.int32),
        folds=np.array([r["fold"] for r in ok_recs]),
        seqs=np.array([r["seq"] for r in ok_recs]),
        struct80=np.stack([r["struct80"] for r in ok_recs], 0),
        ref_bb=np.stack([r["ref_bb"] for r in ok_recs], 0),
        bb_traj=np.stack([r["bb_traj"] for r in ok_recs], 0),
        ca_disp=np.stack([r["ca_disp"] for r in ok_recs], 0),
        rmsf=np.stack([r["rmsf"] for r in ok_recs], 0),
        dssp=np.stack([r["dssp"] for r in ok_recs], 0),
        rmsd=np.stack([r["rmsd"] for r in ok_recs], 0),
        rg=np.stack([r["rg"] for r in ok_recs], 0),
        valid_mask=np.stack([r["valid_mask"] for r in ok_recs], 0),
        gnm_diag=np.stack([r["gnm_diag"] for r in ok_recs], 0),
        deg_nat=np.stack([r["deg_nat"] for r in ok_recs], 0),
        res_rco=np.stack([r["res_rco"] for r in ok_recs], 0),
        aa_idx=np.stack([r["aa_idx"] for r in ok_recs], 0),
        nat_adj=np.stack([r["nat_adj"] for r in ok_recs], 0),
        frame_ns=FRAME_IDX,
        temps=np.array(TEMPS, dtype=np.int32),
    )
    print(f"SAVED {out_path} | total={len(ok_recs)} (seen={n_s}, unseen={n_u}) | fails={fails} | {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

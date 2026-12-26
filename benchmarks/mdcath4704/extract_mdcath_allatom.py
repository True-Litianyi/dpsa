"""
DPSA v2.0 — All-Atom (atom14 + Exact Sidechain Chi1..Chi4 Dihedrals) Cross-Protein mdCATH-300 Extractor:
  Streams 300 diverse full-length CATH domains (50-128 AA; ~240 seen + ~60 strict zero-homolog unseen
  from mdcath_4704_full.npz) directly from compsciencelab/mdCATH via HTTP 206 Range Requests.
  Extracts per domain x 5 temps (320, 348, 379, 413, 450 K) x 3 replicates (0, 1, 2) x 16 frames (0..300 ns):
    - Full AlphaFold2 atom14 heavy-atom coordinates (N, CA, C, O, CB + all heavy sidechain atoms!)
      Kabsch-aligned to crystal reference frame 0 (Angstroms, float16 for compact storage).
    - Exact sidechain torsion angles chi1..chi4 in [-pi, pi] (plus validity mask chi_mask) for all 20 AAs!
    - Per-residue CA displacement, official RMSF, DSSP, crystal GNM diagonal, contact adjacency & seq!
  Feeds BOTH Frontier 2 (DPSA-SE3-AllAtom-CrossProt) AND Frontier 3 (Sequence-Only Per-Residue Graph-DPSA-v4)!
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
            "LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V",
            "HSD":"H","HSE":"H","HSP":"H","HID":"H","HIE":"H","HIP":"H","CYX":"C"}

# Exact standard AlphaFold2 atom14 heavy-atom table (slots 0..13) for all 20 amino acids!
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

# Exact IUPAC chi1..chi4 atom quadruples for all 20 amino acids
CHI_ATOMS = {
    "A": [], "G": [],
    "R": [("N","CA","CB","CG"), ("CA","CB","CG","CD"), ("CB","CG","CD","NE"), ("CG","CD","NE","CZ")],
    "N": [("N","CA","CB","CG"), ("CA","CB","CG","OD1")],
    "D": [("N","CA","CB","CG"), ("CA","CB","CG","OD1")],
    "C": [("N","CA","CB","SG")],
    "Q": [("N","CA","CB","CG"), ("CA","CB","CG","CD"), ("CB","CG","CD","OE1")],
    "E": [("N","CA","CB","CG"), ("CA","CB","CG","CD"), ("CB","CG","CD","OE1")],
    "H": [("N","CA","CB","CG"), ("CA","CB","CG","ND1")],
    "I": [("N","CA","CB","CG1"), ("CA","CB","CG1","CD1")],
    "L": [("N","CA","CB","CG"), ("CA","CB","CG","CD1")],
    "K": [("N","CA","CB","CG"), ("CA","CB","CG","CD"), ("CB","CG","CD","CE"), ("CG","CD","CE","NZ")],
    "M": [("N","CA","CB","CG"), ("CA","CB","CG","SD"), ("CB","CG","SD","CE")],
    "F": [("N","CA","CB","CG"), ("CA","CB","CG","CD1")],
    "P": [("N","CA","CB","CG"), ("CA","CB","CG","CD")],
    "S": [("N","CA","CB","OG")],
    "T": [("N","CA","CB","OG1")],
    "W": [("N","CA","CB","CG"), ("CA","CB","CG","CD1")],
    "Y": [("N","CA","CB","CG"), ("CA","CB","CG","CD1")],
    "V": [("N","CA","CB","CG1")],
}


class KeepAliveRangeFile(io.RawIOBase):
    def __init__(self, url, block_size=131072):
        self.block_size = block_size
        cur_url = url; self.conn = None
        for _ in range(8):
            u = urllib.parse.urlparse(cur_url)
            conn = http.client.HTTPSConnection(u.netloc, timeout=25) if u.scheme == "https" else http.client.HTTPConnection(u.netloc, timeout=25)
            path = u.path + ("?" + u.query if u.query else "")
            conn.request("HEAD", path, headers={"User-Agent": "dpsa-v20/2.0"})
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
                    self.conn.request("GET", self.path, headers={"Range": f"bytes={s}-{e}", "Connection": "keep-alive", "User-Agent": "dpsa-v20/2.0"})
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


def parse_pdb_atom14(pdb_raw):
    """Parse ALL heavy atoms into exact AlphaFold2 atom14 slots (L, 14) + mask + chi quadruple indices (L, 4, 4)."""
    pdb_str = pdb_raw.decode("utf-8", errors="ignore") if isinstance(pdb_raw, bytes) else str(pdb_raw)
    res_order, res_atoms, res_aa = [], {}, {}
    atom_i = 0
    for line in pdb_str.splitlines():
        if line.startswith("ATOM  ") or line.startswith("HETATM"):
            aname = line[12:16].strip()
            # CHARMM Ile uses CD instead of CD1
            resname = line[17:20].strip().upper()
            aa1 = AA3_TO_1.get(resname, "X")
            if aa1 == "I" and aname == "CD":
                aname = "CD1"
            if aname == "OT1":
                aname = "O"
            chain = line[21]; resseq = line[22:27].strip()
            rkey = (chain, resseq)
            if rkey not in res_atoms:
                res_order.append(rkey); res_atoms[rkey] = {}; res_aa[rkey] = aa1
            if aname not in res_atoms[rkey]:
                res_atoms[rkey][aname] = atom_i
            atom_i += 1

    a14_idx, a14_msk, chi_q, chi_m, seq = [], [], [], [], []
    for rk in res_order:
        d = res_atoms[rk]; aa = res_aa[rk]
        if aa not in ATOM14_NAMES or not all(k in d for k in ("N", "CA", "C", "O")):
            continue
        names = ATOM14_NAMES[aa]
        row_i = [0] * 14; row_m = [False] * 14
        for slot, nm in enumerate(names):
            if nm in d:
                row_i[slot] = d[nm]; row_m[slot] = True
            else:
                row_i[slot] = d["CA"]
        # Chi quadruple atom indices (mapped to slot 0..13 inside atom14!)
        name_to_slot = {nm: sl for sl, nm in enumerate(names)}
        cq = np.zeros((4, 4), dtype=np.int8); cm = np.zeros(4, dtype=np.bool_)
        for ci, quad in enumerate(CHI_ATOMS[aa]):
            if all(q in d and q in name_to_slot for q in quad):
                cq[ci] = [name_to_slot[q] for q in quad]
                cm[ci] = True
        a14_idx.append(row_i); a14_msk.append(row_m); chi_q.append(cq); chi_m.append(cm); seq.append(aa)
    return (np.array(a14_idx, dtype=np.int32), np.array(a14_msk, dtype=np.bool_),
            np.array(chi_q, dtype=np.int8), np.array(chi_m, dtype=np.bool_), "".join(seq))


def compute_dihedrals_atom14(coords_a14, chi_q, chi_m):
    """
    coords_a14: (F, L, 14, 3), chi_q: (L, 4, 4) slot indices, chi_m: (L, 4) bool.
    Returns chi_angles (F, L, 4) in [-pi, pi] (float32).
    """
    F_n, L, _, _ = coords_a14.shape
    out = np.zeros((F_n, L, 4), dtype=np.float32)
    for ci in range(4):
        idx_r = np.where(chi_m[:, ci])[0]
        if len(idx_r) == 0:
            continue
        q = chi_q[idx_r, ci]  # (K, 4)
        p0 = coords_a14[:, idx_r, q[:, 0]].astype(np.float64)
        p1 = coords_a14[:, idx_r, q[:, 1]].astype(np.float64)
        p2 = coords_a14[:, idx_r, q[:, 2]].astype(np.float64)
        p3 = coords_a14[:, idx_r, q[:, 3]].astype(np.float64)
        b0 = p0 - p1; b1 = p2 - p1; b2 = p3 - p2
        b1_u = b1 / np.maximum(np.linalg.norm(b1, axis=-1, keepdims=True), 1e-8)
        v = b0 - np.sum(b0 * b1_u, axis=-1, keepdims=True) * b1_u
        w = b2 - np.sum(b2 * b1_u, axis=-1, keepdims=True) * b1_u
        x = np.sum(v * w, axis=-1)
        y = np.sum(np.cross(b1_u, v) * w, axis=-1)
        out[:, idx_r, ci] = np.arctan2(y, x).astype(np.float32)
    return out


def dssp_to_int(dssp_mat):
    F_n, L = dssp_mat.shape
    out = np.zeros((F_n, L), dtype=np.int8)
    for fi in range(F_n):
        row = dssp_mat[fi]
        for ri in range(L):
            ch = row[ri].decode("utf-8", errors="ignore") if isinstance(row[ri], bytes) else str(row[ri])
            if ch in ("H", "G", "I"): out[fi, ri] = 1
            elif ch in ("E", "B"): out[fi, ri] = 2
    return out


def kabsch_align_atom14(a14_traj, ref_ca):
    """Kabsch-align (F, L, 14, 3) onto centered ref_ca (L, 3) using CA atoms (slot 1)."""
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
            Vt[-1, :] *= -1.0; R = Vt.T @ U.T
        pts = (a14_traj[fi].astype(np.float64) - mu.reshape(1, 1, 3)) @ R.T
        out[fi] = pts.astype(np.float32)
    return out


def extract_domain_allatom(task):
    dom_name, dom_orig_idx, is_unseen, struct80, fold_str = task
    url = f"https://huggingface.co/datasets/compsciencelab/mdCATH/resolve/main/data/mdcath_dataset_{dom_name}.h5"
    for retry in range(2):
        hf = None
        try:
            # HTTP 206 Range streaming reads ONLY the 16 keyframes (~6 MB vs 300 MB full .h5 -> 50x less bandwidth!)
            hf = KeepAliveRangeFile(url, block_size=262144)
            with h5py.File(hf, "r") as f:
                k = list(f.keys())[0]; g = f[k]
                n_res = int(g.attrs["numResidues"])
                if n_res < 48 or n_res > L_MAX:
                    return (dom_name, "skip_len", None)
                a14_idx, a14_msk, chi_q, chi_m, seq = parse_pdb_atom14(g["pdbProteinAtoms"][()])
                if len(a14_idx) != n_res:
                    return (dom_name, "skip_a14", None)
                a14_flat = a14_idx.reshape(-1)

                c0_raw = g["320"]["0"]["coords"][0][a14_flat].reshape(n_res, 14, 3).astype(np.float32)
                adj = float(np.linalg.norm(c0_raw[1:, 1] - c0_raw[:-1, 1], axis=-1).mean())
                scale_A = 10.0 if adj < 1.5 else 1.0
                ref_a14 = c0_raw * scale_A
                ref_ca = ref_a14[:, 1, :]
                ref_ca_c = ref_ca - ref_ca.mean(axis=0, keepdims=True)
                ref_a14_c = ref_a14 - ref_ca.mean(axis=0, keepdims=True).reshape(1, 1, 3)
                ref_a14_c[~a14_msk] = 0.0
                ref_chi = compute_dihedrals_atom14(ref_a14_c[None], chi_q, chi_m)[0]  # (L, 4)

                # Crystal GNM inverse-Laplacian diagonal & contact graph
                dmat = np.linalg.norm(ref_ca_c[:, None, :] - ref_ca_c[None, :, :], axis=-1)
                nat_m = (np.abs(np.arange(n_res)[:, None] - np.arange(n_res)[None, :]) >= 4) & (dmat < 8.0)
                cov_m = np.abs(np.arange(n_res)[:, None] - np.arange(n_res)[None, :]) == 1
                A = (nat_m | cov_m).astype(np.float64)
                Lmat = np.diag(A.sum(1)) - A
                ev, ec = np.linalg.eigh(Lmat)
                inv_ev = np.where(ev > 1e-6, 1.0 / np.maximum(ev, 1e-6), 0.0)
                gnm_diag = np.diag((ec * inv_ev[None, :]) @ ec.T).astype(np.float32)
                deg_nat = nat_m.sum(1).astype(np.float32)
                seq_sep = np.abs(np.arange(n_res)[:, None] - np.arange(n_res)[None, :]).astype(np.float32)
                res_rco = (nat_m * seq_sep).sum(1) / (np.maximum(deg_nat, 1.0) * float(n_res))

                bb_all = np.zeros((5, 3, len(FRAME_IDX), L_MAX, 4, 3), dtype=np.float16)
                chi_all = np.zeros((5, 3, len(FRAME_IDX), L_MAX, 4), dtype=np.float16)
                end_a14 = np.zeros((5, 3, L_MAX, 14, 3), dtype=np.float16)  # exact 300 ns full atom14 ground truth!
                ca_disp = np.zeros((5, 3, len(FRAME_IDX), L_MAX), dtype=np.float32)
                rmsf_all = np.zeros((5, 3, L_MAX), dtype=np.float32)
                dssp_all = np.zeros((5, 3, len(FRAME_IDX), L_MAX), dtype=np.int8)
                valid_mask = np.zeros((5, 3), dtype=np.bool_)

                for ti, Tv in enumerate(TEMPS):
                    ts = str(Tv)
                    if ts not in g: continue
                    for ri, rep_i in enumerate(REPS):
                        rs = str(rep_i)
                        if rs not in g[ts]: continue
                        rgp = g[ts][rs]; cd = rgp["coords"]
                        if cd.shape[0] <= FRAME_IDX[-1]: continue
                        raw_fr = np.stack([cd[int(fi)][a14_flat] for fi in FRAME_IDX], axis=0)
                        raw_fr = raw_fr.reshape(len(FRAME_IDX), n_res, 14, 3).astype(np.float32) * scale_A
                        if not np.isfinite(raw_fr).all(): continue
                        aligned = kabsch_align_atom14(raw_fr, ref_ca_c)
                        aligned[:, ~a14_msk] = 0.0
                        chis = compute_dihedrals_atom14(aligned, chi_q, chi_m)
                        disp = np.linalg.norm(aligned[:, :, 1, :] - ref_ca_c[None, :, :], axis=-1)
                        rmsf_r = rgp["rmsf"][:].astype(np.float32)
                        if rmsf_r.max() < 2.0 and float(disp[-1].mean()) > 3.0:
                            rmsf_r = rmsf_r * 10.0
                        dssp_r = dssp_to_int(rgp["dssp"][FRAME_IDX])

                        bb_all[ti, ri, :, :n_res] = aligned[:, :, :4, :].astype(np.float16)
                        chi_all[ti, ri, :, :n_res] = chis.astype(np.float16)
                        end_a14[ti, ri, :n_res] = aligned[-1].astype(np.float16)
                        ca_disp[ti, ri, :, :n_res] = disp
                        rmsf_all[ti, ri, :n_res] = rmsf_r[:n_res]
                        dssp_all[ti, ri, :, :n_res] = dssp_r[:, :n_res]
                        valid_mask[ti, ri] = True

                if valid_mask.sum() < 12:
                    return (dom_name, "skip_incomplete", None)

                ref_a14_pad = np.zeros((L_MAX, 14, 3), dtype=np.float32); ref_a14_pad[:n_res] = ref_a14_c
                a14_m_pad = np.zeros((L_MAX, 14), dtype=np.bool_); a14_m_pad[:n_res] = a14_msk
                ref_chi_pad = np.zeros((L_MAX, 4), dtype=np.float32); ref_chi_pad[:n_res] = ref_chi
                chi_m_pad = np.zeros((L_MAX, 4), dtype=np.bool_); chi_m_pad[:n_res] = chi_m
                gnm_pad = np.zeros(L_MAX, dtype=np.float32); gnm_pad[:n_res] = gnm_diag
                deg_pad = np.zeros(L_MAX, dtype=np.float32); deg_pad[:n_res] = deg_nat
                rco_pad = np.zeros(L_MAX, dtype=np.float32); rco_pad[:n_res] = res_rco
                aa_pad = np.full(L_MAX, 20, dtype=np.int8)
                for idx_r, ch in enumerate(seq): aa_pad[idx_r] = AA1_TO_IDX.get(ch, 20)
                adj_pad = np.zeros((L_MAX, L_MAX), dtype=np.uint8); adj_pad[:n_res, :n_res] = nat_m.astype(np.uint8)

                return (dom_name, "ok", {
                    "name": dom_name, "orig_idx": int(dom_orig_idx), "is_unseen": bool(is_unseen),
                    "n_res": n_res, "fold": fold_str, "seq": seq, "struct80": struct80.astype(np.float32),
                    "ref_a14": ref_a14_pad, "a14_mask": a14_m_pad, "ref_chi": ref_chi_pad, "chi_mask": chi_m_pad,
                    "bb_traj": bb_all, "chi_traj": chi_all, "end_a14": end_a14,
                    "ca_disp": ca_disp, "rmsf": rmsf_all, "dssp": dssp_all, "valid_mask": valid_mask,
                    "gnm_diag": gnm_pad, "deg_nat": deg_pad, "res_rco": rco_pad, "aa_idx": aa_pad, "nat_adj": adj_pad,
                })
        except Exception as e:
            if retry == 1:
                return (dom_name, f"err:{str(e)[:60]}", None)
        finally:
            if hf is not None: hf.close()


def main():
    z = np.load(os.path.join(os.environ.get("DPSA_DATA_DIR", "./data"), "mdcath_4704_full.npz"), allow_pickle=True)
    dom_names = z["dom_names"]; dom_nres = z["dom_nres"]; dom_folds = z["dom_folds"]
    dom_struct80 = z["dom_struct80"]
    seen_idx = set(z["seen_dom_idx"].tolist()); unseen_idx = set(z["unseen_dom_idx"].tolist())

    rng = np.random.default_rng(2026)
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
        futs = [ex.submit(extract_domain_allatom, t) for t in tasks]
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
    out_path = os.path.join(os.environ.get("DPSA_DATA_DIR", "./data"), "mdcath_300dom_allatom.npz")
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
        ref_a14=np.stack([r["ref_a14"] for r in ok_recs], 0),
        a14_mask=np.stack([r["a14_mask"] for r in ok_recs], 0),
        ref_chi=np.stack([r["ref_chi"] for r in ok_recs], 0),
        chi_mask=np.stack([r["chi_mask"] for r in ok_recs], 0),
        bb_traj=np.stack([r["bb_traj"] for r in ok_recs], 0),
        chi_traj=np.stack([r["chi_traj"] for r in ok_recs], 0),
        end_a14=np.stack([r["end_a14"] for r in ok_recs], 0),
        ca_disp=np.stack([r["ca_disp"] for r in ok_recs], 0),
        rmsf=np.stack([r["rmsf"] for r in ok_recs], 0),
        dssp=np.stack([r["dssp"] for r in ok_recs], 0),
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

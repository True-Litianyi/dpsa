# DPSA Reproducibility Benchmark Script (portable paths; set working directory or override ./data paths)
"""
High-Concurrency Zero-Download HDF5 Range Extractor for ALL 5,398 mdCATH Full-Length CATH Domains!
Reads ONLY ~2.5-4.5 MB per domain (skipping 99%+ of 3.3 TB raw forces/all-atom coords) via HTTP 206 Range Requests.
Extracts:
  - Full 1 ns-resolution rmsd(t) & gyrationRadius(t) (T_LEN=320 ns) + rmsf_stats across all 5 temps x 5 reps!
  - Full 1-letter amino-acid sequence & crystal 3D CA coordinates + crystal DSSP!
  - Rich 80D Crystal-Graph & Colored-Contact-Laplacian GNM + Sequence Biophysics Descriptor (ZERO Domain ID!).
Saves resumable 500-domain shards (shuffled with seed=42 so every prefix is a balanced sample of all 5,398 folds!).
"""
import io, os, sys, time, math, json, http.client, urllib.parse
from concurrent.futures import ProcessPoolExecutor, as_completed
import h5py
import numpy as np

AA3_LIST = ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
            "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"]
AA3_TO_1 = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I",
            "LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V"}
AA3_TO_IDX = {a: i for i, a in enumerate(AA3_LIST)}
HYDRO = {"ALA", "ILE", "LEU", "MET", "PHE", "TRP", "VAL"}
POS_CH = {"LYS", "ARG", "HIS"}
NEG_CH = {"ASP", "GLU"}
AROM = {"PHE", "TYR", "TRP"}
POLAR = {"SER", "THR", "ASN", "GLN", "TYR", "CYS", "ASP", "GLU", "LYS", "ARG", "HIS"}
PG_SET = {"PRO", "GLY"}
KD_HYDRO = {
    "ILE": 4.5, "VAL": 4.2, "LEU": 3.8, "PHE": 2.8, "CYS": 2.5, "MET": 1.9, "ALA": 1.8,
    "GLY": -0.4, "THR": -0.7, "SER": -0.8, "TRP": -0.9, "TYR": -1.3, "PRO": -1.6,
    "HIS": -3.2, "GLU": -3.5, "GLN": -3.5, "ASP": -3.5, "ASN": -3.5, "LYS": -3.9, "ARG": -4.5,
}
TEMPS = (320, 348, 379, 413, 450)
T_LEN = 320


class KeepAliveRangeFile(io.RawIOBase):
    def __init__(self, url, block_size=65536):
        self.block_size = block_size
        cur_url = url
        self.conn = None
        for _ in range(8):
            u = urllib.parse.urlparse(cur_url)
            conn = http.client.HTTPSConnection(u.netloc, timeout=20) if u.scheme == "https" else http.client.HTTPConnection(u.netloc, timeout=20)
            path = u.path + ("?" + u.query if u.query else "")
            conn.request("HEAD", path, headers={"User-Agent": "dpsa-mdcath/0.8"})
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
            self.u = u; self.path = path; self.conn = conn
            break
        if self.conn is None:
            raise RuntimeError("Too many redirects")
        self.pos = 0; self.bytes_read = 0; self.n_reqs = 0; self.cache = {}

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
                    self.conn.request("GET", self.path, headers={"Range": f"bytes={s}-{e}", "Connection": "keep-alive", "User-Agent": "dpsa-mdcath/0.8"})
                    resp = self.conn.getresponse()
                    data = resp.read()
                    if resp.status not in (200, 206):
                        raise RuntimeError(f"GET HTTP {resp.status}")
                    break
                except Exception:
                    self._reconnect()
                    if attempt == 3: raise
            self.bytes_read += len(data); self.n_reqs += 1; self.cache[bidx] = data
            if len(self.cache) > 128: self.cache.pop(next(iter(self.cache)))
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


def parse_pdb_ca(pdb_raw):
    pdb_str = pdb_raw.decode("utf-8", errors="ignore") if isinstance(pdb_raw, bytes) else str(pdb_raw)
    ca_idx, aa_seq = [], []
    atom_i = 0
    for line in pdb_str.splitlines():
        if line.startswith("ATOM  ") or line.startswith("HETATM"):
            if line[12:16].strip() == "CA":
                ca_idx.append(atom_i)
                aa_seq.append(line[17:20].strip().upper())
            atom_i += 1
    return np.array(ca_idx, dtype=np.int32), aa_seq


def dssp_row_to_hec(dssp_row):
    if dssp_row.dtype.kind in ("S", "O"):
        s = np.array([x.decode("utf-8", errors="ignore") if isinstance(x, bytes) else str(x) for x in dssp_row])
    else:
        s = dssp_row.astype(str)
    is_H = np.isin(s, ["H", "G", "I"]).astype(np.float32)
    is_E = np.isin(s, ["E", "B"]).astype(np.float32)
    is_C = (1.0 - np.clip(is_H + is_E, 0.0, 1.0)).astype(np.float32)
    return is_H, is_E, is_C


def compute_struct80(ref_ca_nm, aa_seq, is_H0, is_E0, is_C0, init_rg_nm):
    """80D Pure Crystal-Graph + Colored-Contact-Laplacian GNM + Sequence Biophysics Descriptor (ZERO Domain ID!)."""
    L = len(aa_seq)
    dmat = np.linalg.norm(ref_ca_nm[:, None, :] - ref_ca_nm[None, :, :], axis=-1)  # (L, L) nm

    # Contact adjacency: covalent backbone |i-j|=1 + native tertiary contacts (|i-j|>=4, r < 0.80 nm)
    nat_mask = (np.abs(np.arange(L)[:, None] - np.arange(L)[None, :]) >= 4) & (dmat < 0.80)
    cov_mask = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :]) == 1
    A = (nat_mask | cov_mask).astype(np.float64)
    deg_nat = nat_mask.sum(axis=1)  # tertiary contact degree per residue!

    # [0:20] Global AA composition
    aa_glob = np.zeros(20, dtype=np.float32)
    for a in aa_seq:
        if a in AA3_TO_IDX: aa_glob[AA3_TO_IDX[a]] += 1.0
    aa_glob /= max(1.0, L)

    # [20:40] Buried-Core AA composition (residues with >= median or >= 6 tertiary contacts)
    bur_thr = max(4.0, float(np.median(deg_nat)))
    bur_idx = [i for i in range(L) if deg_nat[i] >= bur_thr]
    aa_core = np.zeros(20, dtype=np.float32)
    for i in bur_idx:
        a = aa_seq[i]
        if a in AA3_TO_IDX: aa_core[AA3_TO_IDX[a]] += 1.0
    aa_core /= max(1.0, len(bur_idx))

    # Colored-Contact-Laplacian GNM Spectrum (Theorem 1 generalized to 3D proteins!)
    Lmat = np.diag(A.sum(axis=1)) - A
    evals, evecs = np.linalg.eigh(Lmat)
    # Moore-Penrose pseudoinverse L^+ (exact Bahar-Atilgan Gaussian Network Model!)
    inv_ev = np.where(evals > 1e-6, 1.0 / np.maximum(evals, 1e-6), 0.0)
    L_pinv = (evecs * inv_ev[None, :]) @ evecs.T
    gnm_diag = np.diag(L_pinv)
    lam2 = float(evals[1]) if L > 1 else 0.0
    lam3 = float(evals[2]) if L > 2 else 0.0
    lam5 = float(evals[4]) if L > 4 else 0.0
    lam_max = float(evals[-1]) if L > 0 else 0.0
    gnm_mean = float(np.mean(gnm_diag))
    gnm_max = float(np.max(gnm_diag))

    # Colored Laplacian susceptibilities (Hydrophobic core & Polar/Charge segregation!)
    hyd_vec = np.array([1.0 if a in HYDRO else 0.0 for a in aa_seq], dtype=np.float64)
    pol_vec = np.array([1.0 if a in POLAR else 0.0 for a in aa_seq], dtype=np.float64)
    dh = hyd_vec - hyd_vec.mean()
    dp = pol_vec - pol_vec.mean()
    lap_hyd = float((dh @ (L_pinv @ dh)) / max(1.0, L))
    lap_pol = float((dp @ (L_pinv @ dp)) / max(1.0, L))

    # Native contact order & range breakdown
    ii, jj = np.where(np.triu(nat_mask, k=4))
    n_c = len(ii)
    sep = np.abs(jj - ii) if n_c > 0 else np.array([0])
    rco = float(np.mean(sep) / L) if n_c > 0 else 0.05
    aco = float(np.mean(sep)) if n_c > 0 else 4.0
    c_short = float(np.sum((sep >= 4) & (sep < 12))) / L if n_c > 0 else 0.0
    c_med = float(np.sum((sep >= 12) & (sep < 24))) / L if n_c > 0 else 0.0
    c_long = float(np.sum(sep >= 24)) / L if n_c > 0 else 0.0

    # Secondary-structure & chemical contact densities
    if n_c > 0:
        hi, hj = is_H0[ii], is_H0[jj]
        ei, ej = is_E0[ii], is_E0[jj]
        ci, cj = is_C0[ii], is_C0[jj]
        c_hh = float(np.sum((hi > 0.5) & (hj > 0.5))) / L
        c_ee = float(np.sum((ei > 0.5) & (ej > 0.5))) / L
        c_he = float(np.sum(((hi > 0.5) & (ej > 0.5)) | ((ei > 0.5) & (hj > 0.5)))) / L
        c_cc = float(np.sum((ci > 0.5) & (cj > 0.5))) / L
        is_hyd = np.array([a in HYDRO for a in aa_seq])
        is_pos = np.array([a in POS_CH for a in aa_seq])
        is_neg = np.array([a in NEG_CH for a in aa_seq])
        is_aro = np.array([a in AROM for a in aa_seq])
        is_cys = np.array([a == "CYS" for a in aa_seq])
        c_hydhyd = float(np.sum(is_hyd[ii] & is_hyd[jj])) / L
        c_salt = float(np.sum((is_pos[ii] & is_neg[jj]) | (is_neg[ii] & is_pos[jj]))) / L
        c_ss_cys = float(np.sum(is_cys[ii] & is_cys[jj] & (dmat[ii, jj] < 0.70))) / max(1.0, L / 50.0)
        c_arom = float(np.sum(is_aro[ii] & is_aro[jj])) / L
    else:
        c_hh = c_ee = c_he = c_cc = c_hydhyd = c_salt = c_ss_cys = c_arom = 0.0

    # Sequence physicochemical averages
    kd_mean = float(np.mean([KD_HYDRO.get(a, 0.0) for a in aa_seq])) / 4.5
    pos_f = sum(1 for a in aa_seq if a in POS_CH) / L
    neg_f = sum(1 for a in aa_seq if a in NEG_CH) / L
    net_ch = pos_f - neg_f
    tot_ch = pos_f + neg_f
    arom_f = sum(1 for a in aa_seq if a in AROM) / L
    pg_f = sum(1 for a in aa_seq if a in PG_SET) / L

    # Shape asphericity kappa^2 from gyration tensor of crystal CA + end-to-end / Rg0
    ca_c = ref_ca_nm - ref_ca_nm.mean(0, keepdims=True)
    gyr_t = (ca_c.T @ ca_c) / L
    gev = np.sort(np.maximum(np.linalg.eigvalsh(gyr_t), 1e-8))
    tr_g = float(gev.sum())
    kappa2 = float(1.0 - 3.0 * (gev[0]*gev[1] + gev[1]*gev[2] + gev[0]*gev[2]) / max(tr_g*tr_g, 1e-8))
    d_end0 = float(np.linalg.norm(ref_ca_nm[0] - ref_ca_nm[-1])) / max(0.3, init_rg_nm)

    # N-term, core, C-term secondary structure density
    thirds = np.linspace(0, L, 4).astype(int)
    ss_tri = [float((is_H0[thirds[k]:max(thirds[k]+1, thirds[k+1])] + is_E0[thirds[k]:max(thirds[k]+1, thirds[k+1])]).mean()) for k in range(3)]

    gnm16 = np.array([
        math.log(L) / 5.0, (L ** (1.0/3.0)) / 6.0, (L ** 0.588) / 20.0,
        init_rg_nm, init_rg_nm / (L ** (1.0/3.0)), n_c / float(L),
        rco, aco / 50.0, lam2, lam3, lam5, lam_max / 20.0,
        min(gnm_mean, 10.0), min(gnm_max, 25.0), min(lap_hyd, 5.0), min(lap_pol, 5.0),
    ], dtype=np.float32)

    chem16 = np.array([
        c_short, c_med, c_long, c_hh, c_ee, c_he, c_cc,
        c_hydhyd, c_salt, c_ss_cys, c_arom,
        kd_mean, net_ch, tot_ch, arom_f, pg_f,
    ], dtype=np.float32)

    shape8 = np.array([
        float(is_H0.mean()), float(is_E0.mean()), float(is_C0.mean()),
        ss_tri[0], ss_tri[1], ss_tri[2], kappa2, d_end0,
    ], dtype=np.float32)

    s80 = np.concatenate([aa_glob, aa_core, gnm16, chem16, shape8]).astype(np.float32)
    s80 = np.nan_to_num(s80, nan=0.0, posinf=10.0, neginf=-10.0)
    return s80


def extract_one(dom):
    url = f"https://huggingface.co/datasets/compsciencelab/mdCATH/resolve/main/data/mdcath_dataset_{dom}.h5"
    for retry in range(2):
        hf = None
        try:
            hf = KeepAliveRangeFile(url, block_size=65536)
            with h5py.File(hf, "r") as f:
                k = list(f.keys())[0]; g = f[k]
                n_res = int(g.attrs["numResidues"])
                n_atoms = int(g.attrs["numProteinAtoms"])
                if n_res < 40:
                    return (dom, "skip_short", None)
                ca_idx, aa_seq = parse_pdb_ca(g["pdbProteinAtoms"][()])
                if len(ca_idx) != n_res:
                    return (dom, "skip_ca_mismatch", None)

                # Crystal frame 0 coords + crystal frame 0 DSSP
                raw0 = g["320"]["0"]["coords"][0][ca_idx].astype(np.float32)
                adj_raw = float(np.linalg.norm(raw0[1:] - raw0[:-1], axis=-1).mean())
                raw_scale = 0.1 if adj_raw > 1.5 else 1.0  # Angstrom -> nm
                ref_ca_nm = raw0 * raw_scale
                is_H0, is_E0, is_C0 = dssp_row_to_hec(g["320"]["0"]["dssp"][0])
                if len(is_H0) != n_res:
                    return (dom, "skip_dssp_mismatch", None)

                trajs = []
                temps_seen = set()
                rg0_list = []
                for Tv in TEMPS:
                    ts = str(Tv)
                    if ts not in g: continue
                    for rep_i in range(5):
                        rs = str(rep_i)
                        if rs not in g[ts]: continue
                        rgp = g[ts][rs]
                        rmsd = rgp["rmsd"][:].astype(np.float32)
                        gyr = rgp["gyrationRadius"][:].astype(np.float32)
                        rmsf = rgp["rmsf"][:].astype(np.float32)
                        if len(rmsd) < T_LEN or len(gyr) < T_LEN:
                            continue
                        rmsd = rmsd[:T_LEN]; gyr = gyr[:T_LEN]
                        if not (np.isfinite(rmsd).all() and np.isfinite(gyr).all() and np.isfinite(rmsf).all()):
                            continue
                        if Tv == 320:
                            rg0_list.append(float(gyr[:5].mean()))
                        # 8D RMSF summary
                        L_r = len(rmsf); t3 = max(1, L_r // 3)
                        core_m = max(1e-3, float(rmsf[t3:2*t3].mean()))
                        rmsf_s = np.array([
                            float(rmsf.mean()), float(rmsf.std()), float(np.median(rmsf)),
                            float(np.percentile(rmsf, 75)), float(np.percentile(rmsf, 90)),
                            float(rmsf.max()), float(rmsf[:t3].mean()) / core_m, float(rmsf[2*t3:].mean()) / core_m
                        ], dtype=np.float32)
                        trajs.append((Tv, rep_i, rmsd, gyr, rmsf_s))
                        temps_seen.add(Tv)

                if len(temps_seen) < 5 or len(trajs) < 20:
                    return (dom, "skip_incomplete", None)

                init_rg_nm = float(np.mean(rg0_list)) if rg0_list else float(trajs[0][3][:5].mean())
                # Guard unit consistency: if gyrationRadius is in Å (> 4.0 for small proteins? Wait: mdCATH rmsd & gyr are in nm! Let's check!)
                # Note: in mdCATH 1a02F00 (53 AA), ref_ca_nm Rg is ~1.1 nm; check ratio vs ref_ca_nm!
                ca_rg_nm = float(np.sqrt(np.mean(np.sum((ref_ca_nm - ref_ca_nm.mean(0))**2, axis=-1))))
                if init_rg_nm > 3.5 * ca_rg_nm:
                    # Convert Å -> nm if any file stored Å
                    init_rg_nm *= 0.1
                    trajs = [(Tv, ri, r*0.1, gy*0.1, rs) for (Tv, ri, r, gy, rs) in trajs]

                s80 = compute_struct80(ref_ca_nm, aa_seq, is_H0, is_E0, is_C0, init_rg_nm)
                fH0, fE0 = float(is_H0.mean()), float(is_E0.mean())
                fold_cls = "all-alpha" if (fH0 > 0.35 and fE0 < 0.12) else (
                    "all-beta" if (fE0 > 0.20 and fH0 < 0.18) else (
                    "few-ss" if (fH0 + fE0 < 0.25) else "alpha/beta"))
                seq1 = "".join(AA3_TO_1.get(a, "X") for a in aa_seq)
                payload = {
                    "dom": dom, "seq": seq1, "n_res": n_res, "n_atoms": n_atoms,
                    "fold": fold_cls, "rg0_nm": init_rg_nm, "struct80": s80,
                    "trajs": trajs, "read_mb": hf.bytes_read / 1e6, "full_mb": hf.size / 1e6,
                }
                return (dom, "ok", payload)
        except Exception as e:
            if retry == 1:
                return (dom, f"err:{str(e)[:80]}", None)
            time.sleep(0.5)
        finally:
            if hf is not None: hf.close()


def main():
    out_dir = "./data/mdcath4704/shards"
    os.makedirs(out_dir, exist_ok=True)
    doms = [x.strip() for x in open("./data/mdcath4704/mdCATH_domains.txt") if x.strip()]
    rng = np.random.default_rng(42)
    order = rng.permutation(len(doms))
    doms_shuf = [doms[i] for i in order]

    shard_size = 500
    n_shards = math.ceil(len(doms_shuf) / shard_size)
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    max_shards = int(sys.argv[2]) if len(sys.argv) > 2 else n_shards
    print(f"=== mdCATH-5398 Sharded Streamer: {len(doms_shuf)} domains -> {n_shards} shards (running {max_shards}) | workers={workers} ===", flush=True)

    t_global = time.time()
    total_ok = 0
    for sh_i in range(min(n_shards, max_shards)):
        sh_path = os.path.join(out_dir, f"mdcath_shard_{sh_i:02d}.npz")
        if os.path.exists(sh_path):
            z = np.load(sh_path)
            n_d = len(z["dom_names"])
            total_ok += n_d
            print(f"[Shard {sh_i:02d}] CACHED ({n_d} domains, {len(z['dom_id'])} trajs)", flush=True)
            continue

        batch = doms_shuf[sh_i * shard_size : (sh_i + 1) * shard_size]
        t0 = time.time()
        all_rmsd, all_rg, all_rmsf = [], [], []
        all_dom_id, all_temp, all_rep = [], [], []
        d_names, d_seqs, d_nres, d_natoms, d_folds, d_rg0, d_s80 = [], [], [], [], [], [], []
        skips = 0; errs = 0; r_mb = 0.0; f_mb = 0.0

        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(extract_one, d): d for d in batch}
            done_n = 0
            for fu in as_completed(futs):
                done_n += 1
                dom, status, pl = fu.result()
                if status == "ok":
                    local_d = len(d_names)
                    d_names.append(pl["dom"]); d_seqs.append(pl["seq"])
                    d_nres.append(pl["n_res"]); d_natoms.append(pl["n_atoms"])
                    d_folds.append(pl["fold"]); d_rg0.append(pl["rg0_nm"]); d_s80.append(pl["struct80"])
                    r_mb += pl["read_mb"]; f_mb += pl["full_mb"]
                    for Tv, rep_i, rmsd, gyr, rmsf_s in pl["trajs"]:
                        all_dom_id.append(local_d); all_temp.append(Tv); all_rep.append(rep_i)
                        all_rmsd.append(rmsd); all_rg.append(gyr); all_rmsf.append(rmsf_s)
                elif status.startswith("skip"):
                    skips += 1
                else:
                    errs += 1
                if done_n % 100 == 0 or done_n == len(batch):
                    el = time.time() - t0
                    print(f"  [Shard {sh_i:02d}] {done_n:3d}/{len(batch)} | ok={len(d_names)} skip={skips} err={errs} | {el:.1f}s ({done_n/el*60:.0f} dom/min) | read={r_mb/1e3:.2f}/{f_mb/1e3:.1f}GB", flush=True)

        np.savez_compressed(
            sh_path,
            rmsd=np.stack(all_rmsd, axis=0),
            rg=np.stack(all_rg, axis=0),
            rmsf_stats=np.stack(all_rmsf, axis=0),
            dom_id=np.array(all_dom_id, dtype=np.int32),
            temp_K=np.array(all_temp, dtype=np.float32),
            rep_id=np.array(all_rep, dtype=np.int32),
            dom_names=np.array(d_names),
            dom_seqs=np.array(d_seqs),
            dom_nres=np.array(d_nres, dtype=np.int32),
            dom_natoms=np.array(d_natoms, dtype=np.int32),
            dom_folds=np.array(d_folds),
            dom_rg0_nm=np.array(d_rg0, dtype=np.float32),
            dom_struct80=np.stack(d_s80, axis=0),
        )
        total_ok += len(d_names)
        print(f"==> SAVED {sh_path}: {len(d_names)} domains, {len(all_rmsd)} trajs ({os.path.getsize(sh_path)/1e6:.1f} MB) | cumulative={total_ok} domains | total_elapsed={(time.time()-t_global)/60:.1f} min!", flush=True)

    print(f"\nALL DONE! Total valid full-length mdCATH domains extracted: {total_ok} in {(time.time()-t_global)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()

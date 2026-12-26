# DPSA Reproducibility Benchmark Script (portable paths; set working directory or override ./data paths)
"""Merge all extracted mdCATH shards into a single clean benchmark dataset with strict zero-homolog 500-protein holdout."""
import os, glob, json, time
import numpy as np

def main():
    base = "./data/mdcath4704"
    shard_files = sorted(glob.glob(os.path.join(base, "shards", "mdcath_shard_*.npz")))
    print(f"Found {len(shard_files)} shard files", flush=True)
    assert len(shard_files) > 0

    cath_map = {}
    cath_json = os.path.join(base, "mdcath_cath_superfamilies.json")
    if os.path.exists(cath_json):
        cath_map = json.load(open(cath_json))

    rmsd_l, rg_l, rmsf_l, dom_id_l, temp_l, rep_l = [], [], [], [], [], []
    d_names, d_seqs, d_nres, d_natoms, d_folds, d_rg0, d_s80 = [], [], [], [], [], [], []
    dom_offset = 0
    seen_names = set()

    for sf in shard_files:
        z = np.load(sf)
        names = [str(x) for x in z["dom_names"]]
        # Deduplicate just in case
        keep_doms = [i for i, nm in enumerate(names) if nm not in seen_names]
        remap = {old_i: dom_offset + new_i for new_i, old_i in enumerate(keep_doms)}
        for old_i in keep_doms:
            seen_names.add(names[old_i])
            d_names.append(names[old_i])
            d_seqs.append(str(z["dom_seqs"][old_i]))
            d_nres.append(int(z["dom_nres"][old_i]))
            d_natoms.append(int(z["dom_natoms"][old_i]))
            d_folds.append(str(z["dom_folds"][old_i]))
            d_rg0.append(float(z["dom_rg0_nm"][old_i]))
            d_s80.append(z["dom_struct80"][old_i])
        did_old = z["dom_id"]
        t_mask = np.array([int(d) in remap for d in did_old])
        new_did = np.array([remap[int(d)] for d in did_old[t_mask]], dtype=np.int32)
        rmsd_l.append(z["rmsd"][t_mask].astype(np.float32))
        rg_l.append(z["rg"][t_mask].astype(np.float32))
        rmsf_l.append(z["rmsf_stats"][t_mask].astype(np.float32))
        dom_id_l.append(new_did)
        temp_l.append(z["temp_K"][t_mask].astype(np.float32))
        rep_l.append(z["rep_id"][t_mask].astype(np.int32))
        dom_offset += len(keep_doms)

    rmsd = np.concatenate(rmsd_l, axis=0)
    rg = np.concatenate(rg_l, axis=0)
    rmsf_stats = np.concatenate(rmsf_l, axis=0)
    dom_id = np.concatenate(dom_id_l, axis=0)
    temp_K = np.concatenate(temp_l, axis=0)
    rep_id = np.concatenate(rep_l, axis=0)
    dom_nres = np.array(d_nres, dtype=np.int32)
    dom_natoms = np.array(d_natoms, dtype=np.int32)
    dom_rg0_nm = np.array(d_rg0, dtype=np.float32)
    dom_struct80 = np.stack(d_s80, axis=0).astype(np.float32)
    n_doms = len(d_names)

    # Strict Zero-Homolog Stratified Unseen Protein Holdout (~10%, capped at 500 unseen domains!):
    # Group by PDB 4-char code AND CATH H-superfamily (where known) so NO two domains from the same PDB or same CATH H-superfamily split across train/test!
    n_unseen_target = min(500, max(50, int(0.10 * n_doms)))
    # Build connected components of PDB4 + CATH H-superfamily
    parent = list(range(n_doms))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[ra] = rb

    pdb4_first = {}; cath_first = {}
    for i, nm in enumerate(d_names):
        p4 = nm[:4].lower()
        if p4 in pdb4_first: union(i, pdb4_first[p4])
        else: pdb4_first[p4] = i
        if nm in cath_map:
            h_id = cath_map[nm]["CATH"]
            if h_id in cath_first: union(i, cath_first[h_id])
            else: cath_first[h_id] = i

    clusters = {}
    for i in range(n_doms):
        clusters.setdefault(find(i), []).append(i)
    # Sort clusters deterministically by fold class of representative & shuffle with seed 2026
    rng = np.random.default_rng(2026)
    cl_list = list(clusters.values())
    perm = rng.permutation(len(cl_list))
    cl_list = [cl_list[i] for i in perm]

    # Pick stratified clusters until reaching n_unseen_target (prefer small/medium clusters so fold balance is exact!)
    fold_types = sorted(set(d_folds))
    fold_quotas = {fc: int(round(n_unseen_target * sum(1 for x in d_folds if x == fc) / n_doms)) for fc in fold_types}
    fold_counts = {fc: 0 for fc in fold_types}
    unseen_mask = np.zeros(n_doms, dtype=bool)
    for cl in cl_list:
        if unseen_mask.sum() >= n_unseen_target:
            break
        if len(cl) > 15:
            continue
        fc = d_folds[cl[0]]
        if fold_counts[fc] < fold_quotas[fc]:
            for idx in cl:
                unseen_mask[idx] = True
                fold_counts[d_folds[idx]] += 1
    # Top up if needed
    for cl in cl_list:
        if unseen_mask.sum() >= n_unseen_target:
            break
        if not unseen_mask[cl[0]] and len(cl) <= 10:
            for idx in cl:
                unseen_mask[idx] = True

    unseen_idx = np.where(unseen_mask)[0].astype(np.int32)
    seen_idx = np.where(~unseen_mask)[0].astype(np.int32)

    # Verify ZERO PDB4 and ZERO CATH H-superfamily leakage!
    tr_p4 = set(d_names[i][:4].lower() for i in seen_idx)
    te_p4 = set(d_names[i][:4].lower() for i in unseen_idx)
    tr_h = set(cath_map[d_names[i]]["CATH"] for i in seen_idx if d_names[i] in cath_map)
    te_h = set(cath_map[d_names[i]]["CATH"] for i in unseen_idx if d_names[i] in cath_map)
    assert len(tr_p4 & te_p4) == 0, "PDB4 leak!"
    assert len(tr_h & te_h) == 0, "CATH H-superfamily leak!"

    out_path = os.path.join(base, f"mdcath_{n_doms}_full.npz")
    np.savez(
        out_path,
        rmsd=rmsd, rg=rg, rmsf_stats=rmsf_stats,
        dom_id=dom_id, temp_K=temp_K, rep_id=rep_id,
        dom_names=np.array(d_names), dom_seqs=np.array(d_seqs),
        dom_nres=dom_nres, dom_natoms=dom_natoms,
        dom_folds=np.array(d_folds), dom_rg0_nm=dom_rg0_nm,
        dom_struct80=dom_struct80,
        seen_dom_idx=seen_idx, unseen_dom_idx=unseen_idx,
    )
    print(f"=== MERGED {out_path} ({os.path.getsize(out_path)/1e6:.1f} MB) ===", flush=True)
    print(f"  Total Domains: {n_doms} (Train/Seen: {len(seen_idx)}, Unseen Held-Out: {len(unseen_idx)})", flush=True)
    print(f"  Total Trajectories: {len(rmsd):,} ({len(rmsd)*rmsd.shape[1]:,} frames!)", flush=True)
    print(f"  Length Range: {dom_nres.min()}–{dom_nres.max()} AA (median {int(np.median(dom_nres))} AA), Atoms: {dom_natoms.min()}–{dom_natoms.max()}", flush=True)
    print(f"  Folds (All):    { {fc: sum(1 for x in d_folds if x==fc) for fc in fold_types} }", flush=True)
    print(f"  Folds (Unseen): { {fc: sum(1 for i in unseen_idx if d_folds[i]==fc) for fc in fold_types} }", flush=True)
    print(f"  ZERO PDB4 overlap ({len(tr_p4 & te_p4)}) | ZERO CATH H-Superfamily overlap ({len(tr_h & te_h)})!", flush=True)

if __name__ == "__main__":
    main()

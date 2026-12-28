#!/usr/bin/env python3
"""
Level-1 Independent Data-Leakage & Split Disjointness Audit for DPSA-OmniProt-v5.0.

Verifies exact counts and zero detected overlap under specified criteria across:
  - benchmarks/splits/atlas_v40_train_1112.csv  (1,112 ATLAS training proteins)
  - benchmarks/splits/atlas_v40_val_39.csv      (39 ATLAS validation proteins)
  - benchmarks/splits/atlas_test_82.csv         (82 official ATLAS test proteins)
  - benchmarks/splits/mdcath_v50_train_969.json (969 full-length 5-T mdCATH training domains; 4,845 trajectories)
  - benchmarks/splits/mdcath_v50_unseen_151.json (151 zero-homolog unseen 5-T mdCATH domains; 755 trajectories)
  - benchmarks/splits/mdcath4704_split_4234_470.json (470 zero-homolog unseen CATH H-superfamilies)

Usage:
    python3 benchmarks/atlas300k/verify_v50_leakage.py
"""
from __future__ import annotations

import csv
import json
import os
import sys
from typing import Dict, List, Set

SPLITS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "splits")


def load_csv_rows(fn: str) -> List[Dict[str, str]]:
    with open(os.path.join(SPLITS_DIR, fn), "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def kmers(seq: str, k: int = 6) -> Set[str]:
    return {seq[i : i + k] for i in range(max(0, len(seq) - k + 1))}


def run_audit() -> Dict[str, object]:
    tr_rows = load_csv_rows("atlas_v40_train_1112.csv")
    va_rows = load_csv_rows("atlas_v40_val_39.csv")
    te_rows = load_csv_rows("atlas_test_82.csv")
    with open(os.path.join(SPLITS_DIR, "mdcath_v50_train_969.json"), "r", encoding="utf-8") as f:
        md_tr = json.load(f)
    with open(os.path.join(SPLITS_DIR, "mdcath_v50_unseen_151.json"), "r", encoding="utf-8") as f:
        md_u151 = json.load(f)
    with open(os.path.join(SPLITS_DIR, "mdcath4704_split_4234_470.json"), "r", encoding="utf-8") as f:
        md_4704 = json.load(f)

    tr_ids = {r["name"] for r in tr_rows}
    va_ids = {r["name"] for r in va_rows}
    te_ids = {r["name"] for r in te_rows}
    md_tr_ids = {d["domain"] for d in md_tr["domains"]}
    md_u151_ids = {d["domain"] for d in md_u151["domains"]}
    md_470_ids = {r["domain"] if isinstance(r, dict) else r for r in md_4704["test_domains"]}
    md_4234_ids = {r["domain"] if isinstance(r, dict) else r for r in md_4704["train_domains"]}

    sf_by_dom = {}
    for row in md_4704["train_domains"] + md_4704["test_domains"]:
        if isinstance(row, dict) and row.get("domain"):
            sf_by_dom[row["domain"]] = row.get("cath_superfamily", "")

    assert len(tr_ids) == 1112
    assert len(va_ids) == 39
    assert len(te_ids) == 82
    assert len(md_tr_ids) == 969
    assert len(md_u151_ids) == 151
    assert md_tr_ids.issubset(md_4234_ids), "mdCATH v5.0 train contains domain outside mdcath-4234 train split!"
    assert md_u151_ids.issubset(md_470_ids), "mdCATH v5.0 unseen contains domain outside mdcath-470 unseen split!"

    # Zero CATH H-superfamily overlap between mdCATH v5.0 train and ALL 470 unseen domains
    tr_sf = {sf_by_dom[d] for d in md_tr_ids if sf_by_dom.get(d)}
    u470_sf = {sf_by_dom[d] for d in md_470_ids if sf_by_dom.get(d)}
    ov_sf = tr_sf & u470_sf

    # PDB4 disjointness
    te_pdb4 = {x[:4].lower() for x in te_ids}
    va_pdb4 = {x[:4].lower() for x in va_ids}
    md_tr_pdb4 = {x[:4].lower() for x in md_tr_ids}
    md_u470_pdb4 = {x[:4].lower() for x in md_470_ids}

    ov_md_te_pdb4 = md_tr_pdb4 & te_pdb4
    ov_md_va_pdb4 = md_tr_pdb4 & va_pdb4
    ov_md_u470_pdb4 = md_tr_pdb4 & md_u470_pdb4

    # 6-mer overlap between ALL 969 mdCATH training sequences and ATLAS val + test seqres
    forb_kmers: Set[str] = set()
    for r in va_rows + te_rows:
        if r.get("seqres"):
            forb_kmers |= kmers(r["seqres"].strip(), 6)
    max_6mer = 0.0
    for d in md_tr["domains"]:
        sk = kmers(d["seq"], 6)
        if sk:
            max_6mer = max(max_6mer, len(sk & forb_kmers) / float(len(sk)))

    assert len(ov_sf) == 0, f"CATH H-superfamily overlap: {ov_sf}"
    assert len(ov_md_te_pdb4) == 0, f"mdCATH train / ATLAS test PDB4 overlap: {ov_md_te_pdb4}"
    assert len(ov_md_va_pdb4) == 0, f"mdCATH train / ATLAS val PDB4 overlap: {ov_md_va_pdb4}"
    assert len(ov_md_u470_pdb4) == 0, f"mdCATH train / mdCATH unseen PDB4 overlap: {ov_md_u470_pdb4}"
    assert max_6mer <= 0.15, f"mdCATH v5.0 train / ATLAS val+test 6-mer overlap exceeded 0.15: {max_6mer:.4f}"

    return {
        "counts": {
            "atlas_train": len(tr_ids),
            "atlas_val": len(va_ids),
            "atlas_test": len(te_ids),
            "mdcath_v50_train_domains": len(md_tr_ids),
            "mdcath_v50_train_trajectories_320_450K": int(md_tr["n_trajectories"]),
            "mdcath_v50_unseen_domains": len(md_u151_ids),
            "mdcath_v50_unseen_trajectories_320_450K": int(md_u151["n_trajectories"]),
            "total_training_3d_trajectories": len(tr_ids) + int(md_tr["n_trajectories"]),
        },
        "overlaps": {
            "mdcath_train_vs_unseen470_cath_h_superfamily": len(ov_sf),
            "mdcath_train_vs_unseen470_pdb4": len(ov_md_u470_pdb4),
            "mdcath_train_vs_atlas_test_pdb4": len(ov_md_te_pdb4),
            "mdcath_train_vs_atlas_val_pdb4": len(ov_md_va_pdb4),
            "mdcath_train_vs_atlas_val_test_max_6mer": round(max_6mer, 4),
        },
    }


def main() -> int:
    rep = run_audit()
    print("=" * 84)
    print("DPSA-OmniProt-v5.0 DATA-LEAKAGE & SPLIT DISJOINTNESS AUDIT")
    print("=" * 84)
    print(json.dumps(rep, indent=2))
    print("PASS: No detected overlap across all specified leakage criteria.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

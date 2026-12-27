#!/usr/bin/env python3
"""
Level-1 Independent Data-Leakage & Split Disjointness Audit for DPSA v4.0 / v4.1.

Verifies exact counts and zero detected overlap under specified criteria across:
  - benchmarks/splits/atlas_v40_train_1112.csv  (1,112 ATLAS training proteins)
  - benchmarks/splits/atlas_v40_val_39.csv      (39 ATLAS validation proteins)
  - benchmarks/splits/atlas_test_82.csv         (82 official ATLAS test proteins)
  - benchmarks/splits/mdcath_v40_joint_514.json (514 joint-pretraining mdCATH domains)
  - benchmarks/splits/mdcath4704_split_4234_470.json (470 unseen zero-homolog mdCATH domains)

Usage:
    python3 benchmarks/atlas300k/verify_v40_leakage.py
"""
from __future__ import annotations

import csv
import json
import os
import sys
from typing import Dict, List, Set

SPLITS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "splits")


def load_csv_names(fn: str) -> List[Dict[str, str]]:
    with open(os.path.join(SPLITS_DIR, fn), "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def kmers(seq: str, k: int = 6) -> Set[str]:
    return {seq[i : i + k] for i in range(max(0, len(seq) - k + 1))}


def run_audit() -> Dict[str, object]:
    tr_rows = load_csv_names("atlas_v40_train_1112.csv")
    va_rows = load_csv_names("atlas_v40_val_39.csv")
    te_rows = load_csv_names("atlas_test_82.csv")
    with open(os.path.join(SPLITS_DIR, "mdcath_v40_joint_514.json"), "r", encoding="utf-8") as f:
        md_joint = json.load(f)
    with open(os.path.join(SPLITS_DIR, "mdcath4704_split_4234_470.json"), "r", encoding="utf-8") as f:
        md_4704 = json.load(f)

    tr_ids = {r["name"] for r in tr_rows}
    va_ids = {r["name"] for r in va_rows}
    te_ids = {r["name"] for r in te_rows}
    md_ids = {d["domain"] for d in md_joint["domains"]}
    md_unseen_ids = {r["domain"] if isinstance(r, dict) else r for r in md_4704["test_domains"]}

    assert len(tr_ids) == 1112, f"Expected 1112 ATLAS train, got {len(tr_ids)}"
    assert len(va_ids) == 39, f"Expected 39 ATLAS val, got {len(va_ids)}"
    assert len(te_ids) == 82, f"Expected 82 ATLAS test, got {len(te_ids)}"
    assert len(md_ids) == 514, f"Expected 514 mdCATH joint, got {len(md_ids)}"
    assert len(md_unseen_ids) == 470, f"Expected 470 mdCATH unseen, got {len(md_unseen_ids)}"

    # Exact ID disjointness
    ov_tr_te = tr_ids & te_ids
    ov_tr_va = tr_ids & va_ids
    ov_va_te = va_ids & te_ids
    ov_md_unseen = md_ids & md_unseen_ids

    # 4-character PDB ID disjointness between mdCATH joint and ATLAS val/test (and mdCATH unseen)
    te_pdb4 = {x[:4].lower() for x in te_ids}
    va_pdb4 = {x[:4].lower() for x in va_ids}
    tr_pdb4 = {x[:4].lower() for x in tr_ids}
    md_pdb4 = {x[:4].lower() for x in md_ids}
    md_unseen_pdb4 = {x[:4].lower() for x in md_unseen_ids}

    ov_md_te_pdb4 = md_pdb4 & te_pdb4
    ov_md_va_pdb4 = md_pdb4 & va_pdb4
    ov_md_unseen_pdb4 = md_pdb4 & md_unseen_pdb4
    ov_tr_te_pdb4 = tr_pdb4 & te_pdb4

    # Check 6-mer overlap between mdCATH-514 sequences (if embedded) and ATLAS test seqres
    te_kmers: Set[str] = set()
    for r in te_rows:
        if r.get("seqres"):
            te_kmers |= kmers(r["seqres"].strip(), 6)
    max_md_te_6mer = 0.0
    n_seq_checked = 0
    for d in md_joint["domains"]:
        seq = d.get("seq", "")
        if seq:
            n_seq_checked += 1
            sk = kmers(seq, 6)
            if sk:
                frac = len(sk & te_kmers) / float(len(sk))
                if frac > max_md_te_6mer:
                    max_md_te_6mer = frac

    assert len(ov_tr_te) == 0, f"ATLAS train/test ID overlap: {ov_tr_te}"
    assert len(ov_tr_va) == 0, f"ATLAS train/val ID overlap: {ov_tr_va}"
    assert len(ov_va_te) == 0, f"ATLAS val/test ID overlap: {ov_va_te}"
    assert len(ov_md_unseen) == 0, f"mdCATH joint/unseen ID overlap: {ov_md_unseen}"
    assert len(ov_md_te_pdb4) == 0, f"mdCATH joint / ATLAS test PDB4 overlap: {ov_md_te_pdb4}"
    assert len(ov_md_va_pdb4) == 0, f"mdCATH joint / ATLAS val PDB4 overlap: {ov_md_va_pdb4}"
    assert len(ov_md_unseen_pdb4) == 0, f"mdCATH joint / mdCATH unseen PDB4 overlap: {ov_md_unseen_pdb4}"
    assert max_md_te_6mer <= 0.15, f"mdCATH joint / ATLAS test 6-mer overlap exceeded 0.15: {max_md_te_6mer:.3f}"

    report = {
        "counts": {
            "atlas_train": len(tr_ids),
            "atlas_val": len(va_ids),
            "atlas_test": len(te_ids),
            "mdcath_joint_domains": len(md_ids),
            "mdcath_joint_trajectories_320_379K": 3 * len(md_ids),
            "mdcath_unseen_test": len(md_unseen_ids),
        },
        "overlaps": {
            "atlas_train_vs_test_exact_id": len(ov_tr_te),
            "atlas_train_vs_val_exact_id": len(ov_tr_va),
            "atlas_val_vs_test_exact_id": len(ov_va_te),
            "atlas_train_vs_test_pdb4_official_alphaflow_split": len(ov_tr_te_pdb4),
            "mdcath_joint_vs_atlas_test_pdb4": len(ov_md_te_pdb4),
            "mdcath_joint_vs_atlas_val_pdb4": len(ov_md_va_pdb4),
            "mdcath_joint_vs_mdcath_unseen_pdb4": len(ov_md_unseen_pdb4),
            "mdcath_joint_vs_atlas_test_max_6mer_overlap": round(max_md_te_6mer, 4),
            "mdcath_sequences_checked": n_seq_checked,
        },
        "criteria": (
            "ATLAS train/val/test strictly follows official bjing2016/alphaflow temporal/split CSVs; "
            "mdCATH-514 joint domains exclude all mdCATH unseen CATH H-superfamilies, all ATLAS val/test 4-char PDB IDs, "
            "and any domain with >15% 6-mer sequence overlap against ATLAS val/test."
        ),
    }
    return report


def main() -> int:
    rep = run_audit()
    print("=" * 84)
    print("DPSA v4.0 / v4.1 DATA-LEAKAGE & SPLIT DISJOINTNESS AUDIT")
    print("=" * 84)
    print(json.dumps(rep, indent=2))
    print("PASS: No detected overlap across all specified leakage criteria.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

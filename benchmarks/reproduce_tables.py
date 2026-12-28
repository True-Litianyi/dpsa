#!/usr/bin/env python3
"""Zero-GPU reproducibility verifier for all DPSA headline tables and splits.

Reads the committed zero-homolog mdCATH-4704 split manifest and raw experiment
JSON logs under ``benchmarks/results/``, recomputes every headline metric and
3-seed ``Mean ± Std`` reported in ``README.md``, ``REPORT.md``, and the PDF
technical report, and executes strict numeric assertions.

Usage:
    python3 benchmarks/reproduce_tables.py
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT, "results")
SPLIT_PATH = os.path.join(ROOT, "splits", "mdcath4704_split_4234_470.json")


def load_json(name: str) -> Dict[str, Any]:
    path = os.path.join(RESULTS_DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def mean_std(vals: List[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=0))


def fmt_ms(vals: List[float], digits: int = 3) -> str:
    m, s = mean_std(vals)
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def verify_split() -> None:
    print("=" * 88)
    print("1. VERIFYING ZERO-HOMOLOG mdCATH-4704 SPLIT MANIFEST")
    print("=" * 88)
    with open(SPLIT_PATH, "r", encoding="utf-8") as f:
        sp = json.load(f)
    train_rows = sp["train_domains"]
    test_rows = sp["test_domains"]
    train_doms = [r["domain"] if isinstance(r, dict) else r for r in train_rows]
    test_doms = [r["domain"] if isinstance(r, dict) else r for r in test_rows]

    assert len(train_doms) == 4234, f"Expected 4234 train domains, got {len(train_doms)}"
    assert len(test_doms) == 470, f"Expected 470 test domains, got {len(test_doms)}"
    assert len(set(train_doms) & set(test_doms)) == 0, "Exact domain overlap detected!"

    train_pdb4 = {d[:4].lower() for d in train_doms}
    test_pdb4 = {d[:4].lower() for d in test_doms}
    pdb4_ov = len(train_pdb4 & test_pdb4)
    assert pdb4_ov == 0, f"Expected 0 PDB4 overlap, got {pdb4_ov}"

    train_sf = {r["cath_superfamily"] for r in train_rows if isinstance(r, dict) and r.get("cath_superfamily")}
    test_sf = {r["cath_superfamily"] for r in test_rows if isinstance(r, dict) and r.get("cath_superfamily")}
    sf_ov = len(train_sf & test_sf)
    assert sf_ov == 0, f"Expected 0 CATH H-superfamily overlap, got {sf_ov}"

    print(
        f"PASS: total={len(train_doms)+len(test_doms)} "
        f"(train={len(train_doms)}, unseen_test={len(test_doms)}), "
        f"pdb4_overlap={pdb4_ov}, cath_h_superfamily_overlap={sf_ov}"
    )


def verify_mdcath4704_main() -> None:
    print("\n" + "=" * 88)
    print("2. TABLE 1: mdCATH-4704 (4,234 TRAIN / 470 ZERO-HOMOLOG UNSEEN, 30K MATCHED BUDGET)")
    print("=" * 88)
    tdb = load_json("v10_thermodb_gmm_3seeds.json")
    gmm = load_json("v10_gmm_ablations.json")
    aud_a = load_json("b7_audit_matched30k_a.json")
    aud_b = load_json("b7_audit_matched30k_b_mc1.json")
    w1_dit = load_json("b7_wave1_dit_autoreg.json")["models"]
    w2_edm = load_json("b7_wave2_ito_edm.json")["models"]
    w1_vk = load_json("b7_wave1_vamp_koop.json")["models"]
    w1_nj = load_json("b7_wave1_node_jepa.json")["models"]
    dit_123 = load_json("b7_dit_s123.json")["models"]["AdaLN_DiT_CFM_MC32"]
    dit_777 = load_json("b7_dit_s777.json")["models"]["AdaLN_DiT_CFM_MC32"]
    edm_123 = load_json("b7_edm_s123.json")["models"]["EDM_ScoreSDE_MC32"]
    edm_777 = load_json("b7_edm_s777.json")["models"]["EDM_ScoreSDE_MC32"]

    groups: List[Tuple[str, List[Dict[str, Any]]]] = [
        ("DPSA-GNM-GMM (30k, 3-seed)", [gmm["DPSA_GNM_GMM_30k_s42"], gmm["DPSA_GNM_GMM_30k_s123"], gmm["DPSA_GNM_GMM_30k_s777"]]),
        ("DPSA-ThermoDB-GMM (30k, 3-seed)", [tdb["DPSA_ThermoDB_GMM_30k_s42"], tdb["DPSA_ThermoDB_GMM_30k_s123"], tdb["DPSA_ThermoDB_GMM_30k_s777"]]),
        ("DPSA-GNM-Opt (30k, 3-seed, no GMM)", [aud_a["DPSA_30k_s42"], aud_a["DPSA_30k_s123"], aud_b["DPSA_30k_s777"]]),
        ("AdaLN-DiT CFM (MC=32, 3-seed)", [w1_dit["AdaLN_DiT_CFM_MC32"], dit_123, dit_777]),
        ("AdaLN-DiT CFM (MC=1, 1-seed)", [aud_b["AdaLN_DiT_CFM_MC1"]]),
        ("EDM Score-SDE (MC=32, 3-seed)", [w2_edm["EDM_ScoreSDE_MC32"], edm_123, edm_777]),
        ("ITO-Style DDPM (MC=32, 1-seed)", [w2_edm["ITO_DDPM_MC32"]]),
        ("Autoreg ResTransformer (1-seed)", [w1_dit["Autoreg_ResTransformer"]]),
        ("Bio-JEPA Cross-Domain (1-seed)", [w1_nj["Bio_JEPA_CrossDom"]]),
        ("Controlled Deep Koopman (1-seed)", [w1_vk["Controlled_Deep_Koopman"]]),
        ("VAMPNet Cross-Domain (1-seed)", [w1_vk["VAMPNet_CrossDom"]]),
        ("Latent Neural ODE (1-seed)", [w1_nj["Latent_Neural_ODE"]]),
    ]

    hdr = f"{'Method':36s} | {'RMSD(A)':13s} | {'EndRMSD':13s} | {'Rg(A)':13s} | {'W1(A)':13s} | {'2D-JSD':15s} | {'Lat(s)':7s}"
    print(hdr)
    print("-" * len(hdr))
    summary: Dict[str, Dict[str, float]] = {}
    for label, runs in groups:
        rmsd = [r["unseen_rmsd_mae_A"] for r in runs]
        end_r = [r["unseen_end_rmsd_mae_A"] for r in runs]
        rg = [r["unseen_rg_mae_A"] for r in runs]
        w1 = [r["unseen_w1_rmsd_A"] for r in runs]
        jsd = [r["unseen_2d_jsd"] for r in runs]
        lat = [r["lat_unseen_300ns_ms"] / 1000.0 for r in runs]
        summary[label] = {
            "rmsd": mean_std(rmsd)[0],
            "end_rmsd": mean_std(end_r)[0],
            "rg": mean_std(rg)[0],
            "w1": mean_std(w1)[0],
            "jsd": mean_std(jsd)[0],
            "lat_s": mean_std(lat)[0],
        }
        if len(runs) > 1:
            print(
                f"{label:36s} | {fmt_ms(rmsd,3):13s} | {fmt_ms(end_r,3):13s} | "
                f"{fmt_ms(rg,3):13s} | {fmt_ms(w1,3):13s} | {fmt_ms(jsd,4):15s} | {mean_std(lat)[0]:6.2f}s"
            )
        else:
            print(
                f"{label:36s} | {rmsd[0]:13.3f} | {end_r[0]:13.3f} | "
                f"{rg[0]:13.3f} | {w1[0]:13.3f} | {jsd[0]:15.4f} | {lat[0]:6.2f}s"
            )

    # Strict numeric assertions against reported paper values
    assert abs(summary["DPSA-GNM-GMM (30k, 3-seed)"]["rmsd"] - 1.277) < 0.002
    assert abs(summary["DPSA-GNM-GMM (30k, 3-seed)"]["end_rmsd"] - 1.502) < 0.002
    assert abs(summary["DPSA-GNM-GMM (30k, 3-seed)"]["rg"] - 0.523) < 0.002
    assert abs(summary["DPSA-GNM-GMM (30k, 3-seed)"]["w1"] - 1.756) < 0.01
    assert abs(summary["DPSA-GNM-GMM (30k, 3-seed)"]["jsd"] - 0.0059) < 0.0005
    assert abs(summary["DPSA-ThermoDB-GMM (30k, 3-seed)"]["rmsd"] - 1.320) < 0.002
    assert abs(summary["DPSA-ThermoDB-GMM (30k, 3-seed)"]["jsd"] - 0.0044) < 0.0003
    assert abs(summary["AdaLN-DiT CFM (MC=32, 3-seed)"]["rmsd"] - 1.314) < 0.002
    assert abs(summary["AdaLN-DiT CFM (MC=32, 3-seed)"]["jsd"] - 0.0011) < 0.0002
    assert abs(summary["AdaLN-DiT CFM (MC=1, 1-seed)"]["rmsd"] - 1.981) < 0.005
    # Verify exact detailed balance structural invariants on ThermoDB-GMM
    for k in ["DPSA_ThermoDB_GMM_30k_s42", "DPSA_ThermoDB_GMM_30k_s123", "DPSA_ThermoDB_GMM_30k_s777"]:
        assert tdb[k]["db_residual"] < 1e-15
        assert tdb[k]["eq_entropy_prod"] < 1e-25
        assert tdb[k]["max_imag_eig"] == 0.0
        assert tdb[k]["ck_err"] < 1e-12
    print("PASS: mdCATH-4704 9-paradigm + ThermoDB-GMM + GNM-GMM assertions verified.")

    # Ablation summary
    print("\n--- ThermoDB / GMM Ablations (seed 42, 30k matched budget) ---")
    for label, rec in [
        ("ThermoDB (No GMM, discrete atoms)", gmm["DPSA_ThermoDB_NoGMM_30k_s42"]),
        ("ThermoDB + Anisotropic GMM", tdb["DPSA_ThermoDB_GMM_30k_s42"]),
        ("ThermoDB + Curl + GMM", gmm["DPSA_ThermoDB_PlusCurl_30k_s42"]),
        ("Unconstrained GNM + GMM", gmm["DPSA_GNM_GMM_30k_s42"]),
    ]:
        print(
            f"  {label:35s} | RMSD={rec['unseen_rmsd_mae_A']:.3f}A | W1={rec['unseen_w1_rmsd_A']:.3f}A | "
            f"2D-JSD={rec['unseen_2d_jsd']:.4f} | dG={rec['unseen_2d_dG_kJ']:.2f} kJ/mol | "
            f"DB={rec['db_residual']:.1e} | max|Im(lam)|={rec['max_imag_eig']:.3f}"
        )


def verify_wetlab_and_3d() -> None:
    print("\n" + "=" * 88)
    print("3. TABLE 2: SEQUENCE-ONLY ESM-2 & WET-LAB TRANSFER (MELTOME ATLAS & MEGASCALE)")
    print("=" * 88)
    ew = load_json("v10_esm2_wetlab.json")
    eg = load_json("v10_esm2_gnm_and_ddg.json")

    seq_m = ew["mdcath_seqonly_esm2_30k"]
    gnm_tdb_runs = [ew["mdcath_gnm_esm2_30k"][s] for s in ("s42", "s123", "s777")]
    gnm_gmm_runs = [eg["dpsa_esm2_gnm_gmm_30k"][s] for s in ("s42", "s123", "s777")]
    print(
        f"  mdCATH-4704 Sequence-Only ESM-2+ThermoDB : RMSD={seq_m['unseen_rmsd_mae_A']:.3f}A, "
        f"Spearman={seq_m['unseen_spearman_rmsd']:.3f}, 2D-JSD={seq_m['unseen_2d_jsd']:.4f}"
    )
    print(
        f"  mdCATH-4704 Crystal GNM+ESM-2+ThermoDB   : RMSD={fmt_ms([r['unseen_rmsd_mae_A'] for r in gnm_tdb_runs], 3)}A, "
        f"Spearman={fmt_ms([r['unseen_spearman_rmsd'] for r in gnm_tdb_runs], 3)}, "
        f"2D-JSD={fmt_ms([r['unseen_2d_jsd'] for r in gnm_tdb_runs], 4)}"
    )
    print(
        f"  mdCATH-4704 Crystal GNM+ESM-2+GNM-GMM    : RMSD={fmt_ms([r['unseen_rmsd_mae_A'] for r in gnm_gmm_runs], 3)}A, "
        f"Spearman={fmt_ms([r['unseen_spearman_rmsd'] for r in gnm_gmm_runs], 3)}, "
        f"2D-JSD={fmt_ms([r['unseen_2d_jsd'] for r in gnm_gmm_runs], 4)}"
    )
    assert abs(seq_m["unseen_rmsd_mae_A"] - 1.823) < 0.005
    assert abs(mean_std([r["unseen_rmsd_mae_A"] for r in gnm_tdb_runs])[0] - 1.320) < 0.005
    assert abs(mean_std([r["unseen_rmsd_mae_A"] for r in gnm_gmm_runs])[0] - 1.278) < 0.005

    m_sc = ew["wetlab_meltome"]["fewshot_and_full_scaling"]
    print("  Meltome Atlas Tm (12,000 train pool / unseen test, 3-seed Mean ± Std):")
    for n_key in ["50", "150", "500", "2000", "12000"]:
        if n_key not in m_sc:
            continue
        pe = m_sc[n_key]["pure_esm2"]
        de = m_sc[n_key]["dpsa_thermo_esm2"]
        do = m_sc[n_key]["dpsa_thermo_only"]
        print(
            f"    n={n_key:5s} | Pure ESM-2: MAE={pe['mae'][0]:.2f}C rho={pe['spearman'][0]:.3f} | "
            f"DPSA+ESM-2: MAE={de['mae'][0]:.2f}C rho={de['spearman'][0]:.3f} | "
            f"DPSA-Only: MAE={do['mae'][0]:.2f}C rho={do['spearman'][0]:.3f}"
        )

    ddg = eg["megascale_wt_mut_ddg"]
    print(
        f"  MegaScale ddG (51 unseen WTs): zero-shot pooled rho={ddg['zero_shot_ddg_pooled_spearman']:.3f}, "
        f"per-WT rho={ddg['zero_shot_ddg_per_wt_spearman']:.3f}; "
        f"n=6000 Pure ESM-2 rho={ddg['scaling']['6000']['pure_esm2']['spearman'][0]:.3f} vs "
        f"DPSA+ESM-2 rho={ddg['scaling']['6000']['dpsa_thermo_esm2']['spearman'][0]:.3f} "
        f"(global-pooling boundary; see local-site ablation if present)"
    )

    local_ddg_path = os.path.join(RESULTS_DIR, "v101_local_ddg_fusion.json")
    if os.path.exists(local_ddg_path):
        ld = load_json("v101_local_ddg_fusion.json")
        zs = ld["zero_shot"]
        sc6k = ld["scaling"]["6000"]
        print(
            f"  [v1.0.1] Local Mutation-Site ESM-2 LLR + DPSA-Thermo zero-shot: "
            f"ESM2-LLR pooled rho={zs['esm2_llr_pooled']:.4f} (per-WT={zs['esm2_llr_per_wt']:.4f}) -> "
            f"Fusion pooled rho={zs['fusion_pooled']:.4f} (per-WT={zs['fusion_per_wt']:.4f})"
        )
        print(
            f"  [v1.0.1] Local Mutation-Site supervised n=6000: "
            f"Global ESM-2 rho={sc6k['global_esm2']['spearman'][0]:.3f} -> "
            f"Local ESM-2+LLR rho={sc6k['local_site_esm2_llr']['spearman'][0]:.3f} "
            f"(MAE={sc6k['local_site_esm2_llr']['mae'][0]:.3f} kcal/mol)"
        )
        assert zs["fusion_pooled"] > zs["esm2_llr_pooled"]
        assert zs["fusion_per_wt"] > zs["esm2_llr_per_wt"]

    print("\n" + "=" * 88)
    print("4. TABLE 3: GRAPH-DPSA-v3 PER-RESIDUE RMSF & SE(3) CROSS-PROTEIN 3D BACKBONE")
    print("=" * 88)
    gd = load_json("v10_graph_dpsa_v3_rmsf.json")
    for k in ["Graph_DPSA_v3", "Autoreg_ResFlow_MC16", "PerRes_BioJEPA", "crystal_gnm_static"]:
        r = gd[k]
        disp_s = f"{r['unseen_res_disp_mae_A']:.3f}A" if "unseen_res_disp_mae_A" in r else "  n/a "
        lat_s = f"{r['lat_150conds_ms']:.1f}ms" if "lat_150conds_ms" in r else "  n/a  "
        print(
            f"  {k:22s} | Unseen ResDisp MAE={disp_s:7s} | "
            f"Hotspot rho={r['within_prot_hotspot_spearman']:.3f} | "
            f"Pooled rho={r.get('pooled_res_spearman', float('nan')):.3f} | Lat={lat_s}"
        )
    assert abs(gd["Graph_DPSA_v3"]["unseen_res_disp_mae_A"] - 2.395) < 0.005
    assert abs(gd["Graph_DPSA_v3"]["within_prot_hotspot_spearman"] - 0.584) < 0.005
    assert gd["Graph_DPSA_v3"]["within_prot_hotspot_spearman"] > gd["crystal_gnm_static"]["within_prot_hotspot_spearman"] + 0.08

    se3 = load_json("v10_se3_crossprot_3d.json")
    print(
        f"  DPSA-SE(3)-3D v1 ({se3['n_unseen_doms']} unseen domains, {se3['n_pdbs']} PDBs) | "
        f"SE(3) err: trans={se3['se3_equivariance_trans_err']:.2e}, rot={se3['se3_equivariance_rot_err']:.2e}"
    )
    for k in ["DPSA_SE3_Proj", "Autoreg_SE3_15Hop"]:
        r = se3[k]
        print(
            f"    {k:20s} | 3D-RMSD MAE={r['unseen_3d_rmsd_mae_A']:.3f}A | "
            f"Rg MAE={r['unseen_3d_rg_mae_A']:.3f}A | Hotspot rho={r['unseen_3d_hotspot_spearman']:.3f} | "
            f"Bond MAE={r['backbone_bond_mae_A']:.4f}A | Clash={r['ca_clash_lt3A_pct']:.4f}% | "
            f"Lat={r['lat_600_pdbs_ms']:.0f}ms"
        )
    assert se3["DPSA_SE3_Proj"]["ca_clash_lt3A_pct"] < 0.001
    assert abs(se3["DPSA_SE3_Proj"]["unseen_3d_rmsd_mae_A"] - 3.31) < 0.05

    se3_v2_path = os.path.join(RESULTS_DIR, "v101_se3_crossprot_v2.json")
    if os.path.exists(se3_v2_path):
        s2 = load_json("v101_se3_crossprot_v2.json")
        r2 = s2["DPSA_SE3_v2_Proj65"]
        print(
            f"  [v1.0.1] DPSA-SE(3)-3D v2 (dim=192, depth=6, Proj65, {s2['n_pdbs']} PDBs): "
            f"3D-RMSD MAE={r2['unseen_3d_rmsd_mae_A']:.3f}A (Raw {s2['DPSA_SE3_v2_Raw']['unseen_3d_rmsd_mae_A']:.3f}A) | "
            f"Rg MAE={r2['unseen_3d_rg_mae_A']:.3f}A | rho3D={r2['unseen_3d_rmsd_spearman']:.3f} | "
            f"Hotspot rho={r2['unseen_3d_hotspot_spearman']:.3f} | "
            f"Bond MAE={r2['backbone_bond_mae_A']:.4f}A | Clash={r2['ca_clash_lt3A_pct']:.4f}% | "
            f"fp64 SE(3) trans={s2['fp64_se3_trans_err']:.2e}"
        )
        assert s2["fp64_se3_trans_err"] < 1e-13
        assert r2["backbone_bond_mae_A"] < 0.05
        assert r2["ca_clash_lt3A_pct"] == 0.0


def verify_chignolin_and_polymer() -> None:
    print("\n" + "=" * 88)
    print("5. TABLE 4: CHIGNOLIN (3-SEED MATCHED & 92-ATOM) + POLYMER ETD-1 / STRESS")
    print("=" * 88)
    ch3 = load_json("v10_chignolin_3seed_matched.json")["summary_3seed"]
    for name, r in ch3.items():
        print(
            f"  Chignolin 3-seed {name:20s} | TICA-JSD={r['tica_jsd_40ns'][0]:.4f}±{r['tica_jsd_40ns'][1]:.4f} | "
            f"dG={r['tica_dg_40ns_kJ'][0]:.2f}±{r['tica_dg_40ns_kJ'][1]:.2f} kJ | "
            f"KinFold MAE={r['kin_fold_mae'][0]:.4f} | dHB={r['dhb_mae_40ns_A'][0]:.3f}A | Lat={r['lat_40ns_ms'][0]:.1f}ms"
        )
    ch92 = load_json("v10_chignolin_92_sc.json")["dpsa_92_sc_projected"]
    print(
        f"  Chignolin 92-atom SC-Proj: Bond(97) MAE={ch92['bond_97_mae_A']:.4f}A, "
        f"Angle(134) MAE={ch92['angle_134_mae_A']:.4f}A, L-Chirality={ch92['l_chirality_pct']:.1f}%, "
        f"Clash<1.8A={ch92['clash_lt18_pct']:.4f}%, Best CA RMSD={ch92['ca_rmsd_min_A']:.3f}A"
    )
    assert ch92["l_chirality_pct"] == 100.0
    assert ch92["bond_97_mae_A"] < 0.02

    pol = load_json("v10_polymer_etd_stress.json")
    s11 = pol["stress_11ood"]
    s5 = pol["stress_5_pygamd_codesign"]
    print(
        f"  Polymer ETD-1 (dt=1.0): OOD Seg MAE={pol['etd1_vs_euler']['etd1']['dt_1.00']['mean_ood_seg_mae']:.4f} "
        f"vs Euler={pol['etd1_vs_euler']['euler']['dt_1.00']['mean_ood_seg_mae']:.4f}"
    )
    print(
        f"  Polymer Stress Calibrated: 11-OOD MAE={s11['calibrated_bs_mae']:.4f} (rho={s11['calibrated_end_spearman']:.3f}), "
        f"5-CoDesign MAE={s5['calibrated_mae']:.4f} (rho={s5['calibrated_spearman']:.2f})"
    )
    assert s11["calibrated_end_spearman"] > 0.95
    assert s5["calibrated_spearman"] >= 0.89


def verify_v20_frontiers() -> None:
    print("\n" + "=" * 88)
    print("6. TABLE 5 (v2.0.0): THREE GRAND SCIENTIFIC FRONTIERS (2D-JSD CLOSURE, SE3-ALLATOM, SEQGRAPH-V4)")
    print("=" * 88)
    f1 = load_json("v20_frontier1_3seeds.json")
    for fam, label in [
        ("DPSA_ESM2_GNM_SqrtFlow", "DPSA-ESM2-GNM + SqrtFlow (3s)"),
        ("DPSA_GNM_SqrtFlow", "DPSA-GNM + SqrtFlow (3s)"),
        ("DPSA_ThermoDB_SqrtFlow", "DPSA-ThermoDB + SqrtFlow (3s)"),
    ]:
        runs = [f1[f"{fam}_s{s}"] for s in (42, 123, 777)]
        print(
            f"  {label:30s} | RMSD={fmt_ms([r['unseen_rmsd_mae_A'] for r in runs], 3)}A "
            f"| flEnd={fmt_ms([r['flow_end_rmsd_mae_A'] for r in runs], 3)}A "
            f"| Rg={fmt_ms([r['unseen_rg_mae_A'] for r in runs], 3)}A "
            f"| W1={fmt_ms([r['unseen_w1_rmsd_A'] for r in runs], 3)}A "
            f"| 2D-JSD={fmt_ms([r['unseen_2d_jsd'] for r in runs], 5)} "
            f"| Lat={mean_std([r['lat_unseen_300ns_ms']/1000.0 for r in runs])[0]:.2f}s"
        )
    assert mean_std([f1[f"DPSA_ThermoDB_SqrtFlow_s{s}"]["unseen_2d_jsd"] for s in (42, 123, 777)])[0] < 0.00155
    assert mean_std([f1[f"DPSA_ESM2_GNM_SqrtFlow_s{s}"]["unseen_w1_rmsd_A"] for s in (42, 123, 777)])[0] < 1.66
    assert mean_std([f1[f"DPSA_GNM_SqrtFlow_s{s}"]["unseen_w1_rmsd_A"] for s in (42, 123, 777)])[0] < 1.69
    for s in (42, 123, 777):
        assert f1[f"DPSA_ThermoDB_SqrtFlow_s{s}"]["db_residual"] < 1e-15
        assert f1[f"DPSA_ThermoDB_SqrtFlow_s{s}"]["max_imag_eig"] == 0.0

    f2 = load_json("v20_se3_allatom_crossprot.json")
    for k in ("DPSA_SE3_AllAtom_Raw", "DPSA_SE3_AllAtom_Proj", "Autoreg_SE3_AllAtom_15Hop"):
        r = f2[k]
        print(
            f"  {k:26s} | AllAtom-RMSD={r['unseen_allatom_rmsd_mae_A']:.3f}A | CA={r['unseen_ca_rmsd_mae_A']:.3f}A "
            f"| Rg={r['unseen_allatom_rg_mae_A']:.3f}A | rho3D={r['unseen_allatom_rmsd_spearman']:.3f} "
            f"| chi1/2={r['chi1_rotamer_jsd']:.4f}/{r['chi2_rotamer_jsd']:.4f} "
            f"| Bond={r['allatom_bond_mae_A']:.4f}A | L-Chir={r['l_chirality_pct']:.2f}% | Clash={r['allatom_clash_lt18A_pct']:.4f}% "
            f"| Lat={r['lat_all_pdbs_ms']/1000.0:.2f}s"
        )
    assert f2["fp64_se3_trans_err"] < 1e-13 and f2["fp64_atom14_fk_equiv_err"] < 1e-12
    assert f2["DPSA_SE3_AllAtom_Proj"]["l_chirality_pct"] == 100.0
    assert f2["DPSA_SE3_AllAtom_Proj"]["unseen_allatom_rmsd_mae_A"] < 3.25
    assert f2["DPSA_SE3_AllAtom_Proj"]["unseen_allatom_rmsd_spearman"] > 0.80
    assert f2["DPSA_SE3_AllAtom_Proj"]["allatom_clash_lt18A_pct"] < f2["Autoreg_SE3_AllAtom_15Hop"]["allatom_clash_lt18A_pct"]

    f3 = load_json("v20_resgraph_esm2_ddg.json")
    sq = f3["mdcath300_seqonly_graph_dpsa_v4"]
    ms3 = f3["megascale_site_specific_ddg"]
    print(
        f"  SeqGraph-DPSA-v4 (Zero Crystal, {sq['params']:,} params): "
        f"Pooled rho={sq['seqonly_pooled_res_spearman']:.3f}, Hotspot rho={sq['seqonly_within_prot_hotspot_spearman']:.3f} "
        f"(379K={sq['seqonly_379K_hotspot_spearman']:.3f}), DB={sq['per_res_db_residual']:.1e}, Lat={sq['lat_unseen_ms']:.0f}ms"
    )
    assert ms3["zero_shot"]["fusion"]["pooled_rho"] > ms3["zero_shot"]["esm2_llr"]["pooled_rho"]
    assert ms3["zero_shot"]["fusion"]["per_wt_rho"] > ms3["zero_shot"]["esm2_llr"]["per_wt_rho"]
    for nk in ("200", "1000", "6000"):
        b_e = ms3["scaling"][nk]["local_esm2_llr"]
        b_f = ms3["scaling"][nk]["local_esm2_llr_plus_site_dpsa"]
        assert b_f["mae"][0] < b_e["mae"][0]
        assert b_f["pooled_rho"][0] > b_e["pooled_rho"][0]
        assert b_f["per_wt_rho"][0] > b_e["per_wt_rho"][0]
        print(
            f"  MegaScale ddG n={nk:4s} (51 unseen WTs): Local ESM2+LLR MAE={b_e['mae'][0]:.3f} rho={b_e['pooled_rho'][0]:.4f} -> "
            f"+Site Graph-DPSA-v4 MAE={b_f['mae'][0]:.3f} rho={b_f['pooled_rho'][0]:.4f} (per-WT {b_e['per_wt_rho'][0]:.4f}->{b_f['per_wt_rho'][0]:.4f})"
        )
    print("PASS: All 3 DPSA v2.0.0 Grand Frontier assertions verified.")


def verify_v30_frontiers() -> None:
    print("\n" + "=" * 88)
    print("7. TABLE 6 (v3.0.0): ALL-COLUMN SWEEP, 613-DOM ALL-ATOM + OPENMM 8.6 AUDIT & ATLAS 300K")
    print("=" * 88)
    f1 = load_json("v30_frontier1_cholflow_3seeds.json")
    iid = f1["iid_mc32_3seeds"]
    qmc_s42 = f1["sobol_qmc_s42_audit"]
    qmc_rest = f1["sobol_qmc_s123_s777"]
    for fam, label in [
        ("DPSA_ESM2_GNM_CholFlow", "DPSA-ESM2-GNM + CholFlow QMC64"),
        ("DPSA_GNM_CholFlow", "DPSA-GNM + CholFlow QMC64"),
        ("DPSA_ThermoDB_CholFlow", "DPSA-ThermoDB + CholFlow QMC64"),
    ]:
        runs = [iid[f"{fam}_s{s}"] for s in (42, 123, 777)]
        q64_w1 = [qmc_s42[fam]["sobol_qmc64"]["w1"], qmc_rest[f"{fam}_s123"]["sobol_qmc64"]["unseen_w1_rmsd_A"], qmc_rest[f"{fam}_s777"]["sobol_qmc64"]["unseen_w1_rmsd_A"]]
        q64_jsd = [qmc_s42[fam]["sobol_qmc64"]["jsd2d"], qmc_rest[f"{fam}_s123"]["sobol_qmc64"]["unseen_2d_jsd"], qmc_rest[f"{fam}_s777"]["sobol_qmc64"]["unseen_2d_jsd"]]
        q64_end = [qmc_s42[fam]["sobol_qmc64"]["flEnd"], qmc_rest[f"{fam}_s123"]["sobol_qmc64"]["flow_end_rmsd_mae_A"], qmc_rest[f"{fam}_s777"]["sobol_qmc64"]["flow_end_rmsd_mae_A"]]
        print(
            f"  {label:32s} | RMSD={fmt_ms([r['unseen_rmsd_mae_A'] for r in runs], 3)}A "
            f"| End={fmt_ms(q64_end, 3)}A "
            f"| Rg={fmt_ms([r['unseen_rg_mae_A'] for r in runs], 3)}A "
            f"| W1={fmt_ms(q64_w1, 3)}A "
            f"| 2D-JSD={fmt_ms(q64_jsd, 5)}"
        )
    esm_q64_jsd = mean_std([qmc_s42["DPSA_ESM2_GNM_CholFlow"]["sobol_qmc64"]["jsd2d"], qmc_rest["DPSA_ESM2_GNM_CholFlow_s123"]["sobol_qmc64"]["unseen_2d_jsd"], qmc_rest["DPSA_ESM2_GNM_CholFlow_s777"]["sobol_qmc64"]["unseen_2d_jsd"]])[0]
    tdb_q64_jsd = mean_std([qmc_s42["DPSA_ThermoDB_CholFlow"]["sobol_qmc64"]["jsd2d"], qmc_rest["DPSA_ThermoDB_CholFlow_s123"]["sobol_qmc64"]["unseen_2d_jsd"], qmc_rest["DPSA_ThermoDB_CholFlow_s777"]["sobol_qmc64"]["unseen_2d_jsd"]])[0]
    esm_q64_w1 = mean_std([qmc_s42["DPSA_ESM2_GNM_CholFlow"]["sobol_qmc64"]["w1"], qmc_rest["DPSA_ESM2_GNM_CholFlow_s123"]["sobol_qmc64"]["unseen_w1_rmsd_A"], qmc_rest["DPSA_ESM2_GNM_CholFlow_s777"]["sobol_qmc64"]["unseen_w1_rmsd_A"]])[0]
    assert esm_q64_jsd < 0.00105, f"Expected ESM2-GNM QMC64 2D-JSD < 0.00105, got {esm_q64_jsd}"
    assert tdb_q64_jsd < 0.00109, f"Expected ThermoDB QMC64 2D-JSD < 0.00109, got {tdb_q64_jsd}"
    assert esm_q64_w1 < 1.62, f"Expected ESM2-GNM QMC64 W1 < 1.62, got {esm_q64_w1}"
    for s in (42, 123, 777):
        assert iid[f"DPSA_ThermoDB_CholFlow_s{s}"]["db_residual"] < 1e-15
        assert iid[f"DPSA_ThermoDB_CholFlow_s{s}"]["max_imag_eig"] == 0.0

    # Battle 1B: 613-Domain All-Atom SE(3)xT^4 (98 Unseen Domains, 1,960 PDBs)
    aa = load_json("v30_se3_allatom_613dom.json")
    assert aa["n_seen_doms"] == 515 and aa["n_unseen_doms"] == 98 and aa["n_pdbs"] == 1960
    assert aa["fk_crystal_recon_rmsd_A"] < 0.35 and aa["fp64_atom14_fk_equiv_err"] < 1e-12
    for k in ("DPSA_SE3_AllAtom_Raw", "DPSA_SE3_AllAtom_Proj", "Autoreg_SE3_AllAtom_15Hop"):
        r = aa[k]
        print(
            f"  [613-dom] {k:26s} | AA-RMSD={r['unseen_allatom_rmsd_mae_A']:.3f}A "
            f"| AA-Rg={r['unseen_allatom_rg_mae_A']:.3f}A | rho3D={r['unseen_allatom_rmsd_spearman']:.3f} "
            f"| Rama={r['rama_favored_pct']:.1f}%/{r['rama_allowed_pct']:.1f}% | TransW={r['trans_omega_pct']:.1f}% "
            f"| Bond={r['allatom_bond_mae_A']:.4f}A | Clash={r['allatom_clash_lt18A_pct']:.4f}% | Lat={r['lat_all_pdbs_ms']/1000.0:.1f}s"
        )
    assert aa["DPSA_SE3_AllAtom_Proj"]["rama_favored_pct"] > 90.0
    assert aa["DPSA_SE3_AllAtom_Proj"]["l_chirality_pct"] == 100.0
    assert aa["DPSA_SE3_AllAtom_Proj"]["allatom_bond_mae_A"] < 0.015
    assert aa["DPSA_SE3_AllAtom_Proj"]["unseen_allatom_rmsd_mae_A"] < aa["Autoreg_SE3_AllAtom_15Hop"]["unseen_allatom_rmsd_mae_A"] - 0.8

    # Battle 1C: Independent OpenMM 8.6 AMBER14SB+GBn2 2 ps MD Audit (30 Unseen Domains, 210 Models)
    omm = load_json("v30_openmm_30dom_audit.json")["summary"]
    assert omm["n_domains"] == 30 and omm["md_steps"] == 1000
    for role in ("crystal", "dpsa", "autoreg"):
        s = omm[role]
        print(
            f"  [OpenMM 8.6 AMBER14SB+GBn2] {role:8s} (n={s['n_models']:2d}) | ZeroCrashMD={s['openmm_md_zero_crash_pct']:5.1f}% "
            f"| NegE={s['negative_amber_energy_pct']:5.1f}% | MedE={s['median_e_min_kJ_per_res']:7.1f} kJ/res "
            f"| Rama={s['rama_favored_pct']:.1f}%/{s['rama_allowed_pct']:.1f}% | MinDrift={s['mean_min_heavy_drift_A']:.3f}A "
            f"| MD2psDrift={s['mean_md_2ps_drift_A']:.3f}A"
        )
    assert omm["dpsa"]["openmm_md_zero_crash_pct"] > 98.0
    assert omm["dpsa"]["negative_amber_energy_pct"] > 90.0
    assert omm["dpsa"]["median_e_min_kJ_per_res"] < -100.0
    assert omm["autoreg"]["median_e_min_kJ_per_res"] > 100.0
    assert omm["dpsa"]["mean_md_2ps_drift_A"] < 0.5 * omm["autoreg"]["mean_md_2ps_drift_A"]

    # Battle 1B-Seq: 613-Domain SeqGraph-DPSA-v4 + MegaScale ddG
    sq3 = load_json("v30_seqgraph_613dom_ddg.json")
    ms3 = sq3["megascale_site_specific_ddg"]
    print(
        f"  [613-dom SeqGraph-v4] Unseen 98 doms: DispMAE={sq3['mdcath1k_seqonly_graph_dpsa_v4']['seqonly_unseen_res_disp_mae_A']:.3f}A "
        f"| 379K Hotspot rho={sq3['mdcath1k_seqonly_graph_dpsa_v4']['seqonly_379K_hotspot_spearman']:.3f} "
        f"| MegaScale Zero-Shot rho={ms3['zero_shot']['esm2_llr']['pooled_rho']:.4f}->{ms3['zero_shot']['fusion']['pooled_rho']:.4f} "
        f"(per-WT {ms3['zero_shot']['esm2_llr']['per_wt_rho']:.4f}->{ms3['zero_shot']['fusion']['per_wt_rho']:.4f})"
    )
    assert ms3["zero_shot"]["fusion"]["pooled_rho"] > ms3["zero_shot"]["esm2_llr"]["pooled_rho"] + 0.015
    assert ms3["scaling"]["200"]["local_esm2_llr_plus_site_dpsa"]["pooled_rho"][0] > ms3["scaling"]["200"]["local_esm2_llr"]["pooled_rho"][0] + 0.008

    # Battle 2: Official ATLAS 300K 82-Protein External Benchmark (if committed)
    atlas_path = os.path.join(RESULTS_DIR, "v30_atlas_82prot_alphaflow_eval.json")
    if os.path.exists(atlas_path):
        at = load_json("v30_atlas_82prot_alphaflow_eval.json")
        m = at["alphaflow_official_metrics"]
        print(
            f"  [ATLAS 300K 82-Prot Official AlphaFlow Eval] Pairwise r={m['pairwise_rmsd_r']:.3f} "
            f"| Global RMSF r={m['global_rmsf_r']:.3f} | Per-Target RMSF r={m['per_target_rmsf_r']:.3f} "
            f"| RMWD={m['rmwd']:.3f} (Trans={m['rmwd_trans']:.3f}, Var={m['rmwd_var']:.3f}) "
            f"| MD PCA W2={m['md_pca_w2']:.3f} | Joint PCA W2={m['joint_pca_w2']:.3f} "
            f"| PC-sim>0.5={m['pc_sim_gt_05_pct']:.1f}% | Lat={at['mean_time_per_protein_s']:.2f}s/prot"
        )
        assert at["n_test_proteins"] == 82 and at["total_allatom_models"] == 20500
        assert m["pairwise_rmsd_r"] > 0.75 and m["global_rmsf_r"] > 0.74 and m["per_target_rmsf_r"] > 0.78
        assert m["md_pca_w2"] < 1.60 and m["joint_pca_w2"] < 2.05 and m["pc_sim_gt_05_pct"] > 30.0
        assert m["rmwd_var"] < 1.35 and m["weak_contacts_j"] > 0.50 and m["exposed_residue_j"] > 0.60
    else:
        raise FileNotFoundError(f"Missing required ATLAS v3.0.0 eval JSON: {atlas_path}")
    print("PASS: All DPSA v3.0.0 assertions verified.")


def verify_v40_scaling() -> None:
    print("\n" + "=" * 88)
    print("8. DPSA v4.0.0 SCALING MILESTONE: 49.22M PARAMS (1,112 ATLAS + 514 mdCATH JOINT)")
    print("=" * 88)
    v4 = load_json("v40_atlas_82prot_scaling_49m.json")
    m = v4["alphaflow_official_metrics"]
    m3 = v4["v30_official_metrics"]
    omm = v4["openmm86_amber14sb_gbn2_10prot_audit"]["DPSA_v40_49.2M"]
    kin = v4["kinetics_0_to_100ns"]
    print(
        f"  [DPSA-ATLAS-Large v4.0 ({v4['total_params']/1e6:.2f}M, {v4['n_atlas_train_proteins']} ATLAS + {v4['n_mdcath_joint_trajectories']} mdCATH trajs)] "
        f"Pairwise r={m['pairwise_rmsd_r']:.3f} (v3.0 {m3['pairwise_rmsd_r']:.3f}) | "
        f"Global RMSF r={m['global_rmsf_r']:.3f} | Per-Target RMSF r={m['per_target_rmsf_r']:.3f} | "
        f"RMWD={m['rmwd']:.3f} (Trans={m['rmwd_trans']:.3f}, Var={m['rmwd_var']:.3f}) | "
        f"MD PCA W2={m['md_pca_w2']:.3f} | Joint PCA W2={m['joint_pca_w2']:.3f} | "
        f"PC-sim>0.5={m['pc_sim_gt_05_pct']:.1f}% | WeakJ={m['weak_contacts_j']:.3f} | "
        f"TransJ={m['transient_contacts_j']:.3f} | ExpSASAJ={m['exposed_residue_j']:.3f} | ExpMI={m['exposed_mi_rho']:.3f}"
    )
    print(
        f"  [OpenMM 8.6 AMBER14SB+GBn2 10-Prot (76-594 AA)] Pass={omm['n_pass']}/{omm['n_total']} | "
        f"Rama={omm['rama_fav_mean']:.1f}% fav / {omm['rama_allow_mean']:.1f}% allow | "
        f"E_min={omm['e_min_mean']:.2f} kJ/res | 2ps_drift={omm['md_drift_mean']:.3f}A | "
        f"Kinetics 100ns r={kin['per_time_pearson'][-1]:.4f}"
    )
    assert v4["total_params"] == 49220738
    assert v4["n_atlas_test_proteins"] == 82 and v4["total_allatom_models"] == 20500
    # Strict monotonic improvement over v3.0 across ALL 13 official AlphaFlow columns!
    assert m["pairwise_rmsd_r"] > m3["pairwise_rmsd_r"] and m["pairwise_rmsd_r"] > 0.81
    assert m["global_rmsf_r"] > m3["global_rmsf_r"] and m["global_rmsf_r"] > 0.795
    assert m["per_target_rmsf_r"] > m3["per_target_rmsf_r"] and m["per_target_rmsf_r"] > 0.88
    assert m["rmwd"] < m3["rmwd"] and m["rmwd_var"] < m3["rmwd_var"]
    assert m["md_pca_w2"] < 1.40 and m["joint_pca_w2"] < 1.78
    assert m["pc_sim_gt_05_pct"] > 44.5
    assert m["weak_contacts_j"] > 0.60 and m["transient_contacts_j"] > 0.36
    assert m["exposed_residue_j"] > 0.65 and m["exposed_mi_rho"] > 0.35
    assert omm["n_pass"] == 10 and omm["rama_fav_mean"] > 83.0 and omm["e_min_mean"] < -140.0

    # Automated 13-metric win/loss verification (prevents manual counting drift!)
    metrics_13 = [
        ("pairwise_rmsd_r", True), ("global_rmsf_r", True), ("per_target_rmsf_r", True),
        ("rmwd", False), ("rmwd_trans", False), ("rmwd_var", False),
        ("md_pca_w2", False), ("joint_pca_w2", False), ("pc_sim_gt_05_pct", True),
        ("weak_contacts_j", True), ("transient_contacts_j", True),
        ("exposed_residue_j", True), ("exposed_mi_rho", True),
    ]
    ef_dist = v4["published_baselines_icml2024"]["ESMFlow_MD_Templates_Distilled"]
    ef_full = v4["published_baselines_icml2024"]["ESMFlow_MD_Templates"]
    af_full = v4["published_baselines_icml2024"]["AlphaFlow_MD_Templates"]
    w_efd = sum(1 for k, hi in metrics_13 if (m[k] > ef_dist[k] if hi else m[k] < ef_dist[k]))
    w_eff = sum(1 for k, hi in metrics_13 if (m[k] > ef_full[k] if hi else m[k] < ef_full[k]))
    w_aff = sum(1 for k, hi in metrics_13 if (m[k] > af_full[k] if hi else m[k] < af_full[k]))
    w_v30 = sum(1 for k, hi in metrics_13 if (m[k] > m3[k] if hi else m[k] < m3[k]))
    assert w_efd == 10, f"Expected 10/13 wins vs ESMFlow-Dist, got {w_efd}/13"
    assert w_eff == 4, f"Expected 4/13 wins vs ESMFlow-Full, got {w_eff}/13"
    assert w_aff == 3, f"Expected 3/13 wins vs AlphaFlow-Full, got {w_aff}/13"
    assert w_v30 == 13, f"Expected 13/13 wins vs DPSA v3.0, got {w_v30}/13"
    print(
        f"  [Auto Win/Loss Verified] vs DPSA-v3.0: {w_v30}/13 | vs ESMFlow-Dist: {w_efd}/13 | "
        f"vs ESMFlow-Full: {w_eff}/13 | vs AlphaFlow-Full: {w_aff}/13"
    )
    print("PASS: All DPSA v4.0.0 scaling assertions verified.")


def verify_v41_audits() -> None:
    print("\n" + "=" * 88)
    print("9. DPSA v4.1.0 REPRODUCIBILITY, STATISTICAL, EMPIRICAL CK & CAUSAL ABLATION AUDITS")
    print("=" * 88)
    # 1. Split disjointness & 6-mer leakage audit across 1,112 / 39 / 82 / 514 / 470
    sys.path.insert(0, os.path.join(ROOT, "atlas300k"))
    from verify_v40_leakage import run_audit as run_leakage_audit

    leak = run_leakage_audit()
    assert leak["counts"]["atlas_train"] == 1112 and leak["counts"]["atlas_val"] == 39 and leak["counts"]["atlas_test"] == 82
    assert leak["counts"]["mdcath_joint_domains"] == 514 and leak["overlaps"]["mdcath_sequences_checked"] == 514
    assert leak["overlaps"]["mdcath_joint_vs_atlas_test_pdb4"] == 0
    assert leak["overlaps"]["mdcath_joint_vs_atlas_test_max_6mer_overlap"] <= 0.15
    print(
        f"  [Leakage Audit] ATLAS {leak['counts']['atlas_train']}/{leak['counts']['atlas_val']}/{leak['counts']['atlas_test']} "
        f"+ mdCATH {leak['counts']['mdcath_joint_domains']} seqs checked: 0 PDB4 overlap, max 6-mer="
        f"{leak['overlaps']['mdcath_joint_vs_atlas_test_max_6mer_overlap']:.4f} <= 0.15"
    )

    # 2. Paired Bootstrap 95% CI + Holm-Bonferroni + Failure-Case Audit
    st = load_json("v41_stats_failure_audit.json")
    n_sig = sum(1 for r in st["atlas_82_paired_v40_vs_v30_n10000_bootstrap"] if r["significant_holm_005"])
    assert n_sig == 11, f"Expected 11/12 Holm-Bonferroni significant metrics, got {n_sig}"
    assert st["atlas_82_official_win_loss"]["ESMFlow_MD_Templates_Distilled"]["n_wins"] == 10
    print(
        f"  [Stats Audit] ATLAS-82 paired v4.0 vs v3.0 (B=10,000): {n_sig}/12 Holm-Bonferroni significant "
        f"(p<0.05); failure-mode Spearman(RMWD, MD_flex)={st['atlas_82_failure_case_analysis']['error_correlations_spearman']['rmwd_vs_md_flexibility']:.3f}"
    )

    # 3. Empirical MD Chapman-Kolmogorov & 3-Replicate Calibration Audit
    ck_path = os.path.join(RESULTS_DIR, "v41_empirical_ck_calibration.json")
    if os.path.exists(ck_path):
        ck = load_json("v41_empirical_ck_calibration.json")
        p1 = ck["pillar_1_mathematical_consistency"]
        p2 = ck["pillar_2_empirical_md_chapman_kolmogorov"]
        p3 = ck["pillar_3_uncertainty_calibration_3rep_md"]
        assert p1["max_mass_conservation_err_fp32"] < 1e-6 and p1["autonomous_local_Q_matrix_exp_ck_fp64_max"] < 1e-12
        assert p2["reinitialized_from_real_md"]["md_50ns_to_100ns"]["mae_A"] < p2["direct_0_to_100ns"]["mae_A"]
        print(
            f"  [Empirical CK & Calibration] Math CK(fp64)={p1['autonomous_local_Q_matrix_exp_ck_fp64_max']:.2e} | "
            f"MD 0->100ns MAE={p2['direct_0_to_100ns']['mae_A']:.3f}A (reinit 50->100ns={p2['reinitialized_from_real_md']['md_50ns_to_100ns']['mae_A']:.3f}A) | "
            f"90%-PI cov: 5ns={p3['t_5ns']['empirical_coverage_90pct_PI']:.1f}% -> 100ns={p3['t_100ns']['empirical_coverage_90pct_PI']:.1f}%"
        )

    # 4. Controlled 7-Way Causal Architecture Ablations (verified once committed)
    ab_path = os.path.join(RESULTS_DIR, "v41_causal_ablations_atlas82.json")
    if os.path.exists(ab_path):
        ab = load_json("v41_causal_ablations_atlas82.json")
        variants = ab["variants"]
        assert len(variants) == 7, f"Expected 7 causal ablation variants, got {len(variants)}"
        assert variants["no_metzler_unconstrained"]["test_82"]["neg_prob_pct"] > 10.0
        assert variants["full_dpsa_no_mdcath"]["test_82"]["neg_prob_pct"] == 0.0
        print(f"  [Causal Ablations] Verified all {len(variants)} matched-budget variants on ATLAS-82.")
    print("PASS: All DPSA v4.1.0 reproducibility, statistical, and physical-validity audits verified.")


def verify_v50_omniprot() -> None:
    print("\n" + "=" * 88)
    print("10. DPSA-OmniProt-v5.0 UNIFIED PURE-PHYSICS (77.98M, 0 FROZEN ESM-2) BENCHMARKS")
    print("=" * 88)
    sys.path.insert(0, os.path.join(ROOT, "atlas300k"))
    from verify_v50_leakage import run_audit as run_v50_leakage

    lk = run_v50_leakage()
    assert lk["counts"]["total_training_3d_trajectories"] == 5957
    assert lk["overlaps"]["mdcath_train_vs_unseen470_cath_h_superfamily"] == 0
    assert lk["overlaps"]["mdcath_train_vs_atlas_test_pdb4"] == 0
    assert lk["overlaps"]["mdcath_train_vs_atlas_val_test_max_6mer"] <= 0.15

    v5 = load_json("v50_omniprot_78m_unified.json")
    st5 = load_json("v50_stats_failure_audit.json")
    ck5 = load_json("v50_empirical_ck_calibration.json")
    m5 = v5["alphaflow_official_metrics"]
    m4 = v5["v40_official_metrics"]
    md5 = v5["mdcath_unseen_5T_3d_unfolding"]
    omm5 = v5["openmm86_amber14sb_gbn2_10prot_audit"]["DPSA_v50_OmniProt_78M"]

    assert v5["trainable_params"] == 77976920 and v5["frozen_esm2_params"] == 0
    assert v5["n_atlas_test_proteins"] == 82 and v5["total_allatom_models"] == 20500
    assert abs(m5["pairwise_rmsd_r"] - 0.8503) < 0.001
    assert abs(m5["global_rmsf_r"] - 0.8464) < 0.001
    assert abs(m5["per_target_rmsf_r"] - 0.8945) < 0.001
    assert abs(m5["rmwd"] - 2.1682) < 0.001
    assert abs(m5["rmwd_var"] - 1.0086) < 0.001
    assert abs(m5["md_pca_w2"] - 1.2645) < 0.001
    assert abs(m5["weak_contacts_j"] - 0.6240) < 0.001
    assert abs(m5["transient_contacts_j"] - 0.4043) < 0.001
    assert abs(m5["exposed_residue_j"] - 0.6962) < 0.001
    assert abs(m5["exposed_mi_rho"] - 0.3741) < 0.001

    wl = st5["atlas_82_official_win_loss"]
    assert wl["DPSA_v30_3.15M_ESM2"]["n_wins"] == 13
    assert wl["DPSA_v40_49.2M_ESM2"]["n_wins"] == 12
    assert wl["ESMFlow_MD_Templates_Distilled"]["n_wins"] == 10
    assert wl["ESMFlow_MD_Templates"]["n_wins"] == 9
    assert wl["AlphaFlow_MD_Templates"]["n_wins"] == 4

    assert md5["n_trajs_evaluated"] == 755
    assert md5["overall"]["pooled_3d_rmsd_spearman"] > 0.895
    assert md5["per_temperature"]["320K"]["ca_rmsd_mae_A"] < 0.90
    assert md5["per_temperature"]["320K"]["rg_mae_A"] < 0.35

    p2 = ck5["pillar_2_empirical_md_chapman_kolmogorov"]
    p3 = ck5["pillar_3_uncertainty_calibration_3rep_md"]
    assert p2["direct_0_to_100ns"]["mae_A"] < 1.20
    assert p2["reinitialized_from_real_md"]["md_50ns_to_100ns"]["pearson_r"] > 0.90
    assert p3["t_100ns"]["empirical_coverage_90pct_PI"] > 80.0
    assert omm5["n_pass"] == 10 and omm5["rama_allow_mean"] > 97.0 and omm5["e_min_mean"] < -130.0
    print(
        f"  [ATLAS-82 Official] PW_r={m5['pairwise_rmsd_r']:.3f} | Global_RMSF_r={m5['global_rmsf_r']:.3f} | "
        f"RMWD={m5['rmwd']:.3f}A | TransJ={m5['transient_contacts_j']:.3f} | ExpJ={m5['exposed_residue_j']:.3f}"
    )
    print(
        f"  [Auto Win/Loss] vs v3.0: 13/13 | vs v4.0: 12/13 | vs ESMFlow-Dist: 10/13 | "
        f"vs ESMFlow-Full (650M): 9/13 | vs AlphaFlow-Full: 4/13"
    )
    print(
        f"  [mdCATH 5-T 3D Unfolding] 755 unseen trajs (320-450K): Pooled Spearman={md5['overall']['pooled_3d_rmsd_spearman']:.4f} | "
        f"320K RMSD MAE={md5['per_temperature']['320K']['ca_rmsd_mae_A']:.3f}A, Rg MAE={md5['per_temperature']['320K']['rg_mae_A']:.3f}A"
    )
    print(
        f"  [Calibration & OpenMM 8.6] 100ns 90%-PI={p3['t_100ns']['empirical_coverage_90pct_PI']:.1f}% (v4.0: 58.2%) | "
        f"OpenMM 10/10 PASS (E_min={omm5['e_min_mean']:.1f}, 2ps drift={omm5['md_drift_mean']:.2f}A)"
    )
    print("PASS: All DPSA-OmniProt-v5.0 unified pure-physics assertions verified.")


def main() -> int:
    verify_split()
    verify_mdcath4704_main()
    verify_wetlab_and_3d()
    verify_chignolin_and_polymer()
    verify_v20_frontiers()
    verify_v30_frontiers()
    verify_v40_scaling()
    verify_v41_audits()
    verify_v50_omniprot()
    print("\n" + "=" * 88)
    print("ALL REPRODUCIBILITY CHECKS AND NUMERIC ASSERTIONS PASSED.")
    print("=" * 88)
    return 0


if __name__ == "__main__":
    sys.exit(main())

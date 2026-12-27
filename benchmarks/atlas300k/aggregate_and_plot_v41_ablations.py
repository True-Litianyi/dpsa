#!/usr/bin/env python3
"""
Aggregate all 7 controlled v4.1.0 causal ablation JSONs into `benchmarks/results/v41_causal_ablations_atlas82.json`
and render the 4-panel scientific audit figure `assets/v41_causal_ablation_and_stats.png`:
  Panel A: Strictly Controlled 7-Way Causal Architecture Ablations on ATLAS-82 (RMSF r, Kin-100 r, Mean-Shift RMSD)
  Panel B: Paired Bootstrap (B=10,000) Effect Sizes (Cohen's d_z) & Per-Protein Win Rates (v4.0 vs v3.0)
  Panel C: Empirical MD Chapman-Kolmogorov Re-Initialization (0/10/20/50 -> 100 ns) & 3-Replicate PI Calibration
  Panel D: Mechanistic Failure-Case Diagnosis (RMWD vs Intrinsic MD Flexibility, Spearman rho = +0.802)
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(THIS_DIR))
RESULTS_DIR = os.path.join(REPO_ROOT, "benchmarks", "results")
OUT_JSON = os.path.join(RESULTS_DIR, "v41_causal_ablations_atlas82.json")
OUT_PNG = os.path.join(REPO_ROOT, "assets", "v41_causal_ablation_and_stats.png")

VARIANT_ORDER = [
    ("eval_v40_full_with_mdcath", "Full DPSA v4.0\n(+mdCATH-514)"),
    ("full_dpsa_no_mdcath", "DPSA (No mdCATH,\nATLAS-1112 only)"),
    ("no_semigroup_direct_mlp", "No Semigroup\n(Direct Time MLP)"),
    ("no_metzler_unconstrained", "No Metzler\n(Unconstrained W)"),
    ("matched_neural_ode", "Matched Latent\nNeural ODE (RK2)"),
    ("no_physics_priors", "No Physics Priors\n(No ANM/GNM)"),
    ("no_esm2_physics_only", "No ESM-2 (0 Frozen,\nPhysics Only)"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True, help="Directory containing ablation_*.json files")
    args = ap.parse_args()

    variants = {}
    for key, _ in VARIANT_ORDER:
        fp = os.path.join(args.raw_dir, f"ablation_{key}.json")
        if not os.path.exists(fp):
            raise FileNotFoundError(f"Missing ablation JSON: {fp}")
        with open(fp, "r", encoding="utf-8") as f:
            d = json.load(f)
        # Keep summary + compact per_protein stats
        variants[key] = d

    agg = {
        "version": "v4.1.0",
        "protocol": (
            "Strictly controlled Stage-1 causal architecture ablations on identical 1,112 ATLAS train / "
            "39 val / 82 unseen official atlas_test.csv proteins, identical k=32 multi-scale graph, "
            "identical 9-layer dim=384 geometric transformer encoder, identical AdamW schedule, seed=42, "
            "and 18-epoch matched budget (plus published v4.0 checkpoint with mdCATH-514 pretraining)."
        ),
        "variants": variants,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2)
    print(f"Saved aggregated causal ablations -> {OUT_JSON}")

    # Load statistical & empirical CK audits for Panels B, C, D
    with open(os.path.join(RESULTS_DIR, "v41_stats_failure_audit.json"), "r", encoding="utf-8") as f:
        st = json.load(f)
    with open(os.path.join(RESULTS_DIR, "v41_empirical_ck_calibration.json"), "r", encoding="utf-8") as f:
        ck = json.load(f)
    with open(os.path.join(RESULTS_DIR, "v40_atlas_82prot_scaling_49m.json"), "r", encoding="utf-8") as f:
        v4 = json.load(f)

    # Print clean summary table
    print("\n=== CONTROLLED 7-WAY CAUSAL ABLATIONS ON ATLAS-82 ===")
    hdr = f"{'Variant':26s} | {'TrainP':8s} | {'FrozP':6s} | {'RMSF_r':6s} | {'Glob_r':6s} | {'PW_r':6s} | {'Mu(A)':6s} | {'K100_r':6s} | {'K100MAE':7s} | {'Neg%':6s} | {'MassErr':8s} | {'Ex200A':6s}"
    print(hdr)
    print("-" * len(hdr))
    for k, _ in VARIANT_ORDER:
        v = variants[k]
        t = v["test_82"]
        print(
            f"{k:26s} | {v['trainable_params']/1e6:6.2f}M | {v['frozen_esm2_params']/1e6:5.1f}M | "
            f"{t['rmsf_r_med']:6.4f} | {t['global_rmsf_r']:6.4f} | {t['pw_r']:6.4f} | {t['mu_rmsd_A']:6.3f} | "
            f"{t['kin100_r']:6.4f} | {t['kin100_mae_A']:7.4f} | {t['neg_prob_pct']:5.1f}% | "
            f"{t['max_mass_err']:8.2e} | {t['extrap200_max_disp_A']:6.2f}"
        )

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.0), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel A: Controlled 7-Way Causal Architecture Ablation (Horizontal grouped bars)
    ax = axes[0, 0]
    labels_a = [lbl for _, lbl in VARIANT_ORDER]
    y = np.arange(len(VARIANT_ORDER))[::-1]
    rmsf_v = [variants[k]["test_82"]["rmsf_r_med"] for k, _ in VARIANT_ORDER]
    kin_v = [variants[k]["test_82"]["kin100_r"] for k, _ in VARIANT_ORDER]
    pw_v = [variants[k]["test_82"]["pw_r"] for k, _ in VARIANT_ORDER]
    h = 0.25
    b1 = ax.barh(y + h, rmsf_v, height=h, color="#1d6fb8", label="Per-Target RMSF r (med ↑)")
    b2 = ax.barh(y, pw_v, height=h, color="#0ea5e9", label="Cross-Protein PW r (↑)")
    b3 = ax.barh(y - h, kin_v, height=h, color="#10b981", label="100 ns Kinetics r (↑)")
    for i, (k, _) in enumerate(VARIANT_ORDER):
        t = variants[k]["test_82"]
        yi = y[i]
        ax.text(rmsf_v[i] + 0.008, yi + h, f"{rmsf_v[i]:.3f}", va="center", fontsize=7.5, fontweight="bold", color="#0f4c81")
        ax.text(pw_v[i] + 0.008, yi, f"{pw_v[i]:.3f}", va="center", fontsize=7.4, fontweight="bold", color="#0369a1")
        ax.text(kin_v[i] + 0.008, yi - h, f"{kin_v[i]:.3f}", va="center", fontsize=7.3, color="#047857")
        if t["neg_prob_pct"] > 0.1:
            ax.text(0.02, yi, f"⚠ {t['neg_prob_pct']:.1f}% neg prob, mass err={t['max_mass_err']:.1f}, 200ns={t['extrap200_max_disp_A']:.0f}Å",
                    va="center", fontsize=7.2, fontweight="bold", color="#b91c1c",
                    bbox=dict(boxstyle="round,pad=0.18", fc="#fef2f2", ec="#ef4444", lw=0.8))
    ax.set_yticks(y)
    ax.set_yticklabels(labels_a, fontsize=8.4)
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(-0.6, 7.25)
    ax.set_xlabel("Unseen ATLAS-82 Correlation Score (Higher is Better)", fontsize=9.2, fontweight="bold")
    ax.set_title(
        "A. Strictly Controlled 7-Way Causal Architecture Ablation (Seed 42)\n"
        "Matched 9-Layer k=32 Encoder & 18-Epoch Budget on 1,112 ATLAS Proteins",
        fontsize=10.3, fontweight="bold", loc="left", pad=8,
    )
    ax.legend(fontsize=7.6, frameon=False, loc="upper center", ncol=3)

    # Panel B: Paired Bootstrap Effect Sizes & Win Rates (v4.0 vs v3.0, n=82)
    ax = axes[0, 1]
    pstats = st["atlas_82_paired_v40_vs_v30_n10000_bootstrap"]
    pstats_sorted = sorted(pstats, key=lambda r: r["cohen_dz_improvement"])
    yb = np.arange(len(pstats_sorted))
    dzs = [r["cohen_dz_improvement"] for r in pstats_sorted]
    wins = [r["win_rate_v40_over_v30_pct"] for r in pstats_sorted]
    sigs = [r["significant_holm_005"] for r in pstats_sorted]
    cols = ["#1d6fb8" if s else "#94a3b8" for s in sigs]
    bars = ax.barh(yb, dzs, color=cols, height=0.68)
    for b, dz, wr, s in zip(bars, dzs, wins, sigs):
        tag = f"d={dz:+.2f} | win {wr:.0f}% {'*' if s else '(n.s.)'}"
        ax.text(dz + 0.03, b.get_y() + b.get_height() / 2, tag, va="center", fontsize=7.6,
                fontweight="bold" if s else "normal", color="#0f172a" if s else "#64748b")
    ax.set_yticks(yb)
    ax.set_yticklabels([r["label"] for r in pstats_sorted], fontsize=8.2)
    ax.set_xlim(0.0, 2.75)
    ax.set_xlabel("Paired Improvement Effect Size (Cohen's d_z, B=10,000 Bootstrap)", fontsize=9.0, fontweight="bold")
    ax.set_title(
        "B. Paired Statistical Significance (ATLAS-82: v4.0 vs v3.0)\n"
        "11/12 Metrics Significant After Holm-Bonferroni (p < 0.002; * p_Holm < 0.05)",
        fontsize=10.3, fontweight="bold", loc="left", pad=8,
    )

    # Panel C: Empirical MD Chapman-Kolmogorov Re-Initialization & 3-Replicate Calibration
    ax = axes[1, 0]
    p2 = ck["pillar_2_empirical_md_chapman_kolmogorov"]
    p3 = ck["pillar_3_uncertainty_calibration_3rep_md"]
    ck_x = ["Direct\n0→100 ns", "MD Reinit\n10→100 ns", "MD Reinit\n20→100 ns", "MD Reinit\n50→100 ns"]
    ck_mae = [
        p2["direct_0_to_100ns"]["mae_A"],
        p2["reinitialized_from_real_md"]["md_10ns_to_100ns"]["mae_A"],
        p2["reinitialized_from_real_md"]["md_20ns_to_100ns"]["mae_A"],
        p2["reinitialized_from_real_md"]["md_50ns_to_100ns"]["mae_A"],
    ]
    ck_r = [
        p2["direct_0_to_100ns"]["pearson_r"],
        p2["reinitialized_from_real_md"]["md_10ns_to_100ns"]["pearson_r"],
        p2["reinitialized_from_real_md"]["md_20ns_to_100ns"]["pearson_r"],
        p2["reinitialized_from_real_md"]["md_50ns_to_100ns"]["pearson_r"],
    ]
    xc = np.arange(len(ck_x))
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    b_mae = ax.bar(xc - 0.16, ck_mae, width=0.32, color="#1d6fb8", label="100 ns MAE (Å ↓)")
    l_r = ax2.plot(xc + 0.16, ck_r, "-o", color="#10b981", lw=2.3, ms=7, label="100 ns Pearson r (↑)")
    for b, v in zip(b_mae, ck_mae):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}Å", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0f4c81")
    for xi, rv in zip(xc + 0.16, ck_r):
        ax2.text(xi, rv + 0.008, f"{rv:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#047857")
    ax.set_xticks(xc)
    ax.set_xticklabels(ck_x, fontsize=8.5)
    ax.set_ylim(0.55, 1.44)
    ax2.set_ylim(0.71, 0.87)
    ax.set_ylabel("100 ns Displacement MAE (Å ↓)", fontsize=9.0, fontweight="bold", color="#0f4c81")
    ax2.set_ylabel("100 ns Pearson r (↑)", fontsize=9.0, fontweight="bold", color="#047857")
    # Honest inset box showing 3-replicate calibration under-dispersion at long tau
    cal_txt = (
        f"3-Rep MD Calibration (Honest Audit):\n"
        f"• 5 ns:  90%-PI cov = {p3['t_5ns']['empirical_coverage_90pct_PI']:.1f}% (ρ_unc={p3['t_5ns']['uncertainty_error_spearman']:.2f})\n"
        f"• 20 ns: 90%-PI cov = {p3['t_20ns']['empirical_coverage_90pct_PI']:.1f}% (ρ_unc={p3['t_20ns']['uncertainty_error_spearman']:.2f})\n"
        f"• 100 ns: 90%-PI cov = {p3['t_100ns']['empirical_coverage_90pct_PI']:.1f}% (under-dispersed:\n"
        f"  CRPS trained on 3-rep mean; ρ_unc={p3['t_100ns']['uncertainty_error_spearman']:.2f})"
    )
    ax.text(0.02, 0.04, cal_txt, transform=ax.transAxes, fontsize=7.3, va="bottom",
            bbox=dict(boxstyle="round,pad=0.35", fc="#fffbeb", ec="#f59e0b", lw=1.0), color="#78350f")
    ax.set_title(
        "C. Empirical MD Chapman-Kolmogorov & Uncertainty Calibration\n"
        "Semigroup Re-Initialization Strictly Improves Real-MD 100 ns Forecast",
        fontsize=10.3, fontweight="bold", loc="left", pad=8,
    )

    # Panel D: Mechanistic Failure-Case Diagnosis (RMWD vs MD Intrinsic Flexibility)
    ax = axes[1, 1]
    import csv as _csv
    seq_len = {}
    with open(os.path.join(REPO_ROOT, "benchmarks", "splits", "atlas_test_82.csv"), "r", encoding="utf-8") as f:
        for r in _csv.DictReader(f):
            seq_len[r["name"]] = len(r["seqres"].strip()) if r.get("seqres") else 150
    md_pw = np.array([r["md_pairwise"] for r in v4["per_protein_82"]])
    rmwds = np.array([np.hypot(r["emd_mean"], r["emd_var"]) for r in v4["per_protein_82"]])
    lens = np.array([seq_len.get(r["name"], 150) for r in v4["per_protein_82"]])
    nms = [r["name"] for r in v4["per_protein_82"]]
    sc = ax.scatter(md_pw, rmwds, c=lens, cmap="viridis", s=44, alpha=0.88, edgecolors="white", linewidths=0.5)
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("Sequence Length (AA)", fontsize=8.5)
    # Annotate top 4 worst failure cases with non-overlapping offsets
    worst_idx = np.argsort(rmwds)[-4:]
    offsets = {
        "6p5x_B": (-2.4, 0.15),
        "7c45_A": (-2.4, 0.15),
        "6tgk_C": (-2.2, 0.55),
        "6xrx_A": (-1.6, -0.75),
    }
    for idx in worst_idx:
        nm_i = nms[idx]
        dx, dy = offsets.get(nm_i, (0.3, 0.25))
        ax.annotate(
            f"{nm_i} ({lens[idx]} AA)",
            xy=(md_pw[idx], rmwds[idx]),
            xytext=(md_pw[idx] + dx, rmwds[idx] + dy),
            fontsize=7.7, fontweight="bold", color="#991b1b",
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=0.9),
        )
    corr_d = st["atlas_82_failure_case_analysis"]["error_correlations_spearman"]
    ax.text(
        0.03, 0.94,
        f"Spearman(RMWD, MD Flexibility) = +{corr_d['rmwd_vs_md_flexibility']:.3f}\n"
        f"Spearman(RMWD, Length L)       = +{corr_d['rmwd_vs_length_L']:.3f}\n"
        f"Diagnosis: Large-amplitude (>8 Å) hinge/tail\n"
        f"transitions—not protein length—drive tail RMWD.",
        transform=ax.transAxes, va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#94a3b8", lw=1.0),
    )
    ax.set_xlabel("Ground-Truth MD Intrinsic Flexibility (MD Pairwise RMSD, Å)", fontsize=9.2, fontweight="bold")
    ax.set_ylabel("DPSA v4.0 Per-Protein RMWD Error (Å ↓)", fontsize=9.2, fontweight="bold")
    ax.set_title(
        "D. ATLAS-82 Failure-Case Diagnosis (All 82 Unseen Test Proteins)\n"
        "Worst Outliers Concentrated in Extreme Flexible Hinges (6p5x_B, 7c45_A)",
        fontsize=10.3, fontweight="bold", loc="left", pad=8,
    )

    fig.suptitle(
        "DPSA v4.1.0 Scientific Validation Suite: Causal Architecture Ablations, Statistical Rigor, Empirical CK & Failure Analysis",
        fontsize=12.6, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.945])
    plt.savefig(OUT_PNG, dpi=200)
    plt.close(fig)
    print(f"Saved 4-panel v4.1.0 scientific validation figure -> {OUT_PNG}")


if __name__ == "__main__":
    main()

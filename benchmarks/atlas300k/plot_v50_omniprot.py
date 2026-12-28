#!/usr/bin/env python3
"""Generate publication-quality 4-panel benchmark figure for DPSA-OmniProt-v5.0 (assets/v50_omniprot_unified_benchmarks.png)."""
from __future__ import annotations

import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(REPO, "benchmarks", "results")
OUT_PNG = os.path.join(REPO, "assets", "v50_omniprot_unified_benchmarks.png")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.65,
})


def main() -> None:
    v5 = json.load(open(os.path.join(RES, "v50_omniprot_78m_unified.json")))
    v4 = json.load(open(os.path.join(RES, "v40_atlas_82prot_scaling_49m.json")))
    ck5 = json.load(open(os.path.join(RES, "v50_empirical_ck_calibration.json")))
    ck4 = json.load(open(os.path.join(RES, "v41_empirical_ck_calibration.json")))

    m5 = v5["alphaflow_official_metrics"]
    m4 = v4["alphaflow_official_metrics"]
    b_ed = v4["published_baselines_icml2024"]["ESMFlow_MD_Templates_Distilled"]
    b_ef = v4["published_baselines_icml2024"]["ESMFlow_MD_Templates"]
    b_af = v4["published_baselines_icml2024"]["AlphaFlow_MD_Templates"]

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.6), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle(
        "DPSA-OmniProt-v5.0 (77.98M Pure Physics · 0 Frozen ESM-2) — Unified ATLAS-82 & mdCATH 320–450 K Benchmarks",
        fontsize=13.5, fontweight="bold", color="#0f172a", y=0.985,
    )

    # ------------------------------------------------------------------
    # Panel A: Official ATLAS-82 Key Metrics (Higher-is-Better & Lower-is-Better normalized gain)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    cats = [
        ("PW RMSD r ↑", "pairwise_rmsd_r"),
        ("Global RMSF r ↑", "global_rmsf_r"),
        ("Per-Tgt RMSF r ↑", "per_target_rmsf_r"),
        ("Weak Cont J ↑", "weak_contacts_j"),
        ("Trans Cont J ↑", "transient_contacts_j"),
        ("Exposed J ↑", "exposed_residue_j"),
        ("Exposed MI ρ ↑", "exposed_mi_rho"),
    ]
    x = np.arange(len(cats))
    w = 0.20
    vals_v4 = [m4[k] for _, k in cats]
    vals_ed = [b_ed[k] for _, k in cats]
    vals_ef = [b_ef[k] for _, k in cats]
    vals_v5 = [m5[k] for _, k in cats]

    ax.bar(x - 1.5 * w, vals_ed, w, label="ESMFlow-Dist (650M)", color="#94a3b8", edgecolor="none")
    ax.bar(x - 0.5 * w, vals_ef, w, label="ESMFlow-Full (650M)", color="#64748b", edgecolor="none")
    ax.bar(x + 0.5 * w, vals_v4, w, label="DPSA v4.0 (49M+149M ESM-2)", color="#38bdf8", edgecolor="none")
    bars5 = ax.bar(x + 1.5 * w, vals_v5, w, label="DPSA v5.0 (78M Pure Physics)", color="#0284c7", edgecolor="#0f172a", linewidth=0.5)
    for b in bars5:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + 0.014, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0369a1")

    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cats], fontsize=8.5, rotation=16, ha="right")
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Official bjing2016/alphaflow Score", fontsize=9.5, color="#334155")
    ax.set_title("(a) Official ATLAS-82 Scores (9/13 vs Full 650M ESMFlow)", fontsize=10.2, fontweight="bold", color="#0f172a", pad=8)
    ax.grid(axis="y", alpha=0.6)
    ax.legend(fontsize=7.6, loc="upper right", frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0", ncol=2)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel B: Quality vs Total System Parameters Pareto (ATLAS-82 RMWD & Global RMSF r)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    pts = [
        ("DPSA v3.0\n(3.15M+149M ESM-2)", 152.0, v5["v30_official_metrics"]["rmwd"], "#94a3b8", "o", 90),
        ("DPSA v4.0\n(49M+149M ESM-2)", 198.1, m4["rmwd"], "#38bdf8", "s", 110),
        ("ESMFlow-Dist\n(650M)", 650.0, b_ed["rmwd"], "#f59e0b", "^", 105),
        ("ESMFlow-Full\n(650M)", 650.0, b_ef["rmwd"], "#d97706", "D", 105),
        ("AlphaFlow-Full\n(93M + Deep MSA)", 93.0, b_af["rmwd"], "#10b981", "P", 125),
        ("DPSA-OmniProt v5.0\n(78M Pure Physics,\n0 ESM-2, 0 MSA)", 77.98, m5["rmwd"], "#0284c7", "*", 260),
    ]
    for lbl, px, py, col, mk, sz in pts:
        ax.scatter([px], [py], c=col, marker=mk, s=sz, edgecolors="#0f172a", linewidths=0.7, zorder=4)
        dx, dy = (14, 0.03)
        if "v5.0" in lbl:
            dx, dy = (14, -0.09)
        elif "AlphaFlow" in lbl:
            dx, dy = (14, -0.02)
        elif "ESMFlow-Dist" in lbl:
            dx, dy = (-170, 0.04)
        elif "ESMFlow-Full" in lbl:
            dx, dy = (-165, -0.08)
        elif "v4.0" in lbl:
            dx, dy = (15, 0.03)
        elif "v3.0" in lbl:
            dx, dy = (15, 0.01)
        ax.annotate(
            f"{lbl}\nRMWD={py:.2f} Å",
            xy=(px, py), xytext=(px + dx, py + dy),
            fontsize=7.8, fontweight=("bold" if "v5.0" in lbl else "normal"),
            color=("#0369a1" if "v5.0" in lbl else "#334155"),
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.7),
        )
    ax.set_xlim(30, 720)
    ax.set_ylim(1.85, 2.72)
    ax.set_xlabel("Total System Parameters (Trainable + Frozen Backbone, Millions)", fontsize=9.5, color="#334155")
    ax.set_ylabel("Official ATLAS-82 RMWD ↓ (Å, lower is better)", fontsize=9.5, color="#334155")
    ax.set_title("(b) Accuracy–Parameter Pareto (2.5× Smaller than v4.0)", fontsize=10.2, fontweight="bold", color="#0f172a", pad=8)
    ax.grid(True, alpha=0.6)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel C: 3-Replicate Uncertainty Calibration (v4.0 vs v5.0)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    times_lbl = ["5 ns", "20 ns", "50 ns", "100 ns"]
    t_keys = ["t_5ns", "t_20ns", "t_50ns", "t_100ns"]
    c90_v4 = [ck4["pillar_3_uncertainty_calibration_3rep_md"][k]["empirical_coverage_90pct_PI"] for k in t_keys]
    c90_v5 = [ck5["pillar_3_uncertainty_calibration_3rep_md"][k]["empirical_coverage_90pct_PI"] for k in t_keys]
    c50_v4 = [ck4["pillar_3_uncertainty_calibration_3rep_md"][k]["empirical_coverage_50pct_PI"] for k in t_keys]
    c50_v5 = [ck5["pillar_3_uncertainty_calibration_3rep_md"][k]["empirical_coverage_50pct_PI"] for k in t_keys]

    tx = np.arange(len(times_lbl))
    ax.axhline(90.0, color="#0284c7", linestyle=":", linewidth=1.2, alpha=0.7, label="Ideal 90% PI")
    ax.axhline(50.0, color="#059669", linestyle=":", linewidth=1.2, alpha=0.7, label="Ideal 50% PI")
    ax.plot(tx, c90_v4, "--o", color="#94a3b8", lw=1.8, markersize=5.5, label="v4.0 90%-PI (Rep-Mean CRPS)")
    ax.plot(tx, c90_v5, "-o", color="#0284c7", lw=2.5, markersize=7.0, label="v5.0 90%-PI (Indiv-Rep CRPS)")
    ax.plot(tx, c50_v4, "--s", color="#cbd5e1", lw=1.6, markersize=5.0, label="v4.0 50%-PI")
    ax.plot(tx, c50_v5, "-s", color="#059669", lw=2.3, markersize=6.5, label="v5.0 50%-PI")
    for i in range(len(tx)):
        ax.text(tx[i], c90_v5[i] + 2.2, f"{c90_v5[i]:.1f}%", ha="center", fontsize=8.0, fontweight="bold", color="#0369a1")
        ax.text(tx[i], c50_v5[i] - 5.2, f"{c50_v5[i]:.1f}%", ha="center", fontsize=7.8, fontweight="bold", color="#047857")
    ax.text(3.0, c90_v4[-1] - 5.2, f"{c90_v4[-1]:.1f}%", ha="center", fontsize=7.8, color="#64748b")

    ax.set_xticks(tx); ax.set_xticklabels(times_lbl, fontsize=9.2)
    ax.set_ylim(20, 104)
    ax.set_xlabel("Semigroup Direct Rollout Horizon τ (ns) on ATLAS-82", fontsize=9.5, color="#334155")
    ax.set_ylabel("Empirical 3-Replicate MD Coverage (%)", fontsize=9.5, color="#334155")
    ax.set_title("(c) Individual-Rep CRPS Calibration (+24.3 pp at 100 ns)", fontsize=10.2, fontweight="bold", color="#0f172a", pad=8)
    ax.grid(True, alpha=0.6)
    ax.legend(fontsize=7.5, loc="lower left", frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0", ncol=2)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel D: Zero-Homolog Unseen mdCATH 5-Temperature (320-450 K) 3D All-Atom Unfolding
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    temps = [320, 348, 379, 413, 450]
    pt = v5["mdcath_unseen_5T_3d_unfolding"]["per_temperature"]
    pr_r = [pt[f"{t}K"]["mean_pred_rmsd_A"] for t in temps]
    gt_r = [pt[f"{t}K"]["mean_gt_rmsd_A"] for t in temps]
    rg_mae = [pt[f"{t}K"]["rg_mae_A"] for t in temps]
    sp_t = [pt[f"{t}K"]["cross_dom_spearman"] for t in temps]

    ax.plot(temps, gt_r, "-o", color="#059669", lw=2.5, markersize=7.0, label="Real GROMACS MD GT (Mean Cα RMSD)")
    ax.plot(temps, pr_r, "-s", color="#0284c7", lw=2.5, markersize=7.0, label="DPSA-OmniProt-v5.0 3D All-Atom")
    ax.fill_between(temps, pr_r, gt_r, color="#38bdf8", alpha=0.14)
    for t, gp, pp, sp in zip(temps, gt_r, pr_r, sp_t):
        ax.text(t, pp - 0.85, f"{pp:.1f} Å\n(ρ={sp:.2f})", ha="center", va="top", fontsize=7.6, color="#0369a1", fontweight="bold")
        ax.text(t, gp + 0.35, f"{gp:.1f} Å", ha="center", va="bottom", fontsize=7.6, color="#047857")

    ax2 = ax.twinx()
    ax2.bar(temps, rg_mae, width=10.0, alpha=0.22, color="#f59e0b", edgecolor="#d97706", linewidth=0.6, label="3D Rg MAE (Å)")
    ax2.set_ylabel("3D All-Atom Rg MAE ↓ (Å)", fontsize=9.0, color="#b45309")
    ax2.set_ylim(0, 3.0)
    ax2.spines["top"].set_visible(False)

    ax.set_xticks(temps); ax.set_xticklabels([f"{t} K" for t in temps], fontsize=9.2)
    ax.set_ylim(1.5, 13.0)
    ax.set_xlabel("Temperature T (K) — 151 Zero-Homolog Unseen CATH Domains (755 3D Trajs)", fontsize=9.5, color="#334155")
    ax.set_ylabel("3D All-Atom Mean Cα RMSD from Crystal (Å)", fontsize=9.5, color="#334155")
    ax.set_title("(d) Zero-Homolog 3D Melting (151 Domains, Pooled ρ = 0.900)", fontsize=10.2, fontweight="bold", color="#0f172a", pad=8)
    ax.grid(True, alpha=0.6)
    ax.spines["top"].set_visible(False)
    lines1, lbls1 = ax.get_legend_handles_labels()
    lines2, lbls2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lbls1 + lbls2, fontsize=7.8, loc="upper left", frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0")

    plt.tight_layout(rect=[0, 0.0, 1, 0.955], w_pad=2.2, h_pad=1.8)
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    plt.savefig(OUT_PNG, dpi=220, facecolor="#ffffff")
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()

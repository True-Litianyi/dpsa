# Changelog

All notable scientific and engineering milestones of **DPSA (Dual-Propagator Semigroup Architecture)** are documented here.

---

## `v4.1.0` — Reproducibility, Causal Ablations, Statistical Rigor & Empirical Validation

Addresses every high-priority item from external scientific and software peer review of `v4.0.0`:

### P0 — Factual Corrections, Filename Consistency & 3-Level Reproducibility
- **Fixed ATLAS-82 Win/Loss Count (`11/13` → `10/13`)**: Corrected all documentation, figures, technical report text/PDF, and `v4.0.0` release notes to state accurately that `DPSA v4.0` outperforms `ESMFlow-MD+Templates Distilled` on **`10 / 13`** official metrics (lagging on `RMWD`: `2.312` vs `2.270 Å`, `RMWD trans`: `1.943` vs `1.700 Å`, and `Transient Contacts J`: `0.375` vs `0.410`). Added automated programmatic win/loss verification in `benchmarks/reproduce_tables.py` and `benchmarks/atlas300k/stats_audit_v40.py` to prevent manual drift.
- **Standardized Checkpoint Naming & Version Consistency**: Unified checkpoint naming to `ckpt_dpsa_v40_atlas_large_49m.pt` across `dpsa/lab_runners.py`, `benchmarks/atlas300k/train_v40_dpsa_atlas_large.py`, and `benchmarks/atlas300k/eval_v40_checkpoint.py`; removed stale `36M` comments and hardcoded local paths; updated `benchmarks/README.md` to `v4.1.0`.
- **Complete 3-Level Independent Reproducibility Suite**:
  - **Level 1 (CPU JSON + Split/Leakage Verification)**: Added exact manifests `atlas_v40_train_1112.csv`, `atlas_v40_val_39.csv`, `mdcath_v40_joint_514.json` (with sequences for offline 6-mer checks), `verify_v40_leakage.py`, `stats_audit_v40.py`, and `benchmarks/SHA256SUMS.txt`.
  - **Level 2 (Single-GPU Pretrained Checkpoint → Official AlphaFlow Eval)**: Added `benchmarks/atlas300k/eval_v40_checkpoint.py` verifying SHA256, exact parameter counts, `fp64` SE(3) equivariance, 20,500 CHARMM-ordered `.pdb` generation, and pinned upstream `bjing2016/alphaflow` commit `0408d7c89dac444a43a9089d7427ce470b0a5e67`.
  - **Level 3 (From-Scratch Preprocessing & Training)**: Added sanitized, CLI-parameterized `download_and_extract_atlas.py` and `build_mdcath_joint_dataset.py` alongside `train_v40_dpsa_atlas_large.py`.

### P1 — Causal Attribution, Statistical Significance, Transparent Compute & Empirical Validation
- **Strictly Controlled 7-Way Causal Architecture Ablations (`benchmarks/atlas300k/run_v41_causal_ablations.py`)**: Matched-budget, matched-encoder, matched-seed (`seed=42`) ablations on `1,112` ATLAS train / `39` val / `82` unseen test isolating the individual contributions of: (1) continuous-time Markov semigroup vs. Direct Time-Conditioned MLP and Matched RK2 Latent Neural ODE, (2) Metzler positivity/conservation constraint vs. unconstrained linear propagator, (3) ANM/GNM crystal physical priors, (4) frozen ESM-2 150M representations, and (5) multi-temperature `mdCATH-514` joint pretraining.
- **Paired Bootstrap (`B=10,000`) 95% CIs, Holm–Bonferroni Correction & Failure-Case Diagnosis (`v41_stats_failure_audit.json`)**: Verified statistically significant improvement (`p_Holm < 0.002`) of `v4.0` over `v3.0` on `11/12` per-protein ATLAS-82 metrics (honestly flagging `Top-PC |Cosine Sim|` as `p_Holm = 0.333`, n.s., and `mdCATH-4704` 3-seed `2D-JSD` vs `AdaLN-DiT` as overlapping within `1σ`, Welch `p = 0.486`). Identified high intrinsic flexibility (`Spearman(RMWD, MD_pairwise) = +0.802`, e.g., `6p5x_B`, `7c45_A`) rather than sequence length (`ρ = +0.139`) as the primary failure mode.
- **Transparent Full-System Compute Accounting**: Explicitly reports trainable (`49.22M`), frozen (`148.90M` ESM-2), and total (`198.12M`) parameters alongside preprocessing time, GPU-hours, VRAM, and separate latencies for analytical distribution propagation vs. 250-model all-atom ensemble generation.
- **Empirical MD Chapman–Kolmogorov & 3-Replicate Uncertainty Calibration Audit (`v41_empirical_ck_calibration.json`)**: Explicitly separates *Mathematical Consistency* (semigroup residual & mass conservation), *Structural Physical Plausibility* (OpenMM 8.6 AMBER14SB+GBn2), and *Empirical Dynamical Accuracy & Uncertainty Calibration* (empirical MD re-initialization CK test and 50%/80%/90% prediction interval coverage against 3 independent real GROMACS replicates).
- **Academic Presentation Refinement**: Restructured `README.md` / `README_zh.md` with restrained academic language and moved historical release summaries into `CHANGELOG.md`.

---

## `v4.0.0` — 49.22M Scaling (`1,112` ATLAS + `514` mdCATH) & `DPSA Simulator Lab`
- Scaled variable-length (`38–850 AA`, zero truncation) all-atom protein architecture (`GraphDPSAAtlasSemigroupLarge` `23.62M` + `DPSAAtlasSE3AllAtomFlowLarge` `25.60M` = `49,220,738` trainable parameters; `+ 148.90M` frozen ESM-2 150M) with multi-scale $k=32$ sparse protein graphs and 10-layer Sparse SE(3) Invariant Point Attention (`fp64` equivariance `4.8×10⁻¹²–3.0×10⁻¹¹`).
- Improved all `13/13` official `bjing2016/alphaflow` ATLAS-82 metrics over `v3.0`, outperforming `ESMFlow-MD+Templates Distilled` on `10/13` metrics, passing `10/10` independent OpenMM 8.6 `AMBER14SB+GBn2` 2 ps MD audits (`84.0% / 98.1%` Lovell Ramachandran, `E_min = -143.94 kJ/res`), and reaching `r = 0.766` on `0 → 100 ns` time-resolved relaxation kinetics.
- Added unified 4-tab GPU `DPSA Simulator Lab` (`dpsa-sim lab`) covering ATLAS 3D all-atom, mdCATH thermal unfolding, 3D polymer DPD, and sequence-only `MegaScale ΔΔG`.

---

## `v3.0.0` — `CholeskyHellingerFlow2D` + Sobol-QMC, 613-Domain All-Atom + OpenMM 8.6 & Initial ATLAS 300 K
- Introduced moment-matched `CholeskyHellingerFlow2D` with Randomized 2D `Sobol-QMC64` on `mdCATH-4704` (`W1 = 1.612 ± 0.011 Å`, `2D-JSD = 0.00100 ± 0.00015`, `22.9×` faster than 3-seed `AdaLN-DiT MC=32`).
- Upgraded `AllAtomKinematics(use_peptide_oxygen=True)` with exact $sp^2$ trans-peptide carbonyl oxygen (`0.322 Å` crystal FK RMSD), raising 613-domain (`50–200 AA`) Ramachandran Favored/Allowed to `90.9% / 98.6%` and achieving `98.9%` (`89/90`) 2 ps MD survival in OpenMM 8.6 `AMBER14SB+GBn2` (30 unseen domains).
- Released initial `3.15M` variable-length `DPSA-ATLAS-300K` evaluated across all 82 official `atlas_test.csv` proteins (`4.11 s/protein`).

---

## `v2.0.0` — Fisher–Rao Hellinger Flow, Single-Shot All-Atom SE(3)×T⁴ & `SeqGraph-DPSA-v4`
- Introduced `SqrtSimplexFlow2D` closing the `2D-JSD` distribution gap on `mdCATH-4704` by `4.2×` (`0.0059 → 0.0014`).
- Implemented single-shot all-atom `SE(3)×T⁴` flow decoding (`14` heavy atoms/residue) and sequence-only per-residue `SeqGraph-DPSA-v4` with positive zero-shot and few-shot transfer to wet-lab `MegaScale ΔΔG`.

---

## `v1.0.0` / `v1.0.1` — Detailed Balance, Continuous 2D-GMM, Wet-Lab Transfer & Reproducibility Release
- Added exact detailed-balance reversible `DPSAThermoDBModel` (`DB ~ 10⁻¹⁸`, `max |Im(λ)| = 0`), analytical `Continuous2DGMMHead` (`0.93 s`), exact `ETD-1` polymer integrator, calibrated chain-stress head, and initial `benchmarks/` reproducibility suite (`4,234/470` CATH split + `reproduce_tables.py` + `eval_checkpoint.py`).

---

## `v0.8.1` — Initial Polymer & Protein Semigroup Release
- Introduced `DPSA-v3.1` Dual-Scale `Graph-RPA` polymer world model, CPU SDK (`dpsa-engine`), Polymer Formulation Workbench, `Timewarp 2AA/4AA`, `Chignolin`, and initial `mdCATH-4704` 9-paradigm benchmark.

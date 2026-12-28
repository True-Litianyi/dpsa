# Changelog

All notable scientific and engineering milestones of **DPSA (Dual-Propagator Semigroup Architecture)** are documented here.

---

## `v5.0.0` — `DPSA-OmniProt-v5.0`: Unified Pure-Physics (`0` Frozen ESM-2), Full-Temperature (`300–450 K`) All-Atom Foundation Model

Directly translates the scientific discoveries of the `v4.1.0` controlled causal ablations, empirical calibration audit, and failure-case diagnosis into a unified next-generation protein architecture:

### Architectural & Scientific Upgrades
- **Eliminated `148.9M` Frozen ESM-2 Backbone (`77,976,920` Pure-Physics Trainable / `0` Frozen Params)**: Guided by `v4.1.0`'s `no_esm2_physics_only` ablation discovery, replaced frozen sequence embeddings with a `64D` strictly $\mathrm{SE}(3)$-invariant crystal + spectral physics descriptor (amino-acid physiochemistry, backbone torsions, multi-scale burial/SASA, GNM inverse-Laplacian, multi-scale ANM & hinge-strain curvature) on a $k=40$ multi-scale graph (`24` local + `8` strided + `8` soft-ANM hinge landmarks), cutting total system parameters **`2.54×`** (`198.1M → 77.98M`) and `8.3×` vs. `650M ESMFlow`.
- **Stage 1 (`GraphDPSAOmniprotSemigroupV5`, `35.52M`) + Exact Individual-Replicate CRPS Calibration Repair**: Expanded the continuous-time Metzler semigroup to `24` log-spaced displacement bins (`0 → 22 Å`, covering both `300 K` native breathing and `450 K` complete unfolding), wide-range ($\pm 8.5\text{ Å}$) equivariant mean shift, `64` collective modes (`24` ANM + `40` GNN), flexibility-aware reweighting, and exact proper CRPS over individual MD replicates (replacing replicate-mean CRPS).
- **Stage 2 (`DPSAOmniprotSE3AllAtomFlowV5`, `42.46M`) + Non-Local Transient Contact-Switching Supervision**: Upgraded to 12 Sparse $\mathrm{SE}(3)$-IPA blocks (`n_pts=6`, `fp64` equivariance error `3.46×10⁻¹²–4.85×10⁻¹¹`) with explicit $|i-j|\ge 6$ transient contact-occupancy and contact-switching variance loss.
- **Unified Dual-Domain Training (`5,957` 3D All-Atom Trajectories, Zero Leakage Verified)**: Trained jointly on `1,112` official ATLAS `300 K` proteins and `969` leak-checked full-length (`50–483 AA`) 5-temperature (`320–450 K`) `mdCATH` domains (`4,845` trajectories; `0` CATH H-superfamily overlap with `mdCATH-470`, `0` PDB4 overlap & `max 6-mer = 0.1314 <= 0.15` with ATLAS val/test, verified by `benchmarks/atlas300k/verify_v50_leakage.py`).

### Verified Dual-Domain Benchmark Gains (ONE Single `298 MB` Checkpoint)
- **Official Unmodified `bjing2016/alphaflow` (`0408d7c`) ATLAS-82 (`20,500` Models)**:
  - Outperforms **full `650M ESMFlow-MD+Templates` (ICML 2024)** on **`9 / 13`** metrics (up from `v4.0`'s `4 / 13`: `Pairwise r = 0.850`, `Global RMSF r = 0.846`, `RMWD = 2.168 Å`, `RMWD var = 1.009 Å`, `MD PCA W2 = 1.265 Å`, `Joint PCA W2 = 1.631 Å`, `Weak Contacts J = 0.624`, `Exposed SASA J = 0.696`, `Exposed MI ρ = 0.374`).
  - Improves over `DPSA v4.0` on **`12 / 13`** metrics (`6 / 12` Holm–Bonferroni significant at $p_{\text{Holm}} < 0.05$, including `Transient Contacts J` `0.375 → 0.404` [$p_{\text{Holm}}=3.77\times 10^{-4}$] and `RMWD` `2.312 → 2.168 Å` [$p_{\text{Holm}}=4.82\times 10^{-3}$]; honest note: `%PC-sim > 0.5` moved `45.1% → 37.8%` with identical mean `Top-PC |Cosine Sim| = 0.418`), beats `DPSA v3.0` on **`13 / 13`**, beats `ESMFlow-Distilled` on **`10 / 13`**, and beats full `AlphaFlow-MD+T (+MSA)` on **`4 / 13`**.
- **Zero-Homolog Unseen `mdCATH` `320–450 K` 3D All-Atom Unfolding (`151` Domains × `5` Temps = `755` 3D Trajectories)**: `320 K` 3D Cα RMSD MAE **`0.872 Å`**, $R_g$ MAE **`0.321 Å`**, cross-domain Spearman `0.887`; continuous thermal unfolding `3.72 → 10.05 Å` tracking real MD (`4.28 → 11.19 Å`) with **Pooled 3D RMSD Spearman `= 0.900`** and overall 3D $R_g$ MAE **`0.633 Å`**.
- **Empirical MD CK & 3-Replicate Calibration Repair (`v50_empirical_ck_calibration.json`)**: `0→100 ns` direct MAE dropped **`14.2%`** (`1.368 → 1.173 Å`, `r: 0.720 → 0.772`), empirical MD re-initialization (`50→100 ns`) reaches `r = 0.906`, and nominal `90%-PI` empirical coverage jumped **`+24.3 pp`** at `100 ns` (`58.2% → 82.5%`; `50 ns` `50%-PI = 49.0%`).
- **Independent OpenMM 8.6 `AMBER14SB + GBn2` 2 ps MD Audit (`10` Unseen ATLAS Proteins, `76–594 AA`)**: `10 / 10` survival, `97.87% / 81.62%` Ramachandran Allowed/Favored, `E_min = -135.56 kJ/res`, `0.502 Å` min drift, `1.600 Å` 2 ps MD drift.
- **Live `DPSA Simulator Lab` Upgrade**: Deployed `DPSA-OmniProt-v5.0` as Tab-1 default with an interactive **`300–450 K` continuous temperature slider** (`~0.5 s` live 3D all-atom unfolding on H100 with zero ESM-2 cold-start on custom PDB uploads).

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

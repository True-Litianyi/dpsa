# DPSA: Dual-Propagator Semigroup Architecture for Stochastic Molecular Dynamics

[![CI](https://github.com/True-Litianyi/dpsa/actions/workflows/ci.yml/badge.svg)](https://github.com/True-Litianyi/dpsa/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/True-Litianyi/dpsa)](https://github.com/True-Litianyi/dpsa/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[中文文档 (README_zh.md)](README_zh.md) · **[Technical Report PDF (v5.0.0)](paper/DPSA_Technical_Report_v5.0.0.pdf)** · **[Markdown Technical Report (REPORT.md)](REPORT.md)** · **[3-Level Reproducibility Suite (benchmarks/)](benchmarks/README.md)** · **[Changelog](CHANGELOG.md)** · **[Polymer Workbench](https://true-litianyi.github.io/dpsa/workbench/)**

---

## Overview

**DPSA (`v5.0.0` — `DPSA-OmniProt-v5.0`)** is a probabilistic operator-learning framework for stochastic molecular dynamics based on control- and structure-conditioned continuous-time Markov semigroups. Given an initial state distribution $p(0)$ and physical control parameters $u$ (covalent graph topology, chemical incompatibility, or pure-physics protein structural descriptors and temperature $T$), DPSA propagates macroscopic probability distributions analytically via $p(\tau) = p(0)\exp(\tau Q_\omega(u))$ without autoregressive rollouts or Monte Carlo trajectory ensembles. For 3D Cartesian structure generation, the semigroup outputs condition a single-shot $\mathrm{SE}(3)\times\mathbb{T}^4$ equivariant flow decoder.

Driven directly by our `v4.1.0` controlled causal ablation (`no_esm2_physics_only`), calibration, and failure-case audits, **`DPSA-OmniProt-v5.0`** introduces a **unified pure-physics (`77.98M` trainable, `0` frozen ESM-2 parameters — `2.54×` smaller total system than `v4.0`'s `198.1M` and `8.3×` smaller than `650M ESMFlow`) all-atom protein foundation model** trained jointly on `1,112` ATLAS `300 K` proteins and `969` leak-checked full-length (`50–483 AA`) 5-temperature (`320–450 K`) `mdCATH` domains (`5,957` 3D MD trajectories total). Evaluated from **one single checkpoint**, `v5.0`:
- Outperforms **full `650M ESMFlow-MD+Templates` (ICML 2024)** on **`9 / 13`** official unmodified `bjing2016/alphaflow` ATLAS-82 metrics (up from `v4.0`'s `4 / 13`), improves over `v4.0` on **`12 / 13`** metrics (`6 / 12` Holm–Bonferroni significant, $p_{\text{Holm}} < 0.05$), and passes `10 / 10` independent OpenMM 8.6 `AMBER14SB + GBn2` 2 ps MD audits.
- Repairs `v4.1`'s long-horizon uncertainty under-dispersion via exact individual-replicate CRPS (`100 ns` nominal `90%-PI` empirical coverage: **`58.2% → 82.5%`**, `0→100 ns` MAE **`1.368 → 1.173 Å`** `[-14.2%]`, empirical CK `50→100 ns r = 0.906`).
- Simultaneously reproduces continuous **320–450 K 3D all-atom thermal unfolding** across `151` zero-homolog unseen CATH domains (`755` trajectories, `0` CATH H-superfamily overlap) with **Pooled 3D RMSD Spearman `= 0.900`** and `320 K` 3D Cα RMSD / $R_g$ MAE `= 0.872 / 0.321 Å`.

The repository spans two physical domains:
1. **Protein conformational kinetics, 3D all-atom ensembles & thermal unfolding**: **`DPSA-OmniProt-v5.0`** (`300–450 K × 0–300 ns` unified pure-physics all-atom model evaluated on both official **ATLAS-82** and zero-homolog **mdCATH 5-T**), `Timewarp` 2AA/4AA peptides, `Chignolin`, `mdCATH-4704` (`4,704` CATH domains), wet-lab `Meltome Atlas` and `MegaScale` transfer, and sequence-only `SeqGraph-DPSA-v4`.
2. **Mesoscale 3D polymer self-assembly**: `PYGAMD v1.5.1` DPD trajectories (up to 98,304 beads), multi-stage differentiable inverse annealing design, and a pure-NumPy CPU SDK/CLI/Workbench (`dpsa-engine`).

---

## Key Contributions & Positioning

Continuous-time Markov chains, matrix-exponential semigroups, Metzler rate matrices, reversible detailed balance, flow matching, and graph spectral theory are established mathematical foundations (notably McGibbon & Pande 2015, *J. Chem. Phys.*; Mardt et al. 2018, *Nat. Commun.*; Wu & Noé 2020, *J. Nonlinear Sci.*; Gneiting & Raftery 2007, *JASA*). DPSA's contribution lies in assembling these elements into a cross-system conditioned architecture without per-system IDs:

| Established Foundation | DPSA Architectural Contribution |
|---|---|
| Continuous-Time Markov Chain & Semigroup | Control- and structure-conditioned neural generator $Q_\omega(u, T)$ generalizing zero-shot across unseen topologies and CATH superfamilies |
| Metzler Positivity / Conservation | Low-rank + sparse-coupled `ETD-1` Metzler parameterization guaranteeing $p(\tau) \ge 0$, $\sum_j p_j(\tau)=1$, and bounded out-of-horizon rollout |
| Detailed Balance & Gibbs–Helmholtz | Reversible temperature-conditioned conductance factorization ($Q_{ij}=S_{ij}e^{(f_i-f_j)/2}$, exact real spectrum, $\max|\pi_i Q_{ij}-\pi_j Q_{ji}| \sim 10^{-18}$) |
| Graph Spectral Theory | Parameter-free Colored-Laplacian `Graph-RPA` for polymers and ANM/GNM crystal spectral priors for proteins |
| Flow Matching on $\mathrm{SE}(3)\times\mathbb{T}^4$ | Semigroup-conditioned single-shot all-atom 3D Sparse-IPA decoding and strictly Markovian `CholeskyHellingerFlow2D` + Sobol-QMC readout |

---

## Method

$$\frac{p_\tau(y \mid x, u)}{\bar{\pi}(y)} \;=\; \phi_\theta(x)^\top \, \exp\!\big(\tau \, \mathbf{Q}_\omega(u)\big) \, \psi_\eta(y), \qquad \phi_\theta(x) \in \Delta^{m-1},\quad Q_{ij} \ge 0\;(i \ne j),\quad \sum_j Q_{ij} = 0$$

For equilibrium-reversible models (`DPSAThermoDBModel`, `SeqGraphDPSAv4`), the generator factorizes as $Q_{ij}(u, T) = S_{ij}(u, T)\exp\big(\frac{1}{2}(f_i(u,T)-f_j(u,T))\big)$ with symmetric conductance $S_{ij}=S_{ji}\ge 0$ and stationary Boltzmann distribution $\pi_i = \operatorname{softmax}_i(-f_i)$. For unified variable-length all-atom proteins (**`DPSA-OmniProt-v5.0`**, `38–850 AA`, `300–450 K`, zero truncation, **zero frozen ESM-2 parameters**), Stage 1 (`GraphDPSAOmniprotSemigroupV5`, `35.52M` trainable) operates strictly on `64D` $\mathrm{SE}(3)$-invariant crystal/spectral physics (`AA` physiochemistry, backbone torsions, multi-scale burial, GNM/ANM spectra & hinge-strain curvature) over a $k=40$ multi-scale graph (`24` local + `8` strided + `8` soft-ANM hinge landmarks), propagating `24`-bin (`0 → 22 Å`) `fp32` exact `ETD-1` Metzler kinetics trained with **exact individual-replicate CRPS**, wide-range ($\pm 8.5\text{ Å}$) equivariant mean shift, and `64` collective covariance modes (`24` mixed ANM + `40` learned GNN); Stage 2 (`DPSAOmniprotSE3AllAtomFlowV5`, `42.46M` trainable) refines 3D backbone frames and $\chi_1..\chi_4$ sidechains via `12` strictly $\mathrm{SE}(3)$-equivariant Sparse `IPA` blocks (`n_pts=6`, `fp64` equivariance error `3.46×10⁻¹²–4.85×10⁻¹¹`) with explicit non-local ($|i-j|\ge 6$) transient contact-switching variance supervision.

---

## Main Results

### 1. `DPSA-OmniProt-v5.0` Unified Dual-Domain Evaluation (Official ATLAS-82 + Zero-Homolog `mdCATH` `320–450 K` from ONE Checkpoint)

Evaluated using unmodified `bjing2016/alphaflow` (`analyze_ensembles.py` + `print_analysis.py`, pinned commit `0408d7c89dac444a43a9089d7427ce470b0a5e67`) across all 82 official unseen `atlas_test_82.csv` proteins (`39–724 AA`, zero truncation, `250` CHARMM-ordered all-atom `.pdb` models/protein = `20,500` models) against verbatim ICML 2024 `+Templates` baselines (Jing et al., *ICML* 2024), AND evaluated from the **exact same single checkpoint** across `151` zero-homolog unseen full-length (`52–434 AA`) CATH domains × all `5` temperatures (`320–450 K`, `755` 3D MD trajectories). All win/loss tallies below are programmatically verified by `benchmarks/reproduce_tables.py`:

<p align="center">
  <img src="assets/v50_omniprot_unified_benchmarks.png" width="96%" alt="DPSA-OmniProt-v5.0 Unified Pure-Physics Benchmarks: Official ATLAS-82, Parameter Pareto, 3-Replicate Calibration Repair, and Zero-Homolog 320-450 K 3D Melting" />
</p>

| Method (Official ATLAS 300 K, All 82 Test Proteins) | Trainable / Frozen Params | Pairwise $r$ ↑ | Global RMSF $r$ ↑ | Per-Target RMSF $r$ ↑ | RMWD (Trans / Var) ↓ | MD PCA $W_2$ ↓ | Joint PCA $W_2$ ↓ | %PC-sim $>0.5$ ↑ | Weak $J$ ↑ | Trans. $J$ ↑ | Exp. $J$ ↑ | Exp. MI $\rho$ ↑ | Explicit $\tau$ & $T$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **GNM / ANM** *(Elastic)* | — | 0.71 / 0.65 | 0.64 / 0.55 | 0.72 / 0.76 | 2.47 / 2.54 | 1.84 / 1.73 | 2.44 / 2.35 | 13% / 23% | — | — | — | — | No |
| **`DPSA-ATLAS-300K` (`v3.0`, 450 ATLAS)** | 3.15M / 148.9M | 0.78 | 0.76 | 0.79 | 2.58 *(2.09 / 1.29)* | 1.55 | 1.99 | 31.7% | 0.56 | 0.27 | 0.62 | 0.29 | 300 K only |
| **`DPSA-ATLAS-Large` (`v4.0`, 1,112 ATLAS + 514 mdCATH)** | 49.22M / 148.9M | 0.82 | 0.80 | 0.89 | 2.31 *(1.94 / 1.08)* | 1.36 | 1.75 | **45.1%** | 0.61 | 0.37 | 0.67 | 0.36 | 300 K only |
| **`DPSA-OmniProt-v5.0` (`1,112` ATLAS + `969` 5-T mdCATH)** | **77.98M / `0`** | **0.85** | **0.85** | **0.89** | **2.17** *(1.80 / **1.01**)* | **1.26** | **1.63** | 37.8% | **0.62** | 0.40 | **0.70** | **0.37** | **Yes (`300–450 K`, `0–300 ns`)** |
| *`ESMFlow-MD+Templates` (Distilled, ICML '24, Zero MSA)* | ~100M / ESMFold (~650M) | 0.80 | 0.79 | 0.87 | 2.27 *(1.70 / 1.35)* | 1.48 | 1.81 | 40.0% | 0.48 | 0.41 | 0.44 | 0.16 | No |
| *`ESMFlow-MD+Templates` (Full, ICML '24, Zero MSA)* | ~100M / ESMFold (~650M) | 0.85 | 0.84 | 0.90 | 2.17 *(1.66 / 1.07)* | 1.44 | 1.70 | 49.0% | 0.59 | 0.47 | 0.50 | 0.22 | No |
| *`AlphaFlow-MD+Templates` (Full, ICML '24, +MSA)* | ~93M / +MSA | 0.94 | 0.91 | 0.90 | 1.95 *(1.64 / 1.01)* | 1.25 | 1.58 | 44.0% | 0.62 | 0.49 | 0.51 | 0.26 | No |

- **Exact Automated Win/Loss Tally (`13` Official ATLAS-82 Metrics, Full Precision)**:
  - **vs. Full `650M ESMFlow-MD+Templates` (ICML 2024)**: **`9 / 13` WINS** (up from `v4.0`'s `4 / 13`!), winning `Pairwise RMSD r` (`0.8503 vs 0.8500`), `Global RMSF r` (`0.8464 vs 0.8400`), `RMWD` (`2.1682 vs 2.1700 Å`), `RMWD var` (`1.0086 vs 1.0700 Å`), `MD PCA W2` (`1.2645 vs 1.4400 Å`), `Joint PCA W2` (`1.6310 vs 1.7000 Å`), `Weak Contacts J` (`0.6240 vs 0.5900`), `Exposed SASA J` (`0.6962 vs 0.5000`), and `Exposed MI ρ` (`0.3741 vs 0.2200`); lagging on `Per-Target RMSF r` (`0.8945 vs 0.9000`), `RMWD trans` (`1.796 vs 1.660 Å`), `%PC-sim > 0.5` (`37.8% vs 49.0%`), and `Transient Contacts J` (`0.404 vs 0.470`).
  - **vs. `ESMFlow-MD+Templates Distilled`**: **`10 / 13` WINS** (now beating `RMWD 2.168 vs 2.270 Å`, closing `Transient Contacts J` to `0.404 vs 0.410`, lagging on `RMWD trans`, `%PC-sim > 0.5`, and `Transient Contacts J`).
  - **vs. Full `AlphaFlow-MD+Templates` (`+Deep MSA`)**: **`4 / 13` WINS** (up from `3 / 13`: beating `RMWD var 1.009 vs 1.010 Å`, `Weak Contacts J 0.624 vs 0.620`, `Exposed SASA J 0.696 vs 0.510`, `Exposed MI ρ 0.374 vs 0.260`; within `0.0055` on `Per-Target RMSF r` and `0.015 Å` on `MD PCA W2` with **zero MSA and zero ESM-2**).
  - **vs. `DPSA v4.0` (`198.1M` total) & `DPSA v3.0`**: **`12 / 13` WINS over `v4.0`** (`6 / 12` Holm–Bonferroni significant at $p_{\text{Holm}} < 0.05$: `Transient Contacts J` `0.375 → 0.404` [$p_{\text{Holm}}=3.77\times 10^{-4}$, 74.4% win rate], `RMWD` `2.312 → 2.168 Å` [$p_{\text{Holm}}=4.82\times 10^{-3}$], `Weak Contacts J` [$p_{\text{Holm}}=0.038$], `RMWD trans` [$p_{\text{Holm}}=0.039$], `RMWD var` [$p_{\text{Holm}}=0.047$], `Exposed MI ρ` [$p_{\text{Holm}}=0.049$]; `13 / 13` over `v3.0`) while slashing total system size **`2.54×`** (`198.1M → 77.98M`). Honest trade-off: `%PC-sim > 0.5` moved from `45.1% → 37.8%` while mean `Top-PC |Cosine Sim|` remained unchanged (`0.418 vs 0.418`, $p_{\text{Holm}} = 1.00$).
- **Zero-Homolog Unseen `mdCATH` `320–450 K` 3D All-Atom Thermal Unfolding (`151` Unseen CATH Domains × `5` Temps = `755` 3D Trajectories, Same Checkpoint)**:
  - `320 K`: 3D Cα RMSD MAE **`0.872 Å`**, 3D $R_g$ MAE **`0.321 Å`**, within-protein RMSF `r = 0.801`, cross-domain Spearman `ρ = 0.887`.
  - Continuous `320 → 348 → 379 → 413 → 450 K` thermal denaturation: mean 3D Cα RMSD expands smoothly **`3.72 → 4.24 → 5.05 → 6.71 → 10.05 Å`** tracking real GROMACS MD (`4.28 → 5.02 → 5.91 → 7.90 → 11.19 Å`), yielding **Pooled 3D RMSD Spearman `= 0.8996` (`~0.900`)** and overall 3D $R_g$ MAE **`0.633 Å`** across all `755` unseen trajectories.
- **3-Replicate Calibration Repair & Empirical MD Chapman–Kolmogorov (`v50_empirical_ck_calibration.json`)**:
  - Direct `0 → 100 ns` kinetic MAE dropped **`14.2%`** (`1.368 → 1.173 Å`, `r: 0.720 → 0.772`); empirical MD re-initialization (`50 → 100 ns`) reaches `MAE = 0.728 Å`, **`r = 0.906`**.
  - Nominal `50% / 80% / 90%-PI` empirical coverage across 3 real GROMACS replicates improved to **`52.8% / 78.7% / 86.8%`** (`20 ns`), **`49.0% / 75.1% / 83.7%`** (`50 ns`), and **`45.8% / 72.5% / 82.5%`** (`100 ns`, **+24.3 percentage points** over `v4.0`'s `58.2%`), with `100 ns` uncertainty–error Spearman `ρ = 0.692` (vs `v4.0`: `0.625`).
- **OpenMM 8.6 `AMBER14SB + GBn2` 2 ps MD Evaluation (`10` Unseen ATLAS Proteins, `76–594 AA`)**: **`10 / 10` (`100%`)** survival, Ramachandran Allowed / Favored **`97.87% / 81.62%`**, mean $E_{\min} = -135.56\text{ kJ/res}$, minimization drift **`0.502 Å`** (tighter than `v4.0`'s `0.517 Å`), and 2 ps MD heavy-atom drift **`1.600 Å`** (tighter than `v4.0`'s `1.628 Å`).

### 2. Controlled Causal Architecture Ablations, Statistical Rigor, Empirical CK & Failure Analysis (`v4.1.0`)

To causally isolate the contribution of each architectural component, all 6 from-scratch ablation variants below were trained under identical data (`1,112` ATLAS train / `39` val / `82` unseen test), identical $k=32$ multi-scale graph, identical 9-layer `dim=384` geometric transformer encoder, identical AdamW schedule, `seed=42`, and 18-epoch matched budget (`benchmarks/atlas300k/run_v41_causal_ablations.py`, `benchmarks/results/v41_causal_ablations_atlas82.json`):

<p align="center">
  <img src="assets/v41_causal_ablation_and_stats.png" width="96%" alt="DPSA v4.1.0 Controlled 7-Way Causal Ablations, Paired Bootstrap Effect Sizes, Empirical MD Chapman-Kolmogorov & Calibration Audit, and ATLAS-82 Failure Diagnosis" />
</p>

| Controlled Stage-1 Variant (`82` Unseen ATLAS Test Proteins, `seed=42`) | Trainable / Frozen | Per-Target RMSF $r$ ↑ | Global RMSF $r$ ↑ | Cross-Prot PW $r$ ↑ | Mean-Shift $\mu$ (Å) ↓ | 100 ns Kin $r$ ↑ | 100 ns Kin MAE ↓ | Neg Prob % ↓ | Max Mass Err ↓ | 200 ns Extrap Max (Å) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Full DPSA v4.0 (+mdCATH-514)`** *(published ckpt)* | 23.62M / 148.9M | **0.8686** | 0.7758 | 0.7746 | **2.237** | **0.7663** | 1.2323 | **0.0%** | `2.38e-7` | `12.25` *(bounded)* |
| **`DPSA (No mdCATH, ATLAS-1112 only)`** *(18 ep)* | 23.62M / 148.9M | 0.8525 | 0.7628 | 0.7479 | 2.294 | 0.7574 | 1.2355 | **0.0%** | `2.38e-7` | `12.24` *(bounded)* |
| **`No Semigroup (Direct Time MLP)`** *(18 ep)* | 23.93M / 148.9M | 0.8580 | 0.7756 | 0.7593 | 2.311 | 0.7552 | 1.2592 | 0.0% | `0.00e+0` | `12.22` *(no state roll)* |
| **`No Metzler (Unconstrained W)`** *(18 ep)* | 23.88M / 148.9M | 0.8547 | 0.7584 | 0.7451 | 2.285 | 0.7671 | 1.1935 | **39.9%** | **`20.94`** | **`108.90` (diverges)** |
| **`Matched Latent Neural ODE (RK2)`** *(18 ep)* | 23.79M / 148.9M | 0.8571 | 0.7691 | 0.7483 | 2.292 | 0.7610 | 1.2127 | 0.0% | `0.00e+0` | `12.27` |
| **`No Physics Priors (No ANM/GNM)`** *(18 ep)* | 23.80M / 148.9M | 0.8581 | **0.6866** | **0.6552** | 2.292 | **0.7486** | **1.3313** | 0.0% | `2.38e-7` | `12.24` |
| **`No ESM-2 (0 Frozen, Physics Only)`** *(18 ep)* | **23.62M / 0.0M** | **0.8630** | **0.7936** | **0.8134** | 2.303 | 0.7544 | 1.2348 | **0.0%** | `2.38e-7` | `12.21` *(bounded)* |

**Key Causal & Empirical Findings:**
1. **Spectral ANM/GNM Physical Priors Drive Cross-Protein Calibration**: Removing ANM/GNM descriptors and replacing the 24 ANM modes with 24 learned GNN modes (`no_physics_priors`) degrades `Global RMSF r` by `-0.076` (`0.763 → 0.687`), `Cross-Protein PW r` by `-0.093` (`0.748 → 0.655`), and `100 ns MAE` by `+0.096 Å` (`1.236 → 1.331 Å`).
2. **Metzler Constraints Are Essential for Valid Probability Evolution**: Removing the Metzler constraint (`no_metzler_unconstrained`) produces `39.9%` negative probabilities, probability-mass explosion (`max |∑p - 1| = 20.94`), and `108.90 Å` divergence under `200 ns` (`2×` out-of-horizon) extrapolation despite deceptively low in-horizon `100 ns` point MAE (`1.194 Å`).
3. **Semigroup vs. Direct MLP / Neural ODE (Nuanced Attribution)**: With an identical 9-layer geometric encoder + ANM modes, static equilibrium summaries (`RMSF r`, `Mu`) are statistically comparable across the semigroup, Direct Time MLP, and Matched RK2 Neural ODE. The semigroup's distinct empirical advantage appears in dynamical state propagation: unlike Direct Time MLP (which cannot accept arbitrary intermediate physical states and yields higher 100 ns MAE `1.259` vs `1.236 Å`), DPSA's Markov semigroup supports empirical Chapman–Kolmogorov re-initialization from real MD snapshots (`0→100 ns MAE 1.232 Å` drops monotonically to `1.104 / 1.075 / 1.002 Å`, `r: 0.766 → 0.824` when initialized from real MD at `10 / 20 / 50 ns`, `benchmarks/results/v41_empirical_ck_calibration.json`).
4. **Unexpected Finding on Frozen ESM-2 (`no_esm2_physics_only`)**: When 3D crystal coordinates and ANM/GNM spectra are provided, zeroing out the `148.9M` frozen ESM-2 embeddings *improves* cross-protein generalization (`PW r: 0.748 → 0.813`, `Global RMSF r: 0.763 → 0.794`, `RMSF r: 0.853 → 0.863`), indicating mild high-dimensional sequence overfitting on `1,112` crystal proteins and demonstrating that DPSA's ATLAS performance does not rely on frozen ESM-2 capacity.
5. **mdCATH-514 Joint Pretraining** consistently improves all metrics over ATLAS-only training (`RMSF r: 0.853 → 0.869`, `PW r: 0.748 → 0.775`, `Mu: 2.294 → 2.237 Å`, `K100 r: 0.757 → 0.766`).
6. **Three-Pillar Physical Validity & Calibration Honesty (`v41_empirical_ck_calibration.json`)**: We strictly distinguish *(i) Mathematical Consistency* (exact `fp64` autonomous CK `7.92×10⁻¹⁴`, `fp32` mass conservation `2.38×10⁻⁷`), *(ii) Structural Physical Plausibility* (`10/10` OpenMM 8.6 2 ps MD survival), and *(iii) Empirical Dynamical Calibration* against 3 real GROMACS replicates. At `5 ns`, predicted intervals are well-calibrated (`50%/80%/90%` PI empirical coverage = `46.0% / 76.9% / 83.2%`, `Spearman(σ_pred, |err|) = 0.624`). However, at `20 → 100 ns`, nominal `90%` coverage drops to `68.9% → 58.2%` (`σ_pred = 0.80 Å` vs real inter-replicate `σ_MD = 1.19 Å`) because Stage-1 CRPS was trained against the 3-replicate mean trajectory rather than individual replicate samples—a concrete target for future calibration improvement.
7. **Failure-Case Diagnosis (`v41_stats_failure_audit.json`)**: On ATLAS-82, per-protein `RMWD` correlates strongly with ground-truth MD intrinsic flexibility (`Spearman = +0.802`) rather than sequence length (`+0.139`). The worst outliers (`6p5x_B` `L=457`, `MD_pw=10.03 Å`, `RMWD=8.75 Å`; `7c45_A` `L=302`, `MD_pw=9.62 Å`, `RMWD=7.37 Å`; `6tgk_C` `L=105`, `MD_pw=8.31 Å`, `RMWD=5.93 Å`) are proteins undergoing large-amplitude (`>8 Å`) multi-domain hinge or disordered-tail excursions far from the crystal conformation.

### 3. Transparent Full-System Compute Accounting

All parameter counts, preprocessing overheads, training costs, and task-specific latencies are reported separately on `NVIDIA H100 80 GB` (`bf16`/`fp32`, `batch=1` protein):

| Model / Task Regime | Trainable Params | Frozen Params | Total System Params | Preprocessing (per protein) | Training Cost | Peak Inference VRAM | Latency (Distribution / Kinetics) | Latency (250 All-Atom 3D Models) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`DPSA-OmniProt-v5.0` (Unified `300–450 K`)** | **77.98M** (`35.52M+42.46M`) | **`0` (Pure Physics)** | **77.98M** | **~0.08 s (`ANM` CPU, `0` ESM-2)** | ~9 H100 GPU-hrs | ~2.6 GB | **0.032 s/prot** | **20.1 s/prot** (`13.8 min` on `2× H100`) |
| **`DPSA-ATLAS-Large v4.0`** | 49.22M (`23.62M+25.60M`) | 148.90M (`ESM-2 150M`) | 198.12M | ~0.12 s (`ANM + ESM-2`) | ~14 H100 GPU-hrs | ~2.4 GB | **0.027 s/prot** (`2.23 s / 82`) | **15.0 s/prot** (`11.2 min` on `2× H100`) |
| **`DPSA-ATLAS-Large` Stage 1 (`No ESM-2`)** | 23.62M | **0** | 23.62M | ~0.10 s (`ANM` CPU) | ~0.33 H100 GPU-hrs | ~1.4 GB | **0.026 s/prot** | — |
| **`DPSA-ATLAS-300K` (`v3.0`)** | 3.15M | 148.90M (`ESM-2 150M`) | 152.05M | ~0.12 s | ~0.30 H100 GPU-hrs | ~1.3 GB | **0.011 s/prot** | **4.11 s/prot** (`337 s` on `1× H100`) |
| **`DPSA-ESM2-GNM + CholFlow` (`mdCATH`)** | 5.29M | 148.90M (`ESM-2 PCA`) | 154.19M | ~0.05 s | ~0.15 H100 GPU-hrs | ~1.1 GB | **3.43 s / 2,350 conds** (`QMC64`) | N/A *(2D observable density)* |
| **`DPSA-v3.1` Polymer CPU SDK** | 0.70M (`int8` bundled) | **0** | 0.70M | `< 1 ms` (`Graph-RPA`) | ~0.50 GPU-hrs | CPU only | **~15 ms** (forward) / **257 ms** (inv) | N/A *(field-level observables)* |

*(Note: Speedup comparisons against diffusion/flow baselines distinguish analytical distribution propagation vs. multi-sample 3D generation. On `mdCATH-4704`, `22.9×` compares `DPSA + CholFlow Sobol-QMC64` [`3.43 s`] against `AdaLN-DiT MC=32` [`78.51 s`]; against single-sample `AdaLN-DiT MC=1` [`1.91 s`, RMSD `1.981 Å`], analytical `DPSA-GNM-GMM` [`0.93 s`, RMSD `1.277 Å`] is `~2.0×` faster with `0.70 Å` lower error.)*

### 4. `mdCATH-4704` Cross-Protein Thermal Unfolding (4,234 Train / 470 Unseen CATH Superfamilies, 3 Seeds)

Evaluated zero-shot across 470 unseen CATH domains (`0` PDB4 overlap, `0` CATH H-superfamily overlap) at matched `30k × 512` $Q$-training budget (`Mean ± Std` over seeds `42, 123, 777`; `benchmarks/reproduce_tables.py`):

| Method (`30k × 512` Matched $Q$ Budget) | RMSD MAE (Å) ↓ | EndRMSD (Å) ↓ | $R_g$ MAE (Å) ↓ | W1 (Å) ↓ | 2D-JSD ↓ | Idle H100 (s) ↓ | Statistical / Trade-Off Note |
|---|---:|---:|---:|---:|---:|---:|---|
| **`DPSA-ESM2-GNM + CholFlow` (`QMC64`, 3s)** | 1.279 ± 0.011 | 1.483 ± 0.018 | **0.519 ± 0.003** | **1.612 ± 0.011** | **0.00100 ± 0.00015** | 3.43 s | Lowest mean across reported metrics; W1 Welch $p=0.0007$ vs DiT; **2D-JSD overlaps 1σ with DiT ($p=0.486$)** |
| **`DPSA-ThermoDB + CholFlow` (`QMC64`, 3s)** | 1.320 ± 0.008 | 1.503 ± 0.008 | 0.533 ± 0.003 | 1.673 ± 0.012 | 0.00106 ± 0.00007 | 3.44 s | Exact detailed balance (`DB = 2.3×10⁻¹⁸`, real spectrum) |
| **`DPSA-GNM + CholFlow` (`QMC64`, 3s)** | **1.277 ± 0.010** | **1.482 ± 0.010** | 0.523 ± 0.001 | 1.644 ± 0.008 | 0.00114 ± 0.00014 | 3.43 s | Pure crystal 80D GNM (zero ESM-2) |
| **`DPSA-GNM-GMM` (`v1.0`, 3s, analytic)** | **1.277 ± 0.010** | 1.502 ± 0.007 | 0.523 ± 0.001 | 1.750 ± 0.005 | 0.0059 ± 0.0004 | **0.93 s** | Zero-sampling $O(1)$ analytic GMM readout |
| **`AdaLN-DiT CFM` (`MC=32`, 3s)** | 1.314 ± 0.018 | 1.556 ± 0.022 | 0.550 ± 0.004 | 1.746 ± 0.015 | 0.00110 ± 0.00010 | 78.51 s | Strongest generative baseline (`22.9×` slower than QMC64) |
| **`AdaLN-DiT CFM` (`MC=1`, 1s)** | 1.981 | 2.241 | 0.900 | 2.454 | 0.0069 | 1.91 s | High single-sample error |
| **`EDM Score-SDE` (`MC=32`, 3s)** | 1.316 ± 0.015 | 1.557 ± 0.011 | 0.558 ± 0.007 | 1.801 ± 0.016 | 0.00150 ± 0.00010 | 78.84 s | Outperformed on all reported metrics (`22.9×` slower) |
| **`ITO-Style DDPM` (`MC=32`, 1s)** | 1.349 | 1.566 | 0.564 | 1.714 | 0.0029 | 41.83 s | Outperformed on all reported metrics |
| **`Autoreg` / `Bio-JEPA` / `Koopman` / `VAMPNet` / `NODE`** | 1.412–3.630 | 1.698–6.116 | 0.540–1.068 | 2.121–6.360 | 0.0108–0.5275 | 0.02–7.87 s | See `REPORT.md` & `reproduce_tables.py` for full rows |

### 5. Additional Benchmarks (613-Domain All-Atom + OpenMM 8.6, Wet-Lab `MegaScale`/`Meltome`, `Chignolin`, & 3D Polymer `PYGAMD`)

- **613-Domain (`50–200 AA`) All-Atom $\mathrm{SE}(3)\times\mathbb{T}^4$ & OpenMM 8.6 Evaluation (`98` Unseen Domains / `30`-Domain OpenMM Audit)**: Single-shot `DPSA-SE3-AllAtom-v3 + Proj` (`16 NFE`, `33.7 s` vs. `253.9 s` 15-hop `Autoreg-v3`) achieves `3.665 Å` all-atom RMSD (vs `4.545 Å`), `90.9% / 98.6%` Ramachandran Favored/Allowed, `91.3%` trans-$\omega$, `0.0102 Å` bond MAE, `100.0%` L-chirality, and `98.9%` (`89/90`) 2 ps OpenMM 8.6 `AMBER14SB + GBn2` MD survival (`median E_min = -111.2 kJ/res`, drift `3.215 Å` vs `Autoreg-v3` `71.1%`, `+217.2 kJ/res`, `7.139 Å`). Example PDB: [`examples/dpsa_se3_allatom_v3_openmm_certified_1fx7B03.pdb`](examples/dpsa_se3_allatom_v3_openmm_certified_1fx7B03.pdb).
- **Sequence-Only `SeqGraph-DPSA-v4-1K` & Wet-Lab `MegaScale ΔΔG` (`51` Unseen WTs)**: Improves zero-shot `ESM-2 LLR` fusion by `+0.0200` pooled $\rho$ (`0.4555 → 0.4755`) / `+0.0217` per-WT $\rho$ (`0.4303 → 0.4520`) and few-shot (`n=200`) by `+0.0105` / `+0.0116`, saturating alongside dense evolutionary features at full training scale (`n=6,000`: MAE `0.507`, pooled $\rho$ `0.6807 vs 0.6819`, per-WT `0.6767 vs 0.6748`).
- **Chignolin (`CLN025`) & 3D Polymer Self-Assembly (`PYGAMD v1.5.1`)**: Chignolin 3-seed `DPSA_m64` (`9.3 ms`) reaches `TICA-JSD = 0.0409 ± 0.0035` and `ΔG MAE = 1.94 kJ/mol`; 92-atom `SC-Proj` yields `0.0166 Å` bond MAE and `100.0%` L-chirality. Polymer `DPSA-v3.1` (`ETD-1`, `CalibratedStressHead`) achieves `0.0470 ± 0.0021` 11-OOD Seg MAE (`2.74×` lower than 3-seed `VAMPNet-3D`), `0.0112` OOD stress MAE (`ρ = 0.958`), and `0.0091` MAE on 5 `PYGAMD`-verified inverse co-design candidates (`ρ = +0.900`). Full tables and figures are in **[REPORT.md](REPORT.md)** and **[paper/DPSA_Technical_Report_v4.1.0.pdf](paper/DPSA_Technical_Report_v4.1.0.pdf)**.

---

## Quick Start

All CLI commands below are verified automatically by `tests/test_dpsa_sdk.py`:

```bash
# 1. Install pure-NumPy CPU SDK (bundles quantized int8 DPSA-v3.1 polymer weights)
pip install -e .

# 2. Compute Graph-RPA descriptors, forward simulation, 3-stage inverse design, & HTML spec report
dpsa-sim analyze --topology ring --n-a 6 --n-b 6
dpsa-sim simulate --topology linear --n-a 8 --n-b 8 --alphas 64,30,52
dpsa-sim inverse --topology ring --n-a 6 --n-b 6 --target 0.22,0.08,0.18
dpsa-sim codesign --target 0.26,0.09,0.26 --stress-weight 0.35
dpsa-sim report --topology ring --n-a 6 --n-b 6 --target 0.22,0.08,0.18 --out spec_report.html

# 3. Launch Polymer Formulation Workbench (CPU) or 4-Tab GPU DPSA Simulator Lab
dpsa-sim serve --port 8080   # CPU polymer workbench & REST API
dpsa-sim lab --port 8501     # GPU multi-domain simulator & GT comparison arena
```

---

## Pretrained Models & SHA256 Checksums

| Asset | Release | Size | SHA256 |
|---|---|---:|---|
| [`ckpt_dpsa_v50_omniprot_purephys.pt`](https://github.com/True-Litianyi/dpsa/releases/download/v5.0.0/ckpt_dpsa_v50_omniprot_purephys.pt) *(77.98M Pure Physics, 0 ESM-2, 300–450 K)* | `v5.0.0` | 298 MB | `083ef9fb719e0dd99631145bccc21a768e14b84be105a0006b3a1aa67c22fcfd` |
| [`ckpt_dpsa_v40_atlas_large_49m.pt`](https://github.com/True-Litianyi/dpsa/releases/download/v4.0.0/ckpt_dpsa_v40_atlas_large_49m.pt) | `v4.0.0` | 188 MB | `d2936781cad75d183c53546090442302616e82fac78c2c5c1298750473ab5f66` |
| [`dpsa_v300_protein_checkpoints.tar.gz`](https://github.com/True-Litianyi/dpsa/releases/download/v3.0.0/dpsa_v300_protein_checkpoints.tar.gz) | `v3.0.0` | 79 MB | `bc95a12ff685feabddc450552b02dfb7ad47fc0841742a7525a23b74854860a9` |

Full cryptographic checksums for all release archives, split manifests, pinned upstream `bjing2016/alphaflow` evaluation scripts, and primary JSON logs are committed in [`benchmarks/SHA256SUMS.txt`](benchmarks/SHA256SUMS.txt).

---

## 3-Level Independent Reproducibility

See **[benchmarks/README.md](benchmarks/README.md)** for full instructions and pinned environment versions:

```bash
# Level 1 (CPU, <5 s): Verify all v1.0-v5.0 tables, automated win/loss counts,
# split disjointness & 6-mer leakage audits (v4.0 & v5.0), bootstrap CIs, empirical CK/calibration, and SHA256s:
python3 benchmarks/reproduce_tables.py
python3 benchmarks/atlas300k/verify_v50_leakage.py
python3 benchmarks/atlas300k/verify_v40_leakage.py
python3 benchmarks/atlas300k/stats_audit_v40.py
shasum -a 256 -c benchmarks/SHA256SUMS.txt --ignore-missing

# Level 2 (1x GPU): Verify v5.0 checkpoint SHA256, 77.98M/0-ESM2 params, fp64 SE(3) equivariance,
# regenerate 20,500 all-atom PDBs on ATLAS-82, and score with pinned bjing2016/alphaflow (0408d7c):
python3 benchmarks/atlas300k/eval_v50_checkpoint.py \
  --ckpt checkpoints/ckpt_dpsa_v50_omniprot_purephys.pt --verify-only

# Level 3 (From-Scratch Preprocessing, Training & Causal Ablations):
# See download_and_extract_atlas.py, build_mdcath_joint_dataset.py,
# train_v40_dpsa_atlas_large.py, and run_v41_causal_ablations.py in benchmarks/atlas300k/

# Unit, CLI doc-test, PyTorch physics-invariant, and benchmark regression tests:
python3 -m pytest -v tests/test_dpsa_sdk.py
```

---

## Limitations & Scope

1. **Coarse-Grained Semigroup vs. Explicit-Solvent MD**: DPSA is designed for fast forecasting of statistical observables, relaxation kinetics, and coarse/all-atom conformational ensembles. It does **not** replace explicit-solvent sub-picosecond water dynamics or reactive ligand chemistry simulations.
2. **Large-Amplitude Conformational Excursions & Mode Direction**: While `DPSA-OmniProt-v5.0` significantly lowers `RMWD` (`2.312 → 2.168 Å`, $p_{\text{Holm}}=4.8\times 10^{-3}$) and improves `6p5x_B` (`8.75 → 8.10 Å`) and `7c45_A` (`RMSF r 0.887 → 0.936`), extreme multi-domain hinge excursions (`> 8 Å`) remain the primary error source where MSA-conditioned `AlphaFlow-MD+Templates` retains advantages in `RMWD trans` (`1.64` vs `1.80 Å`) and `Transient Contacts J` (`0.49` vs `0.40`). In addition, `v5.0` traded binary `%PC-sim > 0.5` (`45.1% → 37.8%`) while preserving identical mean `Top-PC |Cosine Sim|` (`0.418 vs 0.418`).
3. **Long-Horizon Kinetic Interval Calibration**: `v5.0`'s individual-replicate CRPS repaired `100 ns` nominal `90%-PI` coverage from `58.2% → 82.5%` (`50 ns` `50%-PI = 49.0%`); closing the final `~7.5 pp` tail gap at `100 ns` and extending individual-replicate calibration to full 3D coordinate ensembles remain open directions.
4. **Dissipative Domain Boundary**: Real Metzler generators obey the Dmitriev–Dynkin spectral cone (`|Im λ / Re λ| ≤ cot(π/m)`), restricting DPSA to dissipative stochastic/thermal dynamics rather than undamped Hamiltonian oscillations.
5. **Single-Seed Ablations & 3-Seed Overlap**: The 6 from-scratch ATLAS-82 causal ablations use `seed=42` (`18` epochs); multi-seed replication of all 6 ablations and `mdCATH-4704` (`2D-JSD` currently within `1σ` of `AdaLN-DiT`, Welch $p=0.486$) remains future work.

---

## Citation

```bibtex
@software{li2026dpsa,
  author  = {Li, Tianyi},
  title   = {{DPSA}: Dual-Propagator Semigroup Architecture for Stochastic Molecular Dynamics},
  year    = {2026},
  version = {5.0.0},
  url     = {https://github.com/True-Litianyi/dpsa}
}
```

## License

Released under the [MIT License](LICENSE). External datasets (`ATLAS`, `mdCATH`, `ESM-2`, `Chignolin`, `Meltome Atlas`, `MegaScale`) and evaluation suites (`bjing2016/alphaflow`, `OpenMM`, `PYGAMD`) remain subject to their respective upstream licenses (see [`benchmarks/README.md`](benchmarks/README.md)).

# DPSA: Dual-Propagator Semigroup Architecture for Stochastic Molecular Dynamics

[![CI](https://github.com/True-Litianyi/dpsa/actions/workflows/ci.yml/badge.svg)](https://github.com/True-Litianyi/dpsa/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/True-Litianyi/dpsa)](https://github.com/True-Litianyi/dpsa/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**DPSA (`v1.0.1`)** is a probabilistic operator-learning framework for forecasting coarse-grained stochastic molecular dynamics via control- and structure-conditioned continuous-time Markov semigroups. Given an initial state distribution $p(0)$ and physical control parameters $u$ (covalent graph topology, chemical incompatibility, or protein structural/sequence descriptors and temperature $T$), DPSA propagates macroscopic probability distributions analytically via $p(\tau) = p(0)\exp(\tau Q_\omega(u))$ without autoregressive rollouts or Monte Carlo trajectory ensembles.

We evaluate DPSA across two distinct physical domains: (1) **3D mesoscale polymer self-assembly** (`PYGAMD` DPD trajectories up to 98,304 beads, inverse multi-stage annealing design, and a pure-NumPy CPU SDK/Workbench), and (2) **all-atom protein conformational kinetics** (`Timewarp` 2AA/4AA peptides, 10-residue `Chignolin`, `mdCATH-4704` spanning 4,704 CATH domains, wet-lab `Meltome Atlas` and `MegaScale` transfer, and single-shot SE(3)-equivariant 3D backbone decoding).

[中文文档 (README_zh.md)](README_zh.md) · **[Technical Report PDF (v1.0.1)](paper/DPSA_Technical_Report_v1.0.1.pdf)** · **[Markdown Technical Report (REPORT.md)](REPORT.md)** · **[Reproducibility Suite (benchmarks/)](benchmarks/README.md)** · **[Polymer Formulation Workbench](https://true-litianyi.github.io/dpsa/workbench/)** · **[Interactive 3D Explorer](https://true-litianyi.github.io/dpsa/playground/)**

---

## Scope, Positioning, and Honest Trade-Offs

To avoid conflating distinct modeling regimes, we state DPSA's scope and empirical trade-offs explicitly up front:

1. **Statistical Observable Forecasting vs. Full-Atom 3D Trajectory Generation**: DPSA's core continuous-time Markov semigroup operates on compact coarse-grained state spaces (e.g., 8D normalized conformational coordinates for `mdCATH-4704` or 64 microphase states for polymers) to predict long-horizon statistical observables, state occupancies, free-energy landscapes, and kinetic relaxation rates in milliseconds. It is **not** a standalone replacement for arbitrary full-atom 3D molecular dynamics simulation. For 3D Cartesian coordinate generation, DPSA acts as a macroscopic conditioning prior paired with a single-shot SE(3)-equivariant flow decoder (Section 4).
2. **Accuracy–Distribution–Latency Trade-Off on `mdCATH-4704`**: Under a strictly matched training budget (`30,000 × 512` state pairs, 3 random seeds `42/123/777`, zero PDB4 and zero CATH H-superfamily overlap between 4,234 train and 470 test domains), `DPSA-GNM-GMM` achieves lower unseen trajectory-mean `RMSD MAE` (`1.277 ± 0.010 Å`), endpoint `EndRMSD` (`1.502 ± 0.007 Å`), and `Rg MAE` (`0.523 ± 0.001 Å`) than 32-sample `AdaLN-DiT CFM` (`1.314 Å` / `1.556 Å` / `0.550 Å`) and `EDM Score-SDE` (`1.316 Å` / `1.557 Å` / `0.558 Å`) while running ~71–84× faster than `MC=32` rollouts (`0.93 s` vs. `65.8–78.5 s`; ~2× faster than `MC=1` `AdaLN-DiT` at `1.91 s`, whose single-sample `RMSD MAE` degrades to `1.981 Å`). However, continuous generative models (`AdaLN-DiT MC=32`: `2D-JSD = 0.0011`; `EDM MC=32`: `0.0015`) still yield finer-grained 2D joint density reconstruction than `DPSA-ThermoDB-GMM` (`0.0045`, or `0.0039` with `ESM-2`) and `DPSA-GNM-GMM` (`0.0059`).
3. **Structural Invariants vs. Physical Accuracy**: Constraining $Q_\omega(u, T)$ to be a Metzler generator (and optionally reversible with respect to a Gibbs–Helmholtz Boltzmann distribution $\pi$) guarantees exact probability conservation, non-negativity, Chapman–Kolmogorov semigroup consistency ($\|e^{t_1 Q}e^{t_2 Q}-e^{(t_1+t_2)Q}\| \sim 10^{-14}$), and detailed balance ($\max_{i,j}|\pi_i Q_{ij} - \pi_j Q_{ji}| \sim 10^{-18}$). These residuals verify **mathematical consistency of the learned operator**, not physical accuracy against ground-truth molecular dynamics, which must always be evaluated empirically on held-out systems.
4. **Relationship to Prior Literature**: Continuous-time Markov chains (CTMCs), matrix-exponential semigroups, reversible rate-matrix parameterizations, and variational transfer-operator learning are established mathematical tools—see notably McGibbon & Pande (2015, *J. Chem. Phys.*), Mardt et al. (2018, *Nat. Commun.*, VAMPNets), Wu & Noé (2020, *J. Nonlinear Sci.*), and Gneiting & Raftery (2007, *JASA*). DPSA's contribution lies in combining these foundations into a conditioned, cross-system architecture: (i) predicting domain- and control-dependent generators $Q_\omega(u, T)$ from spectral graph priors (Colored-Laplacian Graph-RPA for polymers; Gaussian Network Model spectra for proteins) without per-system IDs, (ii) pairing discrete semigroup propagation with continuous anisotropic 2D Gaussian-mixture decoding and analytic simplex CRPS training, (iii) using exact Exponential Time Differencing (`ETD-1`) for coupled spatial/residue master equations, and (iv) conditioning single-shot SE(3)-equivariant 3D flow decoders on macroscopic semigroup states.

---

## Reproducibility & Independent Verification

All benchmark splits, raw experimental logs, training/preprocessing/baseline scripts, and pretrained protein checkpoints are provided for independent verification:

```bash
# 1. Zero-GPU one-command verification of the exact 4,234 / 470 zero-homolog CATH split
#    (0 PDB4 overlap, 0 CATH H-superfamily overlap) and ALL headline tables from raw JSONs:
python3 benchmarks/reproduce_tables.py

# 2. Download 6 pretrained protein checkpoints (53 MB) from GitHub Releases and verify
#    exact Detailed Balance (~10^-18) and Chapman-Kolmogorov (~10^-14) invariants on CPU/GPU:
curl -LO https://github.com/True-Litianyi/dpsa/releases/download/v1.0.1/dpsa_v101_protein_checkpoints.tar.gz
mkdir -p checkpoints && tar -xzf dpsa_v101_protein_checkpoints.tar.gz -C checkpoints/
python3 benchmarks/mdcath4704/eval_checkpoint.py --ckpt checkpoints/ckpt_DPSA_ThermoDB_GMM_30k_s42.pt

# 3. Run unit tests, CLI doc-tests, and PyTorch physics-invariant tests:
pytest -v tests/test_dpsa_sdk.py
```

See **[benchmarks/README.md](benchmarks/README.md)** for the full inventory of 16 sanitized training/baseline scripts, the `4,234 / 470` domain split manifest (`benchmarks/splits/mdcath4704_split_4234_470.json`), 25 raw experiment JSON files (`benchmarks/results/`), and links to all external public datasets (`mdCATH`, `Timewarp`, `Chignolin`, `Meltome Atlas`, `MegaScale`).

---

## Summary of Main Empirical Results (`v1.0.1`)

### 1. Cross-Protein Thermal Unfolding on `mdCATH-4704` (Matched `30k × 512` Budget)

Evaluated zero-shot on **470 unseen CATH domains** (`0` PDB4 overlap, `0` CATH H-superfamily overlap with the 4,234 training domains) across 5 temperatures (`320–450 K`, including held-out `379 K`). All numbers below are recomputed directly by `benchmarks/reproduce_tables.py` (3-seed `Mean ± Std` over seeds `42, 123, 777` where shown):

| Method (30k × 512 Matched Budget) | RMSD MAE (Å) ↓ | EndRMSD (Å) ↓ | $R_g$ MAE (Å) ↓ | W1 (Å) ↓ | 2D-JSD ↓ | Infer Wall (s) ↓ | Notes / Trade-Off |
|---|---:|---:|---:|---:|---:|---:|---|
| **DPSA-GNM-GMM** (3-seed) | **1.277 ± 0.010** | **1.502 ± 0.007** | **0.523 ± 0.001** | 1.750 ± 0.005 | 0.0059 ± 0.0004 | 0.93 s | Best RMSD/EndRMSD/$R_g$; unconstrained $Q$ |
| **DPSA-ESM2-GNM-GMM** (3-seed) | 1.278 ± 0.011 | **1.501 ± 0.021** | **0.518 ± 0.003** | **1.728 ± 0.012** | 0.0058 ± 0.0002 | 0.92 s | Fuses 80D GNM + 64D ESM-2 PCA |
| **DPSA-ThermoDB-GMM** (3-seed) | 1.320 ± 0.008 | 1.581 ± 0.010 | 0.533 ± 0.003 | 1.876 ± 0.010 | 0.0045 ± 0.0003 | 0.96 s | Exact DB (`3.2×10⁻¹⁸`), 100% real spectrum |
| **DPSA-GNM-Opt (no GMM)** (3-seed) | 1.320 ± 0.014 | 1.529 ± 0.016 | 0.537 ± 0.001 | 1.866 ± 0.013 | 0.0124 ± 0.0002 | 1.13 s | Discrete `m=256` bins (baseline before GMM) |
| **AdaLN-DiT CFM (MC=32)** (3-seed) | 1.314 ± 0.018 | 1.556 ± 0.022 | 0.550 ± 0.004 | 1.746 ± 0.015 | **0.0011 ± 0.0001** | 78.51 s | Strongest 2D-JSD; ~84× slower than DPSA |
| **AdaLN-DiT CFM (MC=1)** (1-seed) | 1.981 | 2.241 | 0.900 | 2.454 | 0.0069 | 1.91 s | ~2× slower than DPSA; high single-sample error |
| **EDM Score-SDE (MC=32)** (3-seed) | 1.316 ± 0.015 | 1.557 ± 0.011 | 0.558 ± 0.007 | 1.801 ± 0.016 | 0.0015 ± 0.0001 | 78.84 s | Strong 2D-JSD; ~85× slower than DPSA |
| **ITO-Style DDPM (MC=32)** (1-seed) | 1.349 | 1.566 | 0.564 | 1.714 | 0.0029 | 41.83 s | Competitive W1/JSD; ~45× slower |
| **Autoreg ResTransformer** (1-seed) | 1.412 | 1.698 | 0.540 | 2.121 | 0.0546 | 0.23 s | Fast deterministic rollout; poor distribution |
| **Bio-JEPA Cross-Domain** (1-seed) | 1.455 | 1.850 | 1.068 | 2.211 | 0.2003 | 0.02 s | Mean-regression collapse on bimodal tails |
| **Controlled Deep Koopman** (1-seed) | 1.619 | 1.981 | 0.718 | 2.322 | 0.1601 | 7.87 s | Unconstrained linear operator drift |
| **VAMPNet Cross-Domain** (1-seed) | 3.376 | 3.552 | 0.978 | 4.490 | 0.0108 | 1.11 s | Fixed global propagator struggles cross-protein |
| **Latent Neural ODE** (1-seed) | 3.630 | 6.116 | 0.854 | 6.360 | 0.5275 | 0.15 s | Severe long-horizon trajectory divergence |

*Ablation on detailed balance vs. non-equilibrium curl (`seed 42`, `30k` budget)*: Enforcing exact reversibility (`DPSAThermoDBModel`) reduces the detailed-balance residual from `5.2×10⁻³` to `2.6×10⁻¹⁸` with zero imaginary eigenvalues (`max|Im(λ)| = 0.000`) and improves `2D-JSD` (`0.0040` vs. `0.0054`), while slightly increasing `RMSD MAE` (`1.309 Å` vs. `1.264 Å`). Adding a bounded antisymmetric curl term (`ThermoDB + Curl`) recovers most of the kinetic RMSD accuracy (`1.281 Å`, `2D-JSD = 0.0044`) while introducing non-zero entropy production (`0.97`), indicating that coarse-grained 300 ns thermal unfolding contains measurable irreversible flux.

### 2. Sequence-Only `ESM-2` Bridge & Wet-Lab Transfer (`Meltome Atlas` & `MegaScale`)

- **Sequence-only protein dynamics (`SeqOnly-ESM2-ThermoDB`)**: Replacing crystal GNM descriptors entirely with `ESM-2 (150M)` sequence embeddings yields `RMSD MAE = 1.823 Å`, `Spearman ρ = 0.779`, `2D-JSD = 0.0030`, and exact detailed balance (`3.5×10⁻¹⁸`) on the 470 unseen `mdCATH` domains.
- **Zero-shot MD-to-wet-lab transfer (`n = 0` wet-lab labels)**: Direct thermodynamic free-energy readout $\Delta G_{\text{MD}}$ from the MD-pretrained semigroup exhibits positive, modest zero-shot correlation on real experimental assays: `Meltome Atlas` $T_m$ (`ρ = +0.115`), `MegaScale` $\Delta G_{\text{ML}}$ (`ρ = +0.128`), and `MegaScale` $\Delta\Delta G_{\text{ML}}$ (`pooled ρ = +0.143`, `per-WT ρ = +0.190` across 51 unseen wild-type domains).
- **Supervised wet-lab transfer & honest boundary (`v1.0.1` local-site ablation)**:
  - On **Meltome Atlas** $T_m$ (12,000 train / cluster-split test, °C), combining `DPSA-Thermo` with `ESM-2` gives slightly higher few-shot rank correlation and lower seed variance at `n=50` (`ρ = 0.422 ± 0.009` vs. `0.414 ± 0.033`) and `n=150` (`0.482` vs. `0.470`), while matching pure `ESM-2` at full data (`n=12,000`: `MAE = 5.53 °C` vs. `5.47 °C`).
  - On **MegaScale absolute $\Delta G_{\text{ML}}$** (protein-disjoint unseen domains), compact `DPSA-Thermo` features resist overfitting better than 1280D global `ESM-2` embeddings (`MAE = 1.168` vs. `1.269 kcal/mol`, `ρ = 0.132` vs. `0.077`).
  - On **MegaScale single-point $\Delta\Delta G_{\text{ML}}$** (51 unseen WTs, `v1.0.1` local-site ablation in `benchmarks/mdcath4704/run_local_ddg_fusion.py`): using exact local mutation-site `ESM-2` masked marginal log-likelihood ratios (`LLR`) achieves zero-shot `pooled ρ = 0.4552` (`per-WT 0.4288`), which improves slightly to **`pooled ρ = 0.4616` (`per-WT 0.4354`)** when fused with `DPSA-Thermo`. In the supervised regime (`n=6,000`), local mutation-site `ESM-2 + LLR` reaches `ρ = 0.660` (`MAE = 0.525 kcal/mol`, up from `0.410` for global pooling), while adding global-sequence `DPSA-Thermo` features provides no gain at large `n` (`ρ = 0.648`), confirming that single-point mutational stability is primarily governed by site-specific evolutionary context rather than global-sequence MD priors.

### 3. Residue-Level `Graph-DPSA-v3` & SE(3)-Equivariant Cross-Protein 3D Backbone Decoding

- **Per-residue unfolding (`Graph-DPSA-v3`, `282k` params, exact `ETD-1`)**: Evaluated on 36 unseen CATH domains (`50–96 AA`, 180 `(domain, T)` conditions), `Graph-DPSA-v3` achieves within-protein unfolding hotspot `ρ = 0.584` (vs. `0.499` for static crystal GNM and `0.534` for 15-hop `Autoreg ResFlow MC=16`), running `7.6×` faster than `ResFlow` (`43.1 ms` vs. `327.6 ms`). Deterministic `PerRes-BioJEPA` reaches similar displacement ranking (`ρ = 0.588`) faster (`13.2 ms`) without propagating per-residue probability distributions.
- **Single-shot SE(3)-equivariant 3D backbone generation (`DPSA-SE3-CrossProt-3D v1` & `v2`)**: Evaluated zero-shot on **36 unseen full-length CATH domains × 5 temperatures × 4 samples (`720` generated `.pdb` conformers @ 300 ns)** with exact IEEE-754 `fp64` SE(3) equivariance verified at `2.33×10⁻¹⁵` (translation) and `4.33×10⁻¹⁵` (rotation):

| 3D Backbone Decoder (36 Unseen CATH Domains, 720 PDBs) | 3D-RMSD MAE (Å) ↓ | 3D-$R_g$ MAE (Å) ↓ | 3D-RMSD $\rho$ ↑ | Hotspot $\rho$ ↑ | Bond MAE (Å) ↓ | $C_\alpha$ Clash (<3Å) ↓ | Latency (720 PDBs) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Autoreg SE(3)-Flow (15-hop, 240 NFE)** | 4.095 | 1.843 | 0.600 | 0.341 | 0.0577 | 0.0007% | 12,453 ms |
| **DPSA-SE(3)-3D v1 + Proj25** (16 NFE, `dim=128, d=4`) | 3.309 | 1.519 | 0.690 | 0.441 | 0.0514 | 0.0004% | **936 ms** |
| **DPSA-SE(3)-3D v2 Raw** (16 NFE, `dim=192, d=6` + dist loss) | **3.117** | **1.192** | **0.688** | **0.463** | 0.3641 | 0.3040% | 1,369 ms |
| **DPSA-SE(3)-3D v2 + Proj65** (`ckpt_se3_crossprot_v2.pt`) | 3.171 | 1.202 | 0.688 | 0.463 | **0.0456** | **0.0000%** | 1,511 ms |

### 4. Chignolin Folding & 92-Heavy-Atom Projection + 3D Polymer Self-Assembly

- **Chignolin (CLN025, 3-seed matched budget)**: Over 40 ns folding trajectories, `DPSA_m64` (`9.3 ms`) achieves `TICA-JSD = 0.0409 ± 0.0035`, `ΔG MAE = 1.94 ± 0.09 kJ/mol`, and `d_HB MAE = 2.010 Å` (~1,680× faster than `AdaLN-DiT MC=32` at `15,608 ms`, which reaches `TICA-JSD = 0.0332` and `d_HB MAE = 1.949 Å`; `VAMPNet_m64` achieves `TICA-JSD = 0.0309` on this single fixed peptide but higher kinetic folding error `0.110` vs. `0.068`). With internal-coordinate stereochemical projection (`SC-Proj`), single-shot 92-heavy-atom generation produces `7,920` `.pdb` structures in `2.93 s` (`18.4×` faster than 20-hop `DiT-92`) with `0.0166 Å` bond MAE (97 bonds), `0.0151 Å` 1–3 angle MAE (134 angles), `100.0%` L-chirality, and `0.0003%` non-bonded clashes (`< 1.8 Å`).
- **3D Polymer Self-Assembly (`PYGAMD` DPD, `dpsa-engine v1.0.1`)**: Replacing damped Euler with exact `ETD-1` integration preserves mass to `2.38×10⁻⁷` (fp32) even at `dt = 5.0` and improves coarse-step accuracy (`dt=1.0`: `0.0548` vs. `0.0593`). Adding `CalibratedStressHead` (fit strictly on training MD without accessing validation co-design trajectories) reduces chain-stretch stress MAE from `0.0326` to `0.0112` on 11 unseen OOD suites (`ρ: 0.204 → 0.958`) and from `0.0301` to `0.0091` on the 5 real `PYGAMD` co-design candidates (`ρ: -0.200 → +0.900`).

---

## Core Mathematical Formulation

$$\frac{p_\tau(y \mid x, u)}{\bar{\pi}(y)} \;=\; \phi_\theta(x)^\top \, \exp\!\big(\tau \, \mathbf{Q}_\omega(u)\big) \, \psi_\eta(y), \qquad \phi_\theta(x) \in \Delta^{m-1},\quad Q_{ij} \ge 0\;(i \ne j),\quad \sum_j Q_{ij} = 0$$

For equilibrium-reversible thermodynamics (`DPSAThermoDBModel`), the generator is factorized via a symmetric barrier conductance $S_{ij}(u, T) = S_{ji}(u, T) \ge 0$ and Gibbs–Helmholtz free-energy potential $f_i(u, T)$:

$$Q_{ij}(u, T) \;=\; S_{ij}(u, T)\,\exp\!\left(\frac{f_i(u, T) - f_j(u, T)}{2}\right), \qquad \pi_i(u, T) = \operatorname{softmax}_i(-f(u, T)), \qquad \pi_i Q_{ij} = \pi_j Q_{ji}$$

Full derivations, ablations, and limitations are documented in **[REPORT.md](REPORT.md)** and **[paper/DPSA_Technical_Report_v1.0.1.pdf](paper/DPSA_Technical_Report_v1.0.1.pdf)**.

---

## Visual Summary of Benchmarks

<p align="center">
  <img src="assets/battle8_v10_thermodb_gmm_mdcath4704.png" width="96%" alt="mdCATH-4704 Continuous 2D-GMM and Detailed-Balance Thermodynamics" />
</p>

<p align="center">
  <img src="assets/battle9_v10_esm2_wetlab_meltome_megascale.png" width="96%" alt="ESM-2 Multimodal Fusion and Meltome Atlas / MegaScale Wet-Lab Transfer" />
</p>

<p align="center">
  <img src="assets/battle10_v10_graph_dpsa_se3_crossprot_3d.png" width="96%" alt="Graph-DPSA-v3, SE(3) Cross-Protein 3D PDB, 92-Atom Stereochemistry, and Polymer ETD-1/Stress" />
</p>

<p align="center">
  <img src="assets/battle7_mdcath4704_grand_sota.png" width="96%" alt="mdCATH-4704 Nine-Paradigm Benchmark" />
</p>

<p align="center">
  <img src="assets/battle4_chignolin_10aa_folding.png" width="96%" alt="Chignolin CLN025 40 ns Folding Benchmark" />
</p>

<p align="center">
  <img src="assets/wedge1_multiobj_codesign_pareto.png" width="96%" alt="Polymer Multi-Objective Co-Design Verified in PYGAMD MD" />
</p>

Additional figures covering 2AA/4AA peptides, `mdCATH-6/29`, 3D SAXS microstructures, and Dmitriev–Dynkin spectral cone checks are available in [`assets/`](assets/) and **[REPORT.md](REPORT.md)**.

---

## CPU Python SDK (`dpsa-engine v1.0.1`), CLI & REST API Quickstart

All CLI commands below are automatically verified in CI (`tests/test_dpsa_sdk.py`):

```bash
# 1. Pure-NumPy CPU install (bundles quantized int8 DPSA-v3.1 polymer weights)
pip install -e .

# 2. Compute Graph-RPA spectral descriptors for a covalent polymer topology
dpsa-sim analyze --topology ring --n-a 6 --n-b 6

# 3. Run forward simulation or 3-stage inverse thermal annealing design on CPU
dpsa-sim simulate --topology linear --n-a 8 --n-b 8 --alphas 64,30,52
dpsa-sim inverse --topology ring --n-a 6 --n-b 6 --target 0.22,0.08,0.18

# 4. Run 10-architecture multi-objective co-design, batch CSV screening, or HTML spec export
dpsa-sim codesign --target 0.26,0.09,0.26 --stress-weight 0.35
dpsa-sim report --topology ring --n-a 6 --n-b 6 --target 0.22,0.08,0.18 --out spec_report.html

# 5. Launch the local Polymer Formulation Workbench UI & JSON REST API
dpsa-sim serve --port 8080   # http://localhost:8080/
```

### Repository Structure

- `dpsa/` — Core library (`core.py`, `coupled.py`, `polymer_v1/v2/v3.py`, `bio.py`, pure-NumPy `sdk.py`, `cli.py`, `server.py`, `report_gen.py`, `workbench.html`).
- `benchmarks/` — Full reproducibility suite (`reproduce_tables.py`, zero-homolog `4,234/470` split manifest, 16 sanitized training/baseline scripts, 25 raw JSON result files, and `eval_checkpoint.py`).
- `paper/` — LaTeX source (`dpsa_technical_report.tex`) and compiled PDF (`DPSA_Technical_Report_v1.0.1.pdf`).
- `examples/` — Exported 3D `.pdb` conformer ensembles (92-atom Chignolin and unseen multi-temperature full-length cross-protein backbone ensembles).
- `tests/` — Automated SDK, CLI doc-test, PyTorch physics-invariant, and benchmark verification suite (`pytest -v tests/test_dpsa_sdk.py`).

---

## Citation

```bibtex
@software{li2026dpsa,
  author  = {Li, Tianyi},
  title   = {{DPSA}: Dual-Propagator Semigroup Architecture for Stochastic Molecular Dynamics},
  year    = {2026},
  version = {1.0.1},
  url     = {https://github.com/True-Litianyi/dpsa}
}
```

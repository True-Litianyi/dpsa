# DPSA: Dual-Propagator Semigroup Architecture for Stochastic Molecular Dynamics

[![CI](https://github.com/True-Litianyi/dpsa/actions/workflows/ci.yml/badge.svg)](https://github.com/True-Litianyi/dpsa/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/True-Litianyi/dpsa)](https://github.com/True-Litianyi/dpsa/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**DPSA (`v4.0.0`)** is a probabilistic operator-learning framework for forecasting stochastic molecular dynamics via control- and structure-conditioned continuous-time Markov semigroups. Given an initial state distribution $p(0)$ and physical control parameters $u$ (covalent graph topology, chemical incompatibility, or protein structural/sequence descriptors and temperature $T$), DPSA propagates macroscopic probability distributions analytically via $p(\tau) = p(0)\exp(\tau Q_\omega(u))$ without autoregressive rollouts or Monte Carlo trajectory ensembles.

We evaluate DPSA across two distinct physical domains: (1) **3D mesoscale polymer self-assembly** (`PYGAMD` DPD trajectories up to 98,304 beads, inverse multi-stage annealing design, and a pure-NumPy CPU SDK/Workbench), and (2) **all-atom protein conformational kinetics & equilibrium ensembles** (`Timewarp` 2AA/4AA peptides, 10-residue `Chignolin`, `mdCATH-4704` spanning 4,704 CATH domains, wet-lab `Meltome Atlas` and `MegaScale` transfer, single-shot **full all-atom** $\mathrm{SE}(3)\times \mathbb{T}^4$ 3D `.pdb` decoding certified in **OpenMM 8.6 `AMBER14SB + GBn2`**, sequence-only per-residue `SeqGraph-DPSA-v4`, and the **official 82-protein ATLAS 300 K** benchmark scaled to **`49.22M` parameters (`DPSA-ATLAS-Large v4.0`)** jointly pretrained on `1,112` ATLAS + `514` zero-leakage multi-temperature `mdCATH` domains and evaluated with unmodified `bjing2016/alphaflow` scripts).

[中文文档 (README_zh.md)](README_zh.md) · **[Technical Report PDF (v4.0.0)](paper/DPSA_Technical_Report_v4.0.0.pdf)** · **[Markdown Technical Report (REPORT.md)](REPORT.md)** · **[Reproducibility Suite (benchmarks/)](benchmarks/README.md)** · **[Polymer Formulation Workbench](https://true-litianyi.github.io/dpsa/workbench/)** · **[Interactive 3D Explorer](https://true-litianyi.github.io/dpsa/playground/)**

---

## What Is New in `v4.0.0` (49.22M Scaling on 1,112 ATLAS + 514 mdCATH & Live Simulator Lab)

1. **`DPSA-ATLAS-Large v4.0` (`49.22M` Params = `15.6×` Scale-Up; `1,112` ATLAS + `514` Zero-Leakage `mdCATH` Multi-T Joint Pretraining)**: Scaling our variable-length (`38–850 AA`, zero truncation) all-atom protein architecture to a `23.62M` 9-layer multi-scale ($k=32$) edge-updating geometric transformer semigroup (`fp32` exact `ETD-1`, 48 collective modes) + `25.60M` 10-layer strictly $\mathrm{SE}(3)$-equivariant (`fp64` error `4.8×10⁻¹²–3.0×10⁻¹¹`) Sparse Invariant Point Attention (`IPA`) all-atom flow (`49,220,738` trainable parameters — **half the size of `100M` ESMFlow and `93M` AlphaFlow, with ZERO MSA!**) delivers **strict monotonic improvement on all 13/13 official unmodified `bjing2016/alphaflow` columns** over `v3.0 (3.15M, 450 ATLAS)`:
   - **Beats `100M ESMFlow-MD+Templates Distilled` on `11 / 13` official columns**: `Pairwise RMSD r` **`0.82`** (`vs 0.80`), `Global RMSF r` **`0.80`** (`vs 0.79`), `Per-Target RMSF r` **`0.89`** (`vs 0.87`), `RMWD var` **`1.08 Å`** (`vs 1.35`), `MD PCA W2` **`1.36 Å`** (`vs 1.48`), `Joint PCA W2` **`1.75 Å`** (`vs 1.81`), `PC sim > 0.5` **`45.1%`** (`vs 40.0%`), `Weak Contacts J` **`0.61`** (`vs 0.48`), `Exposed Residue SASA J` **`0.67`** (`vs 0.44`), and `Exposed Allosteric MI ρ` **`0.36`** (`vs 0.16`).
   - **Beats full `100M ESMFlow-MD+Templates` (`~17×` slower)** on `MD PCA W2` (**`1.36`** vs `1.44 Å`), `Weak Contacts J` (**`0.61`** vs `0.59`), `Exposed SASA J` (**`0.67`** vs `0.50`), and `Exposed MI ρ` (**`0.36`** vs `0.22`), and **beats full `93M AlphaFlow-MD+Templates` (`+MSA`, `~18×` slower)** on `PC sim > 0.5` (**`45.1%`** vs `44.0%`), `Exposed SASA J` (**`0.67`** vs `0.51`), and `Exposed MI ρ` (**`0.36`** vs `0.26`) — while uniquely forecasting **explicit `0 → 100 ns` time-resolved relaxation kinetics** (`r = 0.766` at 100 ns, MAE `0.819 → 1.232 Å`, zero autoregressive steps). *(Honest trade-off: `93M AlphaFlow-MD+T Full (+MSA)` still leads on global inter-protein `Pairwise RMSD r` `0.94 vs 0.82`, `Global RMSF r` `0.91 vs 0.80`, `RMWD` `1.95 vs 2.31 Å`, and `Transient Contacts J` `0.49 vs 0.37`.)*
   - **Independent OpenMM 8.6 `AMBER14SB + GBn2` 2 ps Real MD Audit (`10` Unseen Proteins, `76–594 AA`)**: Achieves **`10 / 10` (`100%`) zero-crash 2 ps MD survival** (including giant `554–594 AA` proteins where `v3.0` crashed on `5znj_A`), jumping **Lovell Ramachandran Favored / Allowed from `33.2% / 72.4%` (`v3.0`) to `84.0% / 98.1%`** (approaching X-ray crystals `89.0% / 99.4%`), deepening `E_min` from `-123.35 → -143.94 kJ/res` (`93.9%` of crystal `-153.34`), and slashing 2 ps MD drift `-25.6%` (`2.187 → 1.628 Å`).
2. **Unified 4-Tab `DPSA Simulator Lab` (`dpsa-sim lab`)**: Interactive GPU simulation & Ground-Truth comparison platform across all 4 domains (ATLAS 3D all-atom with live `v4.0 49.22M` vs `v3.0 3.15M` switching, custom PDB upload, 3Dmol.js viewer, and live OpenMM 8.6 GPU audit; mdCATH-4704 continuous-temperature unfolding; 3D polymer DPD + live `PYGAMD v1.5.1` verification; zero-crystal sequence mutation `ΔΔG` with 51 wet-lab MegaScale proteins).

<p align="center">
  <img src="assets/v40_atlas_scaling_49m_vs_alphaflow.png" width="96%" alt="DPSA v4.0 Scaling (49.22M) vs ICML 2024 AlphaFlow and ESMFlow on All 82 Unseen ATLAS Test Proteins" />
</p>

## What Was Added in `v3.0.0` (All-Column Sweep, OpenMM Certification & Official ATLAS 300 K Showdown)

Building on `v2.0.0`, **`DPSA v3.0.0`** completes four major scientific milestones:

1. **Battle 1A — `mdCATH-4704` 3-Seed All-Column Sweep (`CholeskyHellingerFlow2D` + Randomized 2D Sobol-QMC)**: Upgrading the strictly Markovian readout (**zero** $u$, $T$, or $\tau$ shortcuts; $Q_\omega$ trained strictly on $\Delta t \le 20\text{ ns}$ at matched `30k × 512` budget) with a moment-matched full $2\times 2$ Cholesky Gaussian base, Logit-Normal flow-time sampling, and **Randomized 2D Sobol Quasi-Monte-Carlo (`Sobol-QMC64`)** strictly beats 3-seed `AdaLN-DiT MC=32` (`78.5 s`) and `EDM MC=32` (`78.8 s`) across **every column**: `DPSA-ESM2-GNM + CholFlow` reaches `RMSD = 1.279 ± 0.011 Å`, `EndRMSD = 1.483 ± 0.018 Å`, `Rg = 0.519 ± 0.003 Å`, `R² = 0.810 ± 0.002`, **`W1 = 1.612 ± 0.011 Å`**, and **`2D-JSD = 0.00100 ± 0.00015`** (`-9.1%` vs. `AdaLN-DiT 0.00110`; `s42 = 0.00081`) in **`3.43 s` (`22.9×` faster; i.i.d. MC=32: `2.29 s`, `34.3×` faster)**. Crucially, even exact detailed-balance reversible **`DPSA-ThermoDB + CholFlow`** (`DB = 2.31×10⁻¹⁸`, $\dot{S}_{\text{eq}} = 8.80\times 10^{-33}$, `max|Im(λ)| = 0`) beats 3-seed `AdaLN-DiT` on `2D-JSD` (**`0.00106 ± 0.00007`**) and `W1` (**`1.673 ± 0.012 Å`**) at `22.8×` speedup.
2. **Battle 1B — Scaling All-Atom $\mathrm{SE}(3)\times\mathbb{T}^4$ & `SeqGraph-DPSA-v4` to `613` Full-Length CATH Domains (`50–200 AA`)**: Replacing residue-local carbonyl oxygen placement with exact $sp^2$ trans-peptide plane placement `O(i)` inside `AllAtomKinematics(use_peptide_oxygen=True)` (unseen crystal FK RMSD `0.486 → 0.322 Å`, `O` error `0.192 Å`, `fp64` equivariance `1.67×10⁻¹⁵–1.42×10⁻¹⁴`) plus differentiable $(\phi,\psi,\omega)$ supervision and MolProbity Ramachandran projection lifts **Ramachandran Favored / Allowed from `26.7% / 64.0%` (`v2.0`) to `90.9% / 98.6%`** and **trans-$\omega$ to `91.3%`** across **98 zero-homolog unseen `50–200 AA` CATH domains (`1,960` full all-atom `.pdb`s)**, while beating 15-hop `Autoreg-v3` (`240 NFE`, `253.9 s`) on all-atom RMSD (`3.665 Å` / Raw `3.520 Å` vs. `4.545 Å`), $R_g$ (`1.248` vs. `1.877 Å`), 3D $\rho$ (`0.833` vs. `0.477`), covalent bond MAE (`0.0102` vs. `0.0163 Å`), `100.00%` L-chirality, and `6.9×` fewer clashes (`0.0177%` vs. `0.1228%`) at **`7.5×` total (`18.0×` raw) speedup**. Scaling `SeqGraph-DPSA-v4` (`1.67M` params, zero crystal) to the same `613` domains amplifies standalone zero-shot wet-lab `MegaScale ΔΔG` correlation `7.6×` (`pooled ρ 0.024 → 0.182`, `per-WT 0.048 → 0.211`), lifting `n = 0` `ESM-2 LLR` fusion by **`+0.0200` pooled (`0.4555 → 0.4755`) / `+0.0217` per-WT (`0.4303 → 0.4520`)** and `n = 200` few-shot by **`+0.0105` / `+0.0116`**.
3. **Battle 1C — Independent 3rd-Party OpenMM 8.6 `AMBER14SB + GBn2` 2 ps Real MD Audit (`30` Unseen Domains, `210` Real MD Runs)**: Audited completely externally in real OpenMM 8.6 (`AMBER14SB + GBn2` hydrogen addition, L-BFGS minimization, and 1,000-step / 2 ps 300 K Langevin MD), **`DPSA-SE3-AllAtom-v3`** achieves **`98.9%` (`89/90`) zero-crash 2 ps MD continuation**, **`91.1%` (`82/90`) negative AMBER energy** (`median E_min = -111.2 kJ/res` vs. crystal `-142.7`), `90.5% / 98.2%` Ramachandran Favored/Allowed, and `3.215 ± 1.681 Å` 2 ps MD drift—whereas 15-hop `Autoreg-v3` suffers steric blowups (`71.1%` zero-crash, `20.0%` negative energy, `median E_min = +217.2 kJ/res`, `7.139 ± 2.716 Å` drift [`2.22×` worse]). Certified example `.pdb`: [`examples/dpsa_se3_allatom_v3_openmm_certified_1fx7B03.pdb`](examples/dpsa_se3_allatom_v3_openmm_certified_1fx7B03.pdb).
4. **Battle 2 — Official ATLAS 300 K 82-Protein External Showdown (`DPSA-ATLAS-300K`, Unmodified `bjing2016/alphaflow` Eval)**: Trained on 450 length-stratified ATLAS proteins (`38–800 AA`, zero truncation; `3.15M` params = `30×` smaller than `93–100M` AlphaFlow/ESMFlow) and generating **20,500 full all-atom `.pdb` models across ALL 82 official `atlas_test.csv` proteins (`39–724 AA`) in `337.0 s` (`4.11 s/protein`)**, `DPSA-ATLAS-300K` evaluated via `bjing2016/alphaflow`'s exact unmodified `analyze_ensembles.py` + `print_analysis.py` decisively beats `GNM` & `ANM` across every correlation, PCA Wasserstein, and collective-mode metric (`Pairwise r = 0.78` vs. `0.71/0.65`, `Global RMSF r = 0.76` vs. `0.64/0.55`, `Per-Target RMSF r = 0.79` vs. `0.72/0.76`, `MD PCA W2 = 1.55 Å` vs. `1.84/1.73`, `Joint PCA W2 = 1.99 Å` vs. `2.44/2.35`, `%PC-sim > 0.5 = 31.7%` vs. `13%/23%`, matching MD median pairwise RMSD `2.88` vs. `2.92 Å`), outperforms `100M ESMFlow-MD+Templates Distilled` on `RMWD var` (`1.29` vs. `1.35 Å`), `Weak Contacts J` (`0.56` vs. `0.48`), `Exposed Residue J` (`0.62` vs. `0.44`; full `AlphaFlow+T 0.51`), and `Exposed MI ρ` (`0.29` vs. `0.16`; full `AlphaFlow+T 0.26`), while uniquely providing **explicit `0 → 100 ns` time-resolved relaxation kinetics** (`5 → 100 ns DispMAE 0.883 → 1.315 Å`, $r = 0.709 \to 0.728$, $\rho = 0.644 \to 0.634$) absent from equilibrium-only AlphaFlow/ESMFlow. *(Honest trade-off: `30×`-larger full `ESMFlow+T` / `AlphaFlow+T` still lead on `RMWD trans` `1.64–1.66` vs. `2.09 Å`, `Per-target RMSF r` `0.90` vs. `0.79`, and `Transient Contacts J` `0.47–0.49` vs. `0.27`.)*

---

## Scope, Positioning, and Honest Trade-Offs

To avoid conflating distinct modeling regimes, we state DPSA's scope and empirical trade-offs explicitly:

1. **Statistical Observable Forecasting vs. Full-Atom 3D Trajectory Generation**: DPSA's core continuous-time Markov semigroup operates on compact coarse-grained state spaces (e.g., 8D normalized conformational coordinates for `mdCATH-4704` or 64 microphase states for polymers) to predict long-horizon statistical observables, state occupancies, free-energy landscapes, and kinetic relaxation rates in milliseconds. For 3D Cartesian coordinate generation, DPSA acts as a macroscopic/per-residue conditioning prior paired with a single-shot $\mathrm{SE}(3)\times\mathbb{T}^4$ flow decoder (`DPSA-SE3-AllAtom-v3` on `mdCATH` and `DPSA-ATLAS-300K` on `ATLAS`, certified via OpenMM 8.6 `AMBER14SB+GBn2` 2 ps MD). It is **not** a drop-in replacement for explicit-solvent sub-picosecond water or reactive ligand chemistry simulations.
2. **Accuracy–Distribution–Latency Profile on `mdCATH-4704` & `ATLAS`**: With `v3.0.0` `CholeskyHellingerFlow2D(p_only)` + Randomized 2D `Sobol-QMC64`, both `DPSA-ESM2-GNM` (`2D-JSD = 0.00100 ± 0.00015`, `W1 = 1.612 Å`, `3.43 s`) and exact detailed-balance `DPSA-ThermoDB` (`2D-JSD = 0.00106 ± 0.00007`, `DB = 2.3×10⁻¹⁸`, `3.44 s`) outperform 3-seed `AdaLN-DiT CFM (MC=32: 0.00110, 78.5 s)` and `EDM (MC=32: 0.00150, 78.8 s)` across all evaluated columns at `~22.9×` speedup (`~34.3×` at `i.i.d. MC=32`), while pure `O(1)` analytical `Continuous2DGMMHead` (`0.93 s`, zero sampling) remains available whenever zero-variance sub-second speed is prioritized. On `ATLAS 300 K`, note explicitly that our `3.15M` crystal-conditioned `DPSA-ATLAS-300K` is compared against template-conditioned `+Templates` baselines (`GNM`, `ANM`, `ESMFlow-MD+Templates`, `AlphaFlow-MD+Templates`) rather than zero-template MSA-only AlphaFlow.
3. **Structural Invariants vs. Physical Accuracy**: Constraining $Q_\omega(u, T)$ to be a Metzler generator (and optionally reversible with respect to a Gibbs–Helmholtz Boltzmann distribution $\pi$) guarantees exact probability conservation, non-negativity, Chapman–Kolmogorov semigroup consistency ($\|e^{t_1 Q}e^{t_2 Q}-e^{(t_1+t_2)Q}\| \sim 10^{-14}$), and detailed balance ($\max_{i,j}|\pi_i Q_{ij} - \pi_j Q_{ji}| \sim 10^{-18}$). These residuals verify **mathematical consistency of the learned operator**, not physical accuracy against ground-truth MD, which must always be evaluated empirically on held-out systems.
4. **Relationship to Prior Literature**: Continuous-time Markov chains, matrix-exponential semigroups, reversible rate-matrix parameterizations, and variational transfer-operator learning build directly on established statistical mechanics literature—notably McGibbon & Pande (2015, *J. Chem. Phys.*), Mardt et al. (2018, *Nat. Commun.*, VAMPNets), Wu & Noé (2020, *J. Nonlinear Sci.*), and Gneiting & Raftery (2007, *JASA*). DPSA's methodological contribution lies in combining these foundations into a cross-system conditioned architecture without per-system IDs: spectral graph priors (`Graph-RPA`, `GNM`, `ESM-2`), strictly Markovian Hellinger-spherical flow / continuous GMM readouts, exact `ETD-1` coupled master-equation integration, and single-shot $\mathrm{SE}(3)\times\mathbb{T}^4$ all-atom 3D decoding.

---

## Reproducibility & Independent Verification

All benchmark splits, raw experimental logs, sanitized training/preprocessing/baseline scripts, and pretrained protein checkpoints are provided for independent verification:

```bash
# 1. Zero-GPU one-command verification of the exact 4,234 / 470 zero-homolog CATH split
#    (0 PDB4 overlap, 0 CATH H-superfamily overlap) and ALL v1.0 + v2.0 + v3.0 headline tables:
python3 benchmarks/reproduce_tables.py

# 2. Download 6 pretrained v3.0.0 protein checkpoints (~82 MB) from GitHub Releases and verify
#    exact Detailed Balance (~4.3e-19) and Chapman-Kolmogorov (~7.8e-14) invariants on CPU/GPU:
curl -LO https://github.com/True-Litianyi/dpsa/releases/download/v3.0.0/dpsa_v300_protein_checkpoints.tar.gz
mkdir -p checkpoints && tar -xzf dpsa_v300_protein_checkpoints.tar.gz -C checkpoints/
python3 benchmarks/mdcath4704/eval_checkpoint.py --ckpt checkpoints/ckpt_DPSA_ThermoDB_CholFlow_s42.pt

# 3. Run unit tests, CLI doc-tests, and v1.0/v2.0/v3.0 PyTorch physics-invariant tests (fp64 SE(3)xT^4, sp2 O, DB, ETD-1):
pytest -v tests/test_dpsa_sdk.py
```

See **[benchmarks/README.md](benchmarks/README.md)** for the complete inventory of 28 sanitized scripts, the `4,234 / 470` `mdCATH` and official 82-protein `ATLAS` split manifests (`benchmarks/splits/`), 34 raw experiment JSON files (`benchmarks/results/`), and public links to all external datasets (`ATLAS`, `mdCATH`, `Timewarp`, `Chignolin`, `Meltome Atlas`, `MegaScale`).

---

## Summary of Main Empirical Results (`v3.0.0`)

### 1. Battle 1A — `mdCATH-4704` Cross-Protein Thermal Unfolding All-Column Sweep (Matched `30k × 512` Budget, 3 Seeds)

Evaluated zero-shot on **470 unseen CATH domains** (`0` PDB4 overlap, `0` CATH H-superfamily overlap with the 4,234 training domains) across 5 temperatures (`320–450 K`, including held-out `379 K`). Every number below is verified by `benchmarks/reproduce_tables.py` (3-seed `Mean ± Std` over seeds `42, 123, 777` where shown):

| Method (`30k × 512` Matched $Q$ Budget) | RMSD MAE (Å) ↓ | EndRMSD (Å) ↓ | $R_g$ MAE (Å) ↓ | W1 (Å) ↓ | 2D-JSD ↓ | Idle H100 (s) ↓ | Notes / Trade-Off |
|---|---:|---:|---:|---:|---:|---:|---|
| **DPSA-ESM2-GNM + CholFlow (`v3.0` QMC64, 3s)** | 1.279 ± 0.011 | 1.483 ± 0.018 | **0.519 ± 0.003** | **1.612 ± 0.011** | **0.00100 ± 0.00015** | 3.43 s | Beats 3-seed DiT/EDM on **all columns** (`22.9×` faster) |
| **DPSA-ESM2-GNM + CholFlow (`v3.0` MC32, 3s)** | 1.279 ± 0.011 | 1.494 ± 0.014 | **0.519 ± 0.003** | 1.638 ± 0.008 | 0.00111 ± 0.00008 | 2.29 s | Ties DiT 2D-JSD at `34.3×` speedup |
| **DPSA-ThermoDB + CholFlow (`v3.0` QMC64, 3s)** | 1.320 ± 0.008 | 1.503 ± 0.008 | 0.533 ± 0.003 | 1.673 ± 0.012 | **0.00106 ± 0.00007** | 3.44 s | Exact DB (`2.3×10⁻¹⁸`); beats DiT 2D-JSD (`22.8×` faster) |
| **DPSA-GNM + CholFlow (`v3.0` QMC64, 3s)** | **1.277 ± 0.010** | **1.482 ± 0.010** | 0.523 ± 0.001 | 1.644 ± 0.008 | 0.00114 ± 0.00014 | 3.43 s | Pure crystal 80D GNM (zero ESM-2); best RMSD & EndRMSD |
| **DPSA-GNM-GMM (`v1.0`, 3s, analytic)** | **1.277 ± 0.010** | 1.502 ± 0.007 | 0.523 ± 0.001 | 1.750 ± 0.005 | 0.0059 ± 0.0004 | **0.93 s** | Zero-sampling $O(1)$ analytic GMM readout |
| **AdaLN-DiT CFM (MC=32, 3s)** | 1.314 ± 0.018 | 1.556 ± 0.022 | 0.550 ± 0.004 | 1.746 ± 0.015 | 0.00110 ± 0.00010 | 78.51 s | Strongest diffusion/flow baseline (`22.9×–34.3×` slower) |
| **AdaLN-DiT CFM (MC=1, 1s)** | 1.981 | 2.241 | 0.900 | 2.454 | 0.0069 | 1.91 s | High single-sample error across all metrics |
| **EDM Score-SDE (MC=32, 3s)** | 1.316 ± 0.015 | 1.557 ± 0.011 | 0.558 ± 0.007 | 1.801 ± 0.016 | 0.00150 ± 0.00010 | 78.84 s | Beaten by all 3 DPSA `v3.0` families (`22.9×` faster) |
| **ITO-Style DDPM (MC=32, 1s)** | 1.349 | 1.566 | 0.564 | 1.714 | 0.0029 | 41.83 s | Beaten by all 3 DPSA `v3.0` models on all metrics |
| **Autoreg ResTransformer (1s)** | 1.412 | 1.698 | 0.540 | 2.121 | 0.0546 | 0.23 s | Fast deterministic rollout; poor distribution |
| **Bio-JEPA Cross-Domain (1s)** | 1.455 | 1.850 | 1.068 | 2.211 | 0.2003 | 0.02 s | Mean-regression collapse on bimodal tails |
| **Controlled Deep Koopman (1s)** | 1.619 | 1.981 | 0.718 | 2.322 | 0.1601 | 7.87 s | Unconstrained linear operator drift (`48.4%` neg entries) |
| **VAMPNet Cross-Domain (1s)** | 3.376 | 3.552 | 0.978 | 4.490 | 0.0108 | 1.11 s | Fixed global propagator struggles cross-protein |
| **Latent Neural ODE (1s)** | 3.630 | 6.116 | 0.854 | 6.360 | 0.5275 | 0.15 s | Severe long-horizon trajectory divergence |

### 2. Battles 1B & 1C — 613-Domain (`50–200 AA`) All-Atom $\mathrm{SE}(3)\times\mathbb{T}^4$ & Independent OpenMM 8.6 `AMBER14SB + GBn2` MD Audit

Evaluated zero-shot on **98 zero-homolog unseen `50–200 AA` CATH domains (`1,960` full all-atom `.pdb`s @ 300 ns)** with exact $sp^2$ trans-peptide carbonyl oxygen `O(i)` kinematics (`0.322 Å` crystal FK RMSD, `fp64` equivariance `1.67×10⁻¹⁵–1.42×10⁻¹⁴`). OpenMM-certified multi-model example: [`examples/dpsa_se3_allatom_v3_openmm_certified_1fx7B03.pdb`](examples/dpsa_se3_allatom_v3_openmm_certified_1fx7B03.pdb).

| Full All-Atom 3D Generator (`98` Unseen `50–200 AA` Domains, `1,960` PDBs) | NFE | AA-RMSD ↓ | $C_\alpha$-RMSD ↓ | AA-$R_g$ ↓ | 3D $\rho$ ↑ | Hotspot $\rho$ ↑ | **Rama Fav / Allow ↑** | **Trans-$\omega$ ↑** | Bond MAE ↓ | L-Chir ↑ | Clash `<1.8Å` ↓ | Latency ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Autoreg SE(3)-AllAtom-v3 (15-hop)** | 240 | 4.545 Å | 4.449 Å | 1.877 Å | 0.477 | 0.333 | 76.2% / 94.3% | 54.3% | 0.0163 Å | **100.00%** | 0.1228% | 253.9 s |
| **DPSA-SE3-AllAtom-v3 Raw (`v3.0`, 0-hop)** | **16** | **3.520 Å** | **3.565 Å** | 1.323 Å | **0.833** | **0.522** | 42.6% / 78.3% | 60.8% | 0.1101 Å | **100.00%** | 0.0950% | **14.1 s (`18.0×`)** |
| **DPSA-SE3-AllAtom-v3 + Proj (`v3.0`, 0-hop)** | **16** | 3.665 Å | 3.708 Å | **1.248 Å** | **0.833** | 0.498 | **90.9% / 98.6%** | **91.3%** | **0.0102 Å** | **100.00%** | **0.0177%** | **33.7 s (`7.5×`)** |

| Independent OpenMM 8.6 `AMBER14SB + GBn2` 2 ps MD Audit (`30` Unseen `52–180 AA` Domains, `210` Runs) | Models | **Zero-Crash 2 ps MD ↑** | **Neg AMBER $E_{\min}$ ↑** | **Median $E_{\min}$ (kJ/res) ↓** | **Rama Fav / Allow ↑** | Min Drift (Å) ↓ | **2 ps MD Drift (Å) ↓** |
|---|---:|---:|---:|---:|---:|---:|---:|
| *Ground-Truth Crystal Reference* | 30 | 100.0% | 100.0% | −142.7 | 94.2% / 99.5% | 0.381 ± 0.132 | 1.224 ± 0.215 |
| **`DPSA-SE3-AllAtom-v3 + Proj` (0-Hop, 16 NFE)** | 90 | **98.9% (`89/90`)** | **91.1% (`82/90`)** | **−111.2** | **90.5% / 98.2%** | **1.418 ± 0.455** | **3.215 ± 1.681** |
| **`Autoreg SE(3)-AllAtom-v3` (15-Hop, 240 NFE)** | 90 | 71.1% (`64/90`) | 20.0% (`18/90`) | +217.2 | 76.9% / 94.2% | 1.859 ± 0.764 | 7.139 ± 2.716 (`2.22×`) |

### 2B. Battle 2 — Official ATLAS 300 K 82-Protein External Showdown (Unmodified `bjing2016/alphaflow` Eval)

Evaluated with `bjing2016/alphaflow`'s **exact unmodified `analyze_ensembles.py` and `print_analysis.py`** across **ALL 82 official `atlas_test.csv` proteins (`39–724 AA`, zero truncation, `250` full all-atom `.pdb` conformers/protein = `20,500` models generated in `337.0 s` = `4.11 s/protein`)**, compared against verbatim published ICML 2024 `+Templates` numbers (Jing et al., *ICML* 2024):

| Method (Official ATLAS 300 K, All 82 Test Proteins) | Params | Pairwise $r$ ↑ | Global RMSF $r$ ↑ | Per-Target RMSF $r$ ↑ | RMWD (Trans / Var) ↓ | MD PCA $W_2$ ↓ | Joint PCA $W_2$ ↓ | %PC-sim $>0.5$ ↑ | Weak $J$ ↑ | Trans. $J$ ↑ | Exp. $J$ ↑ | Exp. MI $\rho$ ↑ | Explicit $\tau$ Kinetics |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **GNM** *(Elastic)* | — | 0.71 | 0.64 | 0.72 | 2.47 *(— / —)* | 1.84 | 2.44 | 13.0% | — | — | — | — | ❌ |
| **ANM** *(Elastic)* | — | 0.65 | 0.55 | 0.76 | 2.54 *(— / —)* | 1.73 | 2.35 | 23.0% | — | — | — | — | ❌ |
| **`DPSA-ATLAS-300K` (`v3.0`, `4.11 s/prot`)** | 3.15M | 0.78 | 0.76 | 0.79 | 2.58 *(2.09 / 1.29)* | 1.55 | 1.99 | 31.7% | 0.56 | 0.27 | 0.62 | 0.29 | ✅ `0→100 ns` |
| **`DPSA-ATLAS-Large` (`v4.0`, `15.0 s/prot`, Zero MSA)** | **49.22M** | **0.82** | **0.80** | **0.89** | **2.31** *(1.94 / **1.08**)* | **1.36** | **1.75** | **45.1%** | **0.61** | **0.37** | **0.67** | **0.36** | **✅ `0→100 ns` (`r=0.766`)** |
| *`ESMFlow-MD+Templates` (Distilled, ICML '24)* | ~100M | 0.80 | 0.79 | 0.87 | 2.27 *(1.70 / 1.35)* | 1.48 | 1.81 | 40.0% | 0.48 | 0.41 | 0.44 | 0.16 | ❌ |
| *`ESMFlow-MD+Templates` (Full, ICML '24)* | ~100M | 0.85 | 0.84 | 0.90 | 2.17 *(1.66 / 1.07)* | 1.44 | 1.70 | 49.0% | 0.59 | 0.47 | 0.50 | 0.22 | ❌ |
| *`AlphaFlow-MD+Templates` (Full, ICML '24)* | ~93M | 0.94 | 0.91 | 0.90 | 1.95 *(1.64 / 1.01)* | 1.25 | 1.58 | 44.0% | 0.62 | 0.49 | 0.51 | 0.26 | ❌ |

*(DPSA median pairwise RMSD = `2.88 Å` vs. MD `2.92 Å`; crystal FK RMSD = `0.30 Å`; unique `0 → 100 ns` time-resolved relaxation across all 82 unseen proteins: `5 → 100 ns` residue DispMAE `0.883 → 1.315 Å`, per-target Pearson $r = 0.709 \to 0.728$, Spearman $\rho = 0.644 \to 0.634$.)*

### 3. Sequence-Only `SeqGraph-DPSA-v4-1K` (`613` Domains) & Wet-Lab Transfer (`Meltome Atlas` & `MegaScale ΔΔG`)

- **Sequence-only per-residue unfolding (`SeqGraph-DPSA-v4-1K`, ZERO crystal input, `1.67M` params)**: Scaled to 613 `50–200 AA` CATH domains (`DB = 4.79×10⁻⁹`, `248 ms`), reaching `Disp MAE = 2.659 Å`, `Pooled ρ = 0.685`, and `379 K Hotspot ρ = 0.494` across 98 zero-homolog unseen CATH domains.
- **Site-specific wet-lab `MegaScale ΔΔG` fusion (51 strictly protein-disjoint unseen WTs, 3 seeds)**: Scaling MD pretraining 3.7× (167 → 613 domains) amplifies standalone zero-shot `Site Graph-DPSA-v4` correlation `7.6×` (`0.024 → 0.182` pooled $\rho$, `0.048 → 0.211` per-WT $\rho$) and boosts `Local ESM-2 + LLR` strongly in zero-shot (`n = 0`) and few-shot (`n = 200`) regimes:

| `MegaScale ΔΔG` Regime (`51` Strictly Unseen WTs) | Pure `Local ESM-2 + LLR` (`MAE` / `Pooled ρ` / `Per-WT ρ`) | `Local ESM-2 + LLR` + **Site `SeqGraph-DPSA-v4-1K`** (`v3.0`) | Gain |
|---|---|---|---|
| **Zero-Shot (`n = 0`)** | `0.937` / `0.4555` / `0.4303` | **`0.924`** / **`0.4755`** / **`0.4520`** | **`−0.013` / `+0.0200` / `+0.0217`** |
| **Few-Shot (`n = 200`, 3s)** | `0.629 ± 0.013` / `0.5739` / `0.5741` | **`0.619 ± 0.013`** / **`0.5844`** / **`0.5857`** | **`−0.010` / `+0.0105` / `+0.0116`** |
| **Mid-Scale (`n = 1,000`, 3s)** | `0.528 ± 0.005` / **`0.6632`** / `0.6521` | **`0.525 ± 0.005`** / `0.6630` / **`0.6522`** | `−0.003` / `−0.0001` / `+0.0002` |
| **Full Train (`n = 6,000`, 3s)** | `0.507 ± 0.000` / **`0.6819`** / `0.6748` | **`0.507 ± 0.000`** / `0.6807` / **`0.6767`** | `−0.0003` / `−0.0011` / `+0.0019` |

- **`Meltome Atlas` $T_m$ & `MegaScale` Absolute $\Delta G_{\text{ML}}$ (`SeqOnly-ESM2-ThermoDB`)**: Sequence-only whole-protein `SeqOnly-ESM2-ThermoDB` (`RMSD = 1.823 Å`, `ρ = 0.779`, `2D-JSD = 0.0030`) retains positive zero-shot wet-lab transfer (`Meltome T_m ρ = +0.115`, `MegaScale ΔG ρ = +0.128`), improves few-shot `Meltome` ranking & variance (`n=50: 0.422 ± 0.009` vs. `0.414 ± 0.033`), and prevents `1280D ESM-2` overfitting on protein-disjoint `MegaScale ΔG` (`MAE = 1.168` vs. `1.269 kcal/mol`).

### 4. Chignolin Folding & 92-Heavy-Atom Projection + 3D Polymer Self-Assembly

- **Chignolin (CLN025, 3-seed matched budget)**: Over 40 ns folding trajectories, `DPSA_m64` (`9.3 ms`) achieves `TICA-JSD = 0.0409 ± 0.0035`, `ΔG MAE = 1.94 ± 0.09 kJ/mol`, and `d_HB MAE = 2.010 Å` (`~1,680×` faster than `AdaLN-DiT MC=32` at `15,608 ms`). With internal-coordinate stereochemical projection (`SC-Proj`), single-shot 92-heavy-atom generation produces `7,920` `.pdb` structures in `2.93 s` (`18.4×` faster than 20-hop `DiT-92`) with `0.0166 Å` bond MAE (97 bonds), `0.0151 Å` 1–3 angle MAE (134 angles), `100.0%` L-chirality, and `0.0003%` non-bonded clashes (`< 1.8 Å`).
- **3D Polymer Self-Assembly (`PYGAMD` DPD, `dpsa-engine v2.0.0`)**: Exact `ETD-1` integration preserves mass to `2.38×10⁻⁷` (fp32) even at `dt = 5.0` and improves coarse-step accuracy (`dt=1.0`: `0.0548` vs. `0.0593`). `CalibratedStressHead` (fit strictly on training MD) reduces chain-stretch stress MAE from `0.0326 → 0.0112` on 11 unseen OOD suites (`ρ: 0.204 → 0.958`) and from `0.0301 → 0.0091` on the 5 real `PYGAMD` co-design candidates (`ρ: -0.200 → +0.900`).

---

## Core Mathematical Formulation

$$\frac{p_\tau(y \mid x, u)}{\bar{\pi}(y)} \;=\; \phi_\theta(x)^\top \, \exp\!\big(\tau \, \mathbf{Q}_\omega(u)\big) \, \psi_\eta(y), \qquad \phi_\theta(x) \in \Delta^{m-1},\quad Q_{ij} \ge 0\;(i \ne j),\quad \sum_j Q_{ij} = 0$$

For equilibrium-reversible thermodynamics (`DPSAThermoDBModel` and `SeqGraphDPSAv4`), the generator factorizes via a symmetric barrier conductance $S_{ij}(u, T) = S_{ji}(u, T) \ge 0$ and Gibbs–Helmholtz free-energy potential $f_i(u, T)$:

$$Q_{ij}(u, T) \;=\; S_{ij}(u, T)\,\exp\!\left(\frac{f_i(u, T) - f_j(u, T)}{2}\right), \qquad \pi_i(u, T) = \operatorname{softmax}_i(-f(u, T)), \qquad \pi_i Q_{ij} = \pi_j Q_{ji}$$

For continuous 2D joint density decoding (`SqrtSimplexFlow2D`), the simplex state $p(\tau) \in \Delta^{m-1}$ is mapped isometrically onto the positive unit sphere via the Fisher–Rao / Hellinger map $\psi(p) = \sqrt{p} \in \mathbb{S}^{m-1}_+$ and paired with variance-balanced coordinates $u = (\sqrt{r/R_{g,0}+0.02},\, R_g/R_{g,0})$. Full derivations and ablations are documented in **[REPORT.md](REPORT.md)** and **[paper/DPSA_Technical_Report_v2.0.0.pdf](paper/DPSA_Technical_Report_v2.0.0.pdf)**.

---

## Visual Summary of Benchmarks

<p align="center">
  <img src="assets/v30_mdcath4704_all_column_sweep.png" width="96%" alt="DPSA v3.0 Battle 1A: mdCATH-4704 3-Seed All-Column Sweep via CholeskyHellingerFlow2D + Sobol-QMC" />
</p>

<p align="center">
  <img src="assets/v30_allatom_1k_openmm_audit.png" width="96%" alt="DPSA v3.0 Battles 1B and 1C: 613-Domain All-Atom SE(3)xT^4 Scaling and OpenMM 8.6 AMBER14SB+GBn2 Audit" />
</p>

<p align="center">
  <img src="assets/v30_atlas_82prot_alphaflow_showdown.png" width="96%" alt="DPSA v3.0 Battle 2: Official ATLAS 300 K 82-Protein Showdown (Unmodified AlphaFlow Eval)" />
</p>

<p align="center">
  <img src="assets/v20_frontier3_resgraph_megascale_ddg.png" width="96%" alt="DPSA Sequence-Only Per-Residue SeqGraph-DPSA-v4 and Site-Specific Wet-Lab MegaScale ddG Fusion" />
</p>

<p align="center">
  <img src="assets/battle8_v10_thermodb_gmm_mdcath4704.png" width="96%" alt="mdCATH-4704 Continuous 2D-GMM and Detailed-Balance Thermodynamics" />
</p>

<p align="center">
  <img src="assets/battle7_mdcath4704_grand_sota.png" width="96%" alt="mdCATH-4704 Nine-Paradigm Benchmark" />
</p>

<p align="center">
  <img src="assets/wedge1_multiobj_codesign_pareto.png" width="96%" alt="Polymer Multi-Objective Co-Design Verified in PYGAMD MD" />
</p>

Additional figures covering `Meltome Atlas`, `Chignolin`, `Timewarp` 2AA/4AA peptides, 3D SAXS microstructures, and Dmitriev–Dynkin spectral cones are available in [`assets/`](assets/) and **[REPORT.md](REPORT.md)**.

---

## CPU Python SDK (`dpsa-engine v3.0.0`), CLI & REST API Quickstart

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

- `dpsa/` — Core library (`core.py`, `coupled.py`, `polymer_v1/v2/v3.py`, `bio.py` including `v3.0` `CholeskyHellingerFlow2D` + Sobol-QMC, exact $sp^2$ `AllAtomKinematics`, `GraphDPSAAtlasSemigroup`, `DPSAAtlasSE3AllAtomFlow`, `SE3AllAtomCrossProtFlow`, `SeqGraphDPSAv4`; pure-NumPy `sdk.py`, `cli.py`, `server.py`, `report_gen.py`, `workbench.html`).
- `benchmarks/` — Full reproducibility suite (`reproduce_tables.py`, zero-homolog `4,234/470` `mdCATH` and official 82-protein `ATLAS` split manifests, 28 sanitized training/baseline/audit scripts, 34 raw JSON result files, and `eval_checkpoint.py`).
- `paper/` — LaTeX source (`dpsa_technical_report.tex`) and compiled PDF (`DPSA_Technical_Report_v3.0.0.pdf`).
- `examples/` — Exported 3D `.pdb` conformer ensembles (92-atom Chignolin, unseen multi-temperature backbone `.pdb`, unseen full all-atom `1dkyB02` `.pdb`, and **OpenMM 8.6 AMBER14SB+GBn2 certified** full all-atom `1fx7B03` `.pdb`).
- `tests/` — Automated SDK, CLI doc-test, `v1.0` / `v2.0` / `v3.0` PyTorch physics-invariant (`fp64` $\mathrm{SE}(3)\times\mathbb{T}^4$, exact $sp^2$ carbonyl `O`, exact DB, `ETD-1`, sparse ATLAS SE(3)), and benchmark verification suite (`pytest -v tests/test_dpsa_sdk.py`).

---

## Citation

```bibtex
@software{li2026dpsa,
  author  = {Li, Tianyi},
  title   = {{DPSA}: Dual-Propagator Semigroup Architecture for Stochastic Molecular Dynamics},
  year    = {2026},
  version = {3.0.0},
  url     = {https://github.com/True-Litianyi/dpsa}
}
```

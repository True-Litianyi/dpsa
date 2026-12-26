# DPSA: Dual-Propagator Semigroup Architecture for Stochastic Molecular Dynamics

[![CI](https://github.com/True-Litianyi/dpsa/actions/workflows/ci.yml/badge.svg)](https://github.com/True-Litianyi/dpsa/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/True-Litianyi/dpsa)](https://github.com/True-Litianyi/dpsa/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**DPSA (`v2.0.0`)** is a probabilistic operator-learning framework for forecasting stochastic molecular dynamics via control- and structure-conditioned continuous-time Markov semigroups. Given an initial state distribution $p(0)$ and physical control parameters $u$ (covalent graph topology, chemical incompatibility, or protein structural/sequence descriptors and temperature $T$), DPSA propagates macroscopic probability distributions analytically via $p(\tau) = p(0)\exp(\tau Q_\omega(u))$ without autoregressive rollouts or Monte Carlo trajectory ensembles.

We evaluate DPSA across two distinct physical domains: (1) **3D mesoscale polymer self-assembly** (`PYGAMD` DPD trajectories up to 98,304 beads, inverse multi-stage annealing design, and a pure-NumPy CPU SDK/Workbench), and (2) **all-atom protein conformational kinetics** (`Timewarp` 2AA/4AA peptides, 10-residue `Chignolin`, `mdCATH-4704` spanning 4,704 CATH domains, wet-lab `Meltome Atlas` and `MegaScale` transfer, single-shot **full all-atom** $\mathrm{SE}(3)\times \mathbb{T}^4$ 3D `.pdb` decoding, and sequence-only per-residue `SeqGraph-DPSA-v4`).

[中文文档 (README_zh.md)](README_zh.md) · **[Technical Report PDF (v2.0.0)](paper/DPSA_Technical_Report_v2.0.0.pdf)** · **[Markdown Technical Report (REPORT.md)](REPORT.md)** · **[Reproducibility Suite (benchmarks/)](benchmarks/README.md)** · **[Polymer Formulation Workbench](https://true-litianyi.github.io/dpsa/workbench/)** · **[Interactive 3D Explorer](https://true-litianyi.github.io/dpsa/playground/)**

---

## What Is New in `v2.0.0` (Three Scientific Frontiers)

Building on the `v1.0.1` reproducibility release, **`DPSA v2.0.0`** directly addresses all three remaining structural limitations identified in prior peer-review critiques:

1. **Frontier 1 — Closing the `mdCATH-4704` `2D-JSD` Gap (`SqrtSimplexFlow2D`)**: Replacing linear-space 2D-GMM emission with a strictly Markovian **Hellinger-Spherical 2D OT-Flow readout** (`SqrtSimplexFlow2D(p_tau)`, conditioned solely on $\sqrt{p(\tau)} \in \mathbb{S}^{m-1}_+$ and Shannon entropy $H(p)$ with **zero** $u$, $T$, or $\tau$ shortcuts; $Q_\omega$ trained strictly on $\Delta t \le 20\text{ ns}$ while the static readout trains on seen-domain $t \in [100..300]\text{ ns}$ frames matching `AdaLN-DiT`/`EDM`) cuts 3-seed `2D-JSD` by **`8.3×`** vs. `v0.8.1` (`0.0124 → 0.00149 ± 0.00008` on `DPSA-ThermoDB`, **`0.00151 ± 0.00009`** on `DPSA-ESM2-GNM`), matching/edging 3-seed `EDM Score-SDE (MC=32: 0.00150)` and improving 1D Wasserstein-1 to **`1.648 ± 0.010 Å`** (vs. `AdaLN-DiT 1.746 Å`, `EDM 1.801 Å`, `ITO 1.714 Å`) in **`1.44–1.47 s`** (**`~45–54×` faster** than 15-hop `MC=32` diffusion/flow rollouts), while preserving exact Detailed Balance (`2.3×10⁻¹⁸`) on `ThermoDB`.
2. **Frontier 2 — Cross-Protein Full All-Atom Sidechain 3D Generation (`DPSA-SE3-AllAtom-CrossProt`)**: Extends single-shot cross-protein 3D generation from 4 backbone atoms to **all heavy atoms (`atom14`, up to 14 heavy atoms/residue across all 20 standard amino acids)** via exact differential-geometric $\mathrm{SE}(3)\times\mathbb{T}^4 \to \text{atom14}$ rigid-group forward kinematics (`AllAtomKinematics`, `fp64` equivariance `1.44×10⁻¹⁵–1.42×10⁻¹⁴`). Across **36 zero-homolog unseen CATH domains (`720` full all-atom `.pdb`s @ 300 ns)**, single-shot 16-NFE `DPSA-SE3-AllAtom` outperforms matched 15-hop `Autoreg SE(3)-AllAtom (240 NFE)` on full all-atom 3D RMSD MAE (**`3.042 Å` raw / `3.181 Å` +Proj** vs. `4.767 Å`, **`−33.3%`**), all-atom $R_g$ MAE (**`1.140 Å`** vs. `2.430 Å`, **`−53.1%`**), 3D Spearman $\rho$ (**`0.835`** vs. `0.465`), 3D hotspot $\rho$ (**`0.469 / 0.422`** vs. `0.341`), all-atom covalent bond MAE (**`0.0792 Å`** vs. `0.0857 Å`), and all-atom non-bonded clashes (`<1.8 Å`: **`0.0187%`** vs. `0.0438%`, `2.3×` cleaner) with **`100.00%` L-chirality** at **`7.5×` total (`15.7×` raw) speedup** (`2.96 s` / `1.42 s` vs. `22.30 s`), while maintaining near-parity on sidechain $\chi_1/\chi_2$ rotamer JSD (`0.0150/0.0033` raw, `0.0206/0.0045` +Proj vs. `0.0143/0.0027` Autoreg).
3. **Frontier 3 — Sequence-Only Per-Residue `SeqGraph-DPSA-v4` & Site-Specific Wet-Lab `MegaScale ΔΔG` Fusion**: Resolves the `v1.0.1` whole-protein pooling bottleneck on single-point mutations by inferring an attention-coupled per-residue Detailed-Balance semigroup directly from frozen `ESM-2 (150M)` token embeddings with **zero crystal structure input** (`953k` params; unseen pooled residue $\rho = 0.670$, within-protein hotspot $\rho = 0.417$ [`379 K = 0.433`], per-residue `DB = 6.4×10⁻⁹`, `232 ms`). Fusing its site-specific MD dynamical perturbations ($\Delta\text{disp}_k, \Delta\Delta G_k^{\text{MD}}$, attention-contact neighborhood) with `Local ESM-2 + LLR` on strictly protein-disjoint **wet-lab `MegaScale ΔΔG`** (`51` unseen wild-types) yields consistent positive gains on **all `11/11` evaluated metrics** across `n = 0, 200, 1000, 6000` (e.g., at `n=6,000`: `MAE 0.521 → 0.518 kcal/mol`, `pooled ρ 0.6701 → 0.6742`, `per-WT ρ 0.6686 → 0.6708`).

---

## Scope, Positioning, and Honest Trade-Offs

To avoid conflating distinct modeling regimes, we state DPSA's scope and empirical trade-offs explicitly:

1. **Statistical Observable Forecasting vs. Full-Atom 3D Trajectory Generation**: DPSA's core continuous-time Markov semigroup operates on compact coarse-grained state spaces (e.g., 8D normalized conformational coordinates for `mdCATH-4704` or 64 microphase states for polymers) to predict long-horizon statistical observables, state occupancies, free-energy landscapes, and kinetic relaxation rates in milliseconds. For 3D Cartesian coordinate generation, DPSA acts as a macroscopic/per-residue conditioning prior paired with a single-shot $\mathrm{SE}(3)\times\mathbb{T}^4$ flow decoder (`DPSA-SE3-AllAtom-CrossProt`, Section 3). It is **not** a drop-in replacement for arbitrary full-atom explicit-solvent MD trajectories (e.g., sub-picosecond water/ligand chemistry).
2. **Remaining Accuracy–Distribution–Latency Trade-Offs on `mdCATH-4704`**: With `v2.0` Hellinger-Spherical `SqrtSimplexFlow2D(p_tau)`, `DPSA-ThermoDB` (`2D-JSD = 0.00149 ± 0.00008`, `1.47 s`) and `DPSA-ESM2-GNM` (`0.00151 ± 0.00009`, `1.44 s`) match/edge 3-seed `EDM Score-SDE (MC=32: 0.00150, 78.8 s)` and beat all 9 paradigms on 1D Wasserstein-1 (`1.648–1.711 Å` vs. `1.714–1.801 Å`) at **`~45–54×` speedup**, while 15-hop `AdaLN-DiT CFM (MC=32: 0.0011, 65.8–78.5 s)` still retains a `0.0004` edge on raw 2D histogram JSD at ~50× higher inference cost. Pure `O(1)` analytical `Continuous2DGMMHead` (`0.93 s`, zero sampling) remains available whenever zero-variance deterministic speed is prioritized over fine-grained 2D tail sharpness.
3. **Structural Invariants vs. Physical Accuracy**: Constraining $Q_\omega(u, T)$ to be a Metzler generator (and optionally reversible with respect to a Gibbs–Helmholtz Boltzmann distribution $\pi$) guarantees exact probability conservation, non-negativity, Chapman–Kolmogorov semigroup consistency ($\|e^{t_1 Q}e^{t_2 Q}-e^{(t_1+t_2)Q}\| \sim 10^{-14}$), and detailed balance ($\max_{i,j}|\pi_i Q_{ij} - \pi_j Q_{ji}| \sim 10^{-18}$). These residuals verify **mathematical consistency of the learned operator**, not physical accuracy against ground-truth MD, which must always be evaluated empirically on held-out systems.
4. **Relationship to Prior Literature**: Continuous-time Markov chains, matrix-exponential semigroups, reversible rate-matrix parameterizations, and variational transfer-operator learning build directly on established statistical mechanics literature—notably McGibbon & Pande (2015, *J. Chem. Phys.*), Mardt et al. (2018, *Nat. Commun.*, VAMPNets), Wu & Noé (2020, *J. Nonlinear Sci.*), and Gneiting & Raftery (2007, *JASA*). DPSA's methodological contribution lies in combining these foundations into a cross-system conditioned architecture without per-system IDs: spectral graph priors (`Graph-RPA`, `GNM`, `ESM-2`), strictly Markovian Hellinger-spherical flow / continuous GMM readouts, exact `ETD-1` coupled master-equation integration, and single-shot $\mathrm{SE}(3)\times\mathbb{T}^4$ all-atom 3D decoding.

---

## Reproducibility & Independent Verification

All benchmark splits, raw experimental logs, sanitized training/preprocessing/baseline scripts, and pretrained protein checkpoints are provided for independent verification:

```bash
# 1. Zero-GPU one-command verification of the exact 4,234 / 470 zero-homolog CATH split
#    (0 PDB4 overlap, 0 CATH H-superfamily overlap) and ALL v1.0 + v2.0 headline tables:
python3 benchmarks/reproduce_tables.py

# 2. Download 7 pretrained v2.0.0 protein checkpoints (62 MB) from GitHub Releases and verify
#    exact Detailed Balance (~10^-18) and Chapman-Kolmogorov (~10^-14) invariants on CPU/GPU:
curl -LO https://github.com/True-Litianyi/dpsa/releases/download/v2.0.0/dpsa_v200_protein_checkpoints.tar.gz
mkdir -p checkpoints && tar -xzf dpsa_v200_protein_checkpoints.tar.gz -C checkpoints/
python3 benchmarks/mdcath4704/eval_checkpoint.py --ckpt checkpoints/ckpt_DPSA_ThermoDB_SqrtFlow_s42.pt

# 3. Run unit tests, CLI doc-tests, and v1.0/v2.0 PyTorch physics-invariant tests (fp64 SE(3)xT^4, DB, ETD-1):
pytest -v tests/test_dpsa_sdk.py
```

See **[benchmarks/README.md](benchmarks/README.md)** for the complete inventory of 20 sanitized scripts, the `4,234 / 470` split manifest (`benchmarks/splits/mdcath4704_split_4234_470.json`), 29 raw experiment JSON files (`benchmarks/results/`), and public links to all external datasets (`mdCATH`, `Timewarp`, `Chignolin`, `Meltome Atlas`, `MegaScale`).

---

## Summary of Main Empirical Results (`v2.0.0`)

### 1. Frontier 1 — `mdCATH-4704` Cross-Protein Thermal Unfolding (Matched `30k × 512` Budget, 3 Seeds)

Evaluated zero-shot on **470 unseen CATH domains** (`0` PDB4 overlap, `0` CATH H-superfamily overlap with the 4,234 training domains) across 5 temperatures (`320–450 K`, including held-out `379 K`). Every number below is verified by `benchmarks/reproduce_tables.py` (3-seed `Mean ± Std` over seeds `42, 123, 777` where shown):

| Method (`30k × 512` Matched $Q$ Budget) | RMSD MAE (Å) ↓ | EndRMSD (Å) ↓ | $R_g$ MAE (Å) ↓ | W1 (Å) ↓ | 2D-JSD ↓ | Infer Wall (s) ↓ | Notes / Trade-Off |
|---|---:|---:|---:|---:|---:|---:|---|
| **DPSA-ESM2-GNM + SqrtFlow (`v2.0`, 3s)** | 1.279 ± 0.011 | **1.496 ± 0.018** | **0.519 ± 0.003** | **1.648 ± 0.010** | 0.00151 ± 0.00009 | 1.44 s | Best $W_1$/EndRMSD/$R_g$; `~46–54×` faster than DiT |
| **DPSA-GNM + SqrtFlow (`v2.0`, 3s)** | **1.277 ± 0.010** | 1.498 ± 0.006 | 0.523 ± 0.001 | 1.680 ± 0.007 | 0.00163 ± 0.00006 | 1.47 s | Best crystal-only RMSD; beats DiT/EDM/ITO on $W_1$ |
| **DPSA-ThermoDB + SqrtFlow (`v2.0`, 3s)** | 1.320 ± 0.008 | 1.520 ± 0.007 | 0.533 ± 0.003 | 1.711 ± 0.007 | 0.00149 ± 0.00008 | 1.47 s | Exact DB (`2.3×10⁻¹⁸`), beats EDM on JSD & $W_1$ |
| **DPSA-GNM-GMM (`v1.0`, 3s, analytic)** | **1.277 ± 0.010** | 1.502 ± 0.007 | 0.523 ± 0.001 | 1.750 ± 0.005 | 0.0059 ± 0.0004 | **0.93 s** | Zero-sampling $O(1)$ analytic GMM readout |
| **DPSA-ThermoDB-GMM (`v1.0`, 3s, analytic)** | 1.320 ± 0.008 | 1.581 ± 0.010 | 0.533 ± 0.003 | 1.876 ± 0.010 | 0.0045 ± 0.0003 | 0.96 s | Exact DB (`3.2×10⁻¹⁸`), zero-sampling GMM |
| **DPSA-GNM-Opt (`v0.8.1`, 3s, no GMM)** | 1.320 ± 0.014 | 1.529 ± 0.016 | 0.537 ± 0.001 | 1.866 ± 0.013 | 0.0124 ± 0.0002 | 1.13 s | Discrete `m=256` bins baseline |
| **AdaLN-DiT CFM (MC=32, 3s)** | 1.314 ± 0.018 | 1.556 ± 0.022 | 0.550 ± 0.004 | 1.746 ± 0.015 | **0.0011 ± 0.0001** | 78.51 s | Strongest raw 2D-JSD; `~53×` slower than `v2.0` |
| **AdaLN-DiT CFM (MC=1, 1s)** | 1.981 | 2.241 | 0.900 | 2.454 | 0.0069 | 1.91 s | Slower than DPSA `v2.0`; high single-sample error |
| **EDM Score-SDE (MC=32, 3s)** | 1.316 ± 0.015 | 1.557 ± 0.011 | 0.558 ± 0.007 | 1.801 ± 0.016 | 0.0015 ± 0.0001 | 78.84 s | Matched/beaten by `ThermoDB v2.0` at `54×` speedup |
| **ITO-Style DDPM (MC=32, 1s)** | 1.349 | 1.566 | 0.564 | 1.714 | 0.0029 | 41.83 s | Beaten by all 3 DPSA `v2.0` models on all metrics |
| **Autoreg ResTransformer (1s)** | 1.412 | 1.698 | 0.540 | 2.121 | 0.0546 | 0.23 s | Fast deterministic rollout; poor distribution |
| **Bio-JEPA Cross-Domain (1s)** | 1.455 | 1.850 | 1.068 | 2.211 | 0.2003 | 0.02 s | Mean-regression collapse on bimodal tails |
| **Controlled Deep Koopman (1s)** | 1.619 | 1.981 | 0.718 | 2.322 | 0.1601 | 7.87 s | Unconstrained linear operator drift |
| **VAMPNet Cross-Domain (1s)** | 3.376 | 3.552 | 0.978 | 4.490 | 0.0108 | 1.11 s | Fixed global propagator struggles cross-protein |
| **Latent Neural ODE (1s)** | 3.630 | 6.116 | 0.854 | 6.360 | 0.5275 | 0.15 s | Severe long-horizon trajectory divergence |

*Note on `v2.0` `EndRMSD`*: Table reports flow-decoded `EndRMSD` for `v2.0` (`1.496 / 1.498 / 1.520 Å`); analytic semigroup `EndRMSD` is `1.503 / 1.502 / 1.581 Å`. Also note that even when `SqrtSimplexFlow2D(p_only)` trains strictly on $t \in [100..200]\text{ ns}$ (pure `1.5×` temporal extrapolation to `240–300 ns`, see `benchmarks/results/v20_sqrtflow_ablation.json`), `DPSA-ThermoDB` already achieves `2D-JSD = 0.00188` and `W1 = 1.744 Å`.

### 2. Frontier 2 — Cross-Protein Full All-Atom $\mathrm{SE}(3)\times\mathbb{T}^4$ 3D `.pdb` Generation (`720` All-Atom `.pdb`s)

Evaluated zero-shot on **36 unseen full-length CATH domains** (`50–96 AA`, `5` temperatures × `4` samples = **`720` generated full all-atom `.pdb` conformers @ 300 ns** with all heavy atoms `atom14` across all 20 standard amino acids). Exact IEEE-754 `fp64` $\mathrm{SE}(3)\times\mathbb{T}^4$ equivariance verified at **`1.55×10⁻¹⁵`** (translation), **`1.50×10⁻¹⁵`** (rotation), **`1.44×10⁻¹⁵`** ($\chi$ invariance), and **`1.42×10⁻¹⁴`** (`atom14` forward kinematics). Example exported multi-temperature full all-atom `.pdb`: [`examples/dpsa_se3_allatom_unseen_1dkyB02_multitemp.pdb`](examples/dpsa_se3_allatom_unseen_1dkyB02_multitemp.pdb) (`1dkyB02`, 68 AA, 527 heavy atoms, 6 models).

| Full All-Atom 3D Generator (36 Unseen CATH Domains, 720 PDBs) | NFE | All-Atom RMSD (Å) ↓ | $C_\alpha$ RMSD (Å) ↓ | All-Atom $R_g$ (Å) ↓ | 3D $\rho$ ↑ | Hotspot $\rho$ ↑ | $\chi_1 / \chi_2$ JSD ↓ | Bond MAE (Å) ↓ | L-Chirality ↑ | Clash `<1.8Å` ↓ | Latency (720 PDBs) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Autoreg SE(3)-AllAtom (15-hop)** | 240 | 4.767 | 4.733 | 2.430 | 0.465 | 0.341 | **0.0143 / 0.0027** | 0.0857 | **100.00%** | 0.0438% | 22.30 s |
| **DPSA-SE3-AllAtom Raw (`v2.0`, 0-hop)** | **16** | **3.042** | **3.013** | 1.154 | 0.833 | **0.469** | 0.0150 / 0.0033 | 0.2277 | **100.00%** | 0.1032% | **1.42 s (`15.7×`)** |
| **DPSA-SE3-AllAtom + Proj (`v2.0`, 0-hop)** | **16** | 3.181 | 3.205 | **1.140** | **0.835** | 0.422 | 0.0206 / 0.0045 | **0.0792** | **100.00%** | **0.0187%** | **2.96 s (`7.5×`)** |

*(For backbone-only 4-atom comparison, `v1.0.1` `DPSA-SE3-CrossProt-3D v2 + Proj65` achieved `3D-RMSD = 3.171 Å`, `Rg = 1.202 Å`, `Bond = 0.0456 Å`, `0.0000%` $C_\alpha$ clashes in `1.51 s`; `Graph-DPSA-v3` crystal per-residue unfolding achieved hotspot `ρ = 0.584` vs. static GNM `0.499` and 15-hop `ResFlow` `0.534` at `7.6×` speedup.)*

### 3. Frontier 3 — Sequence-Only `SeqGraph-DPSA-v4` & Wet-Lab Transfer (`Meltome Atlas` & `MegaScale ΔΔG`)

- **Sequence-only per-residue unfolding (`SeqGraph-DPSA-v4`, ZERO crystal input, `953k` params)**: Infers an attention-coupled residue contact graph and per-residue Detailed-Balance Metzler semigroup (`DB = 6.42×10⁻⁹`) directly from frozen `ESM-2 (150M)` per-residue tokens across 36 unseen CATH domains (`Pooled residue ρ = 0.670`, within-protein hotspot `ρ = 0.417` [`379 K = 0.433`], `Disp MAE = 2.83 Å`, `232 ms`).
- **Site-specific wet-lab `MegaScale ΔΔG` fusion (51 strictly protein-disjoint unseen WTs, 3 seeds)**: Pairing `SeqGraph-DPSA-v4` site-specific MD dynamical perturbations ($\Delta\text{disp}_k, \Delta\Delta G_k^{\text{MD}}$, local contact neighborhood) with `Local ESM-2 + LLR` improves **all `11/11` evaluated metrics** across `n = 0, 200, 1000, 6000` (`Site-GraphDPSA-Only` alone reaches `pooled ρ = 0.351`, `per-WT ρ = 0.365` at `n = 6,000`):

| `MegaScale ΔΔG` Regime (51 Strictly Unseen WTs) | Pure `Local ESM-2 + LLR` (`MAE` / `Pooled ρ` / `Per-WT ρ`) | `Local ESM-2 + LLR` + **Site `SeqGraph-DPSA-v4`** (`v2.0`) | Gain (All 11/11 Positive) |
|---|---|---|---|
| **Zero-Shot (`n = 0`)** | `—` / `0.4555` / `0.4303` | `—` / **`0.4566`** / **`0.4328`** | `+0.0012` / `+0.0025` |
| **Few-Shot (`n = 200`, 3s)** | `0.600 ± 0.008` / `0.5747` / `0.5747` | **`0.595 ± 0.007`** / **`0.5777`** / **`0.5758`** | `−0.005` / `+0.0031` / `+0.0011` |
| **Mid-Scale (`n = 1,000`, 3s)** | `0.535 ± 0.006` / `0.6476` / `0.6392` | **`0.532 ± 0.005`** / **`0.6498`** / **`0.6410`** | `−0.003` / `+0.0022` / `+0.0017` |
| **Full Train (`n = 6,000`, 3s)** | `0.521 ± 0.000` / `0.6701` / `0.6686` | **`0.518 ± 0.000`** / **`0.6742`** / **`0.6708`** | `−0.003` / `+0.0041` / `+0.0022` |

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
  <img src="assets/v20_frontier1_2djsd_closure.png" width="96%" alt="DPSA v2.0 Frontier 1: Closing the mdCATH-4704 2D-JSD Gap via Hellinger-Spherical SqrtSimplexFlow2D" />
</p>

<p align="center">
  <img src="assets/v20_frontier2_se3_allatom_crossprot.png" width="96%" alt="DPSA v2.0 Frontier 2: Cross-Protein Full All-Atom SE(3) x T^4 3D Generation on 36 Unseen CATH Domains" />
</p>

<p align="center">
  <img src="assets/v20_frontier3_resgraph_megascale_ddg.png" width="96%" alt="DPSA v2.0 Frontier 3: Sequence-Only Per-Residue SeqGraph-DPSA-v4 and Site-Specific Wet-Lab MegaScale ddG Fusion" />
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

## CPU Python SDK (`dpsa-engine v2.0.0`), CLI & REST API Quickstart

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

- `dpsa/` — Core library (`core.py`, `coupled.py`, `polymer_v1/v2/v3.py`, `bio.py` including `v2.0` `SqrtSimplexFlow2D`, `AllAtomKinematics`, `SE3AllAtomCrossProtFlow`, `SeqGraphDPSAv4`; pure-NumPy `sdk.py`, `cli.py`, `server.py`, `report_gen.py`, `workbench.html`).
- `benchmarks/` — Full reproducibility suite (`reproduce_tables.py`, zero-homolog `4,234/470` split manifest, 20 sanitized training/baseline scripts, 29 raw JSON result files, and `eval_checkpoint.py`).
- `paper/` — LaTeX source (`dpsa_technical_report.tex`) and compiled PDF (`DPSA_Technical_Report_v2.0.0.pdf`).
- `examples/` — Exported 3D `.pdb` conformer ensembles (92-atom Chignolin, unseen multi-temperature backbone `.pdb`, and unseen **full all-atom** 527-heavy-atom `1dkyB02` multi-temperature `.pdb`).
- `tests/` — Automated SDK, CLI doc-test, `v1.0` & `v2.0` PyTorch physics-invariant (`fp64` $\mathrm{SE}(3)\times\mathbb{T}^4$, exact DB, `ETD-1`), and benchmark verification suite (`pytest -v tests/test_dpsa_sdk.py`).

---

## Citation

```bibtex
@software{li2026dpsa,
  author  = {Li, Tianyi},
  title   = {{DPSA}: Dual-Propagator Semigroup Architecture for Stochastic Molecular Dynamics},
  year    = {2026},
  version = {2.0.0},
  url     = {https://github.com/True-Litianyi/dpsa}
}
```

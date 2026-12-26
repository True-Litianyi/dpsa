# DPSA: Dual-Propagator Semigroup Architecture for Stochastic Molecular Dynamics

**An operator-algebraic, collapse-free probabilistic dynamics engine (`v1.0.0`) — validated across BOTH 3D mesoscale polymer self-assembly (`PYGAMD`, up to 98,304 beads, exact ETD-1 conservation, calibrated cross-topology stress `ρ = +0.90`, CPU SDK `dpsa-engine v1.0.0` + Formulation Workbench) AND large-scale all-atom protein kinetics (`Timewarp 2AA/4AA`, 10-AA `Chignolin` + `0.0166 Å`-bond / `100%` L-chirality 92-heavy-atom `.pdb`, `mdCATH-4704` `4,704` full-length CATH domains with Continuous 2D-GMM, Exact Detailed Balance `DB = 3.2×10⁻¹⁸`, Per-Residue `Graph-DPSA-v3`, Zero-Shot `SE(3)`-Equivariant Cross-Protein 3D `.pdb` generation, `ESM-2` fusion, and real wet-lab `Meltome Atlas` & `MegaScale` benchmarks).**

> *At a 50/50 symmetry-breaking fork (polymer microphase orientation or protein $\beta$-hairpin folding $\leftrightarrow$ unfolding), **JEPA** collapses into the forbidden barrier, **Diffusion / Flow Matching** incurs $O(\tau)$ autoregressive drift & `41×–19,551×` MC=32 rollout latency, **Equilibrium Boltzmann Samplers (`BioEmu`)** lack a time axis $\tau$, kinetics, and thermal-shock control, and **DPSA** evolves the exact continuous-time probability semigroup $p(0)e^{\tau Q(u)}$ analytically in milliseconds — beating 8 mainstream SOTA paradigms across 470 zero-homolog unseen proteins at **strict matched `30k × 512` budget** (`RMSD = 1.277 Å`, `End = 1.501 Å`, `Rg = 0.518 Å`, `W1 = 1.728 Å < AdaLN-DiT 1.746 Å` at **`72×` speedup**!), while pairing with single-shot **strictly SE(3)-equivariant** (`1.1×10⁻¹⁶` in `fp64`) 3D flow decoders to generate zero-shot full-length multi-temperature `.pdb` ensembles `13.3×` faster than 15-hop autoregressive SE(3)-Flow.*

[中文文档 (README_zh.md)](README_zh.md) · **[Camera-Ready Technical Whitepaper PDF (v1.0.0)](paper/DPSA_Technical_Report_v1.0.0.pdf)** · **[Markdown Report (REPORT.md)](REPORT.md)** · **[Launch Polymer Formulation Workbench (Zero-Server)](https://true-litianyi.github.io/dpsa/workbench/)** · **[Launch Live `DPSA-v3.2` 3D Lab](https://true-litianyi.github.io/dpsa/playground/)**

---

## What's New in `v1.0.0` (All 5 Major Scientific & Engineering Pillars!)

1. **🏆 Pillar #2 + #3A (`Battle #8`) — Breaking the `m=256` Bin Ceiling + Exact Detailed-Balance Thermodynamics (`mdCATH-4704`, 470 Zero-Homolog Unseen Proteins, Exact Equal `30k × 512` Pair Budget, 3 Seeds `42/123/777`)**:
   - **Continuous 2D Gaussian-Mixture Simplex Head (`Continuous2DGMMHead`)**: Replaces finite-bin discretization with per-prototype full-covariance 2D Gaussians trained via exact GMM-NLL + Analytic Simplex CRPS. At **100% matched `30k × 512` budget**:
     - **`DPSA-GNM-GMM` (`3.17M`, `929 ms`)**: **`RMSD = 1.277 ± 0.010 Å`** (beats `AdaLN-DiT 1.314 ± 0.018` & `EDM 1.316 ± 0.015` at **equal budget!**), **`EndRMSD = 1.502 ± 0.007 Å` (`>4σ`)**, **`Rg = 0.523 ± 0.001 Å` (`>7σ`)**, **`R² = 0.811 ± 0.002`**, **`ρ_470 = 0.845 ± 0.002`** (vs `DiT 0.823`), **`W1 = 1.750 Å`**, **`2D-JSD = 0.0059`** (`71×` faster than `AdaLN-DiT 65.8 s`!).
     - **`DPSA-ESM2-GNM-GMM` (`3.18M`, `916 ms`)**: Fuses `80D` GNM + `64D` `ESM-2 (150M)` PCA to set **ALL-TIME WORLD RECORDS** on **`W1 = 1.728 ± 0.012 Å`** (**beats `AdaLN-DiT 1.746 Å` & `EDM 1.801 Å`!**), **`Rg = 0.518 ± 0.003 Å` (`>10σ`)**, **`EndRMSD = 1.501 ± 0.021 Å`**, **`Seen-379K = 0.771 Å`** (beats `DiT 0.895 Å`), **`ρ_470 = 0.846 ± 0.003`**, and **`RMSD = 1.278 ± 0.011 Å`** at **`71.8×` speedup**!
   - **Explicit Detailed-Balance Semigroup (`DPSAThermoDBModel`, `2.93M`)**: Parameterizes $Q_{ij}(T)=S_{ij}(T)\exp(\frac{f_i(T)-f_j(T)}{2})$ with strictly symmetric $S_{ij}=S_{ji}\ge 0$ and Gibbs–Helmholtz $f_i(T)$: guarantees **Detailed Balance residual `3.18 × 10⁻¹⁸`** (15 orders tighter than unconstrained `6.2 × 10⁻³`), **Equilibrium Entropy Production $\dot{S}_{\text{eq}} = 5.32 \times 10^{-33}$**, **100% real eigenvalues (`max |Im(λ)| = 0.000`)**, **`2D-JSD = 0.0045` (`0.0039` with `ESM-2`)**, and direct physical $\Delta G_{379}$ readout correlating at **`ρ = 0.697`** with real unseen `379 K` MD unfolding RMSD! Adding controlled antisymmetric curl (`+Curl`: `1.2811 Å`, `JSD = 0.0044`) causally proves irreversible coarse-grained unfolding flux drives the kinetic gain.
2. **🧬 Pillar #4 (`Battle #9`) — `ESM-2 (150M)` Multimodal Fusion & Real Experimental Wet-Lab Benchmarks (`Meltome Atlas` & `MegaScale`)**:
   - **Sequence-Only Bridge (`SeqOnly-ESM2-ThermoDB`, ZERO crystal structure input!)**: Enables direct zero-shot thermodynamic readout from amino-acid sequence alone (`DB = 3.5×10⁻¹⁸`, `2D-JSD = 0.0030`, `R² = 0.651` on `mdCATH-4704`), achieving **positive pure zero-shot (`n = 0` wet-lab labels!) MD-to-wetlab transfer across ALL 4 real experimental assays**: `Meltome Atlas T_m` (`ρ = +0.115`), `MegaScale ΔG_ML` (`ρ = +0.128`), and `MegaScale ΔΔG_ML` (`pooled ρ = +0.143`, **`mean per-WT ρ = +0.190` across `51` completely unseen wild-type proteins**).
   - **Real Wet-Lab Scaling**: On **Meltome Atlas** (`12,000` train / `2,024` cluster-split test in true °C), `DPSA-Thermo + ESM-2` edges out pure `ESM-2` in the ultra-few-shot regime (`n=50`: `ρ = 0.422 ± 0.009` vs `0.414 ± 0.033`, **`3.5×` lower seed std**; `n=150`: `0.482` vs `0.470`) and reaches **`MAE = 5.53 °C, Pearson r = 0.821`**. On **MegaScale absolute `dG_ML`** (strict protein-disjoint unseen domains), compact `DPSA-ThermoOnly` beats overfitted `1280D ESM-2` (`MAE = 1.168 vs 1.269 kcal/mol`, `ρ = 0.132 vs 0.077` — even zero-shot `n=0` `ρ = 0.128` beats 6k-label pure `ESM-2`!), while candidly showing `1280D ESM-2 Δ` leads supervised single-point mutation `ddG_ML` (`ρ = 0.592` vs `0.560` / `0.377`).
3. **👑 Pillar #1B + #3B (`Battle #10`) — Per-Residue `Graph-DPSA-v3` (`16^L ~ 10^90` States) & Zero-Shot `DPSA-SE3-CrossProt-3D` Full-Length `.pdb` Generator**:
   - **`Graph-DPSA-v3` (`282k`, `m_loc=16`, exact ETD-1)**: On `36` completely unseen full-length CATH domains (`50–96 AA`, `180` conditions), achieves **`within-protein unfolding hotspot ρ = 0.584`** (beating static crystal GNM `0.500` by `+0.085` and 15-hop autoregressive `ResFlow MC=16` `0.534` by `+0.051` at **`7.6×` speedup**, `43.1 ms` vs `327.6 ms`)!
   - **`DPSA-SE3-CrossProt-3D` (Single-Shot 16-Step Strictly SE(3)-Equivariant Residue-Frame OT-Flow, ZERO Autoregressive Hops!)**: Verified exact IEEE-754 **`fp64` SE(3) equivariance `1.11 × 10⁻¹⁶` (trans) / `6.94 × 10⁻¹⁷` (rot)**; evaluated zero-shot across **ALL `36` unseen full-length CATH domains (`720` generated `.pdb`s @ `300 ns`)**, **SWEEPS EVERY SINGLE METRIC OVER MATCHED 15-HOP AUTOREG `SE(3)-Flow`**: **`3D RMSD 3.31 vs 4.10 Å` (`-0.79 Å`!)**, **`3D Rg 1.52 vs 1.84 Å`**, **`3D Melting ρ 0.690 vs 0.600`**, **`3D Hotspot ρ 0.441 vs 0.341`**, **`Backbone Bond 0.051 vs 0.058 Å`**, **`Clash 0.0004%`**, while running **`13.3×` faster** (`0.94 s` vs `12.45 s`; exported multi-temp `.pdb` in [examples/dpsa_se3_unseen_1b35D00_multitemp.pdb](examples/dpsa_se3_unseen_1b35D00_multitemp.pdb))!
4. **🔬 Pillar #1A — 92-Heavy-Atom All-Atom Chignolin Stereochemical Projection Upgrade (`SC-Proj`)**:
   - Crushes **97-Bond MAE `9.0×`** (`0.149 Å → 0.0166 Å`, **tighter than real CHARMM22* MD thermal spread `0.0275 Å`!**), **134 1–3 Angle MAE `9.8×`** (`0.148 Å → 0.0151 Å`), **Non-Bonded Clashes `15×`** (`0.0051% → 0.0003%` = `0.013`/conformer), and achieves **`100.00%` biological L-amino-acid chirality** (`71,280 / 71,280` Cα centers!) in **`2.93 s`** for `7,920` full 92-atom `.pdb`s (**`18.4×` faster** than 20-hop `DiT-92`; exported in [examples/chignolin_3d_allatom_pdb/](examples/chignolin_3d_allatom_pdb/)).
5. **🧪 Pillar #5 — Exact `ETD-1` Polymer Semigroup + Calibrated Cross-Topology Stress (`ρ: -0.20 → +0.90`!) + SDK `v1.0.0`**:
   - **`DPSAPolymerV3(integrator="etd1")`**: Replaces heuristic `0.95*tanh` damping with exact Exponential Time Differencing (`exp(-dt*e_i)`, `2.38 × 10⁻⁷` fp32 mass error even at `dt = 5.0`!) — strictly beating damped Euler at every coarse step (`dt=1.0: 0.0548 vs 0.0593`).
   - **`CalibratedStressHead`** (trained strictly on training MD, ZERO peeking at the 5 real `PYGAMD` co-design runs!): Crushes cross-topology chain-stretch stress MAE **`3.3×` (`0.0301 → 0.0091`)** and flips ranking from **`ρ = -0.200 → +0.900`** on the 5 real `PYGAMD` co-design candidates (**OOD suites: `MAE 0.0326 → 0.0112`, `ρ = 0.204 → 0.958`!**).
   - **Full Whitepaper & SDK (`dpsa-engine v1.0.0`)**: Exports all new `v1.0.0` classes (`DPSAThermoDBModel`, `Continuous2DGMMHead`, `GraphDPSAv3Residue`, `SE3CrossProtFrameFlow`, `CalibratedStressHead`), verified by `9/9` unit + PyTorch physics-invariant tests + **[paper/DPSA_Technical_Report_v1.0.0.pdf](paper/DPSA_Technical_Report_v1.0.0.pdf)**.

---

## Headline Results Gallery (`v1.0.0`)

### 0A. Battle #8 (`v1.0.0`): Continuous 2D-GMM & Exact Detailed-Balance Thermodynamics (`mdCATH-4704`, Equal-Budget `#1`!)

<p align="center">
  <img src="assets/battle8_v10_thermodb_gmm_mdcath4704.png" width="96%" alt="Battle #8 (v1.0.0): Continuous 2D-GMM Simplex Head and Exact Detailed-Balance Thermodynamics on mdCATH-4704" />
</p>

### 0B. Battle #9 (`v1.0.0`): `ESM-2 (150M)` Multimodal Fusion & Real Experimental Wet-Lab Transfer (`Meltome Atlas` & `MegaScale`)

<p align="center">
  <img src="assets/battle9_v10_esm2_wetlab_meltome_megascale.png" width="96%" alt="Battle #9 (v1.0.0): ESM-2 Multimodal Fusion and Real Wet-Lab Meltome Atlas & MegaScale Transfer" />
</p>

### 0C. Battle #10 (`v1.0.0`): Per-Residue `Graph-DPSA-v3`, Zero-Shot `SE(3)` Cross-Protein 3D `.pdb`, 92-Atom Stereochemistry & Polymer `ETD-1`/Stress

<p align="center">
  <img src="assets/battle10_v10_graph_dpsa_se3_crossprot_3d.png" width="96%" alt="Battle #10 (v1.0.0): Per-Residue Graph-DPSA-v3, Zero-Shot SE(3) Cross-Protein 3D PDB, 92-Atom Stereochemistry and Polymer ETD-1/Stress" />
</p>

### 1. Battle #7: `mdCATH-4704` Grand Cross-Protein 9-Paradigm SOTA Benchmark (`4,704` Domains — ZERO Domain ID!)

<p align="center">
  <img src="assets/battle7_mdcath4704_grand_sota.png" width="96%" alt="Battle #7: mdCATH-4704 Grand Cross-Protein 9-Paradigm SOTA Benchmark" />
</p>

### 2. Battles #5–#6: `mdCATH-29`, `DPSA-Bio-3D-AllAtom` (92 Heavy Atoms), `mdCATH-6` & `DPSA-Bio-3D` (40 Backbone Atoms)

<p align="center">
  <img src="assets/battle6a_mdcath29_crossdomain.png" width="96%" alt="Battle #6A: mdCATH-29 Cross-Protein Zero-Shot Thermal Melting" />
</p>

<p align="center">
  <img src="assets/battle6b_chignolin_allatom_92.png" width="96%" alt="Battle #6B: DPSA-Bio-3D-AllAtom Single-Shot 92-Heavy-Atom PDB Generation" />
</p>

<p align="center">
  <img src="assets/battle5a_mdcath_thermal_melting.png" width="96%" alt="Battle #5A: mdCATH Multi-Temperature Full-Domain Thermal Melting" />
</p>

<p align="center">
  <img src="assets/battle5b_chignolin_3d_pdb.png" width="96%" alt="Battle #5B: DPSA-Bio-3D Single-Shot 3D Backbone PDB Generation" />
</p>

### 3. Battles #2–#4: All-Atom Protein Folding Ladder (`2AA` → `4AA-large` → Real 10-AA `Chignolin CLN025`)

<p align="center">
  <img src="assets/battle4_chignolin_10aa_folding.png" width="96%" alt="Battle #4: Chignolin CLN025 40 ns Folding" />
</p>

<p align="center">
  <img src="assets/battle3_4aa_tica_sota.png" width="96%" alt="Battle #3: Timewarp 4AA Tetrapeptide 2D TICA & Horizon Scaling" />
</p>

<p align="center">
  <img src="assets/battle2_ai4bio_timewarp.png" width="96%" alt="Battle #2: Timewarp 2AA Unseen Peptide Free Energy Surfaces" />
</p>

<p align="center">
  <img src="assets/battle2_sota_3seed_pareto.png" width="96%" alt="Battle #2: 3-Seed Mainstream SOTA Benchmark on Timewarp 2AA" />
</p>

### 4. Strategic Wedge I: 3D Polymer 11-OOD, `DPSA-Hybrid` 3D/SAXS, Multi-Objective PYGAMD Co-Design & Spectral Cone

<p align="center">
  <img src="assets/battle1_master_ablation.png" width="96%" alt="Battle #1 Master Ablation and Accuracy-Speed Pareto Frontier" />
</p>

<p align="center">
  <img src="assets/battle1_hybrid_v3rpa_3d_saxs.png" width="96%" alt="DPSA-Hybrid-v3RPA 3D Neural Microstructures and Radial SAXS" />
</p>

<p align="center">
  <img src="assets/wedge1_closed_loop_inverse_design.png" width="96%" alt="Closed-Loop Differentiable Inverse Design Verified in Real 3D PYGAMD MD" />
</p>

<p align="center">
  <img src="assets/wedge1_multiobj_codesign_pareto.png" width="96%" alt="10-Architecture Multi-Objective Polymer Co-Design Verified in Real 3D PYGAMD MD" />
</p>

<p align="center">
  <img src="assets/battle1_dmitriev_dynkin_cone.png" width="96%" alt="Dmitriev-Dynkin Spectral Cone Saturation (48/48 Verified)" />
</p>

---

## Core Operator Axiom

$$\frac{p_\tau(y \mid x, u)}{\bar{\pi}(y)} \;=\; \phi_\theta(x)^\top \, \exp\!\big(\tau \, \mathbf{Q}_\omega(u)\big) \, \psi_\eta(y), \qquad \phi_\theta(x) \in \Delta^{m-1},\quad Q_{ij} \ge 0\;(i \ne j),\quad \sum_j Q_{ij} = 0$$

With exact detailed-balance thermodynamic factorization in `v1.0.0` (`DPSAThermoDBModel`):
$$Q_{ij}(u, T) \;=\; S_{ij}(u, T)\,\exp\!\left(\frac{f_i(u, T) - f_j(u, T)}{2}\right), \qquad S_{ij} = S_{ji} \ge 0, \qquad \pi_i(u, T) = \operatorname{softmax}_i(-f(u, T))$$

See **[REPORT.md](REPORT.md)** and **[paper/DPSA_Technical_Report_v1.0.0.pdf](paper/DPSA_Technical_Report_v1.0.0.pdf)** for full mathematical derivations, complete benchmark tables across all 10 battles, and honest scope boundaries.

---

## CPU Python SDK (`dpsa-engine v1.0.0`), CLI & REST API Quickstart

```bash
# 1. Zero-GPU pure-NumPy install (bundles real H100 int8 DPSA-v3.1 weights!)
pip install -e .

# 2. Analyze any covalent polymer graph (Graph-RPA N_eff, Rouse g, Fiedler λ2)
dpsa-sim analyze --topology ring --n-a 6 --n-b 6

# 3. Solve a 3-stage thermal annealing recipe on laptop CPU in ~250 ms!
dpsa-sim inverse --topology ring --target 0.22,0.08,0.18

# 4. Run 10-architecture multi-objective co-design, batch CSV screening, or HTML spec report
dpsa-sim codesign --target 0.26,0.09,0.26 --stress-weight 0.35
dpsa-sim batch formulations.csv --out results.csv
dpsa-sim report --topology ring --target 0.22,0.08,0.18 --out spec_report.html

# 5. Launch the local Polymer Formulation Engineering Workbench & JSON REST API
dpsa-sim serve --port 8080   # opens http://localhost:8080/

# 6. Inspect exported 3D .pdb files (92-atom Chignolin SC-Proj + unseen full-length cross-protein SE(3) .pdb!)
ls examples/chignolin_3d_allatom_pdb/
ls examples/dpsa_se3_unseen_1b35D00_multitemp.pdb

# 7. Core Python library modules (v1.0.0)
#   dpsa/sdk.py          — Pure-NumPy CPU PolymerWorldModel, Graph-RPA, ODT, Inverse, Co-Design & Batch CSV SDK
#   dpsa/report_gen.py   — Zero-dependency printable HTML/SVG Engineering Spec Report generator
#   dpsa/workbench.html  — Dual-mode Polymer Formulation Engineering Workbench UI (served at / & /workbench/)
#   dpsa/cli.py & server — `dpsa-sim` CLI + zero-dependency REST API (/v1/analyze, /v1/simulate, /v1/inverse, /v1/codesign, /v1/batch, /v1/report)
#   dpsa/core.py         — Base continuous-time Metzler semigroup (DPSA)
#   dpsa/coupled.py      — Coupled-Simplex 1D/3D master equation (4.3B macrostates)
#   dpsa/polymer_v2.py   — Rouse-Laplacian spectral GNN + matrix-free O(G^3 m r) semigroup
#   dpsa/polymer_v3.py   — Colored-Laplacian Graph-RPA + exact ETD-1 integrator + CalibratedStressHead + SingleShot3DFlowDecoder
#   dpsa/bio.py          — DPSABio, Graph-DPSA-v2/v3, DPSAGNMCRPSModel, Continuous2DGMMHead, DPSAThermoDBModel (Exact DB),
#                          SingleShotAllAtom3DFlowDecoder, SE3CrossProtFrameFlow (exact fp64 SE(3) equivariance 1.1e-16)
```

---

## Citation

```bibtex
@software{li2026dpsa,
  author  = {Li, Tianyi},
  title   = {{DPSA}: Dual-Propagator Semigroup Architecture for Stochastic Molecular Dynamics},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/True-Litianyi/dpsa}
}
```

# DPSA: Dual-Propagator Semigroup Architecture for Stochastic Molecular Dynamics

**An operator-algebraic, collapse-free probabilistic dynamics engine — validated across BOTH 3D mesoscale polymer self-assembly (`PYGAMD`, up to 98,304 beads, installable CPU SDK `dpsa-engine`) AND all-atom protein kinetics (`Timewarp 2AA/4AA`, 10-AA `Chignolin` folding + single-shot 3D `.pdb` generation, and 6 full-length `mdCATH` multi-temperature protein domains `53–87 AA` across `320–450 K`).**

> *At a 50/50 symmetry-breaking fork (polymer microphase orientation or protein $\beta$-hairpin folding $\leftrightarrow$ unfolding), **JEPA** collapses into the forbidden barrier, **Diffusion / Flow Matching** incurs $O(\tau)$ autoregressive drift & up to `10,000×+` rollout latency, **Equilibrium Boltzmann Samplers (`BioEmu`)** lack a time axis $\tau$, kinetics, and thermal-shock control, and **DPSA** evolves the exact continuous-time probability semigroup $p(0)e^{\tau Q(u)}$ analytically in milliseconds — then pairs with a single-shot 3D flow decoder (`DPSA-Hybrid` / `DPSA-Bio-3D`) whenever 3D volumes or `.pdb` coordinates are needed.*

[中文文档 (README_zh.md)](README_zh.md) · **[Camera-Ready Technical Whitepaper PDF (v0.6.0)](paper/DPSA_Technical_Report_v0.6.0.pdf)** · **[Markdown Report (REPORT.md)](REPORT.md)** · **[Launch Live `DPSA-v3.1` 3D Lab + Browser Inverse Designer](https://true-litianyi.github.io/dpsa/playground/)**

---

## What's New in `v0.6.0`: `mdCATH` Full-Domain Thermal Melting (`0.78 Å` @ Unseen `379 K`), `DPSA-Bio-3D` Exportable `.pdb` Generator (`18.2×` Faster), Installable CPU Python SDK, & Camera-Ready LaTeX PDF

1. **🔥 Battle #5A — `mdCATH` Multi-Temperature Full-Domain Proteins (`53–87 AA`, `916–1,357` Atoms, `320–450 K`, Zero-Shot Unseen `379 K` — *What Equilibrium-Only `BioEmu` Cannot Do!*)**:
   - Across **6 real full-length CATH domains** (`1a02F00`, `1a0aA00`, `1a15A00`, `1a1zA00`, `1a6sA00`, `1a7gE00`; `all-α`, `all-β`, `α/β`) trained strictly on `{320, 348, 413, 450} K` and lags $\tau \le 20\text{ ns}$ (`15× → 300 ns`), explicit Eyring–Arrhenius **`DPSA-Arrhenius (m=128)`** achieves the **overall #1 zero-shot unseen `379 K` unfolding RMSD MAE = `0.78 Å`** (`Q_nat = 0.0569`, `CK = 1.18e-14`) in **`58.3 ms`** — beating `4.0M AdaLN-DiT CFM (MC=32)` (`1.12 Å`, **`148×` slower** at `8.63 s`), `VAMPNet-Thermal` (`1.64 Å`, collapses to flat $T$!), `Bio-JEPA` (`1.82 Å`), and `4.0M ITO-DDPM (MC=32)` (`1.87 Å`, **`252×` slower** at `14.66 s`)!
   - Analytically composes **zero-shot non-equilibrium 3-stage thermal-shock cycles (`320 K → 450 K → 320 K`, `400 ns`)**, capturing domain-specific unfolding/refolding hysteresis (`α/β` vs fast `all-α` vs thermostable `all-β`) impossible for equilibrium-only `BioEmu`.
2. **🔥 Battle #5B — `DPSA-Bio-3D`: Single-Shot 16-Step 3D All-Atom Backbone `.pdb` Generator (10-AA `Chignolin` @ `40 ns`, ZERO Autoreg Hops!)**:
   - Generates **7,920 exportable 40-heavy-atom `.pdb` conformers (`N, Cα, C, O`)** ([examples/chignolin_3d_pdb/](examples/chignolin_3d_pdb/)) in **`424.2 ms`** vs `7,735.3 ms` for 20-hop `Autoreg DiT-3D CFM` (**`18.2×` faster** at 40 ns, `~182×` at 400 ns!), with sub-Å folded $\beta$-hairpin superposition (min RMSD **`0.32 Å`**), `3D→TICA ΔG = 0.61 kcal/mol`, **`0.0008%` steric clash (`2×` cleaner)**, and **`4.2×` smaller mean Cα-RMSD drift (`+0.13 Å` vs `-0.54 Å`)**!
3. **📦 First Strategic Wedge Productization — Installable CPU Python SDK (`dpsa-engine`), `dpsa-sim` CLI, JSON REST API & Camera-Ready LaTeX PDF**:
   - `pip install -e .` (zero GPU / zero PyTorch required — pure NumPy int8 `DPSA-v3.1` engine!) with CLI `dpsa-sim`, zero-dependency REST server (`dpsa-sim serve`), **`257 ms`** laptop CPU 3-stage inverse design (`5/5` `pytest` tests passing), plus camera-ready LaTeX whitepaper **[paper/DPSA_Technical_Report_v0.6.0.pdf](paper/DPSA_Technical_Report_v0.6.0.pdf)**.
4. **Full Prior Battles Included (`v0.5.0`)**: 10-AA `Chignolin` analytic folding (`1.2 ms` — **`11,500×–18,169×` faster** than 20-hop DiT/ITO, `0.32 kcal/mol`), `4AA-large` (`55×–70×` faster), `2AA` 3-seed SOTA (`0.23 kcal/mol`), 3-seed Polymer `DPSA-v3.1` (`2.74×` > `VAMPNet-3D`), and 10-topology multi-objective co-design verified in real 3D `PYGAMD` MD.

---

## Headline Results Gallery

### 1. Battle #5A: `mdCATH` Full-Domain Multi-Temperature Thermal Melting & Zero-Shot `379 K` Unfolding (`53–87 AA`)

<p align="center">
  <img src="assets/battle5a_mdcath_thermal_melting.png" width="96%" alt="Battle #5A: mdCATH Multi-Temperature Full-Domain Protein Thermal Melting & Zero-Shot 379 K Unfolding" />
</p>

### 2. Battle #5B: `DPSA-Bio-3D` Single-Shot 3D All-Atom Backbone `.pdb` Generation (`40 ns`, ZERO Hops)

<p align="center">
  <img src="assets/battle5b_chignolin_3d_pdb.png" width="96%" alt="Battle #5B: DPSA-Bio-3D Single-Shot 3D All-Atom Backbone PDB Generation at 40 ns" />
</p>

### 3. Battle #4: Real 10-AA Fast-Folding Protein (`Chignolin CLN025`, `19.85 µs` CHARMM22* MD, 20× → `40 ns`)

<p align="center">
  <img src="assets/battle4_chignolin_10aa_folding.png" width="96%" alt="Battle #4: Real 10-Residue Fast-Folding Protein Chignolin CLN025 40 ns Folding Landscapes, Kinetics & Pareto" />
</p>

### 2. Battle #3: `Timewarp 4AA-large` Tetrapeptides (20× → `20 ns`) & `O(1)` vs `O(τ)` Horizon Scaling

<p align="center">
  <img src="assets/battle3_4aa_tica_sota.png" width="96%" alt="Battle #3: Real All-Atom 4AA Tetrapeptide 2D TICA & Horizon Scaling" />
</p>

### 3. Battle #2: `Timewarp 2AA` (40 Unseen Dipeptides, 3-Seed Mainstream SOTA)

<p align="center">
  <img src="assets/battle2_ai4bio_timewarp.png" width="96%" alt="Unseen Peptide Ramachandran Free Energy Surfaces, Kinetics & Pareto" />
</p>

<p align="center">
  <img src="assets/battle2_sota_3seed_pareto.png" width="96%" alt="3-Seed Mainstream SOTA Benchmark on Timewarp 2AA" />
</p>

### 4. Strategic Wedge I: 3D Polymer 11-OOD, `DPSA-Hybrid` 3D/SAXS, & Multi-Objective PYGAMD Co-Design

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

See **[REPORT.md](REPORT.md)** for full mathematical derivations, complete benchmark tables across all 4 battles, and honest scope/limitations.

---

## CPU Python SDK (`dpsa-engine`), CLI & REST API Quickstart

```bash
# 1. Zero-GPU pure-NumPy install (bundles real H100 int8 DPSA-v3.1 weights!)
pip install -e .

# 2. Analyze any covalent polymer graph (Graph-RPA N_eff, Rouse g, Fiedler λ2)
dpsa-sim analyze --topology ring --n-a 6 --n-b 6

# 3. Solve a 3-stage thermal annealing recipe on laptop CPU in ~250 ms!
dpsa-sim inverse --topology ring --target 0.22,0.08,0.18

# 4. Run 10-architecture multi-objective co-design or start zero-dep JSON REST API
dpsa-sim codesign --target 0.26,0.09,0.26
dpsa-sim serve --port 8080

# 5. Open the self-contained DPSA-v3.1 3D WebGL2 Virtual Lab offline or inspect generated 3D .pdb files
open playground/index.html
ls examples/chignolin_3d_pdb/

# 6. Core Python library modules (v0.6.0)
#   dpsa/sdk.py          — Pure-NumPy CPU PolymerWorldModel, Graph-RPA, ODT, Inverse & Co-Design SDK
#   dpsa/cli.py & server — `dpsa-sim` CLI + zero-dependency REST API (/v1/analyze, /v1/simulate, /v1/inverse, /v1/codesign)
#   dpsa/core.py         — Base continuous-time Metzler semigroup (DPSA)
#   dpsa/coupled.py      — Coupled-Simplex 1D/3D master equation (4.3B macrostates)
#   dpsa/polymer_v2.py   — Rouse-Laplacian spectral GNN + matrix-free O(G^3 m r) semigroup
#   dpsa/polymer_v3.py   — Colored-Laplacian Graph-RPA + Dual-Scale + SingleShot3DFlowDecoder
#   dpsa/bio.py          — DPSABio + Graph-DPSA-v2 + SingleShot3DBackboneFlowDecoder (3D PDB) + DPSAThermal
```

---

## Citation

```bibtex
@software{li2026dpsa,
  author  = {Li, Tianyi},
  title   = {{DPSA}: Dual-Propagator Semigroup Architecture for Stochastic Molecular Dynamics},
  year    = {2026},
  version = {0.6.0},
  url     = {https://github.com/True-Litianyi/dpsa}
}
```

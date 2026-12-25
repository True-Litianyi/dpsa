# DPSA: Dual-Propagator Semigroup Architecture for Stochastic Molecular Dynamics

**An operator-algebraic, collapse-free probabilistic dynamics engine — validated across BOTH 3D mesoscale polymer self-assembly (`PYGAMD`, up to 98,304 beads, commercial CPU SDK `dpsa-engine v0.7.0` + Formulation Engineering Workbench) AND all-atom protein kinetics (`Timewarp 2AA/4AA`, 10-AA `Chignolin` folding + single-shot 92-heavy-atom all-atom `.pdb` generation, and `29` full-length `mdCATH` multi-temperature protein domains `50–87 AA` with ZERO domain ID across `320–450 K`).**

> *At a 50/50 symmetry-breaking fork (polymer microphase orientation or protein $\beta$-hairpin folding $\leftrightarrow$ unfolding), **JEPA** collapses into the forbidden barrier, **Diffusion / Flow Matching** incurs $O(\tau)$ autoregressive drift & up to `10,000×+` rollout latency, **Equilibrium Boltzmann Samplers (`BioEmu`)** lack a time axis $\tau$, kinetics, and thermal-shock control, and **DPSA** evolves the exact continuous-time probability semigroup $p(0)e^{\tau Q(u)}$ analytically in milliseconds — then pairs with a single-shot 3D flow decoder (`DPSA-Hybrid` / `DPSA-Bio-3D-AllAtom`) whenever 3D volumes or all-atom `.pdb` coordinates are needed.*

[中文文档 (README_zh.md)](README_zh.md) · **[Camera-Ready Technical Whitepaper PDF (v0.7.0)](paper/DPSA_Technical_Report_v0.7.0.pdf)** · **[Markdown Report (REPORT.md)](REPORT.md)** · **[Launch Polymer Formulation Workbench (Zero-Server)](https://true-litianyi.github.io/dpsa/workbench/)** · **[Launch Live `DPSA-v3.1` 3D Lab](https://true-litianyi.github.io/dpsa/playground/)**

---

## What's New in `v0.7.0`: `mdCATH-29` Zero-Domain-ID Cross-Protein Thermal Melting (`0.99 Å` @ `379 K`, `171×–290×` Faster), `DPSA-Bio-3D-AllAtom` (ALL 92 Heavy Atoms + Sidechains, `99.97%` L-Chirality), & Commercial Polymer Formulation Workbench

1. **🔥 Battle #6A — `mdCATH-29` Cross-Protein Zero-Shot Thermal Melting & Unfolding (`29` Full-Length Domains, `722` Trajs, `259,920` Frames — ZERO Domain ID!)**:
   - Scaling Battle #5A `4.8×` to **`29` real full-length CATH domains** (`50–87 AA`, `730–1,357` atoms; `13 all-α`, `6 all-β`, `10 α/β`) with **ZERO domain ID one-hots** (strictly `34D` sequence + crystal-structure physics: `20D` AA comp + `14D` fold physics incl. Plaxco `RCO`): **`DPSA-Arrhenius-CrossDom` (`m=128`, `100.9 ms`)** wins **#1 overall zero-shot unseen `379 K` unfolding RMSD MAE = `0.99 Å`** across `23` domains (`CK = 1.03e-14`) — **`171×–290×` faster** than `4.01M AdaLN-DiT CFM` (`1.04 Å`, `17.2 s`) and `4.01M ITO-DDPM` (`2.81 Å`, `29.2 s`)!
   - Across **`6` completely brand-new unseen proteins** (`1b06A01, 1balA00, 1dkgB02, 1dofA03, 1el6A01, 1gcyA02` × 5 temps = `150` unseen trajs), DPSA achieves **`Spearman ρ(Q_nat) = 0.776`** (beating `VAMPNet` `0.482`, `ITO-DDPM` `0.648`, `Bio-JEPA` `0.705`), collapses to `0.181` when 20D AA chemistry is ablated, explodes `0.99 → 4.09 Å` when Proposition 1 global $\bar{\pi}$ is violated, and analytically simulates **non-equilibrium `320 → 450 → 320 K` thermal shock on brand-new proteins** (honestly noting continuous-delta `4.0M AdaLN-DiT` gets tighter unseen-protein absolute RMSD `1.68` vs `3.34 Å` at `n=23` training domains and `171×` slower latency).
2. **🔥 Battle #6B — `DPSA-Bio-3D-AllAtom`: Single-Shot 92-Heavy-Atom (Backbone + ALL Sidechains) `.pdb` Generation (`40 ns`, ZERO Autoreg Hops!)**:
   - Generates **ALL `92` standard heavy atoms** (`40` backbone + `52` sidechain heavy atoms: `Tyr1/2/10` phenol rings, `Trp9` indole ring, `Asp3/Glu5` carboxylates, `Pro4` ring) of 10-AA `Chignolin` directly as PyMOL/ChimeraX-loadable `.pdb` ensembles ([examples/chignolin_3d_allatom_pdb/](examples/chignolin_3d_allatom_pdb/)) with **`99.97%` L-amino-acid chirality** (beating `DiT-92` `99.95%`), **`0.149 Å` 97-bond MAE** (beating `DiT-92` `0.151 Å`), **`0.0051%` non-bonded clash** (`99.995%` clash-free), `Tyr2–Trp9` aromatic core packing `JSD = 0.0283`, `92-atom→TICA ΔG = 0.68 kcal/mol`, running **`19.4×` faster** than parameter- & physics-loss-matched 20-hop `DiT-92` (**`2.77 s` vs `53.75 s`** for `7,920` all-atom `.pdb`s; `~194×` at 400 ns)!
3. **🧰 Commercial Polymer Formulation Engineering Workbench & `dpsa-engine v0.7.0`**:
   - Dual-mode **Polymer Formulation Engineering Workbench** ([Live Zero-Server App](https://true-litianyi.github.io/dpsa/workbench/) + local `dpsa-sim serve`): Single-Formulation Analyzer with printable HTML/SVG Engineering Spec Report export (`dpsa-sim report`), 10-Topology Pareto Co-Design with multi-objective `--stress-weight` slider, and Batch CSV Formulation Screener (`dpsa-sim batch`), backed by `8/8` passing unit/HTTP tests and camera-ready whitepaper **[paper/DPSA_Technical_Report_v0.7.0.pdf](paper/DPSA_Technical_Report_v0.7.0.pdf)**.
4. **Full Prior Battles Included (`v0.5.0–v0.6.0`)**: `mdCATH-6` (`0.78 Å` @ `379 K`, `148×–252×` faster), 40-atom `DPSA-Bio-3D` (`0.32 Å` min folded RMSD, `18.2×` faster), 10-AA `Chignolin` analytic folding (`1.2 ms`, **`11,500×–18,169×` faster**), `4AA-large` (`55×–70×` faster), `2AA` 3-seed SOTA (`0.23 kcal/mol`), 3-seed Polymer `DPSA-v3.1` (`2.74×` > `VAMPNet-3D`), and 10-topology co-design verified in real 3D `PYGAMD` MD.

---

## Headline Results Gallery

### 1. Battle #6A: `mdCATH-29` Cross-Protein Zero-Shot Thermal Melting & Unfolding (`29` Domains — ZERO Domain ID!)

<p align="center">
  <img src="assets/battle6a_mdcath29_crossdomain.png" width="96%" alt="Battle #6A: mdCATH-29 Cross-Protein Zero-Shot Thermal Melting & Unfolding (ZERO Domain ID)" />
</p>

### 2. Battle #6B: `DPSA-Bio-3D-AllAtom` Single-Shot 92-Heavy-Atom (Backbone + All Sidechains) `.pdb` Generation (`40 ns`)

<p align="center">
  <img src="assets/battle6b_chignolin_allatom_92.png" width="96%" alt="Battle #6B: DPSA-Bio-3D-AllAtom Single-Shot 92-Heavy-Atom PDB Generation at 40 ns" />
</p>

### 3. Battle #5A: `mdCATH-6` Multi-Temperature Thermal Melting & Zero-Shot `379 K` Unfolding (`0.78 Å`)

<p align="center">
  <img src="assets/battle5a_mdcath_thermal_melting.png" width="96%" alt="Battle #5A: mdCATH Multi-Temperature Full-Domain Protein Thermal Melting & Zero-Shot 379 K Unfolding" />
</p>

### 4. Battle #5B: `DPSA-Bio-3D` Single-Shot 3D Backbone `.pdb` Generation (`40 ns`, ZERO Hops)

<p align="center">
  <img src="assets/battle5b_chignolin_3d_pdb.png" width="96%" alt="Battle #5B: DPSA-Bio-3D Single-Shot 3D All-Atom Backbone PDB Generation at 40 ns" />
</p>

### 5. Battle #4: Real 10-AA Fast-Folding Protein (`Chignolin CLN025`, `19.85 µs` CHARMM22* MD, 20× → `40 ns`)

<p align="center">
  <img src="assets/battle4_chignolin_10aa_folding.png" width="96%" alt="Battle #4: Real 10-Residue Fast-Folding Protein Chignolin CLN025 40 ns Folding Landscapes, Kinetics & Pareto" />
</p>

### 6. Battle #3: `Timewarp 4AA-large` Tetrapeptides (20× → `20 ns`) & `O(1)` vs `O(τ)` Horizon Scaling

<p align="center">
  <img src="assets/battle3_4aa_tica_sota.png" width="96%" alt="Battle #3: Real All-Atom 4AA Tetrapeptide 2D TICA & Horizon Scaling" />
</p>

### 7. Battle #2: `Timewarp 2AA` (40 Unseen Dipeptides, 3-Seed Mainstream SOTA)

<p align="center">
  <img src="assets/battle2_ai4bio_timewarp.png" width="96%" alt="Unseen Peptide Ramachandran Free Energy Surfaces, Kinetics & Pareto" />
</p>

<p align="center">
  <img src="assets/battle2_sota_3seed_pareto.png" width="96%" alt="3-Seed Mainstream SOTA Benchmark on Timewarp 2AA" />
</p>

### 8. Strategic Wedge I: 3D Polymer 11-OOD, `DPSA-Hybrid` 3D/SAXS, & Multi-Objective PYGAMD Co-Design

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

# 4. Run 10-architecture multi-objective co-design, batch CSV screening, or HTML spec report
dpsa-sim codesign --target 0.26,0.09,0.26 --stress-weight 0.35
dpsa-sim batch formulations.csv --out results.csv
dpsa-sim report --topology ring --target 0.22,0.08,0.18 --out spec_report.html

# 5. Launch the local Polymer Formulation Engineering Workbench & JSON REST API
dpsa-sim serve --port 8080   # opens http://localhost:8080/

# 6. Open the 3D Virtual Lab offline or inspect exported 40-atom & 92-atom all-atom 3D .pdb files
open playground/index.html
open workbench/index.html
ls examples/chignolin_3d_allatom_pdb/

# 7. Core Python library modules (v0.7.0)
#   dpsa/sdk.py          — Pure-NumPy CPU PolymerWorldModel, Graph-RPA, ODT, Inverse, Co-Design & Batch CSV SDK
#   dpsa/report_gen.py   — Zero-dependency printable HTML/SVG Engineering Spec Report generator
#   dpsa/workbench.html  — Dual-mode Polymer Formulation Engineering Workbench UI (served at / & /workbench/)
#   dpsa/cli.py & server — `dpsa-sim` CLI + zero-dependency REST API (/v1/analyze, /v1/simulate, /v1/inverse, /v1/codesign, /v1/batch, /v1/report)
#   dpsa/core.py         — Base continuous-time Metzler semigroup (DPSA)
#   dpsa/coupled.py      — Coupled-Simplex 1D/3D master equation (4.3B macrostates)
#   dpsa/polymer_v2.py   — Rouse-Laplacian spectral GNN + matrix-free O(G^3 m r) semigroup
#   dpsa/polymer_v3.py   — Colored-Laplacian Graph-RPA + Dual-Scale + SingleShot3DFlowDecoder
#   dpsa/bio.py          — DPSABio + Graph-DPSA-v2 + SingleShotAllAtom3DFlowDecoder (92-atom PDB) + DPSAArrheniusCrossDomain
```

---

## Citation

```bibtex
@software{li2026dpsa,
  author  = {Li, Tianyi},
  title   = {{DPSA}: Dual-Propagator Semigroup Architecture for Stochastic Molecular Dynamics},
  year    = {2026},
  version = {0.7.0},
  url     = {https://github.com/True-Litianyi/dpsa}
}
```

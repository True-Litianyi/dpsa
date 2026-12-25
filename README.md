# DPSA: Dual-Propagator Semigroup Architecture for Stochastic Molecular Dynamics

**An operator-algebraic, collapse-free probabilistic dynamics engine — validated across BOTH 3D mesoscale polymer self-assembly (`PYGAMD`, up to 98,304 beads, CPU SDK `dpsa-engine v0.8.1` + Formulation Workbench) AND large-scale all-atom protein kinetics (`Timewarp 2AA/4AA`, 10-AA `Chignolin` folding + single-shot 92-heavy-atom all-atom `.pdb` generation, and `mdCATH-4704`: `4,704` real full-length CATH protein domains `50–500 AA`, `112,847` explicit-water trajectories, `36.1M` frames with ZERO domain ID across `320–450 K`).**

> *At a 50/50 symmetry-breaking fork (polymer microphase orientation or protein $\beta$-hairpin folding $\leftrightarrow$ unfolding), **JEPA** collapses into the forbidden barrier, **Diffusion / Flow Matching** incurs $O(\tau)$ autoregressive drift & `41×–19,551×` MC=32 rollout latency, **Equilibrium Boltzmann Samplers (`BioEmu`)** lack a time axis $\tau$, kinetics, and thermal-shock control, and **DPSA** evolves the exact continuous-time probability semigroup $p(0)e^{\tau Q(u)}$ analytically in milliseconds — beating 8 mainstream SOTA paradigms across 470 zero-homolog unseen proteins under strict matched budgets (`65×` faster than MC=32, and `-0.66 Å` more accurate + `1.9×` faster even than MC=1 flow matching!), and pairing with a single-shot 3D flow decoder (`DPSA-Hybrid` / `DPSA-Bio-3D-AllAtom`) whenever 3D volumes or all-atom `.pdb` coordinates are needed.*

[中文文档 (README_zh.md)](README_zh.md) · **[Camera-Ready Technical Whitepaper PDF (v0.8.1)](paper/DPSA_Technical_Report_v0.8.1.pdf)** · **[Markdown Report (REPORT.md)](REPORT.md)** · **[Launch Polymer Formulation Workbench (Zero-Server)](https://true-litianyi.github.io/dpsa/workbench/)** · **[Launch Live `DPSA-v3.1` 3D Lab](https://true-litianyi.github.io/dpsa/playground/)**

---

## What's New in `v0.8.1` (Academic Audit Remediation) & `v0.8.0` (`mdCATH-4704` Grand 9-Paradigm Showdown)

1. **🛡️ `v0.8.1` Full Independent-Audit Remediation & Strict Matched-Budget Verification**:
   - **Exact Equal-Pair-Budget Battle #7 (`30k × 512 = 15.36M` pairs, 3 seeds)**: `DPSA-GNM-CRPS (30k)` ties 3-seed MC=32 `AdaLN-DiT`/`EDM` on overall RMSD (`1.320 ± 0.014 Å`), sweeps **#1** on EndRMSD (`1.530 ± 0.016 Å`), $R_g$ (`0.537 ± 0.001 Å`, `>3σ`), $R^2$ (`0.808 ± 0.003`, `>3.5σ`), **470-protein mean $\rho$ (`0.844 ± 0.004` vs `DiT 0.823`)**, and **all `5/5` individual fixed temperatures (`320–450 K`)** at **`65×` speedup** — AND beats **single-sample `AdaLN-DiT (MC=1, 1.92 s, 1.981 Å)`** on **both accuracy (`-0.66 Å / -33%`) and speed (`1.9×` faster)**!
   - **Fixed Cosine `ITO-DDPM` ($\bar{\alpha}_T=10^{-4}$) in Battles #4, #5A, #6A + True Matched-`2.40M` Single-Factor Ablations**: Re-ran `ITO-DDPM` with a proper cosine schedule (Chignolin `0.0224 JSD` in `22.5 s` MC=32 / `843 ms` MC=1; `mdCATH-6` `0.92 Å @ 379K`; `mdCATH-29` `0.97 Å @ 379K`) and verified causal AA-chemistry and Prop. 1 global-marginal ablations at exact `2.40M` capacity (`6-prot mean ρ: 0.486 → -0.086 / +0.086`), plus synced `dpsa/bio.py` (`DPSAArrheniusCrossDomain`) and every cross-battle table/citation against source JSONs.
2. **🏆 Battle #7 — `mdCATH-4704` Cross-Protein Zero-Homolog SOTA Benchmark (`4,704` Domains `50–500 AA`, `112,847` Explicit-Water Trajectories, `36.1M` Frames — ZERO Domain ID!)**:
   - Scaled `mdCATH` by **`162×`** (`4,234` train / **`470` completely unseen held-out proteins**, `0` PDB4 overlap, `0` CATH H-superfamily overlap, `< 20%` sequence identity; `2,350` unseen `(protein, T)` conditions, `15× → 300 ns`) with **`DPSA-GNM-CRPS`** (`3.17M` params — `17%` smaller than `3.83M` DiT/EDM/ITO):
   - At `35k` steps (`6.2 min` H100 train time `< 40%` of DiT's `15.9 min`, 3 seeds): **#1 Unseen 0–300 ns RMSD = `1.302 ± 0.010 Å`** (beating a single real explicit-water MD trajectory's `1.388 Å` LOO variance!), **#1 End-State Thermal Melting RMSD = `1.509 ± 0.012 Å`** (`>4σ`), **#1 Unseen $R_g$ = `0.534 ± 0.003 Å`** (`>5σ`), **#1 $R^2$ = `0.812 ± 0.004`** (`>5σ`), and **#1 Spearman $\rho$ = `0.896 ± 0.002`** — in **`0.95 s`** (**`69.6×` faster** than `AdaLN-DiT 65.8 s`, **`68.8×` faster** than `EDM 65.1 s`, **`44.3×` faster** than `ITO-DDPM 41.8 s`), at exact **`CK = 4.8e-14`**, with **6/6 power-law scaling wins (`n=25 → 4,234`)** and 4 controlled ablations!
3. **Full Prior Battles Included (`v0.5.0–v0.7.0`, Audited in `v0.8.1`)**: `DPSA-Bio-3D-AllAtom` (ALL `92` heavy atoms + sidechains of Chignolin, `99.97%` L-chirality, `0.0051%` clash, `19.4×` faster than 20-hop `DiT-92`), `mdCATH-29` & `mdCATH-6` stepping stones, 10-AA `Chignolin` analytic folding (`1.15 ms`, **`431×–733×` faster than MC=1 / `11,980×–19,551×` faster than MC=32**), `4AA-large` (`55×–70×` faster), `2AA` 3-seed SOTA (`0.23 kcal/mol`), 3-seed Polymer `DPSA-v3.1` (`2.74×` / `22.9σ` > `665k VAMPNet-3D`), 10-topology co-design verified in real 3D `PYGAMD` MD, and Polymer Formulation Workbench (`dpsa-engine v0.8.1`) + whitepaper **[paper/DPSA_Technical_Report_v0.8.1.pdf](paper/DPSA_Technical_Report_v0.8.1.pdf)**.

---

## Headline Results Gallery

### 0. Battle #7 (`v0.8.1` Audited): `mdCATH-4704` Grand Cross-Protein 9-Paradigm SOTA Benchmark (`4,704` Domains — ZERO Domain ID!)

<p align="center">
  <img src="assets/battle7_mdcath4704_grand_sota.png" width="96%" alt="Battle #7: mdCATH-4704 Grand Cross-Protein 9-Paradigm SOTA Benchmark (4,704 Real CATH Domains, 470 Zero-Homolog Unseen Proteins, ZERO Domain ID)" />
</p>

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

# 7. Core Python library modules (v0.8.1)
#   dpsa/sdk.py          — Pure-NumPy CPU PolymerWorldModel, Graph-RPA, ODT, Inverse, Co-Design & Batch CSV SDK
#   dpsa/report_gen.py   — Zero-dependency printable HTML/SVG Engineering Spec Report generator
#   dpsa/workbench.html  — Dual-mode Polymer Formulation Engineering Workbench UI (served at / & /workbench/)
#   dpsa/cli.py & server — `dpsa-sim` CLI + zero-dependency REST API (/v1/analyze, /v1/simulate, /v1/inverse, /v1/codesign, /v1/batch, /v1/report)
#   dpsa/core.py         — Base continuous-time Metzler semigroup (DPSA)
#   dpsa/coupled.py      — Coupled-Simplex 1D/3D master equation (4.3B macrostates)
#   dpsa/polymer_v2.py   — Rouse-Laplacian spectral GNN + matrix-free O(G^3 m r) semigroup
#   dpsa/polymer_v3.py   — Colored-Laplacian Graph-RPA + Dual-Scale + SingleShot3DFlowDecoder
#   dpsa/bio.py          — DPSABio + Graph-DPSA-v2 + SingleShotAllAtom3DFlowDecoder (92-atom PDB) + DPSAGNMCRPSModel + analytic_simplex_crps
```

---

## Citation

```bibtex
@software{li2026dpsa,
  author  = {Li, Tianyi},
  title   = {{DPSA}: Dual-Propagator Semigroup Architecture for Stochastic Molecular Dynamics},
  year    = {2026},
  version = {0.8.1},
  url     = {https://github.com/True-Litianyi/dpsa}
}
```

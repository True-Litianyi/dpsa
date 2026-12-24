# DPSA: Dual-Propagator Semigroup Architecture for Stochastic Molecular Dynamics

**An operator-algebraic, collapse-free probabilistic dynamics engine — validated across BOTH 3D mesoscale polymer self-assembly (`PYGAMD`, up to 98,304 beads) AND all-atom protein conformational dynamics (`Microsoft Timewarp 2AA & 4AA`, OpenMM AMBER14).**

> *At a 50/50 symmetry-breaking fork (`50% ===` horizontal stripes vs. `50% |||` vertical stripes, or protein $\alpha_R \leftrightarrow \beta/\text{PPII}$ basins), **JEPA** collapses into the forbidden barrier, **Diffusion / Flow Matching** throws thousands of slow Monte Carlo darts, **Unconstrained Koopman** violates non-negativity under extrapolation, and **DPSA** evolves the exact probability semigroup $p(0)e^{\tau Q(u)}$ analytically in milliseconds — then pairs with a single-shot flow decoder (`DPSA-Hybrid`) whenever 3D microstructures or conformers are needed.*

[中文文档 (README_zh.md)](README_zh.md) · **[Full Hardcore Technical Report (REPORT.md)](REPORT.md)** · **[Launch Interactive 3D WebGL2 Virtual Polymer Lab](https://true-litianyi.github.io/dpsa/playground/)** *(offline single-file HTML running real H100 weights + 9 real PYGAMD 3D trajectories!)*

---

## What's New in `v0.4.0`: Cross-Domain AI4Bio, Mainstream SOTA Showdown, Graph-RPA, `DPSA-Hybrid` 3D & Closed-Loop Inverse Design

1. **Cross-Domain All-Atom Protein Dynamics (`Microsoft Timewarp 2AA & 4AA`, OpenMM AMBER14)** — **3-Seed Mainstream SOTA Benchmark**:
   - On **40 zero-shot unseen `2AA` peptides** (`49 ns` MD, **5× lag extrapolation to 5 ns**, 3 independent seeds `42, 123, 777`), **`DPSA-Bio` (`687k` params, `7.7 ms`)** achieves **2D Ramachandran Free Energy $\Delta G$ MAE = `0.968 ± 0.015 kJ/mol` (`0.23 kcal/mol` — 4.3× below chemical accuracy!)**, **`JSD = 0.0124 ± 0.0006`**, zero-training unseen heavy-atom **$R_g$ MAE = `0.33 Å`**, exact probability conservation (`~2.5e-7`), and Chapman–Kolmogorov error **`1.5e-13`**.
   - Under matched training data & compute, `DPSA-Bio` outperforms `2.9×`-larger **`AdaLN-DiT FlowMatch (2.0M, MC=32)`** (`1.056 ± 0.017 kJ/mol`, `191 ms` — **24.8× faster**), **`ITO-DDPM (NeurIPS 2023, 2.0M, MC=32)`** (`1.551 ± 0.079 kJ/mol`, `285 ms` — **37.0× faster**), **`VAMPNet (Nature Comm., VAMP-2)`** (`JSD = 0.0346`, `1.476 kJ/mol` — **2.8× better JSD**), **`Bio-Koopman`** (`8.38 kJ/mol`, `25%` negative probabilities), and **`Bio-JEPA`** (`17.61 kJ/mol`, collapsed into the barrier).
   - **`DPSA-Bio-Hybrid`** (single-shot 12-step conformer decoder) generates full 34D SE(3)-invariant backbone conformers with **`0.015 Å`** mean heavy-atom distance error and zero autoregressive hops at 5 ns.
   - On **16 official unseen `4AA-large/test` tetrapeptides** (`100 ns` OpenMM MD, **20× lag extrapolation to 20 ns**), `DPSA-Bio` achieves official Timewarp **2D TICA JSD = `0.0451`** (`ΔG = 2.66 kJ/mol`), 3-plane Ramachandran **`ΔG = 1.80 kJ/mol`**, unseen folding **$R_g$ = `0.20 Å`**, beating `VAMPNet` by **2.1×–2.6×**; plus **`CoupledResidueGraphDPSA`** (`dpsa/bio.py`) demonstrates linear $O(L \cdot m \cdot r)$ factorized scaling for longer proteins.
2. **Colored-Laplacian Graph-RPA Theorem + Dual-Scale `DPSA-v3.1` + Controlled Koopman Ablation**:
   - Parameter-free Graph-RPA susceptibility $N_{\text{RPA}}^{(s,t)}(G) = \sqrt{\frac{12}{V}\frac{\max(0,-\delta_s^\top L^+(G)\delta_t)}{\max(f_s f_t, 10^{-4})}}$ eliminates the alternating-block & cyclic blindspots (`Ring = 0.0089`, `Pentablock = 0.0347`, `11-OOD Mean = 0.0467–0.0497` at `m=64`).
   - Exact parameter-matched **`Controlled Koopman` (`704k` vs `704k`)** ablation proves removing the Metzler simplex constraint degrades 11-OOD error by **2.22×** (`0.0504 → 0.1120`, **5.2×** worse on dendrimers) with `2.7%` negative variance violations.
3. **`DPSA-Hybrid-v3RPA` (Single-Shot 12-Step 3D Conditional OT-Flow Decoder)**:
   - Generates full-resolution 3D microstructures and 3D radial SAXS $S(q)$ across all 11 zero-shot OOD suites at **`0.0358` 11-OOD Seg MAE** (`L=32` 98,304 beads: **`0.0063` in `81.8 ms`**) — **2.6× more accurate and 32.5× faster** than autoregressive `Fair 3D-CFM (MC=16)` (`0.0937`, `2,661 ms`), and **660× faster** than H100 PYGAMD!
4. **Closed-Loop Differentiable Inverse Design Verified in Real 3D PYGAMD MD**:
   - Backpropagates directly through 40 continuous-time 3D semigroup steps to design 3-stage thermal annealing protocols for **unseen Cyclic Rings, Pentablocks, and 5-Arm Stars** in **`~2.1 s`**, physically verified inside real 12,288-bead 3D `PYGAMD v1.5.1` MD (`0.0185–0.0323` full-trajectory MAE).
5. **Tight Empirical Saturation of Proposition 3 (Dmitriev–Dynkin Spectral Cone Theorem)**:
   - 48/48 runs strictly obey and saturate $|\operatorname{Im}\lambda/\operatorname{Re}\lambda| \le \cot(\pi/m)$ to `99.9%` (`m=3..32`).

---

## Headline Results Gallery

### 1. All-Atom Protein Dynamics (`Microsoft Timewarp 2AA`, 40 Zero-Shot Unseen Peptides)

<p align="center">
  <img src="assets/battle2_ai4bio_timewarp.png" width="96%" alt="Unseen Peptide Ramachandran Free Energy Surfaces, Kinetics & Pareto" />
</p>

<p align="center">
  <img src="assets/battle2_sota_3seed_pareto.png" width="96%" alt="3-Seed Mainstream SOTA Benchmark on Timewarp 2AA" />
</p>

| Paradigm (Matched-Data 3-Seed Benchmark on 40 Unseen 2AA Peptides) | Params | 2D Rama JSD ↓ | Free Energy $\Delta G$ (`kJ/mol`) ↓ | 4-Basin MAE ↓ | `10 ps → 5 ns` Kinetics ↓ | Latency (`ms`) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DPSA-Bio` (`m=64`, Zero-Train Dual)** | **`687k`** | **`0.0124 ± 0.0006`** | **`0.968 ± 0.015`** | `0.0224 ± 0.0012` | `0.0258 ± 0.0002` | **`7.7 ms`** |
| `AdaLN-DiT FlowMatch (MC=32, 6,400 ODEs)` | `1,995k` | `0.0134 ± 0.0004` | `1.056 ± 0.017` | **`0.0197 ± 0.0003`** | **`0.0196 ± 0.0005`** | `191.0 ms` *(24.8×)* |
| `VAMPNet (Nature Comm., VAMP-2 Loss)` | `622k` | `0.0346 ± 0.0011` | `1.476 ± 0.003` | `0.0307 ± 0.0041` | `0.0475 ± 0.0077` | `2.5 ms` |
| `ITO-DDPM (NeurIPS 2023, MC=32)` | `1,995k` | `0.0181 ± 0.0012` | `1.551 ± 0.079` | `0.0243 ± 0.0001` | `0.0278 ± 0.0006` | `285.2 ms` *(37.0×)* |
| `DPSA-Bio-Hybrid (Single-Shot 12-Step)` | `+220k` | `0.0195` | `1.731` *(0.015 Å dist)* | `0.0263` | `0.0242` | `38.2 ms` |
| `Controlled Bio-Koopman` | `679k` | `0.2519` | `8.376` *(25% neg!)* | `0.3684` | `0.1332` | `6.9 ms` |
| `Bio-JEPA` (Point / Supervised Probe) | `170k` | `0.6887 / 0.5015` | `17.61 / 16.69` | `0.1203` | `0.0950` | `3.6 ms` |

### 2. Mesoscale 3D Polymer Self-Assembly (`PYGAMD v1.5.1`, 11 Zero-Shot OOD Suites)

<p align="center">
  <img src="assets/battle1_master_ablation.png" width="96%" alt="Battle #1 Master Ablation and Accuracy-Speed Pareto Frontier" />
</p>

<p align="center">
  <img src="assets/battle1_hybrid_v3rpa_3d_saxs.png" width="96%" alt="DPSA-Hybrid-v3RPA 3D Neural Microstructures and Radial SAXS" />
</p>

### 3. Closed-Loop Differentiable Inverse Design & Dmitriev–Dynkin Spectral Cone

<p align="center">
  <img src="assets/wedge1_closed_loop_inverse_design.png" width="96%" alt="Closed-Loop Differentiable Inverse Design Verified in Real 3D PYGAMD MD" />
</p>

<p align="center">
  <img src="assets/battle1_dmitriev_dynkin_cone.png" width="96%" alt="Dmitriev-Dynkin Spectral Cone Saturation (48/48 Verified)" />
</p>

---

## Core Operator Axiom

$$\frac{p_\tau(y \mid x, u)}{\bar{\pi}(y)} \;=\; \phi_\theta(x)^\top \, \exp\!\big(\tau \, \mathbf{Q}_\omega(u)\big) \, \psi_\eta(y), \qquad \phi_\theta(x) \in \Delta^{m-1},\quad Q_{ij} \ge 0\;(i \ne j),\quad \sum_j Q_{ij} = 0$$

See **[REPORT.md](REPORT.md)** for full mathematical derivations (Shared-Geometry Zero-Training Dual Readout, Colored-Laplacian Graph-RPA Susceptibility Theorem, Matrix-Free $O(G^3 m r)$ and $O(L m r)$ Factorized Semigroups, Dmitriev–Dynkin Cone Boundary, and complete honest scope/limitations).

---

## Repository Modules & Quickstart

```bash
pip install -r requirements.txt

# 1. Open the self-contained 3D WebGL2 Virtual Polymer MD Lab offline!
open playground/index.html

# 2. Core Python library modules (v0.4.0)
#   dpsa/core.py         — Base continuous-time Metzler semigroup (DPSA)
#   dpsa/coupled.py      — Coupled-Simplex 1D/3D master equation (4.3B macrostates)
#   dpsa/polymer_v2.py   — Rouse-Laplacian spectral GNN + matrix-free O(G^3 m r) semigroup
#   dpsa/polymer_v3.py   — Colored-Laplacian Graph-RPA + Dual-Scale + SingleShot3DFlowDecoder
#   dpsa/bio.py          — Zero-leakage DPSABio + linear O(L m r) CoupledResidueGraphDPSA + BioFlowDecoder

# 3. Quickstart reproducible examples
python examples/01_quickstart_2d.py
python examples/02_manybody_4billion.py
```

---

## Citation

```bibtex
@software{li2026dpsa,
  author  = {Li, Tianyi},
  title   = {{DPSA}: Dual-Propagator Semigroup Architecture for Stochastic Molecular Dynamics},
  year    = {2026},
  version = {0.4.0},
  url     = {https://github.com/True-Litianyi/dpsa}
}
```

# DPSA: Dual-Propagator Semigroup Architecture for Stochastic Molecular Dynamics

**An operator-algebraic, collapse-free probabilistic dynamics engine — validated across BOTH 3D mesoscale polymer self-assembly (`PYGAMD`, up to 98,304 beads) AND a full all-atom protein folding ladder (`Microsoft Timewarp 2AA & 4AA` + Real 10-Residue Explicit-Water Fast-Folding `Chignolin CLN025`, 19.85 µs CHARMM22* MD).**

> *At a 50/50 symmetry-breaking fork (polymer microphase orientation or protein $\beta$-hairpin folding $\leftrightarrow$ unfolding), **JEPA** collapses into the forbidden barrier, **Diffusion / Flow Matching** incurs $O(\tau)$ autoregressive drift & up to `10,000×+` rollout latency, **Unconstrained Koopman** violates non-negativity, and **DPSA** evolves the exact continuous-time probability semigroup $p(0)e^{\tau Q(u)}$ analytically in milliseconds — then pairs with a single-shot flow decoder (`DPSA-Hybrid`) whenever 3D microstructures or conformers are needed.*

[中文文档 (README_zh.md)](README_zh.md) · **[Full Hardcore Technical Report (REPORT.md)](REPORT.md)** · **[Launch Live `DPSA-v3.1` 3D Lab + Browser 3-Stage Inverse Annealing Designer](https://true-litianyi.github.io/dpsa/playground/)** *(offline single-file HTML running real H100 `DPSA-v3.1` weights — Ring `MAE=0.0101` in `20.4 ms`, `<1 s` browser inverse design!)*

---

## What's New in `v0.5.0`: Real 10-AA `Chignolin` Folding (`11,500×` Faster), `4AA-large` SOTA, 3-Seed `DPSA-v3.1` vs `VAMPNet-3D`, & Multi-Objective PYGAMD Co-Design

1. **🔥 Battle #4 — Real 10-Residue Fast-Folding Protein (`Chignolin CLN025`, `19.85 µs` Explicit-Water CHARMM22* MD, 20× Extrap → `40 ns`)**:
   - On **99 completely unseen 50 ns trajectories** (333 real folding + 316 unfolding events, trained strictly on $\tau \le 2.0\text{ ns}$), **`DPSA-Bio` (`m=64`, `210k`)** jumps all 990 folding ensembles to `40 ns` in **`1.2 ms`** with **`40 ns` 2D Folding TICA JSD = `0.0266`**, **BEST $\Delta G = 1.32\text{ kJ/mol}$ (`0.32 kcal/mol`)**, reversible folding kinetics **`0.0382`** (`2.20×` better than `VAMPNet` `0.0841`), zero-training native hairpin distance $d(\text{Asp3–Thr8})$ = **`0.07 Å`**, $R_g$ = **`0.02 Å`**, and **`CK = 0.00e+00`**!
   - Beats `18×`-larger **`3.79M AdaLN-DiT CFM (MC=32, 20 hops)`** by **`2.60×` on 40 ns TICA JSD (`0.0266` vs `0.0692`) at `11,500×` faster latency (`1.2 ms` vs `13.80 s`)**, beats **`3.79M ITO-DDPM (MC=32)`** by **`9.78×` at `18,169×` faster latency (`21.80 s`)**, and crushes collapsed **`Bio-JEPA`** (`0.4134`, `3.31 Å` hairpin error)!
   - Linear-scaling **`Graph-DPSA-v2` (`ExponentialResidueGraphDPSA`, $L=8$ residues × $m_{\text{loc}}=16 \Rightarrow 4.29 \times 10^9$ effective states, `195k`)** beats `VAMPNet` on folding kinetics (`0.0545` vs `0.0841`) with `0.00 Å` $R_g$ error!
2. **Battle #3 — `Microsoft Timewarp 4AA-large` (16 Official Unseen `100 ns` Tetrapeptides, 20× Extrap → `20 ns`)**:
   - **`DPSA-Bio 4AA` (`939k`, `12.4 ms`)** achieves **BEST Official 2D TICA JSD (`0.0451`)** and unseen folding $R_g$ (`0.20 Å`) while running **54.6× faster than `3.16M AdaLN-DiT CFM (MC=32, 676.5 ms)`** and **70.0× faster than `3.16M ITO-DDPM (MC=32, 867.0 ms)`** (`2.1×–2.6×` better than `VAMPNet`; `Bio-JEPA` collapses to `19.19 kJ/mol`).
3. **3-Seed Polymer Rigor (`DPSA-v3.1` vs `VAMPNet-3D`) + 10-Architecture Multi-Objective Co-Design Verified in Real 3D `PYGAMD` MD**:
   - **3-Seed `DPSA-v3.1 Dual-Scale`** achieves **`11-OOD Seg = 0.0470 ± 0.0021` / `Bond = 0.0259 ± 0.0003`** (unseen Ring `0.0187 ± 0.0070`, best `0.0089`), beating **3-Seed `VAMPNet-3D` (`0.1289 ± 0.0029`, exact same 29D Graph-RPA GNN)** by **`2.74×` (>38σ)** and `Controlled Koopman` (`0.1120`) by **`2.38×`**!
   - **10-Architecture Multi-Objective Co-Design (`22.1 s` total)** screens 10 polymer topologies × differentiable 3-stage annealing protocols and verifies the top Pareto winners directly inside real 12,288-bead 3D `PYGAMD v1.5.1` MD (`Triblock MAE=0.0103`, `Linear MAE=0.0107`, unseen `Star4` lowest branched stress `0.9054`, `FullStressMAE=0.0080`, unseen `Star5 Seg20k=0.252 ± 0.004` vs pred `0.249`).
4. **Live Browser Upgrade (`playground/index.html`)**:
   - Now runs real `int8` **`DPSA-v3.1 Dual-Scale`** with live **`Graph-RPA N_eff`** telemetry (`Ring A6B6` `Seg MAE = 0.0101` in `20.4 ms`!) + a **Live 3-Stage Inverse Annealing Designer** solving 3-stage recipes in `< 1 s` purely client-side!

---

## Headline Results Gallery

### 1. Battle #4: Real 10-AA Fast-Folding Protein (`Chignolin CLN025`, `19.85 µs` CHARMM22* MD, 20× → `40 ns`)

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

## Repository Modules & Quickstart

```bash
pip install -r requirements.txt

# 1. Open the self-contained DPSA-v3.1 3D WebGL2 Virtual Lab + 3-Stage Inverse Designer offline!
open playground/index.html

# 2. Core Python library modules (v0.5.0)
#   dpsa/core.py         — Base continuous-time Metzler semigroup (DPSA)
#   dpsa/coupled.py      — Coupled-Simplex 1D/3D master equation (4.3B macrostates)
#   dpsa/polymer_v2.py   — Rouse-Laplacian spectral GNN + matrix-free O(G^3 m r) semigroup
#   dpsa/polymer_v3.py   — Colored-Laplacian Graph-RPA + Dual-Scale + SingleShot3DFlowDecoder
#   dpsa/bio.py          — Zero-leakage DPSABio + CoupledResidueGraphDPSA + ExponentialResidueGraphDPSA (Graph-DPSA-v2) + BioFlowDecoder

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
  version = {0.5.0},
  url     = {https://github.com/True-Litianyi/dpsa}
}
```

# DPSA: Learning Controlled Markov Semigroups for Stochastic Dynamics

**An operator-algebraic, collapse-free probabilistic primitive — built for stochastic physics, AI virtual materials labs, and as a principled dynamics core for hybrid world models.**

> *At a 50/50 symmetry-breaking fork (`50% ===` horizontal stripes vs. `50% |||` vertical stripes), **JEPA** averages both into gray mush, **Diffusion / Flow Matching** rolls slow Monte Carlo dice one trajectory at a time, and **DPSA** evolves the entire probability ledger (`50% === + 50% |||`) analytically in 1 millisecond.*

[中文文档 (README_zh.md)](README_zh.md) · **[Launch Live Browser Virtual Polymer MD Lab & Essay](https://true-litianyi.github.io/dpsa/playground/)** *(single offline HTML file running REAL H100 `DPSA-Polymer-v2` weights in pure JS — ~20 ms per 20,000-step 3D MD rollout, live Rouse-Laplacian graph spectrum, ODT phase scanner & inverse design!)*

<p align="center">
  <img src="assets/v3_pareto_and_11ood.png" width="96%" alt="v0.3.0 3-Way Accuracy vs Latency Pareto Frontier and 11-Suite Zero-Shot OOD Breakdown" />
</p>

---

## 30-Second Intuition: JEPA vs. Diffusion vs. LLM vs. DPSA

Cool a uniform polymer melt below its phase-separation threshold. Symmetry breaks spontaneously: **50% horizontal stripes (`===`)**, **50% vertical stripes (`|||`)**.

| Paradigm | Single-Step State | Multi-Step Rollout | At a 50/50 Symmetry Fork | Ideal Niche in a Hybrid World Model |
| :--- | :--- | :--- | :--- | :--- |
| **JEPA** | Continuous vector (no simplex) | Deterministic point map | Averages branches into **gray mush** (mean collapse) | Perception, short-horizon rigid-body kinematics |
| **Diffusion / Flow** | Continuous coordinates/fields | Iterative denoising MC draw | Sharp single draw; needs slow MC rolls & drifts over 40 steps | On-demand photorealistic frame / snapshot rendering |
| **LLM (Next-Token)** | Discrete vocab simplex $\Delta^{V-1}$ | Autoregressive single sampled path | Exact at 1 step; multi-step still samples non-differentiably | Language, code, symbolic reasoning & planning |
| **`DPSA` (Ours)** | **Differentiable simplex $\Delta^{m-1}$** | **Analytic semigroup $p(0)e^{tQ}$** | **Holds `50% === + 50% |||` simultaneously in ~1–20 ms** | **Stochastic physics, virtual materials labs, inverse design** |

---

## What's New in `v0.3.0`: Live Browser Virtual Lab, Rouse-Laplacian Spectral Physics & 3-Way 3D Pareto Frontier

1. **Interactive AI Virtual Polymer MD Lab Directly in Browser (`playground/index.html`)**:
   - Embeds our **real H100-trained `DPSA-Polymer-v2` (`m=64`, 702k params in `int8`, 888 KB)** executing live in pure JavaScript with **zero backend**:
   - Design custom polymer topologies (`Diblock`, `ABA`, `3-Species ABC`, `3/4/5-Arm Star`, `Comb`, `Blend/Solvent`, `Cyclic Ring`, `Gen-2 Dendrimer`), compute exact Graph Laplacian eigenvalues & Rouse contraction ratios $g_{\text{topo}}$ live via Jacobi diagonalization, compose 3-stage thermal protocols in **~20 ms** (exact match to PyTorch to 4 decimal places: `Seg MAE = 0.0176` on unseen 4-Arm Star, `0.0259` on 98,304-bead `L=32`!), scan 21-point ODT phase curves with Pin-to-Compare, and run inverse $\alpha_{AB}^*$ design in ~120 ms!
2. **Continuous Graph Laplacian Rouse/Zimm Spectral Features (`dpsa/polymer_v2.py`)**:
   - Replaces brittle binary cycle flags with continuous polymer physics spectral invariants derived from the unnormalized Graph Laplacian $L = D - A$: exact Rouse contraction ratio $g_{\text{topo}} = R_g^2 / R_{g,\text{lin}}^2$ (`Linear = 1.000`, `4-Arm Star = 0.686`, **`Cyclic Ring = 0.500`**), Fiedler algebraic connectivity $\lambda_2$, and per-node resistance centrality $L^+_{ii}$.
   - **Result**: With **ZERO cyclic rings in training**, unseen `Cyclic Ring A6B6` zero-shot MAE drops **4.4×** (from v0.2.0 `0.2619` → **`0.0596`**), outperforming both `3D-FNO-JEPA` (`0.0748`) and `Fair 3D-CondFlowMatch` (`0.1068`)!
3. **True 3-Way 3D Pareto Benchmark across 11 Brutal Zero-Shot OOD Suites (3,000 Real 3D `PYGAMD v1.5.1` Training Runs)**:
   - Compared head-to-head against BOTH **`Long-Horizon 3D-FNO-JEPA`** (`2.00M` params, 3D spectral Fourier convolutions + full multi-horizon lags $\tau \le 2.4$ + stage-jump evaluation + supervised MLP probes) AND a converged, full-18-channel z-scored **`Fair 3D-CondFlowMatch`** (`2.33M` params, `MC = 1, 8, 16` Monte Carlo ODE rollouts with physical clamping):

<p align="center">
  <img src="assets/v3_ring_star5_pareto_trajectories.png" width="96%" alt="v0.3.0 Zero-Shot Multi-Stage Rollouts across Ring, Star4, Star5, L=32 98k, ABC, and Blend" />
</p>

| Model (All Trained on Identical 3,000 Runs + Rouse GNN) | Params | **11-OOD Seg MAE** | **Core 6-OOD Seg** | **11-OOD Bond $\langle r^2\rangle$** | **Unseen Ring** *(0 in train!)* | **Unseen 4-Arm Star (`L=24`)** | **Unseen 5-Arm Star (`deg=5`)** | **`L=32` 98.3k (8× Vol)** | **`L=32` Latency** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DPSA-v2 Rouse m=64` (0-tr Dual)** | **`0.70M`** | **`0.0505`** | **`0.0273`** | `0.0265` | `0.0744` | **`0.0197`** | `0.0857` | **`0.0211`** | **`120 ms`** *(450× < MD)* |
| **`DPSA-v2 Rouse m=128` (0-tr Dual)** | **`1.95M`** | `0.0615` | `0.0350` | **`0.0232`** | `0.0967` | `0.0429` | **`0.0279`** | `0.0308` | `302 ms` |
| **`DPSA-v2 Rouse m=192` (0-tr Dual)** | **`4.73M`** | `0.0600` | `0.0377` | `0.0243` | **`0.0596`** | `0.0559` | `0.0521` | `0.0294` | `453 ms` |
| `Fair 3D-CondFlowMatch (MC=1)` | `2.33M` | `0.1023` | `0.1083` | **`0.0200`** | `0.1080` | `0.0431` | `0.1043` | `0.0359` | `430 ms` |
| `Fair 3D-CondFlowMatch (MC=8)` | `2.33M` | `0.0962` | `0.0979` | `0.0209` | `0.1067` | `0.0452` | `0.1057` | `0.0354` | `1,303 ms` |
| **`Fair 3D-CondFlowMatch (MC=16)`** | **`2.33M`** | `0.0937` | `0.0938` | `0.0204` | `0.1068` | `0.0460` | `0.1053` | `0.0368` | **`2,661 ms`** *(22× slower!)* |
| **`Long-Horizon 3D-FNO-JEPA (MLP)`** | **`2.00M`** | `0.1235` | `0.1294` | `0.0944` | `0.0748` | `0.0760` | `0.1084` | `0.1214` | `69 ms` |

---

## Core Operator Axiom & Matrix-Free Many-Body Extension

$$\frac{p_\tau(y \mid x, u)}{p_{\text{ref}}(y)} \;=\; \phi_\theta(x)^\top \, \exp\!\big(\tau \, \mathbf{Q}_\omega(u)\big) \, \psi_\eta(y)$$

1. **Zero Anti-Collapse Bandages**: Exact Binary NCE density-ratio objective — constant embeddings attain *maximum* loss (**zero EMA target encoder, zero stop-gradient, zero SIGReg**).
2. **Matrix-Free $O(G^3 m r)$ Bipartite-Channel Metzler Operator**: $Q_{\text{off}}(i\to j) = g_i B_{ij} + \sum_{k=1}^r \lambda_{ik} W_{kj}$ ($W_k = \text{softmax}(V_k) \in \Delta^{m-1}$) never materializes per-cell $m\times m$ matrices (**4.6× faster** on H100), eliminates quadratic dead zones, and preserves probability mass to **`~1e-6`** across 80 substeps on **98,304-bead** boxes.
3. **Pure Geometry Separation + Training-Free Dual Readout**: $\phi(x), \psi(y)$ encode pure local 3D geometry while molecular graphs & $3\times 3$ force fields enter strictly into $\mathbf{Q}$; any post-hoc observable $f(y)$ is read out with **zero probe training** via $\mathbf{w}_f = \mathbb{E}_{p_{\text{ref}}}[f(y)\psi(y)]$.

---

## Additional Verified Benchmarks (2D & Many-Body $2^8 \to 2^{32}$)

* **2D Controlled Double-Well (~600k params, 3,000 steps)**: `DPSA-BNCE` achieves Multi-Stage MAE **`0.0152`** & $33\times$ Boltzmann Equilibrium **`0.0449`** (`1.00 ms`) vs. `Cond-FlowMatch` (`0.0338` / `0.0884` / `115 ms`), `VICReg-JEPA+LN` (`0.1072` / `0.3587`), `Branch-JEPA+LN` (`0.2024` / `0.2540`), and `LeJEPA+LN` (`0.2313` / `0.3885`).
* **Many-Body Scaling ($2^8 \to 2^{32}$, 4.3 Billion Macrostates)**: Zero-shot Site MAE **`0.0168`** vs. `Conv-VICReg-JEPA` `0.0967` (**5.8× better**).

<p align="center">
  <img src="assets/hero_2d_bifurcation.gif" width="48%" alt="2D Bifurcation Semigroup Cloud" />
  <img src="assets/hero_3d_dpd_cycle.gif" width="49%" alt="3D PYGAMD 41,470-Bead Microphase Separation" />
</p>

---

## Honest Limitations & Domain of Validity

1. **Dissipative Physics vs. Frictionless Oscillations**: By the Dmitriev–Dynkin spectral cone theorem ($|\text{Im}(\lambda)|/|\text{Re}(\lambda)| \le \cot(\pi/d)$), finite real Metzler semigroups are naturally damped — ideal for **overdamped MD/DPD, soft matter, chemical kinetics, and stochastic control**, not frictionless waves or rigid-body millimeter robotics.
2. **Ensemble Observables vs. Atomic Coordinates**: DPSA outputs fast, differentiable ensemble statistics ($\langle\phi^2\rangle, |\nabla\phi|, \langle r^2\rangle$), not individual atomic trajectories (`.dcd/.mst`); pair with an on-demand generative decoder or PYGAMD for final top-candidate microscopic inspection.
3. **Extreme Unseen Topology Extrapolation**: On unseen 5-block alternating `A3B3A3B3A3` (4 A–B junctions, never seen in training), all three paradigms sit at `0.115–0.169` MAE — highlighting where few-shot domain fine-tuning remains necessary.

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. Open the self-contained Virtual Polymer MD Lab & WebGL2 Essay offline!
open playground/index.html

# 2. Reproduce 2D bifurcation, 33x Boltzmann extrapolation & inverse design (~1 min)
python examples/01_quickstart_2d.py

# 3. Reproduce K=8 -> K=32 (4.3 billion macrostates) zero-shot scaling (~2 min)
python examples/02_manybody_4billion.py

# 4. Stage 3 Multi-Topology Polymer Scaling (DPSA-Polymer-v1 / v2)
python examples/04_stage3_multi_topology/train_scaling.py --data_dir ./data_stage3_full --m 64
```

---

## Citation

```bibtex
@software{li2026dpsa,
  author  = {Li, Tianyi},
  title   = {{DPSA}: Learning Controlled Markov Semigroups for Stochastic Dynamics},
  year    = {2026},
  version = {0.3.0},
  url     = {https://github.com/True-Litianyi/dpsa}
}
```

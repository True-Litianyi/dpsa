# DPSA: Learning Controlled Markov Semigroups for Stochastic Dynamics

**An operator-algebraic, collapse-free probabilistic primitive — built for stochastic physics, AI virtual materials labs, and as a principled dynamics core for hybrid world models.**

> *At a 50/50 symmetry-breaking fork (50% horizontal stripes `===`, 50% vertical stripes `|||`), **JEPA** averages both into gray mush, **Diffusion** rolls slow Monte Carlo dice one trajectory at a time, and **DPSA** evolves the entire probability ledger (`50% === + 50% |||`) analytically in 1 millisecond.*

[中文文档 (README_zh.md)](README_zh.md) · **[Live Interactive Research Essay & WebGL2 Lab](https://true-litianyi.github.io/dpsa/playground/)** *(single offline HTML file with animated 50/50 paradigm explainer, WebGL2 3D polymer viewer, and live PyTorch weights!)*

<p align="center">
  <img src="assets/h100_ood_trajectories_and_odt.png" width="96%" alt="H100 DPSA-Polymer-v1 vs Armored GNN-3D-JEPA across 98,304-bead L=32 8x Volume and Unseen 4-Arm Star" />
</p>

---

## 30-Second Intuition: JEPA vs. Diffusion vs. LLM vs. DPSA

Cool a uniform polymer melt below its phase-separation threshold. Symmetry breaks spontaneously: **50% horizontal stripes (`===`)**, **50% vertical stripes (`|||`)**. How do the four major paradigms handle this?

| Paradigm | Single-Step State | Multi-Step Rollout | At a 50/50 Symmetry Fork | Ideal Niche in a Hybrid World Model |
| :--- | :--- | :--- | :--- | :--- |
| **JEPA** | Continuous vector (no simplex) | Deterministic point map | Averages branches into **gray mush** (mean collapse) | Perception, short-horizon rigid-body kinematics |
| **Diffusion / Flow** | Continuous coordinates/fields | Iterative denoising MC draw | Sharp single draw; needs 50–100× slow MC rolls for statistics | On-demand photorealistic frame / snapshot rendering |
| **LLM (Next-Token)** | Discrete vocab simplex $\Delta^{V-1}$ | Autoregressive single sampled path | Exact at 1 step; multi-step still samples non-differentiably | Language, code, symbolic reasoning & planning |
| **`DPSA` (Ours)** | **Differentiable simplex $\Delta^{m-1}$** | **Analytic semigroup $p(0)e^{tQ}$** | **Holds `50% === + 50% |||` simultaneously in 1 ms** | **Stochastic physics, virtual materials labs, inverse design** |

---

## The DPSA Axiom & Matrix-Free Many-Body Extension

DPSA directly parameterizes the **transition density ratio (Radon–Nikodym derivative)** relative to a reference distribution $p_{\text{ref}}(y)$:

$$\frac{p_\tau(y \mid x, u)}{p_{\text{ref}}(y)} \;=\; \phi_\theta(x)^\top \, \exp\!\big(\tau \, \mathbf{Q}_\omega(u)\big) \, \psi_\eta(y)$$

1. **Zero Anti-Collapse Bandages**: Trained via exact Binary NCE density-ratio estimation — constant embeddings attain *maximum* loss, not zero (**zero EMA, zero stop-gradient, zero SIGReg**).
2. **Exact Conservation & Infinite-Horizon Stability**: $\mathbf{Q}_\omega(u)$ is a valid Metzler generator ($Q_{ij}\ge 0, Q\mathbf{1}=0$), so $\exp(\tau\mathbf{Q})$ stays strictly row-stochastic forever with $\text{Re}(\lambda)\le 0$.
3. **Zero-Shot Multi-Stage Protocol Composition & Training-Free Dual Readout**: Trained *only* on single-stage constant controls, arbitrary multi-stage schedules compose algebraically via $\prod_k \exp(\tau_k \mathbf{Q}(u_k))$; any post-hoc observable $f(y)$ is read out via one dot product $\mathbf{w}_f = \mathbb{E}_{p_{\text{ref}}}[f(y)\psi(y)]$ with **zero probe training**.
4. **NEW in v0.2.0 — Matrix-Free $O(G^3 m r)$ Bipartite-Channel Metzler Operator + Pure Geometry Separation**:
   - **Pure Geometry Separation**: $\phi(x),\psi(y)$ observe *only* local 3D geometric fields (never static recipe labels, preventing NCE shortcut islands and cutting unseen-formula MAE by **4.5–4.9×**); arbitrary molecular bond graphs and $3\times 3$ interaction matrices enter *exclusively* into $\mathbf{Q}$ via a 3-layer GNN (`PolymerGraphEncoder`).
   - **Dead-Zone-Free $O(G^3 m r)$ Bipartite Factorization**:
     $$Q_{\text{off}}(i\to j) = g_i B_{ij} + \sum_{k=1}^{r} \lambda_{ik} W_{kj}, \quad W_k = \text{softmax}(V_k) \in \Delta^{m-1}$$
     Never materializes per-cell $m\times m$ matrices (**4.6× faster** on H100), eliminates quadratic softplus dead zones, and preserves probability mass to **$2.15\times 10^{-6}$** across 80 substeps on **98,304-bead (`L=32`)** boxes!

---

## Verified Experimental Results

### 1. NEW in v0.2.0 — Stage 3 Full (`DPSA-Polymer-v1`): 9 Polymer Topologies & 98,304-Bead 8× Volume Scaling (H100)
Simulated **3,024 real 3D `PYGAMD v1.5.1` trajectories** across 6 acyclic training families (`AB`, `ABA`, `ABC`, `3-arm Star`, `Comb`, `AB+Solvent`, all trained *only* in $L=16$ constant-$\alpha$ runs), tested **zero-shot** on 7 unseen OOD suites against a parameter- & GNN-matched collapse-free deterministic **`Armored GNN-3D-JEPA`** (`2.00M` params, circular 3D ResNet + identical GNN + `LayerNorm` + EMA + VICReg `eff_rank=24.6/64` + 4-step rollout + supervised MLP probes):

<p align="center">
  <img src="assets/h100_3axis_scaling_laws.png" width="96%" alt="H100 3-Axis Scaling Laws and Breakdown" />
</p>

| Zero-Shot OOD Benchmark (Never Seen in Training) | **`DPSA m=192` (`4.73M`, 0-tr Dual)** | **`DPSA m=64` (`0.70M`, 0-tr Dual)** | `Armored GNN-3D-JEPA` (`2.00M`, MLP) | DPSA Gain |
| :--- | :---: | :---: | :---: | :---: |
| **Zero-Shot 8× Vol `L=32` (98,304 beads) NormSeg** | **`0.0179`** *(511 ms)* | **`0.0255`** *(120 ms — **451× faster than MD**)* | `0.1587` | **8.9×** |
| **Zero-Shot 8× Vol `L=32` True Covalent Bond $\langle r^2\rangle$** | **`0.0106`** | `0.0311` | `0.0600` *(diverges)* | **5.7×** |
| **Unseen 4-Arm Star `L=16` / `L=24` (41.5k beads)** | **`0.0254` / `0.0298`** | `0.0482` / `0.0527` | `0.1054` / `0.1007` | **3.4–4.2×** |
| **Unseen 3-Component `ABC N=13` (`L=16`, Seg / Bond)** | **`0.0268` / `0.0087`** | `0.0284` / `0.0457` | `0.2103` / `0.0867` | **7.8× / 10×** |
| **Zero-Shot 3-Component `ABC` (`L=24`, 41.5k beads)** | `0.0517` | **`0.0355`** | `0.1663` | **3.2–4.7×** |
| **Unseen Homopolymer Blend `A5B5 + B5` (`L=16`)** | `0.0397` | **`0.0185`** | `0.2085` | **5.3–11.3×** |
| **6-Suite Acyclic OOD Mean (NormSeg / Bond $\langle r^2\rangle$)** | **`0.0319` / `0.0320`** | `0.0348` / `0.0351` | `0.1583` / `0.0746` | **5.0× / 2.3×** |

* **Capacity Scaling (Axis 2)**: On unseen 4-Arm Star (`L=24`, 41.5k beads), MAE drops monotonically with simplex rank: `m=32 (0.26M): 0.0552` → `m=64 (0.70M): 0.0527` → **`m=192 (4.73M): 0.0298`**; 6-OOD mean improves `0.0429 → 0.0348 → 0.0319`.
* **Honest Cyclic Ring Ablation & Scope Note**: All 3,000 training topologies are acyclic trees, so the binary `has_cycle` input column received zero gradient during training and injected random-init noise on unseen `Cyclic Ring A6B6` (`m=192` raw MAE `0.2619`). Zeroing that untrained column with zero retraining drops Ring MAE to **`0.1597`** and restores the melt phase (`0.052` vs `0.026` GT), leaving the pure linear-vs-ring conformational entropy shift. Also note that `Armored GNN-3D-JEPA` is a domain- and parameter-matched deterministic 3D-JEPA (4-step rollout training, not a 1B video-pretrained V-JEPA 2 or 3D Latent Flow Matching model); continuous **Graph Laplacian Rouse spectral features** + **3D Latent Flow Matching Pareto benchmarks** are prepared for `v0.3.0`.

### 2. 2D Controlled Stochastic Double-Well (Strictly ~600k Params, 3,000 Steps)

| Model (All ~600k Params, 3,000 Steps) | Params | Anti-Collapse / Readout | Multi-Stage MAE (↓) | $33\times$ Boltzmann Eq MAE (↓) | $33\times$ Rollout Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`DPSA-BNCE` (Ours)** | **`596k`** | **None / 0-Training Dual** | **`0.0152`** | **`0.0449`** (`InfoNCE`: **`0.0378`**) | **`1.00 ms`** |
| `Cond-FlowMatch` (Generative ODE) | `599k` | Flow Matching / Direct MC | `0.0338` (2.2× worse) | `0.0884` (2.0× worse) | `115.2 ms` (**115× slower**) |
| `VICReg-JEPA-Large + LN` | `627k` | VICReg + LN / MLP Probe | `0.1072` (7.1× worse) | `0.3587` (8.0× worse) | `6.98 ms` |
| `Branch-JEPA-Large + LN` (2026) | `636k` | Energy Score + LN / MLP | `0.2024` (13× worse) | `0.2540` (5.7× worse) | `9.29 ms` |
| `LeJEPA-Large + LN` | `627k` | SIGReg + LN / MLP Probe | `0.2313` (15× worse) | `0.3885` (8.7× worse) | `7.04 ms` |
| `Unconstrained Bilinear` (Ablation) | `596k` | None / 0-Training Dual | `0.0309` | **`217.0` (Exploded!)** | `1.00 ms` |

### 3. Many-Body Scaling ($2^8 \to 2^{32}$, 4.3 Billion Macrostates) & Single-Formula 3D DPD (`L=16 → L=24`, 41.5k Beads)
* **1D Ising / Double-Well Lattice**: Trained only on $K=8$, zero-shot on $K=32$ (**4.3B macrostates**): Site MAE **`0.0168`** vs `Conv-VICReg-JEPA` `0.0967` (**5.8× better**).
* **Single-Formula 3D A5B5 DPD (~800k Params, 4,000 Steps)**: Across all 6 unseen protocols (`L=16` & `L=24` 41.5k beads), `3D-Coupled-DPSA` achieves Segregation MAE **`0.0125–0.0253`** vs `Armored 3D-JEPA+LN+4-Step+MLP` **`0.1602–0.2976`** (**10–22× better**) and Covalent Bond $\langle r^2\rangle$ MAE **`0.0041–0.0092`** vs `0.0073–0.0194` (**1.7–2.5× better**).

<p align="center">
  <img src="assets/hero_2d_bifurcation.gif" width="48%" alt="2D Bifurcation Semigroup Cloud" />
  <img src="assets/hero_3d_dpd_cycle.gif" width="49%" alt="3D PYGAMD 41,470-Bead Microphase Separation" />
</p>

---

## Honest Limitations & Domain of Validity

1. **Dissipative Physics vs. Frictionless Oscillations**: By the Dmitriev–Dynkin eigenvalue cone theorem ($|\text{Im}(\lambda)|/|\text{Re}(\lambda)| \le \cot(\pi/d)$), finite real Metzler generators are naturally damped—ideal for **overdamped MD/DPD, soft matter, chemical kinetics, and stochastic control**, not frictionless orbital mechanics or undamped waves.
2. **Rigid-Body Robotics vs. Virtual Physics Labs**: High-precision continuous 30-DoF rigid-body pose control requires millimeter geometry rather than simplex mixtures; DPSA's natural strength is **ensemble expectations, phase diagrams, deformable/contact-rich uncertainty, and differentiable inverse design** (or acting as the probabilistic dynamics core inside a hybrid world model).
3. **Unseen Cyclic Graph Extrapolation**: Tree-only training lacks cycle entropy supervision (addressed in `v0.3.0` via continuous Graph Laplacian Rouse spectra).

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. Open the self-contained interactive essay & WebGL2 playground offline
open playground/index.html

# 2. Reproduce 2D bifurcation, 33x Boltzmann extrapolation & inverse design (~1 min on GPU)
python examples/01_quickstart_2d.py

# 3. Reproduce K=8 -> K=32 (4.3 billion macrostates) zero-shot scaling (~2 min on GPU)
python examples/02_manybody_4billion.py

# 4. Stage 3 Multi-Topology Polymer Scaling (DPSA-Polymer-v1)
python examples/04_stage3_multi_topology/train_scaling.py --data_dir ./data_stage3_full --m 192
```

---

## Citation

```bibtex
@software{li2026dpsa,
  author  = {Li, Tianyi},
  title   = {{DPSA}: Learning Controlled Markov Semigroups for Stochastic Dynamics},
  year    = {2026},
  version = {0.2.0},
  url     = {https://github.com/True-Litianyi/dpsa}
}
```

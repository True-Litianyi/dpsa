# DPSA: Learning Controlled Markov Semigroups for Stochastic Dynamics

**An operator-algebraic, collapse-free dynamical primitive — built for stochastic physics, molecular dynamics, and as a principled foundation for physics-grounded world models.**

> *Instead of reconstructing noisy microscopic coordinates (Diffusion / Flow) or patching self-referential latent point-prediction collapse (JEPA), DPSA directly learns the **controlled continuous-time Markov transition density ratio** via a strictly positive, normalized operator semigroup.*

[中文文档 (README_zh.md)](README_zh.md) · **[Live Interactive Research Essay & WebGL2 Lab](https://true-litianyi.github.io/dpsa/playground/)** (single file, zero backend — or open `playground/index.html` offline)

<p align="center">
  <img src="assets/hero_2d_bifurcation.gif" width="48%" alt="2D Bifurcation Semigroup Cloud" />
  <img src="assets/hero_3d_dpd_cycle.gif" width="49%" alt="3D PYGAMD 41,470-Bead Microphase Separation" />
</p>

---

## Motivation: From Point Prediction to Controlled Transition Operators

Most learned dynamical surrogates and world-model backbones fall into two families:
1. **Generative (Diffusion / Autoregressive)**: Predicts raw microscopic coordinates/pixels $p_\tau(y \mid x, u)$. Wastes capacity on unpredictable thermal noise and breaks across macro timescales.
2. **JEPA (I/V/LeJEPA, VICReg, Branch-JEPA)**: Invents an embedding $E(x)$ and minimizes self-referential point prediction error $\|P(E(x), u) - E(y)\|^2$. Because $E \equiv \text{const}$ achieves zero prediction error, JEPA requires continual anti-collapse bandages (EMA, stop-gradient, SIGReg isotropic-Gaussian distortion) and collapses stochastic bifurcations into nonexistent mean states.

### The DPSA Axiom (One Line of Operator Algebra)
DPSA directly parameterizes the **transition density ratio (Radon–Nikodym derivative / Green's function)** relative to a reference distribution $p_{\text{ref}}(y)$:

$$\frac{p_\tau(y \mid x, u)}{p_{\text{ref}}(y)} \;=\; \phi_\theta(x)^\top \, \exp\!\big(\tau \, \mathbf{Q}_\omega(u)\big) \, \psi_\eta(y)$$

* **$\phi_\theta(x) \in \Delta^{d-1}$**: Probability distribution over $d$ emergent macrostates (Softmax simplex).
* **$\mathbf{Q}_\omega(u) \in \mathbb{R}^{d \times d}$**: Valid **Metzler Q-matrix** (off-diagonals $\ge 0$, row sums $= 0$) conditioned on experimental controls $u$ (temperature, field, interaction $\alpha_{AB}$, etc.).
* **$\psi_\eta(y) \in \mathbb{R}_+^d$**: Non-negative dual basis normalized so $\mathbb{E}_{p_{\text{ref}}}[\psi(y)] = \mathbf{1}$.

### 4 Mathematical Properties You Get *For Free*
1. **Zero Anti-Collapse Bandages**: Trained via exact Binary NCE density-ratio estimation — constant embeddings yield *maximum* loss, not zero. **No EMA, no Stop-Gradient, no SIGReg.**
2. **Guaranteed Non-Negativity & Infinite-Horizon Stability**: $\exp(\tau \mathbf{Q}(u))$ is strictly row-stochastic with $\text{Re}(\lambda) \le 0$. Rollouts **never explode** even at $33\times$ training horizon.
3. **Zero-Shot Multi-Stage Experimental Protocols**: Trained *only* on single-stage constant controls, arbitrary unseen multi-stage protocols compose algebraically via $\prod_k \exp(\tau_k \mathbf{Q}(u_k))$ — and are fully differentiable for **inverse experimental design**.
4. **Training-Free Functional Dual Readout**: For *any* unseen observable $f(y)$ invented after training, compute $\mathbf{w}_f = \mathbb{E}_{p_{\text{ref}}}[f(y)\psi(y)]$ in one line (zero gradient descent!) to get $\mathbb{E}[f(Y) \mid x, \text{protocol}] = \phi(x)^\top \mathbf{P}_{\text{protocol}} \mathbf{w}_f$.

### Breaking the Combinatorial Many-Body Wall (`CoupledSimplex1D` / `CoupledSimplex3D`)
For spatially extended many-body systems ($m^K$ macrostates), DPSA generalizes to a **Coupled-Simplex Master Equation** where each local patch/edge $k$ maintains a tiny simplex $\mathbf{p}^{(k)} \in \Delta^{m-1}$ coupled to its spatial neighbors via an exact $O(K m^2)$ bounded-rate stochastic step $\mathbf{p} \leftarrow \mathbf{p} + \Delta t (\mathbf{p}\mathbf{Q}_{\text{loc}})$ — enabling **zero-shot system-size extrapolation** ($2^8 \to 2^{32}$ macrostates, and 3D MD box $L=16 \to L=24$).

---

## Verified Experimental Results (All Runnable on a Single RTX 4090)

### 1. 2D Controlled Stochastic Double-Well (Strictly Parameter- & Step-Matched Fair Benchmark!)
All models matched at **~600k parameters** and **3,000 training steps** on identical single-stage constant $(h, T)$ data ($\tau \le 1.5$), with LayerNorm added to all JEPA baselines and a real **Conditional Flow Matching (Generative)** baseline included. Evaluated on 6 unseen multi-stage protocols $\times$ 4 unseen observables and $33\times$ extrapolation ($\tau = 50$) to exact analytical Boltzmann equilibrium:

| Model (All ~600k Params, 3,000 Steps) | Params | Anti-Collapse / Readout | Multi-Stage MAE (↓) | $33\times$ Boltzmann Eq MAE (↓) | $33\times$ Rollout Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`DPSA-BNCE` (Ours)** | **`596k`** | **None / 0-Training Dual** | **`0.0152`** | **`0.0449`** (`InfoNCE`: **`0.0378`**) | **`1.00 ms`** |
| `Cond-FlowMatch` (Generative ODE) | `599k` | Flow Matching / Direct MC | `0.0338` (2.2× worse) | `0.0884` (2.0× worse) | `115.2 ms` (**115× slower**) |
| `VICReg-JEPA-Large + LN` | `627k` | VICReg + LN / MLP Probe | `0.1072` (7.1× worse) | `0.3587` (8.0× worse) | `6.98 ms` |
| `Branch-JEPA-Large + LN` (2026) | `636k` | Energy Score + LN / MLP | `0.2024` (13× worse) | `0.2540` (5.7× worse) | `9.29 ms` |
| `LeJEPA-Large + LN` | `627k` | SIGReg + LN / MLP Probe | `0.2313` (15× worse) | `0.3885` (8.7× worse) | `7.04 ms` |
| `Unconstrained Bilinear` (Ablation) | `596k` | None / 0-Training Dual | `0.0309` | **`217.0` (Exploded!)** | `1.00 ms` |

* **Differentiable Inverse Design (2.2s)**: Backpropagating through $\exp(\tau\mathbf{Q}(u))$ boosts real SDE barrier-crossing yield **$14\times$** (`2.39% → 33.85%`, predicted `32.35%`).

### 2. Many-Body Scaling: Zero-Shot $2^8 \to 2^{32}$ (4.3 Billion Macrostates!)
Trained ONLY on $K=8$ coupled ferromagnetic double-wells ($J=0.35$) in 87 seconds:

| Benchmark | Model | Site MAE (↓) | 2-Body Corr MAE (↓) | Defect Density MAE (↓) |
| :--- | :--- | :---: | :---: | :---: |
| $K=8$ Domain Wall (2-Stage) | `Conv-VICReg-JEPA + MLP` | `0.0496` | `0.1066` | `0.0651` |
| | **`CoupledSimplex1D (BBGKY-2)`** | **`0.0091`** | **`0.0326`** | **`0.0129`** |
| **Zero-Shot $K=8 \to 16$ ($2^{16}$ states)** | `Conv-VICReg-JEPA + MLP` | `0.0715` | `0.1663` | `0.0891` |
| | **`CoupledSimplex1D (BBGKY-2)`** | **`0.0121`** (`1-body`: `0.0053`) | **`0.0438`** | **`0.0201`** |
| **Zero-Shot $K=8 \to 32$ (4.3B states!)** | `Conv-VICReg-JEPA + MLP` | `0.0967` | `0.2118` | `0.1207` |
| | **`CoupledSimplex1D (BBGKY-2)`** | **`0.0168`** (`1-body`: `0.0133`) | **`0.0826`** | **`0.0269`** |

### 3. Real 3D Molecular Dynamics (`PYGAMD v1.5.1` A5B5 Diblock Copolymer DPD — Parameter- & Step-Matched Fair Benchmark!)
Trained ONLY on $L=16$ (**12,290 beads**) constant-$\alpha_{AB}$ runs for **4,000 steps** at **exact parameter parity (~800k params)**:
* **`3D-Coupled-DPSA` (`802k` params)**: ZERO anti-collapse regularizers, ZERO probe training.
* **`Armored 3D-JEPA-Large+LN+Rollout` (`787k` params, `C=56`)**: Equipped with `LayerNorm` stabilization (never explodes to `NaN`!), **explicit 4-step autoregressive rollout loss** during training, `VICReg` (`eff_rank = 33.0/56`), AND **supervised MLP probes** trained directly on ground-truth MD observables.

> **Key Physical Discovery**: Even when armored with `LayerNorm` + `4-step rollout training` + `800k params` (so it never explodes), deterministic latent point-prediction JEPA still fails on 3D spontaneous symmetry breaking (`Segregation MAE = 0.16–0.30`, **10–20× worse than DPSA**) because MSE-optimal prediction over random lamellar orientations collapses toward the uniform gray melt mean!

<p align="center">
  <img src="assets/dpsa_3d_dpd_results.png" width="96%" alt="3D DPD Fair Benchmark Results" />
</p>

| Real 3D DPD Benchmark (~800k Params, 4,000 Steps) | Model | Segregation $\langle\phi^2\rangle$ MAE | Interface $\|\nabla\phi\|$ MAE | True Covalent Bond $\langle r_b^2\rangle$ MAE | Bond Align $S_{\text{bond}}$ MAE |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `L=16` Quench → Melt ($\alpha=52\to 26$) | **`3D-Coupled-DPSA` (0-tr)** | **`0.0154`** | **`0.0093`** | **`0.0078`** | **`0.0019`** |
| | `3D-JEPA+LN+Rollout+MLP` | `0.1602` (10× worse) | `0.0861` (9×) | `0.0194` (2.5×) | `0.0053` |
| `L=16` Anneal → Quench ($38\to 54$) | **`3D-Coupled-DPSA` (0-tr)** | **`0.0125`** | **`0.0065`** | **`0.0041`** | **`0.0010`** |
| | `3D-JEPA+LN+Rollout+MLP` | `0.2761` (22× worse) | `0.1553` (24×) | `0.0078` (1.9×) | `0.0059` |
| `L=16` 3-Stage Cycle ($56\to 31\to 48$) | **`3D-Coupled-DPSA` (0-tr)** | **`0.0164`** | **`0.0065`** | **`0.0092`** | **`0.0018`** |
| | `3D-JEPA+LN+Rollout+MLP` | `0.2515` (15× worse) | `0.1425` (22×) | `0.0160` (1.7×) | `0.0054` |
| `L=16` Extreme 45k Steps ($2.25\times$) | **`3D-Coupled-DPSA` (0-tr)** | **`0.0253`** | **`0.0081`** | **`0.0077`** | **`0.0016`** |
| | `3D-JEPA+LN+Rollout+MLP` | `0.2976` (12× worse) | `0.1506` (19×) | `0.0158` (2.1×) | `0.0039` |
| **Zero-Shot `L=24` (41.5k beads) Anneal→Quench** | **`3D-Coupled-DPSA` (0-tr)** | **`0.0139`** | **`0.0063`** | **`0.0044`** | **`0.0010`** |
| | `3D-JEPA+LN+Rollout+MLP` | `0.2717` (20× worse) | `0.1536` (24×) | `0.0073` (1.7×) | `0.0054` |
| **Zero-Shot `L=24` (41.5k beads) 3-Stage Cycle** | **`3D-Coupled-DPSA` (0-tr)** | **`0.0165`** | **`0.0067`** | **`0.0082`** | **`0.0015`** |
| | `3D-JEPA+LN+Rollout+MLP` | `0.2449` (15× worse) | `0.1417` (21×) | `0.0154` (1.9×) | `0.0052` |

---

## Honest Limitations & Domain of Validity

We actively stress-tested DPSA to find where it breaks:
1. **Dissipative Physics vs Frictionless Coherent Oscillations**: By the Dmitriev–Dynkin eigenvalue cone theorem, a finite $d$-state classical Metzler Q-matrix has $|\text{Im}(\lambda)|/|\text{Re}(\lambda)| \le \cot(\pi/d)$, inducing numerical damping on undamped high-Q rotations (on a fast rotating vortex $\Omega=2.5, \tau=3.0$, $L_2$ error decays monotonically with $d=16\to 128$ from `0.506` to `0.306`, but does not vanish). **DPSA is ideal for dissipative, diffusive, thermal, phase-transition, and stochastic control systems (MD, DPD, soft matter, chemical kinetics), not frictionless orbital/wave mechanics.**
2. **Reference Measure Support**: $p_{\text{ref}}(y)$ should pool states across early/mid/late regimes so density ratios $p_\tau / p_{\text{ref}}$ remain well-supported.
3. **Macro-Step Regime & Low-SNR Microscopic Fluctuations**: Best suited for mesoscale/macro lag times where thermal fluctuations smooth out microscopic collisions. For intensive microscopic quantities measured on very small local cells (e.g., covalent bond stretch $\langle r_b^2\rangle$ over ~21 bonds/cell, where single-cell thermal shot noise $\sigma=0.134$ is $8\times$ larger than the macroscopic signal std $0.017$), unsupervised cell-level density ratios exhibit modest Bayesian shrinkage near subtle non-monotonic dips (such as the $\alpha=31$ order-disorder coil contraction) while still achieving `0.0041–0.0082` MAE (2–4× better than supervised `3D-VICReg-JEPA`).

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. Open the interactive browser playground (zero backend required!)
open playground/index.html

# 2. Reproduce 2D bifurcation, 33x Boltzmann extrapolation & inverse design (~1 min on GPU)
python examples/01_quickstart_2d.py

# 3. Reproduce K=8 -> K=32 (4.3 billion macrostates) zero-shot scaling (~2 min on GPU)
python examples/02_manybody_4billion.py

# 4. Real 3D Molecular Dynamics (requires PYGAMD v1.5.1 + CuPy)
python examples/03_real_3d_dpd/generate_data.py --data_dir ./data_3d_dpd --n_train 100
python examples/03_real_3d_dpd/train_3d.py --data_dir ./data_3d_dpd
```

---

## Citation

If you build upon DPSA, the Coupled-Simplex Master Equation, or our benchmarks in academic work, please cite:

```bibtex
@software{li2026dpsa,
  author  = {Li, Tianyi},
  title   = {{DPSA}: Learning Controlled Markov Semigroups for Stochastic Dynamics},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/True-Litianyi/dpsa}
}
```

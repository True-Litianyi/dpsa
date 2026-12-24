# Dual-Propagator Semigroup Architecture (DPSA): Controlled Continuous-Time Markov Semigroups for Stochastic Molecular Dynamics & Hybrid World Models

**Technical Report (`v0.4.0`)** · Author: Tianyi Li · Repository: [github.com/True-Litianyi/dpsa](https://github.com/True-Litianyi/dpsa) · Interactive 3D Lab: [true-litianyi.github.io/dpsa/playground](https://true-litianyi.github.io/dpsa/playground/)

---

## Abstract

Deterministic latent world models (such as JEPA) provably collapse toward conditional expectations across multimodal symmetry-breaking forks in stochastic physical systems, while iterative generative samplers (diffusion and flow matching) pay heavy Monte Carlo and autoregressive rollout costs to estimate free-energy landscapes and multi-timescale kinetics. We introduce the **Dual-Propagator Semigroup Architecture (DPSA)**, an operator-algebraic probabilistic primitive that represents physical states as continuous simplex densities $p(t) \in \Delta^{m-1}$ and evolves them analytically under a control-conditioned continuous-time **Metzler Markov semigroup** $\exp(\tau Q_\omega(u))$, trained via exact contrastive density-ratio estimation with zero anti-collapse heuristics (no EMA target encoder, no stop-gradient, no variance/covariance penalties).

We establish three theoretical foundations—(1) exact zero-training dual observable readout under shared-geometry separation, (2) a parameter-free **Colored-Laplacian Graph-RPA Susceptibility Theorem** generalizing polymer microphase driving forces across arbitrary covalent graphs, and (3) tight empirical saturation of the **Dmitriev–Dynkin Spectral Cone Theorem** across 48 oscillatory regimes—and validate DPSA across **two distinct physical scales**:

1. **Mesoscale 3D Polymer Self-Assembly (`PYGAMD v1.5.1`, 3,000 training runs, 11 zero-shot OOD suites up to 98,304 beads)**:
   - On identical `704k`-parameter Graph-RPA encoders, removing DPSA's Metzler simplex constraint (`Controlled Koopman`) degrades 11-OOD error by **2.22×** (`0.0504 → 0.1120`, **5.2×** worse on unseen dendrimers) and incurs `2.7%` unphysical negative-variance violations.
   - Dual-Scale `DPSA-v3.1` pushes native `m=64` 11-OOD error to **`0.0467–0.0497`** (**`0.0089`** on zero-shot unseen cyclic rings with 0 rings in training).
   - Pairing frozen DPSA with a **single-shot 12-step 3D Conditional OT-Flow Decoder (`DPSA-Hybrid-v3RPA`)** generates full-resolution 3D microstructures and radial SAXS $S(q)$ spectra at **`0.0358` 11-OOD Seg MAE** (`L=32` 98,304 beads: **`0.0063` in `81.8 ms`**) — **2.6× more accurate and 32.5× faster** than autoregressive `Fair 3D-CFM (MC=16)` (`0.0937`, `2,661 ms`), and **660× faster** than GPU MD.
   - Differentiating directly through the continuous-time semigroup designs 3-stage thermal annealing protocols for unseen cyclic rings, pentablocks, and 5-arm stars in **`~2.1 s`**, physically verified in closed-loop 3D `PYGAMD` MD (`0.0185–0.0323` full-trajectory MAE).
2. **All-Atom Protein Conformational Dynamics (Microsoft Research `Timewarp 2AA-complete` & `4AA-large`, OpenMM AMBER14)**:
   - On **40 zero-shot unseen `2AA` peptides** (49 ns MD, 5× lag extrapolation to 5 ns) across **3 independent random seeds**, `DPSA-Bio` (`687k` params, **`7.7 ms`**) achieves **`JSD = 0.0124 ± 0.0006`** and **2D Ramachandran Free Energy $\Delta G$ MAE = `0.968 ± 0.015 kJ/mol` (`0.23 kcal/mol`, well below chemical accuracy)** with exact probability conservation (`~2.5e-7`) and Chapman–Kolmogorov error `~1.5e-13`.
   - Under matched data and compute, `DPSA-Bio` outperforms `2.9×`-larger **`AdaLN-DiT FlowMatch (2.0M, MC=32)`** (`1.056 ± 0.017 kJ/mol`, `191 ms` — **24.8× faster**), **`ITO-DDPM (NeurIPS 2023, 2.0M, MC=32)`** (`1.551 ± 0.079 kJ/mol`, `285 ms` — **37.0× faster**), **`VAMPNet (Nature Comm., VAMP-2)`** (`JSD = 0.0346`, `1.476 kJ/mol` — **2.8× better JSD**), **`Bio-Koopman`** (`8.38 kJ/mol`, `25%` negative probabilities), and **`Bio-JEPA`** (`17.61 kJ/mol`, collapsed into the steric barrier).
   - Paired with a single-shot 12-step conformer decoder (`DPSA-Bio-Hybrid`), DPSA generates full 34D SE(3)-invariant backbone conformers with **`0.015 Å`** mean heavy-atom pairwise distance error and zero autoregressive hops at 5 ns.
   - On **16 official unseen `4AA-large/test` tetrapeptides** (`100 ns` OpenMM MD, **20× lag extrapolation to 20 ns**), `DPSA-Bio` reaches **`TICA JSD = 0.0451`** (`ΔG = 2.66 kJ/mol`), 3-plane Ramachandran **`ΔG = 1.80 kJ/mol`**, and zero-training unseen folding $R_g$ error of **`0.20 Å`** in **`12.4 ms`** (beating `VAMPNet` by **2.1×–2.6×** across TICA, Ramachandran, and 20 ns kinetics); and our linear-scaling **`CoupledResidueGraphDPSA`** ($O(L \cdot m \cdot r)$) validates factorized scaling for longer proteins.

---

## 1. Mathematical Formulation & Theoretical Foundations

### 1.1 Dual-Propagator Density-Ratio Axiom

Let $(X_t)_{t \ge 0}$ be a controlled continuous-time Markov process on state space $\mathcal{X}$ governed by external control/chemistry $u \in \mathcal{U}$ (polymer topology + $3\times 3$ DPD interaction matrix, or amino-acid sequence). DPSA factorizes the transition density ratio relative to a global reference marginal $\bar{\pi}(y)$ as:

$$\frac{p_\tau(y \mid x, u)}{\bar{\pi}(y)} \;=\; \phi_\theta(x)^\top \, \exp\!\big(\tau \, \mathbf{Q}_\omega(u)\big) \, \psi_\eta(y), \qquad \phi_\theta(x) \in \Delta^{m-1},\quad \psi_\eta(y) \in \mathbb{R}_{>0}^m$$

where $\mathbf{Q}_\omega(u) \in \mathbb{R}^{m \times m}$ is constrained to be an **exact Metzler Markov generator**:
$$Q_{ij}(u) \ge 0 \;\; (\forall i \ne j), \qquad Q_{ii}(u) = -\sum_{j \ne i} Q_{ij}(u).$$

By Perron–Frobenius / Hille–Yosida semigroup theory, for **every** $\tau \ge 0$ and **every** control $u$:
1. **Exact Positivity & Probability Conservation**: $\mathbf{P}(\tau; u) = \exp(\tau \mathbf{Q}_\omega(u))$ is strictly row-stochastic ($\mathbf{P}_{ij} \ge 0$, $\sum_j \mathbf{P}_{ij} = 1$).
2. **Exact Chapman–Kolmogorov Semigroup Composition**: $\mathbf{P}(\tau_1; u)\mathbf{P}(\tau_2; u) = \mathbf{P}(\tau_1 + \tau_2; u)$ holds to floating-point precision (`~1e-13`), enabling exact arbitrary-horizon extrapolation and piecewise-constant multi-stage thermal/chemical protocols $\prod_k \exp(\Delta t_k \mathbf{Q}_\omega(u_k))$.
3. **Collapse-Free Contrastive Objective**: Training with exact Binary Noise-Contrastive Estimation (BNCE) against reference negatives $y_j \sim \bar{\pi}$ has unique Bayes optimum $K(x, y; u, \tau) = p_\tau(y \mid x, u)/\bar{\pi}(y)$. Constant embeddings achieve *maximum* risk, eliminating EMA target encoders, stop-gradients, and VICReg/SIGReg penalties.

### 1.2 Proposition 1 (Shared-Geometry Zero-Training Dual Readout)

**Requirement (Zero Control Leakage)**: State encoders $\phi_\theta(x)$ and $\psi_\eta(y)$ MUST depend strictly on physical state geometry ($x, y$) with **zero dependence on control/sequence identity $u$**. Under this separation, for *any* post-hoc observable $h: \mathcal{X} \to \mathbb{R}^d$ (never seen during dynamics training) and *any* unseen sequence/chemistry $u$:

$$\mathbb{E}_{y \sim p_\tau(\cdot \mid x, u)}[h(y)] \;=\; \int_{\mathcal{X}} h(y)\,\frac{p_\tau(y \mid x, u)}{\bar{\pi}(y)}\,\bar{\pi}(y)\,dy \;=\; \big(\phi_\theta(x)^\top e^{\tau \mathbf{Q}_\omega(u)}\big)\,\mathbf{w}_h, \qquad \mathbf{w}_h = \mathbb{E}_{y \sim \bar{\pi}}\!\big[\psi_\eta(y)\,h(y)\big].$$

*Empirical Diagnostic*: In our initial all-atom protein ablation, passing sequence embedding $u$ into $\phi(x,u), \psi(y,u)$ allowed $m=128$ states to memorize the 120 training peptide IDs (`JSD = 0.0628`, `KinStay = 0.1243`). Enforcing strict geometry separation immediately slashed zero-shot error by **4.1×–4.5×** (`JSD = 0.0110`, `ΔG = 0.883 kJ/mol`, `KinStay = 0.0239`).

### 1.3 Proposition 2 (Colored-Laplacian Graph-RPA Susceptibility Theorem)

For any covalent polymer architecture $G = (V, E)$ with unnormalized Graph Laplacian $L(G) = D - A$, Moore–Penrose pseudoinverse $L^+(G)$, and centered species indicators $\delta_s(i) = \mathbf{1}[\text{type}(i)=s] - f_s$, the exact parameter-free effective diblock microphase susceptibility length between species $(s, t)$ is:

$$N_{\text{RPA}}^{(s,t)}(G) \;=\; \sqrt{\frac{12}{V}\,\frac{\max\!\big(0,\; -\delta_s^\top L^+(G)\,\delta_t\big)}{\max(f_s f_t,\, 10^{-4})}}.$$

This single closed-form spectral invariant unifies branching, cyclization, and multi-block alternation without trainable parameters:
- Linear Diblock `A6B6`: $N_{\text{RPA}} = 12.08$
- Triblock `A3B6A3` vs. Cyclic Ring `A6B6`: **$6.16$ vs. $6.16$** (exact Marko–Witten / Rouse–Kirchhoff equivalence!)
- Alternating 5-Block `A3B3A3B3A3`: $4.47$ (resolving the alternating-junction blindspot)
- Gen-2 Hierarchical Dendrimer `A4B12`: $3.94$

Combining $N_{\text{RPA}}^{(s,t)}$ (microphase instability scale) with $N_{\text{Rouse}} = N \cdot g_{\text{topo}} \cdot f_{\text{mol}}$ (kinetic diffusion & homopolymer blend dilution scale) yields our Dual-Scale `DPSA-v3.1` representation.

### 1.4 Proposition 3 (Dmitriev–Dynkin Spectral Cone — Fundamental Domain Boundary)

Any real $m\times m$ Metzler generator $\mathbf{Q}$ obeys the **Dmitriev–Dynkin spectral cone constraint**:
$$\max_{\lambda \in \sigma(\mathbf{Q})\setminus\{0\}} \frac{|\operatorname{Im}\lambda|}{|\operatorname{Re}\lambda|} \;\le\; \tan\!\left(\frac{\pi}{2} - \frac{\pi}{m}\right) = \cot\!\left(\frac{\pi}{m}\right).$$

We verified this bound quantitatively across 48 runs spanning $m \in \{3, 4, 6, 8, 12, 16, 24, 32\}$ and target oscillatory ratios $\omega/D \in \{0.5, 2.0, 4.0, 8.0\}$. All 48/48 learned generators strictly obey the analytical ceiling and tightly saturate it to `99.9%` (`m=3: 0.577/0.577`, `m=4: 0.999/1.000`, `m=6: 1.726/1.732`, `m=8: 2.411/2.414`, `m=12: 3.580/3.732`), with long-horizon oscillatory phase error dropping sharply once $\cot(\pi/m) > \omega/D$. This establishes DPSA's exact physical domain of validity: **thermal/overdamped stochastic dynamics (MD, DPD, chemical kinetics, soft matter)** rather than frictionless Hamiltonian waves or rigid-body collision mechanics.

<p align="center">
  <img src="assets/battle1_dmitriev_dynkin_cone.png" width="96%" alt="Quantitative Verification of Proposition 3: Dmitriev-Dynkin Spectral Cone Saturation" />
</p>

---

## 2. Domain I: Mesoscale 3D Polymer Self-Assembly (`PYGAMD v1.5.1`)

### 2.1 Matrix-Free Coupled-Cell Semigroup & Single-Shot 3D Hybrid Decoder

For 3D periodic simulation boxes ($G^3$ cells, $L \in \{16, 24, 32\}$ up to 98,304 beads), materializing per-cell $m\times m$ generators costs $O(G^3 m^2)$. DPSA uses a **Matrix-Free $O(G^3 m r)$ Bipartite-Channel Metzler Operator**:
$$Q_{\text{off}}(i\to j) = g_i B_{ij} + \sum_{k=1}^r \lambda_{ik} W_{kj}, \qquad W_k = \operatorname{softmax}(V_k) \in \Delta^{m-1}$$
which eliminates quadratic dead zones, runs **4.6× faster** on H100, and preserves probability mass to **`1.2e-7`** across 80 substeps on `L=32` (98,304 beads).

To generate full-resolution 3D concentration volumes on demand without autoregressive rollout drift, **`DPSA-Hybrid-v3RPA`** freezes DPSA's continuous-time rollout and attaches a lightweight **Single-Shot 12-Step 3D Circular U-Net OT-Flow Decoder** conditioned on the evolved simplex grid $p(T)$.

### 2.2 11-Suite Zero-Shot OOD Benchmark & Controlled Koopman Ablation

All models are trained on the exact same 3,000 3D `PYGAMD v1.5.1` trajectories and evaluated zero-shot across 11 unseen multi-stage OOD suites (including topologies with **0 examples in training**: Cyclic Ring, 5-Block ABABA, 5-Arm Star, Gen-2 Dendrimer, and 8× volume `L=32` 98,304-bead boxes):

<p align="center">
  <img src="assets/battle1_master_ablation.png" width="96%" alt="Battle #1 Complete: 11-OOD Polymer Benchmark, Controlled Koopman Ablation & Pareto Frontier" />
</p>

| Model (All Trained on Identical 3,000 Runs) | Params | Ring `A6B6` *(0 in tr)* | 5-Block `ABABA` *(0 in tr)* | Dendrimer *(0 in tr)* | 5-Arm Star *(0 in tr)* | 3-Comp ABC `L=24` | 8× Vol `L=32` (98k) | **11-OOD Mean Seg** | `L=32` Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `3D-FNO-JEPA` (MLP Probes) | `2.00M` | `0.0748` | `0.1151` | `0.1144` | `0.1084` | `0.1359` | `0.1214` | `0.1235` | `69.0 ms` |
| **`Controlled Koopman` (No Metzler!)** | **`704k`** | `0.1291` | `0.1390` | `0.2509` *(5% neg)* | `0.1111` | `0.0692` | `0.0780` | **`0.1120`** *(2.7% neg)* | `29.1 ms` |
| `Fair 3D-CFM (MC=16, Autoreg)` | `2.33M` | `0.1068` | `0.1687` | `0.0502` | `0.1053` | `0.2470` | `0.0368` | `0.0937` | `2,661 ms` |
| `DPSA-v2 Rouse (m=64)` | `703k` | `0.0744` | `0.1256` | `0.0665` | `0.0857` | `0.0265` | `0.0211` | `0.0505` | `120 ms` |
| `DPSA-v3 Graph-RPA (m=64)` | `704k` | `0.0168` | `0.0354` | `0.0480` | **`0.0212`** | `0.0276` | `0.0330` | `0.0504` | **`33.7 ms`** |
| `DPSA-v3.1 Dual-Scale (m=64, 3-seed)` | `704k` | **`0.0089`** *(s42)* | `0.0347–0.0376` | `0.0475–0.0566` | `0.0398–0.0444` | `0.0224–0.0272` | `0.0269` | **`0.0467–0.0497`** | **`30.9 ms`** |
| `DPSA-v3 Graph-RPA (m=128)` | `1.97M` | `0.0317` | `0.0450` | `0.0798` | `0.0280` | `0.0254` | `0.0104` | `0.0471` | `182.8 ms` |
| **`DPSA-Hybrid-v3RPA` (Full 3D Vol!)** | `704k+Dec` | **`0.0048`** | **`0.0195`** | **`0.0320`** | `0.0450` | **`0.0212`** | **`0.0063`** | **`0.0358`** | **`81.8 ms`** *(32.5× < CFM)* |

<p align="center">
  <img src="assets/battle1_hybrid_v3rpa_3d_saxs.png" width="96%" alt="DPSA-Hybrid-v3RPA Zero-Shot 3D Neural Microstructures and Radial SAXS S(q)" />
</p>

### 2.3 Closed-Loop Differentiable Inverse Materials Design Verified in Real 3D PYGAMD MD

Because DPSA evolves exact smooth simplex probabilities without Monte Carlo sampling or MCMC rejection, we backpropagate directly through 40 continuous-time 3D semigroup steps to optimize 3-stage thermal annealing protocols $(\alpha_{AB}^{(1)}, \alpha_{AB}^{(2)}, \alpha_{AB}^{(3)})$ in **`~2.1 s`** per target specification, and verify every discovered recipe inside real 12,288-bead 3D `PYGAMD v1.5.1` MD (3 seeds each):

<p align="center">
  <img src="assets/wedge1_closed_loop_inverse_design.png" width="96%" alt="Closed-Loop Differentiable Inverse Design Verified Directly in Real 3D PYGAMD MD" />
</p>

---

## 3. Domain II: All-Atom Protein Conformational Dynamics (`Microsoft Timewarp 2AA & 4AA`)

### 3.1 Matched-Data Mainstream SOTA Benchmark on `Timewarp 2AA` (40 Unseen Peptides, 3 Seeds)

We train on 120 all-atom dipeptides (`49 ns` AMBER/OpenMM MD each, lags `10 ps–1 ns`) and evaluate zero-shot on **40 completely unseen amino-acid sequences** across `10 ps → 50 ps → 200 ps → 1 ns → 5 ns` (**5× lag extrapolation**), strictly enforcing zero sequence leakage into state encoders across all paradigms.

<p align="center">
  <img src="assets/battle2_ai4bio_timewarp.png" width="96%" alt="Battle #2 AI4Bio: Unseen Peptide Ramachandran Free Energy Surfaces, Kinetics and Pareto" />
</p>

<p align="center">
  <img src="assets/battle2_sota_3seed_pareto.png" width="96%" alt="3-Seed Mainstream SOTA Benchmark on Timewarp 2AA" />
</p>

| Paradigm (Matched-Data Controlled Benchmark, 3 Seeds `42, 123, 777`) | Params | 2D Rama JSD ↓ | Free Energy $\Delta G$ (`kJ/mol`) ↓ | 4-Basin MAE ↓ | `10 ps → 5 ns` Kinetics ↓ | `50 ps` Cond. 4×4 Trans. ↓ | Latency (`ms`) ↓ | Notes / Physical Conservation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`DPSA-Bio` (`m=64`, Zero-Train Dual)** | **`687k`** | **`0.0124 ± 0.0006`** | **`0.968 ± 0.015`** (`0.23 kcal/mol`) | `0.0224 ± 0.0012` | `0.0258 ± 0.0002` | `0.0161 ± 0.0002` | **`7.7 ms`** | `mass=2.6e-7`, `CK=1.5e-13`, Unseen $R_g$ `0.33 Å` |
| `AdaLN-DiT FlowMatch (MC=32, 6,400 ODEs)` | `1,995k` *(2.9×)* | `0.0134 ± 0.0004` | `1.056 ± 0.017` | **`0.0197 ± 0.0003`** | **`0.0196 ± 0.0005`** | **`0.0149 ± 0.0006`** | `191.0 ms` *(24.8× slower)* | 512k NFE/peptide; shot noise at low MC (`MC=1`: `7.76 kJ/mol`) |
| `VAMPNet (Nature Comm., VAMP-2 Loss)` | `622k` | `0.0346 ± 0.0011` | `1.476 ± 0.003` | `0.0307 ± 0.0041` | `0.0475 ± 0.0077` | `0.0401 ± 0.0052` | `2.5 ms` | Fixed discrete lag; `2.8×` worse JSD & `2.5×` worse `50 ps` kinetics |
| `ITO-DDPM (NeurIPS 2023, MC=32)` | `1,995k` *(2.9×)* | `0.0181 ± 0.0012` | `1.551 ± 0.079` | `0.0243 ± 0.0001` | `0.0278 ± 0.0006` | `0.0206 ± 0.0004` | `285.2 ms` *(37.0× slower)* | Cosine DDPM + DDIM; `MC=1`: `8.56 kJ/mol` |
| `DPSA-Bio-Hybrid (Single-Shot 12-Step)` | `+220k` | `0.0195` | `1.731` | `0.0263` | `0.0242` | — | `38.2 ms` | Generates full 34D conformers (`28`-dist MAE = **`0.015 Å`**), 0 autoreg hops |
| `Controlled Bio-Koopman` *(single seed)* | `679k` | `0.2519` | `8.376` | `0.3684` | `0.1332` | `0.0977` | `6.9 ms` | **`25.0%` negative probability violations!** |
| `Bio-JEPA` (Point / Supervised Probe) | `170k` | `0.6887 / 0.5015` | `17.61 / 16.69` | `0.1203` | `0.0950` | `0.0928` | `3.6 ms` | Collapses into forbidden steric barrier; `CK_err = 0.081` |

*Scope Clarification*: Our controlled benchmark compares faithful re-implementations of mainstream algorithmic paradigms (`VAMPNet`, `ITO-DDPM`, `AdaLN-DiT OT-CFM`, `Koopman`, `JEPA`) under identical training data (`120` peptides) and compute budgets — not against multi-hundred-GPU pretrained foundation checkpoints such as Microsoft's 4.76 GB 3D-coordinate `Timewarp` MCMC model or *Science 2025* `BioEmu` on 500-residue proteins.

### 3.2 Scaling to `Timewarp 4AA-large` Tetrapeptide Folding & Factorized Residue-Graph DPSA (`Graph-DPSA`)

On **75 training (`50 ns`) + 16 official unseen `4AA-large/test` (`100 ns`) tetrapeptides** (3 backbone Ramachandran planes + 66 heavy-atom distances, **20× lag extrapolation to 20 ns**):
- **`DPSA-Bio 4AA (m=64)`** achieves official Timewarp **2D TICA JSD = `0.0451`** (`ΔG = 2.655 kJ/mol` = `0.63 kcal/mol`), 3-plane Ramachandran **`JSD = 0.0411`** (`ΔG = 1.796 kJ/mol`), 20× kinetic survival MAE **`0.0534`**, zero-training unseen folding **$R_g$ MAE = `0.20 Å`**, end-to-end span **$d(\text{N}_1\to\text{C}_4)$ = `0.40 Å`**, and **`CK = 2.6e-13`** in **`12.4 ms`** — beating `VAMPNet_4AA` (`TICA JSD = 0.0930`, `Rama3 JSD = 0.0947`, `Kin = 0.1362`) by **2.1×–2.6×**.
- **Breaking the $O(m^L)$ Curse of Dimensionality via `CoupledResidueGraphDPSA`**: Porting our spatial coupled-cell architecture from 3D polymers to residue graphs places a local $m$-state simplex $p_j(t) \in \Delta^{m-1}$ on every backbone junction $j=1\dots L-1$ with linear $O(L \cdot m \cdot r)$ compute and exact `4.4e-16` probability conservation (`m_loc=16` already outperforms `VAMPNet_4AA` on both 3-plane $\Delta G$ `1.870 vs 2.174 kJ/mol` and 20 ns kinetics `0.0619 vs 0.1362` with only `182k` params; `4AA` full SOTA & `m_loc=32/64` results updating live!).

---

## 4. Honest Limitations & Future Scaling Roadmap

1. **Ensemble Distributions vs. Single-Frame Atomic Coordinates**: Native DPSA propagates probability distributions rather than Cartesian atomic trajectories; microscopic 3D snapshots require pairing with a single-shot conditional flow decoder (`DPSA-Hybrid`), validated here on both 3D polymer volumes (`0.0358` MAE) and 34D SE(3)-invariant peptide geometry (`0.015 Å` distance MAE), with full SE(3)-equivariant all-atom 3D coordinate decoding planned next.
2. **State Dimension Co-Scaling**: Global-matrix DPSA saturates when $m$ exceeds sequence/trajectory diversity (e.g., `m=64` on 75–120 peptides). Scaling to 100–500 residue proteins requires our **Factorized Residue-Graph DPSA (`CoupledResidueGraphDPSA`)** trained on large multi-microsecond MD corpora (`ATLAS`, `mdCATH`) paired with an SE(3) structure decoder — targeting **time-resolved protein kinetics ($k_{\text{on}}/k_{\text{off}}$) and differentiable inverse sequence design** where equilibrium-only diffusion emulators cannot operate.
3. **Oscillatory / Hamiltonian Boundary (Proposition 3)**: By Dmitriev–Dynkin, finite real Metzler generators are fundamentally suited to **dissipative thermal/stochastic dynamics**, not frictionless waves or rigid-body collision mechanics.

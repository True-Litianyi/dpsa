# Dual-Propagator Semigroup Architecture (DPSA): Controlled Continuous-Time Markov Semigroups for Stochastic Molecular Dynamics & Hybrid World Models

**Technical Report (`v0.7.0`)** · Author: Tianyi Li · **[Camera-Ready PDF Whitepaper (v0.7.0)](paper/DPSA_Technical_Report_v0.7.0.pdf)** · Repository & CPU SDK (`dpsa-engine v0.7.0`): [github.com/True-Litianyi/dpsa](https://github.com/True-Litianyi/dpsa) · **[Formulation Workbench](https://true-litianyi.github.io/dpsa/workbench/)** · **[Interactive 3D Lab](https://true-litianyi.github.io/dpsa/playground/)**

---

## Abstract

Deterministic latent world models (such as JEPA) provably collapse toward conditional expectations across multimodal symmetry-breaking forks in stochastic physical systems, while iterative generative samplers (diffusion and flow matching) incur steep Monte Carlo and $O(\tau)$ autoregressive rollout costs to estimate long-horizon free-energy landscapes and folding kinetics. We introduce the **Dual-Propagator Semigroup Architecture (DPSA)**, an operator-algebraic probabilistic primitive that represents physical states as continuous simplex densities $p(t) \in \Delta^{m-1}$ and evolves them analytically under a control-conditioned continuous-time **Metzler Markov semigroup** $\exp(\tau \mathbf{Q}_\omega(u))$, trained via exact contrastive density-ratio estimation with zero anti-collapse heuristics (no EMA target encoder, no stop-gradient, no variance/covariance penalties).

We establish three theoretical foundations—(1) **Shared-Geometry Zero-Training Dual Readout**, (2) a parameter-free **Colored-Laplacian Graph-RPA Susceptibility Theorem**, and (3) tight empirical saturation (`99.9%`, 48/48 runs) of the **Dmitriev–Dynkin Spectral Cone Theorem**—and validate DPSA across **two strategic physical scales**:

1. **Strategic Wedge I — Mesoscale 3D Polymer Self-Assembly & Inverse Materials Co-Design (`PYGAMD v1.5.1`, up to 98,304 beads)**:
   - **3-Seed Statistical Rigor (`42, 123, 777`)**: Dual-Scale **`DPSA-v3.1` (`704k`, `m=64`)** achieves **11-OOD Mean Seg MAE = `0.0470 ± 0.0021` | Bond = `0.0259 ± 0.0003`** (zero-shot Cyclic Ring `0.0187 ± 0.0070`, best `0.0089`; 8× volume `L=32` 98.3k beads `0.0381 ± 0.0111`) — outperforming **3-Seed `VAMPNet-3D` (`0.1289 ± 0.0029`, identical 29D Graph-RPA encoder)** by **2.74× (>38σ)**, parameter-matched **`Controlled Koopman` (`0.1120`, `2.7%` negative variances)** by **2.38×**, `Fair 3D-CFM (MC=16)` (`0.0937`) by **2.0×**, and `3D-FNO-JEPA` (`0.1235`) by **2.63×**.
   - **Single-Shot 3D Microstructure & SAXS Generation (`DPSA-Hybrid-v3RPA`)**: Generates full 3D concentration volumes and radial SAXS $S(q)$ at **`0.0358` 11-OOD Seg MAE** (`L=32` 98,304 beads: **`0.0063` in `81.8 ms`**) — **2.6× more accurate and 32.5× faster** than autoregressive `Fair 3D-CFM (MC=16)` (`2,661 ms`), and **660× faster** than GPU MD.
   - **Closed-Loop Differentiable Multi-Objective Inverse Co-Design Verified in Real 3D `PYGAMD` MD & Commercial CPU Workbench (`dpsa-engine v0.7.0`)**: Screens **10 candidate polymer architectures × differentiable 3-stage thermal annealing optimization** in **`22.1 s` total** (`~2.1 s` each), automatically discovering low-stress Pareto formulations (`Unseen Star4`, `Unseen Ring A8B8`, `Unseen Star5`, `Triblock ABA`) directly verified inside real 12,288-bead 3D `PYGAMD v1.5.1` MD (`FullSegMAE = 0.010–0.031`, `Star4` zero-training internal chain stress MAE = **`0.0080`**). Packaged as an installable zero-GPU Python SDK (`dpsa-engine v0.7.0`, `pip install -e .`, CLI `dpsa-sim` with batch CSV screener `dpsa-sim batch`, printable HTML/SVG engineering spec report generator `dpsa-sim report`, JSON REST API + dual-mode **Polymer Formulation Engineering Workbench** at `dpsa-sim serve` and `/workbench/`; laptop CPU 3-stage inverse solve in **`257 ms`**, `8/8` unit/HTTP tests passing) plus an offline 3D browser lab (`20.4 ms` forward, `Ring MAE = 0.0101`, `< 1 s` inverse solve).
2. **Strategic Wedge II — All-Atom Protein Folding, True All-Atom 92-Heavy-Atom 3D `.pdb` Generation & Cross-Protein Multi-Temperature Unfolding (`2AA` → `4AA` → 10-AA `Chignolin` → `DPSA-Bio-3D-AllAtom` → `29` Full-Length `mdCATH` Domains with ZERO Domain ID)**:
   - **`Timewarp 2AA` (40 Unseen Dipeptides, 3 Seeds, 5× Extrap → 5 ns)**: `DPSA-Bio` (`687k`, **`7.7 ms`**) achieves **`JSD = 0.0124 ± 0.0006`** and **$\Delta G = 0.968 ± 0.015\text{ kJ/mol}$ (`0.23 kcal/mol`)** — beating `2.9×`-larger `AdaLN-DiT CFM (MC=32, 191 ms)` (**24.8× faster**), `ITO-DDPM (MC=32, 285 ms)` (**37.0× faster**), `VAMPNet` (`2.8×` worse JSD), `Bio-Koopman` (`25%` negative prob), and `Bio-JEPA` (`17.61 kJ/mol`).
   - **`Timewarp 4AA-large` (16 Official Unseen `100 ns` Tetrapeptides, 20× Extrap → 20 ns)**: `DPSA-Bio` (`939k`, **`12.4 ms`**) achieves the **BEST Official 2D TICA JSD (`0.0451`)** and unseen folding $R_g$ (`0.20 Å`) while widening its speedup to **54.6×–70.0×** over `3.16M AdaLN-DiT CFM` and `ITO-DDPM`.
   - **Real 10-AA `Chignolin CLN025` (`19.85 µs` Explicit-Water CHARMM22* MD, 20× → 40 ns) + `DPSA-Bio-3D` (40 Backbone) & `DPSA-Bio-3D-AllAtom` (ALL 92 Heavy Atoms + Sidechains!)**:
     - Analytic **`DPSA-Bio` (`m=64`, `210k`, `1.2 ms`)** achieves `40 ns TICA JSD = 0.0266`, BEST $\Delta G = 1.32\text{ kJ/mol}$ (`0.32 kcal/mol`), `FoldKin = 0.0382`, `d(Asp3–Thr8) = 0.07 Å`, `CK = 0.00e+00` — **`11,500×–18,169×` faster** than 20-hop `3.79M AdaLN-DiT CFM` (`13.80 s`) and `ITO-DDPM` (`21.80 s`).
     - **`DPSA-Bio-3D` (Battle #5B, 40 Backbone Heavy Atoms, ZERO Hops)**: Generates `7,920` `.pdb` conformers in **`424.2 ms` vs `7,735.3 ms` (`18.2×` faster)** (`0.32 Å` min folded RMSD, `0.61 kcal/mol`, `0.0008%` clash, `4.2×` less drift).
     - **`DPSA-Bio-3D-AllAtom` (Battle #6B, ALL `92` Heavy Atoms = 40 Backbone + 52 Sidechains, ZERO Hops)**: Scales single-shot 16-step 3D decoding to **all `92` heavy atoms** (including Tyr1/2/10 phenol rings, Trp9 indole ring, Asp3/Glu5 carboxylates, Pro4 ring) with matched `97`-bond, `134` 1–3 angle/ring-planarity, and `9`-chiral-Cα losses: **`99.97%` L-amino-acid chirality** (beating `DiT-92` `99.95%`), **`0.149 Å` 97-bond MAE** (beating `DiT-92` `0.151 Å`), **`0.0051%` non-bonded clash** (`99.995%` clash-free), `Tyr2–Trp9` aromatic core packing `JSD = 0.0283`, `92-atom→TICA ΔG = 0.68 kcal/mol`, running **`19.4×` faster** than parameter- & physics-loss-matched 20-hop `DiT-92` (**`2.77 s` vs `53.75 s`** for `7,920` all-atom `.pdb`s; `~194×` at 400 ns)!
   - **Real Full-Length `mdCATH` Multi-Temperature Protein Thermal Melting & Cross-Protein Zero-Shot Unfolding (Battles #5A & #6A — *What Equilibrium-Only `BioEmu` Cannot Do!*)**:
     - **Battle #5A (`6` Full-Length Domains, `53–87 AA`, `320–450 K`, `15× → 300 ns`)**: Explicit Eyring–Arrhenius **`DPSA-Arrhenius (m=128)`** achieves the **overall #1 zero-shot unseen `379 K` unfolding RMSD MAE = `0.78 Å`** (`Q_nat = 0.0569`, `CK = 1.18e-14`) in **`58.3 ms`** — **`148×–252×` faster** than `4.0M AdaLN-DiT CFM` (`1.12 Å`, `8.63 s`) and `ITO-DDPM` (`1.87 Å`, `14.66 s`).
     - **Battle #6A (`mdCATH-29`, `29` Real Full-Length CATH Domains, `50–87 AA`, `722` Trajectories, `259,920` Frames — ZERO Domain ID!)**: Removing domain ID one-hots completely and conditioning strictly on `34D` sequence + crystal-structure physics (`20D` AA composition + `14D` fold physics incl. Plaxco `RCO`), **`DPSA-Arrhenius-CrossDom` (`m=128`, `100.9 ms`)** achieves the **overall #1 zero-shot unseen `379 K` RMSD MAE = `0.99 Å`** across `23` domains (`CK = 1.03e-14`, **`171×–290×` faster** than `4.01M AdaLN-DiT` `1.04 Å / 17.2 s` and `ITO-DDPM` `2.81 Å / 29.2 s`), achieves **`Spearman ρ = 0.776`** stability ranking across **`6` completely brand-new held-out proteins** (collapsing to `0.181` without 20D AA composition; breaking global $\bar{\pi}$ explodes `379 K` error `0.99 → 4.09 Å`), and analytically simulates non-equilibrium thermal-shock cycles (`320 → 450 → 320 K`) directly on brand-new proteins (while honestly documenting that at low training-protein count `n=23`, continuous-delta `4.0M AdaLN-DiT` achieves lower unseen-domain absolute RMSD `1.68` vs `3.34 Å` at `171×` higher latency).

---

## 1. Mathematical Formulation & Theoretical Foundations

### 1.1 Dual-Propagator Density-Ratio Axiom

Let $(X_t)_{t \ge 0}$ be a controlled continuous-time Markov process on state space $\mathcal{X}$ governed by external control/chemistry $u \in \mathcal{U}$. DPSA factorizes the transition density ratio relative to a global reference marginal $\bar{\pi}(y)$ as:

$$\frac{p_\tau(y \mid x, u)}{\bar{\pi}(y)} \;=\; \phi_\theta(x)^\top \, \exp\!\big(\tau \, \mathbf{Q}_\omega(u)\big) \, \psi_\eta(y), \qquad \phi_\theta(x) \in \Delta^{m-1},\quad \psi_\eta(y) \in \mathbb{R}_{>0}^m$$

where $\mathbf{Q}_\omega(u) \in \mathbb{R}^{m \times m}$ is constrained to be an **exact Metzler Markov generator**:
$$Q_{ij}(u) \ge 0 \;\; (\forall i \ne j), \qquad Q_{ii}(u) = -\sum_{j \ne i} Q_{ij}(u).$$

By Hille–Yosida semigroup theory, for every $\tau \ge 0$ and control $u$:
1. **Exact Positivity & Probability Conservation**: $\mathbf{P}(\tau; u) = \exp(\tau \mathbf{Q}_\omega(u))$ is strictly row-stochastic ($\mathbf{P}_{ij} \ge 0$, $\sum_j \mathbf{P}_{ij} = 1$).
2. **Exact Chapman–Kolmogorov Semigroup Composition**: $\mathbf{P}(\tau_1; u)\mathbf{P}(\tau_2; u) = \mathbf{P}(\tau_1 + \tau_2; u)$ holds to machine precision (`0.00e+00` to `1e-13`), enabling **$O(1)$ arbitrary-horizon jumps** and piecewise-constant multi-stage protocols $\prod_k \exp(\Delta t_k \mathbf{Q}_\omega(u_k))$.
3. **Collapse-Free Contrastive Objective**: Exact Binary Noise-Contrastive Estimation (BNCE) / dual InfoNCE against reference negatives $y_j \sim \bar{\pi}$ has unique Bayes optimum $p_\tau(y \mid x, u)/\bar{\pi}(y)$; constant embeddings maximize risk, eliminating EMA target encoders and variance penalties.

### 1.2 Proposition 1 (Shared-Geometry Zero-Training Dual Readout)

State encoders $\phi_\theta(x)$ and $\psi_\eta(y)$ MUST depend strictly on physical state geometry ($x, y$) with **zero dependence on control/sequence identity $u$**. Under this separation, for *any* post-hoc observable $h: \mathcal{X} \to \mathbb{R}^d$ and *any* unseen sequence/chemistry $u$:

$$\mathbb{E}_{y \sim p_\tau(\cdot \mid x, u)}[h(y)] \;=\; \big(\phi_\theta(x)^\top e^{\tau \mathbf{Q}_\omega(u)}\big)\,\mathbf{w}_h, \qquad \mathbf{w}_h = \mathbb{E}_{y \sim \bar{\pi}}\!\big[\psi_\eta(y)\,h(y)\big].$$

*Empirical Diagnostic*: Enforcing strict geometry separation on `Timewarp 2AA` slashed zero-shot error by **4.1×–4.5×** (`JSD: 0.0450 → 0.0110`, `ΔG: 1.94 → 0.883 kJ/mol`, `KinStay: 0.1089 → 0.0239`).

### 1.3 Proposition 2 (Colored-Laplacian Graph-RPA Susceptibility Theorem)

For any covalent polymer graph $G = (V, E)$ with unnormalized Graph Laplacian $L(G) = D - A$, Moore–Penrose pseudoinverse $L^+(G)$, and centered species indicators $\delta_s(i) = \mathbf{1}[\text{type}(i)=s] - f_s$, the exact parameter-free effective diblock microphase susceptibility length between species $(s, t)$ is:

$$N_{\text{RPA}}^{(s,t)}(G) \;=\; \sqrt{\frac{12}{V}\,\frac{\max\!\big(0,\; -\delta_s^\top L^+(G)\,\delta_t\big)}{\max(f_s f_t,\, 10^{-4})}}.$$

Exact analytical values (zero trainable parameters): Linear `A6B6` = `12.08`, Triblock `A3B6A3` = `6.16`, Cyclic Ring `A6B6` = **`6.16`** (exact Marko–Witten equivalence!), Alternating 5-Block `ABABA` = `4.47`, Gen-2 Dendrimer `A4B12` = `3.94`. Dual-Scale `DPSA-v3.1` retains both microphase susceptibility ($\chi N_{\text{RPA}}$) and global Rouse blend dilution ($\chi N g_{\text{topo}} f_{\text{mol}}$).

### 1.4 Proposition 3 (Dmitriev–Dynkin Spectral Cone — Fundamental Domain Boundary)

Any real $m\times m$ Metzler generator $\mathbf{Q}$ obeys $\max_{\lambda \in \sigma(\mathbf{Q})\setminus\{0\}} |\operatorname{Im}\lambda / \operatorname{Re}\lambda| \le \cot(\pi/m)$. Across 48 runs ($m \in \{3..32\}$), 48/48 learned generators strictly obey and saturate this ceiling to `99.9%`, formally establishing DPSA's domain as **dissipative thermal/stochastic dynamics** rather than frictionless Hamiltonian waves or rigid-body collisions.

<p align="center">
  <img src="assets/battle1_dmitriev_dynkin_cone.png" width="96%" alt="Quantitative Verification of Proposition 3: Dmitriev-Dynkin Spectral Cone Saturation" />
</p>

---

## 2. Strategic Wedge I: Mesoscale 3D Polymer Self-Assembly & Inverse Co-Design (`PYGAMD v1.5.1`)

### 2.1 11-Suite Zero-Shot OOD Benchmark, 3-Seed Rigor (`DPSA-v3.1` vs `VAMPNet-3D`), & Controlled Koopman Ablation

All models are trained on identical 3,000 `PYGAMD v1.5.1` 3D trajectories (`L=16`) and evaluated zero-shot across 11 unseen multi-stage OOD suites (including zero-shot Cyclic Ring, 5-Block ABABA, 5-Arm Star, Gen-2 Dendrimer, and 8× volume `L=32` 98,304-bead boxes):

<p align="center">
  <img src="assets/battle1_master_ablation.png" width="96%" alt="Battle #1 Complete: 11-OOD Polymer Benchmark, Controlled Koopman Ablation & Pareto Frontier" />
</p>

| Model (All Trained on Identical 3,000 3D PYGAMD Runs) | Params | Ring `A6B6` *(0 in tr)* | 5-Block `ABABA` *(0 in tr)* | Dendrimer *(0 in tr)* | 5-Arm Star *(0 in tr)* | 3-Comp ABC `L=24` | 8× Vol `L=32` (98k) | **11-OOD Mean Seg** | **11-OOD Bond** | `L=32` Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `VAMPNet-3D` *(Nature Comm., VAMP-2, 29D GNN, 3 seeds)* | `706k` | `0.0874` | `0.1612` | `0.2129` | `0.0855` | `0.0938` | `0.1180` | `0.1289 ± 0.0029` | `0.0353 ± 0.0029` | `42.0 ms` |
| `3D-FNO-JEPA` *(MLP Probes)* | `2.00M` | `0.0748` | `0.1151` | `0.1144` | `0.1084` | `0.1359` | `0.1214` | `0.1235` | `0.0378` | `69.0 ms` |
| **`Controlled Koopman` *(No Metzler! Identical 704k GNN)*** | **`704k`** | `0.1291` | `0.1390` | `0.2509` *(5% neg)* | `0.1111` | `0.0692` | `0.0780` | **`0.1120`** *(2.7% neg)* | `0.0431` | `29.1 ms` |
| `Fair 3D-CFM (MC=16, Autoreg)` | `2.33M` | `0.1068` | `0.1687` | `0.0502` | `0.1053` | `0.2470` | `0.0368` | `0.0937` | `0.0258` | `2,661 ms` |
| `DPSA-v3 Graph-RPA (m=64)` | `704k` | `0.0168` | `0.0354` | `0.0480` | **`0.0212`** | `0.0276` | `0.0330` | `0.0504` | `0.0268` | `33.7 ms` |
| **`DPSA-v3.1 Dual-Scale (m=64, 3 Seeds 42/123/777)`** | **`704k`** | **`0.0187 ± 0.0070`** *(s42: `0.0089`)* | **`0.0363 ± 0.0012`** | **`0.0486 ± 0.0061`** | `0.0465 ± 0.0065` | **`0.0271 ± 0.0037`** | **`0.0381 ± 0.0111`** | **`0.0470 ± 0.0021`** | **`0.0259 ± 0.0003`** | **`30.9 ms`** |
| **`DPSA-Hybrid-v3RPA` (Single-Shot 12-Step Full 3D Vol!)** | `704k+Dec` | **`0.0048`** | **`0.0195`** | **`0.0320`** | `0.0450` | **`0.0212`** | **`0.0063`** | **`0.0358`** | — | **`81.8 ms`** *(32.5× < CFM)* |

<p align="center">
  <img src="assets/battle1_hybrid_v3rpa_3d_saxs.png" width="96%" alt="DPSA-Hybrid-v3RPA Zero-Shot 3D Neural Microstructures and Radial SAXS S(q)" />
</p>

### 2.2 Closed-Loop Differentiable Inverse Design & 10-Architecture Multi-Objective Co-Design Verified in Real 3D `PYGAMD` MD

Backpropagating directly through 40 continuous-time 3D semigroup steps solves 3-stage annealing protocols in **`~2.1 s`**, verified inside real 12,288-bead 3D `PYGAMD v1.5.1` MD:
- **Single-Topology Closed-Loop Verification**: Unseen `Ring A6B6` (`MD MAE = 0.0323`), Unseen `Star5 A6B9` (`0.0305`), Unseen `Pentablock ABABA` (`0.0470`), `Linear A6B6` (`0.0185`).
- **10-Architecture Multi-Objective Co-Design (`22.1 s` total screening)**: Simultaneously targets a 3-stage annealing profile (`0.26 → 0.09 → 0.26`) while ranking zero-training internal chain-stretch stress $\langle r^2 \rangle$. Real 3D `PYGAMD` MD confirms `Triblock` (`Seg MAE = 0.0103`, `Stress MAE = 0.0135`), `Linear A6B6` (`Seg MAE = 0.0107`), `Unseen Star5` (`Seg20k = 0.252 ± 0.004` vs pred `0.249`), and confirms that **`Unseen Star4 A5B12` (`Stress = 0.9054`, `FullStressMAE = 0.0080`)** achieves 5% lower internal chain stress than `Triblock` (`0.9511`) and `Star5` (`0.9615`).
- **Live Browser Deployment**: Our offline [Interactive 3D Virtual Lab](https://true-litianyi.github.io/dpsa/playground/) now runs real `int8`-quantized `DPSA-v3.1 Dual-Scale` in pure JS (`Ring A6B6` live `Seg MAE = 0.0101` in **`20.4 ms`**, `N_RPA = 6.16`) plus a **Live 3-Stage Inverse Annealing Designer** solving `α* = [56, 39, 48]` in `< 1 s`!

<p align="center">
  <img src="assets/wedge1_closed_loop_inverse_design.png" width="96%" alt="Closed-Loop Differentiable Inverse Design Verified Directly in Real 3D PYGAMD MD" />
</p>

<p align="center">
  <img src="assets/wedge1_multiobj_codesign_pareto.png" width="96%" alt="10-Architecture Multi-Objective Polymer Co-Design Verified in Real 3D PYGAMD MD" />
</p>

---

## 3. Strategic Wedge II: All-Atom Protein Folding Ladder (`2AA` → `4AA` → 10-AA `Chignolin CLN025`)

### 3.1 `Microsoft Timewarp 2AA` (40 Unseen Dipeptides, 3 Seeds, 5× Extrap → 5 ns)

<p align="center">
  <img src="assets/battle2_ai4bio_timewarp.png" width="96%" alt="Battle #2 AI4Bio: Unseen Peptide Ramachandran Free Energy Surfaces, Kinetics and Pareto" />
</p>

<p align="center">
  <img src="assets/battle2_sota_3seed_pareto.png" width="96%" alt="3-Seed Mainstream SOTA Benchmark on Timewarp 2AA" />
</p>

| Paradigm (Matched-Data 3-Seed Benchmark, 40 Unseen `2AA` Peptides) | Params | 2D Rama JSD ↓ | Free Energy $\Delta G$ (`kJ/mol`) ↓ | 4-Basin MAE ↓ | `10 ps → 5 ns` Kinetics ↓ | `50 ps` Cond. 4×4 ↓ | Latency (`ms`) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DPSA-Bio` (`m=64`, Zero-Train Dual)** | **`687k`** | **`0.0124 ± 0.0006`** | **`0.968 ± 0.015`** (`0.23 kcal/mol`) | `0.0224 ± 0.0012` | `0.0258 ± 0.0002` | `0.0161 ± 0.0002` | **`7.7 ms`** |
| `AdaLN-DiT FlowMatch (MC=32, 6,400 ODEs)` | `1,995k` *(2.9×)* | `0.0134 ± 0.0004` | `1.056 ± 0.017` | **`0.0197 ± 0.0003`** | **`0.0196 ± 0.0005`** | **`0.0149 ± 0.0006`** | `191.0 ms` *(24.8×)* |
| `VAMPNet (Nature Comm., VAMP-2 Loss)` | `622k` | `0.0346 ± 0.0011` | `1.476 ± 0.003` | `0.0307 ± 0.0041` | `0.0475 ± 0.0077` | `0.0401 ± 0.0052` | `2.5 ms` |
| `ITO-DDPM (NeurIPS 2023, MC=32)` | `1,995k` *(2.9×)* | `0.0181 ± 0.0012` | `1.551 ± 0.079` | `0.0243 ± 0.0001` | `0.0278 ± 0.0006` | `0.0206 ± 0.0004` | `285.2 ms` *(37.0×)* |
| `DPSA-Bio-Hybrid (Single-Shot 12-Step)` | `+220k` | `0.0195` | `1.731` *(0.015 Å dist)* | `0.0263` | `0.0242` | — | `38.2 ms` |
| `Controlled Bio-Koopman` *(25% neg prob!)* | `679k` | `0.2519` | `8.376` | `0.3684` | `0.1332` | `0.0977` | `6.9 ms` |
| `Bio-JEPA` *(Point / Probe — Collapsed!)* | `170k` | `0.6887 / 0.5015` | `17.61 / 16.69` | `0.1203` | `0.0950` | `0.0928` | `3.6 ms` |

### 3.2 Battle #3 — `Microsoft Timewarp 4AA-large` (16 Official Unseen `100 ns` Tetrapeptides, 20× Extrap → 20 ns)

<p align="center">
  <img src="assets/battle3_4aa_tica_sota.png" width="96%" alt="Battle #3 Complete: Real All-Atom 4AA Tetrapeptide 2D TICA & O(1) vs O(tau) Horizon Scaling" />
</p>

| Model (16 Official Unseen `4AA-large/test` 100 ns Tetrapeptides, 20× → 20 ns) | Params | Official 2D TICA JSD ↓ | TICA $\Delta G$ (`kJ/mol`) ↓ | 3-Plane Rama JSD ↓ | Rama $\Delta G$ (`kJ/mol`) ↓ | 20 ns Kinetics ↓ | Unseen $R_g$ / $d_{\text{end}}$ ↓ | Latency (`ms`) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DPSA-Bio 4AA (m=64, O(1) Semigroup)`** | **`939k`** | **`0.0451`** | `2.655` | `0.0411` | `1.796` | `0.0534` | **`0.20 Å / 0.40 Å`** | **`12.4 ms`** *(54.6×–70× faster!)* |
| `AdaLN-DiT FlowMatch (MC=32, 20 Hops)` | `3,161k` *(3.4×)* | `0.0565` | **`2.412`** | **`0.0358`** | **`1.721`** | `0.0354` | — | `676.5 ms` *(54.6× slower)* |
| `ITO-DDPM (NeurIPS 2023, MC=32, 20 Hops)` | `3,161k` *(3.4×)* | `0.0524` | `2.766` | `0.0415` | `2.105` | **`0.0289`** | — | `867.0 ms` *(70.0× slower)* |
| `Factorized Graph-DPSA` (`m_loc=16/32/64` → `262k` states) | `182k–529k` | — | — | `0.0834–0.0930` | `1.848–2.006` | `0.0619–0.0700` | `mass=4.4e-16` | `91.5–294.8 ms` |
| `VAMPNet (Nature Comm., VAMP-2)` | `824k` | `0.0930` *(2.1× worse)* | `3.218` | `0.0947` *(2.3×)* | `2.174` | `0.1362` *(2.6×)* | — | `3.4 ms` |
| `Bio-JEPA 4AA` *(Barrier Collapse!)* | `342k` | `0.6687` | `19.19` | `0.6543` | `13.97` | — | — | `10.6 ms` |

### 3.3 Battle #4 — Real 10-Residue Fast-Folding Protein (`Chignolin CLN025`, `19.85 µs` Explicit-Water CHARMM22* MD, 20× Extrap → 40 ns)

We extract 397 independent unbiased 50 ns explicit-water CHARMM22* + TIP3P trajectories at `350 K` (`19.85 µs` aggregate, **333 real folding events + 316 real unfolding events**, Figshare `13858898`, Pérez & De Fabritiis) of the 10-residue $\beta$-hairpin miniprotein **Chignolin `CLN025` (`YYDPETGTWY`)**, split strictly at the trajectory level into **298 train (`14.90 µs`)** and **99 completely unseen test trajectories (`4.95 µs`, 990 folding/unfolding test starts)**. All models train ONLY on short lags $\tau \in [0.1, 2.0]\text{ ns}$ and extrapolate **20× to `40 ns`** (`400×` elementary step):

<p align="center">
  <img src="assets/battle4_chignolin_10aa_folding.png" width="96%" alt="Battle #4 Complete: Real 10-Residue Fast-Folding Protein Chignolin CLN025 40 ns Folding Landscapes, Reversible Kinetics & Pareto" />
</p>

| Model (Real 10-AA `Chignolin CLN025`, 99 Unseen 50 ns Trajs, 20× → 40 ns) | Params | 40 ns 2D TICA JSD ↓ | 40 ns $\Delta G$ (`kJ/mol`) ↓ | Fold/Unfold Kin (`0.1→40 ns`) ↓ | Zero-Train $d(\text{Asp3–Thr8})$ ↓ | Zero-Train $R_g$ ↓ | 40 ns Latency (`990` Ensembles) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DPSA-Bio Chignolin (m=64, O(1) Analytic)`** | **`210k`** | **`0.0266`** | **`1.32`** (`0.32 kcal/mol`) | **`0.0382`** | **`0.07 Å`** | **`0.02 Å`** | **`1.2 ms`** *(**11,500×–18,169× faster!**)* |
| `DPSA-Bio Chignolin (m=128)` | `255k` | `0.0293` | `1.38` | `0.0561` | `0.20 Å` | **`0.01 Å`** | `17.3 ms` *(CK `2.4e-16`, $t_2=210.7\text{ ns}$)* |
| **`Graph-DPSA-v2` ($L=8$, $m_{\text{loc}}=16 \Rightarrow 4.29\times 10^9$ states!)** | **`195k`** | `0.1201` *(linear ridge)* | `2.87` | **`0.0545`** *(1.54× < VAMPNet!)* | `0.66 Å` | **`0.00 Å`** | `47.5 ms` *(Exact `matrix_exp` substeps)* |
| `VAMPNet (Nature Comm., 1-seq Fixed-Lag MSM)` | `103k` | **`0.0218`** *(1-seq)* | `1.35` | `0.0841` *(2.20× worse!)* | `0.24 Å` *(3.4×)* | `0.08 Å` *(4.0×)* | `0.2 ms` |
| `AdaLN-DiT FlowMatch (MC=32, 20 Autoreg Hops)` | `3,789k` *(18×)* | `0.0692` *(2.60× worse!)* | `1.63` | **`0.0204`** | `0.27 Å` *(3.9×)* | `0.07 Å` | **`13,799.1 ms` (13.8 s — 11,500× slower!)** |
| `ITO-DDPM (NeurIPS 2023, MC=32, 20 Hops)` | `3,789k` *(18×)* | `0.2602` *(9.78× worse!)* | `4.92` | `0.3320` *(DDIM drift!)* | `0.02 Å` | `0.14 Å` | **`21,802.8 ms` (21.8 s — 18,169× slower!)** |
| `Bio-JEPA` *(Latent MSE — Folding Collapse!)* | `305k` | `0.4134` | `6.48` | `0.1667` | **`3.31 Å`** | **`0.95 Å`** | `3.7 ms` |

*Key Horizon Scaling Law ($O(1)$ vs. $O(\tau)$)*: As protein complexity and lag extrapolation grow from `2AA` (`5 ns`) → `4AA` (`20 ns`) → `10-AA Chignolin` (`40 ns`, 990 ensembles), DPSA's analytic speedup over 32-sample autoregressive generative transformers widens dramatically: **`25×–37×` → `55×–70×` → `11,500×–18,169×`** — while simultaneously eliminating 20-hop autoregressive free-energy drift (`0.0266` vs `0.0692 / 0.2602`)!

### 3.4 Battle #5B — `DPSA-Bio-3D`: Single-Shot 16-Step 3D All-Atom Backbone `.pdb` Generator (Zero Hops @ `40 ns`)

To close the 3D Cartesian coordinate gap relative to coordinate samplers (`Timewarp` / `BioEmu`), `DPSA-Bio-3D` pairs the frozen `m=64` Chignolin semigroup with a **Single-Shot 16-Step 3D Backbone OT-Flow Decoder** generating all **40 heavy backbone atoms (`N, Cα, C, O` in Å)** directly as PyMOL/ChimeraX-loadable multi-model `.pdb` ensembles ([examples/chignolin_3d_pdb/](examples/chignolin_3d_pdb/)) with **ZERO autoregressive hops**:

<p align="center">
  <img src="assets/battle5b_chignolin_3d_pdb.png" width="96%" alt="Battle #5B: DPSA-Bio-3D Single-Shot 3D All-Atom Backbone PDB Generation at 40 ns" />
</p>

| Metric @ `40 ns` (10-AA Chignolin, 40 Backbone Heavy Atoms, 7,920 Generated PDBs) | Real CHARMM22* MD | **`DPSA-Bio-3D` (Single-Shot, 0 Hops)** | `Autoreg DiT-3D CFM` (20 Hops) |
| :--- | :---: | :---: | :---: |
| 3D-Decoded 2D TICA JSD / $\Delta G$ (`kJ/mol`) ↓ | `0` / `0` | `0.0644` / **`2.57` (`0.61 kcal/mol`)** | `0.0582` / `2.42` |
| 3D Cα-RMSD Distribution JSD ↓ | `0` | **`0.0219`** *(min folded RMSD `0.32 Å`)* | `0.0198` |
| Mean 3D Cα-RMSD (`Å`) *(Closer to `3.33 Å` = Better)* | `3.33 Å` | **`3.46 Å` (`+0.13 Å` — `4.2×` less drift!)** | `2.79 Å` (`-0.54 Å`, drifted!) |
| Folded Population (`< 2.2 Å`) *(Closer to `34.5%`)* | `34.5%` | **`28.5%` (`-6.0%`)** | `44.5%` (`+10.0%` over-folded!) |
| Covalent Bonds (`N–Cα` / `Cα–C` / `C=O` / `C–N`) | `1.46 / 1.52 / 1.23 / 1.35 Å` | `1.50 / 1.58 / 1.26 / 1.39 Å` | `1.50 / 1.58 / 1.26 / 1.39 Å` |
| Non-Bonded Steric Clash Rate (`< 2.0 Å`) ↓ | `0.0000%` | **`0.0008%` (`2×` cleaner!)** | `0.0016%` |
| **Wall-Clock Latency (`990` / `7,920` 3D PDBs)** ↓ | Hours | **`69.9 ms` / `424.2 ms` (`18.2×` faster!)** | `967.0 ms` / `7,735.3 ms` |

### 3.5 Battle #5A — `mdCATH` Multi-Temperature Full-Domain Protein Thermal Melting & Zero-Shot Unseen `379 K` Unfolding Kinetics

Equilibrium Boltzmann generators such as *Science 2025* `BioEmu` have **no time axis $\tau$**, **no unfolding kinetics**, and **no non-equilibrium temperature schedule $T(t)$**. We benchmark across **6 real full-length CATH protein domains** from `compsciencelab/mdCATH` (`53–87 AA`, `916–1,357` heavy atoms, spanning `all-α`, `all-β`, and `α/β` folds: `1a02F00`, `1a0aA00`, `1a15A00`, `1a1zA00`, `1a6sA00`, `1a7gE00`) × **5 temperatures (`320, 348, 379, 413, 450 K`)** = `150` explicit-water CHARMM22* trajectories (`57,000` frames). All models train strictly on **`{320, 348, 413, 450} K`** (replicates `0..3`) and short lags $\tau \le 20\text{ ns}$, and are evaluated **zero-shot at completely unseen `T = 379 K`** (all 30 unseen trajectories) plus unseen replicate `#4` across all 5 temperatures, extrapolating **`15×` to `300 ns`**:

<p align="center">
  <img src="assets/battle5a_mdcath_thermal_melting.png" width="96%" alt="Battle #5A: mdCATH Multi-Temperature Full-Domain Protein Thermal Melting & Zero-Shot 379 K Unfolding" />
</p>

| Model (6 Full-Length `mdCATH` Domains `53–87 AA`, `15× → 300 ns`) | Params | **Zero-Shot `379 K` RMSD ↓** | **Zero-Shot `379 K` $Q_{\text{nat}}$ ↓** | **Zero-Shot `379 K` $f_{\text{SS}}$ ↓** | **5-Temp Melt $Q_{\text{nat}}$ / RMSD ↓** | **`300 ns` Latency (30 Curves) ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DPSA-Arrhenius` (`m=128`, Explicit Eyring $1/T$)** | `2.39M` | **`0.78 Å` (#1 BEST!)** | `0.0569` | `0.0516` | `0.0924 / 1.77 Å` | **`58.3 ms` (`148×–252×` faster!)** |
| **`DPSA-Thermal` (`m=96`, Compact Arrhenius)** | **`775k`** | **`0.96 Å` (#2 BEST!)** | `0.0664` | `0.0518` | `0.0956 / 1.74 Å` | **`46.1 ms` (`187×–318×` faster!)** |
| `AdaLN-DiT CFM (MC=32, 15 Autoreg Hops)` | `4.00M` | `1.12 Å` (`1.44×` worse) | **`0.0400`** | **`0.0351`** | **`0.0604 / 1.64 Å`** | `8,631.0 ms` (`8.63 s`) |
| `AdaLN-DiT CFM (MC=1, 15 Autoreg Hops)` | `4.00M` | `1.22 Å` (`1.56×` worse) | `0.0510` | `0.0435` | `0.0664 / 1.71 Å` | `8,279.7 ms` |
| `VAMPNet-Thermal` (`m=96`, collapses to flat $T$!) | `1.28M` | `1.64 Å` (`2.10×` worse) | `0.1059` | `0.0609` | `0.1219 / 2.06 Å` | `27.8 ms` |
| `Bio-JEPA-Thermal` *(Deterministic MSE)* | `155k` | `1.82 Å` (`2.33×` worse) | `0.0614` | `0.0470` | `0.1016 / 2.42 Å` | `76.4 ms` |
| `ITO-DDPM (NeurIPS 2023, MC=32, 15 Hops)` | `4.00M` | `1.87 Å` (`2.40×` worse) | `0.1391` | `0.1232` | `0.1305 / 2.17 Å` | `14,662.8 ms` (`14.66 s`) |
| *Ablation: Broken $\phi$-Ridge (No $\psi$-Adjoint!)* | `2.39M` | `3.44 Å` (`4.4×` worse!) | `0.2463` | `0.1369` | `0.2503 / 4.85 Å` | `44.2 ms` |

- **Proposition 1 Empirical Proof**: Replacing exact $\psi$-dual readout (`E_{\bar{\pi}}[\psi(y) h(y)]`) with naive $\phi$-ridge breaks adjoint duality and degrades unseen `379 K` unfolding RMSD error by **`4.4×`** (`0.78 Å → 3.44 Å`).
- **Zero-Shot Non-Equilibrium Thermal-Shock Cycle (`320 K → 450 K → 320 K`, `400 ns`)**: Composing $\prod_k e^{\Delta t_k Q(u_d, T_k)}$ analytically captures domain-specific kinetic hysteresis (`1a7gE00` $\alpha/\beta$: `Q_nat 0.97 → 0.46 → 0.72`; fast two-state all-$\alpha$ `1a1zA00`: `0.97 → 0.39 → 0.93`; thermostable all-$\beta$ `1a15A00`: `0.88 → 0.80 → 0.86`) at **`CK = 1.18e-14`** and **`Mass = 1.07e-11`**.

### 3.6 Battle #6B — `DPSA-Bio-3D-AllAtom`: Single-Shot 92-Heavy-Atom (Backbone + All Sidechains) `.pdb` Generation @ `40 ns`

Closing the backbone-only limitation of Battle #5B, `SingleShotAllAtom3DFlowDecoder` extends single-shot 16-step OT-Flow decoding to **all `92` standard heavy atoms of 10-AA `Chignolin CLN025`** (`40` backbone + `52` sidechain heavy atoms, including the `Tyr1/Tyr2/Tyr10` phenol rings, `Trp9` indole ring, `Asp3/Glu5` carboxylates, and `Pro4` pyrrolidine ring; exportable multi-model `.pdb` files in [examples/chignolin_3d_allatom_pdb/](examples/chignolin_3d_allatom_pdb/)). Both zero-hop `DPSA-Bio-3D-AllAtom` and a parameter- & architecture-matched 20-hop autoregressive `DiT-92 CFM` baseline are trained with identical `97`-covalent-bond, `134` 1–3 angle/ring-planarity, and `9` biological L-amino-acid chiral Cα losses:

<p align="center">
  <img src="assets/battle6b_chignolin_allatom_92.png" width="96%" alt="Battle #6B: DPSA-Bio-3D-AllAtom Single-Shot 92-Heavy-Atom (Backbone + All Sidechains) PDB Generation at 40 ns" />
</p>

| Metric @ `40 ns` (`92` Standard Heavy Atoms: `40` Backbone + `52` Sidechains, `7,920` PDBs) | Real CHARMM22* MD | **`DPSA-Bio-3D-AllAtom` (0 Hops)** | `Autoreg DiT-92 CFM` (20 Hops) |
| :--- | :---: | :---: | :---: |
| All-Atom `92`-Heavy-Atom RMSD (`Å`) / Distribution JSD ↓ | `5.00` / `0` | `5.43` / **`0.0158`** *(min `1.35 Å`)* | `4.91` / `0.0063` |
| Backbone `Cα`-RMSD (`Å`) / Distribution JSD ↓ | `3.06` / `0` | `3.37` / **`0.0183`** *(min `0.40 Å`)* | `2.91` / `0.0118` |
| Hydrophobic Aromatic Core `d(Tyr2–Trp9)` (`Å`) / JSD ↓ | `11.57` / `0` | `12.19` / **`0.0283`** | `11.20` / `0.0153` |
| `92`-Atom→2D TICA JSD / $\Delta G$ (`kJ/mol`) ↓ | `0` / `0` | **`0.0496` / `2.86` (`0.68 kcal/mol`)** | `0.0397` / `1.72` |
| `97`-Covalent-Bond MAE / `134` 1–3 Angle & Planarity MAE ↓ | `0.027 Å` / — | **`0.149 Å` / `0.148 Å`** *(beats DiT!)* | `0.151 Å` / `0.148 Å` |
| Biological L-Amino-Acid Chirality (`9` Chiral Cα Centers) ↑ | `100.00%` | **`99.97%`** *(beats DiT!)* | `99.95%` |
| Non-Bonded Steric Clash (`< 1.8 Å`, `3,955` pairs) ↓ | `0.0000%` | **`0.0051%`** (`99.995%` clash-free!) | `0.0033%` |
| **Wall-Clock Latency (`990` / `7,920` All-Atom `.pdb`s)** ↓ | Hours | **`0.35 s` / `2.77 s` (`19.4×` faster!)** | `6.72 s` / `53.75 s` |

### 3.7 Battle #6A — `mdCATH-29` Cross-Protein Zero-Shot Unseen-Domain Thermal Melting & Unfolding (ZERO Domain ID!)

Scaling Battle #5A **`4.8×` to `29` real full-length CATH domains** (`50–87 AA`, `730–1,357` heavy atoms, `722` explicit-water CHARMM22* trajectories, `259,920` frames across `13 all-α`, `6 all-β`, and `10 α/β` folds), we **completely remove domain ID one-hots** and condition every model strictly on a **`34D` sequence + crystal-structure physics descriptor** (`20D` amino-acid composition + `log L` + contact density + Plaxco Relative Contact Order `RCO` + compactness + chemistry fractions + initial DSSP secondary-structure profile). Models train on `23` domains (`{320, 348, 413, 450} K`, $\tau \le 20\text{ ns}$) and are evaluated zero-shot BOTH on **`23` domains at unseen `379 K`** (`115` unseen trajectories) AND on **`6` completely brand-new held-out domains** (`1b06A01`, `1balA00`, `1dkgB02`, `1dofA03`, `1el6A01`, `1gcyA02`) across all `5` temperatures (`150` unseen trajectories, `15× → 300 ns`):

<p align="center">
  <img src="assets/battle6a_mdcath29_crossdomain.png" width="96%" alt="Battle #6A: mdCATH-29 Cross-Protein Zero-Shot Thermal Melting & Unfolding (ZERO Domain ID)" />
</p>

| Model (`mdCATH-29`, `34D` Physics Descriptor ONLY — **ZERO Domain ID**, `15× → 300 ns`) | Params | **`23` Doms @ `379 K` RMSD ↓** | `23` Doms $Q_{\text{nat}}$ ↓ | **`6` Unseen Doms $\rho(Q)$ ↑** | `6` Unseen $Q_{\text{nat}}$ ↓ | `6` Unseen RMSD ↓ | **`300 ns` Latency ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DPSA-Arrhenius-CrossDom` (`34D`, `m=128`)** | `2.40M` | **`0.99 Å` (#1 BEST!)** | `0.0546` | **`0.776`** *(r=0.734)* | `0.1666` | `3.34 Å` | **`100.9 ms` (`171×–290×` faster!)** |
| `AdaLN-DiT CFM (MC=32, 15 Autoreg Hops)` | `4.01M` | `1.04 Å` | **`0.0454`** | **`0.896`** | **`0.1112`** | **`1.68 Å`** | `17,209 ms` (`17.2 s`) |
| `Bio-JEPA-CrossDom` *(Deterministic MSE)* | `193k` | `1.65 Å` | `0.0778` | `0.705` | `0.1422` | `1.80 Å` | `198.0 ms` |
| `VAMPNet-CrossDom` (`m=128`, VAMP-2) | `2.24M` | `1.79 Å` | `0.0991` | `0.482` | `0.1819` | `2.74 Å` | `109.9 ms` |
| `ITO-DDPM (NeurIPS 2023, MC=32, 15 Hops)` | `4.01M` | `2.81 Å` | `0.1979` | `0.648` | `0.1791` | `2.78 Å` | `29,236 ms` (`29.2 s`) |
| *Ablation 1: `14D` Fold-Only (No `20D` AA Comp.)* | `219k` | `1.30 Å` | `0.0732` | *`0.181` (collapses!)* | `0.2393` | `3.46 Å` | `96.1 ms` |
| *Ablation 2: Intra-Domain $\bar{p}_{\text{dom}}$ (Breaks Prop. 1)* | `473k` | *`4.09 Å` (`4.1×` worse!)* | `0.1712` | `0.698` | `0.1923` | `3.47 Å` | `92.0 ms` |

Three controlled scientific findings emerge from Battle #6A:
1. **Amino-Acid Chemistry Is Essential for $T_m$**: Ablating the `20D` amino-acid composition collapses unseen-protein stability ranking `Spearman ρ(Q)` from **`0.776 → 0.181`**.
2. **Global Marginal Requirement (Proposition 1)**: Replacing the global reference marginal $\bar{\pi}$ with per-domain $\bar{p}_{\text{dom}}$ breaks exact dual readout and degrades `23`-domain unseen `379 K` RMSD by **`4.1×`** (`0.99 → 4.09 Å`).
3. **Honest Low-$n$ Cross-Protein Boundary**: With only `n=23` training domains inside a global `m=128` simplex, `DPSA-Arrhenius-CrossDom` achieves **#1 unseen-temperature RMSD (`0.99 Å`, `171×–290×` faster, `CK = 1.03e-14`)**, strong unseen-protein stability ranking (`ρ = 0.776`), and analytic non-equilibrium thermal shock on brand-new proteins, whereas continuous-delta `4.01M AdaLN-DiT` achieves lower unseen-protein absolute RMSD (`1.68` vs `3.34 Å`) at `171×` slower latency—pointing clearly to scaling domain breadth (`500–5,398` `mdCATH` domains, $n \gg m$) or factorized residue-graph semigroups.

---

## 4. Honest Scope Boundaries & Next Engineering Frontier

1. **Controlled Matched-Data Benchmarks vs. Foundation Scale**: All protein comparisons evaluate faithful re-implementations of `VAMPNet`, `ITO-DDPM`, `AdaLN-DiT OT-CFM`, `Koopman`, and `JEPA` under strictly matched data and compute — not against multi-hundred-GPU pretrained checkpoints such as Microsoft's 4.76 GB 3D-coordinate `Timewarp` or *Science 2025* `BioEmu` trained on $>200\text{ ms}$ of MD. Scaling Arrhenius `Graph-DPSA` across `500–5,398` `mdCATH` domains ($n \gg m$) is the clear next engineering milestone.
2. **Cross-Protein Breadth & Multi-Protein SE(3)-Equivariance**: Battle #6B closed the backbone-only limitation by scaling `DPSA-Bio-3D-AllAtom` to **all `92` heavy atoms** (backbone + sidechains, `99.97%` L-chirality, `0.0051%` clash, `19.4×` faster than 20-hop `DiT-92`), and Battle #6A proved zero-ID cross-protein thermal generalization (`#1 0.99 Å` @ `379 K`, `ρ = 0.776` on 6 brand-new proteins). Extending all-atom decoding from Kabsch-aligned single-protein coordinates to SE(3)-equivariant IPA frame-flow across diverse multi-protein pockets and scaling `mdCATH` training domains ($n \gg m$) are the natural next milestones.
3. **Dissipative Domain Boundary (Proposition 3)**: By Dmitriev–Dynkin, finite real Metzler generators excel at thermal/overdamped stochastic physics (MD, DPD, polymer self-assembly, protein folding, chemical kinetics), not frictionless Hamiltonian waves or rigid-body collision mechanics.

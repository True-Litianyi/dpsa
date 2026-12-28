# Dual-Propagator Semigroup Architecture (DPSA): Controlled Continuous-Time Markov Semigroups for Stochastic Molecular Dynamics & Hybrid World Models

**Technical Report (`v5.0.0`)** · Author: Tianyi Li · **[Technical Report PDF (v5.0.0)](paper/DPSA_Technical_Report_v5.0.0.pdf)** · Repository & CPU SDK (`dpsa-engine v5.0.0`): [github.com/True-Litianyi/dpsa](https://github.com/True-Litianyi/dpsa) · **[Formulation Workbench](https://true-litianyi.github.io/dpsa/workbench/)** · **[Interactive 3D Lab](https://true-litianyi.github.io/dpsa/playground/)**

---

## Abstract

Deterministic latent world models (such as JEPA) provably collapse toward conditional expectations across multimodal symmetry-breaking forks in stochastic physical systems, while iterative generative samplers (diffusion and flow matching) incur steep Monte Carlo and $O(\tau)$ autoregressive rollout costs to estimate long-horizon free-energy landscapes and folding kinetics. We introduce the **Dual-Propagator Semigroup Architecture (DPSA)**, an operator-algebraic probabilistic primitive that represents physical states as continuous simplex densities $p(t) \in \Delta^{m-1}$ and evolves them analytically under a control-conditioned continuous-time **Metzler Markov semigroup** $\exp(\tau \mathbf{Q}_\omega(u))$, trained via contrastive density-ratio estimation (exact Binary NCE in Benchmarks 1–3; entropy-regularized InfoNCE with weight EMA in Benchmarks 4–6; exact calibrated CTMC-MLE + Analytic Simplex CRPS over fixed K-Means++ prototypes in Benchmark 7).

We establish three theoretical foundations—(1) **Shared-Geometry Zero-Training Dual Readout**, (2) a parameter-free **Colored-Laplacian Graph-RPA Susceptibility Theorem**, and (3) empirical adherence (`48/48` zero violations, `99.9%` max / `83.8%` median saturation) of the **Dmitriev–Dynkin Spectral Cone Theorem**—and validate DPSA across **two strategic physical scales**:

1. **Strategic Wedge I — Mesoscale 3D Polymer Self-Assembly & Inverse Materials Co-Design (`PYGAMD v1.5.1`, up to 98,304 beads)**:
   - **3-Seed Statistical Rigor (`42, 123, 777`)**: Dual-Scale **`DPSA-v3.1` (`704k`, `m=64`)** achieves **11-OOD Mean Seg MAE = `0.0470 ± 0.0021` | Bond = `0.0259 ± 0.0003`** (zero-shot Cyclic Ring `0.0187 ± 0.0070`, best `0.0089`; 8× volume `L=32` 98.3k beads `0.0381 ± 0.0111`) — outperforming **3-Seed `VAMPNet-3D` (`665k`, `0.1289 ± 0.0029`, identical 29D Graph-RPA encoder)** by **2.74× (`22.9σ` two-sample pooled)**, parameter-matched **`Controlled Koopman` (`0.1120`, `2.7%` negative variances)** by **2.38×**, `Fair 3D-CFM (MC=16)` (`0.0937`) by **2.0×**, and `3D-FNO-JEPA` (`0.1235`) by **2.63×**. *(Note: on 3D spatial polymer fields, `DPSAPolymerV3` integrates the state-dependent coupled Metzler master equation via a damped explicit Euler substep for $O(G^3 m r)$ speed, distinct from the exact linear `matrix_exp` semigroups in Battles #2–#7.)*
   - **Single-Shot 3D Microstructure & SAXS Generation (`DPSA-Hybrid-v3RPA`, `6.31M` total = `704k` DPSA + `5.61M` decoder)**: Generates full 3D concentration volumes and radial SAXS $S(q)$ (`11-OOD SAXS Rel-L1 = 0.476`, `L=32: 0.288`) at **`0.0358` 11-OOD Seg MAE** (`L=32` 98,304 beads: **`0.0063` in `232.3 ms` at MC=4 [`11.5×` faster than 3D-CFM] or `81.8 ms` at MC=1 [`32.5×` faster]**) vs autoregressive `Fair 3D-CFM (MC=16)` (`2,661 ms`).
   - **Exact `ETD-1` Spatial Integrator & Calibrated Cross-Topology Chain-Stress (`v1.0.0` Upgrade, Pillar #5A)**: Replacing damped explicit Euler with exact Exponential Time Differencing (`DPSAPolymerV3(integrator="etd1")`) preserves `~2.4e-7` fp32 mass conservation & strict positivity even at `dt = 5.0` and outperforms Euler at every coarse step (`dt=1.0: 0.0548 vs 0.0593`). A zero-peeking `CalibratedStressHead` (trained strictly on the 2,000 training MD runs) cuts internal chain-stress MAE by **`3.3×` (`0.0301 → 0.0091`)** and flips cross-topology ranking on the 5 real `PYGAMD`-verified co-design candidates from **`ρ = -0.200 → +0.900`** (held-out OOD suites: `MAE 0.0326 → 0.0112`, **`ρ = 0.204 → 0.958`**!).
   - **Closed-Loop Differentiable Multi-Objective Inverse Co-Design Verified in Real 3D `PYGAMD` MD & CPU Workbench (`dpsa-engine v1.0.1`)**: Screens **10 candidate polymer architectures × differentiable 3-stage thermal annealing optimization** in **`22.1 s` total** (`~2.1 s` each), directly verified across all 5 Pareto candidates inside real 12,288-bead 3D `PYGAMD v1.5.1` MD (`Triblock 0.0103`, `Linear A6B6 0.0107`, `Star4 A5B12 0.0224` [under-segregating `0.184` vs `0.26`, `StressMAE = 0.0080`], `Star5 0.0309`, `Ring A8B8 0.0535`). Packaged as an installable zero-GPU Python SDK (`dpsa-engine v1.0.1`, `pip install -e .`, CLI `dpsa-sim` with batch CSV screener `dpsa-sim batch`, printable HTML/SVG engineering spec report generator `dpsa-sim report`, JSON REST API + dual-mode **Polymer Formulation Engineering Workbench** at `dpsa-sim serve` and `/workbench/`; laptop CPU 3-stage inverse solve in **`257 ms`**, `9/9` unit + PyTorch physics-invariant tests passing) plus an offline 3D browser lab (`20.4 ms` forward, `Ring MAE = 0.0101`, `< 1 s` inverse solve).
2. **Strategic Wedge II — All-Atom Protein Folding, Stereochemical 92-Atom & Cross-Protein SE(3) 3D `.pdb`, Continuous 2D-GMM, Exact Detailed-Balance Thermodynamics, `ESM-2` Fusion & Real Wet-Lab Benchmarks (`v1.0.0`)**:
   - **Benchmarks 8–10 (`v1.0.0` Five-Pillar Upgrade)**:
     - **Breaking the `m=256` Bin Ceiling + Exact Detailed Balance (`Benchmark 8`, `mdCATH-4704`, exact `30k × 512` budget, 3 seeds)**: Pairing `DPSA` with **`Continuous2DGMMHead`** sets new all-time equal-budget records on all 470 zero-homolog unseen proteins: **`DPSA-GNM-GMM` (`3.17M`, `929 ms`)** reaches **`RMSD = 1.277 ± 0.010 Å`**, **`EndRMSD = 1.502 ± 0.007 Å` (`>4σ`)**, **`Rg = 0.523 Å`**, **`R² = 0.811`**, **`ρ_470 = 0.845`**, **`W1 = 1.750 Å`**, **`2D-JSD = 0.0059`**; fusing `64D` `ESM-2 (150M)` PCA (**`DPSA-ESM2-GNM-GMM`**, `3.18M`, **`916 ms` = `71.8×` faster than `AdaLN-DiT 65.8 s`!**) sets **#1 `W1 = 1.728 ± 0.012 Å` (beating `AdaLN-DiT 1.746 Å` & `EDM 1.801 Å`!)**, **#1 `Rg = 0.518 ± 0.003 Å` (`>10σ`)**, **#1 `EndRMSD = 1.501 Å`**, **#1 `Seen-379K = 0.771 Å`**, and **`RMSD = 1.278 ± 0.011 Å`**. Enforcing exact Detailed Balance (**`DPSAThermoDBModel`**, `2.93M`, `957 ms`) guarantees **`DB = 3.18 × 10⁻¹⁸`**, **`Ṡ_eq = 5.32 × 10⁻³³`**, **`max |Im(λ)| = 0.000`**, **`2D-JSD = 0.0045` (`0.0039` with ESM-2)**, and direct physical $\Delta G_{379}$ readout (`ρ = 0.697` with unseen `379 K` MD RMSD), while controlled `+Curl` (`1.2811 Å`, `JSD = 0.0044`) causally isolates irreversible coarse-grained unfolding flow.
     - **`ESM-2` Multimodal Fusion & Real Wet-Lab Benchmarks (`Benchmark 9`, `Meltome Atlas` & `MegaScale`)**: Sequence-only `SeqOnly-ESM2-ThermoDB` (`DB = 3.5×10⁻¹⁸`, `JSD = 0.0030`) achieves positive **pure zero-shot (`n=0` wet-lab labels)** transfer across ALL 4 experimental assays (`Meltome T_m ρ = +0.115`, `MegaScale dG_ML ρ = +0.128`, `MegaScale ddG_ML pooled ρ = +0.143` & **mean per-WT `ρ = +0.190` across `51` unseen wild-types**); on `Meltome Atlas` (`2,024` cluster-split test °C), `DPSA-Thermo + ESM-2` improves ultra-few-shot ranking (`n=50: 0.422 ± 0.009 vs 0.414 ± 0.033`, `3.5×` tighter std) and reaches `5.53 °C / r = 0.821`; on protein-disjoint `MegaScale dG_ML`, compact `DPSA-ThermoOnly` prevents `1280D ESM-2` overfitting (`1.168 vs 1.269 kcal/mol`, `ρ = 0.132 vs 0.077`), while `1280D ESM-2 Δ` leads supervised single-point `ddG_ML` (`ρ = 0.592` vs `0.560` / `0.377`).
     - **Per-Residue `Graph-DPSA-v3`, Zero-Shot `SE(3)` Cross-Protein 3D `.pdb` & 92-Atom Stereochemistry (`Benchmark 10`)**: `Graph-DPSA-v3` (`282k`, `16^L ~ 10^90` states, exact ETD-1) beats static crystal GNM (`0.584 vs 0.500`) and 15-hop `ResFlow MC=16` (`0.534`, `7.6×` faster) on 36 unseen CATH domains; **`DPSA-SE3-CrossProt-3D`** (zero-hop 16-step strictly SE(3)-equivariant `1.1×10⁻¹⁶` fp64 residue-frame flow) **sweeps EVERY metric over matched 15-hop Autoreg `SE(3)-Flow` across 36 unseen domains (`720` PDBs @ 300 ns: `3D RMSD 3.31 vs 4.10 Å`, `Rg 1.52 vs 1.84 Å`, `3D ρ 0.690 vs 0.600`, `Hotspot ρ 0.441 vs 0.341`, `Bond 0.051 vs 0.058 Å`, `Clash 0.0004%`) at `13.3×` speedup (`0.94 s vs 12.45 s`)**; and 92-atom Chignolin `SC-Proj` cuts **97-bond MAE `9.0×` (`0.149 → 0.0166 Å`, tighter than real MD `0.0275 Å`!)**, angle MAE `9.8×` (`0.0151 Å`), clashes `15×` (`0.0003%`), and achieves **`100.00%` L-chirality** (`18.4×` faster than 20-hop `DiT-92`).
   - **Benchmark 7 — `mdCATH-4704` Cross-Protein 9-Paradigm Benchmark (`4,704` Real Full-Length CATH Domains, `50–500 AA`, `112,847` Explicit-Water Trajectories, `36.1M` Frames — ZERO Domain ID & ZERO Homolog Overlap!)**: Scaling Benchmark 6A by **`162×`** (`4,234` train / **`470` completely unseen zero-homolog test proteins**, `0` PDB4 overlap, `0` CATH H-superfamily overlap, `< 20%` sequence identity; `2,350` unseen `(protein, T)` conditions, `15× → 300 ns`), **`DPSA-GNM-CRPS` (`3.17M` params — `17%` smaller than `3.83M` DiT/EDM/ITO)** combines an `80D` crystal-graph Colored-Contact-Laplacian GNM spectrum, Flory/$R_{g,0}$-dimensionless unfolding simplex (`m=256`), `20` shared universal Metzler transition modes with Gibbs–Helmholtz temperature modulation, exact calibrated CTMC-MLE, and closed-form **Analytic Simplex CRPS / Energy Score** ($\text{CRPS}(p,y) = \sum_j p_j \|w_j-y\|_2 - \frac{1}{2} p^\top D p$, Gneiting & Raftery *JASA* 2007). Across **3 random seeds (`42, 123, 777`) vs. 8 mainstream SOTA paradigms**:
     - **Strict Equal-Pair-Budget (`30,000 × 512 = 15.36M` pairs, 3 seeds)**: `DPSA-GNM-CRPS` (**`1.01 s`** idle H100 / `1.13 ± 0.17 s` 3-seed mean) achieves **`1.320 ± 0.014 Å`** RMSD (tying MC=32 `AdaLN-DiT 1.314 ± 0.018` & `EDM 1.316 ± 0.015`, beating `ITO-DDPM 1.349` and single real MD `1.388 Å`), sweeps **#1** on End-State Melting RMSD (**`1.530 ± 0.016 Å`** vs `1.556`/`1.557`), $R_g$ (**`0.537 ± 0.001 Å`**, `>3σ`), $R^2$ (**`0.808 ± 0.003`**, `>3.5σ`), pooled $\rho$ (**`0.897`**), **tie-aware 470-protein mean $\rho$ (`0.844 ± 0.004` vs `DiT 0.823`)**, and **wins all `5/5` individual fixed temperatures** (`320–450 K`) at **`65×` speedup** — AND beats **single-sample `AdaLN-DiT (MC=1, 1.92 s, 1.981 Å RMSD, 2.241 Å EndRMSD)`** by **`-0.66 Å` (`-33%`) while running `1.9×` faster**!
     - **Wall-Clock-Advantage (`35k` steps, `6.2 min` H100 train time `< 40%` of DiT's `15.9 min`, 3 seeds)**: Reaches **#1 OVERALL Unseen 0–300 ns RMSD (`1.302 ± 0.010 Å`)**, **#1 EndRMSD (`1.509 ± 0.012 Å`, `>4σ`)**, **#1 $R_g$ (`0.534 ± 0.003 Å`, `>5σ`)**, and **#1 $R^2$ (`0.812 ± 0.004`, `>5σ`)** in **`0.95 s`** (`44×–70×` faster than MC=32 generative SOTAs), preserving exact semigroup invariants (`CK = 4.8e-14`, `0%` negative prob vs `Controlled Deep Koopman 48.4%`), sweeping **6/6 power-law domain scales (`n=25 → 4,234`, up to `10.9×` better 2D-JSD at `n=300`)**, and passing all 4 controlled mechanistic ablations!
   - **`Timewarp 2AA` (40 Unseen Dipeptides, 3 Seeds, 5× Extrap → 5 ns)**: `DPSA-Bio` (`687k`, **`7.7 ms`**) achieves **`JSD = 0.0124 ± 0.0006`** and **$\Delta G = 0.968 ± 0.015\text{ kJ/mol}$ (`0.23 kcal/mol`)** — beating `2.9×`-larger `AdaLN-DiT CFM (MC=32, 191 ms)` (**24.8× faster**), `ITO-DDPM (MC=32, 285 ms)` (**37.0× faster**), `VAMPNet` (`2.8×` worse JSD), `Bio-Koopman` (`25%` negative prob), and `Bio-JEPA` (`17.61 kJ/mol`).
   - **`Timewarp 4AA-large` (16 Official Unseen `100 ns` Tetrapeptides, 20× Extrap → 20 ns)**: `DPSA-Bio` (`939k`, **`12.4 ms`**) achieves the **BEST Official 2D TICA JSD (`0.0451`)** and unseen folding $R_g$ (`0.20 Å`) while widening its speedup to **54.6×–70.0×** over `3.16M AdaLN-DiT CFM` and `ITO-DDPM`.
   - **Real 10-AA `Chignolin CLN025` (`19.85 µs` Explicit-Water CHARMM22* MD, 20× → 40 ns) + `DPSA-Bio-3D` (40 Backbone) & `DPSA-Bio-3D-AllAtom` (ALL 92 Heavy Atoms + Sidechains!)**:
     - Analytic **`DPSA-Bio` (`m=64`, `210k`, `1.15 ms`)** achieves `40 ns TICA JSD = 0.0266`, BEST $\Delta G = 1.32\text{ kJ/mol}$ (`0.32 kcal/mol`), `FoldKin = 0.0382` (`2.20×` better than `VAMPNet`), `d(Asp3–Thr8) = 0.07 Å`, `Rg = 0.02 Å`, `CK = 0.00e+00` — running **`431×–733×` faster than MC=1** and **`11,980×–19,551×` faster than MC=32** 20-hop `3.79M AdaLN-DiT CFM` (`13.80 s`, `0.0692 JSD`) and cosine-schedule `ITO-DDPM` (`22.52 s`, `0.0224 JSD`).
     - **`DPSA-Bio-3D` (Benchmark 5B, 40 Backbone Heavy Atoms, Single-Shot)**: Generates `7,920` `.pdb` conformers in **`424.2 ms` vs `7,735.3 ms` (`18.2×` faster)** (`0.32 Å` min folded RMSD, `0.61 kcal/mol`, `0.0008%` clash, `4.2×` less drift).
     - **`DPSA-Bio-3D-AllAtom` (Benchmark 6B, ALL `92` Heavy Atoms = 40 Backbone + 52 Sidechains, Single-Shot)**: Scales single-shot 16-step 3D decoding to **all `92` heavy atoms** (including Tyr1/2/10 phenol rings, Trp9 indole ring, Asp3/Glu5 carboxylates, Pro4 ring) with matched `97`-bond, `134` 1–3 angle/ring-planarity, and `9`-chiral-Cα losses: **`99.97%` L-amino-acid chirality** (beating `DiT-92` `99.95%`), **`0.149 Å` 97-bond MAE** (beating `DiT-92` `0.151 Å`, still `5.4×` real MD thermal spread `0.027 Å`), **`0.0051%` non-bonded clash** (`≈ 0.20`/conformer), `Tyr2–Trp9` aromatic core `JSD = 0.0283`, `92-atom→TICA ΔG = 0.68 kcal/mol`, running **`19.4×` faster** than 20-hop `DiT-92` (**`2.77 s` vs `53.75 s`** for `7,920` all-atom `.pdb`s; `~194×` at 400 ns), while 20-hop `DiT-92` achieves tighter distributional JSDs!
   - **Prior Full-Length `mdCATH` Stepping Stones (Benchmarks 5A `mdCATH-6` & #6A `mdCATH-29`)**: `DPSA-Arrhenius` achieved `#1 0.78 Å` @ unseen `379 K` across `6` domains (`148×–254×` faster than DiT & cosine-fixed ITO) and matched `~0.99 Å` @ unseen `379 K` across `23` domains (`171×–314×` faster, `ρ_pool = 0.776` / 6-prot mean `0.486` verified via matched-`2.40M` single-factor ablations) while identifying low-$n$ breadth (`n=23`) as the exact bottleneck now decisively conquered in Benchmark 7!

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
3. **Contrastive & Calibrated Training Objectives**: Exact Binary NCE in Benchmarks 1–3 has unique Bayes optimum $p_\tau(y \mid x, u)/\bar{\pi}(y)$ with zero collapse penalties; Benchmarks 4–6 use softmax-normalized dual InfoNCE with lightweight marginal-uniformity regularization (`ent_bar`) and weight EMA; Benchmark 7 uses fixed K-Means++ RBF prototypes with exact calibrated CTMC-MLE + closed-form Analytic Simplex CRPS.

### 1.2 Proposition 1 (Shared-Geometry Zero-Training Dual Readout)

State encoders $\phi_\theta(x)$ and $\psi_\eta(y)$ MUST depend strictly on physical state geometry ($x, y$) with **zero dependence on control/sequence identity $u$**. Under this separation, for *any* post-hoc observable $h: \mathcal{X} \to \mathbb{R}^d$ and *any* unseen sequence/chemistry $u$:

$$\mathbb{E}_{y \sim p_\tau(\cdot \mid x, u)}[h(y)] \;=\; \big(\phi_\theta(x)^\top e^{\tau \mathbf{Q}_\omega(u)}\big)\,\mathbf{w}_h, \qquad \mathbf{w}_h = \mathbb{E}_{y \sim \bar{\pi}}\!\big[\psi_\eta(y)\,h(y)\big].$$

*Empirical Diagnostic*: Enforcing strict geometry separation on `Timewarp 2AA` slashed zero-shot error by **4.1×–4.5×** (`JSD: 0.0450 → 0.0110`, `ΔG: 1.94 → 0.883 kJ/mol`, `KinStay: 0.1089 → 0.0239`).

### 1.3 Proposition 2 (Colored-Laplacian Graph-RPA Susceptibility Theorem)

For any covalent polymer graph $G = (V, E)$ with unnormalized Graph Laplacian $L(G) = D - A$, Moore–Penrose pseudoinverse $L^+(G)$, and centered species indicators $\delta_s(i) = \mathbf{1}[\text{type}(i)=s] - f_s$, the exact parameter-free effective diblock microphase susceptibility length between species $(s, t)$ is:

$$N_{\text{RPA}}^{(s,t)}(G) \;=\; \sqrt{\frac{12}{V}\,\frac{\max\!\big(0,\; -\delta_s^\top L^+(G)\,\delta_t\big)}{\max(f_s f_t,\, 10^{-4})}}.$$

Exact analytical values (zero trainable parameters): Linear `A6B6` = `12.08`, Triblock `A3B6A3` = `6.16`, Cyclic Ring `A6B6` = **`6.16`** (exact Marko–Witten equivalence!), Alternating 5-Block `ABABA` = `4.47`, Gen-2 Dendrimer `A4B12` = `3.94`. Dual-Scale `DPSA-v3.1` retains both microphase susceptibility ($\chi N_{\text{RPA}}$) and global Rouse blend dilution ($\chi N g_{\text{topo}} f_{\text{mol}}$).

### 1.4 Proposition 3 (Dmitriev–Dynkin Spectral Cone — Fundamental Domain Boundary)

Any real $m\times m$ Metzler generator $\mathbf{Q}$ obeys $\max_{\lambda \in \sigma(\mathbf{Q})\setminus\{0\}} |\operatorname{Im}\lambda / \operatorname{Re}\lambda| \le \cot(\pi/m)$. Across 48 runs ($m \in \{3..32\}$), 48/48 learned generators strictly obey this ceiling with zero violations (`max = 99.9%`, `median = 83.8%`, `mean = 83.1%`, `min = 55.1%`), formally establishing DPSA's domain as **dissipative thermal/stochastic dynamics** rather than frictionless Hamiltonian waves or rigid-body collisions.

<p align="center">
  <img src="assets/battle1_dmitriev_dynkin_cone.png" width="96%" alt="Quantitative Verification of Proposition 3: Dmitriev-Dynkin Spectral Cone Saturation" />
</p>

---

## 2. Strategic Wedge I: Mesoscale 3D Polymer Self-Assembly & Inverse Co-Design (`PYGAMD v1.5.1`)

### 2.1 11-Suite Zero-Shot OOD Benchmark, 3-Seed Rigor (`DPSA-v3.1` vs `VAMPNet-3D`), & Controlled Koopman Ablation

All models are trained on identical 3,000 `PYGAMD v1.5.1` 3D trajectories (`L=16`) and evaluated zero-shot across 11 unseen multi-stage OOD suites (including zero-shot Cyclic Ring, 5-Block ABABA, 5-Arm Star, Gen-2 Dendrimer, and 8× volume `L=32` 98,304-bead boxes):

<p align="center">
  <img src="assets/battle1_master_ablation.png" width="96%" alt="Benchmark 1 Complete: 11-OOD Polymer Benchmark, Controlled Koopman Ablation & Pareto Frontier" />
</p>

| Model (All Trained on Identical 3,000 3D PYGAMD Runs) | Params | Ring `A6B6` *(0 in tr)* | 5-Block `ABABA` *(0 in tr)* | Dendrimer *(0 in tr)* | 5-Arm Star *(0 in tr)* | 3-Comp ABC `L=24` | 8× Vol `L=32` (98k) | **11-OOD Mean Seg** | **11-OOD Bond** | `L=32` Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `VAMPNet-3D` *(Nature Comm., VAMP-2, 29D GNN, 3 seeds)* | `665k` | `0.0866` | `0.1658` | `0.1996` | `0.0919` | `0.1037` | `0.1175` | `0.1289 ± 0.0029` | `0.0353 ± 0.0029` | `42.0 ms` |
| `3D-FNO-JEPA` *(MLP Probes)* | `2.00M` | `0.0748` | `0.1151` | `0.1144` | `0.1084` | `0.1359` | `0.1214` | `0.1235` | `0.0378` | `69.0 ms` |
| **`Controlled Koopman` *(No Metzler! Identical 704k GNN)*** | **`704k`** | `0.1291` | `0.1390` | `0.2509` *(5% neg)* | `0.1111` | `0.0692` | `0.0780` | **`0.1120`** *(2.7% neg)* | `0.0431` | `29.1 ms` |
| `Fair 3D-CFM (MC=16, Autoreg)` | `2.33M` | `0.1068` | `0.1687` | `0.0502` | `0.1053` | `0.2470` | `0.0368` | `0.0937` | `0.0258` | `2,661 ms` |
| `DPSA-v3 Graph-RPA (m=64)` | `704k` | `0.0168` | `0.0354` | `0.0480` | **`0.0212`** | `0.0276` | `0.0330` | `0.0504` | `0.0268` | `33.7 ms` |
| **`DPSA-v3.1 Dual-Scale (m=64, 3 Seeds 42/123/777)`** | **`704k`** | **`0.0187 ± 0.0070`** *(s42: `0.0089`)* | **`0.0363 ± 0.0012`** | **`0.0486 ± 0.0061`** | `0.0465 ± 0.0065` | **`0.0271 ± 0.0037`** | **`0.0381 ± 0.0111`** | **`0.0470 ± 0.0021`** | **`0.0259 ± 0.0003`** | **`30.9 ms`** |
| **`DPSA-Hybrid-v3RPA` (Single-Shot 12-Step Full 3D Vol!)** | `6.31M` *(704k+5.61M)* | **`0.0048`** | **`0.0195`** | **`0.0320`** | `0.0450` | **`0.0212`** | **`0.0063`** | **`0.0358`** *(SAXS `0.476`)* | — | **`232 ms` (MC=4, 11.5×) / `81.8 ms` (MC=1, 32.5×)** |

<p align="center">
  <img src="assets/battle1_hybrid_v3rpa_3d_saxs.png" width="96%" alt="DPSA-Hybrid-v3RPA Zero-Shot 3D Neural Microstructures and Radial SAXS S(q)" />
</p>

### 2.2 Closed-Loop Differentiable Inverse Design & 10-Architecture Multi-Objective Co-Design Verified in Real 3D `PYGAMD` MD

Backpropagating directly through 40 continuous-time 3D semigroup steps solves 3-stage annealing protocols in **`~2.1 s`**, verified inside real 12,288-bead 3D `PYGAMD v1.5.1` MD:
- **Single-Topology Closed-Loop Verification**: Unseen `Ring A6B6` (`MD MAE = 0.0323`), Unseen `Star5 A6B9` (`0.0305`), Unseen `Pentablock ABABA` (`0.0470`), `Linear A6B6` (`0.0185`).
- **10-Architecture Multi-Objective Co-Design (`22.1 s` total screening)**: Simultaneously targets a 3-stage annealing profile (`0.26 → 0.09 → 0.26`) while ranking zero-training internal chain-stretch stress $\langle r^2 \rangle$. Direct real 12,288-bead 3D `PYGAMD` MD verification of all 5 Pareto candidates confirms `Triblock` (`Seg MAE = 0.0103`, `Stress MAE = 0.0135`, `MD Stress = 0.9511`), `Linear A6B6` (`Seg MAE = 0.0107`, `MD Stress = 0.8855`), `Unseen Star4 A5B12` (`Seg MAE = 0.0224`, `MD Stress = 0.9054`, `Stress MAE = 0.0080`, though under-segregating at `0.1841` vs `0.26`), `Unseen Star5` (`Seg MAE = 0.0309`, `Seg20k = 0.252 ± 0.004`, `MD Stress = 0.9615`), and `Unseen Ring A8B8` (`Seg MAE = 0.0535`, `Seg20k = 0.3312`, `MD Stress = 0.8920`). We candidly note that `Linear A6B6` (`0.8855`) and `Ring A8B8` (`0.8920`) had lower MD chain stretch than `Star4` (`0.9054`), and cross-topology stress ranking across the 5 verified candidates remained noisy (`Spearman ρ = -0.20`).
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
  <img src="assets/battle2_ai4bio_timewarp.png" width="96%" alt="Benchmark 2 AI4Bio: Unseen Peptide Ramachandran Free Energy Surfaces, Kinetics and Pareto" />
</p>

<p align="center">
  <img src="assets/battle2_sota_3seed_pareto.png" width="96%" alt="3-Seed Multi-Paradigm Benchmark on Timewarp 2AA" />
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

### 3.2 Benchmark 3 — `Microsoft Timewarp 4AA-large` (16 Official Unseen `100 ns` Tetrapeptides, 20× Extrap → 20 ns)

<p align="center">
  <img src="assets/battle3_4aa_tica_sota.png" width="96%" alt="Benchmark 3 Complete: Real All-Atom 4AA Tetrapeptide 2D TICA & O(1) vs O(tau) Horizon Scaling" />
</p>

| Model (16 Official Unseen `4AA-large/test` 100 ns Tetrapeptides, 20× → 20 ns) | Params | Official 2D TICA JSD ↓ | TICA $\Delta G$ (`kJ/mol`) ↓ | 3-Plane Rama JSD ↓ | Rama $\Delta G$ (`kJ/mol`) ↓ | 20 ns Kinetics ↓ | Unseen $R_g$ / $d_{\text{end}}$ ↓ | Latency (`ms`) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DPSA-Bio 4AA (m=64, O(1) Semigroup)`** | **`939k`** | **`0.0451`** | `2.655` | `0.0411` | `1.796` | `0.0534` | **`0.20 Å / 0.40 Å`** | **`12.4 ms`** *(54.6×–70× faster!)* |
| `AdaLN-DiT FlowMatch (MC=32, 20 Hops)` | `3,161k` *(3.4×)* | `0.0565` | **`2.412`** | **`0.0358`** | **`1.721`** | `0.0354` | — | `676.5 ms` *(54.6× slower)* |
| `ITO-DDPM (NeurIPS 2023, MC=32, 20 Hops)` | `3,161k` *(3.4×)* | `0.0524` | `2.766` | `0.0415` | `2.105` | **`0.0289`** | — | `867.0 ms` *(70.0× slower)* |
| `Factorized Graph-DPSA` (`m_loc=16/32/64` → `262k` states) | `182k–529k` | — | — | `0.0834–0.0930` | `1.848–2.006` | `0.0619–0.0700` | `mass=4.4e-16` | `91.5–294.8 ms` |
| `VAMPNet (Nature Comm., VAMP-2)` | `824k` | `0.0930` *(2.1× worse)* | `2.439` | `0.0947` *(2.3×)* | `2.174` | `0.1362` *(2.6×)* | — | `3.4 ms` |
| `Bio-JEPA 4AA` *(Barrier Collapse!)* | `342k` | `0.6687` | `19.19` | `0.6543` | `13.97` | — | — | `10.6 ms` |

### 3.3 Benchmark 4 — Real 10-Residue Fast-Folding Protein (`Chignolin CLN025`, `19.85 µs` Explicit-Water CHARMM22* MD, 20× Extrap → 40 ns)

We extract 397 independent unbiased 50 ns explicit-water CHARMM22* + TIP3P trajectories at `350 K` (`19.85 µs` aggregate, **333 real folding events + 316 real unfolding events**, Figshare `13858898`, Pérez & De Fabritiis) of the 10-residue $\beta$-hairpin miniprotein **Chignolin `CLN025` (`YYDPETGTWY`)**, split strictly at the trajectory level into **298 train (`14.90 µs`)** and **99 completely unseen test trajectories (`4.95 µs`, 990 folding/unfolding test starts)**. All models train ONLY on short lags $\tau \in [0.1, 2.0]\text{ ns}$ and extrapolate **20× to `40 ns`** (`400×` elementary step):

<p align="center">
  <img src="assets/battle4_chignolin_10aa_folding.png" width="96%" alt="Benchmark 4 Complete: Real 10-Residue Fast-Folding Protein Chignolin CLN025 40 ns Folding Landscapes, Reversible Kinetics & Pareto" />
</p>

| Model (Real 10-AA `Chignolin CLN025`, 99 Unseen 50 ns Trajs, 20× → 40 ns) | Params | 40 ns 2D TICA JSD ↓ | 40 ns $\Delta G$ (`kJ/mol`) ↓ | Fold/Unfold Kin (`0.1→40 ns`) ↓ | Zero-Train $d(\text{Asp3–Thr8})$ ↓ | Zero-Train $R_g$ ↓ | 40 ns Latency (`990` Ensembles) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DPSA-Bio Chignolin (m=64, O(1) Analytic)`** | **`210k`** | `0.0266` | **`1.32`** (`0.32 kcal/mol`) | `0.0382` | **`0.07 Å`** | **`0.02 Å`** | **`1.15 ms`** *(**431×–733× < MC1 · 11,980×–19,551× < MC32**)* |
| `DPSA-Bio Chignolin (m=128)` | `255k` | `0.0293` | `1.38` | `0.0561` | `0.20 Å` | **`0.01 Å`** | `17.3 ms` *(CK `2.4e-16`, $t_2=210.7\text{ ns}$)* |
| **`Graph-DPSA-v2` ($L=8$, $m_{\text{loc}}=16 \Rightarrow 4.29\times 10^9$ states!)** | **`195k`** | `0.1201` *(linear ridge)* | `2.87` | `0.0545` *(1.54× < VAMPNet!)* | `0.66 Å` | **`0.00 Å`** | `47.5 ms` *(Exact `matrix_exp` substeps)* |
| `VAMPNet (Nature Comm., Fixed-Lag MSM)` | `103k` | **`0.0218`** | `1.35` | `0.0841` *(2.20× worse!)* | `0.24 Å` *(3.4×)* | `0.08 Å` *(4.0×)* | **`0.22 ms`** |
| `AdaLN-DiT FlowMatch (MC=32 / MC=1, 20 Hops)` | `3,789k` *(18×)* | `0.0692` / `0.0778` | `1.63` / `1.88` | **`0.0204`** / `0.0247` | `0.27 Å` *(3.9×)* | `0.07 Å` | `13,799 ms` (`11,980×`) / `496 ms` (`431×`) |
| `ITO-DDPM (Cosine-Fixed, MC=32 / MC=1, 20 Hops)` | `3,789k` *(18×)* | `0.0224` / `0.0321` | `1.76` / `2.35` | `0.0294` / `0.0325` | `0.18 Å` / `0.13 Å` | `0.08 Å` | `22,519 ms` (`19,551×`) / `843 ms` (`733×`) |
| `Bio-JEPA` *(Latent MSE — Folding Collapse!)* | `305k` | `0.4134` | `6.48` | `0.1667` | **`3.31 Å`** | **`0.95 Å`** | `3.7 ms` |

*Audit & `v1.0.0` Exact 3-Seed Matched-Budget Verification (`Pillar #5B`)*: (1) `ITO-DDPM` uses the corrected cosine schedule ($\bar{\alpha}_T=10^{-4}$); (2) to close the `v0.8.1` batch-size note (`384` vs `256`), `v1.0.0` re-ran Benchmark 4 across **3 random seeds (`42, 123, 777`) at strictly identical `20,000 × 256 = 5.12M` pairs for EVERY model** (RTX 4090, 990 ensembles @ 40 ns): **`DPSA-Bio (m=64, 9.3 ms)`** (`JSD = 0.0409 ± 0.0035`, **`ΔG = 1.94 ± 0.09 kJ/mol`**, `Kin = 0.0681 ± 0.0028` — `1.61×` better kinetics than `VAMPNet` `0.1098 ± 0.0016`) beats BOTH **single-sample `AdaLN-DiT (MC=1, 839 ms: JSD 0.0486, ΔG 2.83)`** (`90×` faster & `-0.89 kJ/mol`!) and **`Cosine ITO-DDPM (MC=1, 1,052 ms: JSD 0.0538, ΔG 2.58)`** (`113×` faster & `-0.64 kJ/mol`!), and beats **`MC=32 AdaLN-DiT (15.61 s: JSD 0.0332, ΔG 2.05)`** on free energy at **`1,678×` speedup** (`2,169×` faster than `MC=32 ITO-DDPM 20.17 s: JSD 0.0359, ΔG 1.74`)!

### 3.4 Benchmark 5B — `DPSA-Bio-3D`: Single-Shot 16-Step 3D All-Atom Backbone `.pdb` Generator (Zero Hops @ `40 ns`)

To close the 3D Cartesian coordinate gap relative to coordinate samplers (`Timewarp` / `BioEmu`), `DPSA-Bio-3D` pairs the frozen `m=64` Chignolin semigroup with a **Single-Shot 16-Step 3D Backbone OT-Flow Decoder** generating all **40 heavy backbone atoms (`N, Cα, C, O` in Å)** directly as PyMOL/ChimeraX-loadable multi-model `.pdb` ensembles ([examples/chignolin_3d_pdb/](examples/chignolin_3d_pdb/)) with **ZERO autoregressive hops**:

<p align="center">
  <img src="assets/battle5b_chignolin_3d_pdb.png" width="96%" alt="Benchmark 5B: DPSA-Bio-3D Single-Shot 3D All-Atom Backbone PDB Generation at 40 ns" />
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

### 3.5 Benchmark 5A — `mdCATH` Multi-Temperature Full-Domain Protein Thermal Melting & Zero-Shot Unseen `379 K` Unfolding Kinetics

Equilibrium Boltzmann generators such as *Science 2025* `BioEmu` have **no time axis $\tau$**, **no unfolding kinetics**, and **no non-equilibrium temperature schedule $T(t)$**. We benchmark across **6 real full-length CATH protein domains** from `compsciencelab/mdCATH` (`53–87 AA`, `916–1,357` heavy atoms, spanning `all-α`, `all-β`, and `α/β` folds: `1a02F00`, `1a0aA00`, `1a15A00`, `1a1zA00`, `1a6sA00`, `1a7gE00`) × **5 temperatures (`320, 348, 379, 413, 450 K`)** = `150` explicit-water CHARMM22* trajectories (`57,000` frames). All models train strictly on **`{320, 348, 413, 450} K`** (replicates `0..3`) and short lags $\tau \le 20\text{ ns}$, and are evaluated **zero-shot at completely unseen `T = 379 K`** (all 30 unseen trajectories) plus unseen replicate `#4` across all 5 temperatures, extrapolating **`15×` to `300 ns`**:

<p align="center">
  <img src="assets/battle5a_mdcath_thermal_melting.png" width="96%" alt="Benchmark 5A: mdCATH Multi-Temperature Full-Domain Protein Thermal Melting & Zero-Shot 379 K Unfolding" />
</p>

| Model (6 Full-Length `mdCATH` Domains `53–87 AA`, `15× → 300 ns`) | Params | **Zero-Shot `379 K` RMSD ↓** | **Zero-Shot `379 K` $Q_{\text{nat}}$ ↓** | **Zero-Shot `379 K` $f_{\text{SS}}$ ↓** | **5-Temp Melt $Q_{\text{nat}}$ / RMSD ↓** | **`300 ns` Latency (30 Curves) ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DPSA-Arrhenius` (`m=128`, Explicit Eyring $1/T$)** | `2.39M` | **`0.78 Å` (#1 BEST!)** | `0.0569` | `0.0516` | `0.0924 / 1.77 Å` | **`58.3 ms` (`148×–254×` faster!)** |
| `ITO-DDPM (Cosine-Fixed, MC=32, 15 Hops)` | `4.00M` | `0.92 Å` | `0.0445` | `0.0397` | **`0.0451 / 1.21 Å`** | `14,823.0 ms` (`14.82 s`) |
| **`DPSA-Thermal` (`m=96`, Compact Arrhenius)** | **`775k`** | `0.96 Å` | `0.0664` | `0.0518` | `0.0956 / 1.74 Å` | **`46.1 ms` (`187×–322×` faster!)** |
| `AdaLN-DiT CFM (MC=32, 15 Autoreg Hops)` | `4.00M` | `1.12 Å` (`1.44×` worse) | **`0.0400`** | **`0.0351`** | `0.0604 / 1.64 Å` | `8,631.0 ms` (`8.63 s`) |
| `AdaLN-DiT / ITO (MC=1, 15 Autoreg Hops)` | `4.00M` | `1.22 / 1.12 Å` | `0.0510 / 0.0525` | `0.0435 / 0.0532` | `0.0664 / 1.71` · `0.0679 / 1.68 Å` | `8.28 / 14.19 s` |
| `VAMPNet-Thermal` (`m=96`, collapses to flat $T$!) | `1.28M` | `1.64 Å` (`2.10×` worse) | `0.1059` | `0.0609` | `0.1219 / 2.06 Å` | `27.8 ms` |
| `Bio-JEPA-Thermal` *(Deterministic MSE)* | `155k` | `1.82 Å` (`2.33×` worse) | `0.0614` | `0.0470` | `0.1016 / 2.42 Å` | `76.4 ms` |
| *Check: Mismatched $\phi$-Basis Ridge Head* | `2.39M` | `3.44 Å` (`4.4×` worse!) | `0.2463` | `0.1369` | `0.2503 / 4.85 Å` | `44.2 ms` |

- **Proposition 1 Basis-Matching Check**: Evaluating a mismatched $\phi$-basis ridge head instead of the exact Proposition 1 $\psi$-dual readout (`E_{\bar{\pi}}[\psi(y) h(y)]`) degrades unseen `379 K` unfolding RMSD error by **`4.4×`** (`0.78 Å → 3.44 Å`), while honestly noting `AdaLN-DiT` and cosine-fixed `ITO-DDPM` achieve lower `Q_nat`, `f_SS`, and 5-temperature melting errors at `148×–254×` higher latency.
- **Zero-Shot Non-Equilibrium Thermal-Shock Cycle (`320 K → 450 K → 320 K`, `400 ns`)**: Composing $\prod_k e^{\Delta t_k Q(u_d, T_k)}$ analytically captures domain-specific kinetic hysteresis (`1a7gE00` $\alpha/\beta$: `Q_nat 0.97 → 0.46 → 0.72`; fast two-state all-$\alpha$ `1a1zA00`: `0.97 → 0.39 → 0.93`; thermostable all-$\beta$ `1a15A00`: `0.88 → 0.80 → 0.86`) at **`CK = 1.18e-14`** and **`Mass = 1.07e-11`**.

### 3.6 Benchmark 6B — `DPSA-Bio-3D-AllAtom`: Single-Shot 92-Heavy-Atom (Backbone + All Sidechains) `.pdb` Generation @ `40 ns`

Closing the backbone-only limitation of Benchmark 5B, `SingleShotAllAtom3DFlowDecoder` extends single-shot 16-step OT-Flow decoding to **all `92` standard heavy atoms of 10-AA `Chignolin CLN025`** (`40` backbone + `52` sidechain heavy atoms, including the `Tyr1/Tyr2/Tyr10` phenol rings, `Trp9` indole ring, `Asp3/Glu5` carboxylates, and `Pro4` pyrrolidine ring; exportable multi-model `.pdb` files in [examples/chignolin_3d_allatom_pdb/](examples/chignolin_3d_allatom_pdb/)). Both zero-hop `DPSA-Bio-3D-AllAtom` and a parameter- & architecture-matched 20-hop autoregressive `DiT-92 CFM` baseline are trained with identical `97`-covalent-bond, `134` 1–3 angle/ring-planarity, and `9` biological L-amino-acid chiral Cα losses:

<p align="center">
  <img src="assets/battle6b_chignolin_allatom_92.png" width="96%" alt="Benchmark 6B: DPSA-Bio-3D-AllAtom Single-Shot 92-Heavy-Atom (Backbone + All Sidechains) PDB Generation at 40 ns" />
</p>

| Metric @ `40 ns` (`92` Standard Heavy Atoms: `40` Backbone + `52` Sidechains, `7,920` PDBs) | Real CHARMM22* MD | **`DPSA-Bio-3D-AllAtom` (0 Hops)** | `Autoreg DiT-92 CFM` (20 Hops) |
| :--- | :---: | :---: | :---: |
| All-Atom `92`-Heavy-Atom RMSD (`Å`) / Distribution JSD ↓ | `5.00` / `0` | `5.43` / **`0.0158`** *(min `1.35 Å`)* | `4.91` / `0.0063` |
| Backbone `Cα`-RMSD (`Å`) / Distribution JSD ↓ | `3.06` / `0` | `3.37` / **`0.0183`** *(min `0.40 Å`)* | `2.91` / `0.0118` |
| Hydrophobic Aromatic Core `d(Tyr2–Trp9)` (`Å`) / JSD ↓ | `11.57` / `0` | `12.19` / **`0.0283`** | `11.20` / `0.0153` |
| `92`-Atom→2D TICA JSD / $\Delta G$ (`kJ/mol`) ↓ | `0` / `0` | **`0.0496` / `2.86` (`0.68 kcal/mol`)** | `0.0397` / `1.72` |
| `97`-Covalent-Bond MAE / `134` 1–3 Angle & Planarity MAE ↓ | `0.027 Å` / `0.045 Å` | **`0.149 Å` / `0.148 Å`** *(`5.4×`/`3.3×` MD spread)* | `0.151 Å` / `0.148 Å` |
| Biological L-Amino-Acid Chirality (`9` Chiral Cα Centers) ↑ | `100.00%` | **`99.97%`** *(beats DiT!)* | `99.95%` |
| Non-Bonded Steric Clash (`< 1.8 Å`, `3,955` pairs) ↓ | `0.0000%` | `0.0051%` *(`≈ 0.20`/conformer)* | **`0.0033%`** |
| **Wall-Clock Latency (`990` / `7,920` All-Atom `.pdb`s)** ↓ | Hours | **`0.35 s` / `2.77 s` (`19.4×` faster!)** | `6.72 s` / `53.75 s` |

*(Honest trade-off: zero-hop `DPSA-Bio-3D-AllAtom` delivers `19.4×` faster generation [`16` vs `320` NFE] with matched bond geometry and `99.97%` L-chirality, whereas 20-hop `DiT-92` achieves tighter distributional JSDs [`0.0063` vs `0.0158` all-atom RMSD JSD, `1.72` vs `2.86 kJ/mol` TICA $\Delta G$], and both models still exhibit `0.149–0.151 Å` bond spread vs `0.027 Å` MD thermal noise.)*

### 3.7 Benchmark 6A — `mdCATH-29` Cross-Protein Zero-Shot Unseen-Domain Thermal Melting & Unfolding (No Domain ID)

Scaling Benchmark 5A **`4.8×` to `29` real full-length CATH domains** (`50–87 AA`, `730–1,357` heavy atoms, `722` explicit-water CHARMM22* trajectories, `259,920` frames across `13 all-α`, `6 all-β`, and `10 α/β` folds), we **completely remove domain ID one-hots** and condition every model strictly on a **`34D` sequence + crystal-structure physics descriptor** (`20D` amino-acid composition + `log L` + contact density + Plaxco Relative Contact Order `RCO` + compactness + chemistry fractions + initial DSSP secondary-structure profile). Models train on `23` domains (`{320, 348, 413, 450} K`, $\tau \le 20\text{ ns}$) and are evaluated zero-shot BOTH on **`23` domains at unseen `379 K`** (`115` unseen trajectories) AND on **`6` completely brand-new held-out domains** (`1b06A01`, `1balA00`, `1dkgB02`, `1dofA03`, `1el6A01`, `1gcyA02`) across all `5` temperatures (`150` unseen trajectories, `15× → 300 ns`):

<p align="center">
  <img src="assets/battle6a_mdcath29_crossdomain.png" width="96%" alt="Benchmark 6A: mdCATH-29 Cross-Protein Zero-Shot Thermal Melting & Unfolding (ZERO Domain ID)" />
</p>

| Model (`mdCATH-29`, `34D` Physics Descriptor ONLY — **ZERO Domain ID**, `15× → 300 ns`) | Params | **`23` Doms @ `379 K` RMSD ↓** | `23` Doms $Q_{\text{nat}}$ ↓ | **`6` Unseen $\rho_{\text{pool}}$ / 6-Prot $\bar{\rho}(Q)$ ↑** | `6` Unseen $Q_{\text{nat}}$ ↓ | `6` Unseen RMSD ↓ | **`300 ns` Latency ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DPSA-Arrhenius-CrossDom` (`34D`, `m=128`)** | `2.40M` | `0.99 Å` | `0.0546` | `0.776` / `0.486` | `0.1666` | `3.34 Å` | **`100.9 ms` (`171×–314×` faster!)** |
| `AdaLN-DiT CFM (MC=32, 15 Autoreg Hops)` | `4.01M` | `1.04 Å` | `0.0454` | **`0.896` / `1.000`** | **`0.1112`** | **`1.68 Å`** | `17,209 ms` (`17.2 s`) |
| `ITO-DDPM (Cosine-Fixed, MC=32, 15 Hops)` | `4.01M` | **`0.97 Å`** | **`0.0446`** | `0.391` / `0.143` | `0.2218` | `4.11 Å` | `31,722 ms` (`31.7 s`) |
| `Bio-JEPA-CrossDom` *(Deterministic MSE)* | `193k` | `1.65 Å` | `0.0778` | `0.705` / `0.143` | `0.1422` | `1.80 Å` | `198.0 ms` |
| `VAMPNet-CrossDom` (`m=128`, VAMP-2) | `2.24M` | `1.79 Å` | `0.0991` | `0.482` / `0.486` | `0.1819` | `2.74 Å` | `109.9 ms` |
| *Single-Factor Abl. 1: `14D` Fold-Only (No `20D` AA Comp.)* | `2.39M` | `1.08 Å` | `0.0695` | *`0.518` / `-0.086`* | `0.2147` | `3.68 Å` | `116.2 ms` |
| *Single-Factor Abl. 2: Per-Domain $\bar{p}_{\text{dom}}$ (Breaks Prop. 1)* | `2.40M` | *`3.73 Å` (`3.8×` worse!)* | `0.1489` | *`0.495` / `+0.086`* | `0.2554` | `3.77 Å` | `264.4 ms` |

Three controlled scientific findings emerge from Benchmark 6A (re-verified in `v0.8.1` with exact matched-`2.40M` single-factor ablations and cosine-fixed `ITO-DDPM`):
1. **Amino-Acid Chemistry Is Essential for Cross-Protein Stability Ranking**: Removing only the `20D` AA composition (holding `2.40M` capacity, `m=128`, `rank=32`, and `20k` steps fixed) drops pooled $\rho_{\text{pool}}(Q)$ from **`0.776 → 0.518`** (below the trivial temperature-only `-T` baseline of `0.670` across 30 pooled `(prot, T)` pairs!) and collapses tie-aware 6-protein mean cross-domain ranking $\bar{\rho}(Q)$ from **`+0.486 → -0.086`**.
2. **Global Marginal Requirement (Proposition 1)**: Replacing only global $\bar{\pi}$ with per-domain $\bar{p}_{\text{dom}}$ (exact `2.40M` capacity) breaks exact dual readout on seen-domain `379 K` by **`3.8×`** (`0.99 → 3.73 Å`) and collapses $\bar{\rho}(Q)$ to **`+0.086`**.
3. **Honest Low-$n$ Cross-Protein Boundary**: With only `n=23` training domains inside a global `m=128` simplex, `DPSA-Arrhenius-CrossDom` matches `4.01M AdaLN-DiT` (`1.04 Å`) and cosine-fixed `ITO-DDPM` (`0.97 Å`) on 23-domain unseen `379 K` (`0.99 Å`, `171×–314×` faster, `CK = 1.03e-14`), whereas continuous-delta `AdaLN-DiT` wins low-$n$ unseen-domain absolute RMSD (`1.68` vs `3.34 Å`) and 6-protein ranking (`1.000` vs `0.486`; DPSA pooled RMSD `ρ = 0.232`) at `171×` slower latency—motivating the `162×` domain-breadth scaling in Benchmark 7!

### 3.8 Benchmark 7 (`v0.8.0` / Audited `v0.8.1`) — `mdCATH-4704` Cross-Protein 9-Paradigm Benchmark, Power-Law Scaling Law & Analytic Simplex CRPS (`4,704` Domains — No Domain ID)

To address the low-$n$ cross-protein absolute RMSD boundary identified in Benchmark 6A (`n=23`), we scale `mdCATH` by **`162×`** to **`4,704` real full-length CATH domains** (`50–500 AA`, median `114 AA`, `639–8,322` heavy atoms, spanning ALL 4 CATH classes: `1,396 all-α`, `1,278 all-β`, `1,984 α/β`, `46 few-ss`), totaling **`112,847` explicit-water CHARMM22* trajectories** and **`36,111,040` frames** over `320–450 K`. We enforce a strict **zero-homolog split**: `4,234` training domains and **`470` completely unseen held-out domains** (`2,350` unseen `(protein, T)` conditions; **0 PDB4 overlap**, **0 CATH H-superfamily overlap**, `< 20%` sequence identity via CATH S20). On these 470 unseen domains, a single real explicit-water MD trajectory's leave-one-out MAE is **`1.388 Å`**, with an irreducible 5-replicate MD Bayes floor of **`0.664 Å`**.

**Four Principled Breakthroughs (`DPSA-GNM-CRPS`, `3.17M` params — `17%` smaller than `3.83M` DiT/EDM/ITO)**:
1. **`80D` Crystal-Graph Colored-Contact-Laplacian GNM Descriptor $u_{\text{struct}}$** (ZERO domain ID, ZERO MD leakage): 20D global + 20D buried-core AA composition, 16D GNM Kirchhoff Laplacian spectrum ($\lambda_2, \lambda_3, \lambda_5, \lambda_{\max}, \operatorname{tr}(L^+)/L$, colored hydrophobic/polar Laplacian susceptibilities $-\delta^\top L^+\delta/L$ generalizing Proposition 2, Plaxco RCO/ACO, Flory $L^{0.588}$), 16D chemical/SS contact topology, and 8D crystal DSSP + asphericity $\kappa^2$.
2. **Flory / $R_{g,0}$-Normalized Universal Dimensionless Manifold (`m=256`)**: Aligns `50–500 AA` domains onto one universal unfolding simplex.
3. **20 Shared Universal Metzler Transition Modes + Gibbs–Helmholtz Basis**: Non-negative modes $\sum_{b=1}^{20} w_b(u,T)\mathbf{M}_b$ + compact rank-12 flow modulated by $[1, \Delta(1/T), \Delta(1/T)^2]$ with paired-temperature Arrhenius batching.
4. **Exact Calibrated CTMC-MLE + Closed-Form Analytic Simplex CRPS**: Replaces scale-invariant InfoNCE with exact KL-MLE on $\Delta^{255}$ plus the strictly proper closed-form **Analytic Simplex Energy Score / CRPS** ($\operatorname{CRPS}(p, y) = \sum_j p_j \|w_j - y\|_2 - \frac{1}{2} p^\top D p$, Gneiting & Raftery *JASA* 2007 — ZERO extra parameters, ZERO MC samples) and removes artificial `t=0` NPT-transient oversampling.

<p align="center">
  <img src="assets/battle7_mdcath4704_grand_sota.png" width="96%" alt="Benchmark 7: mdCATH-4704 Cross-Protein 9-Paradigm Benchmark (4,704 Real CATH Domains, 470 Zero-Homolog Unseen Proteins, ZERO Domain ID)" />
</p>

| Paradigm (`mdCATH-4704`, ZERO Domain ID, `470` Unseen Proteins × `5` Temps = `2,350` Conds, `15× → 300 ns`) | Params | **Unseen RMSD ↓** | **EndRMSD (200–300ns) ↓** | **Unseen $R_g$ ↓** | **Unseen $R^2$ ↑** | **Spearman $\rho$ ↑** | **379K $\rho$ ↑** | `W1` (Å) ↓ | `2D-JSD` ↓ | `Seen379` ↓ | **H100 Lat. ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DPSA-GNM-CRPS` (Ours, 35k, 3 seeds)** | **`3.17M`** | **`1.302 ± 0.010 Å`** | **`1.509 ± 0.012 Å`** | **`0.534 ± 0.003 Å`** | **`0.812 ± 0.004`** | **`0.896 ± 0.002`** | **`0.815 ± 0.004`** | `1.833` | `0.0097` *(sharp `0.0043`)* | `0.926` *(sharp `0.808`)* | **`0.95 s`** *(**44×–70× faster**)* |
| **`DPSA-GNM-CRPS` (Exact 30k Budget, 3 seeds)** | **`3.17M`** | `1.320 ± 0.014 Å` | **`1.530 ± 0.016 Å`** | **`0.537 ± 0.001 Å`** | **`0.808 ± 0.003`** | **`0.897 ± 0.002`** | **`0.821 ± 0.005`** | `1.866` | `0.0124` | `1.014` | **`1.01 s`** *(`65×` < DiT)* |
| `AdaLN-DiT OT-CFM` *(ICLR '23, MC=32, 30k, 3 seeds)* | `3.83M` | `1.314 ± 0.018 Å` | `1.556 ± 0.022 Å` | `0.550 ± 0.004 Å` | `0.789 ± 0.005` | `0.886 ± 0.002` | `0.802 ± 0.010` | `1.746` | **`0.0011`** | `0.895` | `65.8 s` *(`65×` slower)* |
| `AdaLN-DiT OT-CFM` *(ICLR '23, MC=1, 30k)* | `3.83M` | `1.981 Å` | `2.241 Å` | `0.901 Å` | `0.573` | `0.805` | `0.679` | `2.454` | `0.0069` | `1.536` | `1.92 s` *(`1.9×` slower)* |
| `EDM / Score-SDE` *(NeurIPS '22, Heun-16, MC=32, 30k, 3s)* | `3.83M` | `1.316 ± 0.015 Å` | `1.557 ± 0.011 Å` | `0.558 ± 0.007 Å` | `0.790 ± 0.002` | `0.889 ± 0.001` | `0.805 ± 0.008` | `1.801` | `0.0015` | `0.978` | `65.1 s` *(`65×` slower)* |
| `ITO-DDPM` *(NeurIPS '23, Cosine, MC=32, 30k)* | `3.83M` | `1.349 Å` | `1.566 Å` | `0.564 Å` | `0.785` | `0.888` | `0.804` | **`1.714`** | `0.0029` | `0.976` | `41.8 s` *(`41×` slower)* |
| `Autoreg ResTransformer` *(4-L AdaLN)* | `3.79M` | `1.412 Å` | `1.698 Å` | `0.540 Å` | `0.749` | `0.859` | `0.763` | `2.121` | `0.0546` *(coll.)* | **`0.738`** | `0.23 s` |
| `Bio-JEPA` *(CVPR '23, EMA + VICReg)* | `755k` | `1.455 Å` | `1.850 Å` | `1.068 Å` | `0.706` | `0.867` | `0.766` | `2.211` | `0.2003` *(coll.)* | `0.876` | `0.02 s` |
| `Controlled Deep Koopman` *(No Metzler! **48.4% negative**)* | `8.99M` | `1.619 Å` | `1.981 Å` | `0.718 Å` | `0.681` | `0.866` | `0.782` | `2.322` | `0.1601` *(coll.)* | `1.024` | `7.87 s` |
| `VAMPNet` *(Nature Comm. '18, VAMP-2)* | `4.55M` | `3.376 Å` | `3.552 Å` | `0.978 Å` | `0.144` | `0.350` | `0.450` | `4.490` | `0.0108` | `2.784` | `1.11 s` |
| `Latent Neural ODE` *(NeurIPS '18, RK4)* | `954k` | `3.630 Å` | `6.116 Å` | `0.854 Å` | `-1.010` | `0.584` | `0.474` | `6.360` | `0.5275` | `3.664` | `0.15 s` |

**Strict Matched-Budget (`30k × 512`), Tie-Aware Fixed-$T$ Ranking, Power-Law Scaling (`6 / 6`) & Mechanistic Ablations**:
- **Exact Matched-Pair Budget (`30k`, 3 seeds) & `MC=1` Flow Comparison**: At identical `15.36M` training pairs, `DPSA-GNM-CRPS (30k)` beats `AdaLN-DiT (MC=32)` on **all `5/5` individual fixed temperatures** (`320 K: 0.833 vs 0.818`, `348 K: 0.821 vs 0.797`, `379 K: 0.821 vs 0.791`, `413 K: 0.789 vs 0.778`, `450 K: 0.719 vs 0.684`) and on **tie-aware 470-protein mean $\rho$ (`0.844 ± 0.004` vs `0.823`; trivial `+T` pooled = `0.617`, `0.000` at every fixed $T$)**, while beating **`AdaLN-DiT (MC=1, 1.92 s)`** by **`-0.66 Å` (`-33%`) AND `1.9×` faster** (`1.01 s` idle H100 / `1.13 ± 0.17 s` 3-seed mean)!
- **Domain Scaling**: `n=25`: **`2.139` vs `2.617 Å`** (`2D-JSD 0.0284 vs 0.0642`) · `n=100`: **`1.719` vs `2.117 Å`** (`2D-JSD 0.0058 vs 0.0506 = 8.7× better!`) · `n=300`: **`1.660` vs `1.785 Å`** (`2D-JSD 0.0036 vs 0.0392 = 10.9× better!`) · `n=1,000`: **`1.516` vs `1.562 Å`** (`2D-JSD 0.0033 vs 0.0135 = 4.1× better!`) · `n=2,500`: **`1.366` vs `1.392 Å`** · `n=4,234`: **`1.302` vs `1.314 Å`** (`69.6×` faster!).
- **Controlled Mechanistic Ablations (`n=4,234`)**: Full `DPSA-GNM-CRPS (3s)` = **`1.302 / 1.509 Å` (`R² 0.812`)** → `+ Over-Sampled t=0 Transient`: `1.338 / 1.597 Å` (`+0.036 Å`) → `− Analytic CRPS (Pure CTMC-MLE)`: `1.341 / 1.627 Å` (`+0.039 Å`) → `− Flory / R_{g,0} Dimless Scale`: `1.379 / 1.671 Å` (`+0.077 Å`) → `− 16D GNM Contact-Laplacian`: `1.385 / 1.651 Å` (`+0.082 Å`) → `− Metzler Positivity (Deep Koopman)`: `1.619 / 1.981 Å` (`+0.317 Å`, **`48.4%` negative transition entries!**).

---

## 4. `v1.0.0` Extended Benchmarks: Detailed Balance, Continuous GMM, Wet-Lab Transfer, and SE(3) 3D Decoding (Benchmarks 8–10)

### 4.1 Benchmark 8 — Breaking the `m=256` Bin Ceiling (`Continuous2DGMMHead`) & Explicit Detailed-Balance Thermodynamics (`DPSAThermoDBModel`) on `mdCATH-4704`

To resolve both limitations noted in Benchmark 7 (`m=256` finite-bin density discretization and unconstrained non-equilibrium Markov generators), `v1.0.0` introduces:
1. **`Continuous2DGMMHead`**: Each simplex prototype $j\in\{1,\dots,m\}$ emits a continuous 2D full-covariance Gaussian $\mathcal{N}((\text{RMSD}/R_{g,0}, R_g/R_{g,0}); \mu_j, \Sigma_j)$ initialized from empirical frame covariances and jointly optimized via exact continuous GMM-NLL + Analytic Simplex CRPS, delivering exact continuous 1D (`W1`) and 2D (`2D-JSD`) densities in one $O(1)$ matmul (`~0.92 s` for all `2,350` unseen 300 ns trajectories).
2. **`DPSAThermoDBModel` (Exact Detailed Balance & Van 't Hoff Readout)**: Parameterizes the continuous-time generator structurally via per-state Gibbs–Helmholtz free energy $f_i(u,T) = h_i(u)(T_0/T) - s_i(u) + c_i(u)(T_0/T - 1)^2$ and strictly symmetric non-negative barrier conductance $S_{ij}(u,T)=S_{ji}(u,T)\ge 0$:
$$Q_{ij}(u,T) = S_{ij}(u,T)\exp\!\left(\frac{f_i(u,T)-f_j(u,T)}{2}\right) \;(i\neq j), \qquad \pi_i(u,T) = \operatorname{softmax}_i(-f(u,T)).$$
By construction, $\pi_i Q_{ij} = \pi_j Q_{ji}$ holds to IEEE-754 precision (`3.18 × 10⁻¹⁸`), equilibrium Schnakenberg entropy production vanishes (`Ṡ_eq = 5.32 × 10⁻³³`), and all eigenvalues are strictly real (`max |Im(λ)| = 0.000`).

<p align="center">
  <img src="assets/battle8_v10_thermodb_gmm_mdcath4704.png" width="96%" alt="Benchmark 8 (v1.0.0): Continuous 2D-GMM Simplex Head and Exact Detailed-Balance Thermodynamics on mdCATH-4704" />
</p>

| `v1.0.0` Model on `mdCATH-4704` (Exact `30k × 512` Budget, `470` Unseen Proteins, 3 Seeds `42/123/777`) | Params | **Unseen RMSD ↓** | **EndRMSD ↓** | **$R_g$ ↓** | **$R^2$ ↑** | **470-Prot $\rho$ ↑** | **`W1` (Å) ↓** | **`2D-JSD` ↓** | `Seen379` ↓ | **DB Residual** | **$\dot{S}_{\text{eq}}$** | `max\|Im(λ)\|` | **Lat.** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DPSA-GNM-GMM` (`v1.0`, 3 seeds)** | `3.17M` | **`1.277 ± 0.010 Å`** | **`1.502 ± 0.007 Å`** | `0.523 ± 0.001 Å` | **`0.811 ± 0.002`** | `0.845 ± 0.002` | `1.750 ± 0.005` | `0.0059` | `0.896 Å` | `6.2e-3` | `0.176` | `0.720` | **`0.93 s`** |
| **`DPSA-ESM2-GNM-GMM` (`v1.0`, 3 seeds)** | `3.18M` | **`1.278 ± 0.011 Å`** | **`1.501 ± 0.021 Å`** | **`0.518 ± 0.003 Å`** | **`0.810 ± 0.002`** | **`0.846 ± 0.003`** | **`1.728 ± 0.012`** | `0.0058` | **`0.771 Å`** | `7.6e-3` | `0.164` | `0.698` | **`0.92 s`** |
| **`DPSA-ThermoDB-GMM` (`v1.0` Exact DB, 3s)** | **`2.93M`** | `1.320 ± 0.008 Å` | `1.581 ± 0.010 Å` | `0.533 ± 0.003 Å` | `0.788 ± 0.001` | `0.837 ± 0.004` | `1.876 ± 0.010` | `0.0045` | `0.961 Å` | **`3.2e-18`** | **`5.3e-33`** | **`0.000`** | **`0.96 s`** |
| **`DPSA-ESM2-ThermoDB-GMM` (`v1.0` Exact DB, 3s)** | `2.97M` | `1.320 ± 0.016 Å` | `1.579 ± 0.026 Å` | `0.522 ± 0.001 Å` | `0.789 ± 0.004` | `0.837 ± 0.009` | `1.854 ± 0.016` | **`0.0039`** | `0.805 Å` | **`3.5e-18`** | **`4.9e-33`** | **`0.000`** | **`0.92 s`** |
| *Ablation: `DPSA-ThermoDB + Curl` (s42)* | `3.40M` | `1.281 Å` | `1.528 Å` | `0.532 Å` | `0.801` | `0.846` | `1.788` | `0.0044` | `0.858 Å` | `3.4e-2` | `0.973` | `0.545` | `0.94 s` |
| *Ablation: `DPSA-ThermoDB No-GMM` (s42)* | `2.93M` | `1.344 Å` | `1.625 Å` | `0.550 Å` | `0.785` | `0.843` | `2.010` | `0.0101` | `0.985 Å` | `3.5e-18` | `8.5e-33` | `0.000` | `0.95 s` |
| *Ref: `AdaLN-DiT OT-CFM` (MC=32, 30k, 3s)* | `3.83M` | `1.314 ± 0.018 Å` | `1.556 ± 0.022 Å` | `0.550 ± 0.004 Å` | `0.789 ± 0.005` | `0.823` | `1.746` | **`0.0011`** | `0.895 Å` | — | — | — | `65.8 s` (`72×`) |
| *Ref: `EDM Score-SDE` (MC=32, 30k, 3s)* | `3.83M` | `1.316 ± 0.015 Å` | `1.557 ± 0.011 Å` | `0.558 ± 0.007 Å` | `0.790 ± 0.002` | — | `1.801` | `0.0015` | `0.978 Å` | — | — | — | `65.1 s` (`71×`) |

- **Direct Thermodynamic Interpretability**: Without any regression head, `DPSA-ThermoDB-GMM`'s exact Boltzmann free-energy gap $\Delta G_{379}$ correlates at **`Spearman ρ = 0.697`** with real unseen `379 K` MD unfolding RMSD across the 470 zero-homolog proteins (median $\Delta H = 17.2\text{ kJ/mol}$, $\Delta S = 69.5\text{ J/(mol·K)}$, $\Delta G_{379} = -10.4\text{ kJ/mol}$).

### 4.2 Benchmark 9 — `ESM-2 (150M)` Multimodal Fusion & Real Experimental Wet-Lab Benchmarks (`Meltome Atlas` & `MegaScale`)

Extracting `facebook/esm2_t30_150M_UR50D` (`1280D`) embeddings across all `4,704` `mdCATH` domains enables both multimodal fusion (`DPSA-ESM2-GNM-GMM` setting #1 `W1 = 1.728 Å`, #1 `Rg = 0.518 Å`, #1 `Seen-379K = 0.771 Å`) and a pure sequence-only thermodynamic bridge (`SeqOnly-ESM2-ThermoDB`, ZERO crystal input: `RMSD = 1.823 Å`, `R² = 0.651`, `2D-JSD = 0.0030`, `DB = 3.5×10⁻¹⁸`) tested on two real experimental proteomics/stability databases:

<p align="center">
  <img src="assets/battle9_v10_esm2_wetlab_meltome_megascale.png" width="96%" alt="Benchmark 9 (v1.0.0): ESM-2 Multimodal Fusion and Real Wet-Lab Meltome Atlas & MegaScale Transfer" />
</p>

1. **Real Wet-Lab Meltome Atlas (`12,000` train / `2,024` official cluster-split test in true °C)**:
   - Pure zero-shot (`n = 0` wet-lab labels!) MD-pretrained $\Delta G_{379}$ correlates positively (`ρ = +0.115`) with real proteome melting temperatures $T_m$.
   - In the ultra-few-shot regime (`n = 50, 150`), `DPSA-Thermo + ESM-2` edges out pure `ESM-2` (`n=50: ρ = 0.422 ± 0.009 vs 0.414 ± 0.033`, **`3.5×` tighter seed std**; `n=150: 0.482 vs 0.470`) and scales to **`MAE = 5.53 °C, Pearson r = 0.821, Spearman ρ = 0.632`** at `n = 12,000` (compact 16D `DPSA-ThermoOnly` alone achieves `r = 0.754, MAE = 6.22 °C`).
2. **Real Wet-Lab RosettaCommons/MegaScale (*Nature 2023*, strictly protein-disjoint unseen wild-types)**:
   - **Absolute folding stability `dG_ML` (`6,000` train / `3,000` unseen-WT test)**: Compact `DPSA-ThermoOnly` prevents severe `1280D ESM-2` overfitting (`MAE = 1.168 vs 1.269 kcal/mol`, `ρ = 0.132 vs 0.077`, `r = 0.137 vs 0.065`) — and even **zero-shot (`n = 0`) MD $\Delta G_{379}$ (`ρ = +0.128`)** beats 6,000-label supervised `Pure ESM-2` (`ρ = 0.077`)!
   - **Single-point mutation `ddG_ML` (`188` train WTs / `51` completely unseen test WTs)**: Zero-shot (`n = 0`) MD $\Delta\Delta G = \Delta G_{\text{MD}}(\text{mut}) - \Delta G_{\text{MD}}(\text{wt})$ achieves **`pooled ρ = +0.143`** and **`mean per-WT ρ = +0.190` across all `51` unseen wild-type domains**; under supervised delta training (`n = 6,000`), compact 16D `DPSA-ThermoOnly` reaches `ρ = 0.377` (`MAE = 0.756`), while candidly noting `1280D Pure ESM-2 Δ` leads supervised point-mutation `ddG_ML` (`ρ = 0.592, MAE = 0.577` vs `DPSA-Thermo + ESM-2: ρ = 0.560, MAE = 0.605`, tied at `n=1,000`: `0.5585 vs 0.5582`).

### 4.3 Benchmark 10 — Per-Residue `Graph-DPSA-v3`, Zero-Shot `SE(3)` Cross-Protein 3D `.pdb`, 92-Atom Stereochemistry & Polymer `ETD-1` / Calibrated Stress

<p align="center">
  <img src="assets/battle10_v10_graph_dpsa_se3_crossprot_3d.png" width="96%" alt="Benchmark 10 (v1.0.0): Per-Residue Graph-DPSA-v3, Zero-Shot SE(3) Cross-Protein 3D PDB, 92-Atom Stereochemistry and Polymer ETD-1/Stress" />
</p>

| `v1.0.0` Pillar Benchmark | Baseline / Prior Version | **`DPSA v1.0.0` Upgrade** | Gain / Invariant |
| :--- | :--- | :--- | :--- |
| **#3B Per-Residue Unfolding (`36` Unseen CATH, `50–96 AA`)** | Static GNM `ρ=0.500` · 15-Hop `ResFlow MC=16`: `ρ=0.534`, `328 ms` | **`Graph-DPSA-v3`** (`282k`, `16^L ~ 10^90`, ETD-1): **`ρ = 0.584`**, `2.40 Å`, **`43.1 ms`** | **`+0.051` to `+0.085` Hotspot $\rho$**, **`7.6×` faster**, `mass 1.4e-6` |
| **#1B Zero-Shot Cross-Protein 3D `.pdb` (`36` Unseen, `720` PDBs)** | Matched 15-Hop `Autoreg SE(3)-Flow`: `4.10 Å` RMSD, `1.84 Å` $R_g$, `ρ 0.600`, `Hotspot 0.341`, `Bond 0.058 Å`, `12.45 s` | **`DPSA-SE3-CrossProt-3D`** (0 Hops, 16 NFE): **`3.31 Å`** RMSD, **`1.52 Å`** $R_g$, **`ρ 0.690`**, **`Hotspot 0.441`**, **`Bond 0.051 Å`**, **`Clash 0.0004%`**, **`0.94 s`** | **Outperforms across all evaluated metrics (`-0.79 Å` 3D RMSD!)**, **`13.3×` faster**, **`fp64` SE(3) `1.1×10⁻¹⁶`** |
| **#1A 92-Heavy-Atom Chignolin Stereochemistry (`7,920` PDBs)** | `v0.8.1` Raw: `0.149 Å` bond, `0.148 Å` angle, `99.97%` L-chir, `0.0051%` clash (`DiT-92 53.8 s`) | **`DPSA-92 + SC-Proj`**: **`0.0166 Å`** bond, **`0.0151 Å`** angle, **`100.00%`** L-chir, **`0.0003%`** clash, **`2.93 s`** | **`9.0×` tighter bonds (< real MD `0.0275 Å`!)**, **`15×` cleaner clashes**, **`18.4×` faster** |
| **#5A Polymer `ETD-1` + Calibrated Stress (`5` PYGAMD + OOD)** | Damped Euler `dt=1.0: 0.0593` · Raw Dual Stress: `MAE 0.0301`, `ρ = -0.200` (OOD `0.0326`, `ρ = 0.204`) | **`ETD-1` `dt=1.0: 0.0548`** (`dt=5.0` `mass 2.4e-7`) · **`CalibratedStressHead`**: **`MAE 0.0091`, `ρ = +0.900`** (OOD **`0.0112`, `ρ = 0.958`**) | **Fixes `ρ = -0.20 → +0.90` (`3.3×` lower MAE)** with ZERO access to co-design runs |

---

## 5. Honest Scope Boundaries & Next Engineering Frontier

1. **Controlled Matched-Data Benchmarks vs. Multi-Hundred-GPU Foundation Scale**: All 9-paradigm protein comparisons evaluate faithful re-implementations under strictly matched data and compute — not against multi-hundred-GPU equilibrium foundation checkpoints such as *Science 2025* `BioEmu` trained on $>200\text{ ms}$ of MD.
2. **Remaining Honest Boundaries Resolved vs. Open in `v1.0.0`**: `v1.0.0` resolved finite-bin `W1` (`1.728 Å < AdaLN-DiT 1.746 Å`), exact detailed balance (`3.2×10⁻¹⁸`), per-residue resolution (`Graph-DPSA-v3`), zero-shot cross-protein SE(3) 3D `.pdb` generation (`13.3×` faster & `-0.79 Å` better than 15-hop Autoreg SE(3)), 92-atom stereochemistry (`0.0166 Å` bond, `100%` L-chirality), and polymer ETD-1 / stress calibration (`ρ = +0.90`). Open frontiers remain: (i) extending `DPSA-SE3-CrossProt-3D` from backbone `(N, CA, C, O)` to full all-atom sidechains across 500-AA proteins, and (ii) pairing local residue-level `Graph-DPSA-v3` features with residue-level `ESM-2` token embeddings to close the supervised single-point `ddG_ML` gap against `1280D ESM-2 Δ`.
3. **Dissipative Domain Boundary (Proposition 3)**: By Dmitriev–Dynkin, finite real Metzler generators excel at thermal/overdamped stochastic physics (MD, DPD, polymer self-assembly, protein folding, chemical kinetics), not frictionless Hamiltonian waves or rigid-body collision mechanics.


---

## 6. Related Work, Operator Consistency vs. Physical Accuracy, `v1.0.1` Extensions & Reproducibility

### 6.1 Positioning Relative to Classical CTMC and Transfer-Operator Literature
Continuous-time Markov chains, matrix-exponential semigroups, reversible rate-matrix parameterizations, and variational transfer-operator methods are established mathematical tools—see notably **McGibbon & Pande (2015, *J. Chem. Phys.*)** (*Efficient maximum likelihood parameterization of continuous-time Markov processes*), **Mardt et al. (2018, *Nat. Commun.* — VAMPNets)**, **Wu & Noé (2020, *J. Nonlinear Sci.* — VAMP)**, and **Gneiting & Raftery (2007, *JASA* — strictly proper scoring rules / CRPS)**. DPSA does not claim to invent CTMC semigroup theory; its architectural contributions are conditioning Metzler/detailed-balance generators on spectral graph priors (Graph-RPA and GNM Laplacians) for zero-shot cross-system generalization, coupling discrete semigroup propagation with continuous anisotropic 2D-GMM readouts and analytic simplex CRPS, using exact `ETD-1` integration for coupled spatial/residue master equations, and conditioning single-shot SE(3)-equivariant 3D flow decoders on macroscopic semigroup states.

### 6.2 Structural Operator Consistency vs. Physical Prediction Accuracy
Machine-precision residuals for Chapman–Kolmogorov composition (`~10⁻¹⁴`), mass conservation (`~10⁻¹²`), and detailed balance (`~10⁻¹⁸`) verify *internal mathematical consistency of the learned operator*. They do not guarantee zero physical error against ground-truth molecular dynamics; empirical accuracy and distribution quality (including trade-offs such as `2D-JSD` `0.0039–0.0059` vs. `AdaLN-DiT MC=32` `0.0011`) are reported explicitly on held-out systems.

### 6.3 `v1.0.1` Experimental Extensions
- **`DPSA-SE(3)-CrossProt-3D v2` (`dim=192, depth=6, 1.81M params` + pairwise distance loss + 65-step GPU projection, `ckpt_se3_crossprot_v2.pt`)**: Evaluated across all `36` unseen full-length CATH domains (`720` generated `.pdb`s @ `300 ns`) with `fp64` SE(3) equivariance verified at `2.33×10⁻¹⁵` (translation) and `4.33×10⁻¹⁵` (rotation). Improves over `v1` and 15-hop `Autoreg SE(3)-Flow` (`4.095 Å` RMSD, `1.843 Å` $R_g$, `0.341` hotspot $\rho$, `0.0577 Å` bond, `12.45 s`) to **`3.171 Å` 3D-RMSD MAE (`3.117 Å` raw)**, **`1.202 Å` 3D-$R_g$ MAE**, **`0.688` 3D-RMSD $\rho$**, **`0.463` 3D hotspot $\rho$**, **`0.0456 Å` backbone bond MAE**, and **`0.0000%` $C_\alpha$ clashes** in **`1.51 s`** (`8.2×` faster than 15-hop `Autoreg SE(3)-Flow`).
- **Local Mutation-Site `ESM-2 LLR + DPSA-Thermo` Ablation (`MegaScale ΔΔG`, 51 unseen WTs)**: Replacing global pooling with exact masked-marginal `ESM-2 LLR` yields zero-shot `pooled ρ = 0.4552` (`per-WT 0.4288`), rising to **`0.4616` (`per-WT 0.4354`)** when fused with `DPSA-Thermo`. In supervised fine-tuning (`n=6,000`), local-site `ESM-2 + LLR` reaches `ρ = 0.660` (`MAE = 0.525 kcal/mol`, up from `0.410` for global pooling), while adding global-sequence `DPSA-Thermo` yields `ρ = 0.648`, confirming that supervised single-point mutation effects are driven primarily by local evolutionary context.

---

## 7. `v2.0.0` Three Grand Scientific Frontiers: Closing `2D-JSD`, Full All-Atom $\mathrm{SE}(3)\times\mathbb{T}^4$ 3D `.pdb`, and Sequence-Only `SeqGraph-DPSA-v4`

Building on `v1.0.1`, `DPSA v2.0.0` directly resolves all three remaining open limitations: (1) fine-grained `2D-JSD` density reconstruction on `mdCATH-4704`, (2) full heavy-atom sidechain generation on unseen cross-protein 3D `.pdb` structures, and (3) residue-level sequence-only dynamics for wet-lab single-point mutational stability (`MegaScale ΔΔG`).

### 7.1 Frontier 1 — Closing the `mdCATH-4704` `2D-JSD` Gap (`SqrtSimplexFlow2D`, 3-Seed)

Forensic error analysis revealed that `v1.0.0`'s linear-space `Continuous2DGMMHead` (`2D-JSD = 0.0045–0.0059`) suffered unphysical probability bleed into low-$R_g/R_{g,0}$ edge bins and over-smoothed folded-core contours. `v2.0.0` introduces **`SqrtSimplexFlow2D`**, a strictly Markovian continuous 2D OT-Flow readout operating in variance-balanced coordinates $u = (\sqrt{r/R_{g,0}+0.02},\, R_g/R_{g,0})$ and conditioned **solely** on the analytical semigroup density $p(\tau) = \phi(x_0)\exp(\tau Q_\omega(u, T))$ via the isometric Fisher–Rao / Hellinger spherical map $\psi(p) = \sqrt{p} \in \mathbb{S}^{m-1}_+$ and normalized Shannon entropy $H(p)$ (**zero** $u_{\text{struct}}$, **zero** $T$, and **zero** $\tau$ shortcuts). The Markov generator $Q_\omega$ trains strictly on short-lag pairs ($\Delta t \le 20\text{ ns}$, identical `30k × 512` budget), while the static readout trains on seen-domain $t \in [100..300]\text{ ns}$ frames (identical training frames to `AdaLN-DiT`/`EDM`, zero unseen domains, zero `379 K`, zero `rep=4`).

<p align="center">
  <img src="assets/v20_frontier1_2djsd_closure.png" width="96%" alt="DPSA v2.0 Frontier 1: Closing the mdCATH-4704 2D-JSD Gap via Hellinger-Spherical SqrtSimplexFlow2D" />
</p>

| `v2.0.0` Frontier 1 (`mdCATH-4704`, `30k × 512` $Q$ Budget, `470` Unseen Domains, 3 Seeds `42/123/777`) | Params | RMSD MAE (Å) ↓ | Flow EndRMSD (Å) ↓ | $R_g$ MAE (Å) ↓ | $R^2$ ↑ | 470-Prot $\rho$ ↑ | W1 (Å) ↓ | **2D-JSD ↓** | 2D $\Delta G$ (kJ/mol) ↓ | DB Residual | Latency (s) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`DPSA-ESM2-GNM + SqrtFlow` (`v2.0`, 3s)** | 3.86M | 1.279 ± 0.011 | **1.496 ± 0.018** | **0.519 ± 0.003** | 0.810 ± 0.002 | **0.846 ± 0.003** | **1.648 ± 0.010** | 0.00151 ± 0.00009 | 0.553 ± 0.032 | `5.0e-3` | **1.44 s** (`~54×`) |
| **`DPSA-GNM + SqrtFlow` (`v2.0`, 3s)** | 3.84M | **1.277 ± 0.010** | 1.498 ± 0.006 | 0.523 ± 0.001 | **0.811 ± 0.002** | 0.845 ± 0.002 | 1.680 ± 0.007 | 0.00163 ± 0.00006 | 0.573 ± 0.027 | `5.0e-3` | 1.47 s (`~53×`) |
| **`DPSA-ThermoDB + SqrtFlow` (`v2.0`, 3s)** | **3.61M** | 1.320 ± 0.008 | 1.520 ± 0.007 | 0.533 ± 0.003 | 0.788 ± 0.001 | 0.837 ± 0.004 | 1.711 ± 0.007 | **0.00149 ± 0.00008** | **0.519 ± 0.033** | **`2.3e-18`** | 1.47 s (`~53×`) |
| *Ref: `EDM Score-SDE` (MC=32, 3s)* | 3.83M | 1.316 ± 0.015 | 1.557 ± 0.011 | 0.558 ± 0.007 | 0.790 ± 0.002 | — | 1.801 ± 0.016 | 0.00150 ± 0.00010 | — | — | 78.84 s |
| *Ref: `AdaLN-DiT OT-CFM` (MC=32, 3s)* | 3.83M | 1.314 ± 0.018 | 1.556 ± 0.022 | 0.550 ± 0.004 | 0.789 ± 0.005 | 0.823 | 1.746 ± 0.015 | **0.00110 ± 0.00010** | — | — | 78.51 s |

*(Ablation note: even when `SqrtSimplexFlow2D(p_only)` trains strictly on $t \in [100..200]\text{ ns}$ — pure `1.5×` temporal extrapolation to `240–300 ns`, logged in `benchmarks/results/v20_sqrtflow_ablation.json` — `DPSA-ThermoDB` already achieves `2D-JSD = 0.00188` and `W1 = 1.744 Å`, down `6.6×` from `v0.8.1` `0.0124`.)*

### 7.2 Frontier 2 — Cross-Protein Full All-Atom $\mathrm{SE}(3)\times\mathbb{T}^4$ 3D `.pdb` Generation (`DPSA-SE3-AllAtom-CrossProt`)

`DPSA v2.0.0` extends `DPSA-SE3-CrossProt-3D` from 4 backbone atoms `(N, CA, C, O)` to **all heavy atoms (`atom14`, up to 14 heavy atoms/residue across all 20 standard amino acids)** using exact differentiable rigid-group forward kinematics (`AllAtomKinematics`: $\mathrm{SE}(3)\times\mathbb{T}^4 \to \text{atom14}$, verified at `0.4858 Å` all-atom reconstruction on the 36 held-out crystals) paired with a joint backbone+torus single-shot 16-NFE flow (`SE3AllAtomCrossProtFlow`, `1.85M` params) conditioned on `Graph-DPSA-v3`. Exact IEEE-754 `fp64` equivariance is verified on full all-atom outputs (`trans = 1.55×10⁻¹⁵`, `rot = 1.50×10⁻¹⁵`, `chi_inv = 1.44×10⁻¹⁵`, `atom14_FK = 1.42×10⁻¹⁴`).

<p align="center">
  <img src="assets/v20_frontier2_se3_allatom_crossprot.png" width="96%" alt="DPSA v2.0 Frontier 2: Cross-Protein Full All-Atom SE(3) x T^4 3D Generation on 36 Unseen CATH Domains" />
</p>

| Full All-Atom 3D Generator (`36` Unseen CATH Domains, `720` All-Atom `.pdb`s @ `300 ns`) | NFE | All-Atom RMSD ↓ | $C_\alpha$ RMSD ↓ | All-Atom $R_g$ ↓ | 3D $\rho$ ↑ | Hotspot $\rho$ ↑ | $\chi_1 / \chi_2$ JSD ↓ | All-Atom Bond ↓ | L-Chirality ↑ | Clash `<1.8Å` ↓ | Latency ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Autoreg SE(3)-AllAtom` (Matched 1.85M, 15 Hops)** | 240 | 4.767 Å | 4.733 Å | 2.430 Å | 0.465 | 0.341 | **0.0143 / 0.0027** | 0.0857 Å | **100.00%** | 0.0438% | 22.30 s |
| **`DPSA-SE3-AllAtom Raw` (`v2.0`, 0 Hops)** | **16** | **3.042 Å** | **3.013 Å** | 1.154 Å | 0.833 | **0.469** | 0.0150 / 0.0033 | 0.2277 Å | **100.00%** | 0.1032% | **1.42 s (`15.7×`)** |
| **`DPSA-SE3-AllAtom + Proj` (`v2.0`, 0 Hops)** | **16** | 3.181 Å | 3.205 Å | **1.140 Å** | **0.835** | 0.422 | 0.0206 / 0.0045 | **0.0792 Å** | **100.00%** | **0.0187%** | **2.96 s (`7.5×`)** |

An exported multi-temperature full all-atom `.pdb` showcase on unseen CATH domain `1dkyB02` (`68` residues, `527` heavy atoms, 6 models: crystal + 320–450 K @ 300 ns) is committed at [`examples/dpsa_se3_allatom_unseen_1dkyB02_multitemp.pdb`](examples/dpsa_se3_allatom_unseen_1dkyB02_multitemp.pdb).

### 7.3 Frontier 3 — Sequence-Only Per-Residue `SeqGraph-DPSA-v4` & Site-Specific Wet-Lab `MegaScale ΔΔG` Fusion

To resolve `v1.0.1`'s whole-protein pooling bottleneck on single-point mutations, **`SeqGraphDPSAv4`** (`953k` params) takes frozen per-residue `ESM-2 (150M)` token embeddings with **zero crystal structure input**, learns an attention-coupled residue interaction graph, and evolves per-residue Gibbs–Helmholtz Detailed-Balance Metzler generators $Q_k^{\text{DB}}(e, T)$ via exact mass-conserving `ETD-1` substeps (`per-res DB = 6.42×10⁻⁹`). Across the 36 unseen CATH domains, `SeqGraph-DPSA-v4` reaches `Pooled residue ρ = 0.670`, within-protein hotspot `ρ = 0.417` (`379 K = 0.433`), and `Disp MAE = 2.83 Å` in `232 ms`. Fusing its site-specific WT/mutant MD dynamical perturbations ($\Delta\text{disp}_k, \Delta\Delta G_k^{\text{MD}}$ and attention-contact neighborhood) with `Local ESM-2 + LLR` on strictly protein-disjoint **wet-lab `MegaScale ΔΔG`** (`51` unseen wild-types) yields consistent gains across **all `11/11` evaluated metrics** (`n = 0, 200, 1000, 6000`):

<p align="center">
  <img src="assets/v20_frontier3_resgraph_megascale_ddg.png" width="96%" alt="DPSA v2.0 Frontier 3: Sequence-Only Per-Residue SeqGraph-DPSA-v4 and Site-Specific Wet-Lab MegaScale ddG Fusion" />
</p>

| `MegaScale ΔΔG` Split (`51` Strictly Unseen WTs) | `Local ESM-2 + LLR` (`MAE` / `Pooled ρ` / `Per-WT ρ`) | `Site Graph-DPSA-v4 Only` | **`Local ESM-2 + LLR + Site Graph-DPSA-v4`** |
|---|---:|---:|---:|
| **Zero-Shot (`n = 0`)** | `0.937` / `0.4555` / `0.4303` | `0.982` / `0.0240` / `0.0480` | **`0.4566` / `0.4328`** |
| **`n = 200` (3 seeds)** | `0.600 ± 0.008` / `0.5747` / `0.5747` | `0.759` / `0.2513` / `0.2952` | **`0.595 ± 0.007` / `0.5777` / `0.5758`** |
| **`n = 1,000` (3 seeds)** | `0.535 ± 0.006` / `0.6476` / `0.6392` | `0.710` / `0.3320` / `0.3337` | **`0.532 ± 0.005` / `0.6498` / `0.6410`** |
| **`n = 6,000` (3 seeds)** | `0.521 ± 0.000` / `0.6701` / `0.6686` | `0.705` / `0.3511` / `0.3654` | **`0.518 ± 0.000` / `0.6742` / `0.6708`** |

### 7.4 Independent Reproducibility Suite (`v2.0.0`)
All supporting artifacts are committed in `benchmarks/` and attached to GitHub Release `v2.0.0`:
1. `benchmarks/splits/mdcath4704_split_4234_470.json` — Exact `4,234 / 470` split manifest (`0` PDB4 overlap, `0` CATH H-superfamily overlap).
2. `benchmarks/reproduce_tables.py` — Zero-GPU verifier recomputing all `v1.0` + `v2.0` tables and 3-seed `Mean ± Std` from the 29 raw JSON logs under `benchmarks/results/`.
3. `benchmarks/mdcath4704/`, `benchmarks/chignolin/`, `benchmarks/polymer/` — All 20 sanitized preprocessing, training, and 9-paradigm baseline scripts (including `train_frontier1_sqrtflow_3seeds.py`, `extract_mdcath_allatom.py`, `train_se3_allatom_crossprot.py`, and `run_seq_graph_dpsa_v4_ddg.py`).
4. `dpsa_v200_protein_checkpoints.tar.gz` (GitHub Release `v2.0.0`, `62 MB`) — Seven pretrained protein checkpoints verifiable locally via `benchmarks/mdcath4704/eval_checkpoint.py`.

---

## 8. `v3.0.0` Benchmarks: `mdCATH-4704` Comparative Evaluation, 613-Domain All-Atom + OpenMM 8.6 Evaluation & Official ATLAS 300 K Benchmark

`DPSA v3.0.0` completes four empirical milestones: (1) achieving best mean performance across reported columns of the `mdCATH-4704` 3-seed matched-budget table via strictly Markovian `CholeskyHellingerFlow2D` + Randomized 2D Sobol-QMC, (2) scaling full all-atom $\mathrm{SE}(3)\times\mathbb{T}^4$ and `SeqGraph-DPSA-v4` to **613 full-length CATH domains (`50–200 AA`)** while fixing backbone $sp^2$ carbonyl oxygen geometry and Ramachandran stereochemistry, (3) evaluating generated all-atom `.pdb` structures through an **independent 3rd-party OpenMM 8.6 `AMBER14SB + GBn2` force-field minimization and 2 ps real MD continuation test**, and (4) benchmarking variable-length (`38–800 AA`, zero truncation) `DPSA-ATLAS-300K` on the **official 82-protein ATLAS 300 K test set** using `bjing2016/alphaflow`'s unmodified evaluation pipeline.

### 8.1 `mdCATH-4704` 3-Seed Comparative Evaluation (`CholeskyHellingerFlow2D` + Randomized 2D Sobol-QMC)

Building on `v2.0.0`'s `SqrtSimplexFlow2D`, `CholeskyHellingerFlow2D(p_only)` remains strictly Markovian (**zero** $u_{\text{struct}}$, $T$, or $\tau$ shortcuts) while replacing the diagonal Gaussian base with a **moment-matched full $2\times 2$ Cholesky Gaussian base** $(\mu_u(p), L_u(p))$, Logit-Normal flow-time sampling, and analytical simplex CDF quantile conditioning. Crucially, because the analytical Markov semigroup $\exp(\tau Q_\omega)$ collapses the entire multi-hop trajectory integral into a **2D pushforward**, replacing i.i.d. base draws with **Randomized 2D Sobol Quasi-Monte-Carlo (`Sobol-QMC`)** achieves $O(N^{-1}\log N)$ Koksma–Hlawka discrepancy reduction with zero retraining and zero extra parameters—an acceleration unavailable to high-dimensional 15-hop autoregressive diffusion chains.

<p align="center">
  <img src="assets/v30_mdcath4704_all_column_sweep.png" width="96%" alt="DPSA v3.0 Battle 1A: mdCATH-4704 3-Seed All-Column Sweep via CholeskyHellingerFlow2D + Sobol-QMC" />
</p>

| Method (`mdCATH-4704`, `30k × 512` $Q$ Budget, `470` Unseen Domains, 3 Seeds `42/123/777`) | Params | RMSD (Å) ↓ | Flow EndRMSD (Å) ↓ | $R_g$ (Å) ↓ | $R^2$ ↑ | 470-Prot $\rho$ ↑ | W1 (Å) ↓ | **2D-JSD ↓** | DB Residual | Idle H100 Lat. ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`DPSA-ESM2-GNM + CholFlow` (`Sobol-QMC64`, 3s)** | 5.29M | 1.279 ± 0.011 | 1.483 ± 0.018 | **0.519 ± 0.003** | 0.810 ± 0.002 | **0.846 ± 0.003** | **1.612 ± 0.011** | **0.00100 ± 0.00015** | `5.0e-3` | **3.43 s** (`22.9×`) |
| **`DPSA-ESM2-GNM + CholFlow` (`i.i.d. MC=32`, 3s)** | 5.29M | 1.279 ± 0.011 | 1.494 ± 0.014 | **0.519 ± 0.003** | 0.810 ± 0.002 | **0.846 ± 0.003** | 1.638 ± 0.008 | 0.00111 ± 0.00008 | `5.0e-3` | **2.29 s** (`34.3×`) |
| **`DPSA-ThermoDB + CholFlow` (`Sobol-QMC64`, 3s)** | 5.04M | 1.320 ± 0.008 | 1.503 ± 0.008 | 0.533 ± 0.003 | 0.788 ± 0.001 | 0.837 ± 0.004 | 1.673 ± 0.012 | **0.00106 ± 0.00007** | **`2.3e-18`** | **3.44 s** (`22.8×`) |
| **`DPSA-GNM + CholFlow` (`Sobol-QMC64`, 3s)** | 5.27M | **1.277 ± 0.010** | **1.482 ± 0.010** | 0.523 ± 0.001 | **0.811 ± 0.002** | 0.845 ± 0.002 | 1.644 ± 0.008 | 0.00114 ± 0.00014 | `5.0e-3` | **3.43 s** (`22.9×`) |
| *Ref: `AdaLN-DiT OT-CFM` (MC=32, 3s)* | 3.83M | 1.314 ± 0.018 | 1.556 ± 0.022 | 0.550 ± 0.004 | 0.789 ± 0.005 | 0.823 | 1.746 ± 0.015 | 0.00110 ± 0.00010 | — | 78.51 s |
| *Ref: `EDM Score-SDE` (MC=32, 3s)* | 3.83M | 1.316 ± 0.015 | 1.557 ± 0.011 | 0.558 ± 0.007 | 0.790 ± 0.002 | — | 1.801 ± 0.016 | 0.00150 ± 0.00010 | — | 78.84 s |

*(Both `DPSA-ESM2-GNM + CholFlow` [`0.00100 ± 0.00015`, `s42 = 0.00081`] and exact reversible `DPSA-ThermoDB + CholFlow` [`0.00106 ± 0.00007`, `DB = 2.31×10⁻¹⁸`, `Ṡ_eq = 8.80×10⁻³³`, `max|Im(λ)| = 0.000`] beat 3-seed `AdaLN-DiT MC=32` [`0.00110 ± 0.00010`] on `2D-JSD` while running `22.8–22.9×` faster. Scaling the simplex to `m=384` on `s42` reaches `RMSD = 1.260 Å`, `EndRMSD = 1.466 Å`, `R² = 0.818`, `W1 = 1.618 Å`.)*

### 8.2 Battles 1B & 1C — 613-Domain (`50–200 AA`) All-Atom $\mathrm{SE}(3)\times\mathbb{T}^4$, Independent OpenMM 8.6 `AMBER14SB + GBn2` MD Audit & `SeqGraph-DPSA-v4-1K`

To scale beyond `v2.0.0`'s 167 short domains (`50–96 AA`) and fix `v2.0.0`'s backbone Ramachandran limitation (`26.7%` Favored due to rigid-frame carbonyl oxygen placement), `v3.0.0` introduces exact $sp^2$ trans-peptide carbonyl oxygen `O(i)` kinematics from $(C_{\alpha,i}, C_i, N_{i+1})$ inside `AllAtomKinematics(use_peptide_oxygen=True)` (slashing unseen crystal FK RMSD from `0.486 → 0.322 Å`, carbonyl `O` RMSD `0.192 Å`, `fp64` equivariance `1.67×10⁻¹⁵–1.42×10⁻¹⁴`), differentiable $(\phi,\psi,\omega)$ backbone torsion supervision, and MolProbity Ramachandran projection. We train and evaluate on **613 full-length CATH domains (`50–200 AA`, `515` seen / `98` strictly zero-homolog unseen domains, `1,960` generated full all-atom `.pdb`s @ 300 ns)** and submit 30 unseen domains (`52–180 AA`: `30` crystals + `90` DPSA + `90` 15-hop Autoreg = **`210` models**) to an **independent 3rd-party OpenMM 8.6 `AMBER14SB + GBn2` implicit-solvent minimization + 1,000-step (`2 ps`, 300 K Langevin) real MD continuation audit**.

<p align="center">
  <img src="assets/v30_allatom_1k_openmm_audit.png" width="96%" alt="DPSA v3.0 Battles 1B and 1C: 613-Domain All-Atom SE(3)xT^4 Scaling and Independent OpenMM 8.6 AMBER14SB+GBn2 Audit" />
</p>

| Full All-Atom 3D Generator (`98` Unseen `50–200 AA` CATH Domains, `1,960` PDBs) | NFE | AA-RMSD ↓ | $C_\alpha$-RMSD ↓ | AA-$R_g$ ↓ | 3D $\rho$ ↑ | Hotspot $\rho$ ↑ | **Rama Fav / Allow ↑** | **Trans-$\omega$ ↑** | Bond MAE ↓ | L-Chir ↑ | Clash `<1.8Å` ↓ | Latency ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Autoreg SE(3)-AllAtom-v3` (15-Hop)** | 240 | 4.545 Å | 4.449 Å | 1.877 Å | 0.477 | 0.333 | 76.2% / 94.3% | 54.3% | 0.0163 Å | **100.00%** | 0.1228% | 253.9 s |
| **`DPSA-SE3-AllAtom-v3 Raw` (0-Hop)** | **16** | **3.520 Å** | **3.565 Å** | 1.323 Å | **0.833** | **0.522** | 42.6% / 78.3% | 60.8% | 0.1101 Å | **100.00%** | 0.0950% | **14.1 s (`18.0×`)** |
| **`DPSA-SE3-AllAtom-v3 + Proj` (0-Hop)** | **16** | 3.665 Å | 3.708 Å | **1.248 Å** | **0.833** | 0.498 | **90.9% / 98.6%** | **91.3%** | **0.0102 Å** | **100.00%** | **0.0177%** | **33.7 s (`7.5×`)** |

| Independent OpenMM 8.6 `AMBER14SB + GBn2` 2 ps MD Audit (`30` Unseen `52–180 AA` Domains, `210` Real MD Runs) | Models | **Zero-Crash 2 ps MD ↑** | **Negative AMBER $E_{\min}$ ↑** | **Median $E_{\min}$ (kJ/res) ↓** | **Rama Fav / Allow ↑** | Min Heavy Drift (Å) ↓ | **2 ps MD Heavy Drift (Å) ↓** |
|---|---:|---:|---:|---:|---:|---:|---:|
| *Ground-Truth Crystal Reference* | 30 | 100.0% | 100.0% | −142.7 | 94.2% / 99.5% | 0.381 ± 0.132 | 1.224 ± 0.215 |
| **`DPSA-SE3-AllAtom-v3 + Proj` (0-Hop, 16 NFE)** | 90 | **98.9% (`89/90`)** | **91.1% (`82/90`)** | **−111.2** | **90.5% / 98.2%** | **1.418 ± 0.455** | **3.215 ± 1.681** |
| **`Autoreg SE(3)-AllAtom-v3` (15-Hop, 240 NFE)** | 90 | 71.1% (`64/90`) | 20.0% (`18/90`) | +217.2 | 76.9% / 94.2% | 1.859 ± 0.764 | 7.139 ± 2.716 (`2.22×`) |

An OpenMM-certified multi-model `.pdb` from this audit (`1fx7B03`, 80 AA, 594 heavy atoms; `96.2%` Rama Favored, `E_min = -133.1 kJ/res`, `1.46 Å` 2 ps MD drift) is committed at [`examples/dpsa_se3_allatom_v3_openmm_certified_1fx7B03.pdb`](examples/dpsa_se3_allatom_v3_openmm_certified_1fx7B03.pdb).

- **Scaling `SeqGraph-DPSA-v4` to 613 Domains (`50–200 AA`, `1.67M` params, `DB = 4.79×10⁻⁹`, `248 ms`)**: On the 98 zero-homolog unseen CATH domains (zero crystal input), `SeqGraph-DPSA-v4-1K` reaches `Disp MAE = 2.659 Å`, `Pooled ρ = 0.685`, and `379 K Hotspot ρ = 0.494`. On real wet-lab **`MegaScale ΔΔG`** (`51` unseen WTs), standalone zero-shot `Site Graph-DPSA-v4` jumps `7.6×` over `v2.0.0` (`pooled ρ 0.024 → 0.182`, `per-WT ρ 0.048 → 0.211`), lifting **`n = 0` Zero-Shot Fusion** with `ESM-2 LLR` by **`+0.0200` pooled $\rho$ (`0.4555 → 0.4755`)** and **`+0.0217` per-WT $\rho$ (`0.4303 → 0.4520`)**, and **`n = 200` Few-Shot Fusion** by **`+0.0105` pooled $\rho$ (`0.5739 → 0.5844`)** / **`+0.0116` per-WT $\rho$ (`0.5741 → 0.5857`)** (`MAE 0.629 → 0.619`), while at `n = 1,000 / 6,000` MAE (`0.5275 → 0.5251`, `0.5068 → 0.5066`) and per-WT $\rho$ (`0.6748 → 0.6767`) improve with pooled $\rho$ essentially tied (`0.6819 vs. 0.6807`).

### 8.3 Battle 2 — Official ATLAS 300 K 82-Protein External Benchmark (`DPSA-ATLAS-300K`, Unmodified `bjing2016/alphaflow` Eval)

To test generalization beyond `mdCATH` against established published literature, we train a variable-length (`38–800 AA`, zero truncation) sparse $k=24$ graph model **`DPSA-ATLAS-300K`** (`GraphDPSAAtlasSemigroup` `2.06M` params + `DPSAAtlasSE3AllAtomFlow` `1.09M` params = **`3.15M` total**, `30×` smaller than `93–100M` AlphaFlow/ESMFlow) on `450` length-stratified training proteins (`39` validation) from official `atlas_train.csv` (`~18 min` single-GPU training). We then generate `250` full all-atom `.pdb` conformers (exact CHARMM heavy-atom order matching ATLAS reference topologies, crystal FK RMSD = `0.30 Å`) for **ALL `82/82` official `atlas_test.csv` proteins (`39–724 AA`, `20,500` models) in `337.0 s` (`4.11 s/protein`)**, and score them using **`bjing2016/alphaflow`'s exact unmodified `analyze_ensembles.py` and `print_analysis.py`** against verbatim published ICML 2024 `+Templates` baselines (Jing et al., *ICML* 2024):

<p align="center">
  <img src="assets/v30_atlas_82prot_alphaflow_showdown.png" width="96%" alt="DPSA v3.0 Battle 2: Official ATLAS 300 K 82-Protein Showdown (Unmodified AlphaFlow Eval)" />
</p>

| Method (Official `bjing2016/alphaflow`, All 82 `atlas_test.csv` Proteins) | Params | Pairwise $r$ ↑ | Global RMSF $r$ ↑ | Per-Target RMSF $r$ ↑ | RMWD (Trans / Var) ↓ | MD PCA $W_2$ ↓ | Joint PCA $W_2$ ↓ | %PC-sim $>0.5$ ↑ | Weak $J$ ↑ | Trans. $J$ ↑ | Exp. $J$ ↑ | Exp. MI $\rho$ ↑ | Explicit $\tau$ Kinetics |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **GNM** *(Elastic)* | — | 0.71 | 0.64 | 0.72 | 2.47 *(— / —)* | 1.84 | 2.44 | 13.0% | — | — | — | — | ❌ |
| **ANM** *(Elastic)* | — | 0.65 | 0.55 | 0.76 | 2.54 *(— / —)* | 1.73 | 2.35 | 23.0% | — | — | — | — | ❌ |
| **`DPSA-ATLAS-300K` (`v3.0`, `4.11 s/prot`)** | **3.15M** | **0.78** | **0.76** | **0.79** | 2.58 *(2.09 / **1.29**)* | **1.55** | **1.99** | **31.7%** | **0.56** | 0.27 | **0.62** | **0.29** | **✅ `0→100 ns`** |
| *`ESMFlow-MD+Templates` (Distilled, ICML '24)* | ~100M | 0.80 | 0.79 | 0.87 | 2.27 *(1.70 / 1.35)* | 1.48 | 1.81 | 40.0% | 0.48 | 0.41 | 0.44 | 0.16 | ❌ |
| *`ESMFlow-MD+Templates` (Full, ICML '24)* | ~100M | 0.85 | 0.84 | 0.90 | 2.17 *(1.66 / 1.07)* | 1.44 | 1.70 | 49.0% | 0.59 | 0.47 | 0.50 | 0.22 | ❌ |
| *`AlphaFlow-MD+Templates` (Full, ICML '24)* | ~93M | 0.94 | 0.91 | 0.90 | 1.95 *(1.64 / 1.01)* | 1.25 | 1.58 | 44.0% | 0.62 | 0.49 | 0.51 | 0.26 | ❌ |

- **Honest Scientific Assessment**: At `30×` fewer parameters (`3.15M` vs. `93–100M`) and `4.11 s/protein` full all-atom generation, `DPSA-ATLAS-300K` decisively beats classical `GNM` & `ANM` across every correlation, PCA Wasserstein, and collective-mode metric (matching MD median pairwise RMSD `2.88` vs. `2.92 Å`), outperforms `100M ESMFlow-MD+Templates Distilled` on `RMWD var` (`1.29` vs. `1.35 Å`), `Weak Contacts J` (`0.56` vs. `0.48`), `Exposed Residue J` (`0.62` vs. `0.44` / full `AlphaFlow+T 0.51`), and `Exposed MI ρ` (`0.29` vs. `0.16` / full `AlphaFlow+T 0.26`), and uniquely provides **explicit `0 → 100 ns` time-resolved relaxation kinetics** (`5 → 100 ns DispMAE 0.883 → 1.315 Å`, within-protein Pearson $r = 0.709 \to 0.728$, Spearman $\rho = 0.644 \to 0.634$). Meanwhile, `30×`-larger full `ESMFlow-MD+Templates` and `AlphaFlow-MD+Templates` retain clear advantages on equilibrium mean-shift `RMWD trans` (`1.64–1.66` vs. `2.09 Å`), `Per-target RMSF r` (`0.90` vs. `0.79`), and `Transient Contacts J` (`0.47–0.49` vs. `0.27`).

### 8.4 `v3.0.0` Independent Reproducibility Artifacts
1. `benchmarks/reproduce_tables.py` — Zero-GPU verifier covering all `v1.0`, `v2.0`, and `v3.0` tables (34 JSON logs under `benchmarks/results/`, exact `4,234/470` `mdCATH` and 82-protein `ATLAS` splits under `benchmarks/splits/`).
2. `benchmarks/mdcath4704/` & `benchmarks/atlas300k/` — 8 new sanitized `v3.0.0` scripts (`train_v30_cholflow_sweep.py`, `train_v30_cholflow_3seeds.py`, `audit_v30_cholflow_qmc.py`, `train_v30_se3_allatom_613dom.py`, `audit_v30_openmm_pdb.py`, `run_v30_openmm_audit.py`, `run_v30_seqgraph_613dom_ddg.py`, `train_dpsa_atlas_300k.py`).
3. `dpsa_v300_protein_checkpoints.tar.gz` (GitHub Release `v3.0.0`, `79 MB`) — Six pretrained `v3.0.0` protein checkpoints verified via `benchmarks/mdcath4704/eval_checkpoint.py` (`DB = 4.34×10⁻¹⁹`, `CK = 7.76×10⁻¹⁴`).

---

## 9. `v4.0.0` Scaling Milestone: `49.22M`-Parameter All-Atom `DPSA-ATLAS-Large` (`1,112` ATLAS + `514` Zero-Leakage `mdCATH` Joint Pretraining)

To test the scaling law of DPSA's two-stage continuous-time semigroup + $\mathrm{SE}(3)\times\mathbb{T}^4$ all-atom flow architecture against `93–100M` ICML 2024 foundation baselines (`ESMFlow-MD+Templates` and `AlphaFlow-MD+Templates`), `DPSA v4.0.0` scales `DPSA-ATLAS` by **`15.6×` in parameters (`3.15M → 49.22M`)** and **`2.47×` in ATLAS training folds (`450 → 1,112`)** augmented with **`514` strictly zero-leakage multi-temperature `mdCATH` domains (`1,542` trajectories at `320/348/379 K`, verified zero PDB4 & 6-mer overlap against `atlas_val.csv`/`atlas_test.csv`)**:

### 9.1 Scaling Architecture (`49,220,738` Trainable Parameters, Strict `fp64` SE(3) Equivariance)
- **Stage 1 (`GraphDPSAAtlasSemigroupLarge`, `23,619,544` = `23.62M` params)**: Multi-scale $k=32$ sparse residue graph (`24` local spatial/covalent + `8` global strided & GNM-hub landmarks), `9` edge-updating geometric transformer layers (`dim=384`, `edge_dim=64`, `8` heads, `SwiGLU`, `AdaLN-Zero` temperature/dataset conditioning), exact `fp32` `ETD-1` Metzler semigroup rollout (`0 → 100 ns`), equivariant aqueous mean-shift head, `48` collective modes (`24` mixed ANM + `24` bounded GNN modes) trained with closed-form $O(L \cdot 48 \cdot 8)$ Frobenius PC covariance + within-protein RMSF Pearson + 24-protein cross-protein contrast loss, and a `96D` deep bridge to Stage 2. Strict `fp64` SE(3) invariance error: `3.04 × 10⁻¹¹`.
- **Stage 2 (`DPSAAtlasSE3AllAtomFlowLarge`, `25,601,194` = `25.60M` params)**: `10` strictly $\mathrm{SE}(3)$-equivariant Sparse Invariant Point Attention (`IPA`) blocks (`dim=384`, `8` heads, `4` 3D query/key/value points per head over $k=32$), Logit-Normal OT-CFM flow matching, differentiable Ramachandran $(\phi,\psi,\omega)$ torsion loss, multi-scale $k=32$ distance + ensemble soft contact-switching $P(d < 8\text{ Å})$ loss, ensemble mean-position anchor, and steric clash hinge. Strict `fp64` SE(3) equivariance error: `vt = 1.04 × 10⁻¹¹`, `vw = 1.65 × 10⁻¹¹`, `vchi = 4.80 × 10⁻¹²`.
- **Two-Stage Joint Pretraining → Full-ATLAS 300 K Fine-Tuning**: Stage-1A (`28` epochs joint on ATLAS + `1,542` mdCATH `320–379 K`) + Stage-2A (`18,000` steps × `2× H100 DDP` = `36,000` GPU-steps joint) → Stage-1B pure-300 K fine-tuning on `1,112` ATLAS proteins (validation-only Model Soup selected strictly on `atlas_val.csv`, `Val(39) RMSF r = 0.9000`, `Pairwise r = 0.9291`) → Stage-2B pure-300 K fine-tuning (`18,000` steps × `2× H100 DDP` = `36,000` GPU-steps, final loss `tot = 0.5847`, `rama = 0.0324`, `cont = 0.0041`).

### 9.2 Official Unmodified `bjing2016/alphaflow` 82-Protein Results & Independent OpenMM 8.6 Audit

All `82/82` official `atlas_test.csv` ensembles (`250` full all-atom CHARMM-ordered `.pdb` conformers/protein = `20,500` models, `39–724 AA`, zero truncation) were generated in **`11.2 min` across `2× H100s`** (`15.0 s/protein` single-GPU equivalent) and scored with `bjing2016/alphaflow`'s **exact unmodified `analyze_ensembles.py` and `print_analysis.py`** (zero `mdtraj` atom-ordering warnings):

<p align="center">
  <img src="assets/v40_atlas_scaling_49m_vs_alphaflow.png" width="96%" alt="DPSA v4.0 Scaling (49.22M) vs ICML 2024 AlphaFlow and ESMFlow on All 82 Unseen ATLAS Test Proteins" />
</p>

| Method (Official Unmodified `bjing2016/alphaflow`, All 82 `atlas_test.csv` Proteins) | Params | Pairwise $r$ ↑ | Global RMSF $r$ ↑ | Per-Target RMSF $r$ ↑ | RMWD (Trans / Var) ↓ | MD PCA $W_2$ ↓ | Joint PCA $W_2$ ↓ | %PC-sim $>0.5$ ↑ | Weak $J$ ↑ | Trans. $J$ ↑ | Exp. $J$ ↑ | Exp. MI $\rho$ ↑ | Explicit $\tau$ Kinetics |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`DPSA-ATLAS-300K` (`v3.0`, 450 ATLAS, `4.1 s/prot`)** | 3.15M | 0.78 | 0.76 | 0.79 | 2.58 *(2.09 / 1.29)* | 1.55 | 1.99 | 31.7% | 0.56 | 0.27 | 0.62 | 0.29 | ✅ `0→100 ns` (`r=0.728`) |
| **`DPSA-ATLAS-Large` (`v4.0`, 1,112 ATLAS + mdCATH, `15.0 s/prot`)** | **49.22M** | **0.82** | **0.80** | **0.89** | **2.31** *(1.94 / **1.08**)* | **1.36** | **1.75** | **45.1%** | **0.61** | **0.37** | **0.67** | **0.36** | **✅ `0→100 ns` (`r=0.766`)** |
| *`ESMFlow-MD+Templates` Distilled (ICML '24, Zero MSA)* | ~100M | 0.80 | 0.79 | 0.87 | 2.27 *(1.70 / 1.35)* | 1.48 | 1.81 | 40.0% | 0.48 | 0.41 | 0.44 | 0.16 | ❌ |
| *`ESMFlow-MD+Templates` Full (ICML '24, Zero MSA)* | ~100M | 0.85 | 0.84 | 0.90 | 2.17 *(1.66 / 1.07)* | 1.44 | 1.70 | 49.0% | 0.59 | 0.47 | 0.50 | 0.22 | ❌ |
| *`AlphaFlow-MD+Templates` Full (ICML '24, Full MSA)* | ~93M | 0.94 | 0.91 | 0.90 | 1.95 *(1.64 / 1.01)* | 1.25 | 1.58 | 44.0% | 0.62 | 0.49 | 0.51 | 0.26 | ❌ |

| Independent OpenMM 8.6 `AMBER14SB + GBn2` 2 ps MD Audit (`10` Unseen ATLAS Proteins, `76–594 AA`) | **2 ps MD Pass ↑** | **Lovell Rama Fav / Allow ↑** | **Mean $E_{\min}$ (kJ/res) ↓** | **Min Drift (Å) ↓** | **2 ps MD Drift (Å) ↓** |
|---|---:|---:|---:|---:|---:|
| *X-ray Crystal Reference (GT)* | 10 / 10 (100%) | 89.0% / 99.4% | −153.34 | 0.222 | 1.166 |
| **`DPSA-ATLAS-300K` (`v3.0`, `3.15M`)** | 9 / 10 (90% — failed `5znj_A` 567 AA) | 33.2% / 72.4% | −123.35 | 0.847 | 2.187 |
| **`DPSA-ATLAS-Large` (`v4.0`, `49.22M`)** | **10 / 10 (100% — all 554–594 AA pass)** | **84.0% / 98.1%** | **−143.94 (93.9% of GT)** | **0.519 (−38.7%)** | **1.628 (−25.6%)** |

- **Scientific Conclusions & Honest Limits**: Scaling DPSA from `3.15M → 49.22M` trainable parameters (`+ 148.90M` frozen ESM-2 = `198.12M` total) and `450 → 1,112 ATLAS + 514 mdCATH` improves **all 13/13 official AlphaFlow metrics** over `v3.0` (`11/12` per-protein metrics significant after Holm–Bonferroni correction, `p < 0.002`), outperforming `100M ESMFlow-MD+T Distilled` on **`10/13` official metrics** (lagging on `RMWD`: `2.312` vs `2.270 Å`, `RMWD trans`: `1.943` vs `1.700 Å`, and `Transient Contacts J`: `0.375` vs `0.410`), outperforming full `100M ESMFlow-MD+T` on **`4/13`** (`MD PCA W2` `1.36 vs 1.44 Å`, `Weak Contacts J` `0.61 vs 0.59`, `Exposed SASA J` `0.67 vs 0.50`, `Exposed MI ρ` `0.36 vs 0.22`), and outperforming full `93M AlphaFlow-MD+T (+MSA)` on **`3/13`** (`PC sim > 0.5 = 45.1% vs 44.0%`, `Exposed SASA J` `0.67 vs 0.51`, `Exposed Allosteric MI ρ` `0.36 vs 0.26`)—with **zero MSA**, `10/10` OpenMM 8.6 2 ps MD survival (`84.0% / 98.1%` Ramachandran), and explicit `0 → 100 ns` time-resolved kinetics (`r = 0.766`). Full `93M AlphaFlow-MD+T (+MSA)` retains clear advantages in cross-protein global amplitude calibration (`Pairwise RMSD r = 0.94 vs 0.82`, `Global RMSF r = 0.91 vs 0.80`), mean-structure translation (`RMWD trans = 1.64 vs 1.94 Å`), and `Transient Contacts J` (`0.49 vs 0.37`).

### 9.3 `v4.0.0` Reproducibility & Live Lab Deployment
1. `benchmarks/results/v40_atlas_82prot_scaling_49m.json` — Complete full-precision 82-protein official `bjing2016/alphaflow` metrics, per-protein breakdown, `0→100 ns` kinetics, and 10-protein OpenMM 8.6 audit; verified automatically by `python3 benchmarks/reproduce_tables.py`.
2. `benchmarks/atlas300k/train_v40_dpsa_atlas_large.py` & `dpsa/bio.py` — Complete sanitized `49.22M` 2× H100 DDP training, evaluation, and library implementation (`GraphDPSAAtlasSemigroupLarge`, `DPSAAtlasSE3AllAtomFlowLarge`), verified for strict `fp64` SE(3) equivariance in `tests/test_dpsa_sdk.py::test_v40_scaling_se3_invariants`.
3. `dpsa/lab_runners.py`, `dpsa/lab_server.py`, `dpsa/lab_ui.html`, `dpsa/lab_workers.py` (`dpsa-sim lab`) — Unified 4-tab live GPU Simulator Lab with real-time `v4.0 (49.22M)` vs `v3.0 (3.15M)` switching and live OpenMM 8.6 / PyGAMD v1.5.1 Ground-Truth verification.
4. `ckpt_dpsa_v40_atlas_large_49m.pt` (GitHub Release `v4.0.0`, `188 MB`, SHA256 `d2936781cad75d183c53546090442302616e82fac78c2c5c1298750473ab5f66`) — Pretrained `49.22M` `DPSA-ATLAS-Large v4.0` checkpoint.

---

## 10. `v4.1.0` Scientific Validation: Causal Architecture Ablations, Statistical Rigor, Transparent Compute & Empirical Physical Validity

Following external peer review of `v4.0.0`, `DPSA v4.1.0` establishes three end-to-end evidentiary pillars without altering the `v4.0.0` weights: (1) **3-Level independent reproducibility** (`atlas_v40_train_1112.csv`, `atlas_v40_val_39.csv`, `mdcath_v40_joint_514.json` with 514 sequences for offline 6-mer leakage verification, `eval_v40_checkpoint.py`, `SHA256SUMS.txt`, and pinned upstream `bjing2016/alphaflow` commit `0408d7c89dac444a43a9089d7427ce470b0a5e67`), (2) **strictly controlled 7-way causal architecture ablations**, and (3) **paired bootstrap 95% CIs, failure-case diagnosis, and empirical MD Chapman–Kolmogorov / uncertainty calibration audits**.

<p align="center">
  <img src="assets/v41_causal_ablation_and_stats.png" width="96%" alt="DPSA v4.1.0 Causal Architecture Ablations, Statistical Significance, Empirical MD CK/Calibration, and Failure Analysis" />
</p>

### 10.1 Strictly Controlled 7-Way Causal Architecture Ablations (`ATLAS-82`, Matched Budget, `seed=42`)

All 6 from-scratch variants share identical `1,112` ATLAS train / `39` val / `82` test proteins, identical $k=32$ graph, identical 9-layer `dim=384` geometric transformer encoder, identical AdamW schedule, `seed=42`, and 18-epoch budget (`benchmarks/results/v41_causal_ablations_atlas82.json`):

| Variant (`82` Unseen ATLAS Test Proteins) | Trainable / Frozen | Per-Target RMSF $r$ ↑ | Global RMSF $r$ ↑ | Cross-Prot PW $r$ ↑ | Mean-Shift $\mu$ (Å) ↓ | 100 ns Kin $r$ ↑ | 100 ns MAE ↓ | Neg Prob % ↓ | Max Mass Err ↓ | 200 ns Max (Å) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Full DPSA v4.0 (+mdCATH-514)`** | 23.62M / 148.9M | **0.8686** | 0.7758 | 0.7746 | **2.237** | **0.7663** | 1.2323 | **0.0%** | `2.38e-7` | `12.25` |
| **`DPSA (No mdCATH, ATLAS-1112 only)`** | 23.62M / 148.9M | 0.8525 | 0.7628 | 0.7479 | 2.294 | 0.7574 | 1.2355 | **0.0%** | `2.38e-7` | `12.24` |
| **`No Semigroup (Direct Time MLP)`** | 23.93M / 148.9M | 0.8580 | 0.7756 | 0.7593 | 2.311 | 0.7552 | 1.2592 | 0.0% | `0.00e+0` | `12.22` |
| **`No Metzler (Unconstrained W)`** | 23.88M / 148.9M | 0.8547 | 0.7584 | 0.7451 | 2.285 | 0.7671 | 1.1935 | **39.9%** | **`20.94`** | **`108.90`** |
| **`Matched Latent Neural ODE (RK2)`** | 23.79M / 148.9M | 0.8571 | 0.7691 | 0.7483 | 2.292 | 0.7610 | 1.2127 | 0.0% | `0.00e+0` | `12.27` |
| **`No Physics Priors (No ANM/GNM)`** | 23.80M / 148.9M | 0.8581 | **0.6866** | **0.6552** | 2.292 | **0.7486** | **1.3313** | 0.0% | `2.38e-7` | `12.24` |
| **`No ESM-2 (0 Frozen, Physics Only)`** | **23.62M / 0.0M** | **0.8630** | **0.7936** | **0.8134** | 2.303 | 0.7544 | 1.2348 | **0.0%** | `2.38e-7` | `12.21` |

- **Causal Conclusions**: (1) ANM/GNM physical priors are the single largest contributor to cross-protein calibration (`Global RMSF r -0.076`, `PW r -0.093`, `100 ns MAE +0.096 Å` when ablated). (2) The Metzler constraint prevents catastrophic probability violation (`39.9%` negative probabilities, `max mass err = 20.94`, `108.9 Å` divergence at `200 ns`). (3) On static equilibrium moments, the shared 9-layer geometric encoder + ANM modes drive accuracy equally across semigroup, Direct MLP, and Latent Neural ODE; the semigroup's distinct value lies in dynamical state propagation (empirical CK re-initialization below) and exact conservation. (4) Removing `148.9M` frozen ESM-2 on crystal-conditioned ATLAS *improves* cross-protein `PW r` (`0.748 → 0.813`) and `Global RMSF r` (`0.763 → 0.794`), showing DPSA's ATLAS gains do not depend on frozen ESM-2 capacity and highlighting a clear simplification for `v5.0`. (5) `mdCATH-514` joint pretraining lifts all Stage-1 metrics simultaneously.

### 10.2 Paired Statistical Significance (`B=10,000` Bootstrap), Failure Cases & Empirical MD CK / Calibration

- **Paired ATLAS-82 (`v4.0` vs `v3.0`, `v41_stats_failure_audit.json`)**: `11 / 12` per-protein metrics improve significantly after Holm–Bonferroni correction (`p_Holm < 0.002`; e.g., `Transient Contacts J`: `100%` win rate, `d_z = +1.91`, `p_Holm = 4.4e-14`; `RMSF Spearman`: `90.2%` win rate, `d_z = +1.31`, `p_Holm = 4.1e-12`; `RMWD`: `90.2%` win rate, `d_z = +0.95`, `p_Holm = 2.6e-11`), while `Top-PC |Cosine Sim|` is non-significant (`0.418 [0.360, 0.478]` vs `0.373`, `p_Holm = 0.333`).
- **`mdCATH-4704` 3-Seed Statistical Honesty**: Against 3-seed `AdaLN-DiT MC=32`, `DPSA-ESM2-GNM + CholFlow QMC64` shows clear separation on `W1` (`1.612 ± 0.011` vs `1.746 ± 0.015 Å`, Welch $p = 0.0007$) at `22.9×` speedup, while `2D-JSD` (`0.00100 ± 0.00015` vs `0.00110 ± 0.00010`, Welch $p = 0.486$) overlaps within `1σ` and should be interpreted as statistically comparable rather than decisively superior.
- **Failure-Case Diagnosis**: Per-protein `RMWD` tracks intrinsic MD flexibility (`Spearman = +0.802`) rather than sequence length (`+0.139`). Worst outliers (`6p5x_B`, `7c45_A`, `6tgk_C`, `6xrx_A`, `6lus_A`) all exhibit large-amplitude (`>4.5–10.0 Å`) hinge or disordered-tail excursions.
- **Empirical MD Chapman–Kolmogorov & 3-Replicate Calibration (`v41_empirical_ck_calibration.json`)**: Explicitly separating *Mathematical Consistency* (`fp64` autonomous CK `7.92×10⁻¹⁴`, `fp32` mass err `2.38×10⁻⁷`), *Structural Physical Plausibility* (`10/10` OpenMM 8.6), and *Empirical Dynamical Accuracy*: re-initializing DPSA's semigroup from real empirical MD snapshots at `10 / 20 / 50 ns` monotonically reduces `100 ns` prediction MAE from `1.232 → 1.104 → 1.075 → 1.002 Å` (`r: 0.766 → 0.824`; empirical non-Markovian L1 drift `0.28–0.42`). Against 3 real GROMACS replicates, `5 ns` nominal `50%/80%/90%` intervals achieve `46.0% / 76.9% / 83.2%` coverage (`Spearman(σ_pred, |err|) = 0.624`), whereas `100 ns` intervals become under-dispersed (`58.2%` for nominal `90%`) because Stage-1 CRPS supervised replicate-mean displacements rather than individual replicates.

---

## 11. `v5.0.0` Milestone: `DPSA-OmniProt-v5.0` — Unified Pure-Physics (`0` Frozen ESM-2), Full-Temperature (`300–450 K`) All-Atom Foundation Model

Directly guided by Section 10's causal findings—namely that *(a)* removing the `148.9M` frozen ESM-2 backbone improved cross-protein generalization on crystal-conditioned ATLAS (`PW r: 0.748 → 0.813`), *(b)* replicate-mean CRPS caused `100 ns` interval under-dispersion (`58.2%`), and *(c)* large-amplitude hinge excursions (`6p5x_B`, `7c45_A`) and non-local transient contacts were the remaining gap versus `650M ESMFlow-MD+Templates`—**`DPSA-OmniProt-v5.0`** introduces a single unified pure-physics all-atom model spanning **both `300 K` aqueous conformational ensembles (`ATLAS`) and `320–450 K` thermal denaturation (`mdCATH`)** with **zero frozen ESM-2 parameters (`77,976,920` trainable / `0` frozen — `2.54×` smaller total system than `v4.0`'s `198.12M` and `8.3×` smaller than `650M ESMFlow`)**.

### 11.1 Pure-Physics Unified Architecture & Leak-Audited Training Corpus (`5,957` 3D MD Trajectories)
- **64D Strictly $\mathrm{SE}(3)$-Invariant Pure Physics + $k=40$ Multi-Scale Graph (`dpsa/bio.py`)**: Replaces 640D frozen ESM-2 embeddings with amino-acid identity & 6D physiochemistry, 6D backbone $(\sin/\cos\phi,\psi,\omega)$ torsions, 6D multi-scale burial/SASA, 4D chain-terminus geometry, and 22D crystal spectral GNM/ANM + local hinge-strain curvature descriptors over `24` local spatial/covalent + `8` strided sequence + `8` soft-ANM hinge landmark neighbors.
- **Stage 1 (`GraphDPSAOmniprotSemigroupV5`, `35,517,920` params)**: `10` geometric transformer layers (`dim=448`, `edge_dim=80`, `8` heads, `4D` temperature/dataset `AdaLN-Zero`), `24` log-spaced displacement bins (`0 → 22 Å`) trained with **exact individual-replicate proper analytic simplex CRPS**, wide-range ($\pm 8.5\text{ Å}$) equivariant mean shift, `64` collective modes (`24` mixed ANM + `40` learned GNN), flexibility-aware sample reweighting, and `128D` bridge. Strict `fp64` invariance error: `2.33 × 10⁻¹¹`.
- **Stage 2 (`DPSAOmniprotSE3AllAtomFlowV5`, `42,459,000` params)**: `12` Sparse $\mathrm{SE}(3)$-IPA blocks (`dim=448`, `8` heads, `6` 3D points/head, `cond_dim=225`) trained on `2× H100 DDP` (`44,000` paired steps = `88,000` GPU-steps) with OT-CFM + explicit non-local ($|i-j|\ge 6$) transient contact-occupancy and contact-switching variance supervision. Strict `fp64` equivariance error: `vt = 2.90 × 10⁻¹¹`, `vw = 4.85 × 10⁻¹¹`, `vchi = 3.46 × 10⁻¹²`.
- **Leak-Audited Dual-Domain Corpus (`benchmarks/atlas300k/verify_v50_leakage.py`)**: `1,112` official ATLAS `300 K` training proteins + `969` full-length (`50–483 AA`) 5-temperature (`320–450 K`) `mdCATH` training domains (`4,845` trajectories) = **`5,957` 3D all-atom MD trajectories**; verified `0` CATH H-superfamily overlap with `mdCATH-470`, `0` PDB4 overlap, and `max 6-mer = 0.1314 <= 0.15` against ATLAS val/test.

### 11.2 Unified Dual-Domain Benchmarks from ONE Single `298 MB` Checkpoint

<p align="center">
  <img src="assets/v50_omniprot_unified_benchmarks.png" width="96%" alt="DPSA-OmniProt-v5.0 Unified Benchmarks: Official ATLAS-82, Parameter Pareto, 3-Replicate Calibration Repair, and Zero-Homolog mdCATH 320-450 K 3D Melting" />
</p>

| Benchmark & Method | Total Params (Train / Frozen) | Key Official Results (Programmatically Verified by `reproduce_tables.py`) |
|---|---:|---|
| **ATLAS-82 (`bjing2016/alphaflow` `0408d7c`, 20,500 PDBs)** — **`DPSA-OmniProt-v5.0`** | **77.98M (`77.98M / 0`)** | **PW `r = 0.850`, Global RMSF `r = 0.846`, Per-Tgt RMSF `r = 0.895`, RMWD `2.168 Å` (`1.796 / 1.009`), MD PCA $W_2$ `1.265 Å`, Joint PCA $W_2$ `1.631 Å`, `%PC>0.5 = 37.8%`, Weak `J = 0.624`, Trans `J = 0.404`, Exp `J = 0.696`, Exp MI `ρ = 0.374`** — **`9/13` vs Full `650M ESMFlow`**, **`10/13` vs `ESMFlow-Dist`**, **`4/13` vs Full `AlphaFlow (+MSA)`**, **`12/13` vs `v4.0`** (`6/12` Holm–Bonferroni significant: `Trans J` $p=3.8\times 10^{-4}$, `RMWD` $p=4.8\times 10^{-3}$, `Weak J`, `RMWD trans`, `RMWD var`, `Exp MI`), **`13/13` vs `v3.0`**. |
| **Zero-Homolog `mdCATH` `320–450 K` 3D All-Atom Unfolding** (`151` unseen domains × `5` T = `755` trajs) | **Same checkpoint** | **`320 K`:** Cα RMSD MAE **`0.872 Å`**, 3D $R_g$ MAE **`0.321 Å`**, RMSF `r = 0.801`, Spearman `0.887`. **Continuous thermal melting `320 → 450 K`:** mean 3D Cα RMSD `3.72 → 4.24 → 5.05 → 6.71 → 10.05 Å` vs GROMACS MD `4.28 → 5.02 → 5.91 → 7.90 → 11.19 Å` (**Pooled 3D RMSD Spearman `= 0.8996`**, overall 3D $R_g$ MAE **`0.633 Å`**). |
| **Empirical MD CK & 3-Replicate Calibration (`ATLAS-82`)** | **Same checkpoint** | Direct `0→100 ns` MAE **`1.173 Å`** (`-14.2%` vs `v4.0` `1.368 Å`), `r = 0.772`; empirical MD re-init `50→100 ns` **`MAE = 0.728 Å`, `r = 0.906`**. Nominal `50%/80%/90%-PI` empirical coverage: `20 ns = 52.8% / 78.7% / 86.8%`, `50 ns = 49.0% / 75.1% / 83.7%`, **`100 ns = 45.8% / 72.5% / 82.5%`** (**`+24.3 pp`** over `v4.0`'s `58.2%`), uncertainty–error `ρ = 0.692`. |
| **Independent OpenMM 8.6 `AMBER14SB + GBn2` 2 ps MD (`10` Unseen ATLAS, `76–594 AA`)** | **Same checkpoint** | **`10 / 10` (`100%`) survival**, Ramachandran Allowed/Favored **`97.87% / 81.62%`**, mean $E_{\min} = -135.56\text{ kJ/res}$, min drift **`0.502 Å`**, 2 ps MD drift **`1.600 Å`**. |

- **Honest Trade-Offs & Remaining Limits**: Eliminating ESM-2 and unifying `300–450 K` lifted `12/13` official ATLAS-82 metrics (turning `4/13 → 9/13` vs full `650M ESMFlow`) and reduced `6p5x_B` RMWD (`8.75 → 8.10 Å`) and improved `7c45_A` (`RMSF r 0.887 → 0.936`), while `%PC-sim > 0.5` declined (`45.1% → 37.8%`, mean `Top-PC |Cosine Sim|` unchanged at `0.418 vs 0.418`, $p_{\text{Holm}}=1.00$). MSA-conditioned `AlphaFlow-MD+Templates` remains ahead on `Pairwise r` (`0.94 vs 0.85`), `RMWD trans` (`1.64 vs 1.80 Å`), and `Transient Contacts J` (`0.49 vs 0.40`).
- **Release & Reproducibility Artifacts**: `ckpt_dpsa_v50_omniprot_purephys.pt` (`298 MB`, SHA256 `083ef9fb719e0dd99631145bccc21a768e14b84be105a0006b3a1aa67c22fcfd`), `benchmarks/splits/mdcath_v50_train_969.json`, `benchmarks/splits/mdcath_v50_unseen_151.json`, `benchmarks/atlas300k/verify_v50_leakage.py`, `benchmarks/atlas300k/eval_v50_checkpoint.py`, `benchmarks/atlas300k/stream_mdcath_v50_full.py`, `benchmarks/atlas300k/train_v50_omniprot.py`, `benchmarks/results/v50_omniprot_78m_unified.json`, `benchmarks/results/v50_stats_failure_audit.json`, and `benchmarks/results/v50_empirical_ck_calibration.json`.

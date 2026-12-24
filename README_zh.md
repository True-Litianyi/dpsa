# DPSA：面向随机分子动力学的受控对偶传播子半群架构

**一个基于算子代数的无坍塌概率动力学基座引擎——已贯通 3D 介观高分子自组装与多目标逆向协同设计（`PYGAMD`，高达 98,304 珠子）及全原子蛋白质折叠阶梯（`Microsoft Timewarp 2AA & 4AA` + 真实 10 残基显式水快折叠蛋白 `Chignolin CLN025`, 19.85 µs CHARMM22* MD）。**

> *面对 50/50 对称破缺分叉（高分子微相取向，或蛋白质 $\beta$-发夹折叠 $\leftrightarrow$ 解折叠），**JEPA** 塌缩进禁阻位垒，**Diffusion / Flow Matching** 在长程外推时承受 $O(\tau)$ 自回归漂移与高达 `10,000×+` 的耗时暴涨，**无约束 Koopman** 违反非负性；而 **DPSA** 在毫秒内解析演化整张连续时间概率半群 $p(0)e^{\tau Q(u)}$，需要 3D 微结构或全原子构象时再接单次流解码器（`DPSA-Hybrid`）一键生成。*

[English README](README.md) · **[完整硬核技术报告 (REPORT.md)](REPORT.md)** · **[在线打开实时 `DPSA-v3.1` 3D 虚拟实验室 + 浏览器 3 阶段逆向设计器](https://true-litianyi.github.io/dpsa/playground/)** *(单文件离线运行真实 H100 `DPSA-v3.1` 权重——闭环 `MAE=0.0101` / `20.4 ms`，`<1 s` 纯前端求解 3 阶段退火配方！)*

---

## `v0.5.0` 核心突破一览

1. **🔥 Battle #4 — 真实 10 残基快折叠蛋白 `Chignolin CLN025`（`19.85 µs` 显式水 CHARMM22* MD，20× 外推至 `40 ns`）**：
   - 在 **99 条完全未见 50 ns 显式水测试轨迹**（333 次真实折叠 + 316 次解折叠事件，训练仅看 $\tau \le 2.0\text{ ns}$）上，**`DPSA-Bio`（`m=64`, `210k` 参数）** 以 **`1.2 ms`** 一次性直跳全部 990 条测试折叠系综至 `40 ns`：**`40 ns` 2D 折叠 TICA JSD = `0.0266`**、**全场最佳 $\Delta G = 1.32\text{ kJ/mol}$（`0.32 kcal/mol`）**、双向折叠/解折叠动力学误差 **`0.0382`**（比 `VAMPNet` `0.0841` 优 **2.20×**）、零训练天然发夹氢键距误差 **`0.07 Å`**、回转半径 $R_g$ 误差 **`0.02 Å`**、**`CK = 0.00e+00`**、解析最慢折叠时间尺度 $t_2 = 199.6\text{ ns}$！
   - 对比 20 步自回归的主流生成 SOTA：参数大 **18 倍** 的 **`3.79M AdaLN-DiT CFM (MC=32)`** 耗时 **`13.80 秒`（慢 `11,500×`！）** 且 40 ns TICA JSD 劣 `2.60×`（`0.0692`）；**`3.79M ITO-DDPM (MC=32)`** 耗时 **`21.80 秒`（慢 `18,169×`！）** 且严重漂移（`0.2602`）；**`Bio-JEPA`** 坍缩（`0.4134`，发夹距误差 `3.31 Å`）。
   - 线性 $O(L)$ 扩展 **`Graph-DPSA-v2`（`ExponentialResidueGraphDPSA`，$L=8$ 残基 × $m_{\text{loc}}=16 \Rightarrow 4.29 \times 10^9$ 四十二亿有效联合态，`195k` 参数）** 以 **`0.0545`** 折叠动力学误差超越 `VAMPNet` **1.54×**，且 $R_g$ 误差 **`0.00 Å`**！
2. **Battle #3 — `Microsoft Timewarp 4AA-large` 四肽折叠（16 条官方未见 `100 ns` 四肽，20× 外推至 `20 ns`）**：
   - **`DPSA-Bio 4AA`（`939k`, `12.4 ms`）** 拿下 **全场最佳官方 2D TICA JSD（`0.0451`）** 与零训练折叠 $R_g$（`0.20 Å`），加速比由 `2AA` 的 `25×–37×` 扩大至 **`54.6×`（vs `3.16M AdaLN-DiT` `676.5 ms`）– `70.0×`（vs `3.16M ITO-DDPM` `867.0 ms`）**，领先 `VAMPNet` **2.1×–2.6×**（`Bio-JEPA` 塌缩至 `19.19 kJ/mol`）。
3. **第一落点 3-Seed 严谨对比（`DPSA-v3.1` vs `VAMPNet-3D`）+ 10 拓扑多目标逆向协同设计（真实 3D `PYGAMD` MD 闭环实测）**：
   - **3-Seed `DPSA-v3.1 Dual-Scale`** 取得 **`11-OOD Seg = 0.0470 ± 0.0021` / `Bond = 0.0259 ± 0.0003`**（零样本闭环 `0.0187 ± 0.0070`，最优 `0.0089`），比同 29D 编码器 **3-Seed `VAMPNet-3D`（`0.1289 ± 0.0029`）** 优 **`2.74×`（>38σ）**，比同参数量 `Controlled Koopman`（`0.1120`）优 **`2.38×`**！
   - **`22.1 秒`** 完成 10 种候选拓扑 × 可微 3 阶段退火多目标协同筛选，并在真实 12,288 珠子 3D `PYGAMD v1.5.1` MD 中闭环验证前 5 个帕累托代表配方（`Triblock MAE=0.0103`、`Linear MAE=0.0107`、零样本 `Star4` 证实最低支化内应力 `0.9054` / `FullStressMAE=0.0080`、零样本 `Star5 Seg20k=0.252 ± 0.004` vs 预测 `0.249`）。
4. **网页虚拟实验室全面升级（`playground/index.html`）**：
   - 浏览器本地权重升级至真实 H100 `DPSA-v3.1 Dual-Scale`（实测零样本闭环 `Ring A6B6` `Seg MAE = 0.0101`、`20.4 ms`、实时展示 `Graph-RPA N_eff = 6.16`），并内置 **浏览器实时 3 阶段逆向退火设计器**（`< 1 s` 自动反演 `α* = [56, 39, 48]`）。

---

## 核心实验图谱总览

<p align="center">
  <img src="assets/battle4_chignolin_10aa_folding.png" width="96%" alt="Battle #4：真实 10 残基快折叠蛋白 Chignolin CLN025 40 ns 折叠自由能面、双向动力学与帕累托前沿" />
</p>

<p align="center">
  <img src="assets/battle3_4aa_tica_sota.png" width="96%" alt="Battle #3：Timewarp 4AA 四肽 20x 外推官方 2D TICA 与 O(1) vs O(tau) 耗时对比" />
</p>

<p align="center">
  <img src="assets/battle2_ai4bio_timewarp.png" width="96%" alt="Battle #2：40 条零样本未见 2AA 多肽自由能面与动力学" />
</p>

<p align="center">
  <img src="assets/battle2_sota_3seed_pareto.png" width="96%" alt="Timewarp 2AA 3-Seed 主流已发表 SOTA 受控对比" />
</p>

<p align="center">
  <img src="assets/battle1_master_ablation.png" width="96%" alt="高分子 11-OOD 总榜、Controlled Koopman 消融与帕累托前沿" />
</p>

<p align="center">
  <img src="assets/battle1_hybrid_v3rpa_3d_saxs.png" width="96%" alt="DPSA-Hybrid-v3RPA 3D 神经微结构与 3D SAXS 散射谱" />
</p>

<p align="center">
  <img src="assets/wedge1_closed_loop_inverse_design.png" width="96%" alt="端到端可微逆向配方设计 + 真实 3D PYGAMD MD 闭环验证" />
</p>

<p align="center">
  <img src="assets/wedge1_multiobj_codesign_pareto.png" width="96%" alt="10 拓扑多目标高分子协同设计 + 真实 3D PYGAMD MD 内应力实测" />
</p>

<p align="center">
  <img src="assets/battle1_dmitriev_dynkin_cone.png" width="96%" alt="Dmitriev-Dynkin 谱锥定理 48/48 实证" />
</p>

完整数学定理、全部实验表与诚实局限性边界请阅读 **[REPORT.md](REPORT.md)**。

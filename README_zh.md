# DPSA：面向随机分子动力学的受控对偶传播子半群架构

**一个基于算子代数的无坍塌概率动力学基座引擎——已贯通 3D 介观高分子自组装与多目标逆向协同设计（`PYGAMD` 高达 98,304 珠子 + 零 GPU CPU Python SDK `dpsa-engine`）及全原子蛋白质动力学阶梯（`Timewarp 2AA/4AA`、10 残基 `Chignolin` 折叠与单次 3D `.pdb` 生成、6 个完整全长 `mdCATH` 多温度蛋白域 `53–87 AA` 零样本热熔解与热冲击动力学）。**

> *面对 50/50 对称破缺分叉，**JEPA** 塌缩进禁阻位垒，**Diffusion / Flow Matching** 承受 $O(\tau)$ 自回归漂移与高达 `10,000×+` 的耗时暴涨，**纯平衡玻尔兹曼采样器（`BioEmu`）**缺乏物理时间轴 $\tau$、折叠动力学速率与非平衡变温协议控制；而 **DPSA** 在毫秒内解析演化整张连续时间概率半群 $p(0)e^{\tau Q(u)}$，需要 3D 微结构或全原子 `.pdb` 坐标时再接单次流解码器（`DPSA-Hybrid` / `DPSA-Bio-3D`）一键生成。*

[English README](README.md) · **[学术级 LaTeX 技术白皮书 PDF (v0.6.0)](paper/DPSA_Technical_Report_v0.6.0.pdf)** · **[Markdown 技术报告 (REPORT.md)](REPORT.md)** · **[在线打开 `DPSA-v3.1` 3D 虚拟实验室 + 浏览器逆向设计器](https://true-litianyi.github.io/dpsa/playground/)**

---

## `v0.6.0` 核心突破一览

1. **🔥 Battle #5A — `mdCATH` 完整全长蛋白域多温度热熔解与零样本 `379 K` 解折叠动力学（*直击纯平衡 `BioEmu` 无法完成的领地！*）**：
   - 在 **6 个真实完整全长 CATH 蛋白域（`53–87 AA`、`916–1,357` 原子，覆盖 `all-α` / `all-β` / `α/β` 折叠类）× 5 温度（`320, 348, 379, 413, 450 K`）**上严格仅用 `{320, 348, 413, 450} K` 与短滞后 $\tau \le 20\text{ ns}$ 训练并 **15× 外推至 `300 ns`**：显式 Eyring–Arrhenius **`DPSA-Arrhenius (m=128)`** 以 **`58.3 ms`** 夺得 **零样本盲测 `379 K` 解折叠 RMSD 全场第一（`0.78 Å`）**（`Q_nat = 0.0569`，`CK = 1.18e-14`），击败 `4.0M AdaLN-DiT CFM (MC=32)`（`1.12 Å`，慢 **`148×`**）、`VAMPNet-Thermal`（`1.64 Å`，温度曲线完全塌扁！）、`Bio-JEPA`（`1.82 Å`）及 `4.0M ITO-DDPM`（`1.87 Å`，慢 **`252×`**）！
   - 解析复合 **零样本非平衡 3 阶段热冲击协议（`320 K → 450 K → 320 K`，`400 ns`）**，准确刻画不同折叠拓扑的热解折叠与降温复性滞后效应（`α/β` 滞后复性 vs `all-α` 快速复性 vs `all-β` 耐热稳定）。
2. **🔥 Battle #5B — `DPSA-Bio-3D`：10-AA `Chignolin` 单次 16 步 3D 全原子骨架 `.pdb` 生成器（零自回归跳步！）**：
   - 直出 `40 ns` 可在 PyMOL/ChimeraX 打开的 40 重原子 `.pdb` 构象系综（[examples/chignolin_3d_pdb/](examples/chignolin_3d_pdb/)）：**3D $\beta$-发夹叠合最接近 `0.32 Å`**、3D$\to$TICA 自由能 **`0.61 kcal/mol`**、非键碰撞仅 **`0.0008%`（比 20 步 `DiT-3D` 干净 `2×`）**、平均 Cα-RMSD 漂移比 20 步 `DiT-3D` 小 **`4.2×`（`+0.13 Å` vs `-0.54 Å`）**，生成 `7,920` 个 3D PDB 仅 **`424.2 ms` vs `7,735.3 ms`（实测快 `18.2×`，`400 ns` 处快 `~182×`）**！
3. **📦 第一落点工业化封装 — 零 GPU CPU Python SDK（`dpsa-engine`）、`dpsa-sim` CLI、REST API 与 LaTeX 学术白皮书 PDF**：
   - `pip install -e .` 纯 NumPy 本地加载真实 H100 `int8 DPSA-v3.1` 权重，笔记本 CPU **`257 ms`** 完成未见闭环 3 阶段退火配方反演（`5/5` 单元测试全绿），附完整排版白皮书 **[paper/DPSA_Technical_Report_v0.6.0.pdf](paper/DPSA_Technical_Report_v0.6.0.pdf)**。
4. **完整前序实证（`v0.5.0`）**：10-AA `Chignolin` 解析折叠（`1.2 ms`，比 20 步 DiT/ITO 快 **`11,500×–18,169×`**）、`4AA-large`（快 `55×–70×`）、`2AA` 3-Seed SOTA、高分子 3-Seed `DPSA-v3.1`（领先 `VAMPNet-3D` `2.74×`）及真实 3D `PYGAMD` MD 10 拓扑多目标协同设计闭环验证。

---

## 核心实验图谱总览

<p align="center">
  <img src="assets/battle5a_mdcath_thermal_melting.png" width="96%" alt="Battle #5A：mdCATH 完整全长蛋白域多温度热熔解、零样本 379 K 解折叠与非平衡热冲击循环" />
</p>

<p align="center">
  <img src="assets/battle5b_chignolin_3d_pdb.png" width="96%" alt="Battle #5B：DPSA-Bio-3D 真实 10-AA Chignolin 40 ns 单次 3D 全原子骨架 PDB 生成" />
</p>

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

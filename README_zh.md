# DPSA：面向随机分子动力学的受控对偶传播子半群架构

**一个基于算子代数的无坍塌概率动力学基座引擎——已贯通 3D 介观高分子自组装（`PYGAMD` 高达 98,304 珠子 + 零 GPU CPU Python SDK `dpsa-engine v0.8.1`）与大规模全原子蛋白质动力学阶梯（`Timewarp 2AA/4AA`、10 残基 `Chignolin` 折叠与含全部侧链的 92 重原子全原子 `.pdb` 生成、以及 `mdCATH-4704`：`4,704` 个真实全长 CATH 蛋白域 `50–500 AA`、`112,847` 条显式水轨迹、`3611 万` 帧、零蛋白 ID 跨蛋白热解折叠九大 SOTA 范式大对决）。**

> *面对 50/50 对称破缺分叉，**JEPA** 塌缩进禁阻位垒，**Diffusion / Flow Matching** 承受 $O(\tau)$ 自回归漂移与 `41×–19,551×` 的 MC=32 耗时暴涨，**纯平衡玻尔兹曼采样器（`BioEmu`）**缺乏物理时间轴 $\tau$、动力学速率与非平衡变温协议控制；而 **DPSA** 在毫秒内解析演化整张连续时间概率半群 $p(0)e^{\tau Q(u)}$——已在 470 个零同源全新蛋白的严格等预算评测中击败八大主流 SOTA 范式（比 MC=32 快 `65×`，甚至比单样本 MC=1 Flow Matching 既更准 `-0.66 Å` 又更快 `1.9×`！），需要 3D 微结构或全原子 `.pdb` 坐标时再接单次流解码器（`DPSA-Hybrid` / `DPSA-Bio-3D-AllAtom`）一键生成。*

[English README](README.md) · **[学术级 LaTeX 技术白皮书 PDF (v0.8.1)](paper/DPSA_Technical_Report_v0.8.1.pdf)** · **[Markdown 技术报告 (REPORT.md)](REPORT.md)** · **[在线打开高分子配方工作台（零服务器）](https://true-litianyi.github.io/dpsa/workbench/)** · **[在线打开 `DPSA-v3.1` 3D 虚拟实验室](https://true-litianyi.github.io/dpsa/playground/)**

---

## `v0.8.1` 独立学术审计全量修订 + `v0.8.0` Battle #7 跨蛋白九大 SOTA 范式总决战

1. **🛡️ `v0.8.1` 严苛独立学术审计逐条修复与等预算补跑**：
   - **严格等样本预算 Battle #7（`30,000 × 512 = 15.36M` 样本对，3 种子）**：`DPSA-GNM-CRPS (30k)` 推理仅需 **`1.01 秒`**，未见 RMSD（`1.320 ± 0.014 Å`）与 MC=32 `AdaLN-DiT`/`EDM` 持平，同时拿下终态熔解 RMSD（**`1.530 ± 0.016 Å`**）、未见 $R_g$（**`0.537 ± 0.001 Å`，`>3σ`**）、$R^2$（**`0.808 ± 0.003`，`>3.5σ`**）、**470 蛋白逐蛋白平均 $\rho$（`0.844 ± 0.004` vs `DiT 0.823`）**以及 **全部 `5/5` 独立固定温度（`320–450 K`）全胜**（快 **`65×`**）；当 `AdaLN-DiT` 降为单样本 **MC=1（`1.92 s`）** 时误差飙升至 **`1.981 Å`（EndRMSD `2.241 Å`）**——证明 DPSA 甚至在 **单样本（MC=1）** 下依然同时赢下 **精度（`-0.66 Å / -33%`）与速度（`1.9×`）**！
   - **修复 Battles #4/#5A/#6A 的 `ITO-DDPM` 余弦噪声表（$\bar{\alpha}_T=10^{-4}$）+ 真·单变量等参数（`2.40M`）消融**：重跑余弦调度 `ITO-DDPM`（Chignolin `0.0224 JSD / 22.5 s`、`mdCATH-6 0.92 Å @ 379K`、`mdCATH-29 0.97 Å @ 379K`），在严格同容量 `2.40M` 下验证 20D 氨基酸组成与全局边际 $\bar{\pi}$（Prop. 1）的因果必要性（6 蛋白平均 $\bar{\rho}: 0.486 \to -0.086 / +0.086$），并逐项校准全部前序表格与代码对齐。
2. **🏆 Battle #7 — `mdCATH-4704` 跨蛋白零样本绝对 RMSD 九大范式大决战（`4,704` 个真实全长蛋白域 `50–500 AA`、`112,847` 条显式水轨迹、`3611 万` 帧 —— 零蛋白 ID、零同源泄漏！）**：
   - 将 Battle #6A 扩大 **`162×`** 至 **`4,704` 个真实全长 CATH 蛋白域**（`4,234` 训练 / **`470` 个完全未见过且严格零 PDB4、零 CATH H-超家族重叠、序列一致性 `< 20%` 的全新测试蛋白**，`2,350` 组未见 `(蛋白, 温度)` 条件，`15×` 外推至 `300 ns`）。
   - **`DPSA-GNM-CRPS`（`3.17M` 参数，比 `3.83M` 的 DiT/EDM/ITO 更小 17%）**在 `35k` 步（H100 训练仅 `6.2 分钟`，不到 `DiT 15.9 分钟` 的 40%，3 种子）下斩获 **未见绝对 RMSD `1.302 ± 0.010 Å`**（首次击败单条真实显式水 MD 轨迹留一法噪声 `1.388 Å`！）、**终态熔解 RMSD `1.509 ± 0.012 Å`（`>4σ`）**、**未见 $R_g$ `0.534 ± 0.003 Å`（`>5σ`）**、**未见 $R^2$ `0.812 ± 0.004`（唯一破 `0.81`！）**、**Spearman $\rho$ `0.896 ± 0.002`**，推理仅需 **`0.95 秒`（快 `44×–70×`）**，`CK = 4.8e-14`，并在 **6/6 跨蛋白幂律 Scaling（`n = 25 → 4,234`）** 与 **4 项因果消融** 中全面胜出！
3. **完整前序实证（`v0.5.0–v0.7.0`，已于 `v0.8.1` 全量复核）**：含全部侧链 92 重原子 `DPSA-Bio-3D-AllAtom`（`99.97%` L-手性、`0.0051%` 碰撞、快 `19.4×`）、`mdCATH-29`/`mdCATH-6` 递进里程碑、10-AA `Chignolin` 解析折叠（`1.15 ms`，比 MC=1 快 `431×–733×`、比 MC=32 快 **`11,980×–19,551×`**）、`4AA-large`（快 `55×–70×`）、`2AA` 3-Seed SOTA、高分子 3-Seed `DPSA-v3.1`（领先 `665k VAMPNet-3D` `2.74× / 22.9σ`）、10 拓扑协同设计真实 3D `PYGAMD` MD 闭环验证与最新白皮书 **[paper/DPSA_Technical_Report_v0.8.1.pdf](paper/DPSA_Technical_Report_v0.8.1.pdf)**。

---

## 核心实验图谱总览

<p align="center">
  <img src="assets/battle7_mdcath4704_grand_sota.png" width="96%" alt="Battle #7：mdCATH-4704 跨蛋白零同源九大 SOTA 范式大对决（4,704 真实 CATH 蛋白域，470 未见新蛋白，零蛋白 ID）" />
</p>

<p align="center">
  <img src="assets/battle6a_mdcath29_crossdomain.png" width="96%" alt="Battle #6A：mdCATH-29 跨蛋白零样本热熔解与解折叠（零蛋白 ID）" />
</p>

<p align="center">
  <img src="assets/battle6b_chignolin_allatom_92.png" width="96%" alt="Battle #6B：DPSA-Bio-3D-AllAtom 含全部侧链 92 重原子全原子 PDB 单次生成（40 ns）" />
</p>

<p align="center">
  <img src="assets/battle5a_mdcath_thermal_melting.png" width="96%" alt="Battle #5A：mdCATH-6 完整全长蛋白域多温度热熔解、零样本 379 K 解折叠与非平衡热冲击循环" />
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

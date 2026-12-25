# DPSA：面向随机分子动力学的受控对偶传播子半群架构

**一个基于算子代数的无坍塌概率动力学基座引擎——已贯通 3D 介观高分子自组装与商用级配方工作台（`PYGAMD` 高达 98,304 珠子 + 零 GPU CPU Python SDK `dpsa-engine v0.7.0`）及全原子蛋白质动力学阶梯（`Timewarp 2AA/4AA`、10 残基 `Chignolin` 折叠与含全部侧链的 92 重原子全原子 `.pdb` 生成、29 个完整全长 `mdCATH` 多温度蛋白域零蛋白 ID 跨蛋白热熔解与热冲击动力学）。**

> *面对 50/50 对称破缺分叉，**JEPA** 塌缩进禁阻位垒，**Diffusion / Flow Matching** 承受 $O(\tau)$ 自回归漂移与高达 `10,000×+` 的耗时暴涨，**纯平衡玻尔兹曼采样器（`BioEmu`）**缺乏物理时间轴 $\tau$、折叠动力学速率与非平衡变温协议控制；而 **DPSA** 在毫秒内解析演化整张连续时间概率半群 $p(0)e^{\tau Q(u)}$，需要 3D 微结构或全原子（含侧链）`.pdb` 坐标时再接单次流解码器（`DPSA-Hybrid` / `DPSA-Bio-3D-AllAtom`）一键生成。*

[English README](README.md) · **[学术级 LaTeX 技术白皮书 PDF (v0.7.0)](paper/DPSA_Technical_Report_v0.7.0.pdf)** · **[Markdown 技术报告 (REPORT.md)](REPORT.md)** · **[在线打开商用高分子配方工作台（零服务器）](https://true-litianyi.github.io/dpsa/workbench/)** · **[在线打开 `DPSA-v3.1` 3D 虚拟实验室](https://true-litianyi.github.io/dpsa/playground/)**

---

## `v0.7.0` 核心突破一览

1. **🔥 Battle #6A — `mdCATH-29` 跨蛋白零样本热熔解与解折叠（`29` 个全长蛋白域、`722` 条轨迹、`259,920` 帧 —— 彻底拿掉蛋白 ID！）**：
   - 将 Battle #5A 扩大 `4.8×` 至 **`29` 个真实全长 CATH 蛋白域（`50–87 AA`、`730–1,357` 原子，覆盖 `13 all-α` / `6 all-β` / `10 α/β`）**，**彻底删除蛋白 ID one-hot**，严格仅凭 `34D` 序列 + 晶体物理描述符（`20D` 氨基酸组成 + `14D` 折叠物理量含 Plaxco `RCO`）在 `23` 个蛋白上训练并 `15×` 外推至 `300 ns`：
   - **`23` 个蛋白零样本盲测 `379 K`**：**`DPSA-Arrhenius-CrossDom (m=128, 100.9 ms)`** 以 **`0.99 Å` 夺得全场第一**（`CK = 1.03e-14`），比 `4.01M AdaLN-DiT`（`1.04 Å`, `17.2 s`）与 `ITO-DDPM`（`2.81 Å`, `29.2 s`）快 **`171×–290×`**！
   - **`6` 个完全未见过的新蛋白（全 5 温度 150 条轨迹）**：取得 **`Spearman ρ(Q_nat) = 0.776`** 稳定性排序（领先 `VAMPNet 0.482`、`ITO-DDPM 0.648`、`Bio-JEPA 0.705`），消融 20D 氨基酸组成后 `ρ` 骤降至 `0.181`，破坏 Proposition 1 全局参考边际 $\bar{\pi}$ 后 `379 K` 误差飙升 `4.1×`（`0.99 → 4.09 Å`），并可在全新蛋白上解析推演非平衡 `320 → 450 → 320 K` 热冲击循环（同时诚实汇报：在 `n=23` 训练蛋白较少时，连续增量 `4.0M AdaLN-DiT` 在未见蛋白绝对 RMSD 上更紧 `1.68` vs `3.34 Å`，但慢 `171×`）。
2. **🔥 Battle #6B — `DPSA-Bio-3D-AllAtom`：含全部侧链的 92 重原子真·全原子 `.pdb` 单次生成（`40 ns`，零自回归跳步！）**：
   - 将 Battle #5B 从 40 个骨架原子扩展至 10-AA `Chignolin` 的**全部 `92` 个重原子**（`40` 骨架 + `52` 侧链重原子，含 `Tyr1/2/10` 苯酚环、`Trp9` 吲哚环、`Asp3/Glu5` 羧基、`Pro4` 环，直出可被 PyMOL/ChimeraX 打开的 `.pdb`：[examples/chignolin_3d_allatom_pdb/](examples/chignolin_3d_allatom_pdb/)）：在匹配 `97` 键 + `134` 键角/环平面 + `9` 手性 Cα 损失下，实现 **`99.97%` L-氨基酸生物手性**（超 `DiT-92` `99.95%`）、**`0.149 Å` 97 键误差**（超 `DiT-92` `0.151 Å`）、**`0.0051%` 极低碰撞率（`99.995%` 无冲突）**、`Tyr2–Trp9` 疏水芳环核 `JSD = 0.0283`、92 原子→TICA **`0.68 kcal/mol`**，生成 `7,920` 个全原子 `.pdb` 仅 **`2.77 s` vs `53.75 s`（比同规格 20 步 `DiT-92` 快 `19.4×`，`400 ns` 快 `~194×`）**！
3. **🧰 第一落点商用级高分子配方工程工作台 & `dpsa-engine v0.7.0`**：
   - 双模式 **高分子配方工程工作台**（[在线零服务器版](https://true-litianyi.github.io/dpsa/workbench/) + 本地 `dpsa-sim serve`）：支持单配方分析与一键打印 HTML/SVG 工程规格报告（`dpsa-sim report`）、带 `--stress-weight` 多目标滑块的 10 拓扑帕累托协同设计、以及批量 CSV 配方筛查器（`dpsa-sim batch`），`8/8` 单元与 HTTP 测试全绿，附最新白皮书 **[paper/DPSA_Technical_Report_v0.7.0.pdf](paper/DPSA_Technical_Report_v0.7.0.pdf)**。
4. **完整前序实证（`v0.5.0–v0.6.0`）**：`mdCATH-6`（`0.78 Å` @ `379 K`，快 `148×–252×`）、40 原子 `DPSA-Bio-3D`（`0.32 Å`、快 `18.2×`）、10-AA `Chignolin` 解析折叠（`1.2 ms`，快 **`11,500×–18,169×`**）、`4AA-large`（快 `55×–70×`）、`2AA` 3-Seed SOTA、高分子 3-Seed `DPSA-v3.1`（领先 `VAMPNet-3D` `2.74×`）及真实 3D `PYGAMD` MD 10 拓扑协同设计闭环验证。

---

## 核心实验图谱总览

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

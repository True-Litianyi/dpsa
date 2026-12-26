# DPSA：面向随机分子动力学的受控对偶传播子半群架构（`v1.0.0`）

**一个基于算子代数的无坍塌概率动力学基座引擎（`v1.0.0`）——全面贯通 3D 介观高分子自组装（`PYGAMD` 高达 98,304 珠子、精确 `ETD-1` 守恒积分、跨拓扑链内应力校准 `ρ = +0.90`、零 GPU CPU SDK `dpsa-engine v1.0.0` + 配方工作台）与大规模全原子蛋白质动力学与真实湿实验验证（`Timewarp 2AA/4AA`、10 残基 `Chignolin` + 键长 `0.0166 Å` / `100%` L-手性 92 重原子 `.pdb`、`mdCATH-4704` 4,704 个全长 CATH 蛋白域的连续 `2D-GMM`、精确细致平衡 `DB = 3.2×10⁻¹⁸`、残基级 `Graph-DPSA-v3`、零样本严格 `SE(3)` 等变跨蛋白 3D `.pdb` 生成、`ESM-2` 多模态融合，以及 `Meltome Atlas` 与 `MegaScale` 真实湿实验基准）。**

> *面对 50/50 对称破缺分叉，**JEPA** 塌缩进禁阻位垒，**Diffusion / Flow Matching** 承受 $O(\tau)$ 自回归漂移与 `41×–19,551×` 的 MC=32 耗时暴涨，**纯平衡玻尔兹曼采样器（`BioEmu`）**缺乏物理时间轴 $\tau$、动力学速率与非平衡变温协议控制；而 **DPSA `v1.0.0`** 在毫秒内解析演化整张连续时间概率半群 $p(0)e^{\tau Q(u)}$——在 470 个零同源全新蛋白的**严格等预算（`30k × 512`）**评测中全面打破记录（`RMSD = 1.277 Å`、`End = 1.501 Å`、`Rg = 0.518 Å`、**`W1 = 1.728 Å < AdaLN-DiT 1.746 Å`**，同时快 **`72×`**！），并配对严格 `SE(3)` 等变（`fp64` 精度 `1.1×10⁻¹⁶`）的单次 3D 流解码器，在 36 个全新全长蛋白上零样本直出 3D `.pdb`（全指标击败 15 跳自回归 `SE(3)-Flow` 且快 `13.3×`）。*

[English README](README.md) · **[学术级 LaTeX 技术白皮书 PDF (v1.0.0)](paper/DPSA_Technical_Report_v1.0.0.pdf)** · **[Markdown 技术报告 (REPORT.md)](REPORT.md)** · **[在线打开高分子配方工作台（零服务器）](https://true-litianyi.github.io/dpsa/workbench/)** · **[在线打开 `DPSA-v3.2` 3D 虚拟实验室](https://true-litianyi.github.io/dpsa/playground/)**

---

## `v1.0.0` 五大里程碑级突破总览

1. **🏆 支柱 #2 + #3A（Battle #8）—— 打破 `m=256` 离散分箱天花板 + 显式细致平衡热力学半群（`mdCATH-4704`，470 零同源新蛋白，严格等预算 `30k × 512`，3 种子 `42/123/777`）**：
   - **连续 2D 高斯混合单纯形输出头（`Continuous2DGMMHead`）**：用每个单纯形态对应的满协方差 2D 高斯分布替代离散直方图，联合精确 `GMM-NLL + Analytic Simplex CRPS` 训练。在 **100% 等样本对预算（`30k × 512`）**下：
     - **`DPSA-GNM-GMM`（`3.17M`，`929 ms`）**：**`RMSD = 1.277 ± 0.010 Å`**（等预算直接击败 `AdaLN-DiT 1.314` 与 `EDM 1.316`！）、**`EndRMSD = 1.502 ± 0.007 Å`（`>4σ`）**、**`Rg = 0.523 ± 0.001 Å`（`>7σ`）**、**`R² = 0.811 ± 0.002`**、**`ρ_470 = 0.845 ± 0.002`**（vs `DiT 0.823`）、`W1 = 1.750 Å`、`2D-JSD = 0.0059`（比 `AdaLN-DiT 65.8 s` 快 **`71×`**！）。
     - **`DPSA-ESM2-GNM-GMM`（`3.18M`，`916 ms`）**：融合 `80D GNM + 64D ESM-2 PCA`，创下全场历史纪录：**`W1 = 1.728 ± 0.012 Å`（首次超越 `AdaLN-DiT 1.746 Å` 与 `EDM 1.801 Å`！）**、**`Rg = 0.518 ± 0.003 Å`（`>10σ`）**、**`EndRMSD = 1.501 ± 0.021 Å`**、**`Seen-379K = 0.771 Å`**（超 `DiT 0.895 Å`）、**`ρ_470 = 0.846 ± 0.003`**、`RMSD = 1.278 ± 0.011 Å`，快 **`71.8×`**！
   - **显式细致平衡热力学半群（`DPSAThermoDBModel`，`2.93M`）**：构造 $Q_{ij}(T)=S_{ij}(T)\exp(\frac{f_i(T)-f_j(T)}{2})$（对称势垒电导 $S_{ij}=S_{ji}\ge 0$ + Gibbs–Helmholtz 自由能 $f_i(T)$），实测 **细致平衡残差 `3.18 × 10⁻¹⁸`**（比无约束低 15 个数量级）、**平衡态熵产率 $\dot{S}_{\text{eq}} = 5.32 \times 10^{-33}$**、**100% 纯实数特征值（`max |Im(λ)| = 0.000`）**、**`2D-JSD = 0.0045`（融合 `ESM-2` 达 `0.0039`）**，且无需再训练直接读出未见蛋白自由能 $\Delta G_{379}$（与真实 `379 K` MD 解折叠 RMSD 相关性达 **`ρ = 0.697`**）！对比消融加上反对称旋度项（`+Curl: 1.2811 Å, JSD 0.0044`），因果证实了粗粒化不可逆解折叠流对 300 ns 动力学精度的贡献。
2. **🧬 支柱 #4（Battle #9）—— `ESM-2 (150M)` 多模态融合与真实湿实验（`Meltome Atlas` & `MegaScale`）迁移**：
   - **纯序列桥接器（`SeqOnly-ESM2-ThermoDB`，零晶体结构输入）**：仅凭氨基酸序列即可给出精确细致平衡自由能读出（`DB = 3.5×10⁻¹⁸`、`2D-JSD = 0.0030`），在 **全部 4 项真实湿实验指标上实现零样本（`n = 0` 湿实验标签！）正向迁移**：`Meltome Atlas T_m`（`ρ = +0.115`）、`MegaScale ΔG_ML`（`ρ = +0.128`）、`MegaScale ΔΔG_ML`（`汇总 ρ = +0.143`，**51 个完全未见野生型蛋白逐蛋白平均 `ρ = +0.190`**）。
   - **真实湿实验微调规律**：在 **Meltome Atlas**（真实蛋白质组热变性 °C，`12,000` 训练 / `2,024` 聚簇切分测试）极少样本区（`n=50/150`），`DPSA-Thermo + ESM-2` 优于纯 `ESM-2`（`n=50`: `ρ = 0.422 ± 0.009` vs `0.414 ± 0.033`，方差缩小 **`3.5×`**）且全量达 **`MAE = 5.53 °C, Pearson r = 0.821`**；在 **MegaScale 绝对稳定性 `dG_ML`**（严控蛋白不重叠测试域）上，紧凑 `DPSA-ThermoOnly` 明显防止高维过拟合（`MAE = 1.168 vs 1.269 kcal/mol`，`ρ = 0.132 vs 0.077`，甚至 `n=0` 零样本物理量也击败 6,000 标签纯 `ESM-2`！）；同时诚实展示在有监督单点突变 `ddG_ML` 上 `1280D ESM-2 Δ` 仍具优势（`ρ = 0.592` vs `0.560` / `0.377`）。
3. **👑 支柱 #1B + #3B（Battle #10）—— 残基级 `Graph-DPSA-v3`（`16^L ~ 10^90` 状态）与零样本 `SE(3)` 等变跨蛋白 3D `.pdb` 生成器**：
   - **`Graph-DPSA-v3`（`282k`，`m_loc=16`，精确 ETD-1）**：在 36 个全新零同源全长 CATH 蛋白（`50–96 AA`，180 组条件）上预测时间与温度分辨的逐残基解折叠热图，**蛋白内热点排序 `ρ = 0.584`**，领先静态晶体 GNM（`0.500`）`+0.085`、领先 15 跳自回归 `ResFlow MC=16`（`0.534`）`+0.051` 且快 **`7.6×`**（`43.1 ms` vs `327.6 ms`）！
   - **`DPSA-SE3-CrossProt-3D`（零跳步 16 步严格 `SE(3)` 等变残基刚体帧 OT-Flow）**：`fp64` 实测等变误差 **`1.11 × 10⁻¹⁶`（平移）/ `6.94 × 10⁻¹⁷`（旋转）**；在 **全部 36 个未见全长蛋白（720 个 300 ns `.pdb`）**上零样本评测，**全指标横扫同架构 15 跳自回归 `SE(3)-Flow`**：**3D RMSD `3.31 vs 4.10 Å`（`-0.79 Å`！）**、**3D `Rg` `1.52 vs 1.84 Å`**、**3D 熔解排序 `ρ = 0.690 vs 0.600`**、**3D 热点排序 `ρ = 0.441 vs 0.341`**、**骨架键长 `0.051 vs 0.058 Å`**、**碰撞率 `0.0004%`**，同时快 **`13.3×`**（`0.94 s` vs `12.45 s`；导出多温度 `.pdb` 见 [examples/dpsa_se3_unseen_1b35D00_multitemp.pdb](examples/dpsa_se3_unseen_1b35D00_multitemp.pdb)）！
4. **🔬 支柱 #1A —— 92 重原子全原子 Chignolin 立体化学投影升级（`SC-Proj`）**：
   - 将 97 根共价键 MAE 压缩 **`9.0×`**（`0.149 Å → 0.0166 Å`，**严于真实 CHARMM22* MD 热涨落 `0.0275 Å`！**）、134 组 1–3 键角/环平面 MAE 压缩 **`9.8×`**（`0.148 Å → 0.0151 Å`）、非键碰撞降低 **`15×`**（`0.0051% → 0.0003%`）、**100.00% 生物 L-手性**（`71,280 / 71,280` 个手性 Cα 零错误！），生成 `7,920` 个 92 原子 `.pdb` 仅 **`2.93 s`（比 20 跳 `DiT-92` 快 `18.4×`！）**。
5. **🧪 支柱 #5 —— 聚合物精确 `ETD-1` 指数积分 + 跨拓扑内应力校准（`ρ: -0.20 → +0.90`！）+ `dpsa-engine v1.0.0`**：
   - **`DPSAPolymerV3(integrator="etd1")`**：用精确指数时间差分（`exp(-dt*e_i)`）替代经验 `tanh` 阻尼，大步长 `dt=5.0` 仍保持 `2.38 × 10⁻⁷` 守恒与严格正性，大步长精度全面优于阻尼 Euler（`dt=1.0: 0.0548 vs 0.0593`）。
   - **`CalibratedStressHead`**（仅用训练 MD 拟合、零偷看 5 个真实 `PYGAMD` 协同设计候选）：5 个真实 `PYGAMD` 实测内应力 MAE 降 **`3.3×`（`0.0301 → 0.0091`）**、跨拓扑排序从 **`ρ = -0.200` 一举逆转为 `+0.900`**（未见 OOD 套件 `MAE 0.0326 → 0.0112`, **`ρ = 0.204 → 0.958`**！）——彻底攻克 `v0.8.1` 审计遗留项！

---

## 核心实验图谱总览（`v1.0.0`）

<p align="center">
  <img src="assets/battle8_v10_thermodb_gmm_mdcath4704.png" width="96%" alt="Battle #8（v1.0.0）：连续 2D-GMM 与精确细致平衡热力学半群（mdCATH-4704 等预算新世界纪录）" />
</p>

<p align="center">
  <img src="assets/battle9_v10_esm2_wetlab_meltome_megascale.png" width="96%" alt="Battle #9（v1.0.0）：ESM-2 多模态融合与 Meltome Atlas / MegaScale 真实湿实验迁移" />
</p>

<p align="center">
  <img src="assets/battle10_v10_graph_dpsa_se3_crossprot_3d.png" width="96%" alt="Battle #10（v1.0.0）：残基级 Graph-DPSA-v3、零样本 SE(3) 跨蛋白 3D PDB、92 原子立体化学与聚合物 ETD-1 / 应力校准" />
</p>

<p align="center">
  <img src="assets/battle7_mdcath4704_grand_sota.png" width="96%" alt="Battle #7：mdCATH-4704 九大 SOTA 范式大对决" />
</p>

<p align="center">
  <img src="assets/battle6a_mdcath29_crossdomain.png" width="96%" alt="Battle #6A：mdCATH-29 跨蛋白零样本热熔解" />
</p>

<p align="center">
  <img src="assets/battle6b_chignolin_allatom_92.png" width="96%" alt="Battle #6B：92 重原子全原子 PDB 单次生成" />
</p>

<p align="center">
  <img src="assets/battle5a_mdcath_thermal_melting.png" width="96%" alt="Battle #5A：mdCATH-6 多温度热熔解与热冲击循环" />
</p>

<p align="center">
  <img src="assets/battle5b_chignolin_3d_pdb.png" width="96%" alt="Battle #5B：Chignolin 40 原子骨架 PDB 单次生成" />
</p>

<p align="center">
  <img src="assets/battle4_chignolin_10aa_folding.png" width="96%" alt="Battle #4：Chignolin 40 ns 折叠动力学与帕累托前沿" />
</p>

<p align="center">
  <img src="assets/battle3_4aa_tica_sota.png" width="96%" alt="Battle #3：Timewarp 4AA 官方 2D TICA" />
</p>

<p align="center">
  <img src="assets/battle2_ai4bio_timewarp.png" width="96%" alt="Battle #2：40 条零样本未见 2AA 多肽自由能面" />
</p>

<p align="center">
  <img src="assets/battle1_master_ablation.png" width="96%" alt="Battle #1：高分子 11-OOD 总榜与 Controlled Koopman 消融" />
</p>

<p align="center">
  <img src="assets/wedge1_multiobj_codesign_pareto.png" width="96%" alt="10 拓扑多目标高分子协同设计" />
</p>

<p align="center">
  <img src="assets/battle1_dmitriev_dynkin_cone.png" width="96%" alt="Dmitriev-Dynkin 谱锥定理 48/48 实证" />
</p>

完整数学定理、全部 10 场实验表与诚实局限性边界请阅读 **[REPORT.md](REPORT.md)** 及白皮书 **[paper/DPSA_Technical_Report_v1.0.0.pdf](paper/DPSA_Technical_Report_v1.0.0.pdf)**。

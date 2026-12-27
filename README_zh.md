# DPSA：面向随机分子动力学的受控对偶传播子半群架构（`v4.0.0`）

[![CI](https://github.com/True-Litianyi/dpsa/actions/workflows/ci.yml/badge.svg)](https://github.com/True-Litianyi/dpsa/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/True-Litianyi/dpsa)](https://github.com/True-Litianyi/dpsa/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**DPSA（`v4.0.0`）** 是一个基于受控连续时间马尔可夫半群的随机分子动力学算子学习框架。给定初始状态分布 $p(0)$ 与物理控制条件 $u$（共价拓扑图、化学不相容参数，或蛋白质结构/序列描述符与温度 $T$），DPSA 通过 $p(\tau) = p(0)\exp(\tau Q_\omega(u))$ 在概率空间中解析演化宏观状态分布，避免长程自回归误差累积与昂贵的蒙特卡洛轨迹集成采样。

本仓库在两类物理体系上提供系统评测：（1）**3D 介观高分子自组装**（`PYGAMD` DPD 轨迹，最高 98,304 珠子、三阶段变温逆向设计及零 GPU 纯 NumPy CPU SDK/工作台）；（2）**全原子蛋白质构象动力学与系综生成**（`Timewarp` 2AA/4AA 多肽、10 残基 `Chignolin`、`mdCATH-4704` 4,704 个 CATH 结构域、真实湿实验 `Meltome Atlas` 与 `MegaScale` 迁移、通过独立 **OpenMM 8.6 `AMBER14SB + GBn2`** 力场认证的单次严格 $\mathrm{SE}(3)\times\mathbb{T}^4$ 全重原子 3D `.pdb` 解码、纯序列残基级 `SeqGraph-DPSA-v4`，以及扩展至 **`49.22M` 参数（`DPSA-ATLAS-Large v4.0`）**、联合 `1,112` 个 ATLAS 蛋白与 `514` 个零泄漏多温 `mdCATH` 结构域预训练、采用未修改 `bjing2016/alphaflow` 官方脚本评测的 **ATLAS 300 K 82 蛋白外部基准**）。

[English README](README.md) · **[技术报告 PDF (v4.0.0)](paper/DPSA_Technical_Report_v4.0.0.pdf)** · **[Markdown 技术报告 (REPORT.md)](REPORT.md)** · **[完整复现套件 (benchmarks/)](benchmarks/README.md)** · **[高分子配方工作台](https://true-litianyi.github.io/dpsa/workbench/)** · **[交互式 3D 浏览器](https://true-litianyi.github.io/dpsa/playground/)**

---

## `v4.0.0` 核心突破：`49.22M` 全原子缩放（1,112 ATLAS + 514 mdCATH 联合预训练）与 `DPSA Simulator Lab`

1. **`DPSA-ATLAS-Large v4.0`（`49.22M` 参数，`15.6×` 规模跃迁，零 MSA）**：采用 `23.62M` 9 层多尺度（$k=32$）边更新几何 Transformer 半群（精确 `fp32 ETD-1` + 48 个集体简正/GNN 模态）与 `25.60M` 10 层严格 $\mathrm{SE}(3)$ 等变（`fp64` 误差 `4.8×10⁻¹²–3.0×10⁻¹¹`）稀疏不变点注意力（`Sparse IPA`）全原子流，经 `1,112` 个 ATLAS 300 K 蛋白 + `514` 个零泄漏多温 `mdCATH`（`1,542` 条 `320–379 K` 轨迹）联合预训练与双卡 H100 DDP 全量 300 K 精调，在未修改原版 `bjing2016/alphaflow` 评测的 **全部 82 个未见 ATLAS 蛋白（20,500 全原子模型）** 上相对 `v3.0 (3.15M)` 实现 **13/13 全列无回退跃升**：
   - **以半数参数量（`49.2M` vs `100M`）在 `11 / 13` 项官方指标上击败 `ESMFlow-MD+T Distilled`**：`Pairwise RMSD r` **`0.82`**（vs `0.80`）、`Global RMSF r` **`0.80`**（vs `0.79`）、`Per-Target RMSF r` **`0.89`**（vs `0.87`）、`RMWD var` **`1.08 Å`**（vs `1.35`）、`MD PCA W2` **`1.36 Å`**（vs `1.48`）、`Joint PCA W2` **`1.75 Å`**（vs `1.81`）、`PC sim > 0.5` **`45.1%`**（vs `40.0%`）、`Weak Contacts J` **`0.61`**（vs `0.48`）、`Exposed SASA J` **`0.67`**（vs `0.44`）、`Exposed MI ρ` **`0.36`**（vs `0.16`）。
   - **击败满血 `100M ESMFlow-MD+T`（慢 `~17×`）**：`MD PCA W2`（**`1.36`** vs `1.44 Å`）、`Weak Contacts J`（**`0.61`** vs `0.59`）、`Exposed SASA J`（**`0.67`** vs `0.50`）与 `Exposed MI ρ`（**`0.36`** vs `0.22`）；并在集体主模态对齐 `PC sim > 0.5`（**`45.1%`** vs `44.0%`）、溶剂暴露口袋 `Exposed SASA J`（**`0.67`** vs `0.51`）与变构互信息 `Exposed MI ρ`（**`0.36`** vs `0.26`）上反超含 MSA 的满血 **`93M AlphaFlow-MD+T`**（慢 `~18×`），同时独有 **`0→100 ns` 显式时间弛豫动力学**（`r = 0.766`，MAE `0.819 → 1.232 Å`）。*（诚实局限：满血 `93M AlphaFlow-MD+T (+MSA)` 在跨蛋白全局方差 `Pairwise RMSD r = 0.94 vs 0.82`、`Global RMSF r = 0.91 vs 0.80`、`RMWD = 1.95 vs 2.31 Å` 与瞬态接触 `Transient Contacts J = 0.49 vs 0.37` 上仍保持领先。）*
   - **独立 OpenMM 8.6 `AMBER14SB + GBn2` 真物理 2 ps MD 审计（10 个跨长度未见蛋白，`76–594 AA`）**：实现 **`10 / 10`（100%）零崩溃真 MD 存活**（攻克 `v3.0` 在 567 AA `5znj_A` 崩溃问题），Lovell Ramachandran 优势区/允许区由 `33.2% / 72.4%` 飙升至 **`84.0% / 98.1%`**（逼近 X-ray 晶体 `89.0% / 99.4%`），最小化势能深化至 **`-143.94 kJ/res`**（达晶体 `-153.34` 的 `93.9%`），2 ps MD 漂移降至 **`1.628 Å`**（`-25.6%`）。
2. **四合一交互式 `DPSA Simulator Lab`（`dpsa-sim lab`）**：支持浏览器内自定义参数并实时对照 Ground Truth 运行全部 4 大领域（ATLAS 3D 全原子支持在线切换 `v4.0 49.22M` vs `v3.0 3.15M` + 上传任意 PDB + 现场调用 OpenMM 8.6 GPU 验真；mdCATH 变温解折叠；高分子 3D DPD + 现场调用 `PYGAMD v1.5.1`；纯序列突变 `ΔΔG` 对比 51 湿实验 MegaScale 蛋白）。

<p align="center">
  <img src="assets/v40_atlas_scaling_49m_vs_alphaflow.png" width="96%" alt="DPSA v4.0 Scaling (49.22M) 对比 ICML 2024 AlphaFlow / ESMFlow 官方 82 蛋白评测" />
</p>

## `v3.0.0` 四大核心里程碑

在 `v2.0.0` 基础上，**`DPSA v3.0.0`** 完成了四项关键科学突破：

1. **战役 1A — `mdCATH-4704` 3 种子全列超越（`CholeskyHellingerFlow2D` + 随机二维 Sobol-QMC）**：在严格马尔可夫前提下（**零** $u / T / \tau$ 捷径；$Q_\omega$ 严格仅以 $\Delta t \le 20\text{ ns}$、等预算 `30k × 512` 训练），采用矩匹配满协方差 $2\times 2$ Cholesky 高斯基底与 **随机二维 Sobol 拟蒙特卡洛（`Sobol-QMC64`）**，`DPSA-ESM2-GNM + CholFlow` 在 **全部指标列**上严格击败 3 种子 `AdaLN-DiT MC=32`（`78.5 s`）与 `EDM MC=32`（`78.8 s`）：`RMSD = 1.279 ± 0.011 Å`、`EndRMSD = 1.483 ± 0.018 Å`、`Rg = 0.519 ± 0.003 Å`、`R² = 0.810 ± 0.002`、**`W1 = 1.612 ± 0.011 Å`**、**`2D-JSD = 0.00100 ± 0.00015`**（较 `AdaLN-DiT 0.00110` 降低 **`9.1%`**，`s42 = 0.00081`），端到端仅 **`3.43 s`（快 `22.9×`；i.i.d. MC=32 仅 `2.29 s`，快 `34.3×`）**；即便强制精确细致平衡的 **`DPSA-ThermoDB + CholFlow`**（`DB = 2.31×10⁻¹⁸`）亦以 **`2D-JSD = 0.00106 ± 0.00007`** 击败 3 种子 `AdaLN-DiT`。
2. **战役 1B — 扩展至 613 个全长 CATH 蛋白（`50–200 AA`）并修复肽键羰基氧与拉氏图**：在 `AllAtomKinematics(use_peptide_oxygen=True)` 中实现解析 $sp^2$ 反式肽平面羰基氧 `O(i)`（晶体 FK 重建误差 `0.486 → 0.322 Å`，`O` 误差 `0.192 Å`，`fp64` 等变误差 `1.67×10⁻¹⁵–1.42×10⁻¹⁴`），配合可微 $(\phi,\psi,\omega)$ 扭转监督与 MolProbity 拉氏图投影，在 **98 个零同源未见 `50–200 AA` 蛋白（`1,960` 份全重原子 `.pdb`）** 上将 **Ramachandran 优势区/允许区由 `26.7% / 64.0%` 跃升至 `90.9% / 98.6%`**、反式肽键 `trans-ω = 91.3%`，全面领先 15 跳自回归基线（全原子 RMSD `3.665 / 3.520 vs 4.545 Å`、$R_g$ `1.248 vs 1.877 Å`、3D $\rho$ `0.833 vs 0.477`、键长 `0.0102 Å`、`100.00%` L-手性、碰撞降 `6.9×`，快 **`7.5×` / Raw `18.0×`**）。同步扩展至 613 蛋白的纯序列 `SeqGraph-DPSA-v4-1K` 使湿实验 `MegaScale ΔΔG` 独立零样本相关性跃升 `7.6×`，带动 `ESM-2 LLR` 零样本融合提升 **`+0.0200`（汇总 $\rho$） / `+0.0217`（逐 WT $\rho$）**、`n=200` 少样本提升 `+0.0105 / +0.0116`。
3. **战役 1C — 第三方独立 OpenMM 8.6 `AMBER14SB + GBn2` 真实力场 2 ps MD 认证（30 未见蛋白，210 条 MD 轨迹）**：完全在外部真实物理引擎 OpenMM 8.6 中执行加氢、L-BFGS 能量最小化与 1,000 步（`2 ps`, 300 K）真实分子动力学续跑：**`DPSA-SE3-AllAtom-v3`** 取得 **`98.9%`（`89/90`）零崩溃续跑率**、**`91.1%` 负 AMBER 势能率**（中位 $E_{\min} = -111.2\text{ kJ/res}$，接近晶体 `-142.7`）与 `3.215 ± 1.681 Å` 2 ps 漂移；而 15 跳自回归 `Autoreg-v3` 仅 `71.1%` 零崩溃、`20.0%` 负能量（中位 `+217.2 kJ/res`）且 2 ps 漂移高达 `7.139 Å`（`2.22×` 劣化）。认证示例文件：[`examples/dpsa_se3_allatom_v3_openmm_certified_1fx7B03.pdb`](examples/dpsa_se3_allatom_v3_openmm_certified_1fx7B03.pdb)。
4. **战役 2 — 官方 ATLAS 300 K 82 蛋白外部基准对决（`DPSA-ATLAS-300K`，原版未修改 `bjing2016/alphaflow` 评测）**：在 450 个全长 ATLAS 蛋白（`38–800 AA`，零截断；仅 **`3.15M` 参数**，比 `93–100M` AlphaFlow/ESMFlow 小 `30×`）上单卡 18 分钟训练完成，仅耗时 **`337.0 s`（`4.11 s/蛋白`）** 为**全部 82 个官方 `atlas_test.csv` 蛋白（`39–724 AA`）生成 20,500 个全重原子 `.pdb` 构象**。使用未修改原版 `analyze_ensembles.py` + `print_analysis.py` 实测：全面超越 `GNM` 与 `ANM`（`Pairwise r = 0.78` vs `0.71/0.65`、`Global RMSF r = 0.76` vs `0.64/0.55`、`Per-Target RMSF r = 0.79` vs `0.72/0.76`、`MD PCA W2 = 1.55` vs `1.84/1.73 Å`、`Joint PCA W2 = 1.99` vs `2.44/2.35 Å`、`%PC-sim>0.5 = 31.7%` vs `13%/23%`，中位成对 RMSD `2.88` 紧贴 MD `2.92 Å`），并在 `RMWD var`（`1.29` vs `1.35 Å`）、`Weak Contacts J`（`0.56` vs `0.48`）、隐蔽口袋 `Exposed Residue J`（`0.62` vs `0.44` / 满血 AlphaFlow `0.51`）与变构 `Exposed MI ρ`（`0.29` vs `0.16` / 满血 AlphaFlow `0.26`）上领先 `ESMFlow-MD+Templates Distilled`，同时独有 **`0 → 100 ns` 显式时间弛豫动力学**（`5 → 100 ns DispMAE 0.883 → 1.315 Å`，$r = 0.709 \to 0.728$）；并诚实呈现 `30×` 参数量的满血 `ESMFlow+T` / `AlphaFlow+T` 在 `RMWD trans`（`1.64–1.66` vs `2.09 Å`）与 `Transient Contacts`（`0.47–0.49` vs `0.27`）上的优势。

---

## 适用边界、文献定位与诚实权衡

1. **宏观统计量与分布预测 vs. 全原子显式溶剂模拟**：DPSA 核心半群用于毫秒级演化粗粒化统计分布、自由能面与弛豫动力学；在 3D 笛卡尔全原子生成中，DPSA 作为宏观/逐残基动力学条件先验驱动单次 $\mathrm{SE}(3)\times\mathbb{T}^4$ 流解码器（已通过独立 OpenMM 8.6 `AMBER14SB+GBn2` 2 ps 真实 MD 认证），但**不能**替代含亚皮秒显式溶剂/配体化学反应的全原子 MD 模拟。
2. **`mdCATH-4704` 与 `ATLAS 300 K` 公平定位**：在 `v3.0.0` 中，严格马尔可夫 `CholeskyHellingerFlow2D` + 随机二维 `Sobol-QMC64` 已在 `mdCATH-4704` 全部指标列上严格超越 3 种子 `AdaLN-DiT MC=32` 与 `EDM MC=32`（`2D-JSD = 0.00100 / 0.00106 vs 0.00110`，快 `22.9×`）；若需零采样方差的亚秒级确定性推理，仍可直接选用纯解析 `Continuous2DGMMHead`（`0.93 s`）。在 `ATLAS 300 K` 上，`3.15M` 参数的晶体条件化 `DPSA-ATLAS-300K` 明确对标同类含晶体模板的 `+Templates` 基线（`GNM`、`ANM`、`ESMFlow-MD+Templates`、`AlphaFlow-MD+Templates`），而非无模板纯 MSA 推理。
3. **算子结构一致性 vs. 物理预测精度**：Metzler 生成矩阵、Chapman–Kolmogorov 半群残差（`~10⁻¹⁴`）与细致平衡残差（`~10⁻¹⁸`）仅刻画**模型内部算子的数学自洽性**，不代表物理误差为零；物理精度必须通过零同源未见蛋白与真实湿实验基准独立检验。
4. **文献定位**：连续时间马尔可夫链、可逆生成矩阵参数化与变分迁移算子建立在 McGibbon & Pande（2015）、Mardt 等（2018, VAMPNets）、Wu & Noé（2020）与 Gneiting & Raftery（2007）等经典理论之上；DPSA 的贡献在于将其组装为不依赖体系 ID 的跨蛋白/跨拓扑条件化架构（谱图物理先验 + Hellinger 球面流/连续 GMM + 精确 `ETD-1` + 单次 $\mathrm{SE}(3)\times\mathbb{T}^4$ 全原子解码）。

---

## 独立复现与可验证材料

仓库已公开完整的数据切分清单、29 份原始实验 JSON、20 份脱敏训练/预处理/9 范式基线脚本，以及 GitHub Release 托管的 7 份预训练蛋白质权重：

```bash
# 1. 零 GPU 一键验证 4,234 / 470 零同源 CATH 切分与全部 v1.0 + v2.0 + v3.0 主表（含严格数值断言）：
python3 benchmarks/reproduce_tables.py

# 2. 下载 GitHub Release 中的 6 份 v3.0.0 预训练蛋白质权重（~82 MB）并验证物理不变量：
curl -LO https://github.com/True-Litianyi/dpsa/releases/download/v3.0.0/dpsa_v300_protein_checkpoints.tar.gz
mkdir -p checkpoints && tar -xzf dpsa_v300_protein_checkpoints.tar.gz -C checkpoints/
python3 benchmarks/mdcath4704/eval_checkpoint.py --ckpt checkpoints/ckpt_DPSA_ThermoDB_CholFlow_s42.pt

# 3. 运行 SDK 单测、CLI 文档自动测试及 v1.0/v2.0/v3.0 PyTorch 物理不变量测试：
pytest -v tests/test_dpsa_sdk.py
```

---

## 核心实验结果汇总（`v3.0.0`）

### 1. 战役 1A：`mdCATH-4704` 3 种子全列超越（严格等预算 `30k × 512`）

| 方法（`30k × 512` 等预算） | RMSD MAE (Å) ↓ | EndRMSD (Å) ↓ | $R_g$ MAE (Å) ↓ | W1 (Å) ↓ | 2D-JSD ↓ | 推理耗时 (s) ↓ | 关键特性 |
|---|---:|---:|---:|---:|---:|---:|---|
| **DPSA-ESM2-GNM + CholFlow (`v3.0` QMC64, 3s)** | 1.279 ± 0.011 | 1.483 ± 0.018 | **0.519 ± 0.003** | **1.612 ± 0.011** | **0.00100 ± 0.00015** | 3.43 s | **全列超越** 3 种子 DiT/EDM，快 `22.9×` |
| **DPSA-ThermoDB + CholFlow (`v3.0` QMC64, 3s)** | 1.320 ± 0.008 | 1.503 ± 0.008 | 0.533 ± 0.003 | 1.673 ± 0.012 | **0.00106 ± 0.00007** | 3.44 s | 精确细致平衡（`2.3×10⁻¹⁸`），`2D-JSD` 击败 DiT |
| **DPSA-GNM + CholFlow (`v3.0` QMC64, 3s)** | **1.277 ± 0.010** | **1.482 ± 0.010** | 0.523 ± 0.001 | 1.644 ± 0.008 | 0.00114 ± 0.00014 | 3.43 s | 纯晶体 80D GNM（零 ESM-2），最佳 RMSD |
| **AdaLN-DiT CFM (MC=32, 3s)** | 1.314 ± 0.018 | 1.556 ± 0.022 | 0.550 ± 0.004 | 1.746 ± 0.015 | 0.00110 ± 0.00010 | 78.51 s | 最强扩散/流基线，慢 `22.9×–34.3×` |
| **EDM Score-SDE (MC=32, 3s)** | 1.316 ± 0.015 | 1.557 ± 0.011 | 0.558 ± 0.007 | 1.801 ± 0.016 | 0.00150 ± 0.00010 | 78.84 s | 被三组 DPSA `v3.0` 全面超越 |

### 2. 战役 1B & 1C：613 蛋白（`50–200 AA`）全重原子 `.pdb` 与独立 OpenMM 8.6 `AMBER14SB + GBn2` 2 ps MD 认证

| 全重原子 3D 生成器（98 未见 `50–200 AA` 蛋白，1,960 PDB） | NFE | 全原子 RMSD ↓ | 全原子 $R_g$ ↓ | 3D $\rho$ ↑ | **Rama 优势 / 允许 ↑** | **反式 $\omega$ ↑** | 键长 MAE ↓ | 碰撞 `<1.8Å` ↓ | 耗时 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Autoreg SE(3)-AllAtom-v3 (15-hop)** | 240 | 4.545 Å | 1.877 Å | 0.477 | 76.2% / 94.3% | 54.3% | 0.0163 Å | 0.1228% | 253.9 s |
| **DPSA-SE3-AllAtom-v3 + Proj (0-hop)** | **16** | **3.665 Å** *(Raw 3.520)* | **1.248 Å** | **0.833** | **90.9% / 98.6%** | **91.3%** | **0.0102 Å** | **0.0177%** | **33.7 s (`7.5×`)** |

| 独立 OpenMM 8.6 `AMBER14SB + GBn2` 认证（30 未见蛋白，210 条 2 ps MD） | 模型数 | **2 ps MD 零崩溃率 ↑** | **负 AMBER 势能率 ↑** | **中位 $E_{\min}$ (kJ/res) ↓** | **Rama 优势 / 允许 ↑** | 2 ps MD 漂移 (Å) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| *真实晶体参考* | 30 | 100.0% | 100.0% | −142.7 | 94.2% / 99.5% | 1.224 ± 0.215 |
| **`DPSA-SE3-AllAtom-v3 + Proj` (0-hop)** | 90 | **98.9% (`89/90`)** | **91.1% (`82/90`)** | **−111.2** | **90.5% / 98.2%** | **3.215 ± 1.681** |
| **`Autoreg SE(3)-AllAtom-v3` (15-hop)** | 90 | 71.1% (`64/90`) | 20.0% (`18/90`) | +217.2 | 76.9% / 94.2% | 7.139 ± 2.716 (`2.22×`) |

### 2B. 战役 2：官方 ATLAS 300 K 82 蛋白外部基准（未修改 `bjing2016/alphaflow` 官方评测）

| 方法（官方 ATLAS 300 K，全部 82 测试蛋白，39–724 AA 零截断） | 参数量 | Pairwise $r$ ↑ | Global RMSF $r$ ↑ | Per-Target RMSF $r$ ↑ | RMWD (Trans/Var) ↓ | MD PCA $W_2$ ↓ | Joint PCA $W_2$ ↓ | %PC-sim $>0.5$ ↑ | Weak $J$ ↑ | Exp. $J$ ↑ | Exp. MI $\rho$ ↑ | 显式 $\tau$ 动力学 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **GNM / ANM** *(弹性网络)* | — | 0.71 / 0.65 | 0.64 / 0.55 | 0.72 / 0.76 | 2.47 / 2.54 | 1.84 / 1.73 | 2.44 / 2.35 | 13% / 23% | — | — | — | ❌ |
| **`DPSA-ATLAS-300K` (`v3.0`, 4.11 s/蛋白)** | 3.15M | 0.78 | 0.76 | 0.79 | 2.58 *(2.09/1.29)* | 1.55 | 1.99 | 31.7% | 0.56 | 0.62 | 0.29 | ✅ `0→100 ns` |
| **`DPSA-ATLAS-Large` (`v4.0`, 15.0 s/蛋白, 零 MSA)** | **49.22M** | **0.82** | **0.80** | **0.89** | **2.31** *(1.94/**1.08**)* | **1.36** | **1.75** | **45.1%** | **0.61** | **0.67** | **0.36** | **✅ `0→100 ns` (`r=0.766`)** |
| *`ESMFlow-MD+T` Distilled (ICML '24)* | ~100M | 0.80 | 0.79 | 0.87 | 2.27 *(1.70/1.35)* | 1.48 | 1.81 | 40% | 0.48 | 0.44 | 0.16 | ❌ |
| *`ESMFlow-MD+T` Full (ICML '24)* | ~100M | 0.85 | 0.84 | 0.90 | 2.17 *(1.66/1.07)* | 1.44 | 1.70 | 49% | 0.59 | 0.50 | 0.22 | ❌ |
| *`AlphaFlow-MD+T` Full (ICML '24)* | ~93M | 0.94 | 0.91 | 0.90 | 1.95 *(1.64/1.01)* | 1.25 | 1.58 | 44% | 0.62 | 0.51 | 0.26 | ❌ |

### 3. 613 蛋白纯序列 `SeqGraph-DPSA-v4-1K` 与湿实验 `MegaScale ΔΔG`（51 未见 WT）

| `MegaScale ΔΔG` 训练规模（51 严格蛋白互斥未见 WT） | 纯 `Local ESM-2 + LLR` (`MAE` / `Pooled ρ` / `Per-WT ρ`) | `Local ESM-2 + LLR` + **位点 `SeqGraph-DPSA-v4-1K`** | 相对变化 |
|---|---|---|---|
| **零样本 (`n = 0`)** | `0.937` / `0.4555` / `0.4303` | **`0.924`** / **`0.4755`** / **`0.4520`** | **`−0.013` / `+0.0200` / `+0.0217`** |
| **少样本 (`n = 200`, 3 种子)** | `0.629` / `0.5739` / `0.5741` | **`0.619`** / **`0.5844`** / **`0.5857`** | **`−0.010` / `+0.0105` / `+0.0116`** |
| **中规模 (`n = 1,000`, 3 种子)** | `0.528` / **`0.6632`** / `0.6521` | **`0.525`** / `0.6630` / **`0.6522`** | `−0.003` / `−0.0001` / `+0.0002` |
| **全量 (`n = 6,000`, 3 种子)** | `0.507` / **`0.6819`** / `0.6748` | **`0.507`** / `0.6807` / **`0.6767`** | `−0.0003` / `−0.0011` / `+0.0019` |

### 4. Chignolin 折叠与 92 重原子投影 + 3D 高分子自组装

- **Chignolin**：3 种子等预算下 `DPSA_m64`（`9.3 ms`）取得 `TICA-JSD = 0.0409 ± 0.0035`、`ΔG MAE = 1.94 kJ/mol`；搭配 92 重原子内坐标立体化学投影（`SC-Proj`）在 `2.93 s` 内生成 7,920 个全原子 `.pdb`，97 根共价键 MAE `0.0166 Å`、134 组键角 `0.0151 Å`、`100.0%` L-手性、`0.0003%` 碰撞。
- **高分子自组装（`dpsa-engine v3.0.0`）**：精确 `ETD-1` 积分在 `dt = 5.0` 下仍保持 `2.38×10⁻⁷` 质量守恒；独立拟合的 `CalibratedStressHead` 将 11 组未见 OOD 链拉伸应力 MAE 由 `0.0326` 降至 `0.0112`（`ρ: 0.204 → 0.958`），并在 5 个真实 `PYGAMD` 协同设计候选上将 MAE 降至 `0.0091`（`ρ: -0.200 → +0.900`）。

---

## CPU Python SDK 与 CLI 快速上手

```bash
pip install -e .
dpsa-sim analyze --topology ring --n-a 6 --n-b 6
dpsa-sim inverse --topology ring --n-a 6 --n-b 6 --target 0.22,0.08,0.18
dpsa-sim codesign --target 0.26,0.09,0.26 --stress-weight 0.35
dpsa-sim serve --port 8080
```

完整数学推导、实验表格与局限讨论请参阅 **[REPORT.md](REPORT.md)** 与 **[paper/DPSA_Technical_Report_v3.0.0.pdf](paper/DPSA_Technical_Report_v3.0.0.pdf)**。

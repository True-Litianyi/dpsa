# DPSA：面向随机分子动力学的受控对偶传播子半群架构（`v5.0.0`）

[![CI](https://github.com/True-Litianyi/dpsa/actions/workflows/ci.yml/badge.svg)](https://github.com/True-Litianyi/dpsa/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/True-Litianyi/dpsa)](https://github.com/True-Litianyi/dpsa/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English README](README.md) · **[技术报告 PDF (v5.0.0)](paper/DPSA_Technical_Report_v5.0.0.pdf)** · **[Markdown 技术报告 (REPORT.md)](REPORT.md)** · **[三级独立复现套件 (benchmarks/)](benchmarks/README.md)** · **[更新日志 (CHANGELOG.md)](CHANGELOG.md)** · **[高分子配方工作台](https://true-litianyi.github.io/dpsa/workbench/)**

---

## 概述（Overview）

**DPSA（`v5.0.0` — `DPSA-OmniProt-v5.0`）** 是一个面向随机分子动力学的受控连续时间马尔可夫半群算子学习框架。在 `v4.1.0` 受控因果消融（`No ESM-2` 纯物理反而提升跨蛋白泛化）、校准审计与失败案例诊断的直接指导下，**`DPSA-OmniProt-v5.0`** 推出 **77.98M 纯物理统一全原子蛋白基座模型（`0` 冻结 ESM-2 参数，总系统参数量较 `v4.0` 缩减 `2.54×`，较 `650M ESMFlow` 缩减 `8.3×`）**：
- 在 `1,112` 个官方 ATLAS 300 K 蛋白与 `969` 个无泄漏全长（`50–483 AA`）五温度（`320–450 K`）`mdCATH` 结构域（共 **`5,957` 条真实 3D MD 轨迹**）上联合训练；
- **同一份 298 MB 纯物理单权重**在未修改原版 `bjing2016/alphaflow`（锁定 commit `0408d7c`）官方 **ATLAS-82** 基准上以 **`9 / 13` 领先满血 `650M ESMFlow-MD+Templates`（ICML 2024）**（较 `v4.0` 的 `4 / 13` 跃升 +5 项）、以 **`12 / 13` 领先 `v4.0`**（6 项经 Holm–Bonferroni 校正显著 $p_{\text{Holm}}<0.05$），并通过 `10 / 10` 独立 OpenMM 8.6 `AMBER14SB + GBn2` 2 ps MD 审计；
- 引入个体重复轨迹精确 CRPS，彻底修复 `v4.1` 的长时程欠分散问题（`100 ns` 名义 `90%-PI` 实测覆盖率 **`58.2% → 82.5%`**，`0→100 ns` MAE 降低 **`14.2%`** 至 `1.173 Å`，实证 CK `50→100 ns r = 0.906`）；
- 同一权重同步在 **`151` 个零同源未见 CATH 域 × 5 温度（`320–450 K`，`755` 条 3D 轨迹）**上再现连续全原子热解折叠（总计 **Pooled 3D RMSD Spearman `= 0.900`**，`320 K` Cα RMSD / $R_g$ MAE `= 0.872 / 0.321 Å`），并已热部署上线至 `DPSA Simulator Lab`（含 300–450 K 实时温度滑块）。

---

## 核心贡献与文献定位

连续时间马尔可夫链、矩阵指数半群、Metzler 生成矩阵、细致平衡、流匹配与谱图理论均为既有数学基础（代表文献包括 McGibbon & Pande 2015、Mardt 等 2018 VAMPNets、Wu & Noé 2020、Gneiting & Raftery 2007）。DPSA 的方法学贡献在于将其组织为不依赖体系 ID 的跨体系条件化架构：

- **结构与控制条件化神经生成矩阵**：结合无参数着色拉普拉斯 `Graph-RPA`（高分子）与 `ANM/GNM` 谱图物理先验（蛋白质），实现对未见拓扑与零同源 CATH 超家族的零样本泛化。
- **受约束低秩 / 耦合 `ETD-1` Metzler 参数化**：保证概率非负、质量守恒及超视野外推有界（详见下方受控消融验证）。
- **可逆细致平衡与半群条件化高维解码**：支持精确可逆热力学分解（`DB ~ 10⁻¹⁸`，纯实谱），并与单次稀疏不变点注意力（`Sparse IPA`）全原子流及严格马尔可夫 `CholeskyHellingerFlow2D` 结合。

---

## 核心实验结果

### 1. `DPSA-OmniProt-v5.0` 统一双域评测（官方 ATLAS-82 + 零同源 `mdCATH` `320–450 K` 单权重双榜）

采用未修改原版 `bjing2016/alphaflow`（锁定 commit `0408d7c89dac444a43a9089d7427ce470b0a5e67`）评测全部 82 个官方未见测试蛋白（`39–724 AA`，零截断，共 `20,500` 个全重原子 `.pdb`），同时用**同一份单权重**评测 `151` 个零同源未见全长 CATH 域 × 5 温度（`320–450 K`，`755` 条 3D 轨迹）。所有胜负统计均由 `benchmarks/reproduce_tables.py` 自动校验：

<p align="center">
  <img src="assets/v50_omniprot_unified_benchmarks.png" width="96%" alt="DPSA-OmniProt-v5.0 纯物理统一模型在 ATLAS-82、参数帕累托、3 重复校准修复与零同源 320-450 K 3D 热解折叠上的全量评测" />
</p>

| 方法（官方 ATLAS 300 K，全部 82 测试蛋白） | 可训练 / 冻结参数 | Pairwise $r$ ↑ | Global RMSF $r$ ↑ | Per-Target RMSF $r$ ↑ | RMWD (Trans / Var) ↓ | MD PCA $W_2$ ↓ | Joint PCA $W_2$ ↓ | %PC-sim $>0.5$ ↑ | Weak $J$ ↑ | Trans. $J$ ↑ | Exp. $J$ ↑ | Exp. MI $\rho$ ↑ | 显式 $\tau$ 与 $T$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **GNM / ANM** *(弹性网络)* | — | 0.71 / 0.65 | 0.64 / 0.55 | 0.72 / 0.76 | 2.47 / 2.54 | 1.84 / 1.73 | 2.44 / 2.35 | 13% / 23% | — | — | — | — | 否 |
| **`DPSA-ATLAS-300K` (`v3.0`, 450 ATLAS)** | 3.15M / 148.9M | 0.78 | 0.76 | 0.79 | 2.58 *(2.09 / 1.29)* | 1.55 | 1.99 | 31.7% | 0.56 | 0.27 | 0.62 | 0.29 | 仅 300 K |
| **`DPSA-ATLAS-Large` (`v4.0`, 1,112 ATLAS + 514 mdCATH)** | 49.22M / 148.9M | 0.82 | 0.80 | 0.89 | 2.31 *(1.94 / 1.08)* | 1.36 | 1.75 | **45.1%** | 0.61 | 0.37 | 0.67 | 0.36 | 仅 300 K |
| **`DPSA-OmniProt-v5.0` (`1,112` ATLAS + `969` 五温 mdCATH)** | **77.98M / `0`** | **0.85** | **0.85** | **0.89** | **2.17** *(1.80 / **1.01**)* | **1.26** | **1.63** | 37.8% | **0.62** | 0.40 | **0.70** | **0.37** | **是 (`300–450 K`, `0–300 ns`)** |
| *`ESMFlow-MD+Templates` (Distilled, ICML '24, 零 MSA)* | ~100M / ESMFold (~650M) | 0.80 | 0.79 | 0.87 | 2.27 *(1.70 / 1.35)* | 1.48 | 1.81 | 40.0% | 0.48 | 0.41 | 0.44 | 0.16 | 否 |
| *`ESMFlow-MD+Templates` (Full, ICML '24, 零 MSA)* | ~100M / ESMFold (~650M) | 0.85 | 0.84 | 0.90 | 2.17 *(1.66 / 1.07)* | 1.44 | 1.70 | 49.0% | 0.59 | 0.47 | 0.50 | 0.22 | 否 |
| *`AlphaFlow-MD+Templates` (Full, ICML '24, +MSA)* | ~93M / +MSA | 0.94 | 0.91 | 0.90 | 1.95 *(1.64 / 1.01)* | 1.25 | 1.58 | 44.0% | 0.62 | 0.49 | 0.51 | 0.26 | 否 |

- **程序化校验胜负统计（13 项官方指标，全精度浮点）**：`DPSA-OmniProt-v5.0` 以 **`9 / 13`** 领先满血 `650M ESMFlow-MD+T`（较 `v4.0` 的 `4 / 13` 跃升 5 项，反超 `Pairwise r`、`Global RMSF r`、`RMWD 2.168 vs 2.170`、`RMWD var 1.009 vs 1.070`、`Joint PCA W2 1.631 vs 1.700` 等）、以 **`10 / 13`** 领先 `ESMFlow-Distilled`、以 **`4 / 13`** 领先满血 `AlphaFlow-MD+T (+MSA)`（在零 MSA、零 ESM-2 下反超 `RMWD var`、`Weak Contacts J`、`Exposed SASA J` 与 `Exposed MI ρ`）、以 **`12 / 13`** 领先 `DPSA v4.0`（6 项经 Holm–Bonferroni 显著：$p_{\text{Holm}} < 0.05$，含 `Transient Contacts J` `0.375 → 0.404` [$p_{\text{Holm}}=3.77\times 10^{-4}$] 与 `RMWD` `2.312 → 2.168 Å` [$p_{\text{Holm}}=4.82\times 10^{-3}$]；诚实报告 `%PC-sim > 0.5` 由 `45.1%` 变为 `37.8%`，但平均 `Top-PC |Cosine Sim|` 保持一致 `0.418 vs 0.418`）。
- **零同源未见 `mdCATH` 五温度（`320–450 K`）3D 全原子热解折叠（`151` 域 × 5 温度 = `755` 轨迹）**：`320 K` 达 Cα RMSD MAE `0.872 Å`、$R_g$ MAE `0.321 Å`、跨域 Spearman `0.887`；升温至 `450 K` 时平均 3D Cα RMSD 从 `3.72 Å` 平滑展开至 `10.05 Å`（真实 GROMACS MD：`4.28 → 11.19 Å`），全温区总计 **Pooled 3D RMSD Spearman = `0.8996`**、3D $R_g$ MAE = **`0.633 Å`**。
- **3 重复校准修复与 OpenMM 8.6 审计**：`100 ns` 名义 `90%-PI` 实测覆盖率从 `v4.0` 的 `58.2%` 跃升至 **`82.5%`**（`50 ns` `50%-PI = 49.0%`，`0→100 ns` MAE 降至 `1.173 Å` [-14.2%]，实证 CK `50→100 ns r = 0.906`）；10 蛋白（`76–594 AA`）OpenMM 8.6 `AMBER14SB + GBn2` 2 ps MD **`10 / 10`（100%）通过**（`E_min = -135.56 kJ/res`，最小化漂移 `0.502 Å`，2 ps 漂移 `1.600 Å`，Ramachandran Allowed `97.87%`）。

### 2. 受控因果架构消融、统计显著性、经验 CK 与失败案例诊断（`v4.1.0`）

在完全相同的数据（`1,112` ATLAS 训练 / `39` 验证 / `82` 未见测试）、相同 $k=32$ 多尺度图、相同 9 层 `dim=384` 几何编码器、相同优化器、相同种子（`seed=42`）与 18 epoch 等预算下完成 7 组因果消融（`benchmarks/atlas300k/run_v41_causal_ablations.py`）：

<p align="center">
  <img src="assets/v41_causal_ablation_and_stats.png" width="96%" alt="DPSA v4.1.0 受控因果消融、配对 Bootstrap 效应量、经验 MD Chapman-Kolmogorov 与失败案例分析" />
</p>

| 受控 Stage-1 变体（82 未见 ATLAS 测试蛋白，`seed=42`） | 可训练 / 冻结参数 | 逐蛋白 RMSF $r$ ↑ | 全局 RMSF $r$ ↑ | 跨蛋白 PW $r$ ↑ | 均值偏移 $\mu$ (Å) ↓ | 100 ns $r$ ↑ | 100 ns MAE ↓ | 负概率 % ↓ | 最大质量误差 ↓ | 200 ns 外推上限 (Å) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Full DPSA v4.0 (+mdCATH-514)`** *(已发布权重)* | 23.62M / 148.9M | **0.8686** | 0.7758 | 0.7746 | **2.237** | **0.7663** | 1.2323 | **0.0%** | `2.38e-7` | `12.25` *(有界)* |
| **`DPSA (无 mdCATH, 仅 ATLAS-1112)`** *(18 ep)* | 23.62M / 148.9M | 0.8525 | 0.7628 | 0.7479 | 2.294 | 0.7574 | 1.2355 | **0.0%** | `2.38e-7` | `12.24` *(有界)* |
| **`无半群 (Direct Time MLP)`** *(18 ep)* | 23.93M / 148.9M | 0.8580 | 0.7756 | 0.7593 | 2.311 | 0.7552 | 1.2592 | 0.0% | `0.00e+0` | `12.22` *(不支持态重启)* |
| **`无 Metzler 约束 (自由线性算子 W)`** *(18 ep)* | 23.88M / 148.9M | 0.8547 | 0.7584 | 0.7451 | 2.285 | 0.7671 | 1.1935 | **39.9%** | **`20.94`** | **`108.90` (发散)** |
| **`等预算 Latent Neural ODE (RK2)`** *(18 ep)* | 23.79M / 148.9M | 0.8571 | 0.7691 | 0.7483 | 2.292 | 0.7610 | 1.2127 | 0.0% | `0.00e+0` | `12.27` |
| **`无物理先验 (移除 ANM/GNM)`** *(18 ep)* | 23.80M / 148.9M | 0.8581 | **0.6866** | **0.6552** | 2.292 | **0.7486** | **1.3313** | 0.0% | `2.38e-7` | `12.24` |
| **`无 ESM-2 (0 冻结参数, 纯物理先验)`** *(18 ep)* | **23.62M / 0.0M** | **0.8630** | **0.7936** | **0.8134** | 2.303 | 0.7544 | 1.2348 | **0.0%** | `2.38e-7` | `12.21` *(有界)* |

**核心因果与诚实发现**：
1. **物理先验是跨蛋白泛化的关键驱动**：移除 `ANM/GNM` 物理先验会导致 `Global RMSF r` 下降 `-0.076`、`Cross-Protein PW r` 暴跌 `-0.093`、`100 ns MAE` 恶化 `+0.096 Å`。
2. **Metzler 约束不可替代**：移除后产生 **`39.9%` 负概率**、概率质量和误差达 **`20.94`**，且在 200 ns（2× 超视野）外推中发散至 **`108.90 Å`**。
3. **半群 vs. Direct MLP / Neural ODE 的诚实归因**：共享同一 9 层几何编码器与 ANM 模态时，静态平衡态指标接近；半群的核心优势体现在动力学状态演化与**真实 MD 中间态重初始化**（经验 Chapman–Kolmogorov 检验：从 `10 / 20 / 50 ns` 真实 MD 状态继续演化至 `100 ns`，MAE 从 `1.232 Å` 单调降至 `1.104 / 1.075 / 1.002 Å`，`r` 由 `0.766` 升至 `0.824`）。
4. **意外但极具价值的发现（`No ESM-2`）**：在给定晶体三维结构与 `ANM/GNM` 谱时，移除 `148.9M` 冻结 ESM-2 反而将跨蛋白 `PW r` 从 `0.748` 提升至 **`0.813`**、`Global RMSF r` 提升至 **`0.794`**，说明在 `1,112` 个晶体蛋白上高维序列嵌入存在轻度过拟合，同时也证明 DPSA 的效果并非依赖 `148.9M` 冻结主干。
5. **三重复真实 MD 概率校准诚实审计**：`5 ns` 时预测区间校准良好（名义 90% 区间实际覆盖 `83.2%`，不确定度-误差相关性 $\rho = 0.624$）；但在 `100 ns` 时因 Stage-1 CRPS 监督的是 3 重复均值而非单条轨迹，90% 区间覆盖率降至 `58.2%`（欠离散），已明确记录为后续改进重点。
6. **失败案例诊断**：逐蛋白 `RMWD` 误差与真实 MD 内在柔性高度相关（`Spearman = +0.802`），与序列长度几乎无关（`+0.139`）；最差样本（`6p5x_B`、`7c45_A`、`6tgk_C`）均为发生 `>8 Å` 大幅度域间铰链或无序末端运动的高柔性蛋白。

### 3. 全系统计算开销透明对照表（`NVIDIA H100 80 GB`）

| 模型 / 任务类型 | 可训练参数 | 冻结参数 | 总参数 | 单蛋白预处理 | 训练开销 | 推理显存 | 分布/动力学延迟 | 250 构象全原子生成延迟 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`DPSA-OmniProt-v5.0` (`300–450 K` 统一)** | **77.98M** | **`0`（纯物理）** | **77.98M** | **~0.08 s（零 ESM-2）** | ~9 H100 GPU-h | ~2.6 GB | **0.032 s/蛋白** | **20.1 s/蛋白** |
| **`DPSA-ATLAS-Large v4.0`** | 49.22M | 148.90M (`ESM-2`) | 198.12M | ~0.12 s | ~14 H100 GPU-h | ~2.4 GB | **0.027 s/蛋白** | **15.0 s/蛋白** |
| **`DPSA-ATLAS-Large` Stage 1 (`无 ESM-2`)** | 23.62M | **0** | 23.62M | ~0.10 s | ~0.33 H100 GPU-h | ~1.4 GB | **0.026 s/蛋白** | — |
| **`DPSA-ATLAS-300K` (`v3.0`)** | 3.15M | 148.90M (`ESM-2`) | 152.05M | ~0.12 s | ~0.30 H100 GPU-h | ~1.3 GB | **0.011 s/蛋白** | **4.11 s/蛋白** |
| **`DPSA-ESM2-GNM + CholFlow` (`mdCATH`)** | 5.29M | 148.90M | 154.19M | ~0.05 s | ~0.15 H100 GPU-h | ~1.1 GB | **3.43 s / 2,350 条件** | — |
| **`DPSA-v3.1` 高分子 CPU SDK** | 0.70M (`int8`) | **0** | 0.70M | `< 1 ms` | ~0.50 GPU-h | 纯 CPU | **~15 ms**（前向） | — |

### 4. `mdCATH-4704`、613 蛋白全原子、湿实验与高分子基准摘要

- **`mdCATH-4704`（3 种子，`4,234 / 470` 零同源切分）**：`DPSA-ESM2-GNM + CholFlow (Sobol-QMC64, 3.43 s)` 取得 `RMSD = 1.279 ± 0.011 Å`、`EndRMSD = 1.483 ± 0.018 Å`、`Rg = 0.519 ± 0.003 Å`、`W1 = 1.612 ± 0.011 Å`（相对 `AdaLN-DiT MC=32` `1.746 Å` 显著更优，Welch $p = 0.0007$，`22.9×` 加速）及 `2D-JSD = 0.00100 ± 0.00015`（与 `AdaLN-DiT 0.00110 ± 0.00010` 存在 `1σ` 重叠，Welch $p = 0.486$，统计上视为可比水平）；精确细致平衡 `DPSA-ThermoDB + CholFlow`（`DB = 2.3×10⁻¹⁸`）亦达 `2D-JSD = 0.00106 ± 0.00007`。
- **613 蛋白全原子 + OpenMM 8.6（30 未见蛋白，210 条 2 ps MD）**：`98.9%`（`89/90`）零崩溃、`90.9% / 98.6%` Ramachandran、中位 $E_{\min} = -111.2\text{ kJ/res}$（`Autoreg-v3` 为 `71.1%` 与 `+217.2 kJ/res`）。
- **湿实验 `MegaScale ΔΔG`（51 未见 WT）与高分子 `PYGAMD`**：纯序列 `SeqGraph-DPSA-v4-1K` 将零样本 `ESM-2 LLR` 融合提升 `+0.0200 / +0.0217` $\rho$；高分子 `DPSA-v3.1` 11-OOD Seg MAE 为 `0.0470 ± 0.0021`（较 3 种子 `VAMPNet-3D` 低 `2.74×`），5 个 `PYGAMD` 实测协同设计应力 MAE `0.0091`（$\rho = +0.900$）。

---

## 三级独立第三方复现指南

完整命令与锁定环境详见 **[benchmarks/README.md](benchmarks/README.md)** 与 [`benchmarks/SHA256SUMS.txt`](benchmarks/SHA256SUMS.txt)：

```bash
# Level 1（纯 CPU，<5 秒）：一键复算全部 v1.0-v5.0 表格、自动核验胜负、校验无泄漏与 6-mer、Bootstrap 95% CI 与 SHA256
python3 benchmarks/reproduce_tables.py
python3 benchmarks/atlas300k/verify_v50_leakage.py
python3 benchmarks/atlas300k/verify_v40_leakage.py
python3 benchmarks/atlas300k/stats_audit_v40.py
shasum -a 256 -c benchmarks/SHA256SUMS.txt --ignore-missing

# Level 2（单 GPU）：下载已发布 v5.0 纯物理权重（SHA256: 083ef9fb...2fcfd），验证 fp64 SE(3) 等变性、重生成 20,500 PDB 并调用锁定 commit 0408d7c 的官方 AlphaFlow 评测
python3 benchmarks/atlas300k/eval_v50_checkpoint.py \
  --ckpt checkpoints/ckpt_dpsa_v50_omniprot_purephys.pt --verify-only

# Level 3（从原始 ATLAS/mdCATH 数据从零预处理、训练与 7 组因果消融）：
# 见 benchmarks/atlas300k/ 下的 download_and_extract_atlas.py、build_mdcath_joint_dataset.py、
# train_v40_dpsa_atlas_large.py 与 run_v41_causal_ablations.py

# 单元、CLI 文档测试与 PyTorch 物理不变量测试：
python3 -m pytest -v tests/test_dpsa_sdk.py
```

---

## 快速上手（CPU SDK / CLI / Workbench / Simulator Lab）

```bash
pip install -e .
dpsa-sim analyze --topology ring --n-a 6 --n-b 6
dpsa-sim inverse --topology ring --n-a 6 --n-b 6 --target 0.22,0.08,0.18
dpsa-sim codesign --target 0.26,0.09,0.26 --stress-weight 0.35
dpsa-sim serve --port 8080   # 高分子配方工作台 (CPU)
dpsa-sim lab --port 8501     # 四合一交互式仿真对比实验室 (GPU)
```

---

## 局限性与适用边界

1. **粗粒化半群与显式溶剂 MD 的界限**：DPSA 适用于快速预测宏观统计分布、弛豫动力学与构象系综，**不是**亚皮秒显式水溶剂或化学反应动力学模拟的直接替代品。
2. **大振幅铰链构象变化**：高柔性蛋白（`MD pairwise > 8 Å`）是当前 `RMWD` 与 `Transient Contacts` 误差的主要来源，含 MSA 的 `AlphaFlow-MD+T` 在该区域仍保持明显优势。
3. **长时程区间校准**：`100 ns` 预测区间存在欠离散（90% 区间实际覆盖 `58.2%`），源于训练时对 3 重复均值而非单条轨迹计算 CRPS。
4. **耗散动力学边界**：实 Metzler 算子受 Dmitriev–Dynkin 谱锥约束，仅适用于耗散热力学/随机动力学体系。

## 引用与开源协议

采用 [MIT License](LICENSE) 开源；第三方公开数据集与评测工具遵循各自上游许可协议。

# DPSA：面向随机分子动力学的受控对偶传播子半群架构（`v1.0.1`）

[![CI](https://github.com/True-Litianyi/dpsa/actions/workflows/ci.yml/badge.svg)](https://github.com/True-Litianyi/dpsa/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/True-Litianyi/dpsa)](https://github.com/True-Litianyi/dpsa/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**DPSA（`v1.0.1`）** 是一个基于受控连续时间马尔可夫半群的随机分子动力学算子学习框架。给定初始状态分布 $p(0)$ 与物理控制条件 $u$（共价拓扑图、化学不相容参数，或蛋白质结构/序列描述符与温度 $T$），DPSA 通过 $p(\tau) = p(0)\exp(\tau Q_\omega(u))$ 在概率空间中解析演化宏观状态分布，避免长程自回归误差累积与昂贵的蒙特卡洛轨迹集成采样。

本仓库在两类物理体系上提供系统评测：（1）**3D 介观高分子自组装**（`PYGAMD` DPD 轨迹，最高 98,304 珠子、三阶段变温逆向设计及零 GPU 纯 NumPy CPU SDK/工作台）；（2）**全原子蛋白质构象动力学**（`Timewarp` 2AA/4AA 多肽、10 残基 `Chignolin`、`mdCATH-4704` 4,704 个 CATH 结构域、真实湿实验 `Meltome Atlas` 与 `MegaScale` 迁移，以及单次严格 `SE(3)` 等变 3D 骨架解码）。

[English README](README.md) · **[技术报告 PDF (v1.0.1)](paper/DPSA_Technical_Report_v1.0.1.pdf)** · **[Markdown 技术报告 (REPORT.md)](REPORT.md)** · **[完整复现套件 (benchmarks/)](benchmarks/README.md)** · **[高分子配方工作台](https://true-litianyi.github.io/dpsa/workbench/)** · **[交互式 3D 浏览器](https://true-litianyi.github.io/dpsa/playground/)**

---

## 适用边界、文献定位与诚实权衡

为避免混淆不同建模范式的适用范围，以下明确界定 DPSA 的能力边界与实验权衡：

1. **宏观统计量与分布预测 vs. 全原子三维轨迹生成**：DPSA 的核心半群运行在低维粗粒化状态空间（如 `mdCATH-4704` 上的 8 维归一化构象坐标或高分子的 64 维微相状态）上，优势在于毫秒级预测长期统计量、状态占据概率、自由能面与弛豫动力学。它**不能**直接替代任意体系的全原子三维分子动力学模拟；在 3D 笛卡尔坐标生成任务中，DPSA 作为宏观动力学条件先验，与单次 `SE(3)` 等变流解码器配合使用（见第 3 节）。
2. **`mdCATH-4704` 上的精度—分布质量—速度权衡**：在严格等样本对训练预算（`30,000 × 512`、3 个随机种子 `42/123/777`、4,234 训练域与 470 测试域零 PDB4 且零 CATH H-超家族重叠）下，`DPSA-GNM-GMM` 在轨迹平均 `RMSD MAE`（`1.277 ± 0.010 Å`）、终点 `EndRMSD`（`1.502 ± 0.007 Å`）与回转半径 `Rg MAE`（`0.523 ± 0.001 Å`）上优于 32 次蒙特卡洛采样的 `AdaLN-DiT CFM`（`1.314 / 1.556 / 0.550 Å`）和 `EDM Score-SDE`（`1.316 / 1.557 / 0.558 Å`），同时推理速度较 `MC=32` 快约 `71–84×`（`0.93 s` vs. `65.8–78.5 s`；较 `MC=1` 的 `AdaLN-DiT` `1.91 s` 快约 `2×`，但后者单采样 `RMSD MAE` 退化至 `1.981 Å`）。另一方面，在细粒度二维联合分布重建（`2D-JSD`）上，连续生成模型（`AdaLN-DiT MC=32`: `0.0011`；`EDM MC=32`: `0.0015`）仍领先于 `DPSA-ThermoDB-GMM`（`0.0045`，融合 `ESM-2` 为 `0.0039`）和 `DPSA-GNM-GMM`（`0.0059`）。
3. **算子结构一致性 vs. 物理预测准确性**：Metzler 生成矩阵约束与可选的细致平衡分解可保证概率守恒、非负性、Chapman–Kolmogorov 半群恒等式（`~10⁻¹⁴`）及细致平衡残差（`~10⁻¹⁸`）。这些误差仅刻画**模型内部算子的数学自洽性**，不能等同于模型对真实物理轨迹的预测精度，后者必须通过零同源未见蛋白与真实实验基准独立评估。
4. **与既有理论和方法的文献关系**：连续时间马尔可夫链（CTMC）、矩阵指数半群、可逆生成矩阵参数化以及变分迁移算子学习均建立在经典统计物理与马尔可夫状态模型（MSM）理论之上——特别是 McGibbon & Pande（2015, *J. Chem. Phys.*）、Mardt 等（2018, *Nat. Commun.*, VAMPNets）、Wu & Noé（2020, *J. Nonlinear Sci.*）以及 Gneiting & Raftery（2007, *JASA*）。DPSA 的具体方法贡献在于将上述理论整合为跨体系条件化架构：（i）结合谱图物理先验（高分子 Graph-RPA 与蛋白 GNM 拉普拉斯谱）学习不依赖蛋白 ID 的条件生成矩阵 $Q_\omega(u, T)$；（ii）以连续各向异性 `2D-GMM` 解码与解析单纯形 CRPS 缓解离散原型分箱误差；（iii）对耦合空间/残基主方程采用精确 `ETD-1` 指数时间差分积分；（iv）将宏观半群状态作为单次 `SE(3)` 等变 3D 流解码器的条件先验。

---

## 独立复现与可验证材料

仓库已公开完整的数据切分清单、25 份原始实验结果 JSON、16 份训练/预处理/9 范式基线脚本，以及 GitHub Release 托管的 6 份预训练蛋白质权重：

```bash
# 1. 零 GPU 一键验证 4,234 / 470 零同源 CATH 切分（0 PDB4 重叠、0 H-超家族重叠）并从原始 JSON 复算全部主表：
python3 benchmarks/reproduce_tables.py

# 2. 下载 GitHub Release 中的 6 份预训练蛋白质权重（53 MB）并独立验证细致平衡与半群不变性：
curl -LO https://github.com/True-Litianyi/dpsa/releases/download/v1.0.1/dpsa_v101_protein_checkpoints.tar.gz
mkdir -p checkpoints && tar -xzf dpsa_v101_protein_checkpoints.tar.gz -C checkpoints/
python3 benchmarks/mdcath4704/eval_checkpoint.py --ckpt checkpoints/ckpt_DPSA_ThermoDB_GMM_30k_s42.pt

# 3. 运行 SDK 单元测试、README CLI 命令自动化验证及 PyTorch 物理不变量测试：
pytest -v tests/test_dpsa_sdk.py
```

详细数据集链接与完整训练复现命令见 **[benchmarks/README.md](benchmarks/README.md)**。

---

## 核心实验结果汇总（`v1.0.1`）

### 1. `mdCATH-4704` 跨蛋白热解折叠基准（严格等预算 `30k × 512`）

在 470 个零同源未见 CATH 结构域、5 个温度（`320–450 K`，含未见 `379 K`）上评估，全部指标由 `benchmarks/reproduce_tables.py` 直接复算：

| 方法（`30k × 512` 等预算） | RMSD MAE (Å) ↓ | EndRMSD (Å) ↓ | $R_g$ MAE (Å) ↓ | W1 (Å) ↓ | 2D-JSD ↓ | 推理耗时 (s) ↓ | 关键权衡 |
|---|---:|---:|---:|---:|---:|---:|---|
| **DPSA-GNM-GMM**（3 种子） | **1.277 ± 0.010** | **1.502 ± 0.007** | **0.523 ± 0.001** | 1.750 ± 0.005 | 0.0059 ± 0.0004 | 0.93 s | 最低 RMSD/EndRMSD/$R_g$；无细致平衡约束 |
| **DPSA-ESM2-GNM-GMM**（3 种子） | 1.278 ± 0.011 | **1.501 ± 0.021** | **0.518 ± 0.003** | **1.728 ± 0.012** | 0.0058 ± 0.0002 | 0.92 s | 融合 80D GNM + 64D ESM-2 PCA |
| **DPSA-ThermoDB-GMM**（3 种子） | 1.320 ± 0.008 | 1.581 ± 0.010 | 0.533 ± 0.003 | 1.876 ± 0.010 | 0.0045 ± 0.0003 | 0.96 s | 精确细致平衡（`3.2×10⁻¹⁸`），纯实谱 |
| **DPSA-GNM-Opt（无 GMM）**（3 种子） | 1.320 ± 0.014 | 1.529 ± 0.016 | 0.537 ± 0.001 | 1.866 ± 0.013 | 0.0124 ± 0.0002 | 1.13 s | 离散 `m=256` 分箱基线 |
| **AdaLN-DiT CFM (MC=32)**（3 种子） | 1.314 ± 0.018 | 1.556 ± 0.022 | 0.550 ± 0.004 | 1.746 ± 0.015 | **0.0011 ± 0.0001** | 78.51 s | 最佳 2D-JSD；较 DPSA 慢约 84× |
| **AdaLN-DiT CFM (MC=1)**（单种子） | 1.981 | 2.241 | 0.900 | 2.454 | 0.0069 | 1.91 s | 较 DPSA 慢约 2×；单采样误差明显升高 |
| **EDM Score-SDE (MC=32)**（3 种子） | 1.316 ± 0.015 | 1.557 ± 0.011 | 0.558 ± 0.007 | 1.801 ± 0.016 | 0.0015 ± 0.0001 | 78.84 s | 较强 2D-JSD；较 DPSA 慢约 85× |
| **ITO-Style DDPM (MC=32)**（单种子） | 1.349 | 1.566 | 0.564 | 1.714 | 0.0029 | 41.83 s | W1/JSD 较强；较 DPSA 慢约 45× |
| **Autoreg ResTransformer** | 1.412 | 1.698 | 0.540 | 2.121 | 0.0546 | 0.23 s | 确定性滚动较快；分布误差较大 |
| **Bio-JEPA Cross-Domain** | 1.455 | 1.850 | 1.068 | 2.211 | 0.2003 | 0.02 s | 多峰区域出现均值坍塌 |
| **Controlled Deep Koopman** | 1.619 | 1.981 | 0.718 | 2.322 | 0.1601 | 7.87 s | 无约束线性算子长程漂移 |
| **VAMPNet Cross-Domain** | 3.376 | 3.552 | 0.978 | 4.490 | 0.0108 | 1.11 s | 固定全局传播子难以跨蛋白迁移 |
| **Latent Neural ODE** | 3.630 | 6.116 | 0.854 | 6.360 | 0.5275 | 0.15 s | 长程积分发散 |

### 2. 纯序列 `ESM-2` 桥接与真实湿实验迁移（`Meltome Atlas` & `MegaScale`）

- **纯序列 `SeqOnly-ESM2-ThermoDB`**：仅输入氨基酸序列（无晶体结构）在 470 个未见蛋白上达到 `RMSD MAE = 1.823 Å`、`ρ = 0.779`、`2D-JSD = 0.0030` 及精确细致平衡（`3.5×10⁻¹⁸`），且零湿实验微调（`n=0`）自由能读出在 `Meltome Atlas` $T_m$（`ρ = +0.115`）、`MegaScale` $\Delta G_{\text{ML}}$（`ρ = +0.128`）与 $\Delta\Delta G_{\text{ML}}$（汇总 `ρ = +0.143`，51 个未见野生型逐蛋白均值 `+0.190`）上呈正向弱相关。
- **有监督湿实验缩放与边界（含 `v1.0.1` 局部位点消融）**：在 `Meltome Atlas` 极少样本区（`n=50/150`），`DPSA-Thermo + ESM-2` 略优于纯 `ESM-2` 且方差更低（`n=50`: `0.422 ± 0.009` vs. `0.414 ± 0.033`），全量趋于一致（`5.53` vs. `5.47 °C`）。在蛋白不重叠的 `MegaScale` 绝对 $\Delta G_{\text{ML}}$ 上，紧凑 `DPSA-Thermo` 有效抑制高维过拟合（`MAE = 1.168` vs. `1.269 kcal/mol`）。在 `MegaScale` 单点突变 $\Delta\Delta G_{\text{ML}}$ 上，`v1.0.1` 局部位点 `ESM-2` 掩码边际对数似然比（`LLR`）零样本达 `pooled ρ = 0.4552`（`per-WT 0.4288`），融合 `DPSA-Thermo` 提升至 **`0.4616`（`per-WT 0.4354`）**；但在 `n=6,000` 有监督微调下，局部位点 `ESM-2 + LLR` 达 `ρ = 0.660`（`MAE = 0.525 kcal/mol`），而叠加全局 MD 特征无额外增益（`0.648`），表明单点突变效应主要由位点局部进化上下文主导。

### 3. 残基级 `Graph-DPSA-v3` 与 `SE(3)` 等变跨蛋白 3D 骨架生成

- **`Graph-DPSA-v3`（`282k` 参数，精确 `ETD-1`）**：在 36 个未见全长 CATH 蛋白（180 组温度条件）上蛋白内解折叠热点排序达 `ρ = 0.584`（高于静态晶体 GNM `0.499` 与 15 跳自回归 `ResFlow MC=16` `0.534`，较后者快 `7.6×`）。
- **`DPSA-SE(3)-CrossProt-3D v1 / v2`（36 个未见全长蛋白，720 个 `.pdb`）**：`v2`（`dim=192, depth=6` + 成对距离矩阵损失 + 65 步 GPU 骨架投影，`ckpt_se3_crossprot_v2.pt` 已随 Release 公开）实测 `fp64` 严格 `SE(3)` 等变误差 `2.33×10⁻¹⁵`（平移）/ `4.33×10⁻¹⁵`（旋转），在全部 720 个未见蛋白 `.pdb` 上相比 15 跳自回归 `SE(3)-Flow`（`3D-RMSD 4.095 Å`, `Rg 1.843 Å`, `Hotspot ρ 0.341`, `Bond 0.0577 Å`, `12.45 s`）全面改善至 **`3D-RMSD 3.171 Å`（投影前 `3.117 Å`）、`Rg 1.202 Å`、`Hotspot ρ 0.463`、`Bond MAE 0.0456 Å`、`0.0000%` $C_\alpha$ 碰撞**，耗时 `1.51 s`（快 `8.2×`）。

### 4. Chignolin 折叠与 92 重原子投影 + 3D 高分子自组装

- **Chignolin**：3 种子等预算下 `DPSA_m64`（`9.3 ms`）取得 `TICA-JSD = 0.0409 ± 0.0035`、`ΔG MAE = 1.94 kJ/mol`；搭配 92 重原子内坐标立体化学投影（`SC-Proj`）在 `2.93 s` 内生成 7,920 个全原子 `.pdb`，97 根共价键 MAE `0.0166 Å`、134 组键角 `0.0151 Å`、`100.0%` L-手性、`0.0003%` 碰撞。
- **高分子自组装（`dpsa-engine v1.0.1`）**：精确 `ETD-1` 积分在 `dt = 5.0` 下仍保持 `2.38×10⁻⁷` 质量守恒；独立拟合的 `CalibratedStressHead` 将 11 组未见 OOD 链拉伸应力 MAE 由 `0.0326` 降至 `0.0112`（`ρ: 0.204 → 0.958`），并在 5 个真实 `PYGAMD` 协同设计候选上将 MAE 降至 `0.0091`（`ρ: -0.200 → +0.900`）。

---

## CPU Python SDK 与 CLI 快速上手

```bash
pip install -e .
dpsa-sim analyze --topology ring --n-a 6 --n-b 6
dpsa-sim inverse --topology ring --n-a 6 --n-b 6 --target 0.22,0.08,0.18
dpsa-sim codesign --target 0.26,0.09,0.26 --stress-weight 0.35
dpsa-sim serve --port 8080
```

完整数学推导、实验表格与局限讨论请参阅 **[REPORT.md](REPORT.md)** 与 **[paper/DPSA_Technical_Report_v1.0.1.pdf](paper/DPSA_Technical_Report_v1.0.1.pdf)**。

# DPSA：面向随机分子动力学的受控对偶传播子半群架构（`v2.0.0`）

[![CI](https://github.com/True-Litianyi/dpsa/actions/workflows/ci.yml/badge.svg)](https://github.com/True-Litianyi/dpsa/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/True-Litianyi/dpsa)](https://github.com/True-Litianyi/dpsa/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**DPSA（`v2.0.0`）** 是一个基于受控连续时间马尔可夫半群的随机分子动力学算子学习框架。给定初始状态分布 $p(0)$ 与物理控制条件 $u$（共价拓扑图、化学不相容参数，或蛋白质结构/序列描述符与温度 $T$），DPSA 通过 $p(\tau) = p(0)\exp(\tau Q_\omega(u))$ 在概率空间中解析演化宏观状态分布，避免长程自回归误差累积与昂贵的蒙特卡洛轨迹集成采样。

本仓库在两类物理体系上提供系统评测：（1）**3D 介观高分子自组装**（`PYGAMD` DPD 轨迹，最高 98,304 珠子、三阶段变温逆向设计及零 GPU 纯 NumPy CPU SDK/工作台）；（2）**全原子蛋白质构象动力学**（`Timewarp` 2AA/4AA 多肽、10 残基 `Chignolin`、`mdCATH-4704` 4,704 个 CATH 结构域、真实湿实验 `Meltome Atlas` 与 `MegaScale` 迁移、单次严格 $\mathrm{SE}(3)\times\mathbb{T}^4$ **跨蛋白全重原子侧链 3D `.pdb`** 解码，以及纯序列残基级 `SeqGraph-DPSA-v4`）。

[English README](README.md) · **[技术报告 PDF (v2.0.0)](paper/DPSA_Technical_Report_v2.0.0.pdf)** · **[Markdown 技术报告 (REPORT.md)](REPORT.md)** · **[完整复现套件 (benchmarks/)](benchmarks/README.md)** · **[高分子配方工作台](https://true-litianyi.github.io/dpsa/workbench/)** · **[交互式 3D 浏览器](https://true-litianyi.github.io/dpsa/playground/)**

---

## `v2.0.0` 三大核心科学突破

在 `v1.0.1` 完整复现版本的基础上，**`DPSA v2.0.0`** 正面攻克了此前独立同行评审指出的三块核心短板：

1. **前沿 1 — `mdCATH-4704` `2D-JSD` 分布闭环（`SqrtSimplexFlow2D`）**：用严格马尔可夫的 **Hellinger 球面二维 OT-Flow 读出**（仅以 $\sqrt{p(\tau)}\in\mathbb{S}^{m-1}_+$ 与香农熵 $H(p)$ 为条件，**零** $u / T / \tau$ 捷径；生成矩阵 $Q_\omega$ 严格仅以 $\Delta t \le 20\text{ ns}$ 训练，静态读出在训练集 $t\in[100..300]\text{ ns}$ 帧上对齐）替代线性 2D-GMM，将 3 种子 `2D-JSD` 较 `v0.8.1` 降低 **`8.3×`**（`0.0124 → 0.00149 ± 0.00008` [`ThermoDB`] / `0.00151 ± 0.00009` [`ESM2-GNM`]），持平并略优于 3 种子 `EDM Score-SDE (MC=32: 0.00150)`，并将 1D Wasserstein-1 压低至 **`1.648 ± 0.010 Å`**（优于 `AdaLN-DiT 1.746 Å`、`EDM 1.801 Å` 与 `ITO 1.714 Å`），端到端推理仅 **`1.44–1.47 s`**（较 15 跳 `MC=32` 快 **`45–54×`**），同时在 `ThermoDB` 上完整保持 **`2.3×10⁻¹⁸`** 精确细致平衡。
2. **前沿 2 — 跨蛋白全重原子侧链 3D `.pdb` 生成（`DPSA-SE3-AllAtom-CrossProt`）**：通过精确微分几何刚体链前向运动学 $\mathrm{SE}(3)\times\mathbb{T}^4\to\text{atom14}$（`AllAtomKinematics`，覆盖全部 20 种标准氨基酸的最多 14 个重原子，`fp64` 全原子等变误差 `1.44×10⁻¹⁵–1.42×10⁻¹⁴`），将单次跨蛋白 3D 生成从 4 骨架原子扩展至完整全重原子侧链。在 **36 个零同源未见完整 CATH 蛋白（`720` 份全重原子 `.pdb`）**上，单次 16-NFE `DPSA-SE3-AllAtom` 全面击败等参数 15 跳自回归 `SE(3)-AllAtom (240 NFE)`：全原子 3D RMSD MAE **`3.042 Å` (Raw) / `3.181 Å` (+Proj)** vs. `4.767 Å`（**`-33.3%`**），全原子 $R_g$ MAE **`1.140 Å`** vs. `2.430 Å`（**`-53.1%`**），3D 排序 $\rho$ **`0.835`** vs. `0.465`，全原子键长 MAE **`0.0792 Å`** vs. `0.0857 Å`，`<1.8 Å` 非键碰撞率 **`0.0187%`** vs. `0.0438%`（洁净 `2.3×`），**`100.00%` L-手性**，耗时 **`2.96 s`（Raw `1.42 s`）** vs. `22.30 s`（**提速 `7.5×` / Raw `15.7×`**），且侧链 $\chi_1/\chi_2$ 旋转异构体 JSD 与自回归基本持平（`0.0150/0.0033` Raw、`0.0206/0.0045` +Proj vs. `0.0143/0.0027`）。
3. **前沿 3 — 纯序列残基级 `SeqGraph-DPSA-v4` 与湿实验 `MegaScale ΔΔG` 局部位点融合**：彻底突破 `v1.0.1` 全蛋白池化无法分辨单点突变的瓶颈——直接从冻结 `ESM-2 (150M)` 逐残基表征推断注意力耦合接触图与逐残基细致平衡半群（**零晶体结构输入**，`953k` 参数，36 个未见蛋白汇总残基 $\rho = 0.670$，蛋白内热点 $\rho = 0.417$ [`379 K = 0.433`]，逐残基 `DB = 6.4×10⁻⁹`，`232 ms`）。将其在突变位点 $k$ 及注意力邻域上的局部位点 MD 动力学微扰与 `Local ESM-2 + LLR` 融合，在严格蛋白互斥的 **51 个未见野生型湿实验 `MegaScale ΔΔG`** 上，跨 `n = 0, 200, 1000, 6000` **全部 `11/11` 项指标一致取得正向增益**（`n=6,000`：`MAE 0.521 → 0.518 kcal/mol`，汇总 $\rho$ `0.6701 → 0.6742`，逐 WT $\rho$ `0.6686 → 0.6708`）。

---

## 适用边界、文献定位与诚实权衡

1. **宏观统计量与分布预测 vs. 全原子显式溶剂模拟**：DPSA 核心半群用于毫秒级演化粗粒化统计分布、自由能面与弛豫动力学；在 3D 笛卡尔全原子生成中，DPSA 作为宏观/逐残基动力学条件先验驱动单次 $\mathrm{SE}(3)\times\mathbb{T}^4$ 流解码器，但**不能**替代含亚皮秒溶剂/配体化学反应的全原子显式溶剂 MD 模拟。
2. **`mdCATH-4704` 上的残余权衡**：`v2.0` 的 `DPSA-ThermoDB + SqrtFlow`（`2D-JSD = 0.00149`, `1.47 s`）与 `DPSA-ESM2-GNM + SqrtFlow`（`0.00151`, `1.44 s`）已持平并略优于 `EDM MC=32 (0.00150, 78.8 s)` 且在 $W_1$ 上超越全部 9 类范式，同时保持 `~45–54×` 推理加速；但 15 跳 `AdaLN-DiT MC=32`（`0.0011`, `65.8–78.5 s`）在原始 2D 直方图 JSD 上仍保持 `0.0004` 的微弱优势。若需零采样方差的绝对确定性毫秒推理，仍可直接选用纯解析 `Continuous2DGMMHead`（`0.93 s`）。
3. **算子结构一致性 vs. 物理预测精度**：Metzler 生成矩阵、Chapman–Kolmogorov 半群残差（`~10⁻¹⁴`）与细致平衡残差（`~10⁻¹⁸`）仅刻画**模型内部算子的数学自洽性**，不代表物理误差为零；物理精度必须通过零同源未见蛋白与真实湿实验基准独立检验。
4. **文献定位**：连续时间马尔可夫链、可逆生成矩阵参数化与变分迁移算子建立在 McGibbon & Pande（2015）、Mardt 等（2018, VAMPNets）、Wu & Noé（2020）与 Gneiting & Raftery（2007）等经典理论之上；DPSA 的贡献在于将其组装为不依赖体系 ID 的跨蛋白/跨拓扑条件化架构（谱图物理先验 + Hellinger 球面流/连续 GMM + 精确 `ETD-1` + 单次 $\mathrm{SE}(3)\times\mathbb{T}^4$ 全原子解码）。

---

## 独立复现与可验证材料

仓库已公开完整的数据切分清单、29 份原始实验 JSON、20 份脱敏训练/预处理/9 范式基线脚本，以及 GitHub Release 托管的 7 份预训练蛋白质权重：

```bash
# 1. 零 GPU 一键验证 4,234 / 470 零同源 CATH 切分与全部 v1.0 + v2.0 主表（含严格数值断言）：
python3 benchmarks/reproduce_tables.py

# 2. 下载 GitHub Release 中的 7 份 v2.0.0 预训练蛋白质权重（62 MB）并验证物理不变量：
curl -LO https://github.com/True-Litianyi/dpsa/releases/download/v2.0.0/dpsa_v200_protein_checkpoints.tar.gz
mkdir -p checkpoints && tar -xzf dpsa_v200_protein_checkpoints.tar.gz -C checkpoints/
python3 benchmarks/mdcath4704/eval_checkpoint.py --ckpt checkpoints/ckpt_DPSA_ThermoDB_SqrtFlow_s42.pt

# 3. 运行 SDK 单测、CLI 文档自动测试及 v1.0/v2.0 PyTorch 物理不变量测试：
pytest -v tests/test_dpsa_sdk.py
```

---

## 核心实验结果汇总（`v2.0.0`）

### 1. 前沿 1：`mdCATH-4704` 跨蛋白热解折叠（严格等预算 `30k × 512`，3 种子）

| 方法（`30k × 512` 等预算） | RMSD MAE (Å) ↓ | EndRMSD (Å) ↓ | $R_g$ MAE (Å) ↓ | W1 (Å) ↓ | 2D-JSD ↓ | 推理耗时 (s) ↓ | 关键特性 |
|---|---:|---:|---:|---:|---:|---:|---|
| **DPSA-ESM2-GNM + SqrtFlow (`v2.0`, 3s)** | 1.279 ± 0.011 | **1.496 ± 0.018** | **0.519 ± 0.003** | **1.648 ± 0.010** | 0.00151 ± 0.00009 | 1.44 s | 最佳 $W_1$/EndRMSD/$R_g$，较 DiT 快 `~46–54×` |
| **DPSA-GNM + SqrtFlow (`v2.0`, 3s)** | **1.277 ± 0.010** | 1.498 ± 0.006 | 0.523 ± 0.001 | 1.680 ± 0.007 | 0.00163 ± 0.00006 | 1.47 s | 最佳纯晶体 RMSD；$W_1$ 领先 DiT/EDM/ITO |
| **DPSA-ThermoDB + SqrtFlow (`v2.0`, 3s)** | 1.320 ± 0.008 | 1.520 ± 0.007 | 0.533 ± 0.003 | 1.711 ± 0.007 | 0.00149 ± 0.00008 | 1.47 s | 精确细致平衡（`2.3×10⁻¹⁸`），JSD 与 $W_1$ 双胜 EDM |
| **DPSA-GNM-GMM (`v1.0`, 3s, 解析)** | **1.277 ± 0.010** | 1.502 ± 0.007 | 0.523 ± 0.001 | 1.750 ± 0.005 | 0.0059 ± 0.0004 | **0.93 s** | 零采样 $O(1)$ 解析 GMM 读出 |
| **AdaLN-DiT CFM (MC=32, 3s)** | 1.314 ± 0.018 | 1.556 ± 0.022 | 0.550 ± 0.004 | 1.746 ± 0.015 | **0.0011 ± 0.0001** | 78.51 s | 最佳原始 2D-JSD；较 `v2.0` 慢约 `53×` |
| **AdaLN-DiT CFM (MC=1, 1s)** | 1.981 | 2.241 | 0.900 | 2.454 | 0.0069 | 1.91 s | 慢于 `v2.0` 且单采样误差大幅升高 |
| **EDM Score-SDE (MC=32, 3s)** | 1.316 ± 0.015 | 1.557 ± 0.011 | 0.558 ± 0.007 | 1.801 ± 0.016 | 0.0015 ± 0.0001 | 78.84 s | 被 `ThermoDB v2.0` 全面追平/超越（快 `54×`） |
| **ITO-Style DDPM (MC=32, 1s)** | 1.349 | 1.566 | 0.564 | 1.714 | 0.0029 | 41.83 s | 被三组 DPSA `v2.0` 全面超越 |

### 2. 前沿 2：跨蛋白全重原子 $\mathrm{SE}(3)\times\mathbb{T}^4$ 3D `.pdb` 生成（36 未见蛋白，720 `.pdb`）

真实导出多温全重原子示例：[examples/dpsa_se3_allatom_unseen_1dkyB02_multitemp.pdb](examples/dpsa_se3_allatom_unseen_1dkyB02_multitemp.pdb)（未见蛋白 `1dkyB02`，68 AA，527 个重原子）。

| 全重原子 3D 生成器（36 未见蛋白，720 PDB） | NFE | 全原子 RMSD ↓ | $C_\alpha$ RMSD ↓ | 全原子 $R_g$ ↓ | 3D $\rho$ ↑ | 热点 $\rho$ ↑ | $\chi_1 / \chi_2$ JSD ↓ | 键长 MAE ↓ | L-手性 ↑ | 碰撞 `<1.8Å` ↓ | 耗时 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Autoreg SE(3)-AllAtom (15-hop)** | 240 | 4.767 Å | 4.733 Å | 2.430 Å | 0.465 | 0.341 | **0.0143 / 0.0027** | 0.0857 Å | **100.00%** | 0.0438% | 22.30 s |
| **DPSA-SE3-AllAtom Raw (`v2.0`, 0-hop)** | **16** | **3.042 Å** | **3.013 Å** | 1.154 Å | 0.833 | **0.469** | 0.0150 / 0.0033 | 0.2277 Å | **100.00%** | 0.1032% | **1.42 s (`15.7×`)** |
| **DPSA-SE3-AllAtom + Proj (`v2.0`, 0-hop)** | **16** | 3.181 Å | 3.205 Å | **1.140 Å** | **0.835** | 0.422 | 0.0206 / 0.0045 | **0.0792 Å** | **100.00%** | **0.0187%** | **2.96 s (`7.5×`)** |

### 3. 前沿 3：纯序列 `SeqGraph-DPSA-v4` 与湿实验 `MegaScale ΔΔG`（51 未见 WT）

| `MegaScale ΔΔG` 训练规模（51 严格蛋白互斥未见 WT） | 纯 `Local ESM-2 + LLR` (`MAE` / `Pooled ρ` / `Per-WT ρ`) | `Local ESM-2 + LLR` + **位点 `SeqGraph-DPSA-v4`** | 相对增益（`11/11` 全部为正） |
|---|---|---|---|
| **零样本 (`n = 0`)** | `—` / `0.4555` / `0.4303` | `—` / **`0.4566`** / **`0.4328`** | `+0.0012` / `+0.0025` |
| **少样本 (`n = 200`, 3 种子)** | `0.600` / `0.5747` / `0.5747` | **`0.595`** / **`0.5777`** / **`0.5758`** | `−0.005` / `+0.0031` / `+0.0011` |
| **中规模 (`n = 1,000`, 3 种子)** | `0.535` / `0.6476` / `0.6392` | **`0.532`** / **`0.6498`** / **`0.6410`** | `−0.003` / `+0.0022` / `+0.0017` |
| **全量 (`n = 6,000`, 3 种子)** | `0.521` / `0.6701` / `0.6686` | **`0.518`** / **`0.6742`** / **`0.6708`** | `−0.003` / `+0.0041` / `+0.0022` |

### 4. Chignolin 折叠与 92 重原子投影 + 3D 高分子自组装

- **Chignolin**：3 种子等预算下 `DPSA_m64`（`9.3 ms`）取得 `TICA-JSD = 0.0409 ± 0.0035`、`ΔG MAE = 1.94 kJ/mol`；搭配 92 重原子内坐标立体化学投影（`SC-Proj`）在 `2.93 s` 内生成 7,920 个全原子 `.pdb`，97 根共价键 MAE `0.0166 Å`、134 组键角 `0.0151 Å`、`100.0%` L-手性、`0.0003%` 碰撞。
- **高分子自组装（`dpsa-engine v2.0.0`）**：精确 `ETD-1` 积分在 `dt = 5.0` 下仍保持 `2.38×10⁻⁷` 质量守恒；独立拟合的 `CalibratedStressHead` 将 11 组未见 OOD 链拉伸应力 MAE 由 `0.0326` 降至 `0.0112`（`ρ: 0.204 → 0.958`），并在 5 个真实 `PYGAMD` 协同设计候选上将 MAE 降至 `0.0091`（`ρ: -0.200 → +0.900`）。

---

## CPU Python SDK 与 CLI 快速上手

```bash
pip install -e .
dpsa-sim analyze --topology ring --n-a 6 --n-b 6
dpsa-sim inverse --topology ring --n-a 6 --n-b 6 --target 0.22,0.08,0.18
dpsa-sim codesign --target 0.26,0.09,0.26 --stress-weight 0.35
dpsa-sim serve --port 8080
```

完整数学推导、实验表格与局限讨论请参阅 **[REPORT.md](REPORT.md)** 与 **[paper/DPSA_Technical_Report_v2.0.0.pdf](paper/DPSA_Technical_Report_v2.0.0.pdf)**。

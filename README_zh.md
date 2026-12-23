# DPSA：面向随机动力学的受控马尔可夫半群算子

**一种无坍塌、可微、可代数复合的概率算子原语——面向 AI 分子/材料虚拟实验室、随机物理仿真加速，并作为混合世界模型（Hybrid World Model）的毫秒级概率推演底座。**

> *面对「50% 横条纹 `===` vs 50% 竖条纹 `|||`」的自发对称破缺分叉：**JEPA** 强行猜均值糊成一团灰，**Diffusion** 必须反复掷骰子慢速采样，而 **DPSA** 在 **1 毫秒**内直接把整张概率账本演成「50% 横 + 50% 竖」。*

[English README](README.md) · **[在线交互论文与 WebGL2 3D 实验室](https://true-litianyi.github.io/dpsa/playground/)** *(单文件离线可跑：含「50/50 条纹分叉」三方对比动画 + WebGL2 3D 剖切 + H100 多拓扑 Scaling 实测)*

<p align="center">
  <img src="assets/h100_ood_trajectories_and_odt.png" width="96%" alt="H100 DPSA-Polymer-v1 vs Armored GNN-3D-JEPA 在 98,304 珠子 8x 体积与未见 4 臂星形上的对比" />
</p>

---

## 30 秒看懂本质区别：JEPA vs Diffusion vs LLM vs DPSA

一团均匀混溶的聚合物降温后，50% 概率长出横条纹（`===`），50% 概率长出竖条纹（`|||`）。四大范式的核心差异一目了然：

| 范式 | 单步表示 | 多步演化方式 | 面对 50/50 对称分叉 | 在混合世界模型中的最佳定位 |
| :--- | :--- | :--- | :--- | :--- |
| **JEPA** | 连续向量（无概率单纯形） | 确定性单点回归 | 平均成均匀灰浆（**均值坍塌**） | 感知编码、短程确定性刚体运动 |
| **Diffusion / Flow** | 连续坐标/隐场 | 迭代去噪随机抽样 | 清晰画一条，但算期望需慢速抽样 50–100 次 | 按需渲染高清视频帧 / 原子快照 |
| **LLM (Next-Token)** | 离散词表单纯形 $\Delta^{V-1}$ | 逐词单路径抽样（不可微） | 单步不坍塌，但多步仍需逐词采样 | 人类语言、代码、符号推理与规划 |
| **`DPSA`（本项目）** | **连续可微概率单纯形 $\Delta^{m-1}$** | **解析半群演化 $p(0)e^{tQ}$** | **1 ms 账本同时记「50% 横 + 50% 竖」** | **随机物理、AI 材料虚拟实验室、逆向设计** |

---

## 核心公理与 v0.2.0 无矩阵双部通道算子

$$\frac{p_\tau(y \mid x, u)}{p_{\text{ref}}(y)} \;=\; \phi_\theta(x)^\top \, \exp\!\big(\tau \, \mathbf{Q}_\omega(u)\big) \, \psi_\eta(y)$$

1. **零防坍塌补丁**：精确 Binary NCE 密度比损失让常值坍塌解对应**最大损失**而非 0——**零 EMA、零 Stop-Gradient、零 SIGReg**。
2. **严格守恒永不爆炸**：Metzler 生成元 $\mathbf{Q}_\omega(u)$ 保证 $e^{\tau \mathbf{Q}}$ 永远行随机、特征值满足 $\text{Re}(\lambda)\le 0$。
3. **任意多阶段协议乐高拼接 + 零训练对偶读出**：仅在单段恒温数据上训练，测试时连乘 $\prod_k e^{\tau_k \mathbf{Q}(u_k)}$ 零样本预测全新升降温组合，且对任意事后新物理量 $f(y)$ 只需一次点积 $\mathbf{w}_f=\mathbb{E}_{p_{\text{ref}}}[f(y)\psi(y)]$ 零探针训练读出。
4. **v0.2.0 新突破 — Pure Geometry Separation + 无矩阵 $O(G^3 m r)$ 双部通道 Metzler 算子**：
   - **纯几何分离原则**：编码器 $\phi,\psi$ 仅输入纯 3D 局域物理场（绝不混入静态配方标签，避免 NCE 割裂孤岛，未见配方误差骤降 **4.5–4.9×**），任意分子图拓扑与 $3\times 3$ 相互作用矩阵经 3 层 GNN 专门注入生成元 $\mathbf{Q}$；
   - **无死区 $O(G^3 m r)$ 双部通道分解** $Q_{\text{off}}(i\to j) = g_i B_{ij} + \sum_{k=1}^r \lambda_{ik} W_{kj}$（$W_k=\text{softmax}(V_k)$）：不物化逐格 $m\times m$ 矩阵，H100 提速 **4.6×**，在 **98,304 珠子（`L=32`）** 上 80 子步演进概率守恒漂移仅 **`2.15 × 10⁻⁶`**！

---

## H100 Stage 3 Full（`DPSA-Polymer-v1`）跨 9 种拓扑 & 98,304 珠子 8× 体积实测

基于最新版 `PYGAMD v1.5.1` 生成 **3,024 条真实 3D MD 轨迹**（6 大无环训练拓扑族：`AB`、`ABA`、`ABC`、3 臂星形、梳状、`AB+溶剂`，全部仅在 `L=16` 恒定参数下训练），在 H100 上完成 3 轴 Scaling 实验，并与参数对齐、共享同分子图 GNN 的防坍塌确定性基线 **`Armored GNN-3D-JEPA`**（`2.00M` 参数，LayerNorm + EMA + VICReg `eff_rank=24.6/64` + 4 步滚动 + 监督 MLP 探针）对照：

<p align="center">
  <img src="assets/h100_3axis_scaling_laws.png" width="96%" alt="H100 3 轴 Scaling Law 总览图" />
</p>

| 零样本 OOD 基准（训练从未见过） | **`DPSA m=192` (`4.73M`, 0-tr 对偶)** | **`DPSA m=64` (`0.70M`, 0-tr 对偶)** | `Armored GNN-3D-JEPA` (`2.00M`, MLP) | DPSA 优势 |
| :--- | :---: | :---: | :---: | :---: |
| **`L=32` 98,304 珠子（8× 体积）NormSeg** | **`0.0179`** *(511 ms)* | **`0.0255`** *(120 ms，**比 MD 快 451×**)* | `0.1587` | **8.9×** |
| **`L=32` 98,304 珠子 真实共价键长 $\langle r^2\rangle$** | **`0.0106`** | `0.0311` | `0.0600` *(一路发散)* | **5.7×** |
| **未见 4 臂星形 `Star4` (`L=16` / `L=24` 41.5k)** | **`0.0254` / `0.0298`** | `0.0482` / `0.0527` | `0.1054` / `0.1007` | **3.4–4.2×** |
| **未见 3 组分 `ABC N=13` (`L=16`, Seg / Bond)** | **`0.0268` / `0.0087`** | `0.0284` / `0.0457` | `0.2103` / `0.0867` | **7.8× / 10×** |
| **零样本 3 组分 `ABC` (`L=24`, 41.5k)** | `0.0517` | **`0.0355`** | `0.1663` | **3.2–4.7×** |
| **未见均聚物共混 `A5B5 + B5` (`L=16`)** | `0.0397` | **`0.0185`** | `0.2085` | **5.3–11.3×** |
| **6 套无环 OOD 平均（NormSeg / 键长）** | **`0.0319` / `0.0320`** | `0.0348` / `0.0351` | `0.1583` / `0.0746` | **5.0× / 2.3×** |

---

## 诚实说明适用边界与消融诊断
* **绝对主场**：强耗散、热扩散、相变、分子/材料虚拟实验室与可微逆向设计（非无摩擦高频振荡或毫米精度刚体抓取）。
* **未见闭环拓扑 `Cyclic Ring` 消融诊断**：全部 3,000 条训练拓扑均为无环树，节点列 `has_cycle` 训练全程为 0、推理时带入未训练随机权重（`m=192` 原误差 `0.2619`）；零重训仅将该死列置零后误差立降至 **`0.1597`**、融化段恢复正常（`0.052` vs 真值 `0.026`），剩余偏差为无环树向闭环构象熵减外推的真实物理边界（`v0.3.0` 将以连续**图拉普拉斯 Rouse 谱特征**解决）。
* **基线范围诚实声明**：`Armored GNN-3D-JEPA` 是严格同领域、同 GNN、同参数且防坍塌的确定性 3D-JEPA 对照（4 步滚动训练），并非 1B 视频预训练 V-JEPA 2 或 3D 生成式流匹配；`v0.3.0` 将补齐长视界 3D-FNO-JEPA 与 3D Latent Flow Matching 的精度–耗时帕累托对比。

---

## 一键上手体验

```bash
# 1. 最快体验：直接浏览器打开单文件离线交互论文与 WebGL2 沙盒
open playground/index.html

# 2. 复现 2D 分叉 + 33 倍玻尔兹曼外推 + 逆向设计（~1 分钟）
pip install -r requirements.txt
python examples/01_quickstart_2d.py

# 3. 复现 8 格子零样本外推至 32 格子（43 亿态，~2 分钟）
python examples/02_manybody_4billion.py

# 4. Stage 3 多拓扑高分子 Scaling（DPSA-Polymer-v1）
python examples/04_stage3_multi_topology/train_scaling.py --data_dir ./data_stage3_full --m 192
```

---

## 引用方式（Citation）

```bibtex
@software{li2026dpsa,
  author  = {Li, Tianyi},
  title   = {{DPSA}: Learning Controlled Markov Semigroups for Stochastic Dynamics},
  year    = {2026},
  version = {0.2.0},
  url     = {https://github.com/True-Litianyi/dpsa}
}
```

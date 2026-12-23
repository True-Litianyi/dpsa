# DPSA：面向随机动力学的受控马尔可夫半群算子

**一种无需防坍塌正则、可代数复合的随机物理演化原语——面向分子动力学仿真加速、逆向实验设计，并为物理世界模型提供严格的算子底座。**

[English README](README.md) · **[在线交互论文与 WebGL2 3D 实验室](https://true-litianyi.github.io/dpsa/playground/)**（也可以直接双击本地 `playground/index.html` 离线运行）

<p align="center">
  <img src="assets/hero_2d_bifurcation.gif" width="48%" alt="2D 分叉概率云动态对比" />
  <img src="assets/hero_3d_dpd_cycle.gif" width="49%" alt="真实 3D 4.15 万珠高分子三阶段热循环" />
</p>

---

## 核心思想：从「单点预测」转向「受控概率传播子」

现有用于物理仿真与世界模型的动力学学习方法主要分为两条路线：
1. **生成式模型（Diffusion / Flow Matching）**：在微观坐标或像素空间反复去噪采样，能表示多峰分布，但在热噪声上消耗大量算力，多阶段采样速度慢。
2. **潜空间点预测（JEPA 家族）**：把状态压缩到潜空间预测下一步向量。由于“全输出常数”误差为 0，必须依赖防坍塌正则（EMA、Stop-Gradient、VICReg/SIGReg），且在对称分叉与自发对称破缺下容易塌向平均态。

**DPSA 直接参数化受控连续时间马尔可夫传播子的密度比**：

$$\frac{p_\tau(y \mid x, u)}{p_{\text{ref}}(y)} \;=\; \phi_\theta(x)^\top \, \exp\!\big(\tau \, \mathbf{Q}_\omega(u)\big) \, \psi_\eta(y)$$

像“经典概率版的量子叠加态”一样，让系统同时背着所有可能状态的概率权重演化，由此白嫖出 **4 个硬核数学红利**：
1. **彻底消灭坍塌**：用精确 Binary NCE 密度比损失训练——全输出常数直接考最差，**零 EMA、零 Stop-Gradient、零 SIGReg**。
2. **数学保底永不爆炸**：$\exp(\tau \mathbf{Q}(u))$ 严格非负、行和为 1，外推 **33 倍时间长度**稳稳停在精确玻尔兹曼热力学平衡态（去掉 Q-矩阵约束的无约束模型直接爆炸到 `217.0`）。
3. **像拼乐高一样做全新多阶段实验**：只在恒定参数轨迹上训练，测试时把任意多阶段协议的矩阵指数连乘 $\prod_k e^{\tau_k \mathbf{Q}(u_k)}$，零样本预测全新升降温组合，且能**2 秒反向传播搜出最优实验方案**。
4. **零训练读出任意新物理量 + 多体零样本放大**：推广为**局部偷看邻居的耦合单纯形主方程**（$O(Km^2)$ 线性复杂度），只在小系统训练即可直接零样本泛化到 **$K=32$（43 亿宏观态）** 与 **$L=24$（41,470 颗珠子的真实 3D 分子动力学）**，推演 2 万步 3D MD 仅需 **35 毫秒**（比 GPU 版 PYGAMD 快 ~600 倍）。

---

## 真实 3D 分子动力学（`PYGAMD v1.5.1`）实测总览

只在 $L=16$（1.23 万珠）恒定 $\alpha_{AB}$ 上训练 4,000 步 → 在**严格同参数量（~80 万）+ 同训练步数（4,000 步）**下，正面硬刚**满配防爆版 `3D-JEPA+LayerNorm+4步滚动损失+有监督MLP探针`**（完全不炸 `NaN`，且满秩 `33/56`）：
- **相分离 `<φ²>`**：DPSA 零探针 MAE **`0.0125–0.0253`** vs 满配 3D-JEPA **`0.1602–0.2976`**（**领先 10～22 倍**！根源在于 3D 自发对称破缺下，潜空间点预测 MSE 最优解必然塌向均匀熔体均值）；
- **真实共价键伸长 `<r²>`**：DPSA 零探针 MAE **`0.0041–0.0092`** vs 满配 3D-JEPA **`0.0073–0.0194`**（6 组测试全部领先 **1.7～2.5 倍**）；
- **2D 同参数（~60 万）对比生成式流匹配 `Cond-FlowMatch`**：DPSA 误差低 **2.2 倍**（`0.0152` vs `0.0338`），`33×` 外推速度快 **115 倍**（`1.0 ms` vs `115.2 ms`）：

<p align="center">
  <img src="assets/dpsa_3d_dpd_results.png" width="96%" alt="3D DPD 实测曲线总览" />
</p>

---

## 诚实说明适用边界
* **绝对主场**：强耗散、热扩散、相变、自组装、退火、化学动力学与随机控制（MD、DPD、软物质、材料与随机控制）。
* **已知短板**：
  1. 受限于有限维经典 Q-矩阵的 Dmitriev–Dynkin 特征值锥定理，不适合无摩擦、高 Q 值的纯相干机械/波动振荡；
  2. 对单格子内热涨落远大于宏观信号的微小微观量（如仅含 ~21 根键的小格子内键长 $\langle r_b^2\rangle$，单格热噪声 $\sigma=0.134$ 是宏观信号标准差的 8 倍），无监督单格密度比在相变临界区（$\alpha=31$ 非单调低谷）会出现轻微向均值收缩，但在 `Anneal→Quench` 上误差已低至 `0.0041–0.0044`（比带监督 3D-JEPA 好 3–4 倍）。

---

## 一键上手体验

```bash
# 1. 最快体验：直接浏览器双击打开零后端交互沙盒！
open playground/index.html

# 2. 复现 2D 分叉 + 33 倍玻尔兹曼外推 + 逆向实验设计（约 1 分钟）
pip install -r requirements.txt
python examples/01_quickstart_2d.py

# 3. 复现 8 格子训完零样本测 32 格子（43 亿态）（约 2 分钟）
python examples/02_manybody_4billion.py
```

---

## 引用方式（Citation）

如果你的科研工作参考或使用了 DPSA、耦合单纯形主方程（Coupled-Simplex Master Equation）或本仓库实验基准，欢迎引用：

```bibtex
@software{li2026dpsa,
  author  = {Li, Tianyi},
  title   = {{DPSA}: Learning Controlled Markov Semigroups for Stochastic Dynamics},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/True-Litianyi/dpsa}
}
```

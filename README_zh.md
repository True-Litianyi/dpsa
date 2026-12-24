# DPSA：面向随机分子动力学的受控对偶传播子半群架构

**一个基于算子代数的无坍塌概率动力学基座引擎——已在 3D 介观高分子自组装（`PYGAMD`，高达 98,304 珠子）与全原子蛋白质构象动力学（`Microsoft Timewarp 2AA & 4AA`，OpenMM AMBER14）两大跨尺度物理域完成系统实证。**

> *面对 50/50 对称破缺分叉（`50% ===` 横纹 vs `50% |||` 竖纹，或蛋白质多盆地构象跳转 $\alpha_R \leftrightarrow \beta/\text{PPII}$），**JEPA** 塌缩进禁阻位垒，**Diffusion / Flow Matching** 必须反复扔数千支蒙特卡洛飞镖，**无约束 Koopman** 在长程外推时出现负概率违规；而 **DPSA** 在毫秒内解析演化整张概率半群 $p(0)e^{\tau Q(u)}$，需要 3D 微观结构时再接单次流解码器（`DPSA-Hybrid`）一键渲染。*

[English README](README.md) · **[完整硬核技术报告 (REPORT.md)](REPORT.md)** · **[在线打开 3D WebGL2 交互式高分子虚拟实验室](https://true-litianyi.github.io/dpsa/playground/)** *(单文件离线运行真实 H100 权重 + 9 条真实 PYGAMD 3D 轨迹！)*

---

## `v0.4.0` 核心突破一览

1. **跨领域全原子蛋白质动力学（`Microsoft Timewarp 2AA & 4AA`, OpenMM AMBER14）—— 3-Seed 主流已发表 SOTA 受控对决**：
   - 在 **40 条零样本未见 `2AA` 多肽**（`49 ns` MD，**5 倍外推至 5 ns**，3 独立随机种子 `42, 123, 777`）上，**`DPSA-Bio`（`687k` 参数，`7.7 ms`）** 达到 **2D Ramachandran 自由能面 $\Delta G$ MAE = `0.968 ± 0.015 kJ/mol`（`0.23 kcal/mol`，远低于 1 kcal/mol 化学精度！）**、**`JSD = 0.0124 ± 0.0006`**、零训练读出未见重原子 **$R_g$ 误差 `0.33 Å`**、精确质量守恒（`2.6e-7`）与 Chapman–Kolmogorov 误差 **`1.5e-13`**。
   - 在严格同数据受控对比下，超越参数量 **2.9 倍** 的 **`AdaLN-DiT FlowMatch (2.0M, MC=32)`**（`1.056 ± 0.017 kJ/mol`, `191 ms` —— **快 24.8×**）、**`ITO-DDPM (NeurIPS 2023, 2.0M, MC=32)`**（`1.551 ± 0.079 kJ/mol`, `285 ms` —— **快 37.0×**）、**`VAMPNet (Nature Comm., 真实 VAMP-2 损失)`**（`JSD=0.0346`, `1.476 kJ/mol` —— **JSD 准 2.8×**）、**`Bio-Koopman`**（`8.38 kJ/mol`, `25%` 负概率）与 **`Bio-JEPA`**（`17.61 kJ/mol`, 塌缩进位垒）。
   - **`DPSA-Bio-Hybrid`**（单次 12 步构象解码器）直接生成完整 34 维 SE(3)-不变骨架构象，全部 28 条重原子键距平均误差仅 **`0.015 Å`**，5 ns **零自回归跳步**。
   - 在 **16 条官方未见 `4AA-large/test` 四肽**（`100 ns` OpenMM MD，**20 倍外推至 20 ns**）上，`DPSA-Bio` 拿到官方 Timewarp **2D TICA JSD = `0.0451`**（`ΔG = 2.66 kJ/mol`）、3 平面 Ramachandran **`ΔG = 1.80 kJ/mol`**、零训练折叠 $R_g$ 误差 **`0.20 Å`**（仅 `12.4 ms`，领先 `VAMPNet` **2.1×–2.6×**）；同时新增线性复杂度 $O(L \cdot m \cdot r)$ 的 **`CoupledResidueGraphDPSA`**（`dpsa/bio.py`）打通大蛋白扩展架构。
2. **着色拉普拉斯 Graph-RPA 定理 + 双尺度 `DPSA-v3.1` + 同参数量 `Controlled Koopman` 严格消融**：
   - 无参数解析公式 $N_{\text{RPA}}^{(s,t)}(G) = \sqrt{\frac{12}{V}\frac{\max(0,-\delta_s^\top L^+(G)\delta_t)}{\max(f_s f_t, 10^{-4})}}$ 彻底消除交替多嵌段与环状链盲区（零样本环状链 `Ring = 0.0089`、五嵌段 `0.0347`、`11-OOD` 平均 `0.0467–0.0497`）。
   - 相同 `704k` 参数量与完全相同 Graph-RPA 编码器的 **`Controlled Koopman`** 消融证明：拿掉 Metzler 单纯形约束后 11-OOD 误差恶化 **2.22×**（`0.0504 → 0.1120`，Dendrimer 崩坏 **5.2×**），且出现 `2.7%` 负方差违规。
3. **`DPSA-Hybrid-v3RPA`（单次 12 步 3D 条件 OT-Flow 解码器）**：
   - 在全部 11 套零样本 OOD 上直接生成全分辨率 3D 微结构与 3D 径向 SAXS 散射谱 $S(q)$：**11-OOD 平均 Seg MAE = `0.0358`**（`L=32` 98,304 珠子 **`0.0063`，仅 `81.8 ms`**）——比自回归 `Fair 3D-CFM (MC=16)` **准 2.6 倍、快 32.5 倍**，比 H100 PYGAMD **快 660 倍**！
4. **第一落点闭环验证：端到端可微逆向配方设计 + 真实 3D PYGAMD MD 物理实测**：
   - 直接穿透 40 步连续时间 3D 半群反向传播梯度，**`~2.1 秒`** 为零样本未见环状链、五嵌段、五臂星形链反推出 3 阶段热退火协议，并在真实 12,288 珠子 3D `PYGAMD` MD 中实测吻合（全轨迹 MAE `0.0185–0.0323`）。
5. **Proposition 3（Dmitriev–Dynkin 谱锥定理）48/48 紧贴实证**：
   - 48 组实验 100% 严格服从并以 `99.9%` 贴死解析上限 $|\operatorname{Im}\lambda/\operatorname{Re}\lambda| \le \cot(\pi/m)$，清晰刻画 DPSA 的物理适用边界。

---

## 核心图表总览

<p align="center">
  <img src="assets/battle2_ai4bio_timewarp.png" width="96%" alt="全原子蛋白 MD 自由能面、多尺度动力学与帕累托前沿" />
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
  <img src="assets/battle1_dmitriev_dynkin_cone.png" width="96%" alt="Dmitriev-Dynkin 谱锥定理 48/48 实证" />
</p>

完整数学定理、推导、全部实验表与诚实局限性讨论请阅读 **[REPORT.md](REPORT.md)**。

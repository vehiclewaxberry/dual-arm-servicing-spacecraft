# paper2_megatruss_vlw：面向在轨半建成超大型空间桁架多工位组装的 Topo-VLW 与 SafeTruss-CBF

本目录基于冻结的 **S29-R 双臂在轨服务航天器数字样机**（名义质量 `68.413695 kg`，基础对照 `59.502783 kg`），研究**自由飞行/自由漂浮双臂机器人在轨建造半建成 10 米级超大型空间结构（Ultra-Large Space Structures, ULSS，`9.8 m – 12.6 m`，结构与服务星尺度比 `20:1 – 30:1`）**时的多工位巡游移位、左臂驻留模态抑振、右臂亚毫米级插装以及时变拓扑/刚度跳变下的视觉-语言-世界模型控制问题。

<p align="center">
  <img src="results/figures/fig1_platform_and_multiview.png" alt="MegaTruss-VLW Bench Multi-Archetype Overview" width="92%">
  <br>
  <em>图 1：S29-R 服务航天器沿三类 10 米级半建成超大型空间桁架（9.8 m 空间望远镜孔径背板、12.6 m 空间太阳能电站主梁、10.4 m 在轨服务港十字环桁架）生长前沿作业的多视角仿真场景</em>
</p>

---

## 1. 冷热存储分离约定（F 盘过程计算仓 $\rightarrow$ E 盘/GitHub 研究仓）

遵循本仓库的轻量化复现纪律，**大体量中间计算过程文件不进入 Git 仓库**：

- **F 盘冷盘过程计算仓（`F:/OrbitalTruss_VLW_Compute/02_paper2_megatruss_vlw_process` 或环境变量 `S29R_COMPUTE_ROOT`）**：
  自动存放 `19,043` 块多视角采集原始数据集（`megatruss_episodes.npz`，约 `680 MB`）、四组神经网络权重（`checkpoints/*.pt`）、多随机种子原始时程与视频渲染帧（路径解析见 [`compute_paths.py`](compute_paths.py)）。
- **公开仓库保留项（`results/`）**：
  仅保留经 [`70_tools/promote_f_compute_results.py`](../../../70_tools/promote_f_compute_results.py) 质量门限与体积/隐私守卫审核通过的汇总评测指标 [`results/benchmark_results.json`](results/benchmark_results.json)、训练曲线 [`results/training_report.json`](results/training_report.json) 与 4 张 300 DPI 结果图 [`results/figures/`](results/figures/)。
- **零外部网格直接可跑**：
  [`orbital_truss_env/megatruss_env.py`](orbital_truss_env/megatruss_env.py) 按 `S29R_ASSET_DIR` $\rightarrow$ `S29/00_CURRENT/01_model/` $\rightarrow$ `01_project/model_inputs/parameters/` 自动定位冻结 `B2_S29.xml`。仅克隆主分支（不含 20 份仅用于显示的 STL）时，环境自动剥离零质量显示网格并保持 **100% 相同的 21 刚体质量惯量动力学与碰撞包络**；解压 `s29-r-dynamics-r1` 发布包后则自动加载完整三维显示网格。

---

## 2. 三类 10 m 级半建成超大型空间桁架与三档装配单元粒度

| 桁架原型 (`archetype`) | 宏观跨度 / 已建质量 | 一阶柔性基频 / 闭环刚度跳变 | 工程背景范式 |
|---|---:|---:|---|
| `APERTURE_BACKPLANE` | `9.8 m` / `320 kg` | `0.32 Hz` 二维鞍形模态 / 闭环合拢 `3.0×` | 拼接空间望远镜/大口径天线双层六角-四面体背板（NASA `iSAT / TriTruss / ASAL`、ESA `PULSAR`） |
| `SSPS_BEAM` | `12.6 m` / `380 kg` | `0.19 Hz` 悬臂端鞭梢模态 / 闭环合拢 `2.4×` | 空间太阳能电站超长悬臂主干桁架梁（`SSPS / ISS ITS`） |
| `ORBITAL_HUB` | `10.4 m` / `355 kg` | `0.26 Hz` 分支弯扭耦合 / 闭环合拢 `3.4×` | 在轨服务母港十字正交翼与外环连接框架（EU `MOSAR / HOTDOCK`） |

- **三档模块化装配粒度（`granularity`，跨 `Station 0 -> Station 1` 两个生长前沿工位，间距 `+0.78 m`）**：
  - `HYBRID`（每站 1 件 `0.92 kg` 三维预制子桁架模块 + 1 根 `0.26 kg` 合拢锁紧杆，共 4 件）；
  - `SUBMODULE`（纯三维高惯量 `TriTruss/HOTDOCK` 预制子模块 `1.05–1.08 kg`，共 4 件）；
  - `PIECE_PART`（纯散件杆-节点逐根拼装，每站 3 根弦杆/斜腹杆/锁紧杆，共 6 件长视界序列）。
- **四阶段双臂协同建造循环**：
  1. **站间自由飞行移位（Phase 1）**：基于耦合总质心力矩配平的冷气推进器完成前沿工位平移与飞轮动量卸载；
  2. **左臂驻留捕获与主动模态抑振（Phase 2）**：进入近场精细作业后严格关闭推进器（零羽流污染），左臂 `Arm A` 抓持已建前沿节点把柄，通过柔顺阻尼抑制 `0.19–0.32 Hz` 桁架挠振；
  3. **右臂托盘取件与亚毫米空心套筒插装（Phase 3）**：右臂 `Arm B` 从星侧模块化托盘取件并完成精确对准插装（轴向力 $\le 20\text{ N}$、径向力 $\le 6\text{ N}$）；
  4. **拓扑/刚度图跃迁与解锁移站（Phase 4）**：锁定后结构图由 $\mathcal{G}_k \to \mathcal{G}_{k+1}$ 发生离散质量与刚度突变，左臂收臂解锁并迁往下一生长工位。

---

## 3. 39 格（156 轮 500 Hz 闭环仿真）评测结果汇总

所有数字均由 [`results/benchmark_results.json`](results/benchmark_results.json) 自动生成（RTX 5070 Ti 4 流并行训练 `114.8 s`，闭环物理步长 `2 ms / 500 Hz`），完整保留成功与未达标角点：

### 3.1 多原型与多装配粒度主实验（全程成功率 Full SR / 单元完成率 Unit Completion %）

| 控制/策略方法 | `9.8 m` 望远镜背板 | `12.6 m` 电站悬臂梁 | `10.4 m` 服务港环架 | 纯三维子模块 (4 件) | 散件长序列 (6 件) | 飞轮动量峰值 $\|H_{\mathrm{RW}}\|_\infty$ | 前沿振幅 / 移位 $\Delta V$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BC / ACT + SafeTruss-CBF` | `100.0 / 100.0` | `100.0 / 100.0` | `100.0 / 100.0` | `100.0 / 100.0` | `0.0 / 50.0` | `33.70 mN·m·s` | `12.9 mm / 0.87 m/s` |
| `Flow-VLA (无世界模型) + SafeTruss-CBF` | `100.0 / 100.0` | `100.0 / 100.0` | `100.0 / 100.0` | `100.0 / 100.0` | `0.0 / 0.0` | `32.49 mN·m·s` | `12.9 mm / 0.87 m/s` |
| `Static-WorldVLA (固定初始图 G0) + SafeTruss-CBF` | `100.0 / 100.0` | `75.0 / 75.0` | `0.0 / 0.0` | `100.0 / 100.0` | `0.0 / 0.0` | `28.20 mN·m·s` | `12.4 mm / 0.73 m/s` |
| **`Topo-VLW + SafeTruss-CBF`（本文方法）** | **`100.0 / 100.0`** | **`100.0 / 100.0`** | **`100.0 / 100.0`** | **`100.0 / 100.0`** | **`100.0 / 100.0`** | **`23.62 mN·m·s`** | `13.6 mm / 0.87 m/s` |

### 3.2 零样本跨域迁移、故障容错与消融实验

| 实验工况 / 消融变体 | 全程成功率 SR (%) | 单元完成率 (%) | 飞轮动量峰值 (mN·m·s) | 基座偏角峰值 (°) | 结果说明 |
|---|---:|---:|---:|---:|---|
| 零样本质量偏移：`59.503 kg BASIC`（`-13%`） | `100.0` | `100.0` | `23.4` | `1.55` | 质量惯量切换下全程通过，零结构硬碰撞 |
| 零样本剧烈挠振：`0.13 Hz` 悬臂鞭梢 + 柔性太阳翼 | `100.0` | `100.0` | `25.1` | `1.68` | 左臂驻留阻尼有效抑制复合低频摆振 |
| 故障注入：供电降额（`0.68×`） / `1.8 mm` 偏心卡阻 | `100.0 / 100.0` | `100.0 / 100.0` | `26.88` | `1.59` | 相比逐轴硬截断（`33.22 mN·m·s`）降低动量裕度消耗 |
| 极端在轨强眩光与地影切换（`ORBITAL_GLARE_ECLIPSE`） | `0.0` | `75.0` | `24.9` | `1.61` | 完成前 3 件后第 4 件因高反光视觉特征漂移未锁入（如实保留，待 7B VLM 视觉鲁棒微调增强） |
| 消融：去掉双尺度拓扑图 $\mathcal{G}_k$ 与动量守恒损失 | `75.0` | `75.0` | `28.20` | `1.44` | 合拢刚度跳变后预测漂移增大（末段漂移 `457.3` vs `95.2`） |
| 消融：去掉反事实世界模型滚动引导 | `0.0` | `75.0` | `25.34` | `1.57` | 多步插装末段累积对准误差超限 |
| 消融：去掉路径一致 `SafeTruss-CBF`（改用逐轴裁剪） | `100.0` | `100.0` | `34.81` | `1.42` | 飞轮动量峰值上升 `+47.4%` |
| 消融：去掉左臂前沿驻留阻尼（`Unberthed` 纯自由漂浮） | `0.0` | `62.5` | `39.40` | `2.26` | 飞轮逼近 `40 mN·m·s` 饱和限值且套筒相对摆动失配 |

<p align="center">
  <img src="results/figures/fig2_theorem1_wm_drift.png" alt="World Model Drift Comparison" width="48%">
  <img src="results/figures/fig3_benchmark_and_sim2sim.png" alt="Benchmark and Sim-to-Sim Transfer" width="48%">
</p>
<p align="center">
  <img src="results/figures/fig4_rw_momentum_cbf_and_ablation.png" alt="RW Momentum SafeTruss-CBF and Ablation" width="84%">
</p>

---

## 4. 快速复现命令

在本目录（`10_research/control/paper2_megatruss_vlw/`）或仓库根目录均可运行（依赖 `numpy`、`mujoco >= 3.2`，训练与神经推理另需 `torch`）：

```bash
# 1. 运行环境构建、双质量口径校验与 SafeTruss-CBF 闭环单元测试（无需下载外部 STL 或 F 盘数据）
python -B -m unittest discover -s 10_research/control/paper2_megatruss_vlw/tests -t 10_research/control/paper2_megatruss_vlw

# 2. 验证 6 组多原型×多粒度双臂专家多工位建造轨迹
python -B 10_research/control/paper2_megatruss_vlw/scripts/step2_verify_expert.py

# 3. 采集训练轨迹、4 流 GPU 并行训练并重出评测（过程大文件自动落入 F:/OrbitalTruss_VLW_Compute）
python -B 10_research/control/paper2_megatruss_vlw/scripts/collect_dataset.py
python -B 10_research/control/paper2_megatruss_vlw/scripts/train_and_evaluate.py

# 4. 云端 / Colab A100 7B OpenVLA 视觉扩展微调 Notebook
# 见 notebooks/Colab_Cloud_ScaleUp_OpenVLA_TopoVLW.ipynb
```

## 5. 目录组成

| 路径 | 说明 |
|---|---|
| `compute_paths.py` | 自动定位冻结 `B2_S29.xml` 与 `F:/OrbitalTruss_VLW_Compute` 冷盘过程计算目录 |
| `orbital_truss_env/` | 三类 10 m 级半建成超大型桁架 MuJoCo 物理环境与 73 维无阶段泄漏特征 + 8 节点双尺度拓扑图提取 |
| `controllers/` | `SafeTruss-CBF` 路径一致动量/接触安全屏障 QP 与双臂多工位驻留抑振专家控制器 |
| `models/` | `Topo-VLW`（双尺度图注意力 + 反事实前向动力学与动量头）及 `Static-WorldVLA`、`Flow-VLA`、`BC/ACT` 基线 |
| `scripts/` | 环境校验、并行轨迹采集、4 流 GPU 训练、156 轮闭环评测与图表自动生成脚本 |
| `notebooks/` | Google Colab / 云算力 7B OpenVLA + Topo-VLW 扩展实验 Notebook |
| `results/` | 经筛选晋升入库的 39 格评测汇总 JSON、训练报告与 4 张 300 DPI 论文配图 |
| `tests/` | 零外部网格依赖的三原型建模、质量惯量一致性与闭环步进单元测试 |

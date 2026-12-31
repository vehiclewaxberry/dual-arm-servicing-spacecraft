# 面向在轨装配的双臂服务航天器总体设计

**System Design of a Dual-Arm Servicing Spacecraft for In-Orbit Assembly**

[![Baseline](https://img.shields.io/badge/Baseline-S29--R%20(2026--12--29)-0b5fff)](01_project/model_inputs/research_inputs.json)
[![Native CAD](https://img.shields.io/badge/Native%20CAD-SolidWorks%202024-c8102e)](https://github.com/vehiclewaxberry/dual-arm-servicing-spacecraft/releases/tag/s29-r-native-r1)
[![Dynamics Bundle](https://img.shields.io/badge/Dynamics%20Bundle-s29--r--dynamics--r1-1f883d)](https://github.com/vehiclewaxberry/dual-arm-servicing-spacecraft/releases/tag/s29-r-dynamics-r1)
[![License](https://img.shields.io/badge/License-Academic%20%2B%20CERN--OHL--W--2.0-555555)](LICENSE)

<p align="center">
  <img src="docs/figures/s29r_spacecraft_32subsystems.png" alt="S29-R Dual-Arm Servicing Spacecraft — 32 Subsystems & Material Overview" width="88%">
  <br>
  <em>B2 双臂在轨服务航天器 S29-R 整星数字样机（作业起始态 SVC00，1,601 外部/内部构型叶件，32 分系统与真实工程材料渲染视图）</em>
</p>

---

## 1. 研究定位与核心问题 / Overview

本项目围绕空间机器人学与航天器总体设计的耦合问题展开研究：当两条六自由度机械臂在**自由漂浮（free-floating）航天器**上分别持件、对准、插装并返座时，臂体运动与接触反力会直接激发基座姿态与质心扰动。如何统筹设计**双臂肩根布局、工件存放与锁紧接口、整星质量与惯量分布**，使整星既能完成双臂协同插装任务，又能为后续自由漂浮动力学建模、姿态控制与接触分析提供参数统一、可复核的数字研究平台？

本仓库统一以 **B2 双臂在轨服务航天器 `S29-R` 数字样机**作为现行研究基线，围绕**航天器总体设计、空间机器人学、自由漂浮多体动力学与姿态—机械臂协调控制**主线，组织整星刚体质量惯量参数、验证工具箱、分类文献索引与两套版本化发布包。

> **Abstract (EN):** This repository provides the unified **S29-R digital prototype** of the B2 dual-arm on-orbit servicing spacecraft for space robotics, spacecraft system design, free-floating multibody dynamics, and attitude-manipulator control research. The active `main` branch contains the clean S29-R documentation, bibliography, verification tools, and minimal free-floating benchmark, paired with two versioned GitHub Releases providing the **ready-to-run MuJoCo/URDF dynamics package (`s29-r-dynamics-r1`)** and the **complete native SolidWorks 2024 assemblies (`s29-r-native-r1`)**.

---

## 2. S29-R 整星基线核心指标 / Platform Specifications

| 维度 | 参数 / 定义 | 依据入口 |
|---|---|---|
| 统一数字样机基线 | `S29-R`（2026-12-29 交付） | [模型输入清单](01_project/model_inputs/research_inputs.json) |
| 整星质量口径 | 含增长名义 `68.413695 kg`；基础对照 `59.502783 kg` | [质量与惯量速查单](01_project/model_inputs/MASS_INERTIA_DATASHEET_CN.md) · [模型说明](01_project/model_inputs/README.md) |
| 双臂布局与运动学 | 左右对称双 6-DOF 机械臂（对称面 `Y = 200 mm`，臂根间距 `629.168 mm`），每臂配 2 自由度平行夹爪 | [任务与设计依据](01_project/design_basis/README.md) |
| 动力学参考系与模型 | MJCF 自由基座 `CUBE_WORLD`（`T_I_C`）；URDF 根连杆 `CUBE_R2`；21 刚体惯性等价与 20 份显示 STL | [模型与参考工况](20_engineering/dynamics/README.md) |
| 轻量动力学与轨迹包 | Release `s29-r-dynamics-r1`（35 份模型/STL/双轮轨迹 + `INVENTORY.csv`，解压即跑复现程序） | [下载动力学数据包](https://github.com/vehiclewaxberry/dual-arm-servicing-spacecraft/releases/tag/s29-r-dynamics-r1) |
| 整星原生装配（`B2_MOTION.zip`） | SolidWorks 2024：`B2_S29_MOTION.SLDASM`（1 总装、176 子装配、1,770 零件含 `AX_B2.SLDPRT`；展开翼展 `3,562 mm`） | [机械总体与 32 分系统 BOM](20_engineering/solidworks/MECHANICAL_DESIGN_OVERVIEW_CN.md) · [装配说明](20_engineering/solidworks/README.md) |
| 工件交接装配（`B2_HANDOFF.zip`） | SolidWorks 2024：`B2_HANDOFF.SLDASM`（1 总装、63 子装配、497 零件，独立解压，560 个同名共享件） | [装配与配合说明](20_engineering/solidworks/README.md) |
| 名义连续双周期任务 | 连续两轮取件 → 插装 → 保持 → 退出 → 返座 → 回停（`4,713,424` 步，回放采样 `11,787` 行） | [参考回放核对](10_research/validation/README.md) |

### 2.1 质量、质心与三轴转动惯量速查（`Ix, Iy, Iz`）

主分支直接内置 `S29-R` 全部 21 个刚体（星体平台 1 体 + 左右机械臂各 10 体）的精确惯性参数与模型定义（[01_project/model_inputs/parameters/](01_project/model_inputs/parameters/README.md)，与发布包 `SHA-256` 逐字节一致）。下表给出机体系 `CUBE_WORLD` 下的核心速查值（完整 21 连杆明细、安装变换矩阵、76 行 CSV 与符号定义见 **[质量与惯量工程速查单](01_project/model_inputs/MASS_INERTIA_DATASHEET_CN.md)** 及 **[spacecraft_dynamics_summary.csv](01_project/model_inputs/spacecraft_dynamics_summary.csv)**）：

| 质量口径 | 对象 / 典型姿态 | 质量 `m` (kg) | 质心 `[X, Y, Z]` (mm) | `Ixx` (kg·m²) | `Iyy` (kg·m²) | `Izz` (kg·m²) | `[Ixy, Ixz, Iyz]` (kg·m²) | 主惯量 `[I1, I2, I3]` (kg·m²) |
|---|---|---:|---|---:|---:|---:|---|---|
| **`PREDICTED`**（名义） | 星体平台本体（不含双臂） | `50.166554` | `[206.459, 207.804, 199.405]` | `11.028717` | `2.661523` | `11.727561` | `[+0.031615, -0.440092, +0.004852]` | `[2.6614, 10.8163, 11.9401]` |
| **`PREDICTED`**（名义） | 左臂 `Arm A` / 右臂 `Arm B`（各 10 体） | `9.095788` / `9.151353` | 随关节角变化（双臂合计 `18.247141 kg`，占整星 `26.67%`） | — | — | — | 见 [21 刚体明细](01_project/model_inputs/MASS_INERTIA_DATASHEET_CN.md) | — |
| **`PREDICTED`**（名义） | **整星 · 停放上锁态 `PARK_O01`** | **`68.413695`** | `[324.773, 205.685, 219.808]` | **`14.682656`** | **`5.577926`** | **`17.940963`** | `[-0.016518, -0.927520, -0.017907]` | `[5.5779, 14.4372, 18.1865]` |
| **`PREDICTED`**（名义） | **整星 · 作业起始态 `SVC00`** | **`68.413695`** | `[333.227, 208.964, 220.406]` | **`12.611054`** | **`6.065311`** | **`16.394548`** | `[-0.022088, -0.865826, -0.048462]` | `[6.0650, 12.4225, 16.5834]` |
| **`BASIC`**（基础对照） | 星体平台本体（不含双臂） | `43.933676` | `[207.558, 208.526, 198.979]` | `9.648802` | `2.334358` | `10.260317` | `[+0.030561, -0.384492, +0.008424]` | `[2.3342, 9.4635, 10.4458]` |
| **`BASIC`**（基础对照） | 左臂 `Arm A` / 右臂 `Arm B`（各 10 体） | `7.763698` / `7.805409` | 随关节角变化（双臂合计 `15.569107 kg`，占整星 `26.17%`） | — | — | — | 见 [21 刚体明细](01_project/model_inputs/MASS_INERTIA_DATASHEET_CN.md) | — |
| **`BASIC`**（基础对照） | **整星 · 停放上锁态 `PARK_O01`** | **`59.502783`** | `[323.254, 206.328, 218.919]` | **`12.784742`** | **`4.823521`** | **`15.579807`** | `[-0.010315, -0.801065, -0.014135]` | `[4.8235, 12.5715, 15.7931]` |
| **`BASIC`**（基础对照） | **整星 · 作业起始态 `SVC00`** | **`59.502783`** | `[331.972, 209.455, 219.533]` | **`11.008702`** | **`5.261106`** | **`14.273192`** | `[-0.012576, -0.749260, -0.041259]` | `[5.2609, 10.8450, 14.4371]` |

> 注：所有惯量分量均绕对应对象的总质心并在机体系 `CUBE_WORLD` 下表达，采用标准刚体动力学张量定义 $\mathbf{H}_{\mathrm{CoM}} = \mathbf{I}_{\mathrm{CoM}}\boldsymbol{\omega}$ （非对角元 $I_{xy} = -\int xy\,\mathrm{d}m$ 已含负号）；因展开太阳翼沿 `±Y` 延伸，故 $I_{xx}, I_{zz} \gg I_{yy}$ 。任意 12 自由度关节角下的实时整星惯量可直接由 `python -B 70_tools/mass_inertia_calculator.py` 计算。

<p align="center">
  <img src="docs/figures/s29r_dual_arm_pose.png" alt="S29-R Dual-Arm Pose Visualization from 70_tools/render_pose.py" width="84%">
  <br>
  <em>由仓库内置工具 <code>70_tools/render_pose.py</code> 直接基于 S29-R 简化网格与 <code>TRAJ_CYCLE2.csv</code> 生成的双臂典型运动位姿图（第 2 轮第 9 段最大关节角速度帧）</em>
</p>

---

## 3. 仓库结构与阅读导引 / Repository Structure

当前 `main` 分支仅保留经过审阅的 S29-R 公开主线文件；完整 SolidWorks 2024 原生装配与动力学模型包通过 GitHub Releases 版本化分发，内部草稿、下载文献原文与厂商资料库不进入公开仓库。

```text
dual-arm-servicing-spacecraft/
├── 01_project/        # 研究范围、任务与设计依据、S29-R 模型输入清单（35 份 SHA-256）、资料治理规范
├── 10_research/       # 总体设计、自由漂浮刚体/刚柔耦合求解器、分阶段控制对照、参考回放核对程序
├── 20_engineering/    # SolidWorks 装配与配置指南、动力学工程输入、压缩包只读校验工具
├── 50_literature/     # 空间机器人/总体设计/动力学/控制/验证分类文献导读与 BibTeX 题录（51 篇）
├── 70_tools/          # 分段回放、双臂运动学、位姿出图、自由漂浮演示基准、非支配比较及单元测试
├── 80_third_party/    # 21 项第三方开源库与硬件来源索引（上游提交号与许可证线索）
├── docs/figures/      # 由 S29-R 真实几何与轨迹生成的仓库配图
├── CITATION.cff       # 标准学术引用元数据
├── LICENSE            # 本项目原创产出使用许可与第三方互惠条款除外说明
└── NOTICE.md          # 第三方软件、硬件及外形来源与许可说明
```

### 3.1 从总体设计到建模方法

| 顺序 | 核心问题 | 入口 |
|---|---|---|
| 1 | 一次双臂在轨装配任务如何约束整星总体架构与论文结构 | [研究范围与论文结构](01_project/README.md) |
| 2 | 双臂安装、工件取放、返座定位与接口约束如何设计 | [任务与设计依据](01_project/design_basis/README.md) |
| 3 | 如何获取同一构型的质量、质心、惯量、坐标系与单位约定 | [质量与惯量速查单](01_project/model_inputs/MASS_INERTIA_DATASHEET_CN.md) · [参数总表 CSV](01_project/model_inputs/spacecraft_dynamics_summary.csv) · [内置参数](01_project/model_inputs/parameters/README.md) · [模型输入说明](01_project/model_inputs/README.md) · [35 份输入清单](01_project/model_inputs/research_inputs.json) |
| 4 | 如何分析自由漂浮基座反作用、双臂协同运动与接触阶段 | [自由漂浮动力学方法](01_project/methods/README.md) |

### 3.2 动力学、控制、文献与工具

| 研究目标 | 入口 |
|---|---|
| 了解自由漂浮动力学、刚柔耦合求解器、销孔插装与超大型空间桁架组装研究 | [研究首页](10_research/README.md) · [总体设计](10_research/spacecraft_design/README.md) · [动力学建模](10_research/dynamics/README.md) · [耦合求解器（Python/MATLAB）](10_research/dynamics/coupled_solver/README.md) · [控制对照](10_research/control/README.md) · [论文一：销孔插装九格基线](10_research/control/paper1/README_CN.md) · [论文二：10 m 级超大型桁架组装 Topo-VLW](10_research/control/paper2_megatruss_vlw/README_CN.md) |
| 查看机械总体设计、32 分系统 BOM、工程输入及 SolidWorks 配置 | [机械总体与 BOM 说明](20_engineering/solidworks/MECHANICAL_DESIGN_OVERVIEW_CN.md) · [分系统 BOM CSV](20_engineering/solidworks/subsystem_bom_summary.csv) · [SolidWorks 装配](20_engineering/solidworks/README.md) · [动力学输入](20_engineering/dynamics/README.md) · [交付校验](20_engineering/verification/README.md) |
| 检索空间机器人与航天器设计分类文献与 BibTeX | [文献导读首页](50_literature/README.md) · [BibTeX 题录](50_literature/catalog/references.bib) · [阅读指南](50_literature/catalog/reading_guide.csv) |
| 核对回放峰值、双周期补充复验、双臂运动学与冷盘结果晋升工具 | [参考回放与双周期复验](10_research/validation/README.md) · [研究工具箱](70_tools/README.md) · [自由漂浮演示](70_tools/free_floating_demo.py) · [冷盘计算筛选晋升](70_tools/promote_f_compute_results.py) |
| 核对第三方对照软件与硬件来源 | [第三方来源说明](80_third_party/README.md) · [来源清单](80_third_party/sources.csv) |

---

## 4. 两套版本化发布包 / GitHub Releases

| 发布标签 | 适用对象 | 核心内容 | 下载入口 |
|---|---|---|---|
| **`s29-r-dynamics-r1`** | **动力学建模、控制仿真与论文复核**（推荐优先下载，单文件轻量压缩） | 全部 35 份 `01_model/` 研究输入（`B2_S29.xml`/`B2_S29.urdf` 及基础口径、20 份 STL、两轮轨迹、关节/臂根定义）+ `INVENTORY.csv` | [下载 `s29-r-dynamics-r1`](https://github.com/vehiclewaxberry/dual-arm-servicing-spacecraft/releases/tag/s29-r-dynamics-r1) |
| **`s29-r-native-r1`** | **机械总体、SolidWorks 装配与零件接口核查**（8 项附件，合计 2.89 GiB） | 整星原生包 `B2_MOTION.zip`（两段分片，1,770 零件 + 176 子装 + 总装）与独立交接包 `B2_HANDOFF.zip`（497 零件 + 63 子装 + 总装）及标准库离线还原脚本 | [下载 `s29-r-native-r1`](https://github.com/vehiclewaxberry/dual-arm-servicing-spacecraft/releases/tag/s29-r-native-r1) |

### 4.1 SolidWorks 原生装配离线校验与还原（`s29-r-native-r1`）

| 还原装配包 | 顶层装配 | 零件文件 | 子装配 | 原始字节数 | 还原后 SHA-256 |
|---|---|---:|---:|---:|---|
| `B2_MOTION.zip`（由 `.001` + `.002` 拼接） | `B2_S29_MOTION.SLDASM` | 1,770 | 176 | 2,565,317,328 | `45909ea5e3a939c0080cd369bc862c44eb887e7e4c7811049afc0327f138290e` |
| `B2_HANDOFF.zip`（独立交接包） | `B2_HANDOFF.SLDASM` | 497 | 63 | 533,887,335 | `82faa46dfcf2789af7b972270180072fce3a64fc377d7fc0dcac835953c7f8d3` |

- **配置切换**：在 `B2_S29_MOTION.SLDASM` 中，核对全套物理叶件用 `INSPECT`（1,769 件），观察机构活动配合用 `MOVE`（1,493 件），停放态用 `PARK`，基准关系用 `DATUM`。
- **分目录解压**：两包共有 560 个同名同内容文件，请保持独立目录，不要跨包合并或同时打开两套装配。
- **离线校验与还原**（Python 3.10+ 标准库；`SHA256SUMS.txt` 的预期 SHA-256 为 `79a70a996c5854246a616f351eafb308bb98183e5194b1822cad33406a218812`）：

```powershell
# 1. 仅离线校验全部 8 项附件及包内 2,508 个原生文件摘要
python -B .\restore_native.py

# 2. 校验、拼接还原完整 ZIP 并分别解压到新建短路径（需预留约 7 GB 空间）
python -B .\restore_native.py --output B2_S29R --extract
```

详细操作说明见 [20_engineering/solidworks/README.md](20_engineering/solidworks/README.md) 与发布页内的 `README_NATIVE_CN.md`。

---

## 5. 开箱可跑：校验、回放与自由漂浮演示 / Quickstart & Verification

<p align="center">
  <img src="docs/figures/s29r_twocycle_response.png" alt="S29-R Two-Cycle Free-Floating Base Attitude & Joint Replay" width="88%">
  <br>
  <em>S29-R 连续两轮名义在轨服务任务回放曲线（11,787 采样点）：上方为星体相对共同零姿态与本轮首帧的姿态偏角，下方为 A/B 双臂肩肘关节角历程</em>
</p>

仓库核心校验与运动学分析程序仅依赖 **Python 3.10+ 标准库**；下载 [`s29-r-dynamics-r1`](https://github.com/vehiclewaxberry/dual-arm-servicing-spacecraft/releases/tag/s29-r-dynamics-r1) 解压为 `S29/00_CURRENT` 后，可直接运行全部复现命令：

```bash
# 1. 无需外部下载：校验内置 21 刚体惯量参数、计算全姿态整星惯量表并运行 14 项单元测试
python -B 70_tools/mass_inertia_calculator.py --self-test
python -B 70_tools/mass_inertia_calculator.py --pose ALL --format markdown
python -B 10_research/validation/check_reference.py --self-test
python -B 70_tools/free_floating_demo.py --self-test
python -B -m unittest discover -s 70_tools/tests -v

# 2. 解压 s29-r-dynamics-r1 至 S29/00_CURRENT 后：一键核对 35 份输入 SHA-256 与两轮姿态峰值
python -B 10_research/validation/check_reference.py --root S29/00_CURRENT
python -B 70_tools/replay.py --root S29/00_CURRENT --out 70_tools/local_outputs/replay

# 3. 按记录生成双臂位姿图（需可选的 numpy + matplotlib）
python -B 70_tools/render_pose.py --root S29/00_CURRENT --cycle 2 --stage 9 --metric speed --png 70_tools/local_outputs/stage_09.png

# 4. 运行 S29-R 自由漂浮 vs. 反作用飞轮 PD 姿控最小闭环对照（需可选的 mujoco + numpy）
python -B 70_tools/free_floating_demo.py --root S29/00_CURRENT --duration 25.0
```

在 `B2_S29.xml`（`68.413695 kg` 刚体无接触简化对照，25 s 展开段）上，`free_floating_demo.py` 的参考输出显示：**无控自由漂浮模式**下基座姿态偏角峰值 `0.676°`（系统总角动量残差 `0.0 mN·m·s`）；切换至**飞轮控姿—平动自由模式**并按 `4 × RW400-50`（3 正交 + 1 斜装，单轮保守 `±8 mN·m / ±50 mN·m·s`）四轮伪逆保证包络（三轴力矩 `±9.24 mN·m`、三轴动量 `57.7 mN·m·s`）限幅后，飞轮力矩触及 `9.24 mN·m` 限幅，基座姿态偏角峰值降至 `0.087°`（单轴飞轮动量峰值 `14.98 mN·m·s`，未达动量饱和）。

---

## 6. 当前验证范围与客观边界 / Evidence Scope & Limitations

本项目严格区分**仿真验证、局部几何试装与实物试验**，引用或复用时请务必注明模型版本（`S29-R`）、质量口径、初始姿态、控制配置与采样步长：

| 核验层面 | 当前已证实内容 | 尚未闭合 / 不得外推的范围 |
|---|---|---|
| 名义连续双周期任务 | 同一主机连续完成两轮取件、插装、保持、退出、返座与回停，原记录 14 项主判据通过（回放姿态峰值见 [reference_peaks.csv](10_research/validation/reference_peaks.csv)） | 两轮名义仿真不构成任务可靠性统计，也不代表任意扰动或非合作目标捕获均可通过 |
| 接触与间隙几何 | 局部刚体试装给出可同时容纳双销与后板的无交体姿态（360 组试装验证）；停放态与作业起始态静检零正体积刚性重叠；派生组（`129`，见 [`s29r_closure_verification.json`](10_research/validation/s29r_closure_verification.json)）动作对齐后腕销边缘 27 个原超线采样点交体均为 `0 mm³` | 原交付记录直接套入未变形实体仍有微米级边缘交体；对照组分站几何检查完成 `10 / 18` 站，A 臂线束与 `A6` 导向件抽查最小实算间隙 `5.9475 mm`（低于 `6 mm` 约 `0.0525 mm`），未宣称全轨迹公差无干涉 |
| 控制时序与断电 | 原记录完成两轮到位确认与回停上锁；派生复验组（`129`）验证两轮回停断电前连续 `5.000 s`（`20,000` 拍）零驱动联锁与三轨回充（`225.28 Wh`） | 派生复验改动未回写冻结交付包（`105`），独立硬件锁紧传感缺少实物标定依据 |
| 实物与空间环境 | 已完成数字样机设计与原生装配逐件哈希核验 | 尚未开展制造公差实测、实物总装装调、力学/热真空环境试验或飞行鉴定，无加工图集（`.SLDDRW`） |

资料管理规范见 [01_project/governance/README.md](01_project/governance/README.md)（早期 12U 单臂阶段精简归档另存于标签 [`archive/legacy-12u-202609`](https://github.com/vehiclewaxberry/dual-arm-servicing-spacecraft/tree/archive/legacy-12u-202609)，与现行 `S29-R` 平台参数相互独立）。

---

## 7. 许可协议、第三方归属与引用 / License, Attribution & Citation

- **原创产出许可**：本仓库作者原创设计、文档、程序与校验清单适用 [LICENSE](LICENSE)（学术交流与可复现验证许可；保留其余权利）。
- **第三方来源与互惠开源硬件说明**：本仓库不直接转发第三方代码库，外部软件、参考设计与硬件外形来源统一登记于 [NOTICE.md](NOTICE.md) 与 [80_third_party/sources.csv](80_third_party/sources.csv)。**特别说明**：`s29-r-native-r1` 原生装配包中涉及 `Seeed Studio reBot-DevArm`（B601 臂体/夹爪体系）衍生的相关部件遵循其上游 **`CERN-OHL-W-2.0`** 开源硬件许可并保留上游署名，不受根 `LICENSE` 保留权利条款限制；涉及 `OreSat`（`CERN-OHL-S v2`）等其余第三方引用亦各自遵循其原许可证。
- **学术引用**：引用本仓库设计规范或验证软件时请参见 [CITATION.cff](CITATION.cff)，并注明所用的具体模型修订号（`S29-R`）与仓库提交哈希（commit SHA）。

```bibtex
@software{vehiclewaxberry2026dual_arm_servicing_spacecraft,
  author  = {vehiclewaxberry},
  title   = {System Design of a Dual-Arm Servicing Spacecraft for In-Orbit Assembly (S29-R)},
  year    = {2026},
  url     = {https://github.com/vehiclewaxberry/dual-arm-servicing-spacecraft},
  note    = {Digital prototype baseline S29-R; cite specific commit SHA and release tags s29-r-dynamics-r1 / s29-r-native-r1}
}
```

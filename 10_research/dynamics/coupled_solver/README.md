# S29-R 自由漂浮双臂与展开太阳翼耦合动力学求解器

本目录提供面向 **`S29-R` 现行整星基线** 的独立解析数值求解与验证程序（作者最初由协作者 `1dogrobot` 在 PR #1 中贡献，并按 `S29-R` 现行构型统一归位与升级）。Python 端仅依赖 NumPy（绘图可选 Matplotlib），**完全不依赖 MuJoCo 或 CAD 网格**，可作为 [70_tools/free_floating_demo.py](../../../70_tools/free_floating_demo.py) 的独立双引擎解析对照与刚柔耦合动力学底座；MATLAB 端提供独立重写的刚体求解与三维交互回放。

---

## 1. 刚体耦合动力学算例（18 / 22 自由度）

在仓库根目录执行以下命令（需 Python 3.10+ 与 NumPy；`plot_response.py` 额外需 Matplotlib）：

```bash
cd 10_research/dynamics/coupled_solver
python -B extract.py
python -B verify.py
python -B demo.py
```

- **输入核验**：`extract.py` 直接读取主分支 [01_project/model_inputs/parameters/](../../../01_project/model_inputs/parameters/README.md) 下的 13 份冻结参数，按 [research_inputs.json](../../../01_project/model_inputs/research_inputs.json) 校验全部长度与 SHA-256，并交叉核对 URDF、MJCF、`_props.json`、`ARM_FRAMES.json`、`ACTUATOR_LIMITS.csv`、`POSES.csv` 与 `REFERENCE_29.json`。
- **方程与输出**：`dynamics.py` 组装 21 刚体自由漂浮质量矩阵 $H$ 与速度偏置项 $h$ ，提供锁指 18 DOF（含 Schur 补基座消元后的广义惯量矩阵 $M_e, h_e$ ）、释指 22 DOF、正/逆动力学及 RK4 积分。默认试算从 `SVC00` 静止出发，无外力/外力矩，仅对 `A1` 施加 `0.05 N·m` 恒力矩持续 `1 s`。
- **MATLAB 独立复核与三维回放**：在 MATLAB 中将工作目录切换至本目录并运行 `s29_view`；可用 `s29_view('check', 18)` 与 `s29_view('check', 22)` 独立重算并逐点核对 Python 时程。

---

## 2. S29-R 展开太阳翼双向刚柔耦合算例（30 / 34 自由度）

完成 `extract.py` 后，在同一目录直接运行（完全自包含离线运行，不依赖任何历史旧构型或旧 Git 标签）：

```bash
python -B verify_wings.py
python -B wing_demo.py
```

### 2.1 S29-R 太阳翼几何、质量与刚度分档（[s29r_wing_parameters.csv](s29r_wing_parameters.csv)）

模型严格对齐 `S29-R` 现行 `3.55 m` 级大展弦比对称展开太阳翼（`SUB_SOLAR_NY / PY`，对称面 `Y = 200.0 mm`）：

- **四段结构链**：每侧由连接架 `YOKE`（`0.421 m`，双 Ø14×1.0 6061-T6 管）与 3 块蜂窝太阳翼板 `P1 / P2 / P3`（`0.384 / 0.384 / 0.370 m`，弦宽 `0.370 m`，厚 `8.5 mm`）组成，单翼外伸 `1.559 m`（翼尖位于 `Y = -1,574 / +1,974 mm`，不含端部压紧小件时结构跨距 `3,548 mm`，与整星 `O01` 包络 `3,562 mm` 一致）。
- **板面朝向与弯曲方向**：展开板面位于 `Y-Z` 平面（中面 `X = -14.0 mm`，`-X` 迎日），**面外拍动弯曲挠度 $w$ 沿机体 `+X` 方向**，扭转角 $\phi$ 绕各自外展轴 `±Y`。
- **一致质量扣除**：`split_base` 从聚合星体 `CUBE_WORLD` 中精确扣除两侧可展翼段（`PREDICTED` 合计 `6.579 kg`、`BASIC` 合计 `5.692 kg`；舱壁固定根座与压紧件保留在剩余平台上）的 0/1/2 阶质量矩，确保锁翼极限下与刚体模型吻合至机器精度（`< 1e-16`）。
- **刚度分档来源与边界**：`s29r_wing_parameters.csv` 中的分段几何与质量取自 `S29-R` 冻结 B-Rep 与成员账本；三档结构刚度（`LOW / NOMINAL / HIGH`：`EI_yoke = 119.59 N·m²`、`EI_panel = 639.0 / 699.92 / 951.0 N·m²`、`GJ_panel = 979.49 N·m²`，以及四条锁定铰线 `R0 / H1 / H2 / H3` 的转角刚度包络）取自 `S29-R` 太阳翼工程设计候选包络，**尚未经实物模态试验标定**，仅用于刚柔耦合敏感性与控制抑振算法研究。

### 2.2 名义算例特征频率与参考响应（`NOMINAL`，`PREDICTED`，30 DOF）

- 每侧默认保留 **4 阶拍动弯曲 + 2 阶扭转**（共 6 模态/翼，耦合 18 刚体自由度为 **30 DOF**；释指为 **34 DOF**）：
  - 单翼固支拍动频率：`0.759 / 4.778 / 14.949 / 25.442 Hz`（`LOW` 游隙割线档首阶 `0.266 Hz`，`HIGH` 强化档首阶 `1.018 Hz`）；
  - 单翼固支扭转频率：`19.126 / 80.877 Hz`。
- 在 `SVC00` 静止、A1 恒力矩 `0.05 N·m` 激励 `1 s` 下：两翼尖拍动挠度峰值 `281.0 / 213.9 μm`，相对刚体模型的基座姿态差 `42.09 μrad`、基座原点位移差 `20.09 μm`；质心、线/角动量与 $T + V + D - W$ 能量守恒残差均 `≤ 2.4e-15`。
- 在 MATLAB 中运行 `s29_wings` 可直接回放 `results/wing_scene.csv` 与 `results/wing_response.csv`；运行 `python -B verify_wings.py --full` 可输出全分档步长与模态截断收敛表 `results/wing_verification.csv`。

---

## 3. 模型适用边界（供后续控制研究参考）

- **已覆盖**：自由漂浮刚体耦合动力学、广义惯量矩阵 $M_e, h_e$ 、`S29-R` 展开翼浮动坐标系双向刚柔耦合、动量与能量高精度守恒验证。
- **当前明确未包含**：闭环控制律（本目录默认仅开环恒力矩激励）、`4 × AAC Hyperion RW400-50` 反作用飞轮执行器及动量/力矩饱和约束、销孔/桁架接触与碰撞力学、实物模态标定与公差。
- 运行生成的 `data/`、`results/` 以及 MATLAB 导出的 `S29_*.png / .mp4` 均已由根目录 `.gitignore` 忽略，仅供本地使用。

[返回动力学说明](../README.md) · [查看机械总体与 32 分系统 BOM](../../../20_engineering/solidworks/MECHANICAL_DESIGN_OVERVIEW_CN.md) · [返回仓库首页](../../../README.md)

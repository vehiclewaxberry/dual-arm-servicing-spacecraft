# S29-R 双臂与双翼的 Chrono 独立对照

[原解析求解器](../coupled_solver/README.md) 仍保留原入口、参数、阻尼与 MATLAB 工作流。此目录增加一条独立的数值求解路径，供研究对照。先看[验证记录与适用范围](VALIDATION.md)。

模型沿用 [Lang-boo 的候选方案 229c3e62](https://github.com/Lang-boo/Space-Embodied-Robot-Complete/commit/229c3e625948eec64225c1c0ed2b49d003d79414) 中自由漂浮刚体与 ANCF 壳在同一 Chrono 系统内求解、MuJoCo 只回放的思路。这里按 S29-R 重新实现，未引入其旧整星参数、简化机械臂、演示轨迹或外部代码依赖。原解析模型和壳模型共享输入、初始正解与质量分拆约定，推进方程彼此独立。

## 牛顿收敛、连接铰和多模态耗散

[长时撤载与双求解器验证](RINGDOWN.md) 使用独立入口 `ringdown.py`。在隔离构建中显式启用单元修复，分别检验连接架和翼板阻尼、四铰等效耦合、整星复极点和非线性衰减。复现该研究时请看 [私有构建说明](native/README.md)。原 4B2T、常规对照和下述 1 秒撤载入口均不需要此补丁。

## 1 秒扭转自由衰减与网格研究

[撤载试验、网格收敛记录与限制](DECAY.md) 使用独立入口 `decay.py`。它对 A1 施加 50 ms 双向内力矩脉冲，随后比较原表阻尼的 4B2T、零阻尼对照与 Chrono 壳的自由响应。常规 `compare.py` 仍使用原有的恒力矩与无阻尼壳。切线模态复核 `torsion_modes.py` 另需 SciPy。

局部加密 16 格和 20 格的非线性自由段扭角对原梁分别相差 2.18% 和 4.13%。16 格处存在网格与材料标定误差抵消。阻尼仅匹配第一扭转频带，弯曲阻尼仍有明显差异。Chrono 用于独立研究与交叉验证，原 4B2T 继续作为主求解器。

## 运行

以下为 Linux x86-64、Python 3.11 的环境示例。使用 conda-forge 的 [Project Chrono](https://github.com/projectchrono/chrono/tree/10.0.0) 绑定。原求解器无需安装下列额外依赖。MuJoCo 仅用于回放及其测试。

```bash
conda create -n s29-chrono -c conda-forge python=3.11 pychrono=10.0.0 numpy=2.4.0 pip
conda activate s29-chrono
python -m pip install mujoco==3.12.0
cd 10_research/dynamics/chrono_reference
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m unittest discover -v
python -B compare.py --output results/main
python -B compare.py --preset calibrated_8x4 --output results/calibrated_8x4
python -B playback.py results/calibrated_8x4/comparison.npz --check --scale 20
```

动态输出要求目录尚不存在。每次运行先用原版 extract.py 对[冻结输入](../../../01_project/model_inputs/research_inputs.json)做 13 项字节数与 SHA-256 校验。在临时目录提取数据，退出即清理，不写入原求解器目录。运行完整矩阵或单独静力对照用下列命令。

```bash
mkdir -p results
python -B compare.py --preset all --output results/suite
python -B static_check.py --case ALL --output results/static.csv
python -B static_check.py --case ALL --calibrated --output results/static_calibrated.csv
```

| 动态预设 | 与标称算例的区别 |
|---|---|
| main | PREDICTED、NOMINAL、锁指、每段 4×2 单元、步长 0.5 ms。另导出原版默认阻尼轨迹 |
| rigid、rigid22 | 锁翼。分别为锁指 18 自由度、释指 22 自由度 |
| release、rest | 分别为柔翼释指、零驱动静置 50 ms |
| low、high、basic | 分别改为 LOW、HIGH 刚度档和 BASIC 质量档 |
| dt、coarse、fine | 分别改为 0.25 ms、2×2 网格、4×4 网格 |
| mass、tolerance | 分别将每道辅助边框增至 1e-6 kg、HHT 绝对容差收紧至 1e-5 |
| calibrated、calibrated_dt、calibrated_fine | 使用分段静力标定的等效壳。后两项分别将步长减半、弦向网格加倍 |
| calibrated_span、calibrated_8x4 | 标定壳 8×2 和 8×4。后者另导出原版默认阻尼轨迹 |
| calibrated_half、calibrated_dense、calibrated_release | 在标定壳 8×4 基础上，分别改为 0.25 ms、12×6 网格、释指 |

## 两条动力学路径

1. 初态沿用 SVC00，全系统静止，无重力、无外力、无姿态控制。A1 施加 0.05 N·m 内力矩持续 1 s，其余转动关节被动。四个夹指可固定或自由平移。无碰撞、工件接触、装配驱动和展开过程。
2. 原版使用每翼 4 弯 2 扭、每段 12 个梁单元的降阶方程与 RK4。为隔离材料和离散差别，配对试验仅在调用时传入零阻尼。main 和 calibrated_8x4 的 native 轨迹另用原表 ζ=0.005，计入累计耗散。未将模态阻尼比直接当作壳材料阻尼系数。
3. Chrono 从 21 刚体树出发，先扣除双翼，再扣除 14 个辅助边框的质量及一、二阶质量矩。每个边框质量 1e-7 kg，质心主惯量均为质量乘 0.01 m²。关节、基座和壳同时推进，边框连接节点位置与厚向方向。每翼由 YOKE、P1、P2、P3 组成，R0、H1、H2、H3 采用沿 Z 的转动副及弹性力矩。HHT 取 α=0，SparseLU，默认绝对容差 5e-5。拒收未收敛步。
4. 同一层矩形等效壳按各段质量确定密度，取 E=12EI/(bh³)。默认各向同性，ν=0.30。可选正交壳取 ν=0、Gxz=Gyz=E/2。calibration.py 在固定 8×4 网格上独立加载每段，按端部边框条件求使单位扭矩下转角等于 L/GJ 的正值 Gxy。随后冻结参数，动态响应不参与拟合。两种壳的泊松比也不同，改进不能全部归因于 Gxy。等效参数包含边界约束效应，不能直接用于材料选型。
5. ledger.py 以刚体质心和壳一致质量矩阵独立重建总质心、线动量、关于惯性系原点的角动量与动能。弹性能包括壳的 ANS/EAS 积分与四处铰簧每翼的储能。能量残差取 T+V+累计耗散−驱动功 相对初值的变化。自动测试含势能梯度与 Chrono 单元内力的交叉校核。

## 读数与回放

- summary.json 含配置、版本、输入摘要、收敛与守恒指标。first_peak 是 Chrono 时程的绝对峰值，second_peak 是对应解析解的绝对峰值。max_abs_diff 逐时刻取差后求绝对最大值，relative_l2 是差值序列的二范数除以解析解二范数，近零分母写 null。sensitivity.json 的第二组为对应的标称 Chrono 轨迹。
- history.csv 按列名给出单位。翼序为 NY、PY。挠度为相对机体系 C 沿 +X 的弦向平均位移，扭角按各翼外展轴右手为正。基座位移比较 C 原点，转角采用四元数最短转角，工具点按惯性系欧氏距离比较。
- comparison.npz 保存 SI 单位数据，后缀为 chrono、reference 或 native。time 为秒，y 为 45 维刚体状态，含 C 的位置、wxyz 四元数、16 个关节量及 22 个广义速度。w、phi、hinge、tcp、com、P、H、T、V、work、dissipation 为对应物理量。nodes 是每翼两条边各 17 站的惯性坐标，用于显示，未保存全壳重启动状态。
- 有图形桌面时可执行 `python -B playback.py results/calibrated_8x4/comparison.npz --view --scale 20`。按 1、2 切换 Chrono 与零阻尼解析解，P 暂停，R 重播，M 切换形变倍率。仅在机体系内放大形变。显示使用原 MJCF 关节与工具点和内存中的示意几何，调用 mj_forward，不对系统再次积分。

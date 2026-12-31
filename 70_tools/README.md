# 双臂服务航天器的动力学与控制研究工具

适用平台为 **S29-R 整星数字样机**。从两轮已保存的名义任务记录定位星体偏角和关节极值，再追到同一时刻的双臂位姿。研究方案见[动力学建模](../10_research/dynamics/README.md)和[控制对照](../10_research/control/README.md)。

## 选择工具

| 研究问题 | 入口 | 输出 |
|---|---|---|
| 整星与各分系统的质量、质心及三轴转动惯量 (`Ixx, Iyy, Izz`) 如何随双臂姿态变化 | [任意姿态质量与惯量求解](mass_inertia_calculator.py) | 无需外部下载，直接输出星体平台、左右机械臂与整星在 10 组标准姿态或任意关节角下的质量、质心、3×3 惯量矩阵与三主惯量（支持 Markdown / CSV / JSON） |
| 每轮哪个时刻偏角最大，换参考姿态后是否变化 | [分段回放](replay.py) | 每轮 17 段的采样极值、时间、CSV 行号和离线交互页 |
| 两臂的关节读数对应怎样的机体坐标 | [双臂运动学](kinematics/arm_chain.py) | 两套安装变换、各连杆位姿、夹爪滑块和名义工具中心 |
| 如何给极值时刻配图 | [按记录出图](render_pose.py) | 一张整星视图和两张同尺度的臂部局部图 |
| 如何快速复现双臂激发的自由漂浮扰动与飞轮姿控对照 | [自由漂浮演示基准](free_floating_demo.py) | 无控自由漂浮 vs. 飞轮 PD 姿控的基座偏角、动量与跟踪误差对比（需可选的 `mujoco`） |
| 同一工况下哪些方案在多个指标上有优势 | [分组比较](control/comparison.py) | 各组的非支配、被支配和未纳入算例编号 |
| 如何从外置冷盘（`F:/OrbitalTruss_VLW_Compute`）筛选达标结果合并入研究仓 | [冷盘结果筛选晋升工具](promote_f_compute_results.py) | 扫描冷盘过程计算分区，核验零硬碰撞/判据门限与文件体积/隐私红线后晋升汇总 JSON 与图表 |

## 复核回放

从仓库根目录执行。Python 3.10 及以上版本的标准库即可运行回放和运动学。仅运行合成测试无需模型。

```sh
python -B -m unittest discover -s 70_tools/tests
python -B 70_tools/mass_inertia_calculator.py --self-test
python -B 70_tools/mass_inertia_calculator.py --pose ALL --format markdown
python -B 70_tools/replay.py --root "<S29-R交付目录>"
python -B 70_tools/replay.py --root "<S29-R交付目录>" --out 70_tools/local_outputs/analysis
```

交付目录应直接含有 `INVENTORY.csv` 和 `01_model/`。模型和轨迹由数据持有人单独提供。程序复用[研究输入清单](../01_project/model_inputs/research_inputs.json)和[参考核验程序](../10_research/validation/check_reference.py)，先核对文件清单及 35 份输入的 SHA-256。程序不运行输入目录中的代码。首次导出用新目录，省略 `--out` 时只输出核验摘要。

- 打开输出目录里的 `replay.html`，可切换轮次、参考姿态和机体投影。每次显示所选极值对应的一帧，含该帧 12 个关节和四个手指滑块的读数。
- `stage_peaks.csv` 共 34 行。`cycle` 与 `stage` 保留轮次和原段号，`first_s`、`last_s` 为本段首末采样时刻。时间相对该轮开始，单位为秒。`*_csv_line` 从含表头的第 1 行起计，同值取首次。
- 两轮共 11,787 个采样点。每轮段 13 只有一个点，各段宽度不表示持续时间。不能据采样极值推断两帧之间的上界。

| 字段 | 定义 |
|---|---|
| `max_identity_deg` | 星体相对单位四元数的最短旋转角峰值，单位 ° |
| `max_cycle_start_deg` | 星体相对本轮首帧的最短旋转角峰值，单位 ° |
| `max_abs_rate_deg_s` | 12 个旋转关节角速度绝对值的段内峰值，单位 °/s |
| `min_limit_margin_deg` | 关节到两侧模型硬限位的角距取最小值，单位 °。线束、力矩、间隙需另行核对 |

**参考姿态会改变极值所在的段。** 第 2 轮相对单位姿态的峰值在段 2，相对本轮首帧的峰值在段 15。对比控制策略时固定相同定义。[两轮参考值](../10_research/validation/reference_peaks.csv)可用于交叉核对。

## 运动学和图形

[运动学模块](kinematics/arm_chain.py)读取 `B2_S29.urdf`。左右臂采用各自的安装位姿和关节角。`link_poses(angles_rad, fingers_m)` 按单臂六个弧度角、两个以米计的滑块位移求解。齐次矩阵左乘列向量，平移以米计，结果相对机体 `CUBE_R2`。`PAD_TCP_HOLD` 是名义固定工具中心。分析惯性系运动还需左乘实时机体位姿。回放中星体四元数顺序为 `w x y z`。

出图需要 NumPy 和 Matplotlib。图中 20 份 STL 只用于显示，简化后的三角面不用于碰撞、受力或质量计算。下列命令选取第二轮段 9 的关节角速度极值帧，保存到新 PNG。

```sh
python -B 70_tools/render_pose.py --root "<S29-R交付目录>" --cycle 2 --stage 9 --metric speed --png 70_tools/local_outputs/stage_09.png
```

`--metric` 还可选 `identity`、`cycle_start`、`margin`。[坐标轴与标尺](visualization/frames.py)、[显示网格与着色](visualization/mesh.py)和[视频与关键帧核对](visualization/video.py)可单独复用。仅 MP4 编码与媒体信息读取需另配 FFmpeg 和 ffprobe。绘图库缺失时，测试程序会明确跳过四项绘图测试。

## 后续控制对照

以 `70_tools` 作为模块搜索目录，在分析代码中调用下列函数。`records` 为字典列表，每条包含唯一的组内 `case_id`、`dynamics_status`、分组条件和下列两个目标值。字段名是使用示例。

```python
from control.comparison import compare

groups = compare(
    records,
    group_by=("model", "task", "initial_state", "duration_s", "limits", "reference"),
    objectives=("peak_base_angle_deg", "peak_contact_force_N"),
)
```

只在同组内比较，目标均越小越好。一个方案所有指标均不差，且至少一项严格更好，才支配另一个方案。相同指标保留并列。默认只比较 `EVALUATED`，其余编号归入 `excluded`。组内重复编号和非有限目标会报错。使用前需另行筛查任务完成、约束和安全状态。非支配结果不证明任务合格。

## 资料边界

本目录的代码和测试可与仓库中的研究输入清单、核验程序一起审阅。`local_guide.md`、`local_outputs/` 和原始仿真时程留在本机。[SolidWorks 原生装配](../20_engineering/solidworks/README.md)单独分发。回放复核不运行新的动力学仿真，不给出实物试验或飞行结论。

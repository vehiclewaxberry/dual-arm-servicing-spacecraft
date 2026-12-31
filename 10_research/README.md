# 双臂服务航天器的设计与动力学研究

**研究对象是 S29-R 整星数字样机。** 两臂各持一件工件，在自由漂浮基座上完成插装和返座。论文需要回答两个相连的问题。整星布局和接口怎样支持这项任务？在这套构型上，基座运动、关节跟踪与接触载荷分别怎样影响装配精度？

| 研究环节 | 从哪里开始 | 可得到什么 |
|---|---|---|
| 总体设计 | [构型与证据](spacecraft_design/README.md) | 从作业要求追到机构、质量和测量量，明确每项结论的适用范围 |
| 动力学建模 | [基座、双臂与工件](dynamics/README.md) · [耦合动力学求解器](dynamics/coupled_solver/README.md) | 选择系统边界和参考点，运行无 MuJoCo 依赖的 18/22 DOF 刚体与 30/34 DOF 柔性太阳翼耦合求解器 |
| 控制研究 | [分阶段对照](control/README.md) · [论文一：销孔插装九格基线](control/paper1/README_CN.md) · [论文二：10 m 级超大型桁架组装 Topo-VLW](control/paper2_megatruss_vlw/README_CN.md) | 冻结比较条件，运行双臂销孔动态闭环基线与半建成超大型空间桁架多工位组装 `Topo-VLW + SafeTruss-CBF` 评测 |
| 结果核对 | [参考记录与校验工具](validation/README.md) · [双周期接触与时序补充复验](validation/s29r_closure_verification.json) | 核对输入版本，复算两轮回放姿态峰值及腕销边缘接触/5 s 零驱动断电联锁复验记录 |

## 第一次用这套资料

先看[论文结构](../01_project/README.md)和[模型输入清单](../01_project/model_inputs/research_inputs.json)。建议先按同一参考姿态复核两轮回放，再以各轮首帧为参考重算一次。两种结果分别回答“离共同参考姿态有多远”和“本轮中机体转过多大角度”。选定定义后再比较控制方法。

原交付基准组（`105`）连续两轮名义任务的 14 项主判据通过；派生补充复验组（`129`，见 [`s29r_closure_verification.json`](validation/s29r_closure_verification.json)）在不改变整星构型与主控制律的前提下，已完成腕销边缘 27 个原超线采样点的零交体复核及回停后连续 `5.000 s`（`20,000` 拍）零指令延时断电核验（不回写原交付包）。大图谱/多随机种子原始计算时程统一存放于外置冷盘过程计算仓 `F:/OrbitalTruss_VLW_Compute`，由 [`70_tools/promote_f_compute_results.py`](../70_tools/promote_f_compute_results.py) 审核筛选合格汇总指标后合入本仓库。两轮回放无法给出任务可靠度，也不能证明实物公差或飞行性能。

# 双臂在轨服务航天器的工程模型

**S29-R 是本研究的整星设计基线。** 研究从同一套机构、质量和关节定义出发，分析双臂持件作业时的基座运动与接触载荷。已保存的两轮名义任务覆盖取件、插装、保持、退出、返座和回停。

| 准备做什么 | 入口 | 先核对什么 |
|---|---|---|
| 审阅整星机械设计、32 分系统 BOM 与关键机构 | [机械总体设计说明](solidworks/MECHANICAL_DESIGN_OVERVIEW_CN.md) · [分系统 BOM 表](solidworks/subsystem_bom_summary.csv) | 外形包络、32 分系统质量构成、停放锁与双销交接机构边界 |
| 查原生 SolidWorks 零件与装配还原步骤 | [SolidWorks 装配与尺寸](solidworks/README.md) | 选用整星包，区分父件编号、实际文件名和配合尺寸 |
| 建立动力学与控制算例 | [模型与参考工况](dynamics/README.md) | 选定同一版质量、参考系、初态和接触条件 |
| 确认拿到的文件属于本版 | [交付校验](verification/README.md) | 先查压缩包，再查模型输入和回放 |
| 设计论文中的对照实验 | [研究方法](../10_research/README.md) | 固定比较量及其单位，逐项改变控制条件 |

**在线浏览与离线下载**：机械总体包络、32 分系统 BOM 及关键机构验证摘要已在 `main` 分支直接公开（见 [机械总体设计说明](solidworks/MECHANICAL_DESIGN_OVERVIEW_CN.md)）；完整 SolidWorks 2024 整星与交接原生装配请从 [原生装配发布页 `s29-r-native-r1`](https://github.com/vehiclewaxberry/dual-arm-servicing-spacecraft/releases/tag/s29-r-native-r1) 下载，轻量动力学模型与双轮轨迹请从 [动力学数据包发布页 `s29-r-dynamics-r1`](https://github.com/vehiclewaxberry/dual-arm-servicing-spacecraft/releases/tag/s29-r-dynamics-r1) 下载。五个 AP214 STEP 交换包的校验摘要见 [交付校验](verification/README.md)。

两轮名义任务通过 14 项主判据。受力轨迹上仍有局部销槽交体，新轨迹整星分站检查未判定，到位后延时断电要求未满足。引用时应限定到相应数字工况。制造公差、地面试验和飞行条件需分别验证。

[论文与设计依据](../01_project/README.md) · [模型输入清单](../01_project/model_inputs/research_inputs.json)

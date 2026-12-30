# 12U 阶段自由漂浮动力学、刚柔耦合与控制仿真核心模块

本目录保留 12U + 单臂 B601 阶段的核心动力学与控制仿真模块源码及关键基线说明（已剔除数千份高频捕获原始转储文件与中间诊断试算副本）。

## 模块索引

| 模块类别 | 目录 | 核心用途 |
|---|---|---|
| **公共动力学库** | [common/](common/) | 自由漂浮刚体运动学、动量守恒与捕获冲量公共函数 |
| **基础物理与耦合算例** | `sim_01` – `sim_09`、`sim_11`、`sim_12` | 自由飞行、目标翻滚、单臂反作用、捕获走廊、ANCF 柔性梁、消旋预算、抓持评估与刚柔耦合动力学 |
| **物理门控具身抓取** | [sim_13_physics_gated_embodied_grasping/](sim_13_physics_gated_embodied_grasping/README.md) | 物理门控抓取评估核心源码（`src/`）、单元测试（`tests/`）、配置与基准摘要 |
| **末端跟踪与基座姿控** | [control_01_end_effector_tracking/](control_01_end_effector_tracking/README.md) · [control_02_base_attitude/](control_02_base_attitude/README.md) | 末端轨迹跟踪与自由漂浮基座姿态稳定控制器对照 |
| **R2 动力学与控制闭环** | [r2_dynamics_engineering_closure/](r2_dynamics_engineering_closure/README.md) · [r2_control_engineering_closure/](r2_control_engineering_closure/README.md) · [r2_dynamics_control_system_closure/](r2_dynamics_control_system_closure/README.md) | 12U R2 构型动力学建模、控制闭环与系统级联合验证 |
| **七模态柔性耦合认证** | [e23_r2_full_flex_coupled_recert/](e23_r2_full_flex_coupled_recert/README.md) | R2 太阳翼七模态刚柔耦合动力学复核模块 |

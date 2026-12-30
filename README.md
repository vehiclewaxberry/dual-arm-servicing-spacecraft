# 12U 服务星与单臂 B601 数字样机（2026-09 历史精简归档）

**Legacy 12U CubeSat Servicing Spacecraft & Single-Arm B601 Baseline (Curated Archive)**

> **版本提示**：本归档标签（`archive/legacy-12u-202609`）保存项目早期 **12U 立方星 + 单臂 B601** 阶段的精简定型资料，已剔除早期迭代中的二十余个中间废案目录、竞赛过程流水账、高频原始采样转储与本地代理配置。
> 若需开展现行双臂在轨装配、自由漂浮多体动力学与姿态控制研究，请直接切换至仓库主分支 **`main`（`S29-R` 400 mm 宽舱双六自由度服务航天器基线）**。

---

## 1. 归档范围与目录结构

本归档仅保留 12U + 单臂 B601 阶段已完成收敛的五类核心资产：

```text
archive/legacy-12u-202609/
├── 10_research/       # 预见式具身抓取问题树（Q1–Q6）、六层研究架构、理论图谱与领域知识库
├── 20_engineering/    # 12U 服务星 + B601 四分系统精简硬件设计包（SERVICE_STAR_HARDWARE_COMPACT_20260921）
├── 30_simulation/     # 自由漂浮单臂反作用、ANCF 刚柔耦合（E23）、物理门控抓取（Sim13）与基座姿控核心模块
├── 50_literature/     # 早期空间机器人与在轨捕获文献题录（refs.bib）及 34 篇分类精读笔记
├── 80_third_party/    # 第三方开源软件与硬件参考来源登记
├── CITATION.cff       # 引用元数据
├── LICENSE            # 原创产出使用条款与开源硬件除外声明
└── NOTICE.md          # 第三方来源与许可证说明
```

---

## 2. 核心模块快速入口

| 领域 | 入口路径 | 核心内容 |
|---|---|---|
| **四分系统硬件样机** | [20_engineering/SERVICE_STAR_HARDWARE_COMPACT_20260921/](20_engineering/SERVICE_STAR_HARDWARE_COMPACT_20260921/README.md) | 机械总装（`SERVICE_STAR_SERVICE_R6H.SLDASM` 可移植包）、KiCad 电气与线束、能源热控、推进接口 |
| **研究架构与问题树** | [10_research/](10_research/README.md) | 面向抓后可稳定性的预见式具身抓取（`Q1–Q6`）、六层架构、在轨装配过渡分析 |
| **动力学与控制仿真** | [30_simulation/](30_simulation/README.md) | 自由漂浮机械臂耦合（`sim_01..12`）、物理门控抓取核心源码（`sim_13`）、R2 动力学/控制闭环与七模态柔性重认证（`e23`） |
| **文献题录与笔记** | [50_literature/](50_literature/README.md) | `refs.bib`、`manifest.yaml` 与 34 篇空间机械臂动力学/柔顺捕获精读卡片 |
| **第三方来源说明** | [80_third_party/](80_third_party/README.md) · [NOTICE.md](NOTICE.md) | `reBot-DevArm`（`CERN-OHL-W-2.0`）、`OreSat`（`CERN-OHL-S v2`）等上游许可说明 |

---

## 3. 使用边界

1. 本归档仅记录 2026 年 9 月 12U + 单臂 B601 阶段的设计候选与数值仿真方法，**不构成现行 `S29-R` 双臂服务航天器的参数依据**；两代平台在星体构型、质量惯量与机械臂数量上均不相同，请勿混用参数。
2. `SERVICE_STAR_HARDWARE_COMPACT_20260921` 属于研究级数字样机与工程候选包，尚未完成实物装调、整星热真空/力学环境试验或飞行鉴定。

# Mosaic

面向**混合注意力大模型（Full Attention / SWA / Linear Attention & SSM）**的异构推理状态多层次存储管理（HBM–DRAM–SSD）与 SSD 耐久性（Host DWPD 与 NAND 物理磨损）优化研究仓库。

项目以产出**中英双语学术论文**为主目标，配套维护**中文技术报告（Markdown + PDF）**。总体研究探索方案保存在 [`tmp/HybridAttention_SSD_Endurance_Research_Plan.md`](tmp/HybridAttention_SSD_Endurance_Research_Plan.md)，项目约束见 [`AGENTS.md`](AGENTS.md)。

## 仓库目录结构

```text
Mosaic/
├── AGENTS.md                 # 开发、独立性、实验、评估、论文与归档约束
├── README.md                 # 项目总览与目录导航
├── simulators/MQSim/         # 独立固定的 MQSim 物理 SSD 子模块（feat/trim-support@b8a1dff）
├── datasets/                 # 本项目私有加工负载（workloads/ 忽略，manifests/ 入库；原始语料只读引用 /Tan/dataset）
├── configs/                  # 模型、负载、SSD 与策略配置（YAML/JSON/XML）
├── scripts/                  # 负载构建（build_workloads.py）、实验编排、绘图与一致性检查脚本
├── src/                      # 核心仿真器与系统原型代码（src/mosaic/）
├── results/                  # 轻量汇总指标表与图表（runs/ 与原始大数据由 Git 忽略）
├── docs/                     # 阶段 A–E 正式研究报告、方法/假设说明
│   ├── README.md             # 交付物清单与阶段追踪
│   └── tech_report/          # 中文技术报告（.md 源码与导出 .pdf）
├── paper/                    # 中英双语学术论文主目录（项目主产出）
│   ├── README.md             # 双语论文组织与构建约定（main-en / main-zh）
│   ├── figures/              # 论文出版级图表（PDF + PNG）
│   └── generated/            # 脚本自动生成的 LaTeX 表格片段（零手工抄录）
└── tmp/                      # 研究方案、handoff、审稿 review 报告与过程草稿
    └── HybridAttention_SSD_Endurance_Research_Plan.md
```

## 研究路线

- **阶段 A — 现状核查与问题规范**：核验相关论文、开源推理框架与代表性混合模型，沉淀竞争工作矩阵与可复现基线清单。
- **阶段 B — 负载表征与动机实验**：量化异构状态的生成、写入分解、生命周期、恢复锚点与重算代价。
- **阶段 C — 分层优化上界**：通过 Trace Replay 与经校准的 FTL/WAF 模型测量六层优化空间的独立与联合收益。
- **阶段 D — 机制探索与收敛**：对比候选方案、强相关工作与理想上界，收敛出核心洞察清晰的主攻系统设计。
- **阶段 E — 原型验证与论文定稿**：完成原型/仿真综合评价，产出中英双语学术论文（`paper/`）及中文技术报告（`docs/tech_report/`）。

## 关联归档

- 关键阶段性研究报告与经验证的核心数据将同步归档至 `/home10T/bzx/workspace/my_research_note/projects/mosaic/`。

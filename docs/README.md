# 研究文档与交付物索引

本目录用于沉淀研究全过程的核验记录与阶段性 Markdown 报告，对应 [`HybridAttention_SSD_Endurance_Research_Plan.md`](../HybridAttention_SSD_Endurance_Research_Plan.md) 第 6、7、9 节。

## 目录分工

- `literature/`：论文原文核验、开源推理框架（SGLang / vLLM / LMCache 等）机制剖析与相关工作对比矩阵。
- `reports/`：阶段性研究交付报告（现状、动机实验、优化上界、候选方案、收敛建议）。

## 阶段交付物追踪

| 阶段 | 交付物 | 规划路径 | 状态 |
|---|---|---|---|
| 阶段 A | 1. 研究现状与竞争工作报告 | `docs/reports/01_state_of_the_art.md` | 待开始 |
| 阶段 B | 2. 负载表征与动机实验报告 | `docs/reports/02_motivation_study.md` | 待开始 |
| 阶段 C | 3. 六层优化空间与上界分析报告 | `docs/reports/03_optimization_bounds.md` | 待开始 |
| 阶段 D | 4. 候选技术方案对比文档 | `docs/reports/04_design_candidates.md` | 待开始 |
| 阶段 D/E | 5. 研究收敛建议与原型评测计划 | `docs/reports/05_convergence_proposal.md` | 待开始 |

## 调研记录原则

- 所有外部论文与系统数据必须基于可核验原文或源码；未找到可靠来源的条目显式标注为**未验证**。
- 区分已证实事实、模拟假设与待验证问题，负结果与反例同样保留。

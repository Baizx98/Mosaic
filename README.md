# Mosaic

面向**混合注意力大模型（Full Attention / SWA / Linear Attention & SSM）**的异构推理状态多层次存储管理（HBM–DRAM–SSD）与 SSD 耐久性（Host DWPD & NAND 物理磨损）优化研究项目。

项目最终产出目标为**学术论文**与**技术报告**，总体探索任务书见 [`HybridAttention_SSD_Endurance_Research_Plan.md`](./HybridAttention_SSD_Endurance_Research_Plan.md)。

## 目录结构（第一阶段精简版）

```text
Mosaic/
├── HybridAttention_SSD_Endurance_Research_Plan.md  # 总体研究探索方案
├── README.md                                       # 项目总览与目录导航
├── docs/                                           # 阶段性研究报告与文献核验
│   ├── README.md                                   # 交付物清单与文献调研进度
│   ├── literature/                                 # 相关论文/框架核验笔记与对比矩阵
│   └── reports/                                    # 动机实验、优化上界与方案收敛报告
├── experiments/                                    # 负载表征、仿真与评测实验
│   ├── README.md                                   # 统一评估口径与实验复现规范
│   ├── configs/                                    # 模型、负载与存储层级配置
│   ├── scripts/                                    # 采集、Trace Replay 与分析脚本
│   └── results/                                    # 轻量汇总表与图表（原始大文件不入库）
├── src/                                            # 仿真器与系统原型核心代码（阶段 C–E 逐步演进）
└── writing/                                        # 最终写作产出
    ├── paper/                                      # 学术论文手稿与投稿材料
    └── tech_report/                                # 完整技术报告与实验附录
```

## 研究路线

1. **阶段 A — 现状核查与问题规范**：核验相关论文、开源推理框架与代表性混合模型，沉淀竞争工作矩阵与可复现基线清单。
2. **阶段 B — 负载表征与动机实验**：分析多类混合架构与纯 Full Attention 的状态生成、写入分解、生命周期、恢复锚点与重算代价。
3. **阶段 C — 分层优化上界**：通过 Trace Replay 与经校准的 FTL/WAF 模型量化六层优化空间的独立与联合收益。
4. **阶段 D — 机制探索与收敛**：对比候选方案、强相关工作与理想上界，收敛出核心洞察清晰的主攻设计。
5. **阶段 E — 系统原型与综合评价**：在推理框架与真实/仿真存储环境中完成端到端验证，并收敛为论文与技术报告。

## 协作与版本控制约定

- 详细调研、实验分析与阶段总结统一沉淀为 `docs/` 下的 Markdown 文件。
- 所有实验结果保留可复现配置、脚本与数据来源；未验证机制标注为假设，负结果同样记录。
- 原始大尺寸 trace、模型权重、运行缓存及临时构建产物均通过 `.gitignore` 排除，保持仓库轻量整洁。

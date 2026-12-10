# 实验目录与统一评估口径

本目录组织负载表征、Trace Replay、FTL/WAF 仿真及原型评测脚本，遵循 [`HybridAttention_SSD_Endurance_Research_Plan.md`](../HybridAttention_SSD_Endurance_Research_Plan.md) 第 8 节的统一评估规范。

## 目录分工

- `configs/`：模型架构参数、负载分布、HBM/DRAM/SSD 容量与策略配置（YAML/JSON）。
- `scripts/`：实验驱动、数据处理、Trace Replay 与绘图脚本。
- `results/`：轻量结构化汇总表（CSV/JSON）及论文/报告图表；大体积原始 trace 与日志放在被忽略的路径中，不提交至 Git。

## 统一评估指标

| 维度 | 核心指标 |
|---|---|
| 主机写入 | Host Writes/day、实际 Host DWPD、各状态类型写入占比、单位服务 token / 请求写入量 |
| 物理磨损 | NAND Physical Writes、设备 WAF（`NAND Writes / Host Writes`）、GC 搬迁量、擦除分布（若可得） |
| 缓存有效性 | 有效连续前缀命中长度、跳过 Prefill 计算量、恢复锚点命中率、无效写入比例 |
| 服务性能 | TTFT（P50/P95/P99）、吞吐、TPOT、重算量、恢复时延 |
| 系统成本 | HBM/DRAM/SSD 容量占用、元数据开销、额外计算与搬运开销 |
| 正确性 | 默认精确恢复（区分数学等价与逐比特一致）；有损/近似方案单独报告质量误差 |

## 公平对比约束

- 同组对比固定模型、请求负载、容量预算与 SLO 约束；同时报告按时间与按完成请求/服务 token 归一化的写入量。
- 严格区分 Host DWPD 与 NAND 物理磨损，不重复计入厂商额定 Host TBW 中已隐含的 WAF。

# Phase D+ 可信度审计报告（Credibility & Correctness Audit）

> 审计日期：2026-12-12（北京时间）
> 审计对象：`/home10T/bzx/workspace/Mosaic`（提交 `3058750`：`src/mosaic/simulator.py`、`src/mosaic/mqsim_runner.py`、`scripts/build_workloads.py`、`scripts/phaseD_evaluate_candidates.py`）
> 审计脚本与原始证据：[`scripts/phaseDplus_audit.py`](../scripts/phaseDplus_audit.py)、[`results/phaseDplus/audit_reblocking.csv`](../results/phaseDplus/audit_reblocking.csv)、[`results/phaseDplus/audit_simulator_bugs.json`](../results/phaseDplus/audit_simulator_bugs.json)。

---

## 审计总览：发现的 6 项实质性问题及严重等级

本次代码级与数据级逐项审计暴露了 Phase A–D 中的 **4 项高严重度缺陷（P0）** 和 **2 项中严重度缺陷（P1）**，必须在进入任何论文写作前全部根除：

| 编号 | 审计维度 | 严重度 | 实证发现（零美化） | 根治方案 |
|---|---|---|---|---|
| **A1** | **尾块偏移是否受 Reblocking 影响** | **P0** | **部分证实为分块伪影，但真实非追加回退确实存在！** Weka 原生 `B=64` 下 `exact_end = 92.96%`、`internal = 7.04%`；此前 64→256 合并保留未满尾块（`keep_partial`）人为制造了 `71.92%` 的 `bs=1`（接近理论 $3/4=75\%$）！改用标准完整块（`complete_only`）后，Weka `B=256` 为 `exact_end=95.60% / internal=4.40%`，ServeGen 为 `exact_end=100%`。**但**在第三方真实 1-token 粒度编程轨迹 **TraceLab Syfi Coding（651,768 次真实轮次转移，零重分块）** 上，`exact_prev_in` 仅 **`0.61%`**，**`57.03%`** 回退 `1–256 tokens`、**`32.20%`** 回退 `>256 tokens`！ | 全面改用 `complete_only` 标准块构建 Weka/ServeGen，新增原生 `B=64` Weka 与真实 `TraceLab Syfi Coding` 跨语料/多粒度验证；将层 ① 从 `L/L-1` 升级为**通用稳定恢复边界感知自适应物化**（覆盖部分块封口、可变后缀回退与深层分叉）。 |
| **A2** | **MQSim LBA 分配器地址覆盖** | **P0** | **确认存在严重活页重叠覆盖 Bug！** `_ScaledLBAAllocator` 按对象尺寸分桶 `free_lists[sc]` 且无区间合并，当不同尺寸对象（5 MiB Full KV vs 61.4 MiB Ckpt）碎片化触发回绕时，直接覆盖活跃对象 LBA：`audit_q36_mosaic` 出现 **`1,905 / 46,343 (4.1%)`** 次跨尺寸重叠覆盖，`audit_q36_l0` 出现 **`19,568 / 146,349 (13.4%)`** 次！此前 Phase C/D 的 MQSim WAF 结论受此污染，必须作废重测。 | 替换为**严格无重叠、支持区间合并与自由页/块位图校验的 `OverlapFreeExtentAllocator`**，每次 `WRITE` 强制断言零活跃 LBA 区间重叠；并修复 `mqsim_runner.py` 依赖追踪以按精确 LBA 区间检测读写冲突，全部重跑 MQSim WAF 校验！ |
| **A3** | **恢复集合加载期间的状态有效性（Mid-Load Eviction）** | **P0** | **确认存在加载期自驱逐 Bug！** `touch_for_recovery` 按块循环加载 `[0..eff_hit)` 时未对当前请求的恢复集合加 Pin 保护，长上下文或紧 HBM/DRAM 下后加载的块可能把**同一请求刚加载的前缀块或锚点**驱逐出 HBM/DRAM。 | 在仿真器引入显式请求级 **`pinned_keys`**（保护当前请求的完整恢复集合 `[0..eff_hit)` + 恢复锚点/SWA 窗口直至 Prefill 完成），并用单元测试强制校验加载期零自驱逐不变量。 |
| **A4** | **No-Orphan 与前缀闭合是否真正成立** | **P0** | **确认旧版仅是软启发式，未真正闭环！** 旧版 `mosaic_liveness` 在 DRAM 淘汰和 SSD 淘汰阶段仍逐对象独立 LRU 决策：紧 SSD（32 GiB）下出现 `4.38%` 孤儿 Full KV，且 SSD LRU 淘汰可能拆断父块留下孤儿后代或留下无锚点 Full KV 尾部。 | 实现**原子恢复集合（Atomic Recovery-Set）联合准入与前缀闭合保持的 SSD 驱逐**：(1) 只有当整组恢复集合（所需未落盘祖先 Full KV + 锚点 EFS）的边际收益/成本过阈时才原子共落盘；(2) SSD 驱逐遵循**自底向上叶子优先（Bottom-Up Leaf/Anchor-First）**，严格保持 `SSD Prefix Closure = 0 违例` 与 `SSD Anchor Completeness`（运行期不变量断言核查）。 |
| **A5** | **Checkpoint 物化合法性** | **P1** | 检查确认：旧版在 `eff_hit == n_blk` 或 `primary = full_path[-2] < eff_hit` 时未显式校验“仅能物化本次前向新计算区间 `[eff_hit..n_blk)` 或已驻留 HBM 的边界”。特别地，离线 `branch_oracle` 与因果策略均须严格遵守**前向计算因果律**：只能在本次前向实际经过的 `[eff_hit..n_blk)` 区间物化新 checkpoint/SWA（或零成本复用 HBM 中当前正好驻留的边界）。 | 在 `simulator.py` 加入严格物化合法性断言：所有新创建的非已驻留 `Ckpt`/`SWA` 节点索引必须满足 `eff_hit <= idx < n_blk`。 |
| **A6** | **竞争基线忠实度不足** | **P1** | 旧版中 `HiState_Style` 被硬设 `every_4blk`（原论文采用**自适应间隔控制 + 轨迹级 checkpoint 稀疏化/回收**）；`Marconi_Ext` 未实现原论文核心的 **FLOPs/byte 效用驱逐（GDSF/Utility Eviction）**；`Gandalf_Style` 在 Gemma-4 上未测试带前沿 SWA 的公平配置；`SARIA_Style` 未在相同层 ① 物化基础上做公平对照。 | 忠实重构 4 大外部基线：(1) `HiState`（自适应间隔 $\propto \sqrt{\text{ckpt\_cost}/\text{recompute\_rate}}$ + 轨迹稀疏化回收）；(2) `Marconi`（真实 FLOPs/byte 效用驱逐与选择性准入）；(3) `Gandalf`（类型感知写过滤 + 公平前端物化对照）；(4) `SARIA`（DRAM 淘汰计数/二次复用过滤 + 惰性部分提升），并在**同前端（Apples-to-Apples）**与**原论文默认前端**双口径下对比！ |

---

## 详细证据附表：多粒度与跨语料尾块偏移审计（Audit 1）

| 语料 | 块粒度 $B$ (tok) | 尾块处理方式 | `exact_end` 占比 | `internal` 占比 | `bs=0` | `bs=1` | `bs=2` | `bs≥3` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Weka 原生 | 64 | `native_raw` | **92.96%** | **7.04%** | 92.83% | 2.39% | 0.06% | **4.72%** |
| Weka 重分块 | 128 | `keep_partial` | 48.03% | 51.97% | 47.20% | 48.14% | 1.01% | 3.66% |
| Weka 重分块 | 128 | `complete_only` | **94.69%** | **5.31%** | 94.26% | 1.58% | 0.77% | 3.39% |
| Weka 重分块 | 256 | `keep_partial` | 26.05% | 73.95% | 23.91% | 71.92% | 1.51% | 2.66% |
| Weka 重分块 | 256 | `complete_only` | **95.60%** | **4.40%** | 95.05% | 2.02% | 1.41% | 1.51% |
| Weka 重分块 | 512 | `complete_only` | **96.81%** | **3.19%** | 96.02% | 2.58% | 0.12% | 1.28% |
| ServeGen Token | 16–512 | `keep_partial` | 0.0%–5.85% | 94.2%–100% | — | 94.2%–100% | 0% | 0% |
| ServeGen Token | 16–512 | `complete_only` | **100.00%** | **0.00%** | 100% | 0% | 0% | 0% |
| **TraceLab Syfi Coding** | **1 (原生 token)** | **零分块真实测量** | **0.61%** (+10.16% 含输出) | **89.23%** | — | **43.76% (1–64t)** | **13.28% (65–256t)** | **32.20% (>256t)** |

> **关键方法学结论**：
> 1. 任何保留未封口部分尾块的 chunk 哈希都会以 $(B-1)/B$ 概率产生伪 `bs=1` 偏移；标准引擎（vLLM/SGLang/LMCache）在完整块边界封口（`complete_only`）时，纯追加对话（ServeGen）无内部回退，Weka 存在 4.4%–7.0% 真实分支/回退，而真实复杂编程代理（TraceLab Syfi Coding，65.2 万次轮次）存在 **89.2% 的真实非追加提示词后缀变更与深层编辑回退**！
> 2. 因此，后续所有实验彻底淘汰 `keep_partial` 伪影，采用 **`complete_only` Weka（`B=256` 及原生 `B=64`）+ `complete_only` ServeGen + 真实 `TraceLab Syfi Coding`** 多语料、多粒度矩阵。

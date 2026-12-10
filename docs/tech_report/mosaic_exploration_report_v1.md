# Mosaic 阶段性技术报告（v1）：异构注意力状态多级存储与 SSD 耐久性探索

> **项目仓库**：`/home10T/bzx/workspace/Mosaic`（`main@da9e380`）
> **任务书**：[`tmp/HybridAttention_SSD_Endurance_Research_Plan.md`](../../tmp/HybridAttention_SSD_Endurance_Research_Plan.md)
> **日期**：2026-12-10（北京时间）
> **目标定位**：本报告汇总阶段 A–D 的全部实证调研、负载表征、六层上界拆解、真实 `MQSim` 物理 TLC WAF 验证及零重叠盲测结果，作为后续中英双语顶会论文（`paper/`）与阶段 E 原型实现的统一技术底座。

---

## 执行摘要

面向混合注意力大模型（Full Attention + Linear/SSM 及 Full Attention + Sliding Window Attention）在多轮对话与 Agentic 负载下的 HBM–DRAM–SSD 三级前缀缓存，本项目围绕“异构状态演化、联合恢复依赖与物理失效规律能否带来新的 SSD 耐久性优化空间”展开系统实证探索。基于本地 3 款真实同量级生产模型（`Qwen3.6-35B-A3B`、`Gemma-4-26B-A4B`、纯 Full 对照 `Qwen3-30B-A3B`）、1 个三模态敏感性模型（`TriModal-35B`）、5 组真实生产轨迹（含 80 会话严格零重叠盲测集 `agent_blind_holdout`）以及**未修改 `MQSim` 全 TLC 物理仿真**，核心结论如下：

1. **反直觉瓶颈证实（阶段 A–B）**：混合注意力虽缩小 HBM 驻留，但在常规前缀缓存持久化下反而制造严重 SSD 写入灾难——在 `Qwen3.6-35B` 上单个 GatedDeltaNet 递归 checkpoint 达 **61.41 MiB**（等效 3,144 tokens Full KV），且真实 Agent 轨迹 **74.7%–75.7%** 的前缀命中因尾块未封口哈希偏移而回退 1 块（`L-1`），迫使细粒度 checkpointing 将 6 小时写入推高至 **3,444–10,003 GiB**（最高反超纯 Full 对照 **2.77×**）；在 `Gemma-4-26B` 上 SWA KV 密度高达 Full KV 的 **20×**（`200 KiB/tok`），全块持久化导致 **7,908–14,085 GiB** 写入（反超纯 Full **2.2×–2.7×**），其中 **83.7%–88.9%** 为从未被未来恢复窗口引用的历史死重。
2. **第一性原理统一抽象（瞬态前沿状态 EFS）**：Linear/SSM Recurrent Checkpoint（61.4 MiB）与 SWA Trailing Window（200 MiB）在生命周期演化上高度同构——均为大体积、前沿绑定、轮次高频替代（中位轮间间隔仅 `5.1–10.7 s`，91%–94% 封口 checkpoint 在 60 s 内寿命终结）、与小体积只追加的 Full KV 呈 **AND 互补恢复依赖** 且同路径历史锚点呈 **OR 可替代关系**。
3. **诚实的物理 WAF 裁决与架构剪枝（阶段 C）**：在 `224 GiB` 全 TLC 稳态非重复 `MQSim` 物理回放中，清洁日志式顺序淘汰的单流 TLC 设备 WAF 已低至 **`1.004×–1.031×`**；反而是乱序中段主动 TRIM 破坏顺序性使 WAF 升至 `1.246×`，强行开设 4 流 FDP 吞噬 Plane OP 块使 WAF 恶化至 `1.434×`。因此果断**不将 FDP/ZNS 多流硬件布局作为核心贡献**，将主攻战场收敛于**纯软件、零硬件改造、任意商用 NVMe SSD 即可落地的层 ① + ③ + ④ 协同机制**。
4. **全面碾压强竞争工作与零重叠盲测验证（阶段 D）**：推荐主方案 **`Mosaic-Full`**（自适应封口边界 + 前缀树祖先 DRAM 原地版本覆盖吸收 + 拓扑存活无孤儿恢复集合准入 + 日志式 TLC 落盘）在严格 100% 精确恢复与保持等效/更高 Prefill 算力节省的前提下：
   - **`Qwen3.6-35B`（Full+Linear）**：主负载与零重叠盲测集上实现 **6.9×–10.2× Host DWPD 降幅**（耐久优先档 `Mosaic-Eco` 达 **8.5×–13.2×**），实测盲测物理 **NAND DWPD 从 `90.50 → 10.71`（8.45×↓，`Eco` 为 `8.82` / 10.26×↓）**，物理块擦除数削减 **14.6×–20.6×**，且命中率（`93.9%`）高于 `Naive`（`92.6%`）、`HiState`（`93.0%`）和 `SARIA`（`93.7%`）；在紧 DRAM（`8–16 GiB`）压测中正面击穿 `Gandalf` 的 **15%–22% 孤儿 Full KV 断崖**（命中率反超 **+9.7 至 +14.5 pp** 且写入更低）。
   - **`Gemma-4-26B`（Full+SWA）**：100% 精确恢复实现 **45×–58× Host DWPD 降幅**，实测盲测物理 **NAND DWPD 从 `407.10 → 4.80`（84.8×↓，`Eco` 达 `4.33` / 94.0×↓）**，精确命中率反超 Naive **+5.5 pp**，性能直逼有损 `Bounded Replay`（仅差 1.2×）而零质量误差。
   - **`TriModal-35B`（Full+SWA+Linear）**：实现 **29×–43× Host DWPD 降幅**。

---

## 1. 相关工作核验与差异定位（阶段 A）

详细文献核验表见 [`docs/phaseA_state_of_the_art.md`](../phaseA_state_of_the_art.md)。核心竞争格局总结如下：

| 相关工作 | 核验来源 | 架构覆盖 | 核心局限（Mosaic 突破点） |
|---|---|---|---|
| **Marconi** | `arXiv:2411.19379` | Full+SSM | 仅 GPU HBM 缓存；无 DRAM–SSD 持久化与耐久性建模 |
| **HiState** | `arXiv:2610.41508` | Full+Recurrent | 将历史 checkpoint 卸载至 SSD 降 TTFT，但无 DWPD 预算控制，在盲测集上造成 `80.58 NAND DWPD` 写入风暴 |
| **Gandalf** | `arXiv:2610.30791` | Hybrid Attention | 按注意力类型粗粒度过滤 Linear 状态写盘；紧 DRAM（8–16G）下触发 **15%–22% 孤儿 Full KV 断崖**；未解决 SWA 历史死重（Gemma-4 仅降 1.1×） |
| **PrefixChain** | `arXiv:2611.40264` | Full+Linear | 有损低秩 I/P 帧压缩（需离线 head 敏感度标定），聚焦显存/DRAM 容量，未覆盖 SSD DWPD/WAF 与 SWA |
| **SARIA / LifeKV / Everglint / PrefixCast** | `arXiv:2610.31169` / IISWC / 内部基线 | 纯 Full Attention | 假设均质可切片 KV；未处理不可回退的 EFS 版本替代与 AND/OR 恢复集合依赖 |
| **DeepSeek-V4.1-Flash Bounded Replay** | DeepSeek 技术资料 | Full+SWA（$W=128$） | 有损近似恢复（堆叠多层 SWA 精确感受野可达 $L\times W$），仅适用特定感受野快速衰减模型 |

---

## 2. 真实模型状态剖析与动机实证（阶段 B）

完整数据与脚本见 [`docs/phaseB_motivation_study.md`](../phaseB_motivation_study.md) 与 [`results/phaseB/`](../../results/phaseB/)。

- **真实模型状态量级（源自本地 `/Tan/model/*/config.json`）**：
  - `Qwen3-30B-A3B`（48 Full）：`96 KiB/tok`（24 MiB/块）。
  - `Qwen3.6-35B-A3B`（10 Full + 30 GatedDeltaNet）：Full KV `20 KiB/tok`（5 MiB/块），单次 Recurrent+Conv Checkpoint **`61.41 MiB`**（60 MiB FP32 + 1.41 MiB BF16 = 等效 **3,144 tokens** Full KV）。
  - `Gemma-4-26B-A4B`（5 Full `k_eq_v=true` + 25 SWA $W=1024$）：Full KV `10 KiB/tok`（2.5 MiB/块），SWA KV **`200 KiB/tok`**（50 MiB/块，满窗口 `200 MiB`）。
- **核心实证发现**：
  1. **尾块哈希偏移**：Agentic 轨迹（`agent_coding`、`agent_subagent`）中 **74.7%–75.7%** 的命中落在内部节点，其中 **73.1%–77.4%** 恰好回退 1 块（`L-1`）；尾块 $L$ checkpoint 永不复用率高达 **78.7%–79.8%**，改放封口块 `L-1` 后单点精确命中率立即跃升至 **70.6%–72.8%**，且 **93.9%–94.1%** 的封口 checkpoint 在 **60 秒内**结束全部有效生命。
  2. **SWA 历史死重与低重叠率**：每轮中位增量 `7–9 块` > `W=4 块`，相邻轮窗口重叠率仅 `11.4%–16.6%`，**83.7%–88.9%** 的唯一 SWA 块永不进入未来恢复窗口。

![动机实验：写入分解](../../results/figures/fig_b1_write_breakdown.png)

![动机实验：Checkpoint 演化与 DRAM 吸收](../../results/figures/fig_b2_checkpoint_evolution_dram_absorption.png)

---

## 3. 六层优化上界与真实 MQSim 物理 WAF 验证（阶段 C）

完整结果见 [`docs/phaseC_optimization_bounds.md`](../phaseC_optimization_bounds.md) 与 [`results/phaseC/`](../../results/phaseC/)。

- **层 ① × 层 ③ 正协同效应**：单独开启 DRAM 吸收仅降写 `1.11×–1.17×`，但与封口边界 / SWA 前沿物化协同后，`Qwen3.6` 达 **3.71×**、`Gemma-4` 达 **19.6×**，精确命中率持平或反超基线。
- **真实 `MQSim` 物理裁决**：在 `224 GiB` 全 TLC（OP=22.2%，无重复 6h 回放）上，清洁日志式单流覆盖的设备 WAF 已为 **`1.004×–1.031×`**；中段乱序主动 TRIM 引发打孔将 WAF 推高至 `1.246×`，4 流 FDP 因预占 Plane 开放前沿消耗 OP 反而恶化至 `1.434×`。因此明确收敛为**纯软件、零 FDP/ZNS 硬件依赖方案**。

![阶段 C：六层写入瀑布图](../../results/figures/fig_c1_layer_waterfall.png)

![阶段 C：真实 MQSim 物理 WAF 与 NAND DWPD](../../results/figures/fig_c3_mqsim_physical_waf.png)

---

## 4. Mosaic 核心设计、强基线对比与盲测验证（阶段 D）

完整对比见 [`docs/phaseD_design_and_convergence.md`](../phaseD_design_and_convergence.md) 与 [`results/phaseD/`](../../results/phaseD/)。

### 4.1 `Mosaic-Full` 三联纯软件核心机制

1. **每前缀树自适应封口边界与前沿去重物化（层 ①+②）**：针对每棵前缀树因果统计 `backstep-1` 与 `exact-tail` 命中频率，自动在 `L-1`（Agentic）与 `L`（Chat）之间定位主 checkpoint 边界，辅以稀疏安全锚点（$\Delta_{\text{safe}}=32$ 块）；对 SWA 仅物化并去重当前活跃边界的 $W$-块前沿窗口。
2. **无 `affinity_id` 的前缀树祖先 DRAM 原地版本覆盖吸收（层 ③）**：当请求消费前缀树中某祖先节点的 EFS 并沿非分叉链单调延伸时，直接在 DRAM/HBM 中原地淘汰并释放被取代的脏祖先 EFS（Recurrent Checkpoint 或过期 SWA 块），令 90%+ 线性中间版本永不触盘。
3. **拓扑存活感知的无孤儿恢复集合准入与日志式落盘（层 ④）**：在 DRAM 淘汰瞬间，利用纯因果前缀树时间戳与拓扑信号剔除**旁路死分支**（树活跃但该支路冷超时）与**已完结冷会话**（整树超时且非共享主干）；对存活分支强制执行 **No-Orphan 规则**（有 SSD Full KV 必保至少一个间隔 $\ge \Delta_{\text{anchor}}$ 的 SSD 锚点），并在商用单流 TLC 上保持日志式顺序落盘（`WAF ≈ 1.00×–1.03×`）。

### 4.2 关键实证图表

![阶段 D：帕累托前沿对比](../../results/figures/fig_d1_competitor_pareto.png)

![阶段 D：紧 DRAM 下 Gandalf 孤儿 KV 断崖对比](../../results/figures/fig_d2_gandalf_orphan_stress.png)

![阶段 D：零重叠盲测与真实 MQSim 物理 NAND DWPD](../../results/figures/fig_d3_holdout_and_mqsim_nand.png)

---

## 5. 局限性、风险与阶段 E 推进路线

- **当前边界透明披露**：本阶段 Prefill/Replay 算力节省基于解析 FLOPs 模型，尚未替换成本地 GPU 实测延迟；`MQSim` 物理仿真采用标准 1:128 几何缩放以匹配全 TLC 稳态容量比。
- **阶段 E 行动清单**：
  1. 在本机 RTX A6000 / L40S 上实测 `Qwen3.6-35B-A3B` 与 `Gemma-4-26B-A4B` 的真实 Prefill/Replay 时延及 NVMe 读取时延，补齐端到端 TTFT（P50/P95/P99）闭环；
  2. 在 SGLang Unified Radix Cache / vLLM Hybrid KV Manager 中实现轻量级 Mosaic 控制面原型，实测 CPU/内存元数据开销；
  3. 正式启动 `paper/` 中英双语顶会论文撰写（自动导表 + 矢量图表 + 自动化一致性审计）。

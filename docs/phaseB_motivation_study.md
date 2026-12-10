# 阶段 B：异构注意力负载表征与动机实验报告

> 对应任务书：`tmp/HybridAttention_SSD_Endurance_Research_Plan.md` §3、§7（阶段 B）、§9（交付物 2）。
> 可复现脚本：[`scripts/phaseB_characterize.py`](../scripts/phaseB_characterize.py)；数据产物：[`results/phaseB/`](../results/phaseB/)；图表：[`results/figures/fig_b1_write_breakdown.png`](../results/figures/fig_b1_write_breakdown.png)、[`fig_b2_checkpoint_evolution_dram_absorption.png`](../results/figures/fig_b2_checkpoint_evolution_dram_absorption.png)、[`fig_b3_lifetime_coinvalidation.png`](../results/figures/fig_b3_lifetime_coinvalidation.png)。

---

## 1. 实验设置与数据来源

- **真实生产负载（均为 6 小时墙钟窗口，$B = 256$ token/块）**：
  1. `agent_coding`：80 个 Weka Claude Code 会话，9,085 请求，3.44M 块访问，154,248 唯一块（理想前缀命中率 95.52%）。
  2. `agent_subagent`：60 个 Weka 高扇出多子 Agent 会话，7,460 请求，2.80M 块访问，146,083 唯一块（理想命中率 94.79%）。
  3. `agent_chat_mixed`：60 个 Weka + 1,200 个 ServeGen 多轮对话，10,454 请求，2.85M 块访问，181,769 唯一块（理想命中率 93.62%）。
  4. `agent_chat_balanced`：8 个 Weka + 1,333 个 ServeGen 对话（Chat 占比 ~41%），5,131 请求，552K 块访问，97,147 唯一块（理想命中率 82.40%）。
- **对比模型（均源自本地 `/Tan/model/*/config.json`，另附 1 个参数化三模态敏感性配置）**：
  - `Qwen3-30B-A3B`（纯 Full 对照）：Full KV `96 KiB/tok`（`24.0 MiB/块`）。
  - `Qwen3.6-35B-A3B`（Full + Linear/GatedDeltaNet）：Full KV `20 KiB/tok`（`5.0 MiB/块`），Recurrent + ShortConv Checkpoint **`61.41 MiB/个`**。
  - `Gemma-4-26B-A4B`（Full + SWA，$W=1024$ tok = 4 块）：Full KV `10 KiB/tok`（`k_eq_v=true`），SWA KV **`200 KiB/tok`**（`50.0 MiB/块`，满窗口 `200.0 MiB`）。
  - `TriModal-35B`（参数化敏感性配置）：Full `10 KiB/tok` + SWA `120 KiB/tok` + Linear `40.94 MiB/ckpt`。

---

## 2. 核心发现与对任务书 §3 五个假设的实证裁决

### 2.1 写入来源分解：混合注意力在哪些配置下反而导致更严重的 SSD 写入？（裁决问题 1）

**结论：部分支持且边界清晰——混合注意力并不天然加剧 SSD 写入，但在现有推理引擎的典型持久化方式（细粒度 Recurrent Checkpointing 或全路径块去重 SWA 持久化）下，Host Writes 会被非 Full 状态彻底主导，甚至反超同量级纯 Full Attention 模型 2.2×–2.8×！**

| 负载 | 模型 | 持久化策略 | Full KV (GiB) | 非 Full 状态 (GiB) | 总 Host 写入 (GiB / 6h) | 非 Full 占比 | 单位服务 token 写入 (KiB/tok) | 等效 1 TiB SSD Host DWPD |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `agent_coding` | `Qwen3-30B` (纯 Full) | Dedup-FullKV | 3,615.2 | 0.0 | **3,615.2** | 0.0% | 4.303 | 14.12 |
| `agent_coding` | `Qwen3.6-35B` (Full+Lin) | PerTurn-Ckpt | 753.2 | 544.8 | **1,298.0** | 42.0% | 1.545 | 5.07 |
| `agent_coding` | `Qwen3.6-35B` (Full+Lin) | Every16Blk-Ckpt | 753.2 | 1,053.8 | **1,807.0** | 58.3% | 2.151 | 7.06 |
| `agent_coding` | `Qwen3.6-35B` (Full+Lin) | Every4Blk-Ckpt | 753.2 | 2,691.1 | **3,444.3** | 78.1% | 4.100 | 13.45 |
| `agent_coding` | `Qwen3.6-35B` (Full+Lin) | Every1Blk-Ckpt | 753.2 | 9,249.8 | **10,003.0** | **92.5%** | **11.907** | **39.07** |
| `agent_coding` | `Qwen3.6-35B` (Full+Lin) | BranchOnly-Oracle | 753.2 | 7.5 | **760.7** | 1.0% | 0.905 | 2.97 |
| `agent_coding` | `Gemma-4-26B` (Full+SWA) | Dedup-AllBlocks-SWA | 376.6 | 7,531.6 | **7,908.2** | **95.2%** | **9.413** | **30.89** |
| `agent_coding` | `Gemma-4-26B` (Full+SWA) | Snapshot-PerTurn-SWA | 376.6 | 1,766.7 | **2,143.3** | 82.4% | 2.551 | 8.37 |
| `agent_coding` | `Gemma-4-26B` (Full+SWA) | UsefulBoundary-Oracle | 376.6 | 1,231.1 | **1,607.7** | 76.6% | 1.914 | 6.28 |
| `agent_coding` | `Gemma-4-26B` (Full+SWA) | BoundedReplay (Approx) | 376.6 | 0.0 | **376.6** | 0.0% | 0.448 | 1.47 |
| `agent_chat_mixed` | `Qwen3-30B` (纯 Full) | Dedup-FullKV | 4,260.2 | 0.0 | **4,260.2** | 0.0% | 6.121 | 16.64 |
| `agent_chat_mixed` | `Qwen3.6-35B` (Full+Lin) | Every4Blk / Every1Blk | 887.5 | 3,145.5 / 10,900.1 | **4,033.0 / 11,787.7** | 78.0% / 92.5% | 5.795 / 16.937 | 15.75 / 46.05 |
| `agent_chat_mixed` | `Gemma-4-26B` (Full+SWA) | Dedup-AllBlocks-SWA | 443.8 | 8,875.4 | **9,319.2** | **95.2%** | **13.390** | **36.40** |

**关键证据拆解**：
1. **Full+Linear 模型（`Qwen3.6-35B-A3B`）的“细粒度陷阱”**：若仅在每轮保存 1 个 checkpoint（`PerTurn-Ckpt`），总写入（1,298 GiB）低于纯 Full 对照（3,615 GiB），但 Linear 仍占 **42.0%**；然而如下节实证所示，**单纯在请求尾块 $L$ 处建 checkpoint 会因尾块哈希偏移导致 ~75% 命中失败**！一旦系统为捕获内部回溯点而加密 checkpoint 间隔（如 HiState/均匀块策略的每 4 块或每 1 块），Linear 写入迅速飙升至 **2,691–9,250 GiB（占比 78.1%–92.5%）**，使总 Host Writes 持平乃至 **2.77× 反超纯 Full Attention**！
2. **Full+SWA 模型（`Gemma-4-26B-A4B`）的“历史 SWA 死重陷阱”**：SWA 层每 token KV 密度高达 `200 KiB/tok`（Full 层的 20 倍）。若遵循标准前缀块去重逻辑持久化全部块的 SWA KV（`Dedup-AllBlocks-SWA`），6 小时写入量高达 **7,908–9,319 GiB（95.2% 为 SWA，纯 Full 对照的 2.19×！）**；其中 **83.65%–88.90% 的唯一 SWA 块从未落入任何后续请求的尾部 4 块恢复窗口**！仅剔除非边界死重（`UsefulBoundary-Oracle`）即可将 SWA 写入缩减 **6.1×–9.0×**。

![Phase B1 Host Write Breakdown](../results/figures/fig_b1_write_breakdown.png)

---

### 2.2 关键反直觉发现：尾块偏移失配（Tail-Block Hash Shift）与“瞬态前沿状态（EFS）”统一规律（裁决问题 2 & 3）

深入分析 4 类真实生产轨迹的拓扑演化，我们发现了一项对混合注意力前缀缓存设计具有决定性意义的实证现象：

| 负载 | 每轮新增块数 P50 / P90 | 轮间间隔 P50 / P90 (s) | 命中落在内部非尾节点占比 | 内部命中中 `backstep == 1` 占比 | 尾块 $L$ Checkpoint 永不复用率 | 改放封口块 $L-1$ 精确命中率 | $L-1$ 1-Step 线性替代占比 | $L-1$ 60s 内有用寿命终结占比 | SWA 唯一块无用死重占比 | SWA 相邻轮窗口重叠率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `agent_coding` | 8 / 30 | 5.6 / 38.9 | **74.68%** | **73.1%** | **78.65%** | **70.6%** | **60.9%** | **94.1%** | **83.65%** | 14.7% |
| `agent_subagent` | 9 / 39 | 5.1 / 38.5 | **75.72%** | **77.4%** | **79.75%** | **72.8%** | **63.0%** | **93.9%** | **85.20%** | 11.4% |
| `agent_chat_mixed` | 7 / 32 | 10.7 / 480.0 | **51.10%** | **74.6%** | **61.91%** | **56.2%** | **43.3%** | **91.0%** | **86.26%** | 16.6% |
| `agent_chat_balanced` | 8 / 41 | 144.1 / 1350.6 | **17.75%** | **74.9%** | **41.24%** | 34.9% | 24.0% | **87.4%** | **88.90%** | 15.8% |

**三项直接机制洞察**：
1. **尾块哈希偏移导致的“不可回退失配”**：在 Agentic 轨迹（`agent_coding`、`agent_subagent`）中，**74.7%–75.7%** 的前缀命中并非落在上一轮请求尾块 $L$，而是落在内部节点，且其中 **73.1%–77.4%** 恰好回退 1 个块（`L - 1`）——源于最后一个未填满 256 token 的块在下一轮拼接回复/工具输出后哈希改变（或末尾动态提示词块变更）。Full KV 天生可切片不受影响，但不可回退的 Recurrent Checkpoint 若按常规放在尾块 $L$，会导致 **78.7%–79.8% 的 checkpoint 永不命中**，并迫使回退到 **P50 = 27–37 块（6.9K–9.5K tokens）** 以前的旧锚点！反之，仅将 checkpoint 位置前移 1 块至**最后封口块（Sealed Boundary `L - 1`）**（对 Chat 负载按会话历史观测在 `L` 与 `L-1` 间自适应选择），无需加密间隔即可将单 checkpoint 精确命中率从 **25.3% 跃升至 70.6%–72.8%**！
2. **DRAM 版本吸收的真实上界与触发条件**：一旦在正确的封口边界放置 checkpoint，**60.9%–63.0%** 的 Agentic checkpoint 仅为**单步线性中间版本**——在 `P50 = 5.1–5.6 s`、`P90 = 38.5–38.9 s` 内被下一轮消费一次后即被新前沿永久替代，**仅 1.6%–2.4% 成为真正的多复用/分支锚点**！高达 **91.0%–94.1%** 的封口 checkpoint 其全部有效生命周期在 **60 秒内彻底结束**。这证明 **DRAM 写后延迟 + 线性延伸原地覆盖吸收（Version-Overwrite Absorption）** 拥有极高的理论降写空间，且不损失有效前缀复用！
3. **SWA 与 Linear 状态的深层结构同构（Ephemeral Frontier State, EFS）**：实测显示每轮新增块数中位数为 **7–9 块**（远大于 Gemma-4 的 SWA 窗口 $W = 4$ 块），导致相邻轮次 SWA 窗口平均重叠率仅 **11.4%–16.6%**——几乎每一轮的新 SWA 窗口都完整替代了上一轮的 200 MiB 窗口！因此，**Recurrent Checkpoint（61.4 MiB）与 SWA 尾部窗口（200 MiB）在生命周期演化上高度同构**：二者均属于**大体积、前沿绑定、轮次高频替代、与 Full KV 呈 AND 互补依赖的“瞬态前沿状态（EFS）”**，而 Full Attention KV（10–20 KiB/tok）属于**小体积、只追加、长寿命的“累积前缀历史”**。

![Phase B2 Checkpoint Evolution and DRAM Absorption](../results/figures/fig_b2_checkpoint_evolution_dram_absorption.png)

---

### 2.3 生命周期分化与同分支共同失效相关性（裁决问题 4 前置证据）

| 负载 | Full KV 高复用(≥10×) 中位寿命 (s) | Full KV 中复用(2–9×) 中位寿命 (s) | Linear 1-Step 中位寿命 (s) | 同分支 Full vs Ckpt 死亡差 P50 (s) | 到达混写 64-Obj 死亡跨度 P10–P90 (s) | 仅按状态类型拆分 Full-Only 跨度 (s) | 按会话/分支共同失效分组跨度 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `agent_coding` | 964.5 | 63.4 | 10.5 | **0.0** | 366.2 | 353.9 (-3.4%) | **46.8 (-87.2%)** |
| `agent_subagent` | 684.7 | 51.8 | 7.7 | **0.0** | 148.0 | 137.3 (-7.2%) | **23.4 (-84.2%)** |
| `agent_chat_mixed` | 1,220.2 | 503.2 | 103.5 | **0.0** | 488.5 | 448.9 (-8.1%) | **0.0 (-100%)** |
| `agent_chat_balanced` | 1,619.0 | 882.7 | 213.6 | **0.0** | 697.4 | 657.0 (-5.8%) | **0.0 (-100%)** |

**关键反直觉证据（对“按状态类型分流 SSD”的直接反驳）**：
- 同类型状态内部存在 **15×–20× 的寿命跨度**（如 `agent_coding` 中高复用共享主干 Full KV 中位寿命 964.5 s，中复用分支 Full KV 仅 63.4 s，一触即死 Full KV 占 22.5%–37.4%）。
- 因此，**单纯按状态类型（Full KV vs Linear Ckpt）拆流几乎无法压缩擦除块内的死亡时间跨度**（仅下降 **3.4%–8.1%**）！
- 相反，同分支/同会话的异构对象存在强烈的**共同失效耦合**（中位死亡时间差为 `0.0 s`），按会话/分支共同失效分组可将 64 对象写入窗口的 P10–P90 死亡跨度压缩 **84.2%–100%**。
- **审慎保留**：上述为逻辑死亡时间聚集度证据；在经过主机侧 DRAM 吸收与写过滤后，物理 SSD 上的剩余设备 WAF 究竟有多高、共同失效分组能否带来实质性 NAND 磨损收益，将在阶段 C 通过真实未修改 `MQSim` 物理仿真严格检验（绝不提前宣称 WAF 收益）。

![Phase B3 Lifetime Divergence and Co-Invalidation](../results/figures/fig_b3_lifetime_coinvalidation.png)

---

## 3. 阶段 B 总结：进入阶段 C 的明确推论

1. **核心瓶颈已被实证锁定**：混合注意力模型的 SSD Host Writes 瓶颈主要源于**大体积瞬态前沿状态（EFS：Linear/SSM Checkpoints 与 SWA Trailing Windows）的低效物化与过早持久化**——在未优化配置下占总写入的 **78%–95%**，甚至令混合模型写入反超纯 Full Attention 对照 **2.2×–2.8×**。
2. **明确否决了两个看似合理的直觉**：
   - 否决“直接按每轮尾块 $L$ 存 checkpoint 即可”：真实 Agent 轨迹 75% 的命中回退在 `L - 1` 封口块，尾块 checkpoint 79% 沦为死写；
   - 否决“仅按状态类型（Full vs Linear/SWA）分流物理 SSD 块即可消除 GC 写放大”：同类型不同会话间寿命跨度仍高达 354–657 s，必须检验基于共同失效（Co-invalidation）的分组。
3. **进入阶段 C 的核心目标**：搭建完整的 HBM–DRAM–SSD 三级异构状态仿真器并对接真实 `MQSim`，在同一公平基线上量化六层优化的独立净收益、重叠度与联合上界，并实测剩余物理 WAF。

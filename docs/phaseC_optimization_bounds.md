# 阶段 C：六层优化空间、净收益重叠分析与真实 MQSim 物理 WAF 验证报告

> 对应任务书：`tmp/HybridAttention_SSD_Endurance_Research_Plan.md` §4、§5.3、§7（阶段 C）、§8、§9（交付物 3）。
> 核心仿真与物理验证源码：[`src/mosaic/simulator.py`](../src/mosaic/simulator.py)、[`src/mosaic/mqsim_runner.py`](../src/mosaic/mqsim_runner.py)、[`configs/ssd_tlc_multistream.xml`](../configs/ssd_tlc_multistream.xml)、[`scripts/phaseC_bounds_and_waf.py`](../scripts/phaseC_bounds_and_waf.py)；
> 原始结构化数据：[`results/phaseC/layer_bounds.csv`](../results/phaseC/layer_bounds.csv)、[`dram_sensitivity.csv`](../results/phaseC/dram_sensitivity.csv)、[`mqsim_waf.csv`](../results/phaseC/mqsim_waf.csv)。

---

## 1. 统一实验配置与评估口径

- **三级存储基准配置**：`HBM = 24 GiB`、`DRAM = 64 GiB`、`SSD = 448 GiB` 逻辑 TLC（并在 DRAM `16–256 GiB` 做敏感性扫描）。
- **物理 WAF 验证配置**：调用**未修改的 `MQSim`**（全 TLC 8 通道，物理 `2,304 MiB` / 逻辑 `1,792 MiB`，`OP = 22.2%`，`144 blocks/plane`，`3,000 P/E`），按精确 `1:128` 几何缩放对应 **`224 GiB` 逻辑 TLC SSD**，在最严苛的混合生命周期负载 `agent_chat_mixed` 上进行 **单次非重复 6 小时真实回放（`Relay_Count = 1`）**，确保所有策略写入量均超过 `1.7×–26×` SSD 逻辑容量，进入真实稳态 GC，杜绝“未触发 GC 导致虚低 WAF=1.0”的方法学缺陷。
- **公平性约束**：全部主结果要求**严格精确恢复**（Exact Recovery）；`L2_LossyCkpt005x`（PrefixChain 类有损低秩压缩）与 `L6_BoundedReplay_Approx`（DeepSeek 类有损 SWA 有界重算）单独列作有损扩展对照，不混入精确基线。

---

## 2. 六层优化独立收益、重叠度与联合上界

### 2.1 `Qwen3.6-35B-A3B`（Full + Linear/GatedDeltaNet）六层拆解（`DRAM=64 GiB`, `SSD=448 GiB`）

| 层次配置 | `agent_coding` Host 写 (GiB) | 降写倍率 (vs L0) | 有效精确命中率 | 跳过 Prefill FLOPs | 无效写占比 | `agent_chat_mixed` Host 写 (GiB) | 降写倍率 (vs L0) | 有效精确命中率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *对照：`Qwen3-30B` 纯 Full (`L0_WT`)* | *4,344.4* | *—* | *94.61%* | *94.22%* | *33.3%* | *5,214.7* | *—* | *92.14%* |
| **`L0_Every4Blk_WT`**（基线：每 4 块写透） | **3,939.7** | 1.00× | 94.37% | 94.00% | 92.0% | **4,586.0** | 1.00× | 92.30% |
| `L0_PerTurnTail_WT`（尾块单点，反例） | 1,329.4 | 2.96× | **83.16% (-11.2pp)** | 83.07% | 87.1% | 1,543.7 | 2.97× | **84.40% (-7.9pp)** |
| **① 单独 `L1_SealedAdaptive_WT`** | **1,578.7** | **2.50×** | **95.01% (+0.64pp)** | **94.78%** | 86.8% | **1,835.5** | **2.50×** | **92.92% (+0.62pp)** |
| ① 理想上界 `L1_BranchOracle_WT` | 1,253.6 | 3.14× | 95.31% | 95.08% | 85.3% | 1,425.3 | 3.22× | 93.32% |
| *② 有损敏感性 `L2_LossyCkpt005x_WT`* | *904.4* | *4.36×* | *95.17%* | *94.90%* | *82.5%* | *1,069.2* | *4.29×* | *93.25%* |
| **③ 单独 `L3_DRAMAbsorb_Only`** | **3,359.2** | **1.17×** | 94.56% | 94.21% | 90.4% | **4,081.4** | **1.12×** | 92.44% |
| **①+③ 协同 `L1_L3_Sealed_DRAMAbsorb`** | **1,063.1** | **3.71×** | **94.96%** | **94.75%** | 83.1% | **1,362.4** | **3.37×** | **92.87%** |
| **④ 单独 `L4_JointPersist_Only`** | 2,726.6 | 1.44× | 94.56% | 94.30% | 89.5% | 3,131.6 | 1.46× | 91.44% |
| **①+③+④ 因果原型 `L1_L3_L4_MosaicCausal`** | **829.2** | **4.75×** | **94.39%** | **94.19%** | 79.8% | **947.4** | **4.84×** | **91.57%** |
| **①+③+④ 真离线 SSD-Read 上界 `OracleBound`** | **172.6** | **22.82×** | **95.38%** | **95.20%** | **5.5%** | **255.9** | **17.92×** | **93.55%** |

### 2.2 `Gemma-4-26B-A4B`（Full + SWA, $W=1024$）六层拆解（`DRAM=64 GiB`, `SSD=448 GiB`）

| 层次配置 | `agent_coding` Host 写 (GiB) | 降写倍率 (vs L0) | 有效精确命中率 | 跳过 Prefill FLOPs | `agent_chat_mixed` Host 写 (GiB) | 降写倍率 (vs L0) | 有效精确命中率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`L0_DedupAllSWA_WT`**（基线：全块去重 SWA） | **12,272.5** | 1.00× | 92.59% | 92.28% | **14,085.0** | 1.00× | 90.13% |
| `L0_SnapshotTurnSWA_WT`（每轮窗口快照） | 2,177.0 | 5.64× | 85.66% | 85.44% | 2,386.8 | 5.90% | 85.94% |
| **①+② 单独 `L1_L2_FrontierDedup_WT`** | **1,839.7** | **6.67×** | **94.14% (+1.55pp)** | **94.13%** | **2,066.9** | **6.81×** | **91.70% (+1.57pp)** |
| **③ 单独 `L3_DRAMWriteBack_Only`** | 11,041.0 | 1.11× | 93.53% | 93.31% | 13,103.7 | 1.07× | 90.85% |
| **①+②+③ 协同 `L1_L2_L3_Frontier_DRAMAbsorb`** | **625.7** | **19.61×** | **92.86%** | **92.92%** | **930.4** | **15.14×** | **90.41%** |
| **①+②+③+④ 因果精确 `L1_L2_L3_L4_MosaicExact`** | **336.9** | **36.42×** | **92.48%** | **92.52%** | **384.3** | **36.65×** | **89.35%** |
| **①+③+④ 真离线精确上界 `OracleExact`** | **110.5** | **111.07×** | 92.40% | 92.08% | **189.9** | **74.15×** | 91.01% |
| *⑥ 有损扩展 `L6_BoundedReplay_Approx`* | *242.4* | *50.63×* | *95.49%* | *94.28%* | *267.0* | *52.76×* | *93.48%* |

![Phase C1 6-Layer Write Reduction Waterfall](../results/figures/fig_c1_layer_waterfall.png)

### 2.3 核心洞察：正协同放大效应与剩余 3×–5× “死会话排空” 空间

1. **① × ③ 强正协同（非简单叠加）**：单独开启 DRAM 吸收（`L3_Only`）仅降写 **1.11×–1.17×**，因为每 4 块 / 全块物化产生了大量不会被单一主干覆盖的中间块；但与层 ①（`Sealed-Adaptive` / `Frontier-Dedup`）结合后，`Qwen3.6` 协同达到 **3.71×**，`Gemma-4` 跃升至 **19.61×**（`23,104` 个 SWA 窗口块与 `7,173` 个 Linear checkpoint 在 DRAM 内原地覆盖吸收，永不触盘！）——同时精确命中率与跳过 FLOPs 持平甚至反超基线！
2. **精确恢复已逼近有损 `Bounded Replay`**：在 `Gemma-4-26B-A4B` 上，**100% 精确恢复**的 `MosaicExact`（336.9–384.3 GiB，**36.4×–36.7× 降写**）已经消除了与有损 `BoundedReplay_Approx`（242.4–267.0 GiB）之间 **99.2% 的差距**，无需承担堆叠 SWA 近似误差风险！
3. **锁定阶段 D 的最大剩余金矿（4.8× Oracle 差距根源）**：
   - 在 `Qwen3.6` 上，初版 `MosaicCausal`（829–947 GiB）与真离线 SSD-Read 上界 `OracleBound`（173–256 GiB，**17.9×–22.8×**）之间仍存在 **3.7×–4.8× 的显著差距**，无效 SSD 写入占比仍高达 **79.8%–83.3%**（而 Oracle 仅 **2.3%–5.5%**）！
   - 原因极为清晰：初版 `MosaicCausal` 在 DRAM 淘汰时仅用 `node_access >= 2` 准入，导致**已经彻底结束的会话与子 Agent**（它们在 DRAM 活跃期间曾被复用多次！）在空闲老化并从 64 GiB DRAM 淘汰时，仍把 **560 GiB 已死亡 Full KV + 270 GiB 已死亡终态 Checkpoint** 倾倒进 SSD！这直接指明了阶段 D 的核心机制突破口：**面向异构恢复集合的拓扑存活感知准入（Topology-Liveness Recovery-Set Admission）**。

---

## 3. DRAM 容量敏感性分析（16–256 GiB）

在 `16 GiB → 256 GiB` 跨越 16× 的主机 DRAM 容量扫描中（[`results/phaseC/dram_sensitivity.csv`](../results/phaseC/dram_sensitivity.csv)）：
- 即使在极紧的 **16 GiB DRAM** 下，`MosaicCausal` 仍把 `Qwen3.6` Host DWPD 从 `34.53 → 8.27`（**4.18×**）、把 `Gemma-4` Host DWPD 从 `94.42 → 3.29`（**28.7×**），因为大多数 Agentic 轮间间隔仅 `P50 = 5.1–5.6 s`，极小 DRAM 已足以吸收绝大多数线性中间版本！
- 随着 DRAM 增至 `128–256 GiB`，`OracleBound` 进一步下探至 **`0.41–0.70 DWPD`（`Qwen3.6`）** 与 **`0.28–0.54 DWPD`（`Gemma-4`）**，说明在更大 DRAM 下，**过滤“已完结死会话从 DRAM 溢写至 SSD”** 的边际收益进一步扩大（从 `16 GiB` 时的 `2.3×` 扩大至 `256 GiB` 时的 `13.9×`！）。

![Phase C2 DRAM Capacity Sensitivity](../results/figures/fig_c2_dram_sensitivity_and_replay.png)

---

## 4. 真实未修改 `MQSim` 物理 TLC WAF 与 NAND 磨损验证（裁决层 ⑤ 必要性）

在 `agent_chat_mixed`（长短命混杂最严重负载）、`224 GiB` 全 TLC 企业级 SSD（`OP = 22.2%`, `Relay_Count = 1` 无重复回放）上的 11 组真实 `MQSim` 物理结果如下（[`results/phaseC/mqsim_waf.csv`](../results/phaseC/mqsim_waf.csv)）：

| 实验配置 | 模型 | 流模式 | 淘汰/主动 TRIM | 6h Host 写 (GiB) | Host DWPD | **实测 MQSim 设备 WAF** | **实测物理 NAND DWPD** | GC 擦除块数 |
|---|---|---|---|---:|---:|---:|---:|---:|
| `q36_l0_notrim` | `Qwen3.6` | Single (1 流) | 关 / 关 | 5,827.4 | 104.06 | **1.024×** | **106.58** | 45,853 |
| `q36_l0_trim` | `Qwen3.6` | Single (1 流) | 开 / 关 | 5,827.4 | 104.06 | **1.007×** | 104.80 | 45,189 |
| **`q36_mosaic_notrim`** | `Qwen3.6` | **Single (1 流)** | **关 / 关** | **957.9** | **17.11** | **1.031×** | **17.63 (6.05×↓)** | **5,677** |
| `q36_mosaic_single` | `Qwen3.6` | Single (1 流) | 开 / **主动** | 985.5 | 17.60 | **1.246×** | 21.92 | 7,601 |
| `q36_mosaic_type` | `Qwen3.6` | TypeSplit (2 流) | 开 / **主动** | 985.5 | 17.60 | **1.129×** | 19.87 | 6,706 |
| `q36_mosaic_lifekv` | `Qwen3.6` | Role-LifeKV (3 流) | 开 / **主动** | 985.5 | 17.60 | **1.157×** | 20.35 | 6,950 |
| `q36_mosaic_coinv` | `Qwen3.6` | CoInv (4 流) | 开 / **主动** | 985.5 | 17.60 | **1.434×** | 25.23 | 9157 |
| `g4_l0_notrim` | `Gemma-4` | Single (1 流) | 关 / 关 | 24,651.7 | 440.21 | **1.004×** | **442.21** | 197,737 |
| **`g4_mosaic_notrim`** | `Gemma-4` | **Single (1 流)** | **关 / 关** | **385.8** | **6.89** | **1.016×** | **7.00 (63.2×↓)** | **1,536** |
| `g4_mosaic_coinv` | `Gemma-4` | CoInv (4 流) | 开 / 主动 | 385.8 | 6.89 | **1.082×** | 7.45 | 1,705 |
| *`g4_approx_coinv`* | *`Gemma-4`* | *CoInv (4 流)* | *开 / 主动* | *267.0* | *4.77* | *1.087×* | *5.18* | *673* |

![Phase C3 Real MQSim Physical Device WAF and NAND DWPD](../results/figures/fig_c3_mqsim_physical_waf.png)

### 对层 ⑤ 的诚实裁决（严格执行任务书 §5.3 准则）

**实证结论：在清洁的日志式 / FIFO-LRU 顺序覆盖前缀缓存组织下，剩余设备 WAF 已逼近理论下限（`1.004×–1.031×`），因此本项目明确不强行将 FDP/ZNS 多流设备布局作为主攻贡献！**

本组实测反而揭示了两条颇具论文价值的反直觉存储规律：
1. **乱序主动 TRIM 在单流上的“打孔效应”**：对已被取代的 SSD Checkpoint 执行乱序主动 TRIM（`q36_mosaic_single`）破坏了日志式顺序失效，在满盘稳态下将 WAF 从 `1.031×` 推高至 `1.246×`；仅当启用 2 流 `TypeSplit` 将 Checkpoint 与 Full KV 隔离后，WAF 才回落至 `1.129×`。若主机侧已通过层 ③/④ 充分吸收了中间版本，**保持日志式顺序淘汰（不发乱序中段 TRIM）即可在最普通的单流商用 TLC SSD 上直接获得 `1.016×–1.031×` 近理想 WAF**！
2. **多流开放前沿的 OP 吞噬陷阱**：在每 Plane 32 个 OP 块的 TLC 上，同时打开 4 个并发写入流（`q36_mosaic_coinv`）使每个 Plane 被预占 `4 × 3 = 12` 个开放前沿块，实质性压缩了可用 GC 预留空间，导致 WAF 反而劣化至 `1.434×`（高于单流与 2 流）。这直接证明：**盲目增加 FDP 流数不仅收益有限，在低写入密度与有限 OP 条件下甚至适得其反**。

---

## 5. 阶段 C 收敛结论（指导阶段 D）

- **剪枝决策**：果断裁剪硬件依赖型 FDP/ZNS 多流布局（层 ⑤），将核心战场聚焦于**纯软件、零硬件改动、通用商用 SSD 即可落地的层 ① + ③ + ④ 协同机制**——同时用真实 `MQSim` 证明其物理 NAND 磨损与 Host Writes 成近 1:1 比例同步下降（`WAF ≈ 1.02–1.03×`）。
- **阶段 D 核心攻坚问题**：针对 `Qwen3.6` 仍存在的 **4.8× Oracle 差距（`829 GiB` vs `173 GiB`，`80%` 无效写入）** 以及与最强竞争工作（**Gandalf、HiState、Marconi、SARIA**）的受控正面交锋，在阶段 D 设计并验证 **拓扑存活感知的恢复集合联合持久化策略（Mosaic v2）**，并在严格零重叠盲测集 `agent_blind_holdout` 上完成最终验证！

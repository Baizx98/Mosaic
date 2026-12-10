# 阶段 A：研究现状核查、模型状态剖析与问题规范

> 对应任务书：`tmp/HybridAttention_SSD_Endurance_Research_Plan.md` §3、§6、§7（阶段 A）、§9（交付物 1）。
> 日期：2026-12-10（北京时间）

---

## 1. 相关工作严格核验与竞争工作矩阵

按任务书要求，以下条目均经外部文献检索与本地源码/文档交叉核验；对于无法获取全文细节的次级实现参数已显式标注边界，不将未经证实的推测当作事实。

### 1.1 已核验文献与系统全景

| 系统 / 论文 | 来源与发表状态（核验） | 目标架构 | 存储层级 | 核心机制 | SSD 耐久性 / WAF 覆盖 | 核心局限与本文差异 |
|---|---|---|---|---|---|---|
| **Marconi** | `arXiv:2411.19379`（MLSys '25 生态） | Full + SSM（Mamba/Jamba） | 仅 GPU HBM | 选择性 SSM checkpoint 准入、按 FLOPs/byte 计算收益感知驱逐 | **无**（未涉及 DRAM/SSD 写入或 DWPD/WAF） | 仅解 HBM 容量与命中率；未考虑 DRAM 版本吸收、SSD 写入成本、SWA 或设备 GC |
| **HiState** | `arXiv:2610.41508`（UCSB，基于 vLLM） | Full + Recurrent/SSM | HBM–DRAM–SSD | 利用“前缀复用读全部 KV 但仅读 1 个 checkpoint”的不对称性，将历史 recurrent checkpoint 卸载至 SSD；自适应 checkpoint 间隔 + 联合驱逐 | **无**（将 SSD 视为无耐久约束容量池，未建模 DWPD 或 WAF） | **高危反例**：Agentic 高频轮次下持续将数十 MiB checkpoint 刷入 SSD 会直接制造 Host DWPD 风暴；未涵盖 SWA |
| **PrefixChain** | `arXiv:2611.40264`（CUHK） | Full + Linear/SSM | HBM–DRAM | 借鉴视频 I/P 帧，构造锚点 I-state + 低秩残差 P-state 链（压缩 31.3×–55.7×）；离线 head 敏感度分析 + 融合重建 kernel + 依赖感知驱逐 | **无**（聚焦显存/内存容量与 TTFT） | **有损近似**（非精确恢复，需离线标定）；链式依赖在 SSD 驱逐/GC 场景下会放大存活耦合与读放大；未涵盖 SWA |
| **Gandalf** | `arXiv:2610.30791`（UChicago / TensorMesh / Samsung，vLLM + LMCache） | 混合注意力（Full / Sparse / SWA / Linear） | HBM–DRAM–SSD | **最接近竞争工作**：注意力类型感知的 SSD 写准入，优先持久化 Full/SWA/Sparse KV，过滤瞬态 Linear 状态写入，报告平均延长 SSD 寿命 ~7.3× | **覆盖 Host 写入/DWPD**；未深入解决真实 FTL 多流 GC / WAF（具体内部算法细节需保留保守口径） | 粗粒度按类型过滤 Linear 状态存在**联合恢复断裂风险**：一旦 DRAM 驱逐会话最后锚点，SSD 上对应的全部 Full KV 失去精确前缀复用价值；未做恢复集合级联合管理与共同失效布局 |
| **SARIA** | `arXiv:2610.31169`（基于 LMCache MP） | 纯 Full Attention | DRAM–SSD | 基于 DRAM 驱逐计数与复用历史的持久化准入（降写 57.1%–58.9%）、惰性部分 DRAM 提升与协同加载 | 仅 Host 写入量，无物理 WAF/FTL | 纯 Full Attention 假设均质可切片 KV，无法处理不可回退的 recurrent 锚点替代与 SWA 窗口重叠 |
| **LifeKV** | IEEE IISWC（Yonsei Univ.） | 纯 Full Attention | DRAM–NVMe FDP SSD | 将多轮 KV 分为 active / prior-turn / retained-context / shared-prefix 四类，映射至 NVMe FDP Reclaim Unit Handles 降低 WAF | **覆盖设备 WAF/GC**，强依赖 NVMe FDP | 纯 Full Attention；无主机侧写过滤与 DRAM 版本吸收；未覆盖异构状态跨类型共同失效 |
| **Flashield / FairyWREN** | NSDI '19 / USENIX OSDI '24 | 通用块/对象缓存 | DRAM–SSD / WREN | Flashield：DRAM ML 写过滤使写放大 <1；FairyWREN：CacheLib 与 WREN/ZNS/FDP 协同 GC（降写达 12.5×） | 通用 Flash 写入与 WAF | 语义盲（不感知前缀树、异构状态互补/替代依赖及重算代价） |
| **DeepSeek-V4.1-Flash SWA Bounded Replay** | DeepSeek-V4.1-Flash 技术资料及 vLLM/SGLang 集成标志 | Full + SWA（$n_{\text{win}}=128$） | HBM–DRAM–SSD | 不向 SSD 持久化 SWA KV，命中时仅重算尾部 $n_{\text{win}}$ token 近似恢复 SWA 状态 | 显著减少持久化容量（~1/8） | **有损近似**：$L$ 层堆叠 SWA 的理论精确感受野可达 $L \times n_{\text{win}}$；仅在有效感受野快速衰减的特定模型上误差可忽略，对一般堆叠 SWA（如 Gemma-4 的 25 层 $W=1024$）不能默认为精确恢复 |
| **SGLang Unified Radix Cache + HiCache** | LMSYS 开源框架 | Full / SWA / Mamba-GDN | HBM–DRAM–SSD/3FS | 单一 token 键 Radix Tree 解耦前缀拓扑与组件复用语义；支持 Unit Eviction / Unit-GDS 与异步分层卸载 | 无显式 DWPD / 物理磨损预算控制 | 工程底座完善，可作为后续原型集成目标，但缺乏面向 SSD 耐久性的跨层写入与回收协同 |
| **vLLM Hybrid KV Cache Manager + LMCache** | vLLM V1 + LMCache 开源生态 | Full / SWA / Mamba / Chunked | HBM–DRAM–SSD | 统一物理页池按层组分配不同块数；`LMCacheMPConnector` 将异构层打包序列化至 CPU/SSD | 无原生异构状态 DWPD/WAF 协同 | 同上，具备清晰的工程落点，但缺少耐久性优化策略 |
| **Everglint**（内部基线） | `/home10T/bzx/workspace/Everglint` | 纯 Full Attention | DRAM–pSLC/TLC SSD | `DWPDSim` + 未修改 `MQSim`；联合准入、pSLC/TLC 分层放置、主动 TRIM 与保持前缀闭合的磨损均衡驱逐 | **同时覆盖 Host DWPD 与 MQSim 物理 WAF/PE 寿命** | 面向纯 Full Attention 均质块；未建模异构状态、锚点替代、SWA 窗口边界与恢复集合依赖 |
| **PrefixCast**（内部基线） | `/home10T/bzx/workspace/PrefixCast` | 纯 Full Attention | HBM–DRAM–SSD | 黑盒 RadixTree 拓扑演化（分叉/旁路/LCP 回退）多时间尺度生存概率预测 | 提供死亡/复用概率 Hint，支持下游降写 | 面向纯 Full Attention；未利用异构状态间的结构依赖与版本覆盖特性 |

### 1.2 核心研究空白定位

交叉对比上述最强工作（**Gandalf + HiState + Marconi + PrefixChain + LifeKV + Everglint**），可以识别出三项尚未被任何现有工作联合解决的真实空白：

1. **Gandalf 与 HiState 之间的“耐久性–恢复完整性”断层**：
   - **HiState** 为了 Agentic 场景下的回溯与分支命中，将历史 recurrent checkpoints 卸载到 SSD，但忽略了单个 checkpoint 达数十至百余 MiB，在高频短增量轮次下引发严重 SSD Host DWPD 爆炸；
   - **Gandalf** 通过过滤线性注意力状态写入保护 SSD 寿命，但在 DRAM 受限、会话空闲或跨子 Agent 分支场景下，若会话最新 recurrent checkpoint 从 DRAM 淘汰且未持久化至 SSD，则 SSD 上保留的对应 Full KV **因缺乏精确恢复锚点而沦为不可复用的“孤儿写入（Orphaned KV）”**。
2. **异构状态的“互补（AND）与替代（OR）”恢复集合语义缺失**：
   - 在同一前缀边界 $p$ 处，精确恢复需要**互补集合**：$\text{FullKV}[0..p] \land \text{RecurrentState}(p)$（Full+Linear 模型）或 $\text{FullKV}[0..p] \land \text{SWAKV}[p-W..p]$（Full+SWA 模型）；
   - 但在同一路径的不同深度 $a_1 < a_2 < \dots < a_k \le p$ 上，多个历史 recurrent checkpoints 互为**可替代锚点**（保留 $a_i$ 丢弃 $a_j$ 仅引入从 $a_i$ 到 $p$ 的线性重算代价，而非从 $0$ 全量重算）；对于 SWA，仅尾部宽度 $W$ 的边界窗口对当前前缀恢复有效，历史非边界 SWA 块仅在未来发生中间截断分支时才有用。
   - 现有单对象准入/驱逐策略（包括独立 LRU、SARIA、甚至纯 Full Attention 的 Everglint/PrefixCast）均未在 DRAM–SSD 持久化控制中显式建模这种**跨类型互补与同路径锚点替代**。
3. **写过滤后剩余异构对象的物理 SSD 共同失效与 WAF 问题尚未实证**：
   - 现有混合模型缓存工作（Marconi / HiState / PrefixChain）均未经过物理 FTL/GC 评估；LifeKV 仅针对纯 Full Attention 且强依赖 FDP。混合注意力场景下，经过主机侧版本吸收和选择性持久化后，剩余落盘对象（长命共享 Full KV、中短命分支 Full KV、大粒度稀疏 Recurrent Checkpoint、边界 SWA 窗口块）在普通块 SSD 上的物理 WAF 究竟有多高？逻辑恢复依赖与物理共同失效分组是否需要解耦？这必须通过真实 trace + `MQSim` 物理仿真给出定量回答，而非预先假定。

---

## 2. 代表性真实模型的状态字节数与恢复语义剖析

我们直接核验本地 `/Tan/model/*/config.json` 中的三款同量级（~30B MoE，3–4B 激活参数）生产模型，避免使用脱离现实的假想参数：

| 模型（本地实测 `config.json`） | 架构类型 | 层分布 | Full KV 大小 / token（bf16） | 非 Full 状态大小（精确计算） | 单次锚点/窗口等效 Full KV token 数 | 精确恢复条件（前缀长度 $L$） |
|---|---|---|---|---|---|---|
| **`Qwen3.6-35B-A3B`** (`qwen3_5_moe`) | Full + Linear（GatedDeltaNet） | 10 Full + 30 Linear（1:3） | $10 \times 2 \times 2 \times 256 \times 2 = \mathbf{20\text{ KiB}}$（5.0 MiB / 256 tok） | Recurrent $S$（fp32）：$30 \times 32 \times 128^2 \times 4 = \mathbf{60.0\text{ MiB}}$；ShortConv（bf16, $k-1=3, d=8192$）：$\mathbf{1.41\text{ MiB}}$；合计 **61.41 MiB / checkpoint** | **3,144 tokens**（12.28 个 256-tok 块） | 必须具备 Full KV $[0..a]$ **且** 位置 $a \le L$ 的 Recurrent+Conv checkpoint；剩余 $[a..L]$ 需重算（Full+Linear） |
| **`gemma-4-26B-A4B-it`** (`gemma4`) | Full + SWA（$W=1024$） | 5 Full + 25 SWA（1:5） | `k_eq_v=true`：$5 \times 1 \times 2 \times 512 \times 2 = \mathbf{10\text{ KiB}}$（2.5 MiB / 256 tok）；未去重则为 20 KiB | SWA KV（bf16）：$25 \times 2 \times 8 \times 256 \times 2 = \mathbf{200\text{ KiB/tok}}$（50.0 MiB / 256 tok）；单个满窗口（1024 tok）= **200.0 MiB** | 1 个满 SWA 窗口 = **20,480 tokens** Full KV（20× 每 token 密度） | 精确恢复位置 $L$ 需要 Full KV $[0..L]$ **且** 覆盖边界的 SWA KV $[L-W..L]$；若历史边界 SWA 缺失，受堆叠层感受野耦合影响，**精确**恢复需回退至最近完整边界或从头重算（Bounded Replay 属于有损近似，单独作为扩展对比） |
| **`Qwen3-30B-A3B`** (`qwen3_moe`) | 纯 Full Attention（对照组） | 48 Full | $48 \times 2 \times 4 \times 128 \times 2 = \mathbf{96\text{ KiB}}$（24.0 MiB / 256 tok） | 0 | — | 任意连续前缀 Full KV $[0..L]$ 均可切片复用 |

> **关键量级洞察（已由真实模型配置直接证实）**：
> 1. 在 `Qwen3.6-35B-A3B` 中，每保存 1 个 Linear Attention checkpoint（61.41 MiB）的 SSD 写入开销，等价于写入 **3,144 tokens** 的 Full Attention KV。若 Agent 每轮工具调用仅新增 256–1,024 tokens 却在每轮或每块落盘 checkpoint，Linear 状态将产生 **3×–12× 于 Full KV 的 Host Writes**，甚至使总 Host Writes **反超纯 Full Attention 对照模型 `Qwen3-30B-A3B`**！
> 2. 在 `gemma-4-26B-A4B-it` 中，SWA 层虽将单序列 HBM 驻留限制在 1,024 tokens（200 MiB），但其**每 token KV 密度（200 KiB/tok）高达 Full Attention 层（10 KiB/tok）的 20 倍**，甚至超过纯 Full Attention 对照模型（96 KiB/tok）的 2 倍！若前缀缓存像普通块存储一样无差别持久化全路径 SWA KV，95% 以上的持久化 SWA 字节都落在非活跃历史区间，造成严重的低收益写入。
> 3. **补充说明（已核验边界）**：`Qwen3.6-35B-A3B` 的 short-conv 宽度按 `q_dim + k_dim + v_dim = 16×128 + 16×128 + 32×128 = 8192` 计算（1.41 MiB，仅占总 checkpoint 的 2.3%）；即使实现细节有微小差异，主导项仍是 60.0 MiB 的 FP32 递归矩阵 $S$。`gemma-4-26B-A4B-it` 同时开启 `attention_k_eq_v=true`，我们在实验中以 10 KiB/tok 为主配置，并在敏感性分析中核查未启用 `k_eq_v`（20 KiB/tok）的影响。

---

## 3. 正式问题定义与实验环境/基线清单

### 3.1 统一问题规范

给定时间窗口 $[0, T]$ 内的多会话/多分支 LLM 推理请求流 $\mathcal{R} = \{(t_r, s_r, P_r)\}$（每条请求携带到达时间 $t_r$、会话标识 $s_r$ 与以 $B=256$ token 为粒度的哈希前缀块序列 $P_r = (b_1, \dots, b_{L_r})$），在固定容量的三级存储体系（HBM 容量 $C_{\text{HBM}}$、DRAM 容量 $C_{\text{DRAM}}$、SSD 可用逻辑容量 $C_{\text{SSD}}$）下：

- **有效精确前缀命中长度** $L_r^{\text{hit}} \le L_r$ 定义为满足对应模型精确恢复语义的最大前缀长度：
  - **Pure Full**：$\max \{k \le L_r \mid \forall j \in [1, k], \text{FullKV}(b_j) \text{ 驻留于 HBM/DRAM/SSD}\}$；
  - **Full + Linear/SSM**：$\max \{a \le L_r \mid \text{RecurrentState}(b_a) \text{ 驻留于任意层} \land \forall j \in [1, a], \text{FullKV}(b_j) \text{ 驻留于任意层}\}$；剩余后缀 $[a+1, L_r]$ 需重算（若 Full KV 命中到 $k_{\text{full}} > a$，受线性层隐藏态顺序耦合约束，精确恢复仍必须从 $a$ 开始对 $[a+1, L_r]$ 执行前向重算；我们同时记录“Full KV 已缓存但因缺失锚点而浪费的孤儿前缀长度 $k_{\text{full}} - a$”）；
  - **Full + SWA（窗口 $W$ 块 = $1024/256 = 4$ 块）**：$\max \{k \le L_r \mid (\forall j \in [1, k], \text{FullKV}(b_j) \text{ 驻留}) \land (\forall j \in [\max(1, k-W+1), k], \text{SWAKV}(b_j) \text{ 驻留})\}$（同时在扩展实验中对比 DeepSeek-style **有损 Bounded Replay** 仅要求 Full KV $[1, k]$ 并额外重算尾部 $W$ 块 SWA 的代价与收益）。
- **核心优化目标**：在满足前缀复用率 / Prefill 重算代价（与 TTFT/I/O 开销）约束的前提下，最小化：
  1. **Host 写入指标**：每日主机写入量、实际 Host DWPD $= \frac{W_{\text{host}}}{C_{\text{SSD}} \cdot \Delta t_{\text{days}}}$、单位服务 token 写入量（KiB / served token）、各状态写入占比、无效写入率（写入 SSD 后至淘汰前从未产生有效恢复的字节占比）；
  2. **物理磨损指标**（经 `MQSim` 实测）：NAND Physical Writes、设备 WAF $= \frac{W_{\text{NAND}}}{W_{\text{host}}}$、GC 有效页搬迁量与擦除分布。

### 3.2 本地可复现负载与工具链清单

| 类别 | 资产 | 路径 / 规模 | 用途 |
|---|---|---|---|
| **Agentic Coding 主负载** | `agent_coding`（80 Weka Claude Code 会话） | `/home10T/bzx/workspace/Everglint/datasets/workloads/agent_coding.jsonl`（9,085 请求，3.44M 块访问，154,248 唯一块，6h） | 高复用、长多轮工具调用主负载 |
| **高扇出 Subagent 主负载** | `agent_subagent`（60 Weka 多子 Agent 会话） | `.../agent_subagent.jsonl`（7,460 请求，2.80M 块访问，146,083 唯一块，6h） | 高分支、短命分支与主干并存负载 |
| **混合 Agent + Chat 负载** | `agent_chat_mixed`（60 Weka + 1,200 ServeGen） | `.../agent_chat_mixed.jsonl`（10,454 请求，2.85M 块访问，181,769 唯一块，6h） | 长短命混合生命周期负载（检验物理 WAF） |
| **均衡 Chat-Heavy 负载** | `agent_chat_balanced`（8 Weka + 1,333 ServeGen） | `.../agent_chat_balanced.jsonl`（5,131 请求，552K 块访问，97,147 唯一块，6h） | 低复用对话主导边界测试 |
| **盲测验证负载** | `agent_blind_holdout`（80 零重叠 Weka 会话） | `.../agent_blind_holdout.jsonl`（9,686 请求，3.38M 块访问，164,398 唯一块，6h） | 阶段 D 冻结参数后的严格留出验证 |
| **物理 SSD 模拟器** | 未修改 `MQSim` 二进制（含 TRIM 与真实 FTL/GC/擦除统计） | `/home10T/bzx/workspace/Everglint/simulators/MQSim/MQSim` | 阶段 C/D 真实 NAND Writes 与设备 WAF 评估 |
| **硬件环境** | 48-core CPU, 62 GiB RAM, RTX A6000 (48G) + L40S (46G) | 本地主机 | 仿真回放、统计分析与必要时的真实模型校准 |

### 3.3 后续阶段可复现基线清单

1. **`Naive-AllPersist`**（基准下限）：每请求末尾持久化全部新增 Full KV、全部 SWA 块（或窗口快照）及每请求/固定间隔 Recurrent Checkpoint（对齐未优化的 vLLM/LMCache 全量落盘）。
2. **`Naive-BlockCkpt`**（细粒度 checkpoint 对照）：按固定块间隔（如每 1 / 4 / 16 块）保存 Recurrent Checkpoint 并写透 SSD。
3. **`HiState-Style`**（强相关工作复现）：Full KV 优先驻留 DRAM，历史 Recurrent Checkpoint 按自适应间隔卸载至 SSD，带轨迹回收但无 SSD 写入/耐久预算控制。
4. **`Gandalf-Style`**（强相关工作复现）：按注意力类型写过滤——优先持久化 Full/SWA KV，限制或禁止 Linear/Recurrent 状态写入 SSD（展示孤儿 KV 与寿命权衡）。
5. **`Marconi-Extended`**（强相关工作扩展）：在 HBM/DRAM/SSD 扩展 Marconi 的 FLOPs/byte 效用准入与驱逐，不感知版本吸收或物理共同失效。
6. **`SARIA-Style`**（强相关工作复现）：面向通用块的 DRAM 淘汰计数/二次访问准入（不感知异构状态互补与替代关系）。
7. **`Oracle-UpperBounds`**（阶段 C 理想上界）：按六层拆解的离线未来知晓上界，用于量化每层独立净收益与重叠度。

---

## 4. 阶段 A 结论与进入阶段 B 的验证问题

阶段 A 核验确认：**异构注意力状态的 SSD 耐久性问题既非虚构，也未被现有工作完整解决**。但我们在进入阶段 B 时不预设任何结论，将使用上述 4 类真实生产负载与 3 类真实模型（`Qwen3.6-35B-A3B`、`gemma-4-26B-A4B-it`、`Qwen3-30B-A3B`）定量检验任务书 §3 的全部 5 个核心假设：
1. 哪类状态在何种策略与负载下真正主导 SSD Host Writes？混合注意力是否真的在特定配置下导致高于纯 Full Attention 的写入？
2. 会话推进、分支与回访下，Recurrent Checkpoint 与 SWA 窗口的生命周期、版本替代率与 DRAM 吸收潜力各有多大？
3. 独立缓存/过滤策略（如 Gandalf-Style 或独立 LRU）造成的“孤儿 Full KV（有 KV 无锚点 / 有 KV 无 SWA 边界）”比例究竟有多高？
4. SWA 窗口重叠写入与非边界历史 SWA 块的无效写入占比有多大？
5. 在真实负载下，不同状态对象的失效时间分布呈现怎样的分化与同分支共同失效相关性？

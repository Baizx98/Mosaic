# Mosaic 技术报告（v2）：混合注意力多级前缀缓存与 SSD 耐久性系统设计

> **版本**：v2（含阶段 D+ 可信度全面审计、多粒度/三语料复验与 Mosaic-v2 核心机制深化）
> **日期**：2026 年 12 月 12 日
> **仓库与复现基线**：`/home10T/bzx/workspace/Mosaic`（`main@6e6f258`，8 项不变量单元测试全量通过，48 组零重叠 `MQSim` 物理 TLC 仿真复测完成）

---

## 摘要

混合注意力大语言模型（如 `Qwen3.6-35B-A3B` 的 Full+Linear/GDN 与 `Gemma-4-26B-A4B` 的 Full+SWA）通过在绝大多数层用线性状态或滑动窗口替代全注意力 KV，显著降低了显存占用。然而，在长上下文多轮对话与 Agentic 编程推理的 HBM–DRAM–SSD 三级前缀缓存体系中，异构状态的恢复语义失配与巨大瞬态体积带来了严峻的 SSD 写入耐久性（DWPD）危机：未优化卸载在 `Gemma-4` 上产生高达 **101–139 物理 NAND DWPD**（紧盘下突破 1,000 DWPD），在 `Qwen3.6` 真实编程回退轨迹上产生 **15.0–27.8 NAND DWPD**。

本报告在阶段 A–D 探索基础上完成**全面研究可信度审计（阶段 D+）与核心机制深化**：(1) 审计并根除了重分块伪影、MQSim LBA 活跃页覆盖、恢复加载期自驱逐、SSD 孤儿 Full KV 与前缀闭合违例以及竞争基线保真度等 6 项核心问题；(2) 围绕 **EFS（瞬态前沿状态）** 与 **Recovery-Set（恢复集合）** 两大统一抽象，提出纯软件、零硬件依赖、100% 精确恢复的 **Mosaic-v2** 架构，融合**稳定恢复边界感知自适应物化（含 RAM-Only 安全锚点）**、**惰性零写降级 DRAM 吸收**与**边际恢复收益/增量写入成本驱动的原子恢复集合联合持久化与自底向上锚点安全淘汰**；(3) 在 Weka（`B=256` 与原生 `B=64`）、ServeGen 与第三方真实 1-token 编程回退轨迹 TraceLab Syfi Coding 三大语料及严格未触碰盲测集上，全面评估 **DWPD–重计算–TTFT Pareto 前沿**与零重叠 `MQSim` 物理 TLC 磨损。

实证表明：**Mosaic-v2** 在所有 365 组仿真与 48 组 `MQSim` 物理复测中严格保持 **`0` LBA 重叠、`0` 加载期驱逐、`0` 非法物化、`0` SSD 前缀闭合违例与 `0` SSD 孤儿 Full KV**；在零重叠盲测集上将物理 NAND DWPD 压降至 `Qwen3.6` **4.77 DWPD**（WAF=1.001，较 HiState 降 **4.78×**、较公平前端 SARIA 降 **2.74×**、较旧版 Mosaic-v1 降 **1.94×** 且逼近离线 Oracle `3.40`）、`Gemma-4` **0.82 DWPD**（较 L0 降 **169×**、较公平前端 SARIA 降 **16.3×**、较 v1 降 **2.96×**）；在 `64 GiB` 极紧 SSD 下实现命中率、P99 TTFT 与 DWPD 的三重支配。

---

## 1. 研究背景、真实模型剖析与相关工作空白

直接核验本地 `/Tan/model/*/config.json` 三款同量级（约 30B–35B MoE，3–4B 激活参数）生产模型及一套三模敏感性配置：

| 模型（真实 `config.json`） | 架构配比 | Full KV / tok | 瞬态前沿状态（EFS）体量 | 相对 Full KV 密度 |
|---|---|---:|---|---|
| `Qwen3-30B-A3B`（纯 Full 对照） | 48 Full | 96 KiB | 0 | 基准 |
| `Qwen3.6-35B-A3B` | 10 Full + 30 GDN | 20 KiB | **61.41 MiB / ckpt**（FP32 $S$ 60 MiB + Conv 1.41 MiB） | 单点 = 3,144 tok Full |
| `Gemma-4-26B-A4B` | 5 Full + 25 SWA ($W=1024$) | 10 KiB | **200 KiB/tok**（单窗 **200 MiB**） | **20×** Full 密度 |
| `TriModal-35B`（参数化敏感性） | 5 Full + 15 SWA + 20 Lin | 10 KiB | 120 KiB/tok + 40.94 MiB / ckpt | 三模耦合 |

现有公开发表的外部竞争工作在混合注意力三级缓存持久化上存在明显断层：
- **HiState**（arXiv:2610.41508）：采用自适应间隔与轨迹稀疏化回收，但将历史 recurrent checkpoint 积极卸载至 SSD 而不控 DWPD，在编程轨迹上引发高达 **22.8–27.8 NAND DWPD** 的写入风暴。
- **Marconi**（arXiv:2411.19379）：面向 HBM/DRAM 引入 FLOPs/byte 效用驱逐与选择性准入，但未解决跨轮 EFS 版本吸收与 SSD 级恢复集合耦合。
- **Gandalf**（arXiv:2610.30791）：按注意力类型禁止 Linear checkpoint 落盘，却在 DRAM 压力下于 SSD 上制造多达 **45,875 个无法恢复的孤儿 Full KV 节点**（盲测集 Qwen3.6 P99 TTFT 恶化至 `9.40s`），且未能解决 Gemma-4 的 SWA 写入风暴。
- **SARIA**（arXiv:2610.31169）：以对象级多命中过滤降低 SSD 写入，但对 Full KV 与 EFS 的 **AND 互补依赖**、**OR 锚点替代**及**前缀共享**完全盲视，即使配上同款层 ① 前端（`SARIA_FairFront`），仍产生 `12.8–17.3`（Qwen3.6）与 `13.0–15.6`（Gemma-4）NAND DWPD。

---

## 2. 可信度全面审计与多粒度负载表征（阶段 D+ Audit）

### 2.1 六项审计缺陷的诚实披露与根治
1. **A1（尾块重分块伪影 vs 真实非追加回退）**：代码审计证实，阶段 B 在 Weka `B=256` 上的 `74.7%` 回退 1 块源于合并 64→256 时保留未封口尾块（`keep_partial` 理论伪影 $3/4=75\%$）。切换至标准完整块（`complete_only`）后，Weka `B=256` 精确尾命中为 `95.60%`（内部回退 `4.40%`），原生 `B=64` 为 `92.96%`（内部回退 `7.04%`），ServeGen 为 `100%`。**然而**，对第三方真实 1-token 粒度编程轨迹 **TraceLab Syfi Coding（651,768 次真实轮次转移，零重分块）** 的直接核查证实：真实编程代理仅 `0.61%` 精确匹配前轮输入（含输出 `10.16%`），高达 **`89.23%`** 存在真实非追加后缀编辑与深层回退（`43.76%` 回退 1–64 tok、`13.28%` 回退 65–256 tok、`32.20%` 回退 >256 tok）！
2. **A2（MQSim LBA 分配器覆盖 Bug）**：旧 `_ScaledLBAAllocator` 按对象尺寸分桶且无空闲合并，回绕时覆盖不同尺寸活跃对象（`4.1%–13.4%` 冲突率）。已替换为严格无重叠合并分配器 `OverlapFreeExtentAllocator`（8 KiB 页位图硬断言零重叠）与逐 8 KiB 页依赖追踪，作废旧 WAF 并全量重跑 48 组。
3. **A3（恢复加载期自驱逐）**：引入全三级请求级 `req_pinned`（含 SSD 祖先链唯一支撑锚点保护），消除长上下文加载期自驱逐（实测 `0` 次）。
4. **A4（No-Orphan 与前缀闭合）**：暴露旧版 `Mosaic_V1_Liveness` 在盲测集仍有 `22,885–37,367` 个 SSD 孤儿节点与 `25–26` 次闭合违例；在 `Mosaic-v2` 中以原子提交 + 自底向上锚点安全淘汰彻底归零。
5. **A5（物化合法性）**：在所有策略（含离线 Oracle）上强制运行期校验新物化 EFS 严格位于 `[eff_hit..n_blk)`，实测 `0` 非法物化。
6. **A6（竞争基线忠实度）**：重构忠实版 `HiState`、`Marconi`（真实 FLOPs/byte 效用驱逐）、`Gandalf` 与 `SARIA`（双前端公平对比）。

![图 1：审计 A1 — Weka/ServeGen 重分块伪影与 TraceLab Syfi 真实 1-token 非追加回退分布](../../results/phaseDplus/figures/fig1_reblocking_vs_syfi.png)

---

## 3. Mosaic-v2 系统设计：核心抽象与三层协同深化

Mosaic-v2 保留两大统一抽象：**瞬态前沿状态（EFS）**（统一覆盖 Linear Checkpoint 与 SWA 尾部 $W$ 块窗口）与**恢复集合（Recovery-Set）** $\mathcal{S}(b) = \{\text{Full}[0..b]\} \cup \text{EFS}(b)$，并在此之上构建三层纯软件协同机制：

1. **层 ①：稳定恢复边界感知自适应物化（`stable_boundary` + RAM-Only 安全锚点）**
   - 纯黑盒前缀树尾偏移直方图在线估计每棵前缀树的回退分布 $P_r(k_{\text{next}}=k)$，在合法区间 $[ \text{eff\_hit}, L )$ 内以闭式公式选择主前沿边界 $b^* = L - 1 - k^*$，同时兼容纯追加（$k^*=0$）与非追加编程回退（$k^* \in \{1,2\}$）。
   - 对深回退或长延伸路径，每 $16$ 块（按 $256/B$ 跨粒度缩放）在 HBM/DRAM 中插入 **RAM-Only 安全锚点**（默认 `is_dirty=False`、保留常规 LRU 保护 P99 TTFT，老化零 SSD 写入，仅被真实回退/分叉命中时激活），避免中间安全锚点淹没 SSD。

2. **层 ③：惰性零写降级吸收（`dram_lazy_supersede` + Clean-First 淘汰）**
   - **摒弃两项实证低效方案**：(a) 动态两池硬配额切分（`dynamic_shadow`）在 Gemma-4 上迫使活跃 SWA 提前溢写导致 DWPD 反增 `+44%–82%`，主动淘汰；(b) 旧版急删吸收在线性延伸时直接抹除父代 EFS，导致 Syfi 编程回退场景命中率骤降 `-3.81 pp`。
   - **惰性零写降级**：被线性延伸取代的旧版 EFS 不立即删除，而是移至 DRAM 最冷端标记 `dram_superseded`（免 SSD 落盘）。若后续发生回退/子代理分叉且 DRAM 尚存该状态，零成本复活命中；DRAM 满时优先零写入丢弃 `dram_superseded` 与已落盘 Clean 块。

3. **层 ④：边际收益/增量写入比驱动的原子恢复集合联合持久化（`mosaic_joint_v2`）**
   - **AND 互补与前缀共享**：计算候选边界 $b$ 的未落盘增量集合 $\mathcal{S}_\Delta(b)$（要求全部缺失祖先 Full KV 与 EFS 真实在 HBM/DRAM 中），已落盘共享祖先与重叠 SWA 块写入成本为 `0`。
   - **OR 替代与自校准生存风险**：相对路径上最深已落盘 SSD 祖先锚点 $a_{\text{ssd}}$ 计算边际重算节省 $\Delta C(a_{\text{ssd}}\!\to\! b)$；利用每棵前缀树的因果 EWMA 轮间间隔 $\widehat{\text{IAT}}(r)$ 自校准空闲衰减 $\tau_{\text{idle}}(r)=\text{clip}(4\,\widehat{\text{IAT}}(r), 45\text{s}, 240\text{s})$，并加入单触叶经验贝叶斯折扣（$0.30$）与深层脏锚点覆盖抑制，以单一 Pareto 旋钮 $\lambda$（GFLOPs/MiB）原子决定准入。
   - **零违例原子提交与自底向上级联淘汰**：提交前预递增全链引用计数防误删共享祖先；SSD 满时按 LRU SSD 锚点自底向上级联 TRIM 其 EFS 与引用计数归零的专属 Full KV 后缀，从数学上保证任意时刻 **`SSD 前缀闭合违例 = 0`**、**`SSD 孤儿节点 = 0`**，且天然消除异构尺寸混洗造成的 FTL GC 碎片。

---

## 4. 综合评估：DWPD–重计算–TTFT Pareto 前沿与无重叠 MQSim 复测

所有主实验基于统一硬件配置（HBM 16 GiB / DRAM 32 GiB / SSD 224 GiB；TTFT 模型参数：300 TFLOP/s 有效预填充算力、32 GB/s PCIe H2D、6 GB/s NVMe 读 + 0.25 ms 固定延迟），采用开发阶段冻结的 `Mosaic-v2 Balanced`（$\lambda=20.0$）在严格未触碰的 `agent_blind_holdout`、真实 `syfi_coding`、`agent_chat_mixed` 与原生 `B=64` 上开展盲测。

### 4.1 跨模型、跨语料 Pareto 前沿对比

![图 2：Host DWPD vs 重计算比例（含 P99 TTFT 标注）Pareto 前沿](../../results/phaseDplus/figures/fig2_pareto_dwpd_recompute_ttft.png)

| 模型 & 负载 | 方案 | 有效命中率 | 重算 Token% | P50 / P99 TTFT (ms) | Host DWPD | 浪费率 | 孤儿节点 | 闭合违例 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3.6** `Holdout` | `L0_Vanilla` / `HiState` | 96.1% / 95.5% | 3.9% / 4.5% | 112/2964 ; 113/3777 | 10.95 / 22.46 | 69.5% / 83.0% | 648 / 1,074 | 5 / 7 |
| | `Marconi` / `SARIA_Fair` | 96.0% / 96.1% | 4.0% / 3.9% | 117/3011 ; 113/2855 | 9.70 / 12.84 | 65.1% / 72.8% | 1,177 / 632 | 8 / 6 |
| | `Gandalf_Fair` / `Mosaic-v1` | 91.7% / 94.8% | 8.3% / 5.2% | 119/9403 ; 113/4937 | 5.94 / 8.03 | 48.0% / 64.0% | 45,875 / 22,885 | 16 / 26 |
| | **`Mosaic-v2 Balanced`** | **95.29%** | **4.71%** | **114.1 / 3489** | **4.76** | **38.9%** | **0** | **0** |
| | `Oracle_Joint` (离线界) | 96.80% | 3.20% | 106.6 / 2263 | 3.40 | 5.8% | 3,203 | 2 |
| **Qwen3.6** `Syfi` | `L0_Vanilla` / `HiState` | 89.4% / 94.4% | 10.6% / 5.7% | 41/4670 ; 42/3730 | 14.90 / 27.62 | 92.2% / 92.6% | 220 / 2,415 | 19 / 12 |
| | `SARIA_Fair` / `Mosaic-v1` | 94.4% / 93.3% | 5.6% / 6.7% | 42/3730 ; 41/4911 | 17.26 / 8.37 | 89.8% / 85.6% | 237 / 20,532 | 12 / 113 |
| | **`Mosaic-v2 Balanced`** | **93.75%** | **6.25%** | **41.9 / 3970** | **4.41** | **74.2%** | **0** | **0** |
| **Gemma-4** `Holdout` | `L0_Vanilla` / `SARIA_Fair` | 92.9% / 96.1% | 7.1% / 3.9% | 113/8060 ; 95/3286 | 134.80 / 13.27 | 95.9% / 89.0% | 0 / 878 | 3 / 13 |
| | `Mosaic-v1` / **`Mosaic-v2 Bal`** | 93.4% / **94.16%** | 6.6% / **5.84%** | 95/6838 ; **94/5932** | 2.43 / **0.82** | 69.2% / **60.0%** | 37,367 / **0** | 25 / **0** |
| **TriModal** `Holdout` | `L0_Vanilla` / `SARIA_Fair` | 93.8% / 96.1% | 6.2% / 4.0% | 86/5986 ; 77/2740 | 65.85 / 13.76 | 95.2% / 89.8% | 510 / 1,193 | 4 / 11 |
| | `Mosaic-v1` / **`Mosaic-v2 Bal`** | 92.6% / **93.95%** | 7.4% / **6.05%** | 79/6938 ; **77/4695** | 4.60 / **1.40** | 77.5% / **56.3%** | 50,881 / **0** | 27 / **0** |
| **Qwen3-30B** (纯 Full) | `L0_Vanilla` / **`Mosaic-v2 Bal`** | 94.46% / **94.50%** | 5.54% / **5.50%** | 1467/17363 ; **1466/16981** | 49.66 / **48.54** | 14.3% / **13.9%** | 0 / **0** | 2 / **0** |

### 4.2 逐层消融、多粒度一致性与容量敏感性

![图 3：逐层消融实验（含动态配额负面结果）与 SSD 零孤儿/零闭合违例审计](../../results/phaseDplus/figures/fig3_ablation_and_invariants.png)

![图 4：原生 B=64 vs B=256 一致性及 DRAM / 紧 SSD 容量扩展性](../../results/phaseDplus/figures/fig4_multigranularity_and_scaling.png)

- **消融拆解**：层 ① 单独开启会因安全锚点提高原始写入（`10.95 → 15.20`），但彻底挽救 `syfi_coding` 命中率（`89.42% → 94.43%`）；层 ③ 惰性零写降级将 Gemma-4 写入削减 3.9× 且挽回回退命中率；层 ④ 原子联合控制 + 自校准 EWMA-IAT 风险将 Qwen3.6 写入从 `10.49 → 4.76 DWPD`（`syfi_coding` 从 `15.90 → 4.41 DWPD`）、Gemma-4 从 `3.92 → 0.82 DWPD`，并彻底清零全部孤儿与闭合违例。
- **多粒度一致性（`B=64` vs `B=256`）**：原生 `B=64`（`5.07` / `1.09 DWPD`）与 `B=256`（`5.23` / `0.81 DWPD`）结论完全一致。
- **紧 SSD（64 GiB）三重优势与大 DRAM（64 GiB）缩放**：64 GiB 极紧 SSD 下 `Mosaic-v2` 命中率（`94.68%`）、P99 TTFT（`4.63s` vs `7.01s`）与 DWPD（`19.99` vs `50.02–65.56`）全面领先；64 GiB DRAM 下进一步降至 `1.55 DWPD`（Qwen3.6）与 `0.29 DWPD`（Gemma-4）。

### 4.3 严格零重叠 `MQSim` 物理 TLC 耐久性复测

![图 5：48 组严格零 LBA 重叠 MQSim 物理 TLC NAND DWPD 与 Device WAF](../../results/phaseDplus/figures/fig5_clean_mqsim_physical_nand.png)

- 全部 48 组 `MQSim` 物理 TLC 仿真均经 `lba_overlaps = 0` 硬断言验证。
- **`Mosaic-v1` vs `Mosaic-v2` 物理 WAF 差异**：`Mosaic-v1` 在 Qwen3.6 盲测集上因大小对象独立混洗淘汰引发 `WAF = 1.153`（1,914 次 GC，9.26 NAND DWPD）；`Mosaic-v2` 凭借原子提交与自底向上级联 TRIM，无需 FDP/ZNS 即实现 **`WAF = 1.001`**（112 次 GC，**4.77 NAND DWPD**，物理磨损再降 **1.94×**）。
- **端到端物理 NAND DWPD 削减（224 GiB 标准盘 / 112 GiB 紧盘）**：
  - **Qwen3.6**：盲测集 `4.77`（Endurance `4.00`）vs `HiState 22.80`（**4.78×–5.70×**）、`SARIA_Fair 13.08`（**2.74×–3.27×**）、`L0 11.54`（**2.42×–2.89×**）；`syfi_coding` `4.42` vs `HiState 27.84`（**6.30×**）、`SARIA_Fair 17.31`（**3.92×**）。
  - **Gemma-4**：盲测集 `0.82`（112G 紧盘 `1.64`）vs `L0 138.60`（**169×**；112G 紧盘 **613×**）、`SARIA_Fair 13.37`（**16.3×**）、`Mosaic-v1 2.43`（**2.96×**）。

---

## 5. 下一阶段研究路线图（Phase E：真实系统落地与顶会论文冲刺）

1. **真实推理引擎原型与硬件实测（vLLM Hybrid KV Manager + LMCache）**：
   - 将 `Mosaic-v2` 的三大核心模块（`stable_boundary` 边界器、`dram_lazy_supersede` DRAM 池管理器、`mosaic_joint_v2` 原子恢复集合持久化器）集成至真实异步 offload 管线。
   - 在本地 RTX A6000 / L40S + 真实企业级 NVMe SSD 上回放 `agent_blind_holdout` 与 `syfi_coding`，采集真实端到端 TTFT、TPOT、吞吐与内核 `blktrace` / NVMe SMART Host & Media Writes。
2. **中英双语论文撰写（`paper/`）**：
   - 以 **“相同精确恢复 SLA 下最小化混合注意力多级缓存的 SSD 磨损（DWPD–Recompute–TTFT Pareto 最优）”** 为核心主张，突出 EFS 与 Recovery-Set 两大抽象、严格零孤儿/零闭合违例的原子协同持久化理论，以及零硬件依赖即可达成近似最优物理 WAF（1.001）的系统洞见。

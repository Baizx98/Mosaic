# Mosaic 项目开发约束

使用中文沟通，输出简洁、可核查。研究证据按**问题 → 假设 → 方法 → 实验 → 结果 → 结论**组织。
本项目以产出**高质量中英双语学术论文**（`paper/`）为主目标，并同步维护**中文技术报告**（`docs/tech_report/` 的 Markdown 与导出 PDF）；总体探索任务书保留在 [`tmp/HybridAttention_SSD_Endurance_Research_Plan.md`](tmp/HybridAttention_SSD_Endurance_Research_Plan.md)。

## 仓库边界与目录分工

- `paper/`：**核心产出（优先）**，存放中英双语主论文（`main-en.tex` / `main-zh.tex`、`references.bib`、自动导出表格 `generated/`、出版级图表 `figures/` 及编译 PDF）。
- `docs/`：正式阶段性研究报告（阶段 A–E 调研、动机、上界、方案与复现/假设说明）及 `docs/tech_report/` 中文技术报告（`.md` + `.pdf`）。
- `tmp/`：各类研究方案、handoff、审稿 review 报告与过程草稿（保留版本追溯，不污染根目录）。
- `configs/`、`scripts/`、`src/`、`results/`、`simulators/`：项目完全自包含独立维护，分别承载实验配置、脚本、核心仿真/原型代码、轻量汇总结果及独立子模块模拟器（如 `simulators/MQSim`）。
- **项目独立性与数据边界（严格遵守）**：
  - 公共原始模型与公共数据集统一存放并只读引用 `/Tan`（如 `/Tan/model`、`/Tan/dataset`）；
  - 本项目私有加工数据集与 manifest 存放在本仓库 `datasets/` 下（大体积 `.jsonl` 走 `.gitignore`，轻量 `datasets/manifests/` 入库）；
  - **严禁直接引用或复用其他并行研究项目的代码、二进制或私有数据**；
  - **后续所有实验基线仅选用公开发表的外部学术/开源工作（如 Marconi、HiState、Gandalf、PrefixChain、SARIA、LifeKV、vLLM/SGLang 等），不将组内其他内部项目作为实验 baseline**。
- `runs/`、`datasets/raw/`、`datasets/workloads/`、`datasets/processed/`、`paper/build/`、大体积 trace/权重/日志不进 Git；工作文件与输出置于 `/home10T/bzx/workspace/Mosaic`。

## 评估与实验约束

- 严格区分 **Host Writes / 实际 Host DWPD** 与 **NAND Physical Writes / 设备 WAF**，不压缩时间虚增 DWPD，不重复计入厂商额定 Host TBW 中已隐含的 WAF。
- 同组对比固定模型、请求负载、容量预算与服务质量（SLO）约束；除按时间统计写入外，同步按完成请求或服务 token 归一化。
- 默认研究精确恢复（明确区分数学等价与逐比特一致）；近似或有损方案须独立标注并报告质量误差。
- 所有文献、框架代码与实验数据必须核验真实来源；未验证机制显式标注为假设，负结果同样记录。
- 论文数字与表格须由脚本从 `results/` 自动导出至 `paper/generated/`，严禁手工抄录。

## 版本控制与关联归档

- 每次动手前检查 `git status`，严禁创建或派生任何 git worktree / worker。
- 完成有意义的阶段改动后执行 `git diff --check`，按单一意图创建清晰的原子 `git commit` 并及时推送至 `origin`。
- 重要阶段性研究报告、核心设计分析与已清洗核心数据，同步按规范归档至 `/home10T/bzx/workspace/my_research_note/projects/mosaic/`（仅暂存本项目的目录与索引更新，不触碰其他并行项目的未提交修改），并独立提交推送。

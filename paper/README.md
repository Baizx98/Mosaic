# Paper（中英双语学术论文）

本目录为 Mosaic 项目的**首要交付目录**，结构对标 Everglint 的 `paper/` 组织方式，后续写作阶段将维护：

- `main-en.tex` / `mosaic-en.pdf`：英文主论文（`pdflatex` / `latexmk` 编译）
- `main-zh.tex` / `mosaic-zh.pdf`：中文同步版主论文（`xelatex` / `latexmk` 编译）
- `references.bib`：全量核验后的 BibTeX 参考文献库
- `Makefile`：一键编译中英文版本并做页数/告警检查（中间文件输出至被忽略的 `build/`）
- `figures/`：出版级矢量/高清图表（PDF + PNG）
- `generated/`：由 `scripts/` 自动导出的 LaTeX 表格片段（严禁手工抄录实验数据）

第一阶段仅保留最小目录占位，待阶段 A–D 收敛核心洞察后正式初始化 TeX 模板与 `Makefile`。

"""Generate publication-grade Phase D+ figures (PDF + 300-DPI PNG) using mist-lavender theme."""

from __future__ import annotations

import csv
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results" / "phaseDplus"
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic styling (mist-lavender palette, four-sided dark-gray frame, inward ticks)
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5,
    "axes.labelsize": 9.0,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "axes.edgecolor": "#4A4E57",
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "axes.grid": False,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Mist-lavender semantic palette
C_MOSAIC2 = "#3B5B92"    # Primary emphasis: deep mist blue
C_MOSAIC1 = "#8B7BB5"    # Lavender: old Mosaic-v1
C_ORACLE  = "#2E7D6F"    # Teal green: offline Oracle
C_L0      = "#B85D5D"    # Muted crimson: L0 Vanilla
C_HISTATE = "#D4884A"    # Warm ochre: HiState
C_MARCONI = "#7A8B99"    # Slate gray: Marconi
C_GANDALF = "#A67C68"    # Earth brown: Gandalf
C_SARIA   = "#5C8FA8"    # Steel blue: SARIA
C_NEGRES  = "#C26D86"    # Muted rose: negative result (DynPart)


def load_csv(name: str) -> list[dict]:
    with open(RES_DIR / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"  Saved {stem}.pdf / .png", flush=True)


def fig1_reblocking_vs_syfi() -> None:
    """Audit A1: Reblocking artifact vs real non-append coding rollbacks."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.75), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Weka & ServeGen exact_end vs bs=1 vs bs>=2 across granularities & modes
    labels = [
        "Weka\nB=64\n(raw)",
        "Weka\nB=256\n(part.)",
        "Weka\nB=256\n(comp.)",
        "Weka\nB=512\n(comp.)",
        "ServeGen\nB=256\n(part.)",
        "ServeGen\nB=256\n(comp.)",
    ]
    exact = np.array([92.83, 23.91, 95.05, 96.02, 0.72, 100.00])
    bs1   = np.array([2.39,  71.92,  2.02,  2.58, 99.28,  0.00])
    bs2p  = np.array([4.78,   4.17,  2.93,  1.40,  0.00,  0.00])
    x = np.arange(len(labels))
    w = 0.56
    ax1.bar(x, exact, width=w, color="#6C8EBF", edgecolor="none", label="Exact end (bs=0)")
    ax1.bar(x, bs1, bottom=exact, width=w, color="#D4884A", edgecolor="none", label="1-block shift (bs=1)")
    ax1.bar(x, bs2p, bottom=exact + bs1, width=w, color="#8B7BB5", edgecolor="none", label="Deep rollback (bs>=2)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.1)
    ax1.tick_params(axis="x", length=0)
    ax1.set_ylabel("Transition Share (%)")
    ax1.set_ylim(0, 114)
    ax1.set_title("(a) Reblocking Artifact Audit (Weka & ServeGen)", fontsize=8.8)
    ax1.annotate("Artifact (3/4=75%)", xy=(1, 96), xytext=(1.9, 104),
                 arrowprops=dict(arrowstyle="->", color="#8C3B00", lw=0.8),
                 fontsize=7.0, color="#8C3B00", fontweight="bold", ha="center",
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=3, frameon=False, fontsize=7.4)

    # Right: Real 1-token TraceLab Syfi Coding (651,768 transitions, ZERO reblocking!)
    cats = ["Exact\n(0 tok)", "Exact+\nOut", "1-64\ntok", "65-256\ntok", ">256\ntok"]
    vals = [0.61, 10.16, 43.76, 13.28, 32.20]
    cols = ["#6C8EBF", "#8FAADC", "#D4884A", "#C46D5E", "#3B5B92"]
    x2 = np.arange(len(cats))
    bars = ax2.bar(x2, vals, width=0.58, color=cols, edgecolor="none")
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.1)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=7.4)
    ax2.tick_params(axis="x", length=0)
    ax2.set_ylabel("Real Transition Share (%)")
    ax2.set_ylim(0, 60)
    ax2.set_title("(b) TraceLab Syfi Coding (1-tok, N=652K)", fontsize=8.8)
    ax2.text(3.15, 52.5, "89.2% genuine\nsuffix rollback!", fontsize=7.3, fontweight="bold", color="#3B5B92", ha="center")

    fig.tight_layout()
    save_fig(fig, "fig1_reblocking_vs_syfi")


def fig2_pareto_dwpd_recompute_ttft() -> None:
    """2x2 Pareto frontier: Host DWPD vs Recompute Tokens (%) and P99 TTFT (ms)."""
    rows = load_csv("eval_main_pareto.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.2))

    panels = [
        ("qwen36_35b_a3b", "agent_blind_holdout", "Qwen3.6-35B | Blind Holdout"),
        ("qwen36_35b_a3b", "syfi_coding",         "Qwen3.6-35B | Syfi Coding"),
        ("gemma4_26b_a4b", "agent_blind_holdout", "Gemma-4-26B | Blind Holdout"),
        ("gemma4_26b_a4b", "syfi_coding",         "Gemma-4-26B | Syfi Coding"),
    ]

    baselines = [
        ("L0_Vanilla",        "L0 Vanilla",    C_L0,      "X", 55),
        ("HiState",           "HiState",       C_HISTATE, "^", 46),
        ("Marconi",           "Marconi",       C_MARCONI, "s", 40),
        ("Gandalf_FairFront", "Gandalf (Fair)",C_GANDALF, "D", 38),
        ("SARIA_FairFront",   "SARIA (Fair)",  C_SARIA,   "v", 46),
        ("Mosaic_V1_Liveness","Mosaic-v1",     C_MOSAIC1, "P", 52),
        ("Oracle_Joint",      "Oracle",        C_ORACLE,  "*", 85),
    ]

    v2_order = [
        "Mosaic_V2_lam1", "Mosaic_V2_lam2", "Mosaic_V2_HighRec",
        "Mosaic_V2_lam10", "Mosaic_V2_Balanced", "Mosaic_V2_lam40",
        "Mosaic_V2_Endurance", "Mosaic_V2_lam150", "Mosaic_V2_UltraLow", "Mosaic_V2_lam600",
    ]

    for idx_p, (mname, wname, title) in enumerate(panels):
        ax = axes[idx_p // 2][idx_p % 2]
        sub = {r["config"]: r for r in rows if r["model"] == mname and r["workload"] == wname}

        # Plot Mosaic-v2 Pareto frontier curve (DWPD vs Recompute Tokens %)
        xs, ys, p99s = [], [], []
        for cname in v2_order:
            if cname in sub:
                xs.append(float(sub[cname]["ssd_host_dwpd"]))
                ys.append(float(sub[cname]["recompute_tokens_ratio"]) * 100.0)
                p99s.append(float(sub[cname]["ttft_p99_ms"]) / 1000.0)
        order = np.argsort(xs)
        xs = np.array(xs)[order]
        ys = np.array(ys)[order]
        ax.plot(xs, ys, "-o", color=C_MOSAIC2, lw=1.8, ms=4.2, zorder=5,
                label="Mosaic-v2 (Pareto sweep)" if idx_p == 0 else None)

        # Highlight frozen Balanced default (lambda=20)
        if "Mosaic_V2_Balanced" in sub:
            bx = float(sub["Mosaic_V2_Balanced"]["ssd_host_dwpd"])
            by = float(sub["Mosaic_V2_Balanced"]["recompute_tokens_ratio"]) * 100.0
            bp99 = float(sub["Mosaic_V2_Balanced"]["ttft_p99_ms"]) / 1000.0
            ax.scatter([bx], [by], color=C_MOSAIC2, s=80, edgecolor="white", linewidth=0.9, zorder=7)
            ann_pos = [
                (bx * 1.15, by + 1.15),   # Q36 Holdout
                (bx * 0.80, by + 1.50),   # Q36 Syfi
                (bx * 0.85, by - 1.15),   # Gem4 Holdout
                (bx * 1.30, by + 1.45),   # Gem4 Syfi
            ][idx_p]
            ax.annotate(f"v2 Bal ({bx:.2f}, {bp99:.1f}s)", xy=(bx, by),
                        xytext=ann_pos,
                        fontsize=6.7, color=C_MOSAIC2, fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color=C_MOSAIC2, lw=0.75))

        # Plot baselines
        for bkey, blab, bcol, bmkr, bsz in baselines:
            if bkey not in sub:
                continue
            r = sub[bkey]
            x = float(r["ssd_host_dwpd"])
            y = float(r["recompute_tokens_ratio"]) * 100.0
            ax.scatter([x], [y], color=bcol, marker=bmkr, s=bsz, zorder=6,
                       label=blab if idx_p == 0 else None)

        ax.set_xscale("log")
        if mname == "qwen36_35b_a3b":
            ax.set_xticks([1, 2, 5, 10, 20, 30])
            ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
            ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        else:
            ax.set_xticks([0.5, 1, 2, 5, 10, 50, 100])
            ax.get_xaxis().set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax.set_title(title, fontsize=8.8)
        if idx_p // 2 == 1:
            ax.set_xlabel("Host SSD Write Rate (DWPD, log; lower-left is better)")
        if idx_p % 2 == 0:
            ax.set_ylabel("Recomputed Tokens (%)")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04),
               ncol=4, frameon=False, fontsize=7.6, columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "fig2_pareto_dwpd_recompute_ttft")


def fig3_ablation_and_invariants() -> None:
    """Component ablation (DWPD + Hit Rate) & SSD Invariant Violations proof."""
    abl = load_csv("eval_ablation_layers.csv")
    main = load_csv("eval_main_pareto.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.95), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Left: Step-by-step ablation on Blind Holdout (Qwen3.6 & Gemma-4)
    steps = [
        ("A0_L0_Vanilla",         "L0"),
        ("A1_+L1_StableFront",    "+L1"),
        ("A2_+L3_WB_EagerAbsorb", "+L3\nEager"),
        ("A3_+L3_LazySupersede",  "+L3\nLazy"),
        ("A5_+L4_JointStaticHaz", "+L4\nStatic"),
        ("A4_+L3_DynPart_NegRes", "DynPart\n(Neg.)"),
        ("A6_Mosaic_V2_Full",     "Mosaic\nv2"),
    ]
    q_map = {r["config"]: r for r in abl if r["model"] == "qwen36_35b_a3b" and r["workload"] == "agent_blind_holdout"}
    g_map = {r["config"]: r for r in abl if r["model"] == "gemma4_26b_a4b" and r["workload"] == "agent_blind_holdout"}

    q_dwpd = [float(q_map[k]["ssd_host_dwpd"]) for k, _ in steps]
    g_dwpd = [float(g_map[k]["ssd_host_dwpd"]) for k, _ in steps]
    x = np.arange(len(steps))
    w = 0.36
    b1 = ax1.bar(x - w / 2, q_dwpd, width=w, color=C_MOSAIC2, edgecolor="none", label="Qwen3.6 (Full+Linear)")
    b2 = ax1.bar(x + w / 2, g_dwpd, width=w, color=C_HISTATE, edgecolor="none", label="Gemma-4 (Full+SWA)")
    # Highlight discarded negative result bar slightly differently
    b1[5].set_color(C_NEGRES)
    b2[5].set_color("#E29CB2")

    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels([s[1] for s in steps], fontsize=7.3)
    ax1.tick_params(axis="x", length=0)
    ax1.set_ylabel("Host SSD DWPD (log scale)")
    ax1.set_ylim(0.3, 350)
    ax1.set_title("(a) Layer-by-Layer Ablation (Blind Holdout)", fontsize=8.8)
    for idx_b in (0, 3, 6):
        ax1.text(x[idx_b] - w / 2, q_dwpd[idx_b] * 1.15, f"{q_dwpd[idx_b]:.1f}", ha="center", va="bottom", fontsize=6.5, color=C_MOSAIC2)
        ax1.text(x[idx_b] + w / 2, g_dwpd[idx_b] * 1.15, f"{g_dwpd[idx_b]:.2f}" if g_dwpd[idx_b] < 2 else f"{g_dwpd[idx_b]:.0f}", ha="center", va="bottom", fontsize=6.5, color="#9C561B")
    ax1.legend(loc="upper right", frameon=False, fontsize=7.3)

    # Right: Max SSD Orphan Full KV Nodes on Blind Holdout (log+1 scale, proving Mosaic-v2 = 0!)
    inv_cfgs = [
        ("HiState",           "HiState"),
        ("Marconi",           "Marconi"),
        ("SARIA_FairFront",   "SARIA"),
        ("Gandalf_FairFront", "Gandalf"),
        ("Mosaic_V1_Liveness","Mosaic\nv1"),
        ("Mosaic_V2_Balanced","Mosaic\nv2"),
    ]
    mq = {r["config"]: r for r in main if r["model"] == "qwen36_35b_a3b" and r["workload"] == "agent_blind_holdout"}
    mg = {r["config"]: r for r in main if r["model"] == "gemma4_26b_a4b" and r["workload"] == "agent_blind_holdout"}
    oq = [int(mq[k]["max_ssd_orphan_nodes"]) for k, _ in inv_cfgs]
    og = [int(mg[k]["max_ssd_orphan_nodes"]) for k, _ in inv_cfgs]
    x2 = np.arange(len(inv_cfgs))
    ax2.bar(x2 - w / 2, [v + 0.5 for v in oq], width=w, color=C_MOSAIC2, edgecolor="none", label="Qwen3.6")
    ax2.bar(x2 + w / 2, [v + 0.5 for v in og], width=w, color=C_HISTATE, edgecolor="none", label="Gemma-4")
    ax2.set_yscale("log")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([c[1] for c in inv_cfgs], fontsize=7.3)
    ax2.tick_params(axis="x", length=0)
    ax2.set_ylabel("Max SSD Orphan Full-KV Nodes")
    ax2.set_xlim(-0.55, 5.75)
    ax2.set_ylim(0.5, 2e5)
    ax2.set_title("(b) SSD No-Orphan Invariant Audit", fontsize=8.8)
    ax2.text(5.0, 2.2, "STRICTLY 0\n(0 Closure\nViolations)", ha="center", va="bottom",
             fontsize=6.8, fontweight="bold", color=C_ORACLE)

    fig.tight_layout()
    save_fig(fig, "fig3_ablation_and_invariants")


def fig4_multigranularity_and_scaling() -> None:
    """Multi-granularity (B=64 vs B=256) consistency + DRAM/SSD scaling."""
    main = load_csv("eval_main_pareto.csv")
    sens = load_csv("eval_dram_ssd_sensitivity.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.5, 2.65))

    # (a) B=256 vs native B=64 DWPD consistency
    cats = ["Q3.6\nB=256", "Q3.6\nB=64", "Gem4\nB=256", "Gem4\nB=64"]
    pairs = [
        ("qwen36_35b_a3b", "agent_coding"),
        ("qwen36_35b_a3b", "agent_coding_b64"),
        ("gemma4_26b_a4b", "agent_coding"),
        ("gemma4_26b_a4b", "agent_coding_b64"),
    ]
    x = np.arange(len(cats))
    w = 0.25
    for idx_c, (ck, clab, ccol) in enumerate([
        ("L0_Vanilla", "L0 Vanilla", C_L0),
        ("SARIA_FairFront", "SARIA (Fair)", C_SARIA),
        ("Mosaic_V2_Balanced", "Mosaic-v2", C_MOSAIC2),
    ]):
        vals = [
            float([r for r in main if r["model"] == m and r["workload"] == wl and r["config"] == ck][0]["ssd_host_dwpd"])
            for m, wl in pairs
        ]
        ax1.bar(x + (idx_c - 1) * w, vals, width=w, color=ccol, edgecolor="none", label=clab)
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=7.0)
    ax1.tick_params(axis="x", length=0)
    ax1.set_ylabel("Host SSD DWPD (log)")
    ax1.set_ylim(0.3, 300)
    ax1.set_title("(a) Native B=64 vs B=256", fontsize=8.5)

    # (b) DRAM Capacity Scaling (16, 32, 64 GiB) on Qwen3.6 Blind Holdout
    drams = [16, 32, 64]
    for ck, clab, ccol, mkr in [
        ("L0_Vanilla", "L0 Vanilla", C_L0, "X"),
        ("SARIA_FairFront", "SARIA (Fair)", C_SARIA, "v"),
        ("Mosaic_V1_Liveness", "Mosaic-v1", C_MOSAIC1, "P"),
        ("Mosaic_V2_Balanced", "Mosaic-v2", C_MOSAIC2, "o"),
    ]:
        ys = [
            float([r for r in sens if r["model"] == "qwen36_35b_a3b" and r["workload"] == "agent_blind_holdout"
                   and int(float(r["dram_gib"])) == d and int(float(r["ssd_gib"])) == 224 and r["config"] == ck][0]["ssd_host_dwpd"])
            for d in drams
        ]
        ax2.plot(drams, ys, f"-{mkr}", color=ccol, lw=1.6, ms=4.8, label=clab)
    ax2.set_xticks(drams)
    ax2.set_xlabel("DRAM Capacity (GiB)")
    ax2.set_ylabel("Host SSD DWPD")
    ax2.set_ylim(0, 15.0)
    ax2.set_title("(b) DRAM Scaling (Qwen3.6)", fontsize=8.5)
    ax2.annotate("1.55 DWPD\n(7.2x vs L0)", xy=(64, 1.55), xytext=(41, 4.4),
                 fontsize=6.8, color=C_MOSAIC2, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_MOSAIC2, lw=0.7))

    # (c) Tight SSD Scaling (64, 112, 224 GiB) — P99 TTFT on Qwen3.6 Blind Holdout
    ssds = [64, 112, 224]
    for ck, clab, ccol, mkr in [
        ("L0_Vanilla", "L0 Vanilla", C_L0, "X"),
        ("SARIA_FairFront", "SARIA (Fair)", C_SARIA, "v"),
        ("Mosaic_V1_Liveness", "Mosaic-v1", C_MOSAIC1, "P"),
        ("Mosaic_V2_Balanced", "Mosaic-v2", C_MOSAIC2, "o"),
    ]:
        ys = [
            float([r for r in sens if r["model"] == "qwen36_35b_a3b" and r["workload"] == "agent_blind_holdout"
                   and int(float(r["dram_gib"])) == 32 and int(float(r["ssd_gib"])) == s and r["config"] == ck][0]["ttft_p99_ms"]) / 1000.0
            for s in ssds
        ]
        ax3.plot(ssds, ys, f"-{mkr}", color=ccol, lw=1.6, ms=4.8, label=clab)
    ax3.set_xticks(ssds)
    ax3.set_xlabel("SSD Capacity (GiB)")
    ax3.set_ylabel("P99 TTFT (s)")
    ax3.set_ylim(2.0, 7.8)
    ax3.set_title("(c) Tight SSD P99 (Qwen3.6)", fontsize=8.5)
    ax3.annotate("No-Orphan wins\n4.6s vs 7.0s!", xy=(64, 4.628), xytext=(100, 2.55),
                 fontsize=6.8, color=C_MOSAIC2, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_MOSAIC2, lw=0.7))

    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07),
               ncol=4, frameon=False, fontsize=7.6)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_fig(fig, "fig4_multigranularity_and_scaling")


def fig5_clean_mqsim_physical_nand() -> None:
    """Clean overlap-free MQSim physical TLC NAND DWPD & WAF comparison."""
    rows = load_csv("eval_mqsim_clean_waf.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.85), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Physical NAND DWPD (log scale) across 4 workload/model pairs at 224 GiB
    groups = [
        ("qwen36_35b_a3b", "agent_blind_holdout", "Qwen3.6\nHoldout"),
        ("qwen36_35b_a3b", "syfi_coding",         "Qwen3.6\nSyfi"),
        ("gemma4_26b_a4b", "agent_blind_holdout", "Gemma-4\nHoldout"),
        ("gemma4_26b_a4b", "syfi_coding",         "Gemma-4\nSyfi"),
    ]
    cfgs = [
        ("L0_Vanilla",          "L0 Vanilla",     C_L0),
        ("HiState",             "HiState",        C_HISTATE),
        ("SARIA_FairFront",     "SARIA (Fair)",   C_SARIA),
        ("Mosaic_V1_Liveness",  "Mosaic-v1",      C_MOSAIC1),
        ("Mosaic_V2_Balanced",  "Mosaic-v2 Bal",  C_MOSAIC2),
        ("Mosaic_V2_Endurance", "Mosaic-v2 End",  C_ORACLE),
    ]
    x = np.arange(len(groups))
    w = 0.13
    for i, (ck, clab, ccol) in enumerate(cfgs):
        vals = [
            float([r for r in rows if r["model"] == m and r["workload"] == wl and int(float(r["ssd_gib"])) == 224 and r["config"] == ck][0]["physical_nand_dwpd"])
            for m, wl, _ in groups
        ]
        bars = ax1.bar(x + (i - 2.5) * w, vals, width=w, color=ccol, edgecolor="none", label=clab)
        if ck == "Mosaic_V2_Balanced":
            for bx, v in zip(bars, vals):
                ax1.text(bx.get_x() + bx.get_width() / 2, v * 1.25, f"{v:.1f}" if v >= 1.5 else f"{v:.2f}",
                         ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=C_MOSAIC2)
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels([g[2] for g in groups], fontsize=7.6)
    ax1.tick_params(axis="x", length=0)
    ax1.set_ylabel("Physical NAND DWPD (MQSim, log)")
    ax1.set_ylim(0.3, 350)
    ax1.set_title("(a) Physical TLC NAND DWPD (0 LBA Overlaps)", fontsize=8.8)

    # Right: Device WAF on Qwen3.6 Blind Holdout (224G & 112G) + Syfi (224G)
    waf_groups = [
        ("agent_blind_holdout", 224, "Holdout\n224G"),
        ("agent_blind_holdout", 112, "Holdout\n112G"),
        ("syfi_coding",         224, "Syfi\n224G"),
        ("agent_chat_mixed",    224, "Mixed\n224G"),
    ]
    x2 = np.arange(len(waf_groups))
    w2 = 0.23
    for i, (ck, clab, ccol) in enumerate([
        ("L0_Vanilla",         "L0 Vanilla",    C_L0),
        ("Mosaic_V1_Liveness", "Mosaic-v1",     C_MOSAIC1),
        ("Mosaic_V2_Balanced", "Mosaic-v2 Bal", C_MOSAIC2),
    ]):
        wafs = [
            float([r for r in rows if r["model"] == "qwen36_35b_a3b" and r["workload"] == wl and int(float(r["ssd_gib"])) == sg and r["config"] == ck][0]["device_waf"])
            for wl, sg, _ in waf_groups
        ]
        bars = ax2.bar(x2 + (i - 1) * w2, wafs, width=w2, color=ccol, edgecolor="none")
        for bx, v in zip(bars, wafs):
            if ck in ("Mosaic_V1_Liveness", "Mosaic_V2_Balanced"):
                ax2.text(bx.get_x() + bx.get_width() / 2, v + 0.004, f"{v:.3f}",
                         ha="center", va="bottom", fontsize=6.0, rotation=90, color="#333")
    ax2.axhline(1.0, color="#666", lw=0.7, ls="--")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([g[2] for g in waf_groups], fontsize=7.4)
    ax2.tick_params(axis="x", length=0)
    ax2.set_ylabel("MQSim Physical Device WAF")
    ax2.set_ylim(0.98, 1.21)
    ax2.set_title("(b) Clean FTL WAF (Qwen3.6 TLC)", fontsize=8.8)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07),
               ncol=6, frameon=False, fontsize=7.2, columnspacing=0.8, handletextpad=0.35)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save_fig(fig, "fig5_clean_mqsim_physical_nand")


def main():
    print("[Plot] Generating Phase D+ publication figures...", flush=True)
    fig1_reblocking_vs_syfi()
    fig2_pareto_dwpd_recompute_ttft()
    fig3_ablation_and_invariants()
    fig4_multigranularity_and_scaling()
    fig5_clean_mqsim_physical_nand()
    print("[Plot] Done!", flush=True)


if __name__ == "__main__":
    main()

"""Phase C: Six-Layer Optimization Bounds, Overlap Decomposition, Sensitivity, and Real MQSim Physical WAF.

Evaluates:
  1. Layer-by-layer standalone, cumulative, and oracle upper bounds for:
     - Qwen3.6-35B-A3B (Full + Linear/GDN)
     - Gemma-4-26B-A4B (Full + SWA)
     - Qwen3-30B-A3B (Pure Full reference)
     across all 4 primary real production workloads.
  2. DRAM capacity sensitivity (16 / 32 / 64 / 128 / 256 GiB) and Anchor Stride tradeoff (Layer 6).
  3. Real unmodified MQSim physical TLC SSD simulations (including steady-state GC relay)
     comparing Single-Stream, Type-Split, Role-LifeKV, and Co-Invalidation + Proactive TRIM.

Outputs:
  - results/phaseC/layer_bounds.csv
  - results/phaseC/dram_sensitivity.csv
  - results/phaseC/mqsim_waf.csv
  - results/phaseC/summary.json
  - results/figures/fig_c1_layer_waterfall.{pdf,png}
  - results/figures/fig_c2_dram_sensitivity_and_replay.{pdf,png}
  - results/figures/fig_c3_mqsim_physical_waf.{pdf,png}
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mosaic.models import ModelSpec, load_config
from mosaic.mqsim_runner import run_mqsim_tlc
from mosaic.simulator import SimConfig, _precompute_oracle_sets, run_simulation
from mosaic.trace import load_trace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


PRIMARY_WORKLOADS = [
    "agent_coding",
    "agent_subagent",
    "agent_chat_mixed",
    "agent_chat_balanced",
]


def _dump_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def build_layer_configs_linear() -> list[SimConfig]:
    """Six-layer decomposition configs for Qwen3.6-35B-A3B (Full + Linear)."""
    return [
        # Baselines
        SimConfig(
            name="L0_Every4Blk_WT",
            ckpt_placement="every_4blk",
            dram_write_mode="write_through",
            dram_version_absorb=False,
            ssd_admission="all",
        ),
        SimConfig(
            name="L0_PerTurnTail_WT",
            ckpt_placement="per_turn_tail",
            dram_write_mode="write_through",
            dram_version_absorb=False,
            ssd_admission="all",
        ),
        # Layer 1 standalone (write-through to isolate pure materialization gain)
        SimConfig(
            name="L1_SealedAdaptive_WT",
            ckpt_placement="sealed_adaptive",
            safety_anchor_stride=32,
            dram_write_mode="write_through",
            dram_version_absorb=False,
            ssd_admission="all",
        ),
        SimConfig(
            name="L1_BranchOracle_WT",
            ckpt_placement="branch_oracle",
            dram_write_mode="write_through",
            dram_version_absorb=False,
            ssd_admission="all",
        ),
        # Layer 2 lossy sensitivity (explicitly labeled approximate/lossy like PrefixChain 0.05x)
        SimConfig(
            name="L2_LossyCkpt005x_WT",
            ckpt_placement="every_4blk",
            ckpt_compress_ratio=0.05,
            dram_write_mode="write_through",
            dram_version_absorb=False,
            ssd_admission="all",
        ),
        # Layer 3 standalone (write-back + version absorb on top of L0)
        SimConfig(
            name="L3_DRAMAbsorb_Only",
            ckpt_placement="every_4blk",
            dram_write_mode="write_back",
            dram_version_absorb=True,
            ssd_admission="all",
        ),
        # Layer 1 + Layer 3 cumulative (exposes L1<->L3 synergy!)
        SimConfig(
            name="L1_L3_Sealed_DRAMAbsorb",
            ckpt_placement="sealed_adaptive",
            safety_anchor_stride=32,
            dram_write_mode="write_back",
            dram_version_absorb=True,
            ssd_admission="all",
        ),
        # Layer 4 standalone (on top of L0 write-back without L1/L3 absorb)
        SimConfig(
            name="L4_JointPersist_Only",
            ckpt_placement="every_4blk",
            dram_write_mode="write_back",
            dram_version_absorb=False,
            ssd_admission="mosaic_recovery_set",
            anchor_min_stride_blocks=16,
            full_kv_min_hits_for_ssd=2,
            proactive_trim=True,
        ),
        # Cumulative L1 + L3 + L4 (Causal Mosaic!)
        SimConfig(
            name="L1_L3_L4_MosaicCausal",
            ckpt_placement="sealed_adaptive",
            safety_anchor_stride=32,
            dram_write_mode="write_back",
            dram_version_absorb=True,
            ssd_admission="mosaic_recovery_set",
            anchor_min_stride_blocks=16,
            full_kv_min_hits_for_ssd=2,
            proactive_trim=True,
        ),
        # Ideal Oracle Upper Bound (L1 + L3 + L4 Oracle)
        SimConfig(
            name="L1_L3_L4_OracleBound",
            ckpt_placement="branch_oracle",
            dram_write_mode="write_back",
            dram_version_absorb=True,
            ssd_admission="oracle_ssd_read",
            proactive_trim=True,
        ),
    ]


def build_layer_configs_swa() -> list[SimConfig]:
    """Six-layer decomposition configs for Gemma-4-26B-A4B (Full + SWA)."""
    return [
        # Baselines
        SimConfig(
            name="L0_DedupAllSWA_WT",
            swa_materialization="all_blocks",
            dram_write_mode="write_through",
            dram_version_absorb=False,
            ssd_admission="all",
        ),
        SimConfig(
            name="L0_SnapshotTurnSWA_WT",
            swa_materialization="snapshot_per_turn",
            dram_write_mode="write_through",
            dram_version_absorb=False,
            ssd_admission="all",
        ),
        # Layer 1+2 standalone (Frontier-only + block dedup, still write-through)
        SimConfig(
            name="L1_L2_FrontierDedup_WT",
            ckpt_placement="sealed_adaptive",
            swa_materialization="frontier_dedup",
            dram_write_mode="write_through",
            dram_version_absorb=False,
            ssd_admission="all",
        ),
        SimConfig(
            name="L1_UsefulSWAOracle_WT",
            swa_materialization="useful_oracle",
            dram_write_mode="write_through",
            dram_version_absorb=False,
            ssd_admission="all",
        ),
        # Layer 3 standalone (DRAM write-back on top of L0)
        SimConfig(
            name="L3_DRAMWriteBack_Only",
            swa_materialization="all_blocks",
            dram_write_mode="write_back",
            dram_version_absorb=False,
            ssd_admission="all",
        ),
        # Cumulative L1 + L2 + L3 (Frontier-Dedup + DRAM Version-Overwrite Absorption)
        SimConfig(
            name="L1_L2_L3_Frontier_DRAMAbsorb",
            ckpt_placement="sealed_adaptive",
            swa_materialization="frontier_dedup",
            dram_write_mode="write_back",
            dram_version_absorb=True,
            ssd_admission="all",
        ),
        # Cumulative L1 + L2 + L3 + L4 (Causal Mosaic Exact!)
        SimConfig(
            name="L1_L2_L3_L4_MosaicExact",
            ckpt_placement="sealed_adaptive",
            swa_materialization="frontier_dedup",
            dram_write_mode="write_back",
            dram_version_absorb=True,
            ssd_admission="mosaic_recovery_set",
            full_kv_min_hits_for_ssd=2,
            proactive_trim=True,
        ),
        # Ideal Oracle Upper Bound (Exact SWA)
        SimConfig(
            name="L1_L3_L4_OracleExact",
            swa_materialization="useful_oracle",
            dram_write_mode="write_back",
            dram_version_absorb=True,
            ssd_admission="oracle_ssd_read",
            proactive_trim=True,
        ),
        # Layer 6 Explicit Approximate Extension: Bounded Replay (No SWA on SSD)
        SimConfig(
            name="L6_BoundedReplay_Approx",
            swa_materialization="bounded_replay_approx",
            dram_write_mode="write_back",
            dram_version_absorb=True,
            ssd_admission="mosaic_recovery_set",
            full_kv_min_hits_for_ssd=2,
            proactive_trim=True,
        ),
    ]


def _run_one_mqsim_job(job: dict) -> dict:
    """Worker to run simulation + real unmodified MQSim physical TLC replay."""
    models, workloads = load_config(ROOT / "configs/models.yaml")
    model = models[job["model"]]
    reqs = load_trace(workloads[job["workload"]].path)
    cfg = job["cfg"]
    sim = run_simulation(reqs, model, cfg, workload_name=job["workload"])
    run_dir = ROOT / "runs" / "phaseC_mqsim" / job["tag"]
    phys = run_mqsim_tlc(
        sim.ssd_events,
        work_dir=run_dir,
        run_name=job["tag"],
        relay_count=job["relay_count"],
    )
    out = sim.to_flat_dict()
    out.update({
        "tag": job["tag"],
        "stream_mode": cfg.ssd_stream_mode,
        "trim_on_eviction": cfg.trim_on_eviction,
        "proactive_trim": cfg.proactive_trim,
        "relay_count": job["relay_count"],
        "ssd_gib": cfg.ssd_gib,
        "mqsim_host_write_mib": round(phys.host_write_bytes / (1024**2), 2),
        "mqsim_nand_prog_mib": round(phys.nand_programmed_bytes / (1024**2), 2),
        "mqsim_effective_trim_mib": round(phys.effective_trimmed_bytes / (1024**2), 2),
        "mqsim_device_waf": round(phys.device_waf, 4),
        "mqsim_gc_execs": phys.gc_execution_count,
        "mqsim_gc_page_progs": phys.gc_page_program_count,
        "mqsim_total_erases": phys.total_block_erases,
        "mqsim_max_erase": phys.max_block_erase_count,
        # Combined Host * WAF physical wear in scaled full-drive GiB (single 6h window equivalent)
        "effective_nand_write_gib_6h": round((sim.ssd_write_bytes_total / (1024**3)) * phys.device_waf, 3),
        "effective_nand_dwpd": round(sim.ssd_host_dwpd * phys.device_waf, 4),
    })
    return out


def setup_plot_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.2,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })


def plot_phaseC_figures(
    layer_rows: list[dict],
    sens_rows: list[dict],
    waf_rows: list[dict],
    fig_dir: Path,
):
    setup_plot_style()
    fig_dir.mkdir(parents=True, exist_ok=True)
    C_FULL = "#4C6A92"
    C_LIN = "#C85A53"
    C_SWA = "#7E6BA8"
    C_GREEN = "#4F8F6F"
    C_GOLD = "#D99B38"
    C_GRAY = "#8C929A"

    # -------------------------------------------------------------------------
    # Figure C1: Layer-by-Layer Host Write Waterfall & Hit-Rate Preservation
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))

    # Panel (a): Qwen3.6-35B-A3B on agent_coding & agent_chat_mixed
    ax = axes[0]
    lin_order = [
        ("L0\nEvery4Blk", "L0_Every4Blk_WT"),
        ("L1\nSealed", "L1_SealedAdaptive_WT"),
        ("L3 Only\nDRAMAbs", "L3_DRAMAbsorb_Only"),
        ("L1+L3\nSynergy", "L1_L3_Sealed_DRAMAbsorb"),
        ("L1+L3+L4\nMosaic", "L1_L3_L4_MosaicCausal"),
        ("Oracle\nBound", "L1_L3_L4_OracleBound"),
    ]
    x = np.arange(len(lin_order))
    bw = 0.34
    w_cod = [
        [r for r in layer_rows if r["model"] == "qwen36_35b_a3b" and r["workload"] == "agent_coding" and r["config"] == cid][0]
        for _, cid in lin_order
    ]
    w_mix = [
        [r for r in layer_rows if r["model"] == "qwen36_35b_a3b" and r["workload"] == "agent_chat_mixed" and r["config"] == cid][0]
        for _, cid in lin_order
    ]
    y_cod = [r["ssd_write_gib"] for r in w_cod]
    y_mix = [r["ssd_write_gib"] for r in w_mix]
    ax.bar(x - bw / 2, y_cod, bw, label="Agent-Coding (Host GiB)", color=C_FULL)
    ax.bar(x + bw / 2, y_mix, bw, label="Agent+Chat-Mixed (Host GiB)", color=C_LIN)
    for xi, yc, ym in zip(x, y_cod, y_mix):
        ax.text(xi - bw / 2, yc + 60, f"{yc:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        ax.text(xi + bw / 2, ym + 60, f"{ym:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([t for t, _ in lin_order], fontsize=7.8)
    ax.set_ylabel("SSD Host Writes in 6h (GiB)")
    ax.set_title("(a) Qwen3.6-35B (Full+Linear): 6-Layer Write Reduction")
    ax.set_ylim(0, max(max(y_cod), max(y_mix)) * 1.18)
    ax.legend(frameon=False, loc="upper right")

    # Panel (b): Gemma-4-26B-A4B on agent_coding & agent_chat_mixed
    ax = axes[1]
    swa_order = [
        ("L0\nAllSWA", "L0_DedupAllSWA_WT"),
        ("L1+L2\nFrontier", "L1_L2_FrontierDedup_WT"),
        ("L3 Only\nDRAM-WB", "L3_DRAMWriteBack_Only"),
        ("L1+2+3\nAbsorb", "L1_L2_L3_Frontier_DRAMAbsorb"),
        ("L1-4\nMosaic", "L1_L2_L3_L4_MosaicExact"),
        ("Oracle\nExact", "L1_L3_L4_OracleExact"),
        ("L6\nApprox*", "L6_BoundedReplay_Approx"),
    ]
    x = np.arange(len(swa_order))
    s_cod = [
        [r for r in layer_rows if r["model"] == "gemma4_26b_a4b" and r["workload"] == "agent_coding" and r["config"] == cid][0]
        for _, cid in swa_order
    ]
    s_mix = [
        [r for r in layer_rows if r["model"] == "gemma4_26b_a4b" and r["workload"] == "agent_chat_mixed" and r["config"] == cid][0]
        for _, cid in swa_order
    ]
    yc = [r["ssd_write_gib"] for r in s_cod]
    ym = [r["ssd_write_gib"] for r in s_mix]
    ax.bar(x - bw / 2, yc, bw, label="Agent-Coding (Host GiB)", color=C_SWA)
    ax.bar(x + bw / 2, ym, bw, label="Agent+Chat-Mixed (Host GiB)", color=C_GREEN)
    for xi, a, b in zip(x, yc, ym):
        ax.text(xi - bw / 2, a + 120, f"{a:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        ax.text(xi + bw / 2, b + 120, f"{b:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([t for t, _ in swa_order], fontsize=7.6)
    ax.set_ylabel("SSD Host Writes in 6h (GiB)")
    ax.set_title("(b) Gemma-4-26B (Full+SWA): 6-Layer Write Reduction")
    ax.set_ylim(0, max(max(yc), max(ym)) * 1.18)
    ax.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_c1_layer_waterfall.pdf")
    fig.savefig(fig_dir / "fig_c1_layer_waterfall.png")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure C2: DRAM Capacity Sensitivity (16–256 GiB) on Agent-Coding
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.8))
    dram_sizes = sorted({r["dram_gib"] for r in sens_rows})

    for ax_i, (mname, mlabel) in enumerate([
        ("qwen36_35b_a3b", "Qwen3.6-35B (Full+Linear)"),
        ("gemma4_26b_a4b", "Gemma-4-26B (Full+SWA)"),
    ]):
        ax = axes[ax_i]
        for pol, lbl, col, mk in [
            ("L0_Naive", "L0 Naive Write-Through", C_GRAY, "s"),
            ("L1_L3_Absorb", "L1+L3 DRAM Absorb Only", C_GOLD, "^"),
            ("Mosaic_Causal", "L1+L3+L4 Mosaic (Causal)", C_FULL if ax_i == 0 else C_SWA, "o"),
            ("Oracle_Exact", "Oracle Exact Bound", C_GREEN, "D"),
        ]:
            sub = [
                r for r in sens_rows
                if r["model"] == mname and r["policy"] == pol and r["workload"] == "agent_coding"
            ]
            sub.sort(key=lambda r: r["dram_gib"])
            if sub:
                ax.plot(
                    [r["dram_gib"] for r in sub],
                    [r["ssd_host_dwpd"] for r in sub],
                    marker=mk, lw=1.9, ms=5.5, color=col, label=lbl,
                )
        ax.set_xscale("log", base=2)
        ax.set_xticks(dram_sizes)
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("Host DRAM Capacity (GiB)")
        ax.set_ylabel("SSD Host DWPD (448 GiB TLC)")
        ax.set_title(f"({'a' if ax_i == 0 else 'b'}) {mlabel} DRAM Sensitivity (Agent-Coding)")
        ax.legend(frameon=False, loc="center right", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_c2_dram_sensitivity_and_replay.pdf")
    fig.savefig(fig_dir / "fig_c2_dram_sensitivity_and_replay.png")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure C3: Real MQSim Physical Device WAF & Effective NAND DWPD
    # -------------------------------------------------------------------------
    if waf_rows:
        fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.9))

        # Panel (a): Device WAF across placement / TRIM modes on Qwen3.6 & Gemma-4
        ax = axes[0]
        show_tags = [
            ("L0\nNoTRIM", "q36_l0_notrim"),
            ("L0\nTRIM", "q36_l0_trim"),
            ("Mosaic\nNoTRIM", "q36_mosaic_notrim"),
            ("Mosaic\nSingle+T", "q36_mosaic_single"),
            ("Mosaic\nTypeSplit", "q36_mosaic_type"),
            ("Mosaic\nCoInv+T", "q36_mosaic_coinv"),
        ]
        by_tag = {r["tag"]: r for r in waf_rows}
        present = [(lbl, by_tag[t]) for lbl, t in show_tags if t in by_tag]
        xp = np.arange(len(present))
        wafs = [r["mqsim_device_waf"] for _, r in present]
        cols = [C_LIN, C_GOLD, C_GRAY, C_FULL, C_SWA, C_GREEN][:len(present)]
        ax.bar(xp, wafs, 0.56, color=cols)
        for xi, wv in zip(xp, wafs):
            ax.text(xi, wv + 0.03, f"{wv:.2f}×", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        ax.axhline(1.0, color="black", lw=0.9, ls=":")
        ax.set_xticks(xp)
        ax.set_xticklabels([lbl for lbl, _ in present], fontsize=7.8)
        ax.set_ylabel("MQSim Physical Device WAF")
        ax.set_ylim(0, max(wafs) * 1.22)
        ax.set_title("(a) Real MQSim Device WAF (Qwen3.6, Steady-State GC)")

        # Panel (b): Effective Physical NAND DWPD (Host DWPD × MQSim WAF) — Log scale!
        ax = axes[1]
        comp_tags = [
            ("Qwen3.6\nL0 Naive", "q36_l0_notrim", C_LIN),
            ("Qwen3.6\nMosaic (Log)", "q36_mosaic_notrim", C_GREEN),
            ("Gemma-4\nL0 Naive", "g4_l0_notrim", C_SWA),
            ("Gemma-4\nMosaic Exact", "g4_mosaic_notrim", C_FULL),
            ("Gemma-4\nApprox BR*", "g4_approx_coinv", C_GOLD),
        ]
        pres_b = [(lbl, by_tag[t], col) for lbl, t, col in comp_tags if t in by_tag]
        xb = np.arange(len(pres_b))
        h_dwpd = [r["ssd_host_dwpd"] for _, r, _ in pres_b]
        n_dwpd = [r["effective_nand_dwpd"] for _, r, _ in pres_b]
        bw2 = 0.34
        ax.bar(xb - bw2 / 2, h_dwpd, bw2, label="Host DWPD", color=C_FULL, alpha=0.85)
        ax.bar(xb + bw2 / 2, n_dwpd, bw2, label="NAND DWPD (Host × MQSim WAF)", color=C_LIN, alpha=0.90)
        for xi, hd, nd in zip(xb, h_dwpd, n_dwpd):
            ax.text(xi + bw2 / 2, nd * 1.12, f"{nd:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax.set_yscale("log")
        ax.set_ylim(2, 1400)
        ax.set_xticks(xb)
        ax.set_xticklabels([lbl for lbl, _, _ in pres_b], fontsize=7.8)
        ax.set_ylabel("DWPD on 224 GiB TLC SSD (log scale)")
        ax.set_title("(b) Host DWPD vs Physical NAND DWPD (Real MQSim)")
        ax.legend(frameon=False, loc="upper right", fontsize=7.6)

        fig.tight_layout()
        fig.savefig(fig_dir / "fig_c3_mqsim_physical_waf.pdf")
        fig.savefig(fig_dir / "fig_c3_mqsim_physical_waf.png")
        plt.close(fig)


def _run_sim_batch_for_workload(args: tuple) -> tuple[list[dict], list[dict]]:
    """Run all 6-layer configs + DRAM sensitivity configs for one workload in a worker process."""
    wname, do_sens = args
    models, workloads = load_config(ROOT / "configs/models.yaml")
    reqs = load_trace(workloads[wname].path)
    oracle_cache = _precompute_oracle_sets(reqs, swa_window_blocks=4)

    l_rows: list[dict] = []
    # Pure Full reference
    m_full = models["qwen3_30b_a3b"]
    for cfg in [
        SimConfig(name="PureFull_L0_WT", dram_write_mode="write_through", ssd_admission="all"),
        SimConfig(name="PureFull_WB_2Hit", dram_write_mode="write_back", ssd_admission="saria_2hit"),
    ]:
        l_rows.append(run_simulation(reqs, m_full, cfg, workload_name=wname, oracle_cache=oracle_cache).to_flat_dict())

    # Qwen3.6-35B-A3B (Full + Linear)
    m_lin = models["qwen36_35b_a3b"]
    for cfg in build_layer_configs_linear():
        l_rows.append(run_simulation(reqs, m_lin, cfg, workload_name=wname, oracle_cache=oracle_cache).to_flat_dict())

    # Gemma-4-26B-A4B (Full + SWA)
    m_swa = models["gemma4_26b_a4b"]
    for cfg in build_layer_configs_swa():
        l_rows.append(run_simulation(reqs, m_swa, cfg, workload_name=wname, oracle_cache=oracle_cache).to_flat_dict())

    s_rows: list[dict] = []
    if do_sens:
        for dram_g in (16.0, 32.0, 64.0, 128.0, 256.0):
            for pol_lbl, cfg in [
                ("L0_Naive", SimConfig(name="L0", dram_gib=dram_g, ckpt_placement="every_4blk", dram_write_mode="write_through")),
                ("L1_L3_Absorb", SimConfig(name="L13", dram_gib=dram_g, ckpt_placement="sealed_adaptive", safety_anchor_stride=32, dram_write_mode="write_back", dram_version_absorb=True)),
                ("Mosaic_Causal", SimConfig(name="Mosaic", dram_gib=dram_g, ckpt_placement="sealed_adaptive", safety_anchor_stride=32, dram_write_mode="write_back", dram_version_absorb=True, ssd_admission="mosaic_recovery_set", anchor_min_stride_blocks=16, full_kv_min_hits_for_ssd=2, proactive_trim=True)),
                ("Oracle_Exact", SimConfig(name="Oracle", dram_gib=dram_g, ckpt_placement="branch_oracle", dram_write_mode="write_back", dram_version_absorb=True, ssd_admission="oracle_ssd_read", proactive_trim=True)),
            ]:
                d = run_simulation(reqs, m_lin, cfg, workload_name=wname, oracle_cache=oracle_cache).to_flat_dict()
                d["dram_gib"] = dram_g
                d["policy"] = pol_lbl
                s_rows.append(d)

            for pol_lbl, cfg in [
                ("L0_Naive", SimConfig(name="L0", dram_gib=dram_g, swa_materialization="all_blocks", dram_write_mode="write_through")),
                ("L1_L3_Absorb", SimConfig(name="L13", dram_gib=dram_g, ckpt_placement="sealed_adaptive", swa_materialization="frontier_dedup", dram_write_mode="write_back", dram_version_absorb=True)),
                ("Mosaic_Causal", SimConfig(name="Mosaic", dram_gib=dram_g, ckpt_placement="sealed_adaptive", swa_materialization="frontier_dedup", dram_write_mode="write_back", dram_version_absorb=True, ssd_admission="mosaic_recovery_set", full_kv_min_hits_for_ssd=2, proactive_trim=True)),
                ("Oracle_Exact", SimConfig(name="Oracle", dram_gib=dram_g, swa_materialization="useful_oracle", dram_write_mode="write_back", dram_version_absorb=True, ssd_admission="oracle_ssd_read", proactive_trim=True)),
            ]:
                d = run_simulation(reqs, m_swa, cfg, workload_name=wname, oracle_cache=oracle_cache).to_flat_dict()
                d["dram_gib"] = dram_g
                d["policy"] = pol_lbl
                s_rows.append(d)

    return l_rows, s_rows


def main():
    out_dir = ROOT / "results/phaseC"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = ROOT / "results/figures"
    reuse_csv = "--only-mqsim" in sys.argv and (out_dir / "layer_bounds.csv").exists() and (out_dir / "dram_sensitivity.csv").exists()

    if reuse_csv:
        print("[Phase C] Reusing existing layer_bounds.csv and dram_sensitivity.csv...", flush=True)
        with open(out_dir / "layer_bounds.csv", "r", encoding="utf-8") as f:
            layer_rows = []
            for row in csv.DictReader(f):
                layer_rows.append({
                    k: (int(v) if k in ("requests", "dram_absorbed_ckpts", "dram_absorbed_swas", "ssd_evicts")
                        else float(v) if k not in ("config", "model", "workload") else v)
                    for k, v in row.items()
                })
        with open(out_dir / "dram_sensitivity.csv", "r", encoding="utf-8") as f:
            sens_rows = []
            for row in csv.DictReader(f):
                sens_rows.append({
                    k: (int(v) if k in ("requests", "dram_absorbed_ckpts", "dram_absorbed_swas", "ssd_evicts")
                        else float(v) if k not in ("config", "model", "workload", "policy") else v)
                    for k, v in row.items()
                })
    else:
        # 1 & 2. Parallel 6-layer decomposition + DRAM sensitivity across 4 workloads
        print("[Phase C] Running 6-layer decomposition & DRAM sensitivity in parallel...", flush=True)
        layer_rows = []
        sens_rows = []
        w_tasks = [(w, w in ("agent_coding", "agent_chat_mixed")) for w in PRIMARY_WORKLOADS]
        with ProcessPoolExecutor(max_workers=4) as ex:
            for l_r, s_r in ex.map(_run_sim_batch_for_workload, w_tasks):
                layer_rows.extend(l_r)
                sens_rows.extend(s_r)

        _dump_csv(out_dir / "layer_bounds.csv", layer_rows)
        _dump_csv(out_dir / "dram_sensitivity.csv", sens_rows)

        print("\n=== Phase C: 6-Layer Decomposition (agent_coding & agent_chat_mixed) ===", flush=True)
        for wshow in ("agent_coding", "agent_chat_mixed"):
            print(f"--- {wshow} ---", flush=True)
            for r in layer_rows:
                if r["workload"] == wshow:
                    print(
                        f"  {r['model']:16s} | {r['config']:28s} | W={r['ssd_write_gib']:7.1f} GiB "
                        f"(DWPD={r['ssd_host_dwpd']:6.2f}) | Hit={r['effective_hit_rate']:.3f} "
                        f"| Orphan={r['orphan_full_ratio']:.3f} | SkipFLOP={r['skipped_flops_ratio']:.3f} "
                        f"| Waste={r['ssd_wasted_write_ratio']:.2%}",
                        flush=True,
                    )

    # 3. Real Unmodified MQSim Physical TLC SSD WAF & GC Experiments!
    # Run on agent_chat_mixed (strongest long/short lifetime intermixing -> strictest WAF test!)
    # Use 224 GiB logical TLC SSD (1:128 scaled -> exact 1,792 MiB MQSim logical TLC, OP=22.2%)
    # with relay_count=1 (100% authentic non-repeating 6-hour trace! Writes 1.7x-20x drive capacity ->
    # genuine steady-state FTL GC with ZERO artificial replay collisions!).
    print("\n[Phase C] Running REAL unmodified MQSim physical TLC SSD simulations (parallel, relay=1, 224 GiB TLC)...", flush=True)
    MQ_SSD_GIB = 224.0
    MQ_SCALE = 128
    mq_jobs = [
        # Qwen3.6-35B on agent_chat_mixed
        dict(
            tag="q36_l0_notrim",
            model="qwen36_35b_a3b",
            workload="agent_chat_mixed",
            relay_count=1,
            cfg=SimConfig(
                name="L0_NoTRIM", ssd_gib=MQ_SSD_GIB, mqsim_scale_divisor=MQ_SCALE,
                ckpt_placement="every_4blk", dram_write_mode="write_through",
                ssd_admission="all", trim_on_eviction=False, proactive_trim=False,
                ssd_stream_mode="single", emit_ssd_trace=True,
            ),
        ),
        dict(
            tag="q36_l0_trim",
            model="qwen36_35b_a3b",
            workload="agent_chat_mixed",
            relay_count=1,
            cfg=SimConfig(
                name="L0_TRIM", ssd_gib=MQ_SSD_GIB, mqsim_scale_divisor=MQ_SCALE,
                ckpt_placement="every_4blk", dram_write_mode="write_through",
                ssd_admission="all", trim_on_eviction=True, proactive_trim=False,
                ssd_stream_mode="single", emit_ssd_trace=True,
            ),
        ),
        dict(
            tag="q36_mosaic_notrim",
            model="qwen36_35b_a3b",
            workload="agent_chat_mixed",
            relay_count=1,
            cfg=SimConfig(
                name="Mosaic_NoTRIM", ssd_gib=MQ_SSD_GIB, mqsim_scale_divisor=MQ_SCALE,
                ckpt_placement="sealed_adaptive", safety_anchor_stride=32,
                dram_write_mode="write_back", dram_version_absorb=True,
                ssd_admission="mosaic_recovery_set", anchor_min_stride_blocks=16,
                full_kv_min_hits_for_ssd=2, trim_on_eviction=False, proactive_trim=False,
                ssd_stream_mode="single", emit_ssd_trace=True,
            ),
        ),
        dict(
            tag="q36_mosaic_single",
            model="qwen36_35b_a3b",
            workload="agent_chat_mixed",
            relay_count=1,
            cfg=SimConfig(
                name="Mosaic_Single_TRIM", ssd_gib=MQ_SSD_GIB, mqsim_scale_divisor=MQ_SCALE,
                ckpt_placement="sealed_adaptive", safety_anchor_stride=32,
                dram_write_mode="write_back", dram_version_absorb=True,
                ssd_admission="mosaic_recovery_set", anchor_min_stride_blocks=16,
                full_kv_min_hits_for_ssd=2, trim_on_eviction=True, proactive_trim=True,
                ssd_stream_mode="single", emit_ssd_trace=True,
            ),
        ),
        dict(
            tag="q36_mosaic_type",
            model="qwen36_35b_a3b",
            workload="agent_chat_mixed",
            relay_count=1,
            cfg=SimConfig(
                name="Mosaic_TypeSplit", ssd_gib=MQ_SSD_GIB, mqsim_scale_divisor=MQ_SCALE,
                ckpt_placement="sealed_adaptive", safety_anchor_stride=32,
                dram_write_mode="write_back", dram_version_absorb=True,
                ssd_admission="mosaic_recovery_set", anchor_min_stride_blocks=16,
                full_kv_min_hits_for_ssd=2, trim_on_eviction=True, proactive_trim=True,
                ssd_stream_mode="type_split", emit_ssd_trace=True,
            ),
        ),
        dict(
            tag="q36_mosaic_lifekv",
            model="qwen36_35b_a3b",
            workload="agent_chat_mixed",
            relay_count=1,
            cfg=SimConfig(
                name="Mosaic_RoleLifeKV", ssd_gib=MQ_SSD_GIB, mqsim_scale_divisor=MQ_SCALE,
                ckpt_placement="sealed_adaptive", safety_anchor_stride=32,
                dram_write_mode="write_back", dram_version_absorb=True,
                ssd_admission="mosaic_recovery_set", anchor_min_stride_blocks=16,
                full_kv_min_hits_for_ssd=2, trim_on_eviction=True, proactive_trim=True,
                ssd_stream_mode="role_lifekv", emit_ssd_trace=True,
            ),
        ),
        dict(
            tag="q36_mosaic_coinv",
            model="qwen36_35b_a3b",
            workload="agent_chat_mixed",
            relay_count=1,
            cfg=SimConfig(
                name="Mosaic_CoInv", ssd_gib=MQ_SSD_GIB, mqsim_scale_divisor=MQ_SCALE,
                ckpt_placement="sealed_adaptive", safety_anchor_stride=32,
                dram_write_mode="write_back", dram_version_absorb=True,
                ssd_admission="mosaic_recovery_set", anchor_min_stride_blocks=16,
                full_kv_min_hits_for_ssd=2, trim_on_eviction=True, proactive_trim=True,
                ssd_stream_mode="coinvalidation", num_ssd_streams=4, emit_ssd_trace=True,
            ),
        ),
        # Gemma-4-26B on agent_chat_mixed
        dict(
            tag="g4_l0_notrim",
            model="gemma4_26b_a4b",
            workload="agent_chat_mixed",
            relay_count=1,
            cfg=SimConfig(
                name="G4_L0_NoTRIM", ssd_gib=MQ_SSD_GIB, mqsim_scale_divisor=MQ_SCALE,
                swa_materialization="all_blocks", dram_write_mode="write_through",
                ssd_admission="all", trim_on_eviction=False, proactive_trim=False,
                ssd_stream_mode="single", emit_ssd_trace=True,
            ),
        ),
        dict(
            tag="g4_mosaic_notrim",
            model="gemma4_26b_a4b",
            workload="agent_chat_mixed",
            relay_count=1,
            cfg=SimConfig(
                name="G4_Mosaic_NoTRIM", ssd_gib=MQ_SSD_GIB, mqsim_scale_divisor=MQ_SCALE,
                ckpt_placement="sealed_adaptive",
                swa_materialization="frontier_dedup", dram_write_mode="write_back",
                dram_version_absorb=True, ssd_admission="mosaic_recovery_set",
                full_kv_min_hits_for_ssd=2, trim_on_eviction=False, proactive_trim=False,
                ssd_stream_mode="single", emit_ssd_trace=True,
            ),
        ),
        dict(
            tag="g4_mosaic_coinv",
            model="gemma4_26b_a4b",
            workload="agent_chat_mixed",
            relay_count=1,
            cfg=SimConfig(
                name="G4_Mosaic_CoInv", ssd_gib=MQ_SSD_GIB, mqsim_scale_divisor=MQ_SCALE,
                ckpt_placement="sealed_adaptive",
                swa_materialization="frontier_dedup", dram_write_mode="write_back",
                dram_version_absorb=True, ssd_admission="mosaic_recovery_set",
                full_kv_min_hits_for_ssd=2, trim_on_eviction=True, proactive_trim=True,
                ssd_stream_mode="coinvalidation", num_ssd_streams=4, emit_ssd_trace=True,
            ),
        ),
        dict(
            tag="g4_approx_coinv",
            model="gemma4_26b_a4b",
            workload="agent_chat_mixed",
            relay_count=1,
            cfg=SimConfig(
                name="G4_ApproxBR_CoInv", ssd_gib=MQ_SSD_GIB, mqsim_scale_divisor=MQ_SCALE,
                swa_materialization="bounded_replay_approx",
                dram_write_mode="write_back", dram_version_absorb=True,
                ssd_admission="mosaic_recovery_set", full_kv_min_hits_for_ssd=2,
                trim_on_eviction=True, proactive_trim=True,
                ssd_stream_mode="coinvalidation", num_ssd_streams=4, emit_ssd_trace=True,
            ),
        ),
    ]

    waf_rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=11) as ex:
        for res in ex.map(_run_one_mqsim_job, mq_jobs):
            waf_rows.append(res)
            print(
                f"  [MQSim] {res['tag']:20s} | HostW={res['ssd_write_gib']:7.1f} GiB "
                f"(DWPD={res['ssd_host_dwpd']:6.2f}) | WAF={res['mqsim_device_waf']:.3f}x "
                f"| NAND_DWPD={res['effective_nand_dwpd']:6.2f} | GC={res['mqsim_gc_execs']:5d} "
                f"| Erases={res['mqsim_total_erases']:5d}",
                flush=True,
            )

    _dump_csv(out_dir / "mqsim_waf.csv", waf_rows)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {"layer_bounds": layer_rows, "dram_sensitivity": sens_rows, "mqsim_waf": waf_rows},
            f,
            indent=2,
        )

    plot_phaseC_figures(layer_rows, sens_rows, waf_rows, fig_dir)
    print("\n[Phase C] Complete! Saved results/phaseC/ and results/figures/fig_c*.{pdf,png}")


if __name__ == "__main__":
    main()

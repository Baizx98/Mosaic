"""Phase D: Controlled Head-to-Head Evaluation of Mosaic Candidates vs. Strong Competitors,
Blind Holdout Validation, Tight-DRAM Orphan-KV Stress Test, and Real MQSim Physical TLC Verification.

Workloads:
  - 4 primary workloads (agent_coding, agent_subagent, agent_chat_mixed, agent_chat_balanced)
  - 1 strictly untouched blind holdout (agent_blind_holdout, 80 zero-overlap Weka sessions)

Models:
  - Qwen3.6-35B-A3B (Full + Linear/GDN)
  - Gemma-4-26B-A4B (Full + SWA)
  - TriModal-35B (Full + SWA + Linear sensitivity)

Outputs:
  - results/phaseD/competitor_comparison.csv
  - results/phaseD/tight_dram_orphan_stress.csv
  - results/phaseD/mqsim_head_to_head.csv
  - results/phaseD/summary.json
  - results/figures/fig_d1_competitor_pareto.{pdf,png}
  - results/figures/fig_d2_gandalf_orphan_stress.{pdf,png}
  - results/figures/fig_d3_holdout_and_mqsim_nand.{pdf,png}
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

from mosaic.models import load_config
from mosaic.mqsim_runner import run_mqsim_tlc
from mosaic.simulator import SimConfig, _precompute_oracle_sets, run_simulation
from mosaic.trace import load_trace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ALL_WORKLOADS = [
    "agent_coding",
    "agent_subagent",
    "agent_chat_mixed",
    "agent_chat_balanced",
    "agent_blind_holdout",
]


def _dump_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def build_suite_linear(dram_gib: float = 64.0, ssd_gib: float = 448.0, mqsim_scale: int = 256, emit: bool = False) -> list[SimConfig]:
    """Fair head-to-head competitors + 4 Mosaic candidates for Full+Linear (Qwen3.6-35B)."""
    common = dict(hbm_gib=24.0, dram_gib=dram_gib, ssd_gib=ssd_gib, mqsim_scale_divisor=mqsim_scale, emit_ssd_trace=emit, trim_on_eviction=False)
    return [
        # --- Strong Published / System Baselines ---
        SimConfig(
            name="Naive_L0", ckpt_placement="every_4blk", dram_write_mode="write_through",
            dram_version_absorb=False, ssd_admission="all", **common,
        ),
        SimConfig(
            name="HiState_Style", ckpt_placement="every_4blk", dram_write_mode="write_back",
            dram_version_absorb=False, ssd_admission="histate_offload", **common,
        ),
        SimConfig(
            name="Gandalf_Style", ckpt_placement="sealed_adaptive", safety_anchor_stride=32,
            dram_write_mode="write_back", dram_version_absorb=False,
            ssd_admission="gandalf_filter_linear", **common,
        ),
        SimConfig(
            name="Marconi_Ext", ckpt_placement="every_4blk", dram_write_mode="write_back",
            dram_version_absorb=False, ssd_admission="marconi_flops", **common,
        ),
        SimConfig(
            name="SARIA_Style", ckpt_placement="every_4blk", dram_write_mode="write_back",
            dram_version_absorb=False, ssd_admission="saria_2hit", full_kv_min_hits_for_ssd=2, **common,
        ),
        # --- 4 Mosaic Candidate Designs ---
        SimConfig(
            name="C1_Mosaic_EFS", ckpt_placement="sealed_adaptive", safety_anchor_stride=32,
            dram_write_mode="write_back", dram_version_absorb=True, ssd_admission="all", **common,
        ),
        SimConfig(
            name="C2_Mosaic_Anchor", ckpt_placement="sealed_adaptive", safety_anchor_stride=32,
            dram_write_mode="write_back", dram_version_absorb=True,
            ssd_admission="mosaic_recovery_set", anchor_min_stride_blocks=32,
            full_kv_min_hits_for_ssd=2, **common,
        ),
        SimConfig(
            name="C3_Mosaic_Full", ckpt_placement="sealed_adaptive", safety_anchor_stride=32,
            dram_write_mode="write_back", dram_version_absorb=True,
            ssd_admission="mosaic_liveness", anchor_min_stride_blocks=32,
            full_kv_min_hits_for_ssd=2, liveness_bypass_gap_s=45.0,
            liveness_session_idle_s=180.0, liveness_trunk_min_hits=6, **common,
        ),
        SimConfig(
            name="C4_Mosaic_Eco", ckpt_placement="sealed_adaptive", safety_anchor_stride=64,
            dram_write_mode="write_back", dram_version_absorb=True,
            ssd_admission="mosaic_liveness", anchor_min_stride_blocks=64,
            full_kv_min_hits_for_ssd=3, liveness_bypass_gap_s=20.0,
            liveness_session_idle_s=90.0, liveness_trunk_min_hits=8, **common,
        ),
        # --- Offline Exact Upper Bound ---
        SimConfig(
            name="Oracle_Exact", ckpt_placement="branch_oracle", dram_write_mode="write_back",
            dram_version_absorb=True, ssd_admission="oracle_ssd_read", **common,
        ),
    ]


def build_suite_swa(dram_gib: float = 64.0, ssd_gib: float = 448.0, mqsim_scale: int = 256, emit: bool = False) -> list[SimConfig]:
    """Fair head-to-head competitors + 4 Mosaic candidates for Full+SWA (Gemma-4-26B)."""
    common = dict(hbm_gib=24.0, dram_gib=dram_gib, ssd_gib=ssd_gib, mqsim_scale_divisor=mqsim_scale, emit_ssd_trace=emit, trim_on_eviction=False)
    return [
        SimConfig(
            name="Naive_L0", swa_materialization="all_blocks", dram_write_mode="write_through",
            dram_version_absorb=False, ssd_admission="all", **common,
        ),
        SimConfig(
            name="Snapshot_Turn", swa_materialization="snapshot_per_turn", dram_write_mode="write_through",
            dram_version_absorb=False, ssd_admission="all", **common,
        ),
        SimConfig(
            name="Gandalf_Style", swa_materialization="all_blocks", dram_write_mode="write_back",
            dram_version_absorb=False, ssd_admission="gandalf_filter_linear", **common,
        ),
        SimConfig(
            name="SARIA_Style", swa_materialization="all_blocks", dram_write_mode="write_back",
            dram_version_absorb=False, ssd_admission="saria_2hit", full_kv_min_hits_for_ssd=2, **common,
        ),
        # --- 4 Mosaic Candidate Designs ---
        SimConfig(
            name="C1_Mosaic_EFS", ckpt_placement="sealed_adaptive", swa_materialization="frontier_dedup",
            dram_write_mode="write_back", dram_version_absorb=True, ssd_admission="all", **common,
        ),
        SimConfig(
            name="C2_Mosaic_Anchor", ckpt_placement="sealed_adaptive", swa_materialization="frontier_dedup",
            dram_write_mode="write_back", dram_version_absorb=True,
            ssd_admission="mosaic_recovery_set", full_kv_min_hits_for_ssd=2, **common,
        ),
        SimConfig(
            name="C3_Mosaic_Full", ckpt_placement="sealed_adaptive", swa_materialization="frontier_dedup",
            dram_write_mode="write_back", dram_version_absorb=True,
            ssd_admission="mosaic_liveness", full_kv_min_hits_for_ssd=2,
            liveness_bypass_gap_s=45.0, liveness_session_idle_s=180.0, liveness_trunk_min_hits=6, **common,
        ),
        SimConfig(
            name="C4_Mosaic_Eco", ckpt_placement="sealed_adaptive", swa_materialization="frontier_dedup",
            dram_write_mode="write_back", dram_version_absorb=True,
            ssd_admission="mosaic_liveness", full_kv_min_hits_for_ssd=3,
            liveness_bypass_gap_s=20.0, liveness_session_idle_s=90.0, liveness_trunk_min_hits=8, **common,
        ),
        # --- Approximate Extension & Exact Oracle ---
        SimConfig(
            name="Approx_BoundedReplay", swa_materialization="bounded_replay_approx",
            dram_write_mode="write_back", dram_version_absorb=True,
            ssd_admission="mosaic_liveness", full_kv_min_hits_for_ssd=2, **common,
        ),
        SimConfig(
            name="Oracle_Exact", swa_materialization="useful_oracle", dram_write_mode="write_back",
            dram_version_absorb=True, ssd_admission="oracle_ssd_read", **common,
        ),
    ]


def build_suite_trimodal(dram_gib: float = 64.0) -> list[SimConfig]:
    """Sensitivity suite on TriModal-35B (Full + SWA + Linear)."""
    common = dict(hbm_gib=24.0, dram_gib=dram_gib, ssd_gib=448.0, trim_on_eviction=False)
    return [
        SimConfig(name="Naive_L0", ckpt_placement="every_4blk", swa_materialization="all_blocks", dram_write_mode="write_through", ssd_admission="all", **common),
        SimConfig(name="SARIA_Style", ckpt_placement="every_4blk", swa_materialization="all_blocks", dram_write_mode="write_back", ssd_admission="saria_2hit", **common),
        SimConfig(name="C3_Mosaic_Full", ckpt_placement="sealed_adaptive", safety_anchor_stride=32, swa_materialization="frontier_dedup", dram_write_mode="write_back", dram_version_absorb=True, ssd_admission="mosaic_liveness", anchor_min_stride_blocks=32, full_kv_min_hits_for_ssd=2, liveness_bypass_gap_s=45.0, liveness_session_idle_s=180.0, liveness_trunk_min_hits=6, **common),
        SimConfig(name="C4_Mosaic_Eco", ckpt_placement="sealed_adaptive", safety_anchor_stride=64, swa_materialization="frontier_dedup", dram_write_mode="write_back", dram_version_absorb=True, ssd_admission="mosaic_liveness", anchor_min_stride_blocks=64, full_kv_min_hits_for_ssd=3, liveness_bypass_gap_s=20.0, liveness_session_idle_s=90.0, liveness_trunk_min_hits=8, **common),
        SimConfig(name="Oracle_Exact", ckpt_placement="branch_oracle", swa_materialization="useful_oracle", dram_write_mode="write_back", dram_version_absorb=True, ssd_admission="oracle_ssd_read", **common),
    ]


def _run_workload_batch(wname: str) -> tuple[list[dict], list[dict]]:
    models, workloads = load_config(ROOT / "configs/models.yaml")
    reqs = load_trace(workloads[wname].path)
    oracle = _precompute_oracle_sets(reqs, swa_window_blocks=4)

    comp_rows: list[dict] = []
    # Main 64 GiB DRAM benchmark
    for cfg in build_suite_linear(dram_gib=64.0):
        d = run_simulation(reqs, models["qwen36_35b_a3b"], cfg, workload_name=wname, oracle_cache=oracle).to_flat_dict()
        d["dram_gib"] = 64.0
        comp_rows.append(d)
    for cfg in build_suite_swa(dram_gib=64.0):
        d = run_simulation(reqs, models["gemma4_26b_a4b"], cfg, workload_name=wname, oracle_cache=oracle).to_flat_dict()
        d["dram_gib"] = 64.0
        comp_rows.append(d)
    if wname in ("agent_coding", "agent_chat_mixed", "agent_blind_holdout"):
        for cfg in build_suite_trimodal(dram_gib=64.0):
            d = run_simulation(reqs, models["trimodal_hybrid_35b"], cfg, workload_name=wname, oracle_cache=oracle).to_flat_dict()
            d["dram_gib"] = 64.0
            comp_rows.append(d)

    # Tight-DRAM (8 & 16 GiB) Orphan-KV Stress Test (Gandalf vs HiState vs SARIA vs Mosaic!)
    stress_rows: list[dict] = []
    if wname in ("agent_coding", "agent_chat_mixed", "agent_blind_holdout"):
        for dg in (8.0, 16.0, 32.0, 64.0):
            suite = {c.name: c for c in build_suite_linear(dram_gib=dg)}
            for cname in ("Naive_L0", "HiState_Style", "Gandalf_Style", "SARIA_Style", "C3_Mosaic_Full", "C4_Mosaic_Eco"):
                c = suite[cname]
                # Use smaller HBM (8 GiB) under tight DRAM stress to reflect multi-tenant GPU pressure
                if dg <= 16.0:
                    c = SimConfig(**{**c.__dict__, "hbm_gib": 8.0})
                d = run_simulation(reqs, models["qwen36_35b_a3b"], c, workload_name=wname, oracle_cache=oracle).to_flat_dict()
                d["dram_gib"] = dg
                d["hbm_gib"] = c.hbm_gib
                stress_rows.append(d)

    return comp_rows, stress_rows


def _run_mqsim_job(job: dict) -> dict:
    models, workloads = load_config(ROOT / "configs/models.yaml")
    model = models[job["model"]]
    reqs = load_trace(workloads[job["workload"]].path)
    cfg = job["cfg"]
    sim = run_simulation(reqs, model, cfg, workload_name=job["workload"])
    run_dir = ROOT / "runs" / "phaseD_mqsim" / job["tag"]
    phys = run_mqsim_tlc(sim.ssd_events, work_dir=run_dir, run_name=job["tag"], relay_count=1)
    d = sim.to_flat_dict()
    d.update({
        "tag": job["tag"],
        "ssd_gib": cfg.ssd_gib,
        "mqsim_device_waf": round(phys.device_waf, 4),
        "mqsim_gc_execs": phys.gc_execution_count,
        "mqsim_total_erases": phys.total_block_erases,
        "effective_nand_dwpd": round(sim.ssd_host_dwpd * phys.device_waf, 4),
        "effective_nand_write_gib": round((sim.ssd_write_bytes_total / (1024**3)) * phys.device_waf, 3),
    })
    return d


def setup_plot_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.2,
        "legend.fontsize": 7.8,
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


def plot_phaseD_figures(comp_rows: list[dict], stress_rows: list[dict], mq_rows: list[dict], fig_dir: Path):
    setup_plot_style()
    fig_dir.mkdir(parents=True, exist_ok=True)
    C_BLUE = "#4C6A92"
    C_RED = "#C85A53"
    C_PURP = "#7E6BA8"
    C_GREEN = "#4F8F6F"
    C_GOLD = "#D99B38"
    C_GRAY = "#8C929A"
    C_DARK = "#2B3A42"

    # -------------------------------------------------------------------------
    # Figure D1: Pareto Frontier (Host DWPD vs Skipped Prefill FLOPs) on Agent-Coding
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.2))
    marker_map = {
        "Naive_L0": ("s", C_GRAY, "Naive-L0"),
        "Snapshot_Turn": ("v", C_GRAY, "Snapshot-Turn"),
        "HiState_Style": ("^", C_RED, "HiState-Style"),
        "Gandalf_Style": ("X", C_GOLD, "Gandalf-Style"),
        "Marconi_Ext": ("P", C_PURP, "Marconi-Ext"),
        "SARIA_Style": ("D", "#6FA3B8", "SARIA-Style"),
        "C1_Mosaic_EFS": ("o", "#88B09A", "C1: Mosaic-EFS"),
        "C2_Mosaic_Anchor": ("o", C_BLUE, "C2: Mosaic-Anchor"),
        "C3_Mosaic_Full": ("*", C_GREEN, "C3: Mosaic-Full (Rec.)"),
        "C4_Mosaic_Eco": ("*", C_DARK, "C4: Mosaic-Eco"),
        "Oracle_Exact": ("d", "black", "Oracle-Exact"),
        "Approx_BoundedReplay": ("h", "#D97738", "Approx BoundedReplay*"),
    }

    for ax_i, (mname, title) in enumerate([
        ("qwen36_35b_a3b", "(a) Qwen3.6-35B (Full+Linear): Pareto Frontier"),
        ("gemma4_26b_a4b", "(b) Gemma-4-26B (Full+SWA): Pareto Frontier"),
    ]):
        ax = axes[ax_i]
        sub = [r for r in comp_rows if r["model"] == mname and r["workload"] == "agent_coding"]
        for r in sub:
            mk, col, lbl = marker_map[r["config"]]
            ms = 12 if mk == "*" else 7.5
            ax.scatter(r["ssd_host_dwpd"], r["skipped_flops_ratio"] * 100.0, marker=mk, s=ms**2, color=col, label=lbl, zorder=5, edgecolors="white", linewidths=0.5)
        ax.set_xscale("log")
        ax.set_xlabel("SSD Host DWPD on 448 GiB TLC (log scale, Lower = Better)")
        ax.set_ylabel("Skipped Prefill FLOPs (%, Higher = Better)")
        ax.set_title(title)
        if ax_i == 1:
            ax.set_ylim(84.5, 95.2)
            ax.legend(frameon=False, loc="lower left", ncol=2, fontsize=7.2)
        else:
            ax.legend(frameon=False, loc="lower right", ncol=2, fontsize=7.3)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_d1_competitor_pareto.pdf")
    fig.savefig(fig_dir / "fig_d1_competitor_pareto.png")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure D2: Tight-DRAM Orphan-KV Catastrophe (Gandalf vs Mosaic vs HiState)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.9))
    sub_s = [r for r in stress_rows if r["workload"] == "agent_chat_mixed"]
    drams = sorted({r["dram_gib"] for r in sub_s})
    pol_styles = [
        ("HiState_Style", "HiState-Style", C_RED, "^"),
        ("Gandalf_Style", "Gandalf-Style", C_GOLD, "X"),
        ("SARIA_Style", "SARIA-Style", C_PURP, "D"),
        ("C3_Mosaic_Full", "Mosaic-Full (Ours)", C_GREEN, "o"),
        ("C4_Mosaic_Eco", "Mosaic-Eco (Ours)", C_BLUE, "s"),
    ]
    ax = axes[0]
    for pname, lbl, col, mk in pol_styles:
        pts = sorted([r for r in sub_s if r["config"] == pname], key=lambda r: r["dram_gib"])
        ax.plot([p["dram_gib"] for p in pts], [p["orphan_full_ratio"] * 100.0 for p in pts], marker=mk, lw=1.9, ms=6, color=col, label=lbl)
    ax.set_xscale("log", base=2)
    ax.set_xticks(drams)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Host DRAM Capacity (GiB)")
    ax.set_ylabel("Orphaned Full KV Ratio (%)")
    ax.set_title("(a) Orphaned Full KV Failure Under DRAM Pressure")
    ax.legend(frameon=False, loc="upper right", fontsize=7.8)

    ax = axes[1]
    for pname, lbl, col, mk in pol_styles:
        pts = sorted([r for r in sub_s if r["config"] == pname], key=lambda r: r["dram_gib"])
        ax.plot([p["dram_gib"] for p in pts], [p["effective_hit_rate"] * 100.0 for p in pts], marker=mk, lw=1.9, ms=6, color=col, label=lbl)
    ax.set_xscale("log", base=2)
    ax.set_xticks(drams)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Host DRAM Capacity (GiB)")
    ax.set_ylabel("Effective Exact Prefix Hit Rate (%)")
    ax.set_title("(b) Exact Prefix Hit Rate Under DRAM Pressure")
    ax.legend(frameon=False, loc="lower right", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_d2_gandalf_orphan_stress.pdf")
    fig.savefig(fig_dir / "fig_d2_gandalf_orphan_stress.png")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure D3: Blind Holdout + Real MQSim Physical NAND DWPD Head-to-Head
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.0))

    # Panel (a): Blind Holdout Host DWPD across competitors (Qwen3.6 & Gemma-4)
    ax = axes[0]
    ho_q36 = {r["config"]: r for r in comp_rows if r["workload"] == "agent_blind_holdout" and r["model"] == "qwen36_35b_a3b"}
    ho_g4 = {r["config"]: r for r in comp_rows if r["workload"] == "agent_blind_holdout" and r["model"] == "gemma4_26b_a4b"}
    names = ["Naive_L0", "SARIA_Style", "Gandalf_Style", "C3_Mosaic_Full", "C4_Mosaic_Eco", "Oracle_Exact"]
    short = ["Naive-L0", "SARIA", "Gandalf", "Mosaic\nFull", "Mosaic\nEco", "Oracle\nExact"]
    x = np.arange(len(names))
    bw = 0.35
    y1 = [ho_q36[n]["ssd_host_dwpd"] for n in names]
    y2 = [ho_g4[n]["ssd_host_dwpd"] for n in names]
    ax.bar(x - bw / 2, y1, bw, label="Qwen3.6-35B (Full+Linear)", color=C_BLUE)
    ax.bar(x + bw / 2, y2, bw, label="Gemma-4-26B (Full+SWA)", color=C_PURP)
    for xi, v1, v2 in zip(x, y1, y2):
        ax.text(xi - bw / 2, v1 * 1.09, f"{v1:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        ax.text(xi + bw / 2, v2 * 1.09, f"{v2:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(0.5, 450)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=7.8)
    ax.set_ylabel("Blind Holdout Host DWPD (448 GiB, log)")
    ax.set_title("(a) Zero-Overlap Blind Holdout (80 Weka Sessions)")
    ax.legend(frameon=False, loc="upper right", fontsize=7.6)

    # Panel (b): Real MQSim Physical NAND DWPD on 224 GiB Commodity Single-Stream TLC
    ax = axes[1]
    mq_by = {r["tag"]: r for r in mq_rows}
    mq_spec = [
        ("Q36\nNaive", "q36_naive", C_GRAY),
        ("Q36\nHiState", "q36_histate", C_RED),
        ("Q36\nSARIA", "q36_saria", C_GOLD),
        ("Q36\nMosaicFull", "q36_mosaic_full", C_GREEN),
        ("Q36\nMosaicEco", "q36_mosaic_eco", C_BLUE),
        ("G4\nNaive", "g4_naive", C_GRAY),
        ("G4\nMosaicFull", "g4_mosaic_full", C_PURP),
        ("G4\nMosaicEco", "g4_mosaic_eco", C_DARK),
    ]
    pres = [(lbl, mq_by[t], col) for lbl, t, col in mq_spec if t in mq_by]
    xm = np.arange(len(pres))
    vals = [r["effective_nand_dwpd"] for _, r, _ in pres]
    wafs = [r["mqsim_device_waf"] for _, r, _ in pres]
    ax.bar(xm, vals, 0.58, color=[c for _, _, c in pres])
    for xi, v, wv in zip(xm, vals, wafs):
        ax.text(xi, v * 1.12, f"{v:.1f}\n({wv:.2f}×)", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(1.0, 1400)
    ax.set_xticks(xm)
    ax.set_xticklabels([l for l, _, _ in pres], fontsize=7.2)
    ax.set_ylabel("MQSim Physical NAND DWPD (224 GiB TLC, log)")
    ax.set_title("(b) Real MQSim Physical NAND DWPD & WAF (Holdout)")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_d3_holdout_and_mqsim_nand.pdf")
    fig.savefig(fig_dir / "fig_d3_holdout_and_mqsim_nand.png")
    plt.close(fig)


def main():
    out_dir = ROOT / "results/phaseD"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = ROOT / "results/figures"

    print("[Phase D] Running 5-workload head-to-head + tight-DRAM stress tests in parallel...", flush=True)
    comp_rows: list[dict] = []
    stress_rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=5) as ex:
        for c_r, s_r in ex.map(_run_workload_batch, ALL_WORKLOADS):
            comp_rows.extend(c_r)
            stress_rows.extend(s_r)

    _dump_csv(out_dir / "competitor_comparison.csv", comp_rows)
    _dump_csv(out_dir / "tight_dram_orphan_stress.csv", stress_rows)

    print("\n=== Phase D: Head-to-Head Summary on agent_coding & agent_blind_holdout (DRAM=64G, SSD=448G) ===", flush=True)
    for wshow in ("agent_coding", "agent_chat_mixed", "agent_blind_holdout"):
        print(f"\n--- {wshow} ---", flush=True)
        for mshow in ("qwen36_35b_a3b", "gemma4_26b_a4b", "trimodal_hybrid_35b"):
            rows_m = [r for r in comp_rows if r["workload"] == wshow and r["model"] == mshow]
            if not rows_m:
                continue
            print(f"  [{mshow}]", flush=True)
            for r in rows_m:
                print(
                    f"    {r['config']:22s} | W={r['ssd_write_gib']:7.1f} GiB (DWPD={r['ssd_host_dwpd']:6.2f}) "
                    f"| Hit={r['effective_hit_rate']:.3f} | Orphan={r['orphan_full_ratio']:.3f} "
                    f"| SkipFLOP={r['skipped_flops_ratio']:.3f} | Waste={r['ssd_wasted_write_ratio']:.2%}",
                    flush=True,
                )

    print("\n=== Phase D: Tight-DRAM (8G & 16G) Orphan-KV Stress on agent_chat_mixed (Qwen3.6) ===", flush=True)
    for r in stress_rows:
        if r["workload"] == "agent_chat_mixed" and r["dram_gib"] in (8.0, 16.0):
            print(
                f"  DRAM={r['dram_gib']:4.0f}G | {r['config']:16s} | W={r['ssd_write_gib']:7.1f} GiB "
                f"| Hit={r['effective_hit_rate']:.3f} | Orphan={r['orphan_full_ratio']:.3f} "
                f"| SkipFLOP={r['skipped_flops_ratio']:.3f}",
                flush=True,
            )

    # Real unmodified MQSim verification on Blind Holdout (224 GiB commodity single-stream TLC, relay=1)
    print("\n[Phase D] Running REAL unmodified MQSim physical TLC verification on agent_blind_holdout...", flush=True)
    MQ_SSD = 224.0
    MQ_SCALE = 128
    q36_suite = {c.name: c for c in build_suite_linear(dram_gib=64.0, ssd_gib=MQ_SSD, mqsim_scale=MQ_SCALE, emit=True)}
    g4_suite = {c.name: c for c in build_suite_swa(dram_gib=64.0, ssd_gib=MQ_SSD, mqsim_scale=MQ_SCALE, emit=True)}
    mq_jobs = [
        dict(tag="q36_naive", model="qwen36_35b_a3b", workload="agent_blind_holdout", cfg=q36_suite["Naive_L0"]),
        dict(tag="q36_histate", model="qwen36_35b_a3b", workload="agent_blind_holdout", cfg=q36_suite["HiState_Style"]),
        dict(tag="q36_saria", model="qwen36_35b_a3b", workload="agent_blind_holdout", cfg=q36_suite["SARIA_Style"]),
        dict(tag="q36_mosaic_full", model="qwen36_35b_a3b", workload="agent_blind_holdout", cfg=q36_suite["C3_Mosaic_Full"]),
        dict(tag="q36_mosaic_eco", model="qwen36_35b_a3b", workload="agent_blind_holdout", cfg=q36_suite["C4_Mosaic_Eco"]),
        dict(tag="g4_naive", model="gemma4_26b_a4b", workload="agent_blind_holdout", cfg=g4_suite["Naive_L0"]),
        dict(tag="g4_mosaic_full", model="gemma4_26b_a4b", workload="agent_blind_holdout", cfg=g4_suite["C3_Mosaic_Full"]),
        dict(tag="g4_mosaic_eco", model="gemma4_26b_a4b", workload="agent_blind_holdout", cfg=g4_suite["C4_Mosaic_Eco"]),
    ]

    mq_rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_run_mqsim_job, mq_jobs):
            mq_rows.append(res)
            print(
                f"  [MQSim Holdout] {res['tag']:16s} | HostW={res['ssd_write_gib']:8.1f} GiB "
                f"(DWPD={res['ssd_host_dwpd']:6.2f}) | WAF={res['mqsim_device_waf']:.3f}x "
                f"| NAND_DWPD={res['effective_nand_dwpd']:6.2f} | Hit={res['effective_hit_rate']:.3f} "
                f"| Erases={res['mqsim_total_erases']:6d}",
                flush=True,
            )

    _dump_csv(out_dir / "mqsim_head_to_head.csv", mq_rows)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {"competitor_comparison": comp_rows, "tight_dram_stress": stress_rows, "mqsim_head_to_head": mq_rows},
            f,
            indent=2,
        )

    plot_phaseD_figures(comp_rows, stress_rows, mq_rows, fig_dir)
    print("\n[Phase D] Complete! Saved results/phaseD/ and results/figures/fig_d*.{pdf,png}", flush=True)


if __name__ == "__main__":
    main()

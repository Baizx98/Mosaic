"""Phase D+ Step 5: Complete Multi-Granularity, 3-Corpus Pareto Evaluation + Clean Overlap-Free MQSim Verification.

Evaluates the frozen Mosaic-v2 architecture across:
  1. Main Pareto & Baseline Matrix (4 models x 5 workloads incl. native B=64, Syfi Coding, & untouched Blind Holdout)
  2. Component Ablation (including transparent negative result for dynamic shadow quota)
  3. DRAM (16/32/64 GiB) & Tight SSD (64/112/224 GiB) Capacity Sensitivity
  4. Overlap-Free Physical TLC MQSim Re-Verification (112 GiB tight-GC & 224 GiB standard)
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import multiprocessing as mp
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mosaic.models import load_config
from mosaic.mqsim_runner import run_mqsim_tlc
from mosaic.simulator import SimConfig, _precompute_oracle_sets, run_simulation
from mosaic.trace import load_trace

OUT_DIR = ROOT / "results" / "phaseDplus"
MQSIM_WORK = ROOT / "results" / "phaseDplus" / "mqsim_runs_clean"

_MODELS = None
_WORKLOADS = None
_TRACES = {}
_ORACLES = {}


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _run_sim_job(job: tuple[str, str, str, SimConfig, dict]) -> tuple[str, dict]:
    tag, mname, wname, cfg, extra = job
    wl = _WORKLOADS[wname]
    m = _MODELS[mname].with_block_tokens(wl.block_tokens)
    reqs = _TRACES[wname]
    oc = _ORACLES.get((wname, m.swa_window_blocks))
    res = run_simulation(reqs, m, cfg, workload_name=wname, oracle_cache=oc)
    assert res.illegal_materializations == 0, f"Illegal mat: {tag} {cfg.name} {mname} {wname}"
    assert res.mid_load_evictions == 0, f"Mid-load evict: {tag} {cfg.name} {mname} {wname}"
    assert res.lba_overlap_collisions == 0, f"LBA overlap: {tag} {cfg.name} {mname} {wname}"
    if cfg.ssd_admission == "mosaic_joint_v2":
        assert res.max_ssd_prefix_closure_violations == 0, f"Closure viol: {tag} {cfg.name} {mname} {wname}"
        assert res.max_ssd_orphan_full_nodes == 0, f"Orphan SSD: {tag} {cfg.name} {mname} {wname}"
    row = res.to_flat_dict()
    row["block_tokens"] = wl.block_tokens
    row["dram_gib"] = cfg.dram_gib
    row["ssd_gib"] = cfg.ssd_gib
    row.update(extra)
    return tag, row


def _run_mqsim_job(job: tuple[str, str, SimConfig]) -> dict:
    mname, wname, cfg = job
    wl = _WORKLOADS[wname]
    m = _MODELS[mname].with_block_tokens(wl.block_tokens)
    reqs = _TRACES[wname]
    res = run_simulation(reqs, m, cfg, workload_name=wname)
    assert res.lba_overlap_collisions == 0, f"LBA overlap in MQSim trace {cfg.name}!"
    assert res.mid_load_evictions == 0
    assert res.illegal_materializations == 0
    if cfg.ssd_admission == "mosaic_joint_v2":
        assert res.max_ssd_prefix_closure_violations == 0
        assert res.max_ssd_orphan_full_nodes == 0

    run_dir = MQSIM_WORK / f"{mname}_{wname}_{cfg.name}_ssd{int(cfg.ssd_gib)}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    phys = run_mqsim_tlc(
        res.ssd_events,
        run_dir,
        run_name=f"{mname}_{wname}_{cfg.name}",
        window_ns=int(cfg.window_seconds * 1e9),
        relay_count=1,
        timeout_s=240,
    )
    # Physical NAND DWPD = Host DWPD * Device WAF (since logical capacity scales identically!)
    nand_dwpd = res.ssd_host_dwpd * phys.device_waf
    return {
        "model": mname,
        "workload": wname,
        "config": cfg.name,
        "ssd_gib": cfg.ssd_gib,
        "scale_divisor": cfg.mqsim_scale_divisor,
        "effective_hit_rate": round(res.effective_hit_rate, 5),
        "skipped_flops_ratio": round(res.skipped_flops_ratio, 5),
        "ttft_p50_ms": round(res.ttft_p50_ms, 2),
        "ttft_p99_ms": round(res.ttft_p99_ms, 2),
        "host_write_gib": round(res.ssd_write_bytes_total / (1024**3), 3),
        "ssd_host_dwpd": round(res.ssd_host_dwpd, 4),
        "mqsim_events": len(res.ssd_events),
        "lba_overlaps": res.lba_overlap_collisions,
        "max_ssd_closure_viol": res.max_ssd_prefix_closure_violations,
        "max_ssd_orphan_nodes": res.max_ssd_orphan_full_nodes,
        "mqsim_host_write_mib": round(phys.host_write_bytes / (1024**2), 2),
        "mqsim_nand_prog_mib": round(phys.nand_programmed_bytes / (1024**2), 2),
        "mqsim_trimmed_mib": round(phys.effective_trimmed_bytes / (1024**2), 2),
        "device_waf": round(phys.device_waf, 4),
        "physical_nand_dwpd": round(nand_dwpd, 4),
        "gc_executions": phys.gc_execution_count,
        "gc_page_programs": phys.gc_page_program_count,
        "total_block_erases": phys.total_block_erases,
        "max_block_erase": phys.max_block_erase_count,
    }


def _mosaic_v2_cfg(name: str, lam: float, block_tokens: int = 256, **kw) -> SimConfig:
    stride16 = int(16 * 256 // block_tokens)
    return SimConfig(
        name=name,
        ckpt_placement="stable_boundary",
        swa_materialization="frontier_dedup",
        safety_anchor_stride=stride16,
        dram_write_mode="write_back",
        dram_version_absorb=True,
        dram_lazy_supersede=True,
        dram_partition_mode="shared",
        dram_clean_first=True,
        ssd_admission="mosaic_joint_v2",
        joint_utility_lambda=lam,
        joint_adaptive_hazard=True,
        proactive_trim=True,
        **kw,
    )


def main():
    global _MODELS, _WORKLOADS, _TRACES, _ORACLES
    t0 = time.time()
    _MODELS, _WORKLOADS = load_config(ROOT / "configs/models.yaml")
    models, workloads = _MODELS, _WORKLOADS

    wl_names = ["agent_coding", "agent_coding_b64", "agent_chat_mixed", "syfi_coding", "agent_blind_holdout"]
    for w in wl_names:
        _TRACES[w] = load_trace(workloads[w].path)
        for swa_w in (0, 4, 16):
            _ORACLES[(w, swa_w)] = _precompute_oracle_sets(_TRACES[w], swa_w)
    print(f"[Eval] Preloaded {len(wl_names)} traces + oracles in {time.time() - t0:.1f}s", flush=True)

    sim_jobs: list[tuple[str, str, str, SimConfig, dict]] = []
    base = dict(hbm_gib=16.0, dram_gib=32.0, ssd_gib=224.0)

    # -------------------------------------------------------------------------
    # 1. Main Pareto & Baseline Matrix
    # -------------------------------------------------------------------------
    main_pairs = []
    for mname in ("qwen36_35b_a3b", "gemma4_26b_a4b", "trimodal_hybrid_35b"):
        for wname in wl_names:
            main_pairs.append((mname, wname))
    # Pure Full sanity reference on blind holdout & syfi_coding
    for wname in ("agent_blind_holdout", "syfi_coding"):
        main_pairs.append(("qwen3_30b_a3b", wname))

    for mname, wname in main_pairs:
        btok = workloads[wname].block_tokens
        stride16 = int(16 * 256 // btok)
        cfgs = [
            SimConfig(name="L0_Vanilla", ckpt_placement="per_turn_tail", swa_materialization="all_blocks", dram_write_mode="write_through", ssd_admission="all", **base),
            SimConfig(name="HiState", ckpt_placement="histate_adaptive", swa_materialization="all_blocks", dram_write_mode="write_back", ssd_admission="histate_offload", **base),
            SimConfig(name="Marconi", ckpt_placement="per_turn_tail", swa_materialization="all_blocks", dram_write_mode="write_back", eviction_policy="marconi_utility", ssd_admission="marconi_flops", **base),
            SimConfig(name="Gandalf_Default", ckpt_placement="per_turn_tail", swa_materialization="all_blocks", dram_write_mode="write_back", ssd_admission="gandalf_filter_linear", **base),
            SimConfig(name="Gandalf_FairFront", ckpt_placement="stable_boundary", swa_materialization="frontier_dedup", safety_anchor_stride=stride16, dram_write_mode="write_back", ssd_admission="gandalf_filter_linear", **base),
            SimConfig(name="SARIA_Default", ckpt_placement="per_turn_tail", swa_materialization="all_blocks", dram_write_mode="write_back", ssd_admission="saria_2hit", **base),
            SimConfig(name="SARIA_FairFront", ckpt_placement="stable_boundary", swa_materialization="frontier_dedup", safety_anchor_stride=stride16, dram_write_mode="write_back", ssd_admission="saria_2hit", **base),
            SimConfig(name="Mosaic_V1_Liveness", ckpt_placement="sealed_adaptive", swa_materialization="frontier_dedup", safety_anchor_stride=stride16, dram_write_mode="write_back", dram_version_absorb=True, ssd_admission="mosaic_liveness", proactive_trim=True, **base),
            _mosaic_v2_cfg("Mosaic_V2_HighRec", 5.0, btok, **base),
            _mosaic_v2_cfg("Mosaic_V2_Balanced", 20.0, btok, **base),
            _mosaic_v2_cfg("Mosaic_V2_Endurance", 80.0, btok, **base),
            _mosaic_v2_cfg("Mosaic_V2_UltraLow", 300.0, btok, **base),
            SimConfig(name="Oracle_Joint", ckpt_placement="branch_oracle", swa_materialization="useful_oracle", dram_write_mode="write_back", dram_version_absorb=True, ssd_admission="oracle_ssd_read", **base),
        ]
        # Add fine Pareto points on primary plotting workloads
        if mname in ("qwen36_35b_a3b", "gemma4_26b_a4b") and wname in ("agent_blind_holdout", "syfi_coding", "agent_chat_mixed"):
            for lam in (1.0, 2.0, 10.0, 40.0, 150.0, 600.0):
                cfgs.append(_mosaic_v2_cfg(f"Mosaic_V2_lam{int(lam)}", lam, btok, **base))
        for cfg in cfgs:
            sim_jobs.append(("main", mname, wname, cfg, {}))

    # -------------------------------------------------------------------------
    # 2. Component Ablation (Blind Holdout & Syfi Coding)
    # -------------------------------------------------------------------------
    for mname in ("qwen36_35b_a3b", "gemma4_26b_a4b"):
        for wname in ("agent_blind_holdout", "syfi_coding"):
            abl_cfgs = [
                SimConfig(name="A0_L0_Vanilla", ckpt_placement="per_turn_tail", swa_materialization="all_blocks", dram_write_mode="write_through", ssd_admission="all", **base),
                SimConfig(name="A1_+L1_StableFront", ckpt_placement="stable_boundary", swa_materialization="frontier_dedup", safety_anchor_stride=16, dram_write_mode="write_through", ssd_admission="all", **base),
                SimConfig(name="A2_+L3_WB_EagerAbsorb", ckpt_placement="stable_boundary", swa_materialization="frontier_dedup", safety_anchor_stride=16, dram_write_mode="write_back", dram_version_absorb=True, dram_lazy_supersede=False, ssd_admission="all", **base),
                SimConfig(name="A3_+L3_LazySupersede", ckpt_placement="stable_boundary", swa_materialization="frontier_dedup", safety_anchor_stride=16, dram_write_mode="write_back", dram_version_absorb=True, dram_lazy_supersede=True, dram_clean_first=True, ssd_admission="all", **base),
                SimConfig(name="A4_+L3_DynPart_NegRes", ckpt_placement="stable_boundary", swa_materialization="frontier_dedup", safety_anchor_stride=16, dram_write_mode="write_back", dram_version_absorb=True, dram_lazy_supersede=True, dram_partition_mode="dynamic_shadow", dram_clean_first=True, ssd_admission="mosaic_joint_v2", joint_utility_lambda=20.0, joint_adaptive_hazard=True, proactive_trim=True, **base),
                SimConfig(name="A5_+L4_JointStaticHaz", ckpt_placement="stable_boundary", swa_materialization="frontier_dedup", safety_anchor_stride=16, dram_write_mode="write_back", dram_version_absorb=True, dram_lazy_supersede=True, dram_clean_first=True, ssd_admission="mosaic_joint_v2", joint_utility_lambda=20.0, joint_adaptive_hazard=False, proactive_trim=True, **base),
                _mosaic_v2_cfg("A6_Mosaic_V2_Full", 20.0, 256, **base),
            ]
            for cfg in abl_cfgs:
                sim_jobs.append(("ablation", mname, wname, cfg, {}))

    # -------------------------------------------------------------------------
    # 3. DRAM & Tight SSD Capacity Sensitivity (Blind Holdout & Syfi Coding)
    # -------------------------------------------------------------------------
    for mname in ("qwen36_35b_a3b", "gemma4_26b_a4b"):
        for wname in ("agent_blind_holdout", "syfi_coding"):
            for dram_g, ssd_g in ((16.0, 224.0), (32.0, 224.0), (64.0, 224.0), (32.0, 112.0), (32.0, 64.0)):
                kw = dict(hbm_gib=16.0, dram_gib=dram_g, ssd_gib=ssd_g)
                for cfg in (
                    SimConfig(name="L0_Vanilla", ckpt_placement="per_turn_tail", swa_materialization="all_blocks", dram_write_mode="write_through", ssd_admission="all", **kw),
                    SimConfig(name="SARIA_FairFront", ckpt_placement="stable_boundary", swa_materialization="frontier_dedup", safety_anchor_stride=16, dram_write_mode="write_back", ssd_admission="saria_2hit", **kw),
                    SimConfig(name="Mosaic_V1_Liveness", ckpt_placement="sealed_adaptive", swa_materialization="frontier_dedup", safety_anchor_stride=16, dram_write_mode="write_back", dram_version_absorb=True, ssd_admission="mosaic_liveness", proactive_trim=True, **kw),
                    _mosaic_v2_cfg("Mosaic_V2_Balanced", 20.0, 256, **kw),
                ):
                    sim_jobs.append(("sens", mname, wname, cfg, {}))

    print(f"[Eval] Running {len(sim_jobs)} simulation jobs across 24 forked workers...", flush=True)
    buckets = {"main": [], "ablation": [], "sens": []}
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=24, mp_context=ctx) as ex:
        futs = {ex.submit(_run_sim_job, j): i for i, j in enumerate(sim_jobs)}
        ordered: dict[int, tuple[str, dict]] = {}
        done = 0
        for fut in as_completed(futs):
            ordered[futs[fut]] = fut.result()
            done += 1
            if done % 50 == 0 or done == len(sim_jobs):
                print(f"  Sim progress: {done}/{len(sim_jobs)} ({time.time() - t0:.1f}s)", flush=True)
        for i in range(len(sim_jobs)):
            tag, row = ordered[i]
            buckets[tag].append(row)

    save_csv(OUT_DIR / "eval_main_pareto.csv", buckets["main"])
    save_csv(OUT_DIR / "eval_ablation_layers.csv", buckets["ablation"])
    save_csv(OUT_DIR / "eval_dram_ssd_sensitivity.csv", buckets["sens"])
    print(f"[Eval] Simulation tables saved in {time.time() - t0:.1f}s!", flush=True)

    # -------------------------------------------------------------------------
    # 4. Clean Overlap-Free Physical TLC MQSim Re-Verification!
    # -------------------------------------------------------------------------
    mq_jobs: list[tuple[str, str, SimConfig]] = []
    # Two SSD capacity regimes mapped cleanly to MQSim's 1,792 MiB logical TLC pool:
    #   - 224 GiB (scale=128): standard enterprise drive
    #   - 112 GiB (scale=64):  tight SSD stressing heavy real FTL GC WAF!
    for mname in ("qwen36_35b_a3b", "gemma4_26b_a4b"):
        for wname, ssd_g, scale_d in (
            ("agent_blind_holdout", 224.0, 128),
            ("agent_blind_holdout", 112.0, 64),
            ("syfi_coding", 224.0, 128),
            ("agent_chat_mixed", 224.0, 128),
        ):
            kw = dict(hbm_gib=16.0, dram_gib=32.0, ssd_gib=ssd_g, emit_ssd_trace=True, mqsim_scale_divisor=scale_d)
            mq_cfgs = [
                SimConfig(name="L0_Vanilla", ckpt_placement="per_turn_tail", swa_materialization="all_blocks", dram_write_mode="write_through", ssd_admission="all", **kw),
                SimConfig(name="HiState", ckpt_placement="histate_adaptive", swa_materialization="all_blocks", dram_write_mode="write_back", ssd_admission="histate_offload", **kw),
                SimConfig(name="SARIA_FairFront", ckpt_placement="stable_boundary", swa_materialization="frontier_dedup", safety_anchor_stride=16, dram_write_mode="write_back", ssd_admission="saria_2hit", **kw),
                SimConfig(name="Mosaic_V1_Liveness", ckpt_placement="sealed_adaptive", swa_materialization="frontier_dedup", safety_anchor_stride=16, dram_write_mode="write_back", dram_version_absorb=True, ssd_admission="mosaic_liveness", proactive_trim=True, **kw),
                _mosaic_v2_cfg("Mosaic_V2_Balanced", 20.0, 256, **kw),
                _mosaic_v2_cfg("Mosaic_V2_Endurance", 80.0, 256, **kw),
            ]
            for cfg in mq_cfgs:
                mq_jobs.append((mname, wname, cfg))

    print(f"[Eval] Launching {len(mq_jobs)} overlap-free physical MQSim TLC runs across 12 workers...", flush=True)
    mq_rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=12, mp_context=ctx) as ex:
        futs = {ex.submit(_run_mqsim_job, j): i for i, j in enumerate(mq_jobs)}
        ordered_mq: dict[int, dict] = {}
        done_mq = 0
        for fut in as_completed(futs):
            idx = futs[fut]
            r = fut.result()
            ordered_mq[idx] = r
            done_mq += 1
            print(
                f"  MQSim [{done_mq:2d}/{len(mq_jobs)}] {r['model'][:7]} | {r['workload'][:12]:12s} | "
                f"SSD={int(r['ssd_gib']):3d}G | {r['config']:18s} | hostDWPD={r['ssd_host_dwpd']:6.2f} | "
                f"WAF={r['device_waf']:5.3f} | nandDWPD={r['physical_nand_dwpd']:6.2f} | "
                f"GC={r['gc_executions']:4d} | ovl={r['lba_overlaps']}",
                flush=True,
            )
        for i in range(len(mq_jobs)):
            mq_rows.append(ordered_mq[i])

    save_csv(OUT_DIR / "eval_mqsim_clean_waf.csv", mq_rows)
    print(f"\n[Eval] ALL Phase D+ evaluations finished cleanly in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()

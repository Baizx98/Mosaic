"""Phase D+ Step 4: Parallel hypothesis-driven exploration of Layers 1, 3, and 4 on dev/calib traces.

Strictly keeps `agent_blind_holdout` UNTOUCHED until mechanism selection is frozen!
Uses ProcessPoolExecutor across CPU cores for fast turnaround.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mosaic.models import load_config
from mosaic.simulator import SimConfig, _precompute_oracle_sets, run_simulation
from mosaic.trace import load_trace

OUT_DIR = ROOT / "results" / "phaseDplus"

import multiprocessing as mp

# Shared read-only data loaded ONCE in parent process before fork (zero redundant JSON I/O!)
_MODELS = None
_WORKLOADS = None
_TRACES = {}
_ORACLES = {}


def _run_job(job: tuple[str, str, str, SimConfig, dict]) -> tuple[str, dict]:
    exp_tag, mname, wname, cfg, extra = job
    wl = _WORKLOADS[wname]
    m = _MODELS[mname].with_block_tokens(wl.block_tokens)
    reqs = _TRACES[wname]
    oc = _ORACLES.get((wname, m.swa_window_blocks))
    res = run_simulation(reqs, m, cfg, workload_name=wname, oracle_cache=oc)
    assert res.illegal_materializations == 0, f"Illegal mat in {cfg.name} {mname} {wname}"
    assert res.mid_load_evictions == 0, f"Mid-load evict in {cfg.name} {mname} {wname}"
    if cfg.ssd_admission == "mosaic_joint_v2":
        assert res.max_ssd_prefix_closure_violations == 0, f"Closure viol in {cfg.name} {mname} {wname}"
        assert res.max_ssd_orphan_full_nodes == 0, f"Orphan SSD full in {cfg.name} {mname} {wname}"
    row = res.to_flat_dict()
    row["final_efs_share"] = res.final_dram_efs_share
    row.update(extra)
    return exp_tag, row


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    global _MODELS, _WORKLOADS, _TRACES, _ORACLES
    t_start = time.time()
    _MODELS, _WORKLOADS = load_config(ROOT / "configs/models.yaml")
    models, workloads = _MODELS, _WORKLOADS
    wl_names = ["agent_calib", "syfi_coding", "agent_coding", "agent_coding_b64", "agent_chat_mixed"]
    for w in wl_names:
        _TRACES[w] = load_trace(workloads[w].path)
        for swa_w in (0, 4, 16):
            _ORACLES[(w, swa_w)] = _precompute_oracle_sets(_TRACES[w], swa_w)
    print(f"[Explore] Preloaded {len(wl_names)} traces + oracles in {time.time() - t_start:.1f}s", flush=True)

    jobs: list[tuple[str, str, str, SimConfig, dict]] = []

    # --- EXP 1: Layer 1 Materialization (Syfi Rollback + Weka B=256/B=64 + Mixed) ---
    for mname in ("qwen36_35b_a3b", "gemma4_26b_a4b"):
        for wname in ("syfi_coding", "agent_coding", "agent_coding_b64", "agent_chat_mixed"):
            wl = workloads[wname]
            stride16 = int(16 * 256 // wl.block_tokens)
            cands = [
                ("L1_Tail", dict(ckpt_placement="per_turn_tail", swa_materialization="all_blocks")),
                ("L1_HiState", dict(ckpt_placement="histate_adaptive", swa_materialization="all_blocks")),
                ("L1_SealedV1", dict(ckpt_placement="sealed_adaptive", swa_materialization="frontier_dedup")),
                ("L1_StableV2", dict(ckpt_placement="stable_boundary", swa_materialization="frontier_dedup", safety_anchor_stride=0)),
                ("L1_StableV2_Safe16", dict(ckpt_placement="stable_boundary", swa_materialization="frontier_dedup", safety_anchor_stride=stride16)),
                ("L1_Oracle", dict(ckpt_placement="branch_oracle", swa_materialization="useful_oracle")),
            ]
            for cname, kw in cands:
                cfg = SimConfig(
                    name=cname, hbm_gib=24.0, dram_gib=32.0, ssd_gib=224.0,
                    dram_write_mode="write_back", dram_version_absorb=True, ssd_admission="saria_2hit", **kw,
                )
                jobs.append(("exp1", mname, wname, cfg, {}))

    # --- EXP 2: Layer 3 DRAM Partitioning & Clean-First Eviction ---
    for mname in ("qwen36_35b_a3b", "gemma4_26b_a4b"):
        for wname in ("agent_chat_mixed", "syfi_coding"):
            for dram_g in (16.0, 32.0, 64.0):
                l3_cands = [
                    ("D0_WriteThrough", dict(dram_write_mode="write_through", dram_version_absorb=False, dram_partition_mode="shared", dram_clean_first=False, ssd_admission="all")),
                    ("D1_WB_Shared", dict(dram_write_mode="write_back", dram_version_absorb=False, dram_partition_mode="shared", dram_clean_first=False, ssd_admission="mosaic_joint_v2", joint_utility_lambda=50.0)),
                    ("D2_WB_Absorb", dict(dram_write_mode="write_back", dram_version_absorb=True, dram_partition_mode="shared", dram_clean_first=False, ssd_admission="mosaic_joint_v2", joint_utility_lambda=50.0)),
                    ("D3_WB_Absorb_Clean1st", dict(dram_write_mode="write_back", dram_version_absorb=True, dram_partition_mode="shared", dram_clean_first=True, ssd_admission="mosaic_joint_v2", joint_utility_lambda=50.0)),
                    ("D4_WB_Absorb_DynPart", dict(dram_write_mode="write_back", dram_version_absorb=True, dram_partition_mode="dynamic_shadow", dram_clean_first=False, ssd_admission="mosaic_joint_v2", joint_utility_lambda=50.0)),
                    ("D5_WB_Absorb_Dyn_Clean", dict(dram_write_mode="write_back", dram_version_absorb=True, dram_partition_mode="dynamic_shadow", dram_clean_first=True, ssd_admission="mosaic_joint_v2", joint_utility_lambda=50.0)),
                ]
                for cname, kw in l3_cands:
                    cfg = SimConfig(
                        name=f"{cname}_D{int(dram_g)}", hbm_gib=16.0, dram_gib=dram_g, ssd_gib=224.0,
                        ckpt_placement="stable_boundary", swa_materialization="frontier_dedup",
                        safety_anchor_stride=16, proactive_trim=True, **kw,
                    )
                    jobs.append(("exp2", mname, wname, cfg, {"dram_gib": dram_g}))

    # --- EXP 3: Layer 4 Pareto Sweep (Mosaic v2 vs v1 vs Faithful Baselines vs Oracle) ---
    base_kw = dict(hbm_gib=16.0, dram_gib=32.0, ssd_gib=224.0)
    for mname in ("qwen36_35b_a3b", "gemma4_26b_a4b"):
        for wname in ("agent_calib", "syfi_coding", "agent_chat_mixed"):
            configs = [
                SimConfig(name="L0_Vanilla", ckpt_placement="per_turn_tail", swa_materialization="all_blocks", dram_write_mode="write_through", ssd_admission="all", **base_kw),
                SimConfig(name="HiState", ckpt_placement="histate_adaptive", swa_materialization="all_blocks", dram_write_mode="write_back", ssd_admission="histate_offload", **base_kw),
                SimConfig(name="Marconi", ckpt_placement="per_turn_tail", swa_materialization="all_blocks", dram_write_mode="write_back", eviction_policy="marconi_utility", ssd_admission="marconi_flops", **base_kw),
                SimConfig(name="Gandalf_Default", ckpt_placement="per_turn_tail", swa_materialization="all_blocks", dram_write_mode="write_back", ssd_admission="gandalf_filter_linear", **base_kw),
                SimConfig(name="Gandalf_FairFront", ckpt_placement="stable_boundary", swa_materialization="frontier_dedup", safety_anchor_stride=16, dram_write_mode="write_back", ssd_admission="gandalf_filter_linear", **base_kw),
                SimConfig(name="SARIA_Default", ckpt_placement="per_turn_tail", swa_materialization="all_blocks", dram_write_mode="write_back", ssd_admission="saria_2hit", **base_kw),
                SimConfig(name="SARIA_FairFront", ckpt_placement="stable_boundary", swa_materialization="frontier_dedup", safety_anchor_stride=16, dram_write_mode="write_back", ssd_admission="saria_2hit", **base_kw),
                SimConfig(name="Mosaic_V1_Liveness", ckpt_placement="sealed_adaptive", swa_materialization="frontier_dedup", safety_anchor_stride=16, dram_write_mode="write_back", dram_version_absorb=True, ssd_admission="mosaic_liveness", proactive_trim=True, **base_kw),
            ]
            for lam in (1.0, 5.0, 15.0, 40.0, 100.0, 250.0, 600.0, 1500.0):
                configs.append(SimConfig(
                    name=f"Mosaic_V2_lam{int(lam)}",
                    ckpt_placement="stable_boundary", swa_materialization="frontier_dedup",
                    safety_anchor_stride=16, dram_write_mode="write_back", dram_version_absorb=True,
                    dram_partition_mode="dynamic_shadow", dram_clean_first=True,
                    ssd_admission="mosaic_joint_v2", joint_utility_lambda=lam, proactive_trim=True, **base_kw,
                ))
            configs.append(SimConfig(
                name="Oracle_Joint", ckpt_placement="branch_oracle", swa_materialization="useful_oracle",
                dram_write_mode="write_back", dram_version_absorb=True, ssd_admission="oracle_ssd_read", **base_kw,
            ))
            for cfg in configs:
                jobs.append(("exp3", mname, wname, cfg, {}))

    print(f"[Explore] Launching {len(jobs)} jobs across 16 forked workers...", flush=True)
    results = {"exp1": [], "exp2": [], "exp3": []}
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=16, mp_context=ctx) as ex:
        futs = {ex.submit(_run_job, j): i for i, j in enumerate(jobs)}
        ordered: dict[int, tuple[str, dict]] = {}
        done_cnt = 0
        for fut in as_completed(futs):
            idx = futs[fut]
            ordered[idx] = fut.result()
            done_cnt += 1
            if done_cnt % 30 == 0 or done_cnt == len(jobs):
                print(f"  Progress: {done_cnt}/{len(jobs)} ({time.time() - t_start:.1f}s)", flush=True)
        for i in range(len(jobs)):
            tag, row = ordered[i]
            results[tag].append(row)

    save_csv(OUT_DIR / "explore_layer1_materialization.csv", results["exp1"])
    save_csv(OUT_DIR / "explore_layer3_dram.csv", results["exp2"])
    save_csv(OUT_DIR / "explore_layer4_pareto.csv", results["exp3"])

    # Print concise summaries
    print("\n=== SUMMARY EXP 2 (DRAM=32 GiB) ===")
    for r in results["exp2"]:
        if r["dram_gib"] == 32.0:
            print(
                f"  {r['model'][:7]} | {r['workload']:16s} | {r['config']:26s} | "
                f"hit={r['effective_hit_rate']*100:5.2f}% | skipF={r['skipped_flops_ratio']*100:5.2f}% | "
                f"ttft99={r['ttft_p99_ms']:6.1f}ms | dwpd={r['ssd_host_dwpd']:6.3f} | efs_sh={r['final_efs_share']:.2f}"
            )

    print("\n=== SUMMARY EXP 3 (agent_chat_mixed & syfi_coding) ===")
    for r in results["exp3"]:
        if r["workload"] in ("agent_chat_mixed", "syfi_coding"):
            print(
                f"  {r['model'][:7]} | {r['workload']:16s} | {r['config']:18s} | "
                f"hit={r['effective_hit_rate']*100:5.2f}% | skipF={r['skipped_flops_ratio']*100:5.2f}% | "
                f"ttft50={r['ttft_p50_ms']:5.1f} | ttft99={r['ttft_p99_ms']:6.1f}ms | "
                f"dwpd={r['ssd_host_dwpd']:6.3f} | waste={r['ssd_wasted_write_ratio']*100:4.1f}% | "
                f"orphN={r['max_ssd_orphan_nodes']:4d} | closV={r['max_ssd_closure_viol']:4d}"
            )
    print(f"\n[Explore] Completed all {len(jobs)} jobs in {time.time() - t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()

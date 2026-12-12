"""Comprehensive unit tests verifying Mosaic v2 simulator invariants, baselines, and MQSim."""

from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mosaic.models import load_config
from mosaic.simulator import (
    KIND_CKPT,
    KIND_FULL,
    OverlapFreeExtentAllocator,
    SimConfig,
    run_simulation,
)
from mosaic.trace import PrefixRequest
from mosaic.mqsim_runner import run_mqsim_tlc


def _make_backstep_trace() -> list[PrefixRequest]:
    """Synthetic 5-turn agent trace where each turn matches L-1 (1-block rollback)."""
    return [
        PrefixRequest(0, 1_000_000_000, 1, 1, (1, 2, 3, 4, 101)),
        PrefixRequest(1, 5_000_000_000, 2, 1, (1, 2, 3, 4, 5, 6, 102)),
        PrefixRequest(2, 10_000_000_000, 3, 1, (1, 2, 3, 4, 5, 6, 7, 8, 103)),
        PrefixRequest(3, 15_000_000_000, 4, 1, (1, 2, 3, 4, 5, 6, 201, 202)),
        PrefixRequest(4, 20_000_000_000, 5, 1, (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 104)),
    ]


def _make_syfi_k2_trace() -> list[PrefixRequest]:
    """Synthetic multi-turn coding trace with consistent k=2 block trailing edits."""
    reqs = []
    base = [1, 2, 3, 4, 5, 6]
    for i in range(12):
        # Match up to len(base), then 2 volatile suffix blocks (replaced next turn!)
        seq = tuple(base + [1000 + i * 10 + 1, 1000 + i * 10 + 2])
        reqs.append(PrefixRequest(i, (i + 1) * 5_000_000_000, i + 1, 1, seq))
        base = base + [10 + i * 2, 11 + i * 2]
    return reqs


def _make_multi_session_stress_trace(n_sessions: int = 12, turns: int = 8) -> list[PrefixRequest]:
    """Multi-session branching stress trace that overflows tiny HBM, DRAM, and SSD."""
    reqs = []
    idx = 0
    ts = 1_000_000_000
    for t in range(turns):
        for s in range(n_sessions):
            # Shared trunk (2 blks) + session stem growing by 3 blks per turn + occasional fork
            trunk = [1, 2]
            stem = [100 * (s + 1) + k for k in range(1, 4 + t * 3)]
            reqs.append(PrefixRequest(idx, ts, idx + 1, s + 1, tuple(trunk + stem)))
            idx += 1
            ts += 2_000_000_000
    return reqs


def test_sealed_boundary_and_dram_absorption():
    models, _ = load_config(ROOT / "configs/models.yaml")
    m = models["qwen36_35b_a3b"]
    reqs = _make_backstep_trace()

    r_tail = run_simulation(
        reqs, m,
        SimConfig(name="tail", ckpt_placement="per_turn_tail", dram_write_mode="write_through"),
    )
    assert r_tail.effective_hit_blocks == 0
    assert r_tail.orphaned_full_blocks > 0
    assert r_tail.illegal_materializations == 0
    assert r_tail.mid_load_evictions == 0

    r_sealed = run_simulation(
        reqs, m,
        SimConfig(
            name="sealed",
            ckpt_placement="sealed_adaptive",
            dram_write_mode="write_back",
            dram_version_absorb=True,
        ),
    )
    assert r_sealed.effective_hit_blocks > 0
    assert r_sealed.ssd_write_bytes_total == 0
    assert r_sealed.illegal_materializations == 0
    assert r_sealed.mid_load_evictions == 0


def test_stable_boundary_multi_block_rollback():
    models, _ = load_config(ROOT / "configs/models.yaml")
    m = models["qwen36_35b_a3b"]
    reqs = _make_syfi_k2_trace()

    r_tail = run_simulation(
        reqs, m,
        SimConfig(name="tail", ckpt_placement="per_turn_tail", dram_write_mode="write_back"),
    )
    r_stable = run_simulation(
        reqs, m,
        SimConfig(name="stable", ckpt_placement="stable_boundary", dram_write_mode="write_back"),
    )
    assert r_tail.effective_hit_blocks == 0
    assert r_stable.effective_hit_blocks > 50
    assert r_stable.illegal_materializations == 0


def test_overlap_free_extent_allocator_heterogeneous_stress():
    """Verify ZERO live-LBA overlap collisions across 3,000 mixed-size alloc/free ops."""
    alloc = OverlapFreeExtentAllocator(logical_capacity_bytes=256 * 1024**3, scale_divisor=256)
    rng = random.Random(42)
    live: list[tuple[int, int]] = []
    for step in range(3000):
        if live and (rng.random() < 0.45 or len(live) > 400):
            k = live.pop(rng.randrange(len(live)))
            alloc.free(k)
        kind = KIND_CKPT if rng.random() < 0.25 else KIND_FULL
        sz = 64_389_120 if kind == KIND_CKPT else 5_242_880
        key = (kind, step)
        res = alloc.try_alloc(key, sz, stream_id=kind)
        while res is None and live:
            k_ev = live.pop(0)
            alloc.free(k_ev)
            res = alloc.try_alloc(key, sz, stream_id=kind)
        if res is not None:
            lba, sc = res
            assert 0 <= lba and lba + sc <= alloc.total_sectors
            live.append(key)
    assert alloc.overlap_collisions == 0
    # Free everything and verify full coalescing back to single interval [(0, total_sectors)]
    for k in live:
        alloc.free(k)
    assert alloc.free_intervals == [(0, alloc.total_sectors)]


def test_zero_mid_load_eviction_under_tiny_hbm():
    models, _ = load_config(ROOT / "configs/models.yaml")
    m = models["qwen36_35b_a3b"]
    reqs = _make_multi_session_stress_trace(n_sessions=6, turns=6)
    # Tiny HBM (0.04 GiB) smaller than a single request's recovery set!
    res = run_simulation(
        reqs, m,
        SimConfig(
            name="tiny_hbm",
            hbm_gib=0.04,
            dram_gib=0.5,
            ssd_gib=4.0,
            ckpt_placement="stable_boundary",
            dram_write_mode="write_back",
            dram_version_absorb=True,
            ssd_admission="mosaic_joint_v2",
            joint_utility_lambda=1.0,
        ),
    )
    assert res.mid_load_evictions == 0
    assert res.illegal_materializations == 0


def test_mosaic_joint_v2_strict_invariants():
    """Verify 0 prefix-closure violations, 0 orphan SSD Full KV, and 0 LBA overlaps under tight SSD."""
    models, _ = load_config(ROOT / "configs/models.yaml")
    reqs = _make_multi_session_stress_trace(n_sessions=12, turns=8)

    for mname in ("qwen36_35b_a3b", "gemma4_26b_a4b", "trimodal_hybrid_35b"):
        m = models[mname]
        res = run_simulation(
            reqs, m,
            SimConfig(
                name=f"joint_v2_{mname}",
                hbm_gib=0.12,
                dram_gib=0.25,
                ssd_gib=2.0,  # Tight SSD forcing heavy SSD eviction!
                ckpt_placement="stable_boundary",
                swa_materialization="frontier_dedup",
                safety_anchor_stride=4,
                dram_write_mode="write_back",
                dram_version_absorb=True,
                dram_lazy_supersede=True,
                dram_partition_mode="shared",
                dram_clean_first=True,
                ssd_admission="mosaic_joint_v2",
                joint_utility_lambda=5.0,
                joint_adaptive_hazard=True,
                proactive_trim=True,
                emit_ssd_trace=True,
                mqsim_scale_divisor=2,
            ),
        )
        assert res.max_ssd_prefix_closure_violations == 0, f"{mname} closure viol!"
        assert res.max_ssd_orphan_full_nodes == 0, f"{mname} orphan SSD full!"
        assert res.lba_overlap_collisions == 0, f"{mname} LBA overlap!"
        assert res.mid_load_evictions == 0, f"{mname} mid-load eviction!"
        assert res.illegal_materializations == 0, f"{mname} illegal materialization!"
        assert res.ssd_write_bytes_total > 0
        assert res.ttft_mean_ms > 0.0


def test_gandalf_orphan_full_kv():
    models, _ = load_config(ROOT / "configs/models.yaml")
    m = models["qwen36_35b_a3b"]
    reqs = _make_backstep_trace()

    r_gandalf = run_simulation(
        reqs, m,
        SimConfig(
            name="gandalf",
            hbm_gib=0.02,
            dram_gib=0.02,
            ssd_gib=10.0,
            ckpt_placement="sealed_adaptive",
            dram_write_mode="write_through",
            ssd_admission="gandalf_filter_linear",
        ),
    )
    assert r_gandalf.ssd_write_bytes_ckpt == 0
    assert r_gandalf.ssd_write_bytes_full > 0
    assert r_gandalf.orphaned_full_blocks > 0
    assert r_gandalf.max_ssd_orphan_full_nodes > 0


def test_faithful_baselines_and_multigranularity():
    models, _ = load_config(ROOT / "configs/models.yaml")
    m_b256 = models["gemma4_26b_a4b"]
    m_b64 = m_b256.with_block_tokens(64)
    assert m_b64.full_kv_bytes_per_block == m_b256.full_kv_bytes_per_block // 4
    assert m_b64.swa_window_blocks == m_b256.swa_window_blocks * 4

    m_lin = models["qwen36_35b_a3b"]
    reqs = _make_multi_session_stress_trace(n_sessions=6, turns=6)
    for cfg in (
        SimConfig(name="HiState", hbm_gib=0.1, dram_gib=0.2, ssd_gib=4.0, ckpt_placement="histate_adaptive", dram_write_mode="write_back", ssd_admission="histate_offload"),
        SimConfig(name="Marconi", hbm_gib=0.1, dram_gib=0.2, ssd_gib=4.0, ckpt_placement="per_turn_tail", dram_write_mode="write_back", eviction_policy="marconi_utility", ssd_admission="marconi_flops"),
        SimConfig(name="SARIA", hbm_gib=0.1, dram_gib=0.2, ssd_gib=4.0, ckpt_placement="stable_boundary", dram_write_mode="write_back", ssd_admission="saria_2hit"),
    ):
        r = run_simulation(reqs, m_lin, cfg)
        assert r.illegal_materializations == 0
        assert r.mid_load_evictions == 0
        assert r.ttft_p99_ms >= r.ttft_p50_ms > 0.0


def test_mqsim_smoke_overlap_free(tmp_path: Path):
    models, _ = load_config(ROOT / "configs/models.yaml")
    m = models["qwen36_35b_a3b"]
    reqs = _make_multi_session_stress_trace(n_sessions=8, turns=6)
    sim = run_simulation(
        reqs, m,
        SimConfig(
            name="mqsim_smoke_v2",
            hbm_gib=0.05,
            dram_gib=0.10,
            ssd_gib=448.0,
            ckpt_placement="stable_boundary",
            dram_write_mode="write_back",
            dram_version_absorb=True,
            ssd_admission="mosaic_joint_v2",
            joint_utility_lambda=1.0,
            proactive_trim=True,
            emit_ssd_trace=True,
            mqsim_scale_divisor=256,
        ),
    )
    assert sim.lba_overlap_collisions == 0
    assert sim.max_ssd_prefix_closure_violations == 0
    assert sim.max_ssd_orphan_full_nodes == 0
    assert len(sim.ssd_events) > 0
    phys = run_mqsim_tlc(sim.ssd_events, tmp_path / "mqsim", "smoke_v2")
    assert phys.host_write_bytes > 0
    assert phys.nand_programmed_bytes >= phys.host_write_bytes
    assert phys.device_waf >= 1.0

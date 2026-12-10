"""Unit tests verifying Mosaic simulator invariants and MQSim runner smoke test."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mosaic.models import load_config
from mosaic.simulator import SimConfig, run_simulation
from mosaic.trace import PrefixRequest
from mosaic.mqsim_runner import run_mqsim_tlc


def _make_backstep_trace() -> list[PrefixRequest]:
    """Synthetic 5-turn agent trace where each turn matches L-1 (sealed boundary)."""
    # Turn 1: [1, 2, 3, 4, 101] (tail 101 changes on turn 2!)
    # Turn 2: [1, 2, 3, 4, 5, 6, 102]
    # Turn 3: [1, 2, 3, 4, 5, 6, 7, 8, 103]
    # Turn 4 (branch from turn 2 sealed): [1, 2, 3, 4, 5, 6, 201, 202]
    # Turn 5: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 104]
    return [
        PrefixRequest(0, 1_000_000_000, 1, 1, (1, 2, 3, 4, 101)),
        PrefixRequest(1, 5_000_000_000, 2, 1, (1, 2, 3, 4, 5, 6, 102)),
        PrefixRequest(2, 10_000_000_000, 3, 1, (1, 2, 3, 4, 5, 6, 7, 8, 103)),
        PrefixRequest(3, 15_000_000_000, 4, 1, (1, 2, 3, 4, 5, 6, 201, 202)),
        PrefixRequest(4, 20_000_000_000, 5, 1, (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 104)),
    ]


def test_sealed_boundary_and_dram_absorption():
    models, _ = load_config(ROOT / "configs/models.yaml")
    m = models["qwen36_35b_a3b"]
    reqs = _make_backstep_trace()

    # Naive tail checkpoint misses EVERY backstep-1 turn!
    r_tail = run_simulation(
        reqs, m,
        SimConfig(name="tail", ckpt_placement="per_turn_tail", dram_write_mode="write_through"),
    )
    assert r_tail.effective_hit_blocks == 0
    assert r_tail.orphaned_full_blocks > 0

    # Sealed adaptive checkpoint captures backstep-1 hits!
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
    assert r_sealed.ssd_write_bytes_total == 0  # fits completely in DRAM!


def test_gandalf_orphan_full_kv():
    models, _ = load_config(ROOT / "configs/models.yaml")
    m = models["qwen36_35b_a3b"]
    reqs = _make_backstep_trace()

    # Tiny HBM & DRAM (only 0.05 GiB) so checkpoints get evicted immediately;
    # Gandalf filters Linear checkpoints from SSD while keeping Full KV on SSD -> orphaned Full KV!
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


def test_swa_exact_vs_bounded_replay():
    models, _ = load_config(ROOT / "configs/models.yaml")
    m = models["gemma4_26b_a4b"]
    reqs = _make_backstep_trace()

    r_all = run_simulation(
        reqs, m,
        SimConfig(name="swa_all", swa_materialization="all_blocks", dram_write_mode="write_through"),
    )
    r_front = run_simulation(
        reqs, m,
        SimConfig(name="swa_front", swa_materialization="frontier_dedup", ckpt_placement="sealed_adaptive", dram_write_mode="write_through"),
    )
    r_approx = run_simulation(
        reqs, m,
        SimConfig(name="swa_approx", swa_materialization="bounded_replay_approx", dram_write_mode="write_through"),
    )
    assert r_front.ssd_write_bytes_swa <= r_all.ssd_write_bytes_swa
    assert r_approx.ssd_write_bytes_swa == 0
    assert r_approx.effective_hit_blocks == r_all.effective_hit_blocks


def test_mqsim_smoke(tmp_path: Path):
    models, _ = load_config(ROOT / "configs/models.yaml")
    m = models["qwen36_35b_a3b"]
    reqs = _make_backstep_trace()
    sim = run_simulation(
        reqs, m,
        SimConfig(
            name="mqsim_smoke",
            hbm_gib=0.05,
            dram_gib=0.05,
            ssd_gib=448.0,
            ckpt_placement="sealed_adaptive",
            dram_write_mode="write_through",
            emit_ssd_trace=True,
        ),
    )
    assert len(sim.ssd_events) > 0
    phys = run_mqsim_tlc(sim.ssd_events, tmp_path / "mqsim", "smoke")
    assert phys.host_write_bytes > 0
    assert phys.nand_programmed_bytes >= phys.host_write_bytes
    assert phys.device_waf >= 1.0

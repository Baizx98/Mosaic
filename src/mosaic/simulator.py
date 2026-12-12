"""Three-tier (HBM-DRAM-SSD) heterogeneous attention prefix-cache simulator (Phase D+ v2).

Supports exact recovery semantics & formal runtime invariant auditing for:
  - Pure Full Attention (Qwen3-30B-A3B)
  - Full + Linear/SSM Recurrent State (Qwen3.6-35B-A3B)
  - Full + Sliding Window Attention (Gemma-4-26B-A4B)
  - Tri-Modal Full + SWA + Linear (TriModal-35B)

Phase D+ Credibility & Mechanism Deepening upgrades:
  1. OverlapFreeExtentAllocator: strictly zero live-LBA overlap collisions via sorted
     coalescing free intervals + 8 KiB page bitmap assertion.
  2. Request-scoped Recovery-Set Pinning (`req_pinned`): zero mid-load self-eviction.
  3. Materialization Legality Enforcement: newly created Ckpt/SWA objects must lie
     strictly within the forward-computed suffix `[eff_hit..n_blk)`.
  4. Runtime SSD Prefix-Closure & Anchor-Completeness (No-Orphan) Auditor.
  5. Hardware-grounded End-to-End TTFT model (P50 / P95 / P99 / Mean).
  6. Faithful external baselines: HiState (adaptive interval + trajectory sparsification),
     Marconi (FLOPs/byte compute-utility eviction), Gandalf (attention-type filter),
     SARIA (multi-hit write-back filter).
  7. Deepened Mosaic v2 mechanisms:
     - Layer 1: Stable Recovery-Boundary Adaptive Checkpointing (`stable_boundary`)
     - Layer 3: Dynamic Two-Pool DRAM Partitioning (`dynamic_shadow`) + Clean-First Eviction
     - Layer 4: Marginal-Benefit-per-Incremental-Write-Cost Atomic Recovery-Set Joint
       Persistence (`mosaic_joint_v2`) with Bottom-Up Anchor-Safe SSD Eviction.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
import math
from typing import Literal

from .models import ModelSpec
from .trace import PrefixRequest

# Object kinds: 0 = Full KV block, 1 = SWA KV block, 2 = Recurrent Checkpoint
KIND_FULL = 0
KIND_SWA = 1
KIND_CKPT = 2
KIND_NAMES = {KIND_FULL: "full", KIND_SWA: "swa", KIND_CKPT: "ckpt"}

ObjKey = tuple[int, int]  # (kind, node_id)


@dataclass(frozen=True)
class SimConfig:
    name: str
    hbm_gib: float = 24.0
    dram_gib: float = 64.0
    ssd_gib: float = 448.0  # 256x of MQSim 1,792 MiB TLC pool
    window_seconds: float = 21600.0

    # Layer 1: HBM Materialization / Checkpoint & SWA Boundary Placement
    ckpt_placement: Literal[
        "every_1blk",
        "every_4blk",
        "every_16blk",
        "per_turn_tail",
        "histate_adaptive",
        "sealed_adaptive",
        "stable_boundary",
        "branch_oracle",
    ] = "per_turn_tail"
    safety_anchor_stride: int = 0  # optional sparse internal anchor (blocks)
    histate_stride_blocks: int = 8  # HiState adaptive checkpoint interval (in B=256 equiv blocks)
    swa_materialization: Literal[
        "all_blocks",
        "snapshot_per_turn",
        "frontier_dedup",
        "useful_oracle",
        "bounded_replay_approx",
    ] = "all_blocks"

    # Layer 2: Compact Data Representation (default 1.0 = exact lossless)
    ckpt_compress_ratio: float = 1.0

    # Layer 3: DRAM Residency, Partitioning & Version-Overwrite Absorption
    dram_write_mode: Literal["write_through", "write_back"] = "write_through"
    dram_version_absorb: bool = False
    dram_lazy_supersede: bool = False  # Phase D+ Iter2: cold-head zero-write demotion (preserves rollback hits!)
    dram_partition_mode: Literal["shared", "dynamic_shadow"] = "shared"
    dram_clean_first: bool = False
    dram_init_efs_share: float = 0.50
    eviction_policy: Literal["lru", "marconi_utility"] = "lru"
    avoid_clean_rewrite: bool = True

    # Layer 4: DRAM-SSD Joint Persistence & Recovery-Set Control
    ssd_admission: Literal[
        "all",
        "gandalf_filter_linear",
        "saria_2hit",
        "marconi_flops",
        "histate_offload",
        "mosaic_recovery_set",
        "mosaic_liveness",
        "mosaic_joint_v2",
        "oracle_ssd_read",
    ] = "all"
    anchor_min_stride_blocks: int = 16
    full_kv_min_hits_for_ssd: int = 2
    liveness_bypass_gap_s: float = 45.0
    liveness_session_idle_s: float = 180.0
    liveness_trunk_min_hits: int = 6

    # Layer 4 (Mosaic v2 Joint Utility-to-Write-Cost parameters)
    joint_utility_lambda: float = 50.0  # GFLOPs saved per MiB incremental SSD write
    joint_tau_bypass_s: float = 45.0    # smooth exponential decay for bypassed branches
    joint_tau_idle_s: float = 240.0     # max idle decay cap (self-calibrated by per-root EWMA IAT when adaptive_hazard=True)
    joint_adaptive_hazard: bool = False  # Phase D+ Iter2: self-calibrating IAT hazard + 1-touch discount + RAM-only safety anchors

    proactive_trim: bool = False
    trim_on_eviction: bool = True

    # Layer 5: SSD Stream Layout (for MQSim physical FTL/GC replay)
    ssd_stream_mode: Literal["single", "type_split", "role_lifekv", "coinvalidation"] = "single"
    num_ssd_streams: int = 4

    # Hardware-grounded TTFT Latency Model Parameters
    gpu_effective_tflops: float = 300.0   # sustained BF16 prefill TFLOP/s (e.g. H100/L40S class)
    pcie_dram_to_hbm_gbps: float = 32.0   # sustained PCIe Gen4/5 H2D GB/s
    nvme_ssd_read_gbps: float = 6.0       # sustained Gen4 enterprise NVMe read GB/s
    nvme_base_latency_ms: float = 0.25    # fixed NVMe command overhead when SSD read > 0

    # Trace emission for MQSim
    emit_ssd_trace: bool = False
    mqsim_scale_divisor: int = 256  # scales ssd_gib and object bytes by 1/256 for MQSim


@dataclass
class SimResult:
    config_name: str
    model_name: str
    workload_name: str
    num_requests: int
    total_served_tokens: int
    total_new_tokens: int

    # Prefix & Compute Metrics
    ideal_lcp_blocks: int
    full_lcp_blocks: int
    effective_hit_blocks: int
    orphaned_full_blocks: int
    ideal_hit_rate: float
    effective_hit_rate: float
    orphan_full_ratio: float
    total_no_cache_flops: float
    actual_prefill_flops: float
    skipped_flops_ratio: float
    replay_overhead_flops_ratio: float
    recompute_tokens_ratio: float

    # End-to-End TTFT Metrics (ms)
    ttft_mean_ms: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float

    # Host SSD Write Metrics
    ssd_write_bytes_total: int
    ssd_write_bytes_full: int
    ssd_write_bytes_swa: int
    ssd_write_bytes_ckpt: int
    ssd_clean_rewrites_bytes: int
    ssd_read_bytes_total: int
    ssd_read_bytes_full: int
    ssd_read_bytes_swa: int
    ssd_read_bytes_ckpt: int
    ssd_wasted_write_bytes: int
    ssd_wasted_write_ratio: float
    ssd_host_dwpd: float
    ssd_kib_per_served_tok: float
    ssd_kib_per_req: float
    dram_absorbed_ckpt_count: int
    dram_absorbed_swa_count: int
    proactive_trim_bytes: int
    ssd_evict_count: int

    # Runtime Correctness & Invariant Audit Metrics (ALL 0 for Mosaic v2!)
    lba_overlap_collisions: int = 0
    mid_load_evictions: int = 0
    illegal_materializations: int = 0
    max_ssd_prefix_closure_violations: int = 0
    max_ssd_orphan_full_nodes: int = 0
    final_dram_efs_share: float = 0.50

    # Optional MQSim raw block events: (ts_ns, op, stream_id, start_lba, sectors)
    ssd_events: list[tuple[int, str, int, int, int]] = field(default_factory=list, repr=False)

    def to_flat_dict(self) -> dict:
        return {
            "config": self.config_name,
            "model": self.model_name,
            "workload": self.workload_name,
            "requests": self.num_requests,
            "effective_hit_rate": round(self.effective_hit_rate, 5),
            "ideal_hit_rate": round(self.ideal_hit_rate, 5),
            "orphan_full_ratio": round(self.orphan_full_ratio, 5),
            "skipped_flops_ratio": round(self.skipped_flops_ratio, 5),
            "replay_overhead_flops_ratio": round(self.replay_overhead_flops_ratio, 5),
            "recompute_tokens_ratio": round(self.recompute_tokens_ratio, 5),
            "ttft_mean_ms": round(self.ttft_mean_ms, 3),
            "ttft_p50_ms": round(self.ttft_p50_ms, 3),
            "ttft_p95_ms": round(self.ttft_p95_ms, 3),
            "ttft_p99_ms": round(self.ttft_p99_ms, 3),
            "ssd_write_gib": round(self.ssd_write_bytes_total / (1024**3), 3),
            "ssd_write_full_gib": round(self.ssd_write_bytes_full / (1024**3), 3),
            "ssd_write_swa_gib": round(self.ssd_write_bytes_swa / (1024**3), 3),
            "ssd_write_ckpt_gib": round(self.ssd_write_bytes_ckpt / (1024**3), 3),
            "ssd_read_gib": round(self.ssd_read_bytes_total / (1024**3), 3),
            "ssd_wasted_write_ratio": round(self.ssd_wasted_write_ratio, 4),
            "ssd_host_dwpd": round(self.ssd_host_dwpd, 4),
            "ssd_kib_per_served_tok": round(self.ssd_kib_per_served_tok, 5),
            "dram_absorbed_ckpts": self.dram_absorbed_ckpt_count,
            "dram_absorbed_swas": self.dram_absorbed_swa_count,
            "proactive_trim_gib": round(self.proactive_trim_bytes / (1024**3), 3),
            "ssd_evicts": self.ssd_evict_count,
            "lba_overlaps": self.lba_overlap_collisions,
            "mid_load_evicts": self.mid_load_evictions,
            "illegal_mats": self.illegal_materializations,
            "max_ssd_closure_viol": self.max_ssd_prefix_closure_violations,
            "max_ssd_orphan_nodes": self.max_ssd_orphan_full_nodes,
        }


class OverlapFreeExtentAllocator:
    """Strictly overlap-free, coalescing, 8 KiB page-aligned LBA extent allocator for MQSim.

    Maintains:
      - `free_intervals`: sorted list of disjoint maximal `[start_sec, end_sec)` free extents.
      - `page_bitmap`: 1 byte per 8 KiB page (16 sectors) asserting ZERO live-LBA overlap.
      - `cursor_sec`: next-fit rotating cursor to spread writes naturally across LBA space.

    NEVER wraps around onto live occupied LBAs! If no contiguous free extent fits, returns
    `None` so the SSD cache layer evicts & trims victims until coalesced space is available.
    """

    PAGE_SECTORS = 16  # 8 KiB NAND page

    def __init__(self, logical_capacity_bytes: int, scale_divisor: int):
        self.scale_divisor = scale_divisor
        scaled_bytes = logical_capacity_bytes // scale_divisor
        self.total_sectors = (scaled_bytes // 512 // self.PAGE_SECTORS) * self.PAGE_SECTORS
        self.total_pages = self.total_sectors // self.PAGE_SECTORS
        self.free_intervals: list[tuple[int, int]] = [(0, self.total_sectors)] if self.total_sectors > 0 else []
        self.page_bitmap = bytearray(self.total_pages)
        self.cursor_sec = 0
        self.active: dict[ObjKey, tuple[int, int, int]] = {}
        self.overlap_collisions = 0

    def scaled_sectors(self, raw_bytes: int) -> int:
        sb = max(8192, raw_bytes // self.scale_divisor)
        pages = max(1, (sb + 8191) // 8192)
        return pages * self.PAGE_SECTORS

    def _find_free_slot(self, sc: int) -> int | None:
        """Next-fit search in sorted `free_intervals`; returns index or None."""
        n = len(self.free_intervals)
        if n == 0 or sc > self.total_sectors:
            return None
        start_idx = bisect_left(self.free_intervals, (self.cursor_sec, -1))
        for offset in range(n):
            idx = (start_idx + offset) % n
            s, e = self.free_intervals[idx]
            if e - s >= sc:
                return idx
        return None

    def try_alloc(self, key: ObjKey, raw_bytes: int, stream_id: int) -> tuple[int, int] | None:
        if key in self.active:
            lba, sc, _ = self.active[key]
            self.active[key] = (lba, sc, stream_id)
            return lba, sc
        sc = self.scaled_sectors(raw_bytes)
        idx = self._find_free_slot(sc)
        if idx is None:
            return None
        s, e = self.free_intervals[idx]
        lba = s
        if e - s == sc:
            self.free_intervals.pop(idx)
        else:
            self.free_intervals[idx] = (s + sc, e)
        self.cursor_sec = (lba + sc) % max(self.PAGE_SECTORS, self.total_sectors)

        p0 = lba // self.PAGE_SECTORS
        pages = sc // self.PAGE_SECTORS
        p1 = p0 + pages
        if any(self.page_bitmap[p0:p1]):
            self.overlap_collisions += 1
            raise AssertionError(f"OverlapFreeExtentAllocator invariant violated at LBA {lba}..{lba+sc}")
        self.page_bitmap[p0:p1] = b"\x01" * pages
        self.active[key] = (lba, sc, stream_id)
        return lba, sc

    def get(self, key: ObjKey) -> tuple[int, int, int] | None:
        return self.active.get(key)

    def free(self, key: ObjKey) -> tuple[int, int, int] | None:
        info = self.active.pop(key, None)
        if info is None:
            return None
        lba, sc, _ = info
        p0 = lba // self.PAGE_SECTORS
        pages = sc // self.PAGE_SECTORS
        p1 = p0 + pages
        self.page_bitmap[p0:p1] = b"\x00" * pages

        # Insert [lba, lba + sc) into sorted free_intervals and coalesce adjacent extents
        end = lba + sc
        idx = bisect_left(self.free_intervals, (lba, end))
        new_s, new_e = lba, end
        merge_left = idx > 0 and self.free_intervals[idx - 1][1] == new_s
        merge_right = idx < len(self.free_intervals) and self.free_intervals[idx][0] == new_e
        if merge_left and merge_right:
            self.free_intervals[idx - 1] = (self.free_intervals[idx - 1][0], self.free_intervals[idx][1])
            self.free_intervals.pop(idx)
        elif merge_left:
            self.free_intervals[idx - 1] = (self.free_intervals[idx - 1][0], new_e)
        elif merge_right:
            self.free_intervals[idx] = (new_s, self.free_intervals[idx][1])
        else:
            self.free_intervals.insert(idx, (new_s, new_e))
        return info


def _precompute_oracle_sets(
    reqs: list[PrefixRequest],
    swa_window_blocks: int,
) -> tuple[set[int], set[int], dict[int, int], dict[int, int], dict[int, int]]:
    """Offline pass over trace to compute exact future-use last-request indices."""
    children: dict[tuple[int, int], int] = {}
    node_count = 1
    oracle_resume_nodes: set[int] = set()
    oracle_useful_swa_nodes: set[int] = set()
    last_full_use_req: dict[int, int] = {}
    last_ckpt_use_req: dict[int, int] = {}
    last_swa_use_req: dict[int, int] = {}

    for r in reqs:
        cur = 0
        lcp = 0
        matched_path: list[int] = []
        for h in r.hash_ids:
            nxt = children.get((cur, h))
            if nxt is None:
                break
            cur = nxt
            matched_path.append(cur)
            last_full_use_req[cur] = r.index
            lcp += 1
        if lcp > 0:
            oracle_resume_nodes.add(cur)
            last_ckpt_use_req[cur] = r.index
            if swa_window_blocks > 0:
                for nid in matched_path[max(0, lcp - swa_window_blocks):]:
                    oracle_useful_swa_nodes.add(nid)
                    last_swa_use_req[nid] = r.index
        for h in r.hash_ids[lcp:]:
            nid = node_count
            children[(cur, h)] = nid
            node_count += 1
            cur = nid

    return (
        oracle_resume_nodes,
        oracle_useful_swa_nodes,
        last_full_use_req,
        last_ckpt_use_req,
        last_swa_use_req,
    )


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(q * len(sorted_vals))) - 1))
    return sorted_vals[idx]


def run_simulation(
    reqs: list[PrefixRequest],
    model: ModelSpec,
    cfg: SimConfig,
    workload_name: str = "unknown",
    oracle_cache: tuple[set[int], set[int], dict[int, int], dict[int, int], dict[int, int]] | None = None,
) -> SimResult:
    """Execute 3-tier heterogeneous attention prefix cache simulation with full invariant checks."""
    GiB = 1024 ** 3
    hbm_cap = int(cfg.hbm_gib * GiB)
    dram_cap = int(cfg.dram_gib * GiB)
    ssd_cap = int(cfg.ssd_gib * GiB)

    full_blk_b = model.full_kv_bytes_per_block
    swa_blk_b = model.swa_kv_bytes_per_block
    swa_w = model.swa_window_blocks
    ckpt_b = int(round(model.checkpoint_bytes * cfg.ckpt_compress_ratio))

    def obj_size(kind: int) -> int:
        if kind == KIND_FULL:
            return full_blk_b
        if kind == KIND_SWA:
            return swa_blk_b
        return ckpt_b

    need_oracle = (
        cfg.ckpt_placement == "branch_oracle"
        or cfg.swa_materialization == "useful_oracle"
        or cfg.ssd_admission == "oracle_ssd_read"
    )
    if need_oracle:
        if oracle_cache is None:
            oracle_resume, oracle_swa, last_full_use, last_ckpt_use, last_swa_use = _precompute_oracle_sets(reqs, swa_w)
        else:
            oracle_resume, oracle_swa, last_full_use, last_ckpt_use, last_swa_use = oracle_cache
    else:
        oracle_resume, oracle_swa = set(), set()
        last_full_use, last_ckpt_use, last_swa_use = {}, {}, {}

    # Global prefix tree
    children: dict[tuple[int, int], int] = {}
    node_parent: list[int] = [-1]
    node_depth: list[int] = [0]
    node_access: list[int] = [0]
    node_child_cnt: list[int] = [0]
    node_affinity: list[int] = [-1]
    node_root_hash: list[int] = [0]
    node_first_ts: list[float] = [0.0]
    node_last_ts: list[float] = [0.0]
    root_last_ts: dict[int, float] = defaultdict(float)
    root_ewma_iat: dict[int, float] = {}
    root_max_depth: dict[int, int] = defaultdict(int)
    current_ts_s = 0.0
    current_req_idx = 0

    # 3-tier caches: OrderedDict[ObjKey, int(size_bytes)] (LRU order: oldest at front)
    hbm: OrderedDict[ObjKey, int] = OrderedDict()
    dram: OrderedDict[ObjKey, int] = OrderedDict()
    ssd: OrderedDict[ObjKey, int] = OrderedDict()
    hbm_used = 0
    dram_used = 0
    dram_full_used = 0
    dram_efs_used = 0
    ssd_used = 0

    # Layer 3 dynamic DRAM partitioning state (ARC/Ghost-guided)
    use_dyn_dram = (
        cfg.dram_partition_mode == "dynamic_shadow"
        and (model.has_linear or model.has_swa)
        and dram_cap > 0
    )
    dram_efs_share = max(0.15, min(0.85, cfg.dram_init_efs_share))
    ghost_efs_evicted: OrderedDict[ObjKey, None] = OrderedDict()
    ghost_full_evicted: OrderedDict[ObjKey, None] = OrderedDict()
    GHOST_CAP = 4096

    def _record_ghost(g: OrderedDict[ObjKey, None], key: ObjKey) -> None:
        g[key] = None
        g.move_to_end(key)
        if len(g) > GHOST_CAP:
            g.popitem(last=False)

    # Metadata for DRAM dirty state, lazy superseded EFS, SSD usage tracking, and pinning
    dram_dirty: set[ObjKey] = set()
    dram_superseded: set[ObjKey] = set()
    ram_only_safety_keys: set[ObjKey] = set()
    ssd_ever_read: set[ObjKey] = set()
    ssd_write_size_at_insert: dict[ObjKey, int] = {}
    ssd_evict_count = 0
    proactive_trim_bytes = 0
    req_pinned: set[ObjKey] = set()
    req_pinned_nodes: set[int] = set()

    # Layer 1 causal rollback histogram (K_MAX = 8 blocks + overflow bucket 9)
    K_MAX = 8
    node_tail_offset: dict[int, int] = {}
    root_rb_hist: dict[int, list[int]] = defaultdict(lambda: [0] * (K_MAX + 2))
    global_rb_hist: list[int] = [0] * (K_MAX + 2)
    # Legacy binary backstep-1 counters (for sealed_adaptive backwards compat)
    root_backstep1: dict[int, int] = defaultdict(int)
    root_exact_tail: dict[int, int] = defaultdict(int)
    global_backstep1 = 0
    global_exact_tail = 0
    node_was_end: set[int] = set()
    node_was_penult: set[int] = set()

    # Track SSD-persisted anchors (legacy policies)
    aff_ssd_anchor_depth: dict[int, int] = {}
    aff_ssd_anchor_node: dict[int, int] = {}

    # Layer 4 (Mosaic v2): Atomic Recovery-Set & Bottom-Up Anchor-Safe SSD State
    use_joint_v2 = (cfg.ssd_admission == "mosaic_joint_v2")
    ssd_anchors: OrderedDict[int, int] = OrderedDict()
    ssd_anchor_refcnt: dict[int, int] = {}
    ssd_swa_refcnt: dict[int, int] = {}
    root_dirty_anchors: dict[int, set[int]] = defaultdict(set)

    # Optional MQSim overlap-free LBA allocator & trace events
    alloc = OverlapFreeExtentAllocator(ssd_cap, cfg.mqsim_scale_divisor) if cfg.emit_ssd_trace else None
    ssd_events: list[tuple[int, str, int, int, int]] = []

    # Counters
    ssd_w_total = ssd_w_full = ssd_w_swa = ssd_w_ckpt = 0
    ssd_clean_rewrites = 0
    ssd_r_total = ssd_r_full = ssd_r_swa = ssd_r_ckpt = 0
    ssd_wasted_bytes = 0
    dram_absorbed_ckpts = 0
    dram_absorbed_swas = 0

    ideal_lcp_total = 0
    full_lcp_total = 0
    eff_hit_total = 0
    orphan_full_total = 0
    total_served_tokens = 0
    total_new_tokens = 0
    total_recompute_tokens = 0
    total_no_cache_flops = 0.0
    actual_prefill_flops = 0.0
    replay_overhead_flops = 0.0
    ttft_list_ms: list[float] = []

    # Per-request I/O byte accumulators for TTFT modeling
    req_dram_load_bytes = 0
    req_ssd_read_bytes = 0

    # Runtime correctness & invariant audit counters
    mid_load_evictions = 0
    illegal_materializations = 0
    max_ssd_closure_viol = 0
    max_ssd_orphan_nodes = 0

    def is_resident(key: ObjKey) -> bool:
        return (key in hbm) or (key in dram) or (key in ssd)

    def ancestor_chain(nid: int) -> list[int]:
        chain: list[int] = []
        u = nid
        while u > 0:
            chain.append(u)
            u = node_parent[u]
        chain.reverse()
        return chain

    def compute_stream_id(key: ObjKey) -> int:
        kind, nid = key
        if cfg.ssd_stream_mode == "single":
            return 0
        if cfg.ssd_stream_mode == "type_split":
            return 0 if kind == KIND_FULL else 1
        if cfg.ssd_stream_mode == "role_lifekv":
            acc = node_access[nid]
            if kind == KIND_FULL and acc >= 8:
                return 0
            if kind == KIND_FULL and acc >= 2:
                return 1
            return 2
        aff = node_affinity[nid]
        if cfg.num_ssd_streams <= 1:
            return 0
        if kind == KIND_FULL and node_access[nid] >= 12 and node_child_cnt[nid] >= 2:
            return 0
        return 1 + (aff % max(1, cfg.num_ssd_streams - 1))

    def marconi_utility_score(key: ObjKey, rank_from_oldest: int) -> float:
        """Faithful Marconi compute-to-memory utility proxy (FLOPs saved / bytes, recency-weighted).
        Lower score = better eviction victim."""
        kind, nid = key
        sz_mib = max(1e-3, obj_size(kind) / (1024.0 ** 2))
        d = node_depth[nid]
        # Saved FLOPs proxy: deeper prefix blocks/checkpoints protect larger compute prefixes,
        # boosted by reuse frequency and recency (rank_from_oldest = 0 is oldest).
        age_factor = 1.0 + 0.05 * rank_from_oldest
        reuse_factor = math.log2(1.0 + max(1, node_access[nid]))
        if kind == KIND_CKPT:
            flops_proxy = model.prefill_flops_estimate(d * model.block_tokens, 0) / 1e12
        else:
            flops_proxy = model.prefill_flops_estimate(model.block_tokens, max(0, d - 1) * model.block_tokens) / 1e12
        return (age_factor * reuse_factor * flops_proxy) / sz_mib

    def pick_victim_from_od(
        cache: OrderedDict[ObjKey, int],
        pinned: set[ObjKey],
        kind_group: str | None = None,  # None | "full" | "efs"
        clean_first: bool = False,
        use_marconi: bool = False,
        scan_limit: int = 32,
    ) -> ObjKey | None:
        """Pick an unpinned eviction victim from an OrderedDict in O(1) amortized time."""
        if not cache:
            return None

        def _matches_group(k: ObjKey) -> bool:
            if kind_group is None:
                return True
            if kind_group == "full":
                return k[0] == KIND_FULL
            return k[0] != KIND_FULL

        if not clean_first and not use_marconi:
            for k in cache:
                if k not in pinned and _matches_group(k):
                    return k
            return None

        # Bounded cold-window scan: ALWAYS evict zero-cost superseded EFS first!
        candidates: list[tuple[int, ObjKey]] = []
        clean_victim: ObjKey | None = None
        for k in cache:
            if k in pinned or not _matches_group(k):
                continue
            if k in dram_superseded:
                return k
            if clean_first and (k not in dram_dirty):
                clean_victim = k
                if not use_marconi:
                    return clean_victim
            candidates.append((len(candidates), k))
            if len(candidates) >= scan_limit:
                break
        if not candidates:
            return None
        if clean_victim is not None and not use_marconi:
            return clean_victim
        if use_marconi:
            # Among cold window, pick lowest FLOPs/byte utility (clean objects get 0.5x bias if clean_first)
            best_k = None
            best_score = float("inf")
            for rank, k in candidates:
                sc = marconi_utility_score(k, rank)
                if clean_first and k not in dram_dirty:
                    sc *= 0.5
                if sc < best_score:
                    best_score = sc
                    best_k = k
            return best_k
        return candidates[0][1]

    # -------------------------------------------------------------------------
    # SSD Tier Primitives (Overlap-Free Allocation + Optional Anchor-Safe Eviction)
    # -------------------------------------------------------------------------
    def ssd_trim_key(key: ObjKey, ts_ns: int, count_as_proactive: bool = False) -> None:
        nonlocal ssd_used, ssd_wasted_bytes, proactive_trim_bytes
        sz = ssd.pop(key, None)
        if sz is None:
            return
        ssd_used -= sz
        if key not in ssd_ever_read:
            ssd_wasted_bytes += ssd_write_size_at_insert.pop(key, sz)
        else:
            ssd_write_size_at_insert.pop(key, None)
            ssd_ever_read.discard(key)
        if count_as_proactive:
            proactive_trim_bytes += sz
        if alloc is not None:
            info = alloc.free(key)
            if info is not None and (cfg.trim_on_eviction or count_as_proactive):
                lba, sc, sid = info
                ssd_events.append((ts_ns, "TRIM", sid, lba, sc))

    def ssd_retire_anchor(a: int, ts_ns: int, count_as_proactive: bool = False) -> bool:
        """Bottom-Up Anchor-Safe SSD Eviction for Mosaic v2.

        Removes anchor `a`'s EFS from SSD and walks bottom-up along `ancestor_chain(a)`,
        decrementing `ssd_anchor_refcnt` and TRIMming every Full KV block whose refcount hits 0.
        Preserves BOTH SSD Prefix Closure (0 violations) AND No-Orphan Full KV (0 orphans)!
        """
        nonlocal ssd_evict_count
        if a not in ssd_anchors:
            return False
        ssd_anchors.pop(a)
        chain = ancestor_chain(a)
        if model.has_linear and (KIND_CKPT, a) in ssd:
            ssd_trim_key((KIND_CKPT, a), ts_ns, count_as_proactive=count_as_proactive)
            ssd_evict_count += 1
        if model.has_swa and cfg.swa_materialization != "bounded_replay_approx":
            for u in chain[max(0, len(chain) - swa_w):]:
                rc = ssd_swa_refcnt.get(u, 0) - 1
                if rc <= 0:
                    ssd_swa_refcnt.pop(u, None)
                    if (KIND_SWA, u) in ssd:
                        ssd_trim_key((KIND_SWA, u), ts_ns, count_as_proactive=count_as_proactive)
                        ssd_evict_count += 1
                else:
                    ssd_swa_refcnt[u] = rc
        for u in reversed(chain):
            rc = ssd_anchor_refcnt.get(u, 0) - 1
            if rc <= 0:
                ssd_anchor_refcnt.pop(u, None)
                if (KIND_FULL, u) in ssd:
                    ssd_trim_key((KIND_FULL, u), ts_ns, count_as_proactive=count_as_proactive)
                    ssd_evict_count += 1
            else:
                ssd_anchor_refcnt[u] = rc
        return True

    def _ssd_evict_one_legacy(ts_ns: int, protected: set[ObjKey] | None = None) -> bool:
        nonlocal ssd_used, ssd_evict_count, ssd_wasted_bytes
        if not ssd:
            return False
        prot = (protected | req_pinned) if protected is not None else req_pinned
        v_key = pick_victim_from_od(
            ssd,
            pinned=prot,
            use_marconi=(cfg.eviction_policy == "marconi_utility"),
        )
        if v_key is None:
            return False
        v_sz = ssd.pop(v_key)
        ssd_used -= v_sz
        ssd_evict_count += 1
        if v_key not in ssd_ever_read:
            ssd_wasted_bytes += ssd_write_size_at_insert.pop(v_key, v_sz)
        else:
            ssd_write_size_at_insert.pop(v_key, None)
            ssd_ever_read.discard(v_key)
        if alloc is not None:
            info = alloc.free(v_key)
            if info is not None and cfg.trim_on_eviction:
                lba, sc, sid = info
                ssd_events.append((ts_ns, "TRIM", sid, lba, sc))
        return True

    def _ssd_evict_one_anchor(ts_ns: int, protected_nodes: set[int] | None = None) -> bool:
        """Evict the LRU SSD anchor that does not drop any node in `protected_nodes | req_pinned_nodes`."""
        prot = (protected_nodes | req_pinned_nodes) if protected_nodes is not None else req_pinned_nodes
        for a in ssd_anchors:
            if a in prot:
                continue
            if prot:
                # Ensure retiring `a` will NOT drop any protected/pinned ancestor whose refcount is 1!
                blocks_prot = False
                u = a
                while u > 0:
                    if u in prot and ssd_anchor_refcnt.get(u, 0) <= 1:
                        blocks_prot = True
                        break
                    u = node_parent[u]
                if blocks_prot:
                    continue
            return ssd_retire_anchor(a, ts_ns, count_as_proactive=False)
        return False

    def ssd_write_key(
        key: ObjKey,
        ts_ns: int,
        force_rewrite: bool = False,
        protected_nodes: set[int] | None = None,
        protected_keys: set[ObjKey] | None = None,
    ) -> bool:
        nonlocal ssd_used, ssd_w_total, ssd_w_full, ssd_w_swa, ssd_w_ckpt
        nonlocal ssd_clean_rewrites
        kind, nid = key
        sz = obj_size(kind)
        if sz <= 0 or ssd_cap <= 0 or sz > ssd_cap:
            return False
        already = key in ssd
        if already:
            if cfg.avoid_clean_rewrite and not force_rewrite:
                ssd.move_to_end(key)
                return True
            ssd_clean_rewrites += sz
            ssd.move_to_end(key)
            if alloc is not None:
                sid = compute_stream_id(key)
                res = alloc.try_alloc(key, sz, sid)
                if res is not None:
                    lba, sc = res
                    ssd_events.append((ts_ns, "WRITE", sid, lba, sc))
            ssd_w_total += sz
            if kind == KIND_FULL:
                ssd_w_full += sz
            elif kind == KIND_SWA:
                ssd_w_swa += sz
            else:
                ssd_w_ckpt += sz
            return True

        # Make room on SSD (both byte capacity AND overlap-free contiguous LBA extent if emitting trace!)
        sid = compute_stream_id(key) if alloc is not None else 0
        alloc_res: tuple[int, int] | None = None
        while True:
            need_bytes = (ssd_used + sz > ssd_cap)
            if not need_bytes:
                if alloc is None:
                    break
                alloc_res = alloc.try_alloc(key, sz, sid)
                if alloc_res is not None:
                    break
            # Evict one unit from SSD
            if use_joint_v2:
                evicted = _ssd_evict_one_anchor(ts_ns, protected_nodes=protected_nodes)
            else:
                evicted = _ssd_evict_one_legacy(ts_ns, protected=protected_keys)
            if not evicted:
                return False

        ssd[key] = sz
        ssd_used += sz
        ssd_write_size_at_insert[key] = sz

        ssd_w_total += sz
        if kind == KIND_FULL:
            ssd_w_full += sz
        elif kind == KIND_SWA:
            ssd_w_swa += sz
        else:
            ssd_w_ckpt += sz

        if alloc is not None and alloc_res is not None:
            lba, sc = alloc_res
            ssd_events.append((ts_ns, "WRITE", sid, lba, sc))
        return True

    def ssd_read_key(key: ObjKey, ts_ns: int) -> None:
        nonlocal ssd_r_total, ssd_r_full, ssd_r_swa, ssd_r_ckpt, req_ssd_read_bytes
        if key not in ssd:
            return
        ssd.move_to_end(key)
        ssd_ever_read.add(key)
        kind, _ = key
        sz = ssd[key]
        ssd_r_total += sz
        req_ssd_read_bytes += sz
        if kind == KIND_FULL:
            ssd_r_full += sz
        elif kind == KIND_SWA:
            ssd_r_swa += sz
        else:
            ssd_r_ckpt += sz
        if alloc is not None:
            info = alloc.get(key)
            if info is not None:
                lba, sc, sid = info
                ssd_events.append((ts_ns, "READ", sid, lba, sc))

    # -------------------------------------------------------------------------
    # Layer 4 (Mosaic v2): Marginal-Benefit-per-Write-Cost Atomic Recovery-Set
    # -------------------------------------------------------------------------
    def try_atomic_persist_recovery_set(
        b: int,
        ts_ns: int,
        extra_available: ObjKey | None = None,
    ) -> bool:
        """Evaluate Marginal Utility / Incremental Write Cost for Recovery Set S(b).

        Explicitly models:
          1. AND complementarity: requires Full KV prefix closure [root..b] + EFS(b).
          2. OR substitutability: marginal compute benefit measured ONLY past the
             deepest already-SSD-persisted ancestor anchor `a_ssd`!
          3. Prefix sharing: ancestors & overlapping SWA blocks already on SSD cost
             0 incremental write bytes!
          4. Physical data legality: only persists blocks currently in HBM/DRAM/SSD
             (or `extra_available` currently being evicted from DRAM).
        """
        if b <= 0 or b in ssd_anchors or ssd_cap <= 0:
            return b in ssd_anchors
        rh = node_root_hash[b]
        chain = ancestor_chain(b)
        if not chain:
            return False

        # Deepest already-SSD-persisted ancestor anchor (OR substitutability!)
        d_anc = 0
        anc_ssd_nid: int | None = None
        for u in reversed(chain[:-1]):
            if u in ssd_anchors:
                d_anc = node_depth[u]
                anc_ssd_nid = u
                break

        # Collect missing Full KV blocks along prefix closure [root..b]
        missing_full: list[int] = []
        for u in chain:
            kf = (KIND_FULL, u)
            if kf not in ssd:
                if (kf in hbm) or (kf in dram) or (kf == extra_available):
                    missing_full.append(u)
                else:
                    # Ancestor Full KV already evicted from RAM -> cannot legally persist!
                    root_dirty_anchors[rh].discard(b)
                    return False

        # Collect missing EFS objects at boundary b
        missing_efs: list[ObjKey] = []
        if model.has_linear:
            kc = (KIND_CKPT, b)
            if kc not in ssd:
                if (kc in hbm) or (kc in dram) or (kc == extra_available):
                    missing_efs.append(kc)
                else:
                    root_dirty_anchors[rh].discard(b)
                    return False
        if model.has_swa and cfg.swa_materialization != "bounded_replay_approx":
            for u in chain[max(0, len(chain) - swa_w):]:
                ks = (KIND_SWA, u)
                if ks not in ssd:
                    if (ks in hbm) or (ks in dram) or (ks == extra_available):
                        missing_efs.append(ks)
                    else:
                        root_dirty_anchors[rh].discard(b)
                        return False

        delta_w_bytes = len(missing_full) * full_blk_b + sum(obj_size(k[0]) for k in missing_efs)
        if delta_w_bytes > ssd_cap:
            return False

        if delta_w_bytes > 0:
            delta_blks = node_depth[b] - d_anc
            if delta_blks <= 0:
                return False
            # Anchor-subsumption suppression (Iter2): if a strictly deeper live dirty anchor
            # already covers non-branching `b` under the same root, skip redundant write of `b`!
            if cfg.joint_adaptive_hazard and node_child_cnt[b] <= 1:
                # Prune dead anchors no longer in RAM to keep root_dirty_anchors O(1)
                cands_rh = root_dirty_anchors.get(rh)
                if cands_rh and len(cands_rh) > 16:
                    dead = [x for x in cands_rh if (model.has_linear and (KIND_CKPT, x) not in hbm and (KIND_CKPT, x) not in dram) or (not model.has_linear and model.has_swa and (KIND_SWA, x) not in hbm and (KIND_SWA, x) not in dram)]
                    for dx in dead:
                        cands_rh.discard(dx)
                for b_other in list(cands_rh or ()):
                    if b_other != b and node_depth[b_other] > node_depth[b]:
                        u_chk = b_other
                        steps_chk = node_depth[b_other] - node_depth[b]
                        while steps_chk > 0 and u_chk > 0:
                            u_chk = node_parent[u_chk]
                            steps_chk -= 1
                        if u_chk == b:
                            root_dirty_anchors[rh].discard(b)
                            return False

            marginal_gflops = model.prefill_flops_estimate(
                delta_blks * model.block_tokens,
                d_anc * model.block_tokens,
            ) / 1e9
            r_idle = max(0.0, current_ts_s - root_last_ts.get(rh, current_ts_s))
            n_idle = max(0.0, current_ts_s - node_last_ts[b])
            bypass_gap = max(0.0, n_idle - r_idle)
            acc = node_access[b]
            deg = node_child_cnt[b]

            if cfg.joint_adaptive_hazard:
                # Self-calibrating per-root hazard time constant from causal EWMA IAT!
                iat_s = root_ewma_iat.get(rh, 15.0)
                tau_idle_eff = min(cfg.joint_tau_idle_s, max(45.0, 4.0 * iat_s))
                tau_bypass_eff = min(cfg.joint_tau_bypass_s, max(15.0, 2.5 * iat_s))
                p_bypass = math.exp(-bypass_gap / tau_bypass_eff)
                w_trunk = min(0.85, 0.25 * max(0, deg - 1) + 0.08 * max(0, acc - 2))
                p_idle = w_trunk + (1.0 - w_trunk) * math.exp(-r_idle / tau_idle_eff)
                # Empirical Bayes 1-touch discount: never-reused leaves (acc==1, deg==0) have lower
                # conditional SSD-hit prior compared to confirmed reused/branching prefixes!
                if acc <= 1 and deg == 0:
                    reuse_mult = 0.30
                else:
                    reuse_mult = math.log2(1.0 + acc) * (1.0 + 0.6 * (1.0 if deg >= 2 else 0.0))
            else:
                p_bypass = math.exp(-bypass_gap / max(1.0, cfg.joint_tau_bypass_s))
                w_trunk = min(0.85, 0.20 * max(0, deg - 1) + 0.06 * max(0, acc - 2))
                p_idle = w_trunk + (1.0 - w_trunk) * math.exp(-r_idle / max(1.0, cfg.joint_tau_idle_s))
                reuse_mult = math.log2(1.0 + max(1, acc)) * (1.0 + 0.5 * (1.0 if deg >= 2 else 0.0))

            delta_w_mib = delta_w_bytes / (1024.0 ** 2)
            utility = (p_bypass * p_idle * reuse_mult * marginal_gflops) / max(1e-6, delta_w_mib)
            if utility < cfg.joint_utility_lambda:
                return False

        # Atomic Commit: pre-increment refcounts for `chain` (and SWA window) BEFORE
        # writing so that evicting any sibling branch anchor sharing ancestors on `chain`
        # NEVER evicts those shared ancestors mid-commit!
        chain_set = set(chain)
        for u in chain:
            ssd_anchor_refcnt[u] = ssd_anchor_refcnt.get(u, 0) + 1
        swa_tail = chain[max(0, len(chain) - swa_w):] if (model.has_swa and cfg.swa_materialization != "bounded_replay_approx") else []
        for u in swa_tail:
            ssd_swa_refcnt[u] = ssd_swa_refcnt.get(u, 0) + 1

        written_keys: list[ObjKey] = []
        ok = True
        for u in missing_full:
            kf = (KIND_FULL, u)
            if ssd_write_key(kf, ts_ns, protected_nodes=chain_set):
                written_keys.append(kf)
            else:
                ok = False
                break
        if ok:
            for ek in missing_efs:
                if ssd_write_key(ek, ts_ns, protected_nodes=chain_set):
                    written_keys.append(ek)
                else:
                    ok = False
                    break

        if not ok:
            # Roll back partial atomic commit and undo pre-incremented refcounts cleanly!
            for wk in reversed(written_keys):
                ssd_trim_key(wk, ts_ns, count_as_proactive=False)
            for u in swa_tail:
                rc = ssd_swa_refcnt.get(u, 0) - 1
                if rc <= 0:
                    ssd_swa_refcnt.pop(u, None)
                    if (KIND_SWA, u) in ssd:
                        ssd_trim_key((KIND_SWA, u), ts_ns, count_as_proactive=False)
                else:
                    ssd_swa_refcnt[u] = rc
            for u in reversed(chain):
                rc = ssd_anchor_refcnt.get(u, 0) - 1
                if rc <= 0:
                    ssd_anchor_refcnt.pop(u, None)
                    if (KIND_FULL, u) in ssd:
                        ssd_trim_key((KIND_FULL, u), ts_ns, count_as_proactive=False)
                else:
                    ssd_anchor_refcnt[u] = rc
            return False

        # Register anchor (refcounts already incremented above!)
        ssd_anchors[b] = 1
        ssd_anchors.move_to_end(b)
        for wk in written_keys:
            dram_dirty.discard(wk)
        root_dirty_anchors[rh].discard(b)

        # Proactive linear-chain anchor superseding (preserves prefix closure & no-orphan!)
        if cfg.proactive_trim and anc_ssd_nid is not None and anc_ssd_nid not in req_pinned_nodes and node_child_cnt[anc_ssd_nid] <= 1:
            ssd_retire_anchor(anc_ssd_nid, ts_ns, count_as_proactive=True)

        return True

    # -------------------------------------------------------------------------
    # Legacy / External Baseline Layer 4 Admission Function
    # -------------------------------------------------------------------------
    def should_admit_to_ssd_on_evict(key: ObjKey) -> bool:
        kind, nid = key
        pol = cfg.ssd_admission
        if pol == "all":
            return True
        if pol == "gandalf_filter_linear":
            return kind != KIND_CKPT
        if pol == "histate_offload":
            if kind == KIND_CKPT:
                return True
            return node_access[nid] >= 2
        if pol == "saria_2hit":
            return node_access[nid] >= cfg.full_kv_min_hits_for_ssd
        if pol == "marconi_flops":
            if kind == KIND_CKPT:
                return node_depth[nid] >= 16 or node_access[nid] >= 2
            return node_access[nid] >= 2
        if pol == "oracle_ssd_read":
            if kind == KIND_CKPT:
                return last_ckpt_use.get(nid, -1) > current_req_idx
            if kind == KIND_SWA:
                return last_swa_use.get(nid, -1) > current_req_idx
            return last_full_use.get(nid, -1) > current_req_idx
        if pol == "mosaic_recovery_set":
            if kind == KIND_FULL:
                return node_access[nid] >= cfg.full_kv_min_hits_for_ssd or node_child_cnt[nid] >= 2
            if kind == KIND_CKPT:
                if node_child_cnt[nid] >= 2:
                    return True
                aff = node_affinity[nid]
                last_ssd_d = aff_ssd_anchor_depth.get(aff, -10**9)
                depth = node_depth[nid]
                return node_access[nid] >= 2 or (
                    depth >= cfg.anchor_min_stride_blocks
                    and (depth - last_ssd_d) >= cfg.anchor_min_stride_blocks
                )
            if kind == KIND_SWA:
                return node_access[nid] >= cfg.full_kv_min_hits_for_ssd or node_child_cnt[nid] >= 2
        if pol == "mosaic_liveness":
            rh = node_root_hash[nid]
            r_idle = current_ts_s - root_last_ts.get(rh, current_ts_s)
            n_idle = current_ts_s - node_last_ts[nid]
            acc = node_access[nid]
            is_branch = node_child_cnt[nid] >= 2
            is_trunk = acc >= cfg.liveness_trunk_min_hits
            is_bypassed = (r_idle < cfg.liveness_bypass_gap_s) and (n_idle > cfg.liveness_bypass_gap_s) and (not is_trunk)
            if is_bypassed:
                return False
            is_cold_finished = (r_idle > cfg.liveness_session_idle_s) and (not is_trunk) and (not is_branch)
            if is_cold_finished:
                return False
            if kind == KIND_FULL:
                return acc >= cfg.full_kv_min_hits_for_ssd or is_branch
            if kind == KIND_CKPT:
                aff = node_affinity[nid]
                last_ssd_d = aff_ssd_anchor_depth.get(aff, -10**9)
                depth = node_depth[nid]
                if is_branch and acc >= 2:
                    return True
                if (acc >= cfg.full_kv_min_hits_for_ssd or is_trunk) and (depth - last_ssd_d) >= cfg.anchor_min_stride_blocks:
                    return True
                if last_ssd_d < 0 and depth >= cfg.anchor_min_stride_blocks and (acc >= 2 or r_idle <= cfg.liveness_session_idle_s):
                    return True
                return False
            if kind == KIND_SWA:
                return (acc >= cfg.full_kv_min_hits_for_ssd or is_branch) and (not is_bypassed) and (not is_cold_finished)
        return True

    # -------------------------------------------------------------------------
    # DRAM & HBM Tier Primitives (Pinned-Safe + Dynamic Two-Pool Partitioning)
    # -------------------------------------------------------------------------
    def _dram_pop_key(k: ObjKey) -> int:
        nonlocal dram_used, dram_full_used, dram_efs_used
        sz = dram.pop(k)
        dram_used -= sz
        if k[0] == KIND_FULL:
            dram_full_used -= sz
        else:
            dram_efs_used -= sz
        return sz

    def _on_dram_dirty_evict(v_key: ObjKey, ts_ns: int) -> None:
        v_kind, v_nid = v_key
        if use_joint_v2:
            rh = node_root_hash[v_nid]
            if v_kind == KIND_CKPT:
                if not try_atomic_persist_recovery_set(v_nid, ts_ns, extra_available=v_key):
                    root_dirty_anchors[rh].discard(v_nid)
            elif v_kind == KIND_SWA:
                # Check any dirty anchor under this root whose trailing W-block window uses v_nid
                cands = sorted(root_dirty_anchors.get(rh, ()), key=lambda x: node_depth[x], reverse=True)
                for b in cands:
                    if node_depth[v_nid] <= node_depth[b] and (node_depth[b] - node_depth[v_nid]) < swa_w:
                        ch = ancestor_chain(b)
                        if v_nid in ch[max(0, len(ch) - swa_w):]:
                            if not try_atomic_persist_recovery_set(b, ts_ns, extra_available=v_key):
                                root_dirty_anchors[rh].discard(b)
                            break
            else:
                # Dirty Full KV evicted: NEVER write orphan Full KV alone!
                # Only persist if it is part of a qualifying live dirty Recovery Set!
                if v_nid in root_dirty_anchors.get(rh, ()):
                    if not try_atomic_persist_recovery_set(v_nid, ts_ns, extra_available=v_key):
                        root_dirty_anchors[rh].discard(v_nid)
                elif not model.has_linear and not model.has_swa:
                    # Pure Full model: every reused/leaf node can be a self-contained anchor
                    try_atomic_persist_recovery_set(v_nid, ts_ns, extra_available=v_key)
                elif node_child_cnt[v_nid] > 0:
                    cands = root_dirty_anchors.get(rh)
                    if cands:
                        # Prune dead anchors whose EFS already left RAM (keeps set O(1)!)
                        if len(cands) > 12:
                            dead = [x for x in cands if (model.has_linear and (KIND_CKPT, x) not in hbm and (KIND_CKPT, x) not in dram) or (not model.has_linear and model.has_swa and (KIND_SWA, x) not in hbm and (KIND_SWA, x) not in dram)]
                            for dx in dead:
                                cands.discard(dx)
                        # Check up to 4 deepest live dirty anchors under this root that depend on v_nid
                        v_d = node_depth[v_nid]
                        deep_cands = [x for x in cands if node_depth[x] > v_d]
                        if len(deep_cands) > 4:
                            deep_cands.sort(key=lambda x: node_depth[x], reverse=True)
                            deep_cands = deep_cands[:4]
                        for b in deep_cands:
                            u = b
                            steps = node_depth[b] - v_d
                            while steps > 0 and u > 0:
                                u = node_parent[u]
                                steps -= 1
                            if u == v_nid:
                                if not try_atomic_persist_recovery_set(b, ts_ns, extra_available=v_key):
                                    cands.discard(b)
                                break
            return

        # Non-joint-v2 path
        if should_admit_to_ssd_on_evict(v_key):
            ssd_write_key(v_key, ts_ns)
            if v_kind == KIND_CKPT:
                v_aff = node_affinity[v_nid]
                old_ssd_anc = aff_ssd_anchor_node.get(v_aff)
                if (
                    cfg.proactive_trim
                    and old_ssd_anc is not None
                    and old_ssd_anc != v_nid
                    and node_child_cnt[old_ssd_anc] <= 2
                    and node_depth[v_nid] > node_depth[old_ssd_anc]
                ):
                    ssd_trim_key((KIND_CKPT, old_ssd_anc), ts_ns, count_as_proactive=True)
                aff_ssd_anchor_depth[v_aff] = node_depth[v_nid]
                aff_ssd_anchor_node[v_aff] = v_nid

    def dram_insert(key: ObjKey, ts_ns: int, is_dirty: bool) -> None:
        nonlocal dram_used, dram_full_used, dram_efs_used
        kind, _ = key
        sz = obj_size(kind)
        if sz <= 0:
            return
        if key in dram:
            dram.move_to_end(key)
            dram_superseded.discard(key)
            if is_dirty and key not in ssd:
                dram_dirty.add(key)
            return
        if dram_cap <= 0:
            if is_dirty and cfg.dram_write_mode == "write_back":
                _on_dram_dirty_evict(key, ts_ns)
            return

        use_marconi = (cfg.eviction_policy == "marconi_utility")
        while dram_used + sz > dram_cap and dram:
            target_group: str | None = None
            if use_dyn_dram:
                efs_target = dram_efs_share * dram_cap
                full_target = (1.0 - dram_efs_share) * dram_cap
                if dram_efs_used > efs_target:
                    target_group = "efs"
                elif dram_full_used > full_target:
                    target_group = "full"
            v_key = pick_victim_from_od(
                dram,
                pinned=req_pinned,
                kind_group=target_group,
                clean_first=cfg.dram_clean_first,
                use_marconi=use_marconi,
            )
            if v_key is None and target_group is not None:
                v_key = pick_victim_from_od(
                    dram,
                    pinned=req_pinned,
                    kind_group=None,
                    clean_first=cfg.dram_clean_first,
                    use_marconi=use_marconi,
                )
            if v_key is None:
                # All DRAM entries are pinned by the current request -> do not corrupt!
                break

            _dram_pop_key(v_key)
            was_superseded = v_key in dram_superseded
            dram_superseded.discard(v_key)
            was_dirty = (v_key in dram_dirty) and (not was_superseded)
            dram_dirty.discard(v_key)
            if use_dyn_dram:
                if v_key[0] == KIND_FULL:
                    _record_ghost(ghost_full_evicted, v_key)
                elif was_dirty:
                    _record_ghost(ghost_efs_evicted, v_key)

            if was_dirty and cfg.dram_write_mode == "write_back":
                _on_dram_dirty_evict(v_key, ts_ns)

        if dram_used + sz <= dram_cap:
            dram[key] = sz
            dram_used += sz
            if kind == KIND_FULL:
                dram_full_used += sz
            else:
                dram_efs_used += sz
            if is_dirty and key not in ssd:
                dram_dirty.add(key)

    def hbm_insert(key: ObjKey, ts_ns: int, is_new: bool) -> None:
        nonlocal hbm_used
        kind, _ = key
        sz = obj_size(kind)
        if sz <= 0:
            return
        if key in hbm:
            hbm.move_to_end(key)
            return
        use_marconi = (cfg.eviction_policy == "marconi_utility")
        while hbm_used + sz > hbm_cap and hbm:
            v_key = pick_victim_from_od(hbm, pinned=req_pinned, use_marconi=use_marconi)
            if v_key is None:
                # HBM filled entirely with current request's pinned objects -> spill cleanly to DRAM
                break
            v_sz = hbm.pop(v_key)
            hbm_used -= v_sz
            if v_key in ram_only_safety_keys:
                # Keep RAM-only safety anchors in normal DRAM LRU (protects active rollbacks!)
                # with is_dirty=False so they drop at 0 SSD write cost when naturally aged out.
                dram_insert(v_key, ts_ns, is_dirty=False)
            else:
                dram_insert(v_key, ts_ns, is_dirty=(v_key not in ssd))
        if hbm_used + sz <= hbm_cap:
            hbm[key] = sz
            hbm_used += sz
        else:
            dram_insert(key, ts_ns, is_dirty=(is_new and key not in ssd))

    def touch_for_recovery(key: ObjKey, ts_ns: int) -> None:
        nonlocal req_dram_load_bytes, dram_efs_share
        if key in hbm:
            hbm.move_to_end(key)
            return
        if key in dram:
            dram.move_to_end(key)
            if key in dram_superseded:
                # Rollback or subagent fork hit a lazily-superseded / safety EFS in DRAM -> revive!
                dram_superseded.discard(key)
                ram_only_safety_keys.discard(key)
                if key not in ssd:
                    dram_dirty.add(key)
                    if use_joint_v2 and key[0] == KIND_CKPT:
                        root_dirty_anchors[node_root_hash[key[1]]].add(key[1])
            req_dram_load_bytes += dram[key]
            hbm_insert(key, ts_ns, is_new=False)
            return
        if key in ssd:
            # Check ARC ghost signal for dynamic DRAM partitioning!
            if use_dyn_dram:
                if key[0] == KIND_FULL and key in ghost_full_evicted:
                    ghost_full_evicted.pop(key, None)
                    dram_efs_share = max(0.15, dram_efs_share - 0.015)
                elif key[0] != KIND_FULL and key in ghost_efs_evicted:
                    ghost_efs_evicted.pop(key, None)
                    dram_efs_share = min(0.85, dram_efs_share + 0.025)
            ssd_read_key(key, ts_ns)
            req_dram_load_bytes += ssd[key]
            dram_insert(key, ts_ns, is_dirty=False)
            hbm_insert(key, ts_ns, is_new=False)

    def audit_ssd_invariants() -> tuple[int, int]:
        """Exact runtime audit of (ssd_prefix_closure_violations, ssd_orphan_full_nodes)."""
        full_nids = {nid for (k, nid) in ssd if k == KIND_FULL}
        if not full_nids:
            return 0, 0
        # 1. Prefix closure check
        closure_viol = 0
        for u in full_nids:
            p = node_parent[u]
            if p > 0 and p not in full_nids:
                closure_viol += 1
        # 2. Exact No-Orphan check (for hybrid models)
        if not model.has_linear and not model.has_swa:
            return closure_viol, 0
        anchored: set[int] = set()
        for u in full_nids:
            has_efs = True
            if model.has_linear and (KIND_CKPT, u) not in ssd:
                has_efs = False
            if has_efs and model.has_swa and cfg.swa_materialization != "bounded_replay_approx":
                # Check trailing W ancestors are on SSD with SWA
                cur_u = u
                for _ in range(swa_w):
                    if cur_u <= 0:
                        break
                    if (KIND_SWA, cur_u) not in ssd:
                        has_efs = False
                        break
                    cur_u = node_parent[cur_u]
            if has_efs:
                # Propagate anchor coverage upward through SSD-resident Full KV ancestors
                cur_u = u
                while cur_u > 0 and cur_u in full_nids and cur_u not in anchored:
                    anchored.add(cur_u)
                    cur_u = node_parent[cur_u]
        orphan_cnt = len(full_nids) - len(anchored)
        return closure_viol, orphan_cnt

    # -------------------------------------------------------------------------
    # Main Request Replay Loop
    # -------------------------------------------------------------------------
    histate_stride = max(1, int(round(cfg.histate_stride_blocks * (256.0 / model.block_tokens))))

    for r in reqs:
        current_req_idx = r.index
        ts_ns = r.timestamp_ns
        ts_s = r.timestamp_s
        current_ts_s = ts_s
        h_ids = r.hash_ids
        n_blk = len(h_ids)
        aff = r.affinity_id
        root_h = h_ids[0] if n_blk > 0 else 0
        prev_r_ts = root_last_ts.get(root_h)
        if prev_r_ts is not None and ts_s > prev_r_ts:
            dt_r = min(180.0, max(1.0, ts_s - prev_r_ts))
            old_iat = root_ewma_iat.get(root_h)
            root_ewma_iat[root_h] = dt_r if old_iat is None else (0.7 * old_iat + 0.3 * dt_r)
        root_last_ts[root_h] = ts_s
        if n_blk > root_max_depth[root_h]:
            root_max_depth[root_h] = n_blk
        total_served_tokens += n_blk * model.block_tokens
        total_no_cache_flops += model.prefill_flops_estimate(n_blk * model.block_tokens, 0)

        # 1. Walk global prefix tree to determine ideal LCP & resident Full KV LCP
        cur = 0
        ideal_lcp = 0
        matched_path: list[int] = []
        while ideal_lcp < n_blk:
            nxt = children.get((cur, h_ids[ideal_lcp]))
            if nxt is None:
                break
            cur = nxt
            matched_path.append(cur)
            ideal_lcp += 1

        # Update causal rollback offset histograms (100% black-box, zero affinity_id!)
        if ideal_lcp > 0:
            obs_k = node_tail_offset.get(cur, K_MAX + 1)
            root_rb_hist[root_h][obs_k] += 1
            global_rb_hist[obs_k] += 1
            if cur in node_was_penult and cur not in node_was_end:
                root_backstep1[root_h] += 1
                global_backstep1 += 1
            elif cur in node_was_end:
                root_exact_tail[root_h] += 1
                global_exact_tail += 1

        # Longest contiguous resident Full KV prefix
        lcp_full = 0
        for nid in matched_path:
            if is_resident((KIND_FULL, nid)):
                lcp_full += 1
            else:
                # Dynamic DRAM ghost feedback if missed Full KV was recently evicted from DRAM
                if use_dyn_dram and (KIND_FULL, nid) in ghost_full_evicted:
                    ghost_full_evicted.pop((KIND_FULL, nid), None)
                    dram_efs_share = max(0.15, dram_efs_share - 0.015)
                break

        # 2. Compute exact heterogeneous recovery point `eff_hit`
        eff_hit = lcp_full
        approx_swa_replay_blocks = 0

        if lcp_full > 0:
            if model.has_linear and not model.has_swa:
                eff_hit = 0
                for idx_a in range(lcp_full - 1, -1, -1):
                    kc = (KIND_CKPT, matched_path[idx_a])
                    if is_resident(kc):
                        eff_hit = idx_a + 1
                        break
                    elif use_dyn_dram and kc in ghost_efs_evicted:
                        ghost_efs_evicted.pop(kc, None)
                        dram_efs_share = min(0.85, dram_efs_share + 0.025)
            elif model.has_swa and not model.has_linear:
                if cfg.swa_materialization == "bounded_replay_approx":
                    eff_hit = lcp_full
                    approx_swa_replay_blocks = min(swa_w, lcp_full)
                else:
                    eff_hit = 0
                    for k in range(lcp_full, 0, -1):
                        lo = max(0, k - swa_w)
                        if all(is_resident((KIND_SWA, matched_path[j])) for j in range(lo, k)):
                            eff_hit = k
                            break
                        elif use_dyn_dram and k == lcp_full:
                            for j in range(lo, k):
                                ks = (KIND_SWA, matched_path[j])
                                if ks in ghost_efs_evicted:
                                    ghost_efs_evicted.pop(ks, None)
                                    dram_efs_share = min(0.85, dram_efs_share + 0.020)
            elif model.has_linear and model.has_swa:
                eff_hit = 0
                for k in range(lcp_full, 0, -1):
                    if not is_resident((KIND_CKPT, matched_path[k - 1])):
                        continue
                    if cfg.swa_materialization == "bounded_replay_approx":
                        eff_hit = k
                        approx_swa_replay_blocks = min(swa_w, k)
                        break
                    lo = max(0, k - swa_w)
                    if all(is_resident((KIND_SWA, matched_path[j])) for j in range(lo, k)):
                        eff_hit = k
                        break

        ideal_lcp_total += ideal_lcp
        full_lcp_total += lcp_full
        eff_hit_total += eff_hit
        orphan_full_total += max(0, lcp_full - eff_hit)

        # Prefill compute
        recompute_blocks = n_blk - eff_hit
        total_new_tokens += (n_blk - ideal_lcp) * model.block_tokens
        total_recompute_tokens += (recompute_blocks + approx_swa_replay_blocks) * model.block_tokens
        step_flops = model.prefill_flops_estimate(
            recompute_blocks * model.block_tokens,
            eff_hit * model.block_tokens,
        )
        ideal_flops = model.prefill_flops_estimate(
            (n_blk - ideal_lcp) * model.block_tokens,
            ideal_lcp * model.block_tokens,
        )
        if approx_swa_replay_blocks > 0:
            step_flops += model.prefill_flops_estimate(
                approx_swa_replay_blocks * model.block_tokens,
                max(0, eff_hit - approx_swa_replay_blocks) * model.block_tokens,
            )
        actual_prefill_flops += step_flops
        replay_overhead_flops += max(0.0, step_flops - ideal_flops)

        # 3. Request-Scoped Pinning & Recovery-Set Loading [0..eff_hit) (Audit A3 fix!)
        req_pinned.clear()
        req_pinned_nodes.clear()
        req_dram_load_bytes = 0
        req_ssd_read_bytes = 0

        if eff_hit > 0:
            for idx_j in range(eff_hit):
                nid = matched_path[idx_j]
                req_pinned.add((KIND_FULL, nid))
                req_pinned_nodes.add(nid)
            if model.has_linear:
                req_pinned.add((KIND_CKPT, matched_path[eff_hit - 1]))
            if model.has_swa and cfg.swa_materialization != "bounded_replay_approx":
                for idx_j in range(max(0, eff_hit - swa_w), eff_hit):
                    req_pinned.add((KIND_SWA, matched_path[idx_j]))

            for idx_j in range(eff_hit):
                nid = matched_path[idx_j]
                node_access[nid] += 1
                node_last_ts[nid] = ts_s
                touch_for_recovery((KIND_FULL, nid), ts_ns)
            if model.has_linear:
                touch_for_recovery((KIND_CKPT, matched_path[eff_hit - 1]), ts_ns)
            if model.has_swa and cfg.swa_materialization != "bounded_replay_approx":
                for idx_j in range(max(0, eff_hit - swa_w), eff_hit):
                    touch_for_recovery((KIND_SWA, matched_path[idx_j]), ts_ns)

            # Update SSD anchor LRU if we recovered from an SSD-backed anchor
            if use_joint_v2 and matched_path[eff_hit - 1] in ssd_anchors:
                ssd_anchors.move_to_end(matched_path[eff_hit - 1])

            # Verify ZERO mid-load eviction of recovery set!
            for pk in req_pinned:
                if not is_resident(pk):
                    mid_load_evictions += 1

        # Compute End-to-End Request TTFT (ms): pipelined I/O + GPU prefill compute
        t_compute_ms = (step_flops / (cfg.gpu_effective_tflops * 1e12)) * 1e3
        t_dram_ms = (req_dram_load_bytes / (cfg.pcie_dram_to_hbm_gbps * 1e9)) * 1e3
        t_ssd_ms = (
            cfg.nvme_base_latency_ms + (req_ssd_read_bytes / (cfg.nvme_ssd_read_gbps * 1e9)) * 1e3
            if req_ssd_read_bytes > 0
            else 0.0
        )
        ttft_list_ms.append(max(t_dram_ms, t_ssd_ms) + t_compute_ms)

        # 4. Insert/extend remaining suffix nodes in global prefix tree & build full path
        full_path = list(matched_path)
        for pos in range(ideal_lcp, n_blk):
            nid = len(node_parent)
            children[(cur, h_ids[pos])] = nid
            node_child_cnt[cur] += 1
            node_parent.append(cur)
            node_depth.append(pos + 1)
            node_access.append(1)
            node_child_cnt.append(0)
            node_affinity.append(aff)
            node_root_hash.append(root_h)
            node_first_ts.append(ts_s)
            node_last_ts.append(ts_s)
            cur = nid
            full_path.append(nid)
        for idx_j in range(eff_hit, ideal_lcp):
            node_access[matched_path[idx_j]] += 1
            node_last_ts[matched_path[idx_j]] = ts_s

        # 5. Materialize newly computed Full KV blocks [eff_hit .. n_blk)
        for idx_j in range(eff_hit, n_blk):
            nid = full_path[idx_j]
            k_full = (KIND_FULL, nid)
            if not is_resident(k_full):
                hbm_insert(k_full, ts_ns, is_new=True)
                if cfg.dram_write_mode == "write_through":
                    if use_joint_v2:
                        pass  # Pure-full write-through falls back below if needed
                    elif should_admit_to_ssd_on_evict(k_full):
                        ssd_write_key(k_full, ts_ns)

        # Compute optimal stable rollback offset k* (Layer 1 Deepened)
        rb1 = root_backstep1[root_h]
        ret = root_exact_tail[root_h]
        use_penult = (rb1 >= ret) if (rb1 + ret > 0) else (global_backstep1 >= global_exact_tail)

        opt_k = 0
        deep_rb_rate = 0.0
        if cfg.ckpt_placement == "stable_boundary":
            r_hist = root_rb_hist[root_h]
            tot_r = sum(r_hist)
            if tot_r >= 3:
                hist = r_hist
                tot_h = tot_r
            else:
                hist = global_rb_hist
                tot_h = sum(hist)
            max_legal_k = min(K_MAX, max(0, n_blk - 1 - eff_hit))
            if tot_h >= 2 and max_legal_k > 0:
                best_k = 0
                best_val = -1e18
                cum_p = 0.0
                cum_replay = 0.0
                for k_cand in range(max_legal_k + 1):
                    pk = hist[k_cand] / tot_h
                    cum_p += pk
                    # Expected replay penalty across j <= k_cand is sum_{j<=k} P(j)*(k - j)
                    if k_cand > 0:
                        cum_replay += (cum_p - pk)
                    gain = cum_p * max(0, (n_blk - k_cand) - eff_hit) - 0.5 * cum_replay
                    if gain > best_val + 1e-9:
                        best_val = gain
                        best_k = k_cand
                opt_k = best_k
                deep_rb_rate = sum(hist[opt_k + 1:]) / tot_h

        # 6. Materialize & Manage Recurrent Checkpoints (if model.has_linear)
        if model.has_linear and n_blk > 0:
            ckpt_indices: list[int] = []
            cp = cfg.ckpt_placement
            if cp == "every_1blk":
                ckpt_indices = list(range(eff_hit, n_blk))
            elif cp == "every_4blk":
                ckpt_indices = [j for j in range(eff_hit, n_blk) if (j + 1) % 4 == 0 or j == n_blk - 1]
            elif cp == "every_16blk":
                ckpt_indices = [j for j in range(eff_hit, n_blk) if (j + 1) % 16 == 0 or j == n_blk - 1]
            elif cp == "per_turn_tail":
                if n_blk - 1 >= eff_hit:
                    ckpt_indices = [n_blk - 1]
            elif cp == "histate_adaptive":
                # Faithful HiState: adaptive interval K_adapt + turn tail
                ckpt_indices = [
                    j for j in range(eff_hit, n_blk)
                    if (j + 1) % histate_stride == 0 or j == n_blk - 1
                ]
                # HiState trajectory sparsification: reclaim non-sparse intermediate checkpoints
                # in HBM/DRAM along consumed linear prefix (keep every 2*K_adapt)
                if eff_hit > 0 and n_blk > eff_hit:
                    consumed_nid = matched_path[eff_hit - 1]
                    if node_child_cnt[consumed_nid] <= 1 and (eff_hit % (2 * histate_stride) != 0):
                        old_k = (KIND_CKPT, consumed_nid)
                        if old_k in dram and old_k in dram_dirty and old_k not in ssd and old_k not in req_pinned:
                            _dram_pop_key(old_k)
                            dram_dirty.discard(old_k)
                            dram_absorbed_ckpts += 1
            elif cp == "sealed_adaptive":
                if use_penult and n_blk >= 2 and (n_blk - 2) >= eff_hit:
                    primary_j = n_blk - 2
                elif n_blk - 1 >= eff_hit:
                    primary_j = n_blk - 1
                else:
                    primary_j = -1
                if primary_j >= 0:
                    ckpt_indices = [primary_j]
                    if cfg.safety_anchor_stride > 0:
                        for j in range(eff_hit, n_blk - 1):
                            if (j + 1) % cfg.safety_anchor_stride == 0 and j != primary_j:
                                ckpt_indices.append(j)
            elif cp == "stable_boundary":
                # Deepened Layer 1: optimal rollback-aware stable boundary L - 1 - opt_k
                if n_blk - 1 >= eff_hit:
                    primary_j = max(eff_hit, n_blk - 1 - opt_k)
                    ckpt_indices = [primary_j]
                    # Adaptive sparse internal anchor ONLY when deep rollbacks occur or stride > 0
                    if cfg.safety_anchor_stride > 0 and (deep_rb_rate >= 0.08 or (n_blk - eff_hit) >= 2 * cfg.safety_anchor_stride):
                        for j in range(eff_hit, primary_j):
                            if (j + 1) % cfg.safety_anchor_stride == 0:
                                ckpt_indices.append(j)
            elif cp == "branch_oracle":
                # Strictly legal oracle: only materialize along newly computed [eff_hit..n_blk)!
                ckpt_indices = [j for j in range(eff_hit, n_blk) if full_path[j] in oracle_resume]

            # Layer 3: Tree-Ancestry DRAM Version-Overwrite Absorption
            #   - `dram_lazy_supersede=True` (Iter2): demote superseded EFS to cold DRAM head as
            #     zero-write-cost clean-drop (preserves rollback/fork DRAM hits while absorbing 100% of SSD writes!).
            #   - `dram_lazy_supersede=False` (v1): eagerly delete superseded EFS from DRAM/HBM.
            if cfg.dram_version_absorb and eff_hit > 0 and n_blk > eff_hit and ckpt_indices:
                consumed_nid = matched_path[eff_hit - 1]
                new_primary = full_path[ckpt_indices[-1]]
                max_linear_children = 2 if (use_penult or opt_k >= 1) else 1
                if consumed_nid != new_primary and node_child_cnt[consumed_nid] <= max_linear_children:
                    old_key = (KIND_CKPT, consumed_nid)
                    absorbed = False
                    if cfg.dram_lazy_supersede:
                        if old_key in hbm and old_key not in ssd:
                            hbm_used -= hbm.pop(old_key)
                            dram_insert(old_key, ts_ns, is_dirty=False)
                        if old_key in dram and old_key not in ssd:
                            dram_dirty.discard(old_key)
                            dram_superseded.add(old_key)
                            dram.move_to_end(old_key, last=False)
                            root_dirty_anchors[root_h].discard(consumed_nid)
                            absorbed = True
                    else:
                        if old_key in dram and old_key in dram_dirty and old_key not in ssd:
                            _dram_pop_key(old_key)
                            dram_dirty.discard(old_key)
                            root_dirty_anchors[root_h].discard(consumed_nid)
                            absorbed = True
                        if old_key in hbm and old_key not in ssd:
                            hbm_used -= hbm.pop(old_key)
                            root_dirty_anchors[root_h].discard(consumed_nid)
                            absorbed = True
                    if absorbed:
                        dram_absorbed_ckpts += 1

            primary_ckpt_j = ckpt_indices[0] if ckpt_indices else -1
            for cj in ckpt_indices:
                cnid = full_path[cj]
                k_ckpt = (KIND_CKPT, cnid)
                if not is_resident(k_ckpt):
                    if cj < eff_hit:
                        illegal_materializations += 1
                        continue
                    is_safety_internal = (
                        cfg.joint_adaptive_hazard
                        and cfg.ckpt_placement == "stable_boundary"
                        and cj != primary_ckpt_j
                    )
                    if is_safety_internal:
                        ram_only_safety_keys.add(k_ckpt)
                    hbm_insert(k_ckpt, ts_ns, is_new=(not is_safety_internal))
                    if is_safety_internal and k_ckpt in dram:
                        dram_dirty.discard(k_ckpt)
                    if use_joint_v2 and cnid not in ssd_anchors and (not is_safety_internal):
                        root_dirty_anchors[root_h].add(cnid)
                    if cfg.dram_write_mode == "write_through":
                        if should_admit_to_ssd_on_evict(k_ckpt):
                            ssd_write_key(k_ckpt, ts_ns)
                    elif cfg.ssd_admission == "histate_offload":
                        ssd_write_key(k_ckpt, ts_ns)

        # 7. Materialize & Manage SWA KV (if model.has_swa)
        if model.has_swa and n_blk > 0 and cfg.swa_materialization != "bounded_replay_approx":
            sm = cfg.swa_materialization
            swa_end_idx = n_blk
            if sm == "all_blocks":
                swa_indices = list(range(eff_hit, n_blk))
                force_snap = False
            elif sm == "snapshot_per_turn":
                swa_indices = list(range(max(0, n_blk - swa_w), n_blk))
                force_snap = True
            elif sm == "frontier_dedup":
                if cfg.ckpt_placement == "stable_boundary":
                    swa_end_idx = max(eff_hit, n_blk - opt_k)
                elif cfg.ckpt_placement == "sealed_adaptive" and use_penult and n_blk >= 2 and (n_blk - 1) > eff_hit:
                    swa_end_idx = n_blk - 1
                else:
                    swa_end_idx = n_blk
                swa_indices = list(range(max(0, swa_end_idx - swa_w), swa_end_idx))
                force_snap = False
            elif sm == "useful_oracle":
                swa_indices = [j for j in range(eff_hit, n_blk) if full_path[j] in oracle_swa]
                force_snap = False
            else:
                swa_indices = []
                force_snap = False

            # Layer 3: Tree-Ancestry DRAM Version-Overwrite Absorption for obsolete SWA frontier blocks
            if cfg.dram_version_absorb and eff_hit > 0 and n_blk > eff_hit and sm in ("frontier_dedup", "useful_oracle"):
                new_swa_nids = {full_path[j] for j in swa_indices}
                max_linear_children = 2 if (use_penult or opt_k >= 1) else 1
                consumed_boundary = matched_path[eff_hit - 1]
                if node_child_cnt[consumed_boundary] <= max_linear_children:
                    root_dirty_anchors[root_h].discard(consumed_boundary)
                    for j_old in range(max(0, eff_hit - swa_w), eff_hit):
                        old_nid = matched_path[j_old]
                        if old_nid not in new_swa_nids and node_child_cnt[old_nid] <= max_linear_children:
                            old_k = (KIND_SWA, old_nid)
                            absorbed = False
                            if cfg.dram_lazy_supersede:
                                if old_k in hbm and old_k not in ssd:
                                    hbm_used -= hbm.pop(old_k)
                                    dram_insert(old_k, ts_ns, is_dirty=False)
                                if old_k in dram and old_k not in ssd:
                                    dram_dirty.discard(old_k)
                                    dram_superseded.add(old_k)
                                    dram.move_to_end(old_k, last=False)
                                    absorbed = True
                            else:
                                if old_k in dram and old_k in dram_dirty and old_k not in ssd:
                                    _dram_pop_key(old_k)
                                    dram_dirty.discard(old_k)
                                    absorbed = True
                                if old_k in hbm and old_k not in ssd:
                                    hbm_used -= hbm.pop(old_k)
                                    absorbed = True
                            if absorbed:
                                dram_absorbed_swas += 1

            for sj in swa_indices:
                snid = full_path[sj]
                k_swa = (KIND_SWA, snid)
                if force_snap:
                    if not is_resident(k_swa) and sj < eff_hit:
                        illegal_materializations += 1
                        continue
                    hbm_insert(k_swa, ts_ns, is_new=True)
                    if cfg.dram_write_mode == "write_through" and should_admit_to_ssd_on_evict(k_swa):
                        ssd_write_key(k_swa, ts_ns, force_rewrite=True)
                else:
                    if not is_resident(k_swa):
                        if sj < eff_hit:
                            illegal_materializations += 1
                            continue
                        hbm_insert(k_swa, ts_ns, is_new=True)
                        if cfg.dram_write_mode == "write_through" and should_admit_to_ssd_on_evict(k_swa):
                            ssd_write_key(k_swa, ts_ns)

            # Register SWA-only frontier anchor for Mosaic v2 joint recovery set
            if use_joint_v2 and not model.has_linear and swa_indices:
                anchor_nid = full_path[swa_indices[-1]]
                if anchor_nid not in ssd_anchors:
                    root_dirty_anchors[root_h].add(anchor_nid)

        # Record tail offset markers for causal rollback distribution estimation
        if n_blk >= 1:
            node_was_end.add(full_path[-1])
            if n_blk >= 2:
                node_was_penult.add(full_path[-2])
            for k_off in range(min(K_MAX + 1, n_blk)):
                nid_k = full_path[n_blk - 1 - k_off]
                prev_off = node_tail_offset.get(nid_k)
                if prev_off is None or k_off < prev_off:
                    node_tail_offset[nid_k] = k_off

        req_pinned.clear()
        req_pinned_nodes.clear()

        # Periodic SSD invariant audit (every 500 requests)
        if (current_req_idx + 1) % 500 == 0:
            cv, ov = audit_ssd_invariants()
            if cv > max_ssd_closure_viol:
                max_ssd_closure_viol = cv
            if ov > max_ssd_orphan_nodes:
                max_ssd_orphan_nodes = ov

    # Final SSD invariant audit
    cv, ov = audit_ssd_invariants()
    if cv > max_ssd_closure_viol:
        max_ssd_closure_viol = cv
    if ov > max_ssd_orphan_nodes:
        max_ssd_orphan_nodes = ov

    # End of trace: account for objects still resident on SSD that were NEVER read from SSD!
    for k, sz in ssd.items():
        if k not in ssd_ever_read:
            ssd_wasted_bytes += ssd_write_size_at_insert.get(k, sz)

    days = cfg.window_seconds / 86400.0
    total_req_blocks = total_served_tokens // model.block_tokens
    ssd_host_dwpd = (ssd_w_total / max(1, ssd_cap)) / days
    kib_per_served_tok = (ssd_w_total / 1024.0) / max(1, total_served_tokens)
    kib_per_req = (ssd_w_total / 1024.0) / max(1, len(reqs))

    ttft_sorted = sorted(ttft_list_ms)
    ttft_mean = sum(ttft_sorted) / max(1, len(ttft_sorted))

    return SimResult(
        config_name=cfg.name,
        model_name=model.name,
        workload_name=workload_name,
        num_requests=len(reqs),
        total_served_tokens=total_served_tokens,
        total_new_tokens=total_new_tokens,
        ideal_lcp_blocks=ideal_lcp_total,
        full_lcp_blocks=full_lcp_total,
        effective_hit_blocks=eff_hit_total,
        orphaned_full_blocks=orphan_full_total,
        ideal_hit_rate=ideal_lcp_total / max(1, total_req_blocks),
        effective_hit_rate=eff_hit_total / max(1, total_req_blocks),
        orphan_full_ratio=orphan_full_total / max(1, full_lcp_total),
        total_no_cache_flops=total_no_cache_flops,
        actual_prefill_flops=actual_prefill_flops,
        skipped_flops_ratio=max(0.0, 1.0 - actual_prefill_flops / max(1.0, total_no_cache_flops)),
        replay_overhead_flops_ratio=replay_overhead_flops / max(1.0, total_no_cache_flops),
        recompute_tokens_ratio=total_recompute_tokens / max(1, total_served_tokens),
        ttft_mean_ms=ttft_mean,
        ttft_p50_ms=_percentile(ttft_sorted, 0.50),
        ttft_p95_ms=_percentile(ttft_sorted, 0.95),
        ttft_p99_ms=_percentile(ttft_sorted, 0.99),
        ssd_write_bytes_total=ssd_w_total,
        ssd_write_bytes_full=ssd_w_full,
        ssd_write_bytes_swa=ssd_w_swa,
        ssd_write_bytes_ckpt=ssd_w_ckpt,
        ssd_clean_rewrites_bytes=ssd_clean_rewrites,
        ssd_read_bytes_total=ssd_r_total,
        ssd_read_bytes_full=ssd_r_full,
        ssd_read_bytes_swa=ssd_r_swa,
        ssd_read_bytes_ckpt=ssd_r_ckpt,
        ssd_wasted_write_bytes=ssd_wasted_bytes,
        ssd_wasted_write_ratio=ssd_wasted_bytes / max(1, ssd_w_total),
        ssd_host_dwpd=ssd_host_dwpd,
        ssd_kib_per_served_tok=kib_per_served_tok,
        ssd_kib_per_req=kib_per_req,
        dram_absorbed_ckpt_count=dram_absorbed_ckpts,
        dram_absorbed_swa_count=dram_absorbed_swas,
        proactive_trim_bytes=proactive_trim_bytes,
        ssd_evict_count=ssd_evict_count,
        lba_overlap_collisions=alloc.overlap_collisions if alloc is not None else 0,
        mid_load_evictions=mid_load_evictions,
        illegal_materializations=illegal_materializations,
        max_ssd_prefix_closure_violations=max_ssd_closure_viol,
        max_ssd_orphan_full_nodes=max_ssd_orphan_nodes,
        final_dram_efs_share=round(dram_efs_share, 4),
        ssd_events=ssd_events,
    )

"""Three-tier (HBM-DRAM-SSD) heterogeneous attention prefix-cache simulator.

Supports exact recovery semantics for:
  - Pure Full Attention (Qwen3-30B-A3B)
  - Full + Linear/SSM Recurrent State (Qwen3.6-35B-A3B)
  - Full + Sliding Window Attention (Gemma-4-26B-A4B)
  - Tri-Modal Full + SWA + Linear (TriModal-35B)

Tracks Host Writes by state type and reason, Host DWPD, KiB/served-token,
wasted SSD write ratio, exact vs orphaned prefix hit rate, prefill FLOPs
saved/replayed, SSD read traffic, and emits aligned READ/WRITE/TRIM traces
for unmodified MQSim physical FTL/GC/WAF replay.
"""

from __future__ import annotations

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
        "sealed_adaptive",
        "branch_oracle",
    ] = "per_turn_tail"
    safety_anchor_stride: int = 0  # optional sparse internal anchor (blocks)
    swa_materialization: Literal[
        "all_blocks",
        "snapshot_per_turn",
        "frontier_dedup",
        "useful_oracle",
        "bounded_replay_approx",
    ] = "all_blocks"

    # Layer 2: Compact Data Representation
    ckpt_compress_ratio: float = 1.0  # 1.0 = exact lossless; <1.0 = explicit lossy sensitivity

    # Layer 3: DRAM Residency & Version-Overwrite Absorption
    dram_write_mode: Literal["write_through", "write_back"] = "write_through"
    dram_version_absorb: bool = False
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
        "oracle_ssd_read",
    ] = "all"
    anchor_min_stride_blocks: int = 16
    full_kv_min_hits_for_ssd: int = 2
    liveness_bypass_gap_s: float = 45.0
    liveness_session_idle_s: float = 180.0
    liveness_trunk_min_hits: int = 6
    proactive_trim: bool = False
    trim_on_eviction: bool = True

    # Layer 5: SSD Stream Layout (for MQSim physical FTL/GC replay)
    ssd_stream_mode: Literal["single", "type_split", "role_lifekv", "coinvalidation"] = "single"
    num_ssd_streams: int = 4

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
        }


class _ScaledLBAAllocator:
    """Page-aligned (8 KiB = 16 sectors) LBA allocator for MQSim trace generation."""

    PAGE_SECTORS = 16  # 8 KiB NAND page

    def __init__(self, logical_capacity_bytes: int, scale_divisor: int):
        self.scale_divisor = scale_divisor
        scaled_bytes = logical_capacity_bytes // scale_divisor
        self.total_sectors = (scaled_bytes // 512 // self.PAGE_SECTORS) * self.PAGE_SECTORS
        self.cursor = 0
        # Free lists keyed by sector_count for FIFO exact-size reuse
        self.free_lists: dict[int, deque[int]] = defaultdict(deque)
        # Active allocations: ObjKey -> (start_lba, sector_count, stream_id)
        self.active: dict[ObjKey, tuple[int, int, int]] = {}

    def scaled_sectors(self, raw_bytes: int) -> int:
        sb = max(8192, raw_bytes // self.scale_divisor)
        pages = max(1, (sb + 8191) // 8192)
        return pages * self.PAGE_SECTORS

    def alloc(self, key: ObjKey, raw_bytes: int, stream_id: int) -> tuple[int, int]:
        # If already allocated (e.g. rewrite), reuse its LBA
        if key in self.active:
            lba, sc, _ = self.active[key]
            self.active[key] = (lba, sc, stream_id)
            return lba, sc
        sc = self.scaled_sectors(raw_bytes)
        fl = self.free_lists.get(sc)
        if fl:
            lba = fl.popleft()
        elif self.cursor + sc <= self.total_sectors:
            lba = self.cursor
            self.cursor += sc
        else:
            # Wrap-around fallback on rare fragmentation
            lba = (self.cursor % max(self.PAGE_SECTORS, self.total_sectors - sc))
            lba = (lba // self.PAGE_SECTORS) * self.PAGE_SECTORS
            self.cursor = (lba + sc) % max(self.PAGE_SECTORS, self.total_sectors - sc)
        self.active[key] = (lba, sc, stream_id)
        return lba, sc

    def get(self, key: ObjKey) -> tuple[int, int, int] | None:
        return self.active.get(key)

    def free(self, key: ObjKey) -> tuple[int, int, int] | None:
        info = self.active.pop(key, None)
        if info is not None:
            lba, sc, _ = info
            self.free_lists[sc].append(lba)
        return info


def _precompute_oracle_sets(
    reqs: list[PrefixRequest],
    swa_window_blocks: int,
) -> tuple[set[int], set[int], dict[int, int], dict[int, int], dict[int, int]]:
    """Offline pass over trace to compute exact future-use last-request indices:
      - oracle_resume_nodes: nodes that are exact LCP hit boundaries of >=1 future request
      - oracle_useful_swa_nodes: nodes falling in trailing W blocks of >=1 future LCP hit
      - last_full_use_req[nid]: last request index that reads FullKV(nid) in a prefix hit
      - last_ckpt_use_req[nid]: last request index whose exact LCP hits nid
      - last_swa_use_req[nid]: last request index whose trailing W-block LCP window uses nid
    """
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


def run_simulation(
    reqs: list[PrefixRequest],
    model: ModelSpec,
    cfg: SimConfig,
    workload_name: str = "unknown",
    oracle_cache: tuple[set[int], set[int], dict[int, int], dict[int, int], dict[int, int]] | None = None,
) -> SimResult:
    """Execute 3-tier heterogeneous attention prefix cache simulation."""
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

    # Offline oracle sets if needed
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
    root_max_depth: dict[int, int] = defaultdict(int)
    current_ts_s = 0.0

    # 3-tier caches: OrderedDict[ObjKey, int(size_bytes)] (LRU order: oldest at front)
    hbm: OrderedDict[ObjKey, int] = OrderedDict()
    dram: OrderedDict[ObjKey, int] = OrderedDict()
    ssd: OrderedDict[ObjKey, int] = OrderedDict()
    hbm_used = 0
    dram_used = 0
    ssd_used = 0

    # Metadata for DRAM dirty state, SSD clean copy, SSD usage tracking (for wasted write ratio)
    dram_dirty: set[ObjKey] = set()
    ssd_ever_read: set[ObjKey] = set()
    ssd_write_size_at_insert: dict[ObjKey, int] = {}
    ssd_evict_count = 0
    proactive_trim_bytes = 0

    # Per-root / per-affinity causal backstep-1 detector (100% causal!)
    # Tracks separately per prefix root hash so mixed Agent (L-1) + Chat (L) traces
    # automatically adapt to each workload's exact block-alignment boundary!
    root_backstep1: dict[int, int] = defaultdict(int)
    root_exact_tail: dict[int, int] = defaultdict(int)
    global_backstep1 = 0
    global_exact_tail = 0
    # Track last-seen endpoint & penultimate node per (root_hash)
    node_was_end: set[int] = set()
    node_was_penult: set[int] = set()
    current_req_idx = 0

    # Track SSD-persisted anchors per affinity (for anchor stride throttling & no-orphan rule)
    aff_ssd_anchor_depth: dict[int, int] = {}
    aff_ssd_anchor_node: dict[int, int] = {}

    # Optional MQSim trace emission
    alloc = _ScaledLBAAllocator(ssd_cap, cfg.mqsim_scale_divisor) if cfg.emit_ssd_trace else None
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
    total_no_cache_flops = 0.0
    actual_prefill_flops = 0.0
    replay_overhead_flops = 0.0

    def compute_stream_id(key: ObjKey) -> int:
        kind, nid = key
        if cfg.ssd_stream_mode == "single":
            return 0
        if cfg.ssd_stream_mode == "type_split":
            return 0 if kind == KIND_FULL else 1
        if cfg.ssd_stream_mode == "role_lifekv":
            # LifeKV-style static role buckets: 0=shared/high-reuse, 1=medium, 2=frontier/low-reuse
            acc = node_access[nid]
            if kind == KIND_FULL and acc >= 8:
                return 0
            if kind == KIND_FULL and acc >= 2:
                return 1
            return 2
        # coinvalidation: co-locate coupled Full KV + EFS belonging to same session/branch cohort!
        aff = node_affinity[nid]
        # Separate long-lived shared trunk (reused across sessions / high access) into stream 0,
        # and partition session cohorts across streams 1..(num_ssd_streams-1)
        if cfg.num_ssd_streams <= 1:
            return 0
        if kind == KIND_FULL and node_access[nid] >= 12 and node_child_cnt[nid] >= 2:
            return 0
        return 1 + (aff % max(1, cfg.num_ssd_streams - 1))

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

    def ssd_write_key(key: ObjKey, ts_ns: int, force_rewrite: bool = False) -> None:
        nonlocal ssd_used, ssd_w_total, ssd_w_full, ssd_w_swa, ssd_w_ckpt
        nonlocal ssd_clean_rewrites, ssd_evict_count, ssd_wasted_bytes
        kind, nid = key
        sz = obj_size(kind)
        if sz <= 0 or ssd_cap <= 0:
            return
        already = key in ssd
        if already:
            if cfg.avoid_clean_rewrite and not force_rewrite:
                ssd.move_to_end(key)
                return
            ssd_clean_rewrites += sz
            ssd.move_to_end(key)
        else:
            # Make room on SSD via LRU eviction
            while ssd_used + sz > ssd_cap and ssd:
                v_key, v_sz = ssd.popitem(last=False)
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
            if ssd_used + sz > ssd_cap:
                return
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

        if alloc is not None:
            sid = compute_stream_id(key)
            lba, sc = alloc.alloc(key, sz, sid)
            ssd_events.append((ts_ns, "WRITE", sid, lba, sc))

    def ssd_read_key(key: ObjKey, ts_ns: int) -> None:
        nonlocal ssd_r_total, ssd_r_full, ssd_r_swa, ssd_r_ckpt
        if key not in ssd:
            return
        ssd.move_to_end(key)
        ssd_ever_read.add(key)
        kind, _ = key
        sz = ssd[key]
        ssd_r_total += sz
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

    def should_admit_to_ssd_on_evict(key: ObjKey) -> bool:
        """Layer 4 admission decision when a dirty object is evicted from DRAM (write-back mode)
        or created (write-through mode)."""
        kind, nid = key
        pol = cfg.ssd_admission
        if pol == "all":
            return True
        if pol == "gandalf_filter_linear":
            # Gandalf-style attention-type filter: admit Full & SWA, block Linear checkpoints from SSD
            return kind != KIND_CKPT
        if pol == "histate_offload":
            # HiState-style: eagerly offload checkpoints to SSD; Full KV only on DRAM eviction if reused
            if kind == KIND_CKPT:
                return True
            return node_access[nid] >= 2
        if pol == "saria_2hit":
            # SARIA-style object-level reuse filter (>=2 accesses), agnostic to state coupling
            return node_access[nid] >= cfg.full_kv_min_hits_for_ssd
        if pol == "marconi_flops":
            # Marconi-style compute-to-memory utility proxy:
            # admit checkpoints only at deep enough prefixes (>= 16 blocks) or reused nodes
            if kind == KIND_CKPT:
                return node_depth[nid] >= 16 or node_access[nid] >= 2
            if kind == KIND_SWA:
                return node_access[nid] >= 2
            return node_access[nid] >= 2
        if pol == "oracle_ssd_read":
            # True offline SSD-Read Oracle: admit to SSD ONLY IF a future request (r' > current_req_idx)
            # will actually read this object for an exact recovery hit!
            if kind == KIND_CKPT:
                return last_ckpt_use.get(nid, -1) > current_req_idx
            if kind == KIND_SWA:
                return last_swa_use.get(nid, -1) > current_req_idx
            return last_full_use.get(nid, -1) > current_req_idx
        if pol == "mosaic_recovery_set":
            # Mosaic Joint Recovery-Set Control:
            # 1) Full KV: admit if reused >= threshold OR is a branch/trunk node
            if kind == KIND_FULL:
                return (
                    node_access[nid] >= cfg.full_kv_min_hits_for_ssd
                    or node_child_cnt[nid] >= 2
                )
            # 2) Recurrent Checkpoint (OR-substitutable anchor, AND-coupled with Full KV):
            #    Admit to SSD if:
            #      (a) it is a detected branch point (child_cnt >= 2) OR
            #      (b) it belongs to a reused/multi-turn prefix (access >= 2 or depth >= stride) AND
            #          is sufficiently far (>= anchor_min_stride_blocks) from session's last SSD anchor,
            #          ensuring SSD Full KV is NEVER left orphaned without an anchor!
            if kind == KIND_CKPT:
                if node_child_cnt[nid] >= 2:
                    return True
                aff = node_affinity[nid]
                last_ssd_d = aff_ssd_anchor_depth.get(aff, -10**9)
                depth = node_depth[nid]
                if node_access[nid] >= 2 or (depth >= cfg.anchor_min_stride_blocks and (depth - last_ssd_d) >= cfg.anchor_min_stride_blocks):
                    return True
                return False
            # 3) SWA Frontier KV: admit on DRAM eviction ONLY if the node is still an active
            #    reused/branching boundary (reused >= 2 or branch point) — never dump 1-touch dead SWA!
            if kind == KIND_SWA:
                return node_access[nid] >= cfg.full_kv_min_hits_for_ssd or node_child_cnt[nid] >= 2
        if pol == "mosaic_liveness":
            # Causal Topology-Liveness + Joint Recovery-Set Admission (Zero Future Leakage!):
            # Uses ONLY past/current prefix-tree timestamps & topology observed up to `current_ts_s`:
            #   - Bypassed-branch detector: root is active recently, yet this node has been untouched
            #     for > liveness_bypass_gap_s -> subagent/branch bypassed -> drop dead branch!
            #   - Completed-session detector: root has been idle > liveness_session_idle_s AND node
            #     is not a high-reuse shared trunk -> finished session aging out of DRAM -> drop!
            #   - No-Orphan & Stride Coupling: when a living branch persists Full KV, guarantee at
            #     least one SSD anchor spaced by >= anchor_min_stride_blocks (or branch fork).
            rh = node_root_hash[nid]
            r_idle = current_ts_s - root_last_ts.get(rh, current_ts_s)
            n_idle = current_ts_s - node_last_ts[nid]
            acc = node_access[nid]
            is_branch = node_child_cnt[nid] >= 2
            is_trunk = acc >= cfg.liveness_trunk_min_hits

            # Causal bypass check: tree is actively advancing elsewhere, this branch is cold
            is_bypassed = (r_idle < cfg.liveness_bypass_gap_s) and (n_idle > cfg.liveness_bypass_gap_s) and (not is_trunk)
            if is_bypassed:
                return False

            # Causal completed-session check: whole tree went cold and node isn't a durable shared trunk
            is_cold_finished = (r_idle > cfg.liveness_session_idle_s) and (not is_trunk) and (not is_branch)
            if is_cold_finished:
                return False

            if kind == KIND_FULL:
                return acc >= cfg.full_kv_min_hits_for_ssd or is_branch
            if kind == KIND_CKPT:
                # Only admit checkpoint if living/trunk/branch AND respects minimum replay stride
                aff = node_affinity[nid]
                last_ssd_d = aff_ssd_anchor_depth.get(aff, -10**9)
                depth = node_depth[nid]
                if is_branch and acc >= 2:
                    return True
                if (acc >= cfg.full_kv_min_hits_for_ssd or is_trunk) and (depth - last_ssd_d) >= cfg.anchor_min_stride_blocks:
                    return True
                # Guarantee at least ONE anchor for a deep living session that has NO SSD anchor yet (No-Orphan rule!)
                if last_ssd_d < 0 and depth >= cfg.anchor_min_stride_blocks and (acc >= 2 or r_idle <= cfg.liveness_session_idle_s):
                    return True
                return False
            if kind == KIND_SWA:
                # Only persist SWA frontier blocks if living & reused/branching (never dump dead SWA leaves!)
                return (acc >= cfg.full_kv_min_hits_for_ssd or is_branch) and (not is_bypassed) and (not is_cold_finished)
        return True

    def dram_insert(key: ObjKey, ts_ns: int, is_dirty: bool) -> None:
        nonlocal dram_used
        kind, nid = key
        sz = obj_size(kind)
        if sz <= 0:
            return
        if key in dram:
            dram.move_to_end(key)
            if is_dirty and key not in ssd:
                dram_dirty.add(key)
            return
        if dram_cap <= 0:
            if is_dirty and should_admit_to_ssd_on_evict(key):
                ssd_write_key(key, ts_ns)
            return
        # Evict from DRAM if needed
        while dram_used + sz > dram_cap and dram:
            v_key, v_sz = dram.popitem(last=False)
            dram_used -= v_sz
            was_dirty = v_key in dram_dirty
            dram_dirty.discard(v_key)
            if was_dirty and cfg.dram_write_mode == "write_back":
                if should_admit_to_ssd_on_evict(v_key):
                    ssd_write_key(v_key, ts_ns)
                    if v_key[0] == KIND_CKPT:
                        v_nid = v_key[1]
                        v_aff = node_affinity[v_nid]
                        # If proactive_trim and old SSD anchor on same non-branch linear chain is superseded:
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
        if dram_used + sz <= dram_cap:
            dram[key] = sz
            dram_used += sz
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
        while hbm_used + sz > hbm_cap and hbm:
            v_key, v_sz = hbm.popitem(last=False)
            hbm_used -= v_sz
            # Demote from HBM to DRAM (dirty only if not yet clean on SSD)
            dram_insert(v_key, ts_ns, is_dirty=(v_key not in ssd))
        if hbm_used + sz <= hbm_cap:
            hbm[key] = sz
            hbm_used += sz
        else:
            dram_insert(key, ts_ns, is_dirty=(is_new and key not in ssd))

    def is_resident(key: ObjKey) -> bool:
        return (key in hbm) or (key in dram) or (key in ssd)

    def touch_for_recovery(key: ObjKey, ts_ns: int) -> None:
        if key in hbm:
            hbm.move_to_end(key)
            return
        if key in dram:
            dram.move_to_end(key)
            hbm_insert(key, ts_ns, is_new=False)
            return
        if key in ssd:
            ssd_read_key(key, ts_ns)
            # Clean promotion into DRAM & HBM (not dirty!)
            dram_insert(key, ts_ns, is_dirty=False)
            hbm_insert(key, ts_ns, is_new=False)

    # -------------------------------------------------------------------------
    # Main Request Replay Loop
    # -------------------------------------------------------------------------
    for r in reqs:
        current_req_idx = r.index
        ts_ns = r.timestamp_ns
        ts_s = r.timestamp_s
        current_ts_s = ts_s
        h_ids = r.hash_ids
        n_blk = len(h_ids)
        aff = r.affinity_id
        root_h = h_ids[0] if n_blk > 0 else 0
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

        # Update causal per-root backstep-1 detector (no affinity_id required!)
        if ideal_lcp > 0:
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
                break

        # 2. Compute exact heterogeneous recovery point `eff_hit`
        eff_hit = lcp_full
        approx_swa_replay_blocks = 0

        if lcp_full > 0:
            if model.has_linear and not model.has_swa:
                # Must find deepest resident recurrent checkpoint a <= lcp_full
                eff_hit = 0
                for idx_a in range(lcp_full - 1, -1, -1):
                    if is_resident((KIND_CKPT, matched_path[idx_a])):
                        eff_hit = idx_a + 1
                        break
            elif model.has_swa and not model.has_linear:
                if cfg.swa_materialization == "bounded_replay_approx":
                    # Explicit approximate extension: no SWA stored; replay trailing min(W, lcp_full) blocks
                    eff_hit = lcp_full
                    approx_swa_replay_blocks = min(swa_w, lcp_full)
                else:
                    # Exact SWA recovery: largest k <= lcp_full whose trailing W blocks have resident SWA KV
                    eff_hit = 0
                    for k in range(lcp_full, 0, -1):
                        lo = max(0, k - swa_w)
                        if all(is_resident((KIND_SWA, matched_path[j])) for j in range(lo, k)):
                            eff_hit = k
                            break
            elif model.has_linear and model.has_swa:
                # Tri-modal exact recovery: need BOTH checkpoint at a AND trailing W SWA blocks ending at a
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

        # Prefill compute (exact tokens replayed = n_blk - eff_hit, plus optional approx SWA replay)
        recompute_blocks = n_blk - eff_hit
        total_new_tokens += (n_blk - ideal_lcp) * model.block_tokens
        step_flops = model.prefill_flops_estimate(
            recompute_blocks * model.block_tokens,
            eff_hit * model.block_tokens,
        )
        ideal_flops = model.prefill_flops_estimate(
            (n_blk - ideal_lcp) * model.block_tokens,
            ideal_lcp * model.block_tokens,
        )
        if approx_swa_replay_blocks > 0:
            # Approximate bounded replay extra compute over trailing W blocks
            step_flops += model.prefill_flops_estimate(
                approx_swa_replay_blocks * model.block_tokens,
                max(0, eff_hit - approx_swa_replay_blocks) * model.block_tokens,
            )
        actual_prefill_flops += step_flops
        replay_overhead_flops += max(0.0, step_flops - ideal_flops)

        # 3. Touch / Load all objects required for recovery [0..eff_hit)
        if eff_hit > 0:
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
        # Also bump access count & timestamp for matched-but-recomputed nodes (eff_hit .. ideal_lcp)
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
                    if should_admit_to_ssd_on_evict(k_full):
                        ssd_write_key(k_full, ts_ns)

        # Per-root causal decision: does this prefix tree follow backstep-1 (sealed boundary) or exact-tail?
        rb1 = root_backstep1[root_h]
        ret = root_exact_tail[root_h]
        if rb1 + ret > 0:
            use_penult = (rb1 >= ret)
        else:
            use_penult = (global_backstep1 >= global_exact_tail)

        # 6. Materialize & Manage Recurrent Checkpoints (if model.has_linear)
        if model.has_linear and n_blk > 0:
            ckpt_nodes: list[int] = []
            cp = cfg.ckpt_placement
            if cp == "every_1blk":
                ckpt_nodes = [full_path[j] for j in range(eff_hit, n_blk)]
            elif cp == "every_4blk":
                ckpt_nodes = [full_path[j] for j in range(eff_hit, n_blk) if (j + 1) % 4 == 0 or j == n_blk - 1]
            elif cp == "every_16blk":
                ckpt_nodes = [full_path[j] for j in range(eff_hit, n_blk) if (j + 1) % 16 == 0 or j == n_blk - 1]
            elif cp == "per_turn_tail":
                ckpt_nodes = [full_path[-1]]
            elif cp == "sealed_adaptive":
                # Causal adaptive boundary: choose penultimate block (L-1) when backstep-1 dominates
                # for this prefix tree, else tail block L; optionally add sparse safety anchor!
                if use_penult and n_blk >= 2:
                    primary = full_path[-2]
                else:
                    primary = full_path[-1]
                ckpt_nodes = [primary]
                if cfg.safety_anchor_stride > 0:
                    for j in range(eff_hit, n_blk - 1):
                        if (j + 1) % cfg.safety_anchor_stride == 0 and full_path[j] != primary:
                            ckpt_nodes.append(full_path[j])
            elif cp == "branch_oracle":
                ckpt_nodes = [full_path[j] for j in range(eff_hit, n_blk) if full_path[j] in oracle_resume]

            # Layer 3: Tree-Ancestry DRAM Version-Overwrite Absorption (100% black-box, zero affinity_id!)
            # If request r consumed an ancestor checkpoint at matched_path[eff_hit - 1] and extended past it,
            # and that ancestor is NOT an observed multi-branch fork (child_cnt <= 2 for sealed, <= 1 for tail),
            # supersede that dirty ancestor checkpoint in DRAM without ever flushing it to SSD!
            if cfg.dram_version_absorb and eff_hit > 0 and n_blk > eff_hit and ckpt_nodes:
                consumed_nid = matched_path[eff_hit - 1]
                new_primary = ckpt_nodes[-1]
                max_linear_children = 2 if use_penult else 1
                if consumed_nid != new_primary and node_child_cnt[consumed_nid] <= max_linear_children:
                    old_key = (KIND_CKPT, consumed_nid)
                    absorbed = False
                    if old_key in dram and old_key in dram_dirty and old_key not in ssd:
                        dram_used -= dram.pop(old_key)
                        dram_dirty.discard(old_key)
                        absorbed = True
                    if old_key in hbm and old_key not in ssd:
                        hbm_used -= hbm.pop(old_key)
                        absorbed = True
                    if absorbed:
                        dram_absorbed_ckpts += 1

            for cnid in ckpt_nodes:
                k_ckpt = (KIND_CKPT, cnid)
                if not is_resident(k_ckpt):
                    hbm_insert(k_ckpt, ts_ns, is_new=True)
                    if cfg.dram_write_mode == "write_through":
                        if should_admit_to_ssd_on_evict(k_ckpt):
                            ssd_write_key(k_ckpt, ts_ns)
                    elif cfg.ssd_admission == "histate_offload":
                        ssd_write_key(k_ckpt, ts_ns)

        # 7. Materialize & Manage SWA KV (if model.has_swa)
        if model.has_swa and n_blk > 0 and cfg.swa_materialization != "bounded_replay_approx":
            sm = cfg.swa_materialization
            if sm == "all_blocks":
                swa_nodes = [full_path[j] for j in range(eff_hit, n_blk)]
                force_snap = False
            elif sm == "snapshot_per_turn":
                swa_nodes = full_path[max(0, n_blk - swa_w):]
                force_snap = True
            elif sm == "frontier_dedup":
                # Cover exact trailing W-block frontier; when backstep-1 dominates this root,
                # include the sealed boundary window [n_blk - 1 - W .. n_blk - 1] (plus tail if exact)!
                if cfg.ckpt_placement == "sealed_adaptive" and use_penult and n_blk >= 2:
                    end_idx = n_blk - 1
                    swa_nodes = full_path[max(0, end_idx - swa_w):end_idx]
                else:
                    swa_nodes = full_path[max(0, n_blk - swa_w):]
                force_snap = False
            elif sm == "useful_oracle":
                swa_nodes = [full_path[j] for j in range(eff_hit, n_blk) if full_path[j] in oracle_swa]
                force_snap = False
            else:
                swa_nodes = []
                force_snap = False

            # Layer 3: Tree-Ancestry DRAM Version-Overwrite Absorption for obsolete SWA frontier blocks!
            # Only supersede SWA blocks that were ACTUALLY consumed on this request's own ancestor path
            # [max(0, eff_hit - swa_w) .. eff_hit) and are now strictly outside the new frontier window!
            if cfg.dram_version_absorb and eff_hit > 0 and n_blk > eff_hit and sm in ("frontier_dedup", "useful_oracle"):
                new_swa_set = set(swa_nodes)
                max_linear_children = 2 if use_penult else 1
                consumed_boundary = matched_path[eff_hit - 1]
                if node_child_cnt[consumed_boundary] <= max_linear_children:
                    for j_old in range(max(0, eff_hit - swa_w), eff_hit):
                        old_nid = matched_path[j_old]
                        if old_nid not in new_swa_set and node_child_cnt[old_nid] <= max_linear_children:
                            old_k = (KIND_SWA, old_nid)
                            absorbed = False
                            if old_k in dram and old_k in dram_dirty and old_k not in ssd:
                                dram_used -= dram.pop(old_k)
                                dram_dirty.discard(old_k)
                                absorbed = True
                            if old_k in hbm and old_k not in ssd:
                                hbm_used -= hbm.pop(old_k)
                                absorbed = True
                            if absorbed:
                                dram_absorbed_swas += 1

            for snid in swa_nodes:
                k_swa = (KIND_SWA, snid)
                if force_snap:
                    hbm_insert(k_swa, ts_ns, is_new=True)
                    if cfg.dram_write_mode == "write_through" and should_admit_to_ssd_on_evict(k_swa):
                        ssd_write_key(k_swa, ts_ns, force_rewrite=True)
                else:
                    if not is_resident(k_swa):
                        hbm_insert(k_swa, ts_ns, is_new=True)
                        if cfg.dram_write_mode == "write_through" and should_admit_to_ssd_on_evict(k_swa):
                            ssd_write_key(k_swa, ts_ns)

        # Record endpoint & penultimate markers for causal backstep-1 detection
        if n_blk >= 1:
            node_was_end.add(full_path[-1])
            if n_blk >= 2:
                node_was_penult.add(full_path[-2])

    # End of trace: account for objects still resident on SSD that were NEVER read from SSD!
    for k, sz in ssd.items():
        if k not in ssd_ever_read:
            ssd_wasted_bytes += ssd_write_size_at_insert.get(k, sz)

    days = cfg.window_seconds / 86400.0
    total_req_blocks = total_served_tokens // model.block_tokens
    ssd_host_dwpd = (ssd_w_total / max(1, ssd_cap)) / days
    kib_per_served_tok = (ssd_w_total / 1024.0) / max(1, total_served_tokens)
    kib_per_req = (ssd_w_total / 1024.0) / max(1, len(reqs))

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
        ssd_events=ssd_events,
    )

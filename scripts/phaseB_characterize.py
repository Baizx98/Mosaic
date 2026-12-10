"""Phase B: Heterogeneous Attention State Workload Characterization & Motivation Study.

Analyzes 4 real production traces (Weka Agentic + ServeGen Chat) across 3 verified
production models (Qwen3-30B-A3B, Qwen3.6-35B-A3B, Gemma-4-26B-A4B) plus a
parameterized tri-modal sensitivity model.

Outputs:
  - results/phaseB/summary.json
  - results/phaseB/write_breakdown.csv
  - results/phaseB/state_evolution.csv
  - results/phaseB/coinvalidation.csv
  - results/figures/fig_b1_write_breakdown.{pdf,png}
  - results/figures/fig_b2_checkpoint_evolution_dram_absorption.{pdf,png}
  - results/figures/fig_b3_lifetime_coinvalidation.{pdf,png}
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mosaic.models import ModelSpec, WorkloadSpec, load_config
from mosaic.trace import PrefixRequest, load_trace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


PRIMARY_WORKLOADS = [
    "agent_coding",
    "agent_subagent",
    "agent_chat_mixed",
    "agent_chat_balanced",
]

MODEL_NAMES = [
    "qwen3_30b_a3b",
    "qwen36_35b_a3b",
    "gemma4_26b_a4b",
    "trimodal_hybrid_35b",
]

ABSORPTION_WINDOWS_S = [5.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1800.0, 3600.0]


def analyze_trace_topology(reqs: list[PrefixRequest], swa_window_blocks: int = 4) -> dict:
    """Build exact global prefix tree over request sequence and extract state-evolution facts."""
    # Prefix tree node id -> (parent_id, block_hash, depth_1based)
    # Using dict keyed by (parent_id, block_hash) -> node_id
    children: dict[tuple[int, int], int] = {}
    node_parent: list[int] = [-1]
    node_depth: list[int] = [0]
    node_first_ts: list[float] = [0.0]
    node_last_ts: list[float] = [0.0]
    node_access_cnt: list[int] = [0]
    node_first_req: list[int] = [-1]
    node_affinity: list[int] = [-1]
    node_child_count: list[int] = [0]
    # Track exact endpoint occurrences (requests ending at node_id)
    node_end_reqs: dict[int, list[tuple[int, float]]] = defaultdict(list)
    # Track exact LCP resume boundaries (requests whose matched LCP ends at node_id)
    node_lcp_hits: dict[int, list[tuple[int, float]]] = defaultdict(list)
    # Track whether node_id ever falls in the trailing W-block SWA window of a FUTURE request's LCP boundary
    node_swa_resume_uses: list[int] = [0]
    node_swa_last_resume_ts: list[float] = [-1.0]

    req_lcp_len: list[int] = []
    req_total_len: list[int] = []
    req_delta_len: list[int] = []
    req_end_node: list[int] = []
    req_lcp_node: list[int] = []
    req_ts: list[float] = []
    req_affinity: list[int] = []
    # For each request, record path of node_ids only as needed for SWA window
    # Keep track of how many requests match exact previous endpoint vs internal node vs root
    resume_at_prev_endpoint = 0
    resume_at_internal_node = 0
    resume_at_root = 0
    # Track per-affinity last endpoint node & ts for linear turn-to-turn transitions
    affinity_last_end: dict[int, tuple[int, float, int]] = {}
    inter_turn_gaps_s: list[float] = []
    swa_window_overlap_ratios: list[float] = []

    # Per-request checkpoint tracking:
    # A per-turn checkpoint is created at node_id = end_node of request r (if len > 0).
    # We record (node_id, created_ts, req_idx, affinity_id, depth)
    turn_ckpts: list[tuple[int, float, int, int, int]] = []
    # Also track sealed-boundary checkpoint (penultimate block L-1 when len >= 2, else L)
    sealed_ckpt_created: dict[int, tuple[int, float]] = {}
    sealed_exact_hits = 0
    backstep_from_prev_turn: list[int] = []
    aff_prev_len_for_backstep: dict[int, int] = {}
    # Also track unique nodes visited at block intervals k in {1, 4, 16}
    unique_ckpt_nodes_k = {1: set(), 4: set(), 16: set()}

    for r in reqs:
        ts = r.timestamp_s
        req_ts.append(ts)
        req_affinity.append(r.affinity_id)
        h_ids = r.hash_ids
        n_blk = len(h_ids)
        req_total_len.append(n_blk)

        cur = 0
        lcp = 0
        matched_path: list[int] = []
        # Step 1: traverse existing prefix
        while lcp < n_blk:
            key = (cur, h_ids[lcp])
            nxt = children.get(key)
            if nxt is None:
                break
            cur = nxt
            matched_path.append(cur)
            node_last_ts[cur] = ts
            node_access_cnt[cur] += 1
            lcp += 1

        lcp_node = cur
        req_lcp_len.append(lcp)
        req_lcp_node.append(lcp_node)
        delta = n_blk - lcp
        req_delta_len.append(delta)

        if lcp == 0:
            resume_at_root += 1
        else:
            node_lcp_hits[lcp_node].append((r.index, ts))
            # Check if lcp_node was a previous turn endpoint
            if lcp_node in node_end_reqs:
                resume_at_prev_endpoint += 1
            else:
                resume_at_internal_node += 1
                prev_l = aff_prev_len_for_backstep.get(r.affinity_id)
                if prev_l is not None and prev_l >= lcp:
                    backstep_from_prev_turn.append(prev_l - lcp)
            if lcp_node in sealed_ckpt_created:
                sealed_exact_hits += 1
            # Mark trailing W blocks of matched_path as truly useful SWA resume boundary blocks
            start_w = max(0, lcp - swa_window_blocks)
            for idx_w in range(start_w, lcp):
                nid = matched_path[idx_w]
                node_swa_resume_uses[nid] += 1
                node_swa_last_resume_ts[nid] = ts
            # Window overlap between previous window [lcp-W, lcp) and new window [n_blk-W, n_blk)
            if n_blk > 0:
                eff_w = min(swa_window_blocks, n_blk)
                overlap = max(0, eff_w - delta)
                swa_window_overlap_ratios.append(overlap / float(eff_w))

        # Track inter-turn gap within same affinity
        prev_info = affinity_last_end.get(r.affinity_id)
        if prev_info is not None:
            inter_turn_gaps_s.append(max(0.0, ts - prev_info[1]))

        # Step 2: insert new suffix nodes
        for pos in range(lcp, n_blk):
            nid = len(node_parent)
            children[(cur, h_ids[pos])] = nid
            node_child_count[cur] += 1
            node_parent.append(cur)
            node_depth.append(pos + 1)
            node_first_ts.append(ts)
            node_last_ts.append(ts)
            node_access_cnt.append(1)
            node_first_req.append(r.index)
            node_affinity.append(r.affinity_id)
            node_child_count.append(0)
            node_swa_resume_uses.append(0)
            node_swa_last_resume_ts.append(-1.0)
            cur = nid
            d1 = pos + 1
            for k in (1, 4, 16):
                if d1 % k == 0:
                    unique_ckpt_nodes_k[k].add(nid)

        end_node = cur
        req_end_node.append(end_node)
        if end_node != 0:
            node_end_reqs[end_node].append((r.index, ts))
            turn_ckpts.append((end_node, ts, r.index, r.affinity_id, n_blk))
            for k in (1, 4, 16):
                unique_ckpt_nodes_k[k].add(end_node)
            # Sealed boundary checkpoint at parent of end_node (L-1) if depth >= 2 else end_node
            sealed_nid = node_parent[end_node] if node_parent[end_node] != 0 else end_node
            if sealed_nid not in sealed_ckpt_created:
                sealed_ckpt_created[sealed_nid] = (r.index, ts)
        affinity_last_end[r.affinity_id] = (end_node, ts, r.index)
        aff_prev_len_for_backstep[r.affinity_id] = n_blk

    num_nodes = len(node_parent) - 1  # exclude root 0
    total_block_accesses = sum(req_total_len)
    total_lcp_blocks = sum(req_lcp_len)
    total_new_blocks = sum(req_delta_len)
    num_reqs = len(reqs)

    # Classify per-turn checkpoints!
    # For each turn checkpoint created at (end_node, created_ts, req_idx):
    # Look at all FUTURE LCP hits at `end_node` (i.e. hit_req > req_idx).
    # Note: if multiple requests end at exact same end_node (exact duplicate prompt),
    # deduplicate checkpoint creation at first creation vs per-turn overwrite.
    # Let's measure BOTH per-turn checkpoint write events AND unique endpoint checkpoints.
    first_end_req_for_node: dict[int, tuple[int, float]] = {}
    for nid, end_list in node_end_reqs.items():
        first_end_req_for_node[nid] = end_list[0]

    ckpt_never_reused = 0
    ckpt_linear_single_use = 0  # reused once by a single child/continuation, never branched
    ckpt_branch_or_multi = 0    # reused >= 2 times OR node has >= 2 children (branch point!)
    ckpt_lifetimes_all: list[float] = []
    ckpt_lifetimes_linear: list[float] = []
    ckpt_lifetimes_branch: list[float] = []
    ckpt_reused_lifetimes: list[float] = []

    # Also compute exact "useful span" of every per-turn checkpoint event (t_last_lcp_hit - t_create)
    # If never reused as LCP, useful span = 0.0 (instant death after creation!).
    turn_ckpt_useful_spans: list[float] = []
    turn_ckpt_reused_flags: list[bool] = []
    turn_ckpt_never_reused = 0
    turn_ckpt_linear_once = 0
    turn_ckpt_multi_or_branch = 0

    # Build quick lookup of future LCP hits sorted by req_idx per node
    for nid, created_ts, req_idx, aff_id, depth in turn_ckpts:
        hits = [t for (h_req, t) in node_lcp_hits.get(nid, ()) if h_req > req_idx]
        # Wait: what if a future request matches *past* nid (i.e. its LCP > depth, meaning it matched
        # through nid to a deeper node)? If it matched to a deeper node, it ONLY needs the deeper checkpoint,
        # NOT nid's checkpoint! That's the exact HiState/Marconi asymmetry: a request ONLY reads ONE checkpoint
        # (at its LCP, or an ancestor if LCP has no checkpoint).
        # Under per-turn checkpointing, every previous turn endpoint has a checkpoint, so a request whose LCP
        # is a previous turn endpoint reads THAT exact endpoint's checkpoint; if a request hits an internal
        # non-endpoint node (a mid-turn branch!), it falls back to the nearest ancestor checkpoint!
        if len(hits) == 0:
            turn_ckpt_never_reused += 1
            turn_ckpt_useful_spans.append(0.0)
            turn_ckpt_reused_flags.append(False)
        elif len(hits) == 1 and node_child_count[nid] <= 1:
            turn_ckpt_linear_once += 1
            span = max(0.0, hits[0] - created_ts)
            turn_ckpt_useful_spans.append(span)
            turn_ckpt_reused_flags.append(True)
            ckpt_lifetimes_linear.append(span)
        else:
            turn_ckpt_multi_or_branch += 1
            span = max(0.0, max(hits) - created_ts)
            turn_ckpt_useful_spans.append(span)
            turn_ckpt_reused_flags.append(True)
            ckpt_lifetimes_branch.append(span)

    # Also check internal-node branch hits: how many requests hit an internal node (not a previous turn endpoint)?
    # For those, find distance (in blocks) back to the nearest ancestor that WAS a turn endpoint!
    internal_fallback_gaps_blocks: list[int] = []
    for idx_r, r in enumerate(reqs):
        ln = req_lcp_node[idx_r]
        if ln == 0:
            continue
        # Check if ln was an endpoint BEFORE idx_r
        ends = node_end_reqs.get(ln, ())
        had_prior_end = any(er < idx_r for (er, _) in ends)
        if not had_prior_end:
            # Walk up ancestors to find nearest prior turn endpoint
            anc = node_parent[ln]
            gap = 1
            while anc != 0:
                if any(er < idx_r for (er, _) in node_end_reqs.get(anc, ())):
                    break
                anc = node_parent[anc]
                gap += 1
            internal_fallback_gaps_blocks.append(gap)

    # Unique endpoint checkpoint classification
    for nid, (first_r, first_ts) in first_end_req_for_node.items():
        hits = [t for (h_req, t) in node_lcp_hits.get(nid, ()) if h_req > first_r]
        if not hits:
            ckpt_never_reused += 1
            ckpt_lifetimes_all.append(0.0)
        elif len(hits) == 1 and node_child_count[nid] <= 1:
            ckpt_linear_single_use += 1
            span = max(0.0, hits[0] - first_ts)
            ckpt_lifetimes_all.append(span)
            ckpt_reused_lifetimes.append(span)
        else:
            ckpt_branch_or_multi += 1
            span = max(0.0, max(hits) - first_ts)
            ckpt_lifetimes_all.append(span)
            ckpt_reused_lifetimes.append(span)

    # DRAM absorption curve for per-turn checkpoints:
    # If DRAM absorbs a checkpoint for `tau` seconds before flushing to SSD,
    # a checkpoint is COMPLETELY absorbed (never written to SSD) if:
    #   (a) it is superseded within `tau` seconds (linear single use with span <= tau and no later reuse), OR
    #   (b) it is never reused (though online we don't know it's never reused unless we use a write-behind delay
    #       OR version-overwrite absorption! Let's distinguish:
    #       1. Oracle-Expire-Within-Tau: total useful span <= tau (upper bound of DRAM absorption)
    #       2. Causal-Overwrite-Absorption-Within-Tau: next turn of SAME branch supersedes it within tau seconds
    #          (100% causal! When turn t+1 extends turn t while turn t's checkpoint is still dirty in DRAM,
    #           turn t+1 overwrites/replaces turn t's dirty checkpoint in DRAM without flushing turn t to SSD!).
    # Let's compute BOTH Oracle-Expire and Causal-Overwrite!
    spans_arr = np.array(turn_ckpt_useful_spans, dtype=np.float64)
    # Causal overwrite absorption: track whether a checkpoint at `end_node` of req r gets extended by a child
    # within `tau` seconds. Specifically, check the earliest child node's first_ts!
    node_earliest_child_ts = [float("inf")] * (num_nodes + 1)
    for nid in range(1, num_nodes + 1):
        p = node_parent[nid]
        if node_first_ts[nid] < node_earliest_child_ts[p]:
            node_earliest_child_ts[p] = node_first_ts[nid]

    causal_overwrite_delays: list[float] = []
    for nid, created_ts, req_idx, aff_id, depth in turn_ckpts:
        c_ts = node_earliest_child_ts[nid]
        if c_ts < float("inf"):
            causal_overwrite_delays.append(max(0.0, c_ts - created_ts))
        else:
            causal_overwrite_delays.append(float("inf"))
    overwrite_arr = np.array(causal_overwrite_delays, dtype=np.float64)

    dram_absorption = {}
    for tau in ABSORPTION_WINDOWS_S:
        dram_absorption[str(int(tau))] = {
            "oracle_useful_span_le_tau": float(np.mean(spans_arr <= tau)) if len(spans_arr) else 0.0,
            "causal_superseded_within_tau": float(np.mean(overwrite_arr <= tau)) if len(overwrite_arr) else 0.0,
            "linear_superseded_within_tau": float(
                np.mean(np.array(ckpt_lifetimes_linear) <= tau)
            ) if ckpt_lifetimes_linear else 0.0,
        }

    # SWA usefulness statistics
    swa_useful_nodes = sum(1 for nid in range(1, num_nodes + 1) if node_swa_resume_uses[nid] > 0)
    swa_dead_nodes = num_nodes - swa_useful_nodes
    # Naive snapshot-per-turn SWA blocks written = sum(min(W, len(r)) for r in reqs)
    swa_snapshot_blocks_total = sum(min(swa_window_blocks, n) for n in req_total_len)

    # Full KV node lifetime classification (by access count / branching / subtree)
    # Compute full_kv lifetimes: t_last - t_first
    full_kv_lifetimes = np.array(
        [node_last_ts[nid] - node_first_ts[nid] for nid in range(1, num_nodes + 1)],
        dtype=np.float64,
    )
    full_kv_accesses = np.array(node_access_cnt[1:], dtype=np.int64)
    full_kv_one_touch_frac = float(np.mean(full_kv_accesses == 1)) if num_nodes else 0.0

    # Categorize Full KV nodes into:
    # - Shared/High-reuse (access >= 10)
    # - Medium-reuse (2 <= access < 10)
    # - One-touch dead (access == 1)
    lt_high = full_kv_lifetimes[full_kv_accesses >= 10]
    lt_med = full_kv_lifetimes[(full_kv_accesses >= 2) & (full_kv_accesses < 10)]
    lt_dead = full_kv_lifetimes[full_kv_accesses == 1]

    # Co-invalidation coupling analysis!
    # Group every node into its "branch segment" (maximal chain of nodes created by the same request or
    # sharing the same terminal affinity segment). Specifically, for each request r that added new Full KV blocks
    # AND created a turn checkpoint at end_node (and SWA boundary blocks):
    # Compare death-time spread:
    #   (1) Within-request/branch: |t_last(FullKV_block) - t_last(branch_max)| for blocks created together vs
    #       |t_last(FullKV_end_segment) - t_last(turn_ckpt)|
    #   (2) Cross-session time-adjacent: |t_last(obj_i) - t_last(obj_{i+1})| when objects from DIFFERENT sessions
    #       are written sequentially in wall-clock arrival order (what an ungrouped FTL flash block mixes!).
    # Build wall-clock write stream of (write_ts, death_ts, affinity_id, obj_type)
    # For Full KV blocks created in request r: death_ts = node_last_ts[nid]
    # For Turn Checkpoint created in request r: death_ts = max(created_ts, last_lcp_hit_ts)
    # Let's measure death-time spread inside 64 MiB logical flash erase-block windows under:
    #   (a) Arrival-order mixed placement (all types & sessions interleaved)
    #   (b) Type-separated placement (Full KV vs Linear Ckpt separated, sessions mixed)
    #   (c) Session/Branch co-invalidation grouped placement (grouped by affinity/branch death cohort)
    # Compute within-session Full-KV vs Ckpt death delta, and inter-session adjacent death delta!
    within_branch_full_vs_ckpt_gap: list[float] = []
    within_session_full_death_std: list[float] = []
    session_death_times: dict[int, list[float]] = defaultdict(list)
    wallclock_events: list[tuple[float, float, int, str]] = []  # (write_ts, death_ts, aff, kind)

    for nid in range(1, num_nodes + 1):
        aff = node_affinity[nid]
        d_ts = node_last_ts[nid]
        session_death_times[aff].append(d_ts)
        wallclock_events.append((node_first_ts[nid], d_ts, aff, "full_kv"))

    for nid, created_ts, req_idx, aff_id, depth in turn_ckpts:
        hits = [t for (h_req, t) in node_lcp_hits.get(nid, ()) if h_req > req_idx]
        ckpt_death = max(hits) if hits else created_ts
        full_death = node_last_ts[nid]
        within_branch_full_vs_ckpt_gap.append(abs(full_death - ckpt_death))
        wallclock_events.append((created_ts, ckpt_death, aff_id, "linear_ckpt"))

    for aff, dlist in session_death_times.items():
        if len(dlist) >= 4:
            arr = np.array(dlist, dtype=np.float64)
            within_session_full_death_std.append(float(np.percentile(arr, 90) - np.percentile(arr, 10)))

    # Sort wallclock events by write_ts and compute P10-P90 death-time spread in sliding windows of 64 objects
    wallclock_events.sort(key=lambda x: x[0])
    win_sz = 64
    mixed_spreads: list[float] = []
    for i in range(0, len(wallclock_events) - win_sz, win_sz):
        d = np.array([e[1] for e in wallclock_events[i:i + win_sz]], dtype=np.float64)
        mixed_spreads.append(float(np.percentile(d, 90) - np.percentile(d, 10)))

    # Type-separated spreads (Full KV only, Linear Ckpt only)
    full_only_events = [e for e in wallclock_events if e[3] == "full_kv"]
    ckpt_only_events = [e for e in wallclock_events if e[3] == "linear_ckpt"]
    full_only_spreads: list[float] = []
    for i in range(0, len(full_only_events) - win_sz, win_sz):
        d = np.array([e[1] for e in full_only_events[i:i + win_sz]], dtype=np.float64)
        full_only_spreads.append(float(np.percentile(d, 90) - np.percentile(d, 10)))
    ckpt_only_spreads: list[float] = []
    for i in range(0, len(ckpt_only_events) - win_sz, win_sz):
        d = np.array([e[1] for e in ckpt_only_events[i:i + win_sz]], dtype=np.float64)
        ckpt_only_spreads.append(float(np.percentile(d, 90) - np.percentile(d, 10)))

    # Session-grouped (co-invalidation) spreads
    by_aff = defaultdict(list)
    for e in wallclock_events:
        by_aff[e[2]].append(e[1])
    aff_grouped_spreads: list[float] = []
    for aff, dlist in by_aff.items():
        for i in range(0, len(dlist) - win_sz + 1, win_sz):
            d = np.array(dlist[i:i + win_sz], dtype=np.float64)
            aff_grouped_spreads.append(float(np.percentile(d, 90) - np.percentile(d, 10)))

    delta_arr = np.array(req_delta_len, dtype=np.float64)
    len_arr = np.array(req_total_len, dtype=np.float64)
    lcp_arr = np.array(req_lcp_len, dtype=np.float64)
    gap_arr = np.array(inter_turn_gaps_s, dtype=np.float64) if inter_turn_gaps_s else np.array([0.0])
    backstep_arr = np.array(backstep_from_prev_turn, dtype=np.float64) if backstep_from_prev_turn else np.array([0.0])

    # Sealed-boundary (L-1) checkpoint fate & DRAM absorption
    sealed_dead = sealed_1step = sealed_branch = 0
    sealed_reused_60 = sealed_reused_300 = sealed_oracle_60 = 0
    for nid, (r0, t0) in sealed_ckpt_created.items():
        hits = [t for (hr, t) in node_lcp_hits.get(nid, ()) if hr > r0]
        if not hits:
            sealed_dead += 1
            sp = 0.0
        elif len(hits) == 1 and node_child_count[nid] <= 2:
            sealed_1step += 1
            sp = max(0.0, hits[0] - t0)
        else:
            sealed_branch += 1
            sp = max(0.0, max(hits) - t0)
        if sp <= 60.0:
            sealed_oracle_60 += 1
        if hits and (hits[0] - t0) <= 60.0:
            sealed_reused_60 += 1
        if hits and (hits[0] - t0) <= 300.0:
            sealed_reused_300 += 1
    n_sealed = max(1, len(sealed_ckpt_created))
    total_nonzero_hits = max(1, resume_at_prev_endpoint + resume_at_internal_node)

    return {
        "num_requests": num_reqs,
        "unique_blocks": num_nodes,
        "total_block_accesses": total_block_accesses,
        "total_lcp_blocks": total_lcp_blocks,
        "total_new_blocks": total_new_blocks,
        "ideal_prefix_hit_rate": total_lcp_blocks / max(1, total_block_accesses),
        "avg_reuse_factor": total_block_accesses / max(1, num_nodes),
        "req_len_blocks_p50": float(np.percentile(len_arr, 50)),
        "req_len_blocks_p90": float(np.percentile(len_arr, 90)),
        "delta_blocks_p25": float(np.percentile(delta_arr, 25)),
        "delta_blocks_p50": float(np.percentile(delta_arr, 50)),
        "delta_blocks_p75": float(np.percentile(delta_arr, 75)),
        "delta_blocks_p90": float(np.percentile(delta_arr, 90)),
        "delta_blocks_mean": float(np.mean(delta_arr)),
        "inter_turn_gap_s_p50": float(np.percentile(gap_arr, 50)),
        "inter_turn_gap_s_p90": float(np.percentile(gap_arr, 90)),
        "resume_at_root": resume_at_root,
        "resume_at_prev_endpoint": resume_at_prev_endpoint,
        "resume_at_internal_node": resume_at_internal_node,
        "resume_internal_frac_of_hits": resume_at_internal_node / total_nonzero_hits,
        "internal_backstep_le1_frac": float(np.mean(backstep_arr <= 1.0)) if backstep_from_prev_turn else 0.0,
        "internal_backstep_p50": float(np.percentile(backstep_arr, 50)) if backstep_from_prev_turn else 0.0,
        "internal_backstep_p90": float(np.percentile(backstep_arr, 90)) if backstep_from_prev_turn else 0.0,
        "sealed_exact_hit_frac": sealed_exact_hits / total_nonzero_hits,
        "sealed_unique_ckpts": len(sealed_ckpt_created),
        "sealed_dead_frac": sealed_dead / n_sealed,
        "sealed_linear_1step_frac": sealed_1step / n_sealed,
        "sealed_branch_multi_frac": sealed_branch / n_sealed,
        "sealed_reused_within_60s": sealed_reused_60 / n_sealed,
        "sealed_reused_within_300s": sealed_reused_300 / n_sealed,
        "sealed_oracle_span_le_60s": sealed_oracle_60 / n_sealed,
        "internal_fallback_gap_blocks_p50": float(np.percentile(internal_fallback_gaps_blocks, 50)) if internal_fallback_gaps_blocks else 0.0,
        "internal_fallback_gap_blocks_p90": float(np.percentile(internal_fallback_gaps_blocks, 90)) if internal_fallback_gaps_blocks else 0.0,
        "unique_ckpt_nodes_k1": len(unique_ckpt_nodes_k[1]),
        "unique_ckpt_nodes_k4": len(unique_ckpt_nodes_k[4]),
        "unique_ckpt_nodes_k16": len(unique_ckpt_nodes_k[16]),
        "turn_ckpts_total": len(turn_ckpts),
        "unique_end_ckpts": len(first_end_req_for_node),
        "turn_ckpt_never_reused_frac": turn_ckpt_never_reused / max(1, len(turn_ckpts)),
        "turn_ckpt_linear_once_frac": turn_ckpt_linear_once / max(1, len(turn_ckpts)),
        "turn_ckpt_multi_or_branch_frac": turn_ckpt_multi_or_branch / max(1, len(turn_ckpts)),
        "unique_ckpt_never_reused_frac": ckpt_never_reused / max(1, len(first_end_req_for_node)),
        "unique_ckpt_linear_once_frac": ckpt_linear_single_use / max(1, len(first_end_req_for_node)),
        "unique_ckpt_multi_or_branch_frac": ckpt_branch_or_multi / max(1, len(first_end_req_for_node)),
        "dram_absorption": dram_absorption,
        "swa_useful_blocks": swa_useful_nodes,
        "swa_dead_blocks": swa_dead_nodes,
        "swa_dead_block_frac": swa_dead_nodes / max(1, num_nodes),
        "swa_snapshot_blocks_total": swa_snapshot_blocks_total,
        "swa_window_overlap_mean": float(np.mean(swa_window_overlap_ratios)) if swa_window_overlap_ratios else 0.0,
        "full_kv_one_touch_frac": full_kv_one_touch_frac,
        "lifetimes_s": {
            "full_all_p50": float(np.percentile(full_kv_lifetimes, 50)),
            "full_all_p90": float(np.percentile(full_kv_lifetimes, 90)),
            "full_high_reuse_p50": float(np.percentile(lt_high, 50)) if len(lt_high) else 0.0,
            "full_high_reuse_p90": float(np.percentile(lt_high, 90)) if len(lt_high) else 0.0,
            "full_med_reuse_p50": float(np.percentile(lt_med, 50)) if len(lt_med) else 0.0,
            "linear_chain_p50": float(np.percentile(ckpt_lifetimes_linear, 50)) if ckpt_lifetimes_linear else 0.0,
            "linear_chain_p90": float(np.percentile(ckpt_lifetimes_linear, 90)) if ckpt_lifetimes_linear else 0.0,
            "linear_branch_p50": float(np.percentile(ckpt_lifetimes_branch, 50)) if ckpt_lifetimes_branch else 0.0,
            "linear_branch_p90": float(np.percentile(ckpt_lifetimes_branch, 90)) if ckpt_lifetimes_branch else 0.0,
        },
        "coinvalidation_s": {
            "within_branch_full_vs_ckpt_p50": float(np.percentile(within_branch_full_vs_ckpt_gap, 50)) if within_branch_full_vs_ckpt_gap else 0.0,
            "within_branch_full_vs_ckpt_p90": float(np.percentile(within_branch_full_vs_ckpt_gap, 90)) if within_branch_full_vs_ckpt_gap else 0.0,
            "mixed_64obj_p10_p90_spread_median": float(np.median(mixed_spreads)) if mixed_spreads else 0.0,
            "full_only_64obj_p10_p90_spread_median": float(np.median(full_only_spreads)) if full_only_spreads else 0.0,
            "ckpt_only_64obj_p10_p90_spread_median": float(np.median(ckpt_only_spreads)) if ckpt_only_spreads else 0.0,
            "session_grouped_64obj_p10_p90_spread_median": float(np.median(aff_grouped_spreads)) if aff_grouped_spreads else 0.0,
        },
        # Save sampled arrays for CDF plotting
        "_plot_samples": {
            "full_high_reuse": np.sort(lt_high)[::max(1, len(lt_high) // 500)].tolist() if len(lt_high) else [],
            "full_med_reuse": np.sort(lt_med)[::max(1, len(lt_med) // 500)].tolist() if len(lt_med) else [],
            "linear_chain": np.sort(ckpt_lifetimes_linear)[::max(1, len(ckpt_lifetimes_linear) // 500)].tolist() if ckpt_lifetimes_linear else [],
            "linear_branch": np.sort(ckpt_lifetimes_branch)[::max(1, len(ckpt_lifetimes_branch) // 500)].tolist() if ckpt_lifetimes_branch else [],
            "mixed_spreads": mixed_spreads,
            "full_only_spreads": full_only_spreads,
            "ckpt_only_spreads": ckpt_only_spreads,
            "session_grouped_spreads": aff_grouped_spreads,
        },
    }


def compute_write_breakdown(topo: dict, model: ModelSpec, window_s: float) -> list[dict]:
    """Compute logical Host Writes under concrete naive vs oracle policies for a model."""
    rows = []
    GiB = 1024.0 ** 3
    served_tokens = topo["total_block_accesses"] * model.block_tokens
    new_tokens = topo["total_new_blocks"] * model.block_tokens
    # Reference 1 TiB SSD logical capacity for DWPD illustration (6h -> 4x per day)
    ref_ssd_gib = 1024.0
    days = window_s / 86400.0

    def add_row(policy: str, full_b: float, swa_b: float, lin_b: float):
        tot_b = full_b + swa_b + lin_b
        tot_gib = tot_b / GiB
        rows.append({
            "model": model.name,
            "arch_family": model.arch_family,
            "policy": policy,
            "full_kv_gib": full_b / GiB,
            "swa_kv_gib": swa_b / GiB,
            "linear_ckpt_gib": lin_b / GiB,
            "total_gib": tot_gib,
            "linear_share": lin_b / max(1.0, tot_b),
            "swa_share": swa_b / max(1.0, tot_b),
            "full_share": full_b / max(1.0, tot_b),
            "kib_per_served_tok": (tot_b / 1024.0) / max(1, served_tokens),
            "kib_per_new_tok": (tot_b / 1024.0) / max(1, new_tokens),
            "dwpd_at_1tib_ssd": (tot_gib / ref_ssd_gib) / days,
        })

    full_unique_b = topo["unique_blocks"] * model.full_kv_bytes_per_block

    if model.arch_family == "pure_full":
        add_row("Dedup-FullKV", full_unique_b, 0.0, 0.0)
    elif model.arch_family == "full_linear":
        add_row("PerTurn-Ckpt", full_unique_b, 0.0, topo["turn_ckpts_total"] * model.checkpoint_bytes)
        add_row("Every16Blk-Ckpt", full_unique_b, 0.0, topo["unique_ckpt_nodes_k16"] * model.checkpoint_bytes)
        add_row("Every4Blk-Ckpt", full_unique_b, 0.0, topo["unique_ckpt_nodes_k4"] * model.checkpoint_bytes)
        add_row("Every1Blk-Ckpt", full_unique_b, 0.0, topo["unique_ckpt_nodes_k1"] * model.checkpoint_bytes)
        # Branch-only oracle: only persist checkpoints that are actually reused >=2x or branched
        branch_ckpts = int(round(topo["unique_end_ckpts"] * topo["unique_ckpt_multi_or_branch_frac"]))
        add_row("BranchOnly-Ckpt-Oracle", full_unique_b, 0.0, branch_ckpts * model.checkpoint_bytes)
    elif model.arch_family == "full_swa":
        swa_snap_b = topo["swa_snapshot_blocks_total"] * model.swa_kv_bytes_per_block
        swa_dedup_all_b = topo["unique_blocks"] * model.swa_kv_bytes_per_block
        swa_useful_b = topo["swa_useful_blocks"] * model.swa_kv_bytes_per_block
        add_row("Snapshot-PerTurn-SWA", full_unique_b, swa_snap_b, 0.0)
        add_row("Dedup-AllBlocks-SWA", full_unique_b, swa_dedup_all_b, 0.0)
        add_row("UsefulBoundary-SWA-Oracle", full_unique_b, swa_useful_b, 0.0)
        add_row("BoundedReplay-NoSWA (Approx)", full_unique_b, 0.0, 0.0)
    elif model.arch_family == "full_swa_linear":
        swa_dedup_all_b = topo["unique_blocks"] * model.swa_kv_bytes_per_block
        swa_useful_b = topo["swa_useful_blocks"] * model.swa_kv_bytes_per_block
        add_row("PerTurn-Ckpt+DedupSWA", full_unique_b, swa_dedup_all_b, topo["turn_ckpts_total"] * model.checkpoint_bytes)
        add_row("Every4Blk-Ckpt+DedupSWA", full_unique_b, swa_dedup_all_b, topo["unique_ckpt_nodes_k4"] * model.checkpoint_bytes)
        branch_ckpts = int(round(topo["unique_end_ckpts"] * topo["unique_ckpt_multi_or_branch_frac"]))
        add_row("Oracle-Boundary+Branch", full_unique_b, swa_useful_b, branch_ckpts * model.checkpoint_bytes)

    return rows


def setup_plot_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })


def plot_figures(all_topo: dict, write_rows: list[dict], workloads: dict[str, WorkloadSpec], fig_dir: Path):
    setup_plot_style()
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Palette (harmonious publication colors)
    C_FULL = "#4C6A92"      # Slate blue
    C_LIN = "#C85A53"       # Terracotta red
    C_SWA = "#7E6BA8"       # Mist lavender purple
    C_GREEN = "#4F8F6F"     # Sage green
    C_GOLD = "#D99B38"      # Amber gold
    C_GRAY = "#8C929A"      # Neutral gray

    # -------------------------------------------------------------------------
    # Figure B1: Logical Host Writes (GiB) across 4 workloads & 3 real models
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel (a): Grouped stacked bars on agent_coding & agent_chat_mixed showing Full vs Linear vs SWA
    ax = axes[0]
    w_focus = "agent_coding"
    w_rows = [r for r in write_rows if r["workload"] == w_focus]
    bars_spec = [
        ("Qwen3-30B\nPure Full", "qwen3_30b_a3b", "Dedup-FullKV"),
        ("Qwen3.6\nPer-Turn", "qwen36_35b_a3b", "PerTurn-Ckpt"),
        ("Qwen3.6\nEvery 4 Blk", "qwen36_35b_a3b", "Every4Blk-Ckpt"),
        ("Qwen3.6\nBranch\nOracle", "qwen36_35b_a3b", "BranchOnly-Ckpt-Oracle"),
        ("Gemma-4\nDedup All\nSWA", "gemma4_26b_a4b", "Dedup-AllBlocks-SWA"),
        ("Gemma-4\nSnap/Turn\nSWA", "gemma4_26b_a4b", "Snapshot-PerTurn-SWA"),
        ("Gemma-4\nBoundary\nOracle", "gemma4_26b_a4b", "UsefulBoundary-SWA-Oracle"),
    ]
    x = np.arange(len(bars_spec))
    full_vals, lin_vals, swa_vals = [], [], []
    for _, mname, pname in bars_spec:
        match = [r for r in w_rows if r["model"] == mname and r["policy"] == pname][0]
        full_vals.append(match["full_kv_gib"])
        lin_vals.append(match["linear_ckpt_gib"])
        swa_vals.append(match["swa_kv_gib"])
    full_vals = np.array(full_vals)
    lin_vals = np.array(lin_vals)
    swa_vals = np.array(swa_vals)

    w_bar = 0.58
    ax.bar(x, full_vals, w_bar, label="Full Attention KV", color=C_FULL)
    ax.bar(x, lin_vals, w_bar, bottom=full_vals, label="Linear/SSM Ckpt", color=C_LIN)
    ax.bar(x, swa_vals, w_bar, bottom=full_vals + lin_vals, label="SWA KV", color=C_SWA)
    totals = full_vals + lin_vals + swa_vals
    for xi, tot in zip(x, totals):
        ax.text(xi, tot + max(totals) * 0.018, f"{tot:,.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in bars_spec], fontsize=7.8)
    ax.set_ylabel("Logical Host Writes in 6h (GiB)")
    ax.set_title("(a) Host Write Breakdown on Agent-Coding (9,085 reqs)")
    ax.set_ylim(0, max(totals) * 1.15)
    ax.legend(frameon=False, loc="upper left")

    # Panel (b): Normalized Host Writes (KiB / served token) across ALL 4 workloads
    ax = axes[1]
    w_labels = [workloads[w].label for w in PRIMARY_WORKLOADS]
    xw = np.arange(len(PRIMARY_WORKLOADS))
    series = [
        ("Qwen3-30B Pure Full", "qwen3_30b_a3b", "Dedup-FullKV", C_FULL),
        ("Qwen3.6 Per-Turn Ckpt", "qwen36_35b_a3b", "PerTurn-Ckpt", C_LIN),
        ("Qwen3.6 Every-4-Blk Ckpt", "qwen36_35b_a3b", "Every4Blk-Ckpt", C_GOLD),
        ("Gemma-4 Dedup-All SWA", "gemma4_26b_a4b", "Dedup-AllBlocks-SWA", C_SWA),
    ]
    bw = 0.19
    for si, (lbl, mname, pname, col) in enumerate(series):
        vals = [
            [r for r in write_rows if r["workload"] == w and r["model"] == mname and r["policy"] == pname][0]["kib_per_served_tok"]
            for w in PRIMARY_WORKLOADS
        ]
        ax.bar(xw + (si - 1.5) * bw, vals, bw, label=lbl, color=col)
    ax.set_xticks(xw)
    ax.set_xticklabels(w_labels, fontsize=8.2, rotation=12)
    ax.set_ylabel("Logical Writes per Served Token (KiB/tok)")
    ax.set_title("(b) Normalized Write Intensity Across Workloads")
    ax.legend(frameon=False, loc="upper left", fontsize=7.6)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_b1_write_breakdown.pdf")
    fig.savefig(fig_dir / "fig_b1_write_breakdown.png")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure B2: Checkpoint Evolution Taxonomy & DRAM Absorption Curve
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.9))

    # Panel (a): Per-turn checkpoint fate across 4 workloads
    ax = axes[0]
    xw = np.arange(len(PRIMARY_WORKLOADS))
    never_r = np.array([all_topo[w]["turn_ckpt_never_reused_frac"] * 100 for w in PRIMARY_WORKLOADS])
    lin_once = np.array([all_topo[w]["turn_ckpt_linear_once_frac"] * 100 for w in PRIMARY_WORKLOADS])
    branch_m = np.array([all_topo[w]["turn_ckpt_multi_or_branch_frac"] * 100 for w in PRIMARY_WORKLOADS])

    ax.bar(xw, never_r, 0.52, label="Never Reused (Leaf / Dead)", color=C_GRAY)
    ax.bar(xw, lin_once, 0.52, bottom=never_r, label="Linear 1-Step Only (Superseded)", color=C_GOLD)
    ax.bar(xw, branch_m, 0.52, bottom=never_r + lin_once, label="Branch / Multi-Revisit Anchor", color=C_GREEN)
    for i in range(len(PRIMARY_WORKLOADS)):
        ax.text(i, never_r[i] / 2, f"{never_r[i]:.1f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        ax.text(i, never_r[i] + lin_once[i] / 2, f"{lin_once[i]:.1f}%", ha="center", va="center", color="black", fontsize=8, fontweight="bold")
        if branch_m[i] >= 5:
            ax.text(i, never_r[i] + lin_once[i] + branch_m[i] / 2, f"{branch_m[i]:.1f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    ax.set_xticks(xw)
    ax.set_xticklabels(w_labels, fontsize=8.4)
    ax.set_ylabel("Share of Per-Turn Checkpoints (%)")
    ax.set_ylim(0, 108)
    ax.set_title("(a) Fate of Per-Turn Recurrent Checkpoints")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.8)

    # Panel (b): DRAM Absorption Curves (Causal Overwrite vs Oracle Expiration)
    ax = axes[1]
    taus = np.array(ABSORPTION_WINDOWS_S)
    w_colors = [C_FULL, C_LIN, C_SWA, C_GREEN]
    for w, col in zip(PRIMARY_WORKLOADS, w_colors):
        causal_y = [all_topo[w]["dram_absorption"][str(int(t))]["causal_superseded_within_tau"] * 100 for t in taus]
        oracle_y = [all_topo[w]["dram_absorption"][str(int(t))]["oracle_useful_span_le_tau"] * 100 for t in taus]
        ax.plot(taus, causal_y, marker="o", ms=4, lw=1.8, color=col, label=f"{workloads[w].label} (Causal Overwrite)")
        ax.plot(taus, oracle_y, linestyle="--", lw=1.2, alpha=0.65, color=col)
    ax.set_xscale("log")
    ax.set_xticks([5, 15, 30, 60, 120, 300, 600, 1800, 3600])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("DRAM Residency / Write-Behind Delay τ (seconds)")
    ax.set_ylabel("Absorbed Checkpoints (%)")
    ax.set_ylim(0, 105)
    ax.set_title("(b) DRAM Absorption: Solid=Causal Overwrite, Dashed=Oracle")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.5)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_b2_checkpoint_evolution_dram_absorption.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig_b2_checkpoint_evolution_dram_absorption.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure B3: Lifetime Heterogeneity & Co-Invalidation Coupling
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.8))

    # Panel (a): Lifetime CDF on agent_chat_mixed
    ax = axes[0]
    samp = all_topo["agent_chat_mixed"]["_plot_samples"]
    cdf_series = [
        ("Linear 1-Step Ckpt", samp["linear_chain"], C_LIN, "-"),
        ("Linear Branch Anchor", samp["linear_branch"], C_GOLD, "-"),
        ("Full KV (Med Reuse 2–9×)", samp["full_med_reuse"], C_SWA, "--"),
        ("Full KV (High Reuse ≥10×)", samp["full_high_reuse"], C_FULL, "-"),
    ]
    for lbl, arr, col, ls in cdf_series:
        if len(arr) > 1:
            xs = np.maximum(0.5, np.array(arr, dtype=np.float64))
            ys = np.linspace(0, 100, len(xs))
            ax.plot(xs, ys, label=lbl, color=col, ls=ls, lw=1.9)
    ax.set_xscale("log")
    ax.set_xlabel("Active Object Lifetime (seconds, log scale)")
    ax.set_ylabel("CDF (%)")
    ax.set_title("(a) Lifetime Divergence on Agent+Chat-Mixed")
    ax.legend(frameon=False, loc="lower right", fontsize=8.0)

    # Panel (b): Death-time P10-P90 spread inside 64-object write windows
    ax = axes[1]
    xw = np.arange(len(PRIMARY_WORKLOADS))
    m_sp = [all_topo[w]["coinvalidation_s"]["mixed_64obj_p10_p90_spread_median"] for w in PRIMARY_WORKLOADS]
    f_sp = [all_topo[w]["coinvalidation_s"]["full_only_64obj_p10_p90_spread_median"] for w in PRIMARY_WORKLOADS]
    c_sp = [all_topo[w]["coinvalidation_s"]["ckpt_only_64obj_p10_p90_spread_median"] for w in PRIMARY_WORKLOADS]
    s_sp = [all_topo[w]["coinvalidation_s"]["session_grouped_64obj_p10_p90_spread_median"] for w in PRIMARY_WORKLOADS]
    bw = 0.20
    ax.bar(xw - 1.5 * bw, m_sp, bw, label="Arrival-Mixed (All)", color=C_LIN)
    ax.bar(xw - 0.5 * bw, f_sp, bw, label="Type-Split (Full Only)", color=C_FULL)
    ax.bar(xw + 0.5 * bw, c_sp, bw, label="Type-Split (Ckpt Only)", color=C_GOLD)
    ax.bar(xw + 1.5 * bw, s_sp, bw, label="Session Co-Invalidation", color=C_GREEN)
    ax.set_xticks(xw)
    ax.set_xticklabels(w_labels, fontsize=8.2)
    ax.set_ylabel("Median P10–P90 Death Spread (s)")
    ax.set_title("(b) Erase-Block Death-Time Spread (Lower = Less GC)")
    ax.legend(frameon=False, loc="upper left", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_b3_lifetime_coinvalidation.pdf")
    fig.savefig(fig_dir / "fig_b3_lifetime_coinvalidation.png")
    plt.close(fig)


def main():
    models, workloads = load_config(ROOT / "configs/models.yaml")
    out_dir = ROOT / "results/phaseB"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = ROOT / "results/figures"

    all_topo: dict[str, dict] = {}
    write_rows: list[dict] = []
    evo_rows: list[dict] = []
    coinv_rows: list[dict] = []

    for wname in PRIMARY_WORKLOADS:
        wspec = workloads[wname]
        print(f"[Phase B] Loading {wname} ({wspec.path}) ...")
        reqs = load_trace(wspec.path)
        topo = analyze_trace_topology(reqs, swa_window_blocks=4)
        all_topo[wname] = topo

        evo_rows.append({
            "workload": wname,
            "requests": topo["num_requests"],
            "unique_blocks": topo["unique_blocks"],
            "ideal_prefix_hit_rate": round(topo["ideal_prefix_hit_rate"], 4),
            "delta_blocks_p50": topo["delta_blocks_p50"],
            "delta_blocks_p90": topo["delta_blocks_p90"],
            "inter_turn_gap_s_p50": round(topo["inter_turn_gap_s_p50"], 2),
            "inter_turn_gap_s_p90": round(topo["inter_turn_gap_s_p90"], 2),
            "resume_internal_frac_of_hits": round(topo["resume_internal_frac_of_hits"], 4),
            "internal_backstep_le1_frac": round(topo["internal_backstep_le1_frac"], 4),
            "sealed_exact_hit_frac": round(topo["sealed_exact_hit_frac"], 4),
            "sealed_dead_frac": round(topo["sealed_dead_frac"], 4),
            "sealed_linear_1step_frac": round(topo["sealed_linear_1step_frac"], 4),
            "sealed_branch_multi_frac": round(topo["sealed_branch_multi_frac"], 4),
            "sealed_reused_within_60s": round(topo["sealed_reused_within_60s"], 4),
            "sealed_oracle_span_le_60s": round(topo["sealed_oracle_span_le_60s"], 4),
            "internal_fallback_gap_p50": topo["internal_fallback_gap_blocks_p50"],
            "turn_ckpt_never_reused_frac": round(topo["turn_ckpt_never_reused_frac"], 4),
            "turn_ckpt_linear_once_frac": round(topo["turn_ckpt_linear_once_frac"], 4),
            "turn_ckpt_multi_or_branch_frac": round(topo["turn_ckpt_multi_or_branch_frac"], 4),
            "dram_causal_absorb_60s": round(topo["dram_absorption"]["60"]["causal_superseded_within_tau"], 4),
            "dram_causal_absorb_300s": round(topo["dram_absorption"]["300"]["causal_superseded_within_tau"], 4),
            "dram_oracle_absorb_60s": round(topo["dram_absorption"]["60"]["oracle_useful_span_le_tau"], 4),
            "swa_dead_block_frac": round(topo["swa_dead_block_frac"], 4),
            "swa_window_overlap_mean": round(topo["swa_window_overlap_mean"], 4),
            "full_kv_one_touch_frac": round(topo["full_kv_one_touch_frac"], 4),
        })

        coinv_rows.append({
            "workload": wname,
            **{k: round(v, 2) for k, v in topo["lifetimes_s"].items()},
            **{k: round(v, 2) for k, v in topo["coinvalidation_s"].items()},
        })

        for mname in MODEL_NAMES:
            mspec = models[mname]
            for r in compute_write_breakdown(topo, mspec, wspec.window_seconds):
                r["workload"] = wname
                write_rows.append(r)

    # Save CSVs
    def dump_csv(path: Path, rows: list[dict]):
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    dump_csv(out_dir / "write_breakdown.csv", write_rows)
    dump_csv(out_dir / "state_evolution.csv", evo_rows)
    dump_csv(out_dir / "coinvalidation.csv", coinv_rows)

    # Save compact summary.json without raw plot sample arrays
    clean_topo = {
        w: {k: v for k, v in d.items() if k != "_plot_samples"}
        for w, d in all_topo.items()
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump({"topology": clean_topo, "write_breakdown": write_rows}, f, indent=2)

    plot_figures(all_topo, write_rows, workloads, fig_dir)
    print("[Phase B] Done! Results saved to results/phaseB/ and results/figures/")

    # Print concise highlights
    print("\n=== State Evolution Summary ===")
    for r in evo_rows:
        print(
            f"{r['workload']:20s} | hit={r['ideal_prefix_hit_rate']:.3f} | "
            f"delta_p50={r['delta_blocks_p50']:4.1f}blk | gap_p50={r['inter_turn_gap_s_p50']:5.1f}s | "
            f"ckpt(dead={r['turn_ckpt_never_reused_frac']:.2%}, 1step={r['turn_ckpt_linear_once_frac']:.2%}, branch={r['turn_ckpt_multi_or_branch_frac']:.2%}) | "
            f"DRAM60s_causal={r['dram_causal_absorb_60s']:.2%} | SWA_dead={r['swa_dead_block_frac']:.2%}"
        )
    print("\n=== Write Breakdown (GiB in 6h) on agent_coding & agent_chat_mixed ===")
    for w in ("agent_coding", "agent_chat_mixed"):
        print(f"--- {w} ---")
        for r in write_rows:
            if r["workload"] == w:
                print(
                    f"  {r['model']:20s} | {r['policy']:28s} | tot={r['total_gib']:8.1f} GiB "
                    f"(Full={r['full_kv_gib']:6.1f}, SWA={r['swa_kv_gib']:6.1f}, Lin={r['linear_ckpt_gib']:7.1f}) | "
                    f"KiB/tok={r['kib_per_served_tok']:.3f}"
                )


if __name__ == "__main__":
    main()

"""Independent Mosaic workload builder from public corpora under /Tan/dataset/.

Reads public raw traces directly from:
  - /Tan/dataset/weka-256k/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl
  - /Tan/dataset/servegen/d70c8b2d5bc45f4b60a146fbc43dc5523f871c8b/data/conversations/conversations_hashed.json

Generates Mosaic's private 256-token-block JSONL workloads into:
  - datasets/workloads/*.jsonl (gitignored)
  - datasets/manifests/*.json  (tracked provenance manifests)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import struct

ROOT = Path(__file__).resolve().parents[1]
WEKA_RAW = Path("/Tan/dataset/weka-256k/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl")
SERVEGEN_RAW = Path("/Tan/dataset/servegen/d70c8b2d5bc45f4b60a146fbc43dc5523f871c8b/data/conversations/conversations_hashed.json")

OUT_WORKLOADS = ROOT / "datasets" / "workloads"
OUT_MANIFESTS = ROOT / "datasets" / "manifests"

BLOCK_TOKENS = 256
WEKA_RAW_BLOCK_TOKENS = 64
GROUP_FACTOR = BLOCK_TOKENS // WEKA_RAW_BLOCK_TOKENS  # 4 raw 64-tok blocks -> 1 256-tok block
WINDOW_SECONDS = 21600.0  # 6 hours


def _hash64(data: bytes) -> int:
    digest = hashlib.blake2b(data, digest_size=8).digest()
    return struct.unpack("<Q", digest)[0]


def _reblock_weka_session(sess_obj: dict) -> tuple[str, bool, list[tuple[float, tuple[int, ...]]]]:
    """Convert one Weka 64-token-block session into 256-token-block chained prefix hashes."""
    sid = str(sess_obj["id"])
    reqs_raw = sess_obj.get("requests", [])
    has_subagent = any(r.get("type") == "s" for r in reqs_raw) and any(r.get("type") != "s" for r in reqs_raw)
    if not has_subagent:
        # Also detect multi-model or branching subagent sessions
        has_subagent = len(sess_obj.get("models", [])) > 1 or len(reqs_raw) >= 40
    sid_bytes = sid.encode("utf-8")
    out: list[tuple[float, tuple[int, ...]]] = []
    for r in reqs_raw:
        h64 = r.get("hash_ids")
        if not h64:
            continue
        t_rel = float(r.get("t", 0.0))
        # Group every 4 consecutive 64-token hashes into one 256-token block (including trailing partial block!)
        blocks: list[int] = []
        prev_h = _hash64(b"weka:" + sid_bytes)
        for i in range(0, len(h64), GROUP_FACTOR):
            chunk = h64[i:i + GROUP_FACTOR]
            payload = struct.pack("<Q", prev_h) + b"," + ",".join(str(x) for x in chunk).encode("ascii")
            bh = _hash64(payload)
            blocks.append(bh)
            prev_h = bh
        if blocks:
            out.append((t_rel, tuple(blocks)))
    return sid, has_subagent, out


def _load_weka_sessions() -> list[tuple[str, bool, list[tuple[float, tuple[int, ...]]]]]:
    sessions = []
    with open(WEKA_RAW, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            sid, has_sub, reqs = _reblock_weka_session(obj)
            if len(reqs) >= 2:
                sessions.append((sid, has_sub, reqs))
    return sessions


def _load_servegen_chats(max_convs: int = 4000) -> list[list[tuple[float, tuple[int, ...]]]]:
    with open(SERVEGEN_RAW, "r", encoding="utf-8") as f:
        raw = json.load(f)
    chats: list[list[tuple[float, tuple[int, ...]]]] = []
    for cid, conv in enumerate(raw):
        if len(chats) >= max_convs:
            break
        if not isinstance(conv, list) or len(conv) < 2:
            continue
        t0 = float(conv[0].get("timestamp", 0.0))
        prefix_tokens: list[int] = []
        turns: list[tuple[float, tuple[int, ...]]] = []
        for turn in conv:
            in_toks = turn.get("input_tokens") or []
            out_toks = turn.get("output_tokens") or []
            ts_rel = max(0.0, float(turn.get("timestamp", t0)) - t0)
            cur_prompt = prefix_tokens + list(in_toks)
            if not cur_prompt:
                continue
            # Hash into 256-token chained blocks (including final block)
            blocks: list[int] = []
            prev_h = _hash64(f"servegen:{cid}".encode("ascii"))
            for i in range(0, len(cur_prompt), BLOCK_TOKENS):
                chunk = cur_prompt[i:i + BLOCK_TOKENS]
                payload = struct.pack("<Q", prev_h) + struct.pack(f"<{len(chunk)}I", *(t & 0xFFFFFFFF for t in chunk))
                bh = _hash64(payload)
                blocks.append(bh)
                prev_h = bh
            turns.append((ts_rel, tuple(blocks)))
            prefix_tokens = cur_prompt + list(out_toks)
        if len(turns) >= 2:
            chats.append(turns)
    return chats


def _assemble_workload(
    name: str,
    description: str,
    seed: int,
    weka_subset: list[tuple[str, bool, list[tuple[float, tuple[int, ...]]]]],
    chat_subset: list[list[tuple[float, tuple[int, ...]]]],
) -> dict:
    rng = random.Random(seed)
    events: list[tuple[int, int, tuple[int, ...], bool]] = []  # (ts_ns, aff_id, hash_ids, is_agent)
    aff_counter = 1

    # Place sessions uniformly across the 6h window while preserving authentic intra-session deltas
    for sid, _, reqs in weka_subset:
        dur = reqs[-1][0] - reqs[0][0]
        max_start = max(1.0, WINDOW_SECONDS - min(dur, WINDOW_SECONDS * 0.85))
        start_s = rng.uniform(0.0, max_start)
        t_base = reqs[0][0]
        aff = aff_counter
        aff_counter += 1
        for t_rel, h_ids in reqs:
            ts_s = start_s + (t_rel - t_base)
            if ts_s <= WINDOW_SECONDS:
                events.append((int(ts_s * 1e9), aff, h_ids, True))

    for turns in chat_subset:
        dur = turns[-1][0] - turns[0][0]
        max_start = max(1.0, WINDOW_SECONDS - min(dur, WINDOW_SECONDS * 0.85))
        start_s = rng.uniform(0.0, max_start)
        t_base = turns[0][0]
        aff = aff_counter
        aff_counter += 1
        for t_rel, h_ids in turns:
            ts_s = start_s + (t_rel - t_base)
            if ts_s <= WINDOW_SECONDS:
                events.append((int(ts_s * 1e9), aff, h_ids, False))

    events.sort(key=lambda x: (x[0], x[1]))

    OUT_WORKLOADS.mkdir(parents=True, exist_ok=True)
    OUT_MANIFESTS.mkdir(parents=True, exist_ok=True)
    out_jsonl = OUT_WORKLOADS / f"{name}.jsonl"
    h_sha = hashlib.sha256()

    agent_reqs = chat_reqs = agent_blks = chat_blks = 0
    unique_blks: set[int] = set()

    with open(out_jsonl, "w", encoding="utf-8") as f:
        for req_idx, (ts_ns, aff, h_ids, is_agent) in enumerate(events, start=1):
            rec = {
                "timestamp_ns": ts_ns,
                "request_id": req_idx,
                "affinity_id": aff,
                "hash_ids": list(h_ids),
            }
            line = json.dumps(rec, separators=(",", ":")) + "\n"
            f.write(line)
            h_sha.update(line.encode("utf-8"))
            n = len(h_ids)
            if is_agent:
                agent_reqs += 1
                agent_blks += n
            else:
                chat_reqs += 1
                chat_blks += n
            unique_blks.update(h_ids)

    tot_blks = agent_blks + chat_blks
    manifest = {
        "schema_version": 1,
        "name": name,
        "description": description,
        "format": "mosaic-prefix-jsonl-v1",
        "tokens_per_block": BLOCK_TOKENS,
        "window_seconds": WINDOW_SECONDS,
        "seed": seed,
        "sha256": h_sha.hexdigest(),
        "stats": {
            "requests": len(events),
            "agent_requests": agent_reqs,
            "chat_requests": chat_reqs,
            "total_block_accesses": tot_blks,
            "agent_block_accesses": agent_blks,
            "chat_block_accesses": chat_blks,
            "unique_blocks": len(unique_blks),
            "avg_reuse_factor": round(tot_blks / max(1, len(unique_blks)), 3),
            "weka_sessions": len(weka_subset),
            "chat_conversations": len(chat_subset),
        },
        "sources": {
            "weka": str(WEKA_RAW),
            "servegen": str(SERVEGEN_RAW) if chat_subset else None,
        },
    }
    with open(OUT_MANIFESTS / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    return manifest


def main():
    print(f"[build_workloads] Loading public Weka corpus from {WEKA_RAW} ...", flush=True)
    weka_all = _load_weka_sessions()
    print(f"  Loaded {len(weka_all)} Weka sessions.", flush=True)

    print(f"[build_workloads] Loading public ServeGen corpus from {SERVEGEN_RAW} ...", flush=True)
    chats_all = _load_servegen_chats(max_convs=3200)
    print(f"  Loaded {len(chats_all)} ServeGen multi-turn conversations.", flush=True)

    # Deterministic disjoint split: reserve 80 sessions strictly for agent_blind_holdout!
    rng = random.Random(20261210)
    idx_all = list(range(len(weka_all)))
    rng.shuffle(idx_all)
    holdout_idx = set(idx_all[:80])
    calib_idx = set(idx_all[80:120])
    pool_idx = idx_all[120:]

    weka_holdout = [weka_all[i] for i in sorted(holdout_idx)]
    weka_calib = [weka_all[i] for i in sorted(calib_idx)]
    weka_pool = [weka_all[i] for i in pool_idx]
    weka_pool_sub = [s for s in weka_pool if s[1]]

    specs = [
        ("agent_coding", "Mosaic Workload 1: Pure Agentic Coding (80 Weka sessions, 6h)", 2001, weka_pool[:80], []),
        ("agent_subagent", "Mosaic Workload 2: High-Fanout Multi-Agent (60 Weka subagent sessions, 6h)", 2003, weka_pool_sub[:60], []),
        ("agent_chat_mixed", "Mosaic Workload 3: Mixed Agentic + Chat (60 Weka + 1,200 ServeGen, 6h)", 2002, weka_pool[80:140], chats_all[:1200]),
        ("agent_chat_balanced", "Mosaic Workload 4: Balanced Agent + Chat (8 Weka + 1,333 ServeGen, 6h)", 2004, weka_pool[140:148], chats_all[1200:2533]),
        ("agent_calib", "Mosaic Calibration Split (40 disjoint Weka + 250 ServeGen, 6h)", 1001, weka_calib, chats_all[2533:2783]),
        ("agent_blind_holdout", "Mosaic Strictly Untouched Blind Holdout (80 zero-overlap Weka sessions, 6h)", 9001, weka_holdout, []),
    ]
    for name, desc, seed, w_sub, c_sub in specs:
        m = _assemble_workload(name, desc, seed, w_sub, c_sub)
        st = m["stats"]
        print(
            f"  Built {name:20s}: reqs={st['requests']:5d}, unique_blks={st['unique_blocks']:6d}, "
            f"reuse={st['avg_reuse_factor']:5.2f}x",
            flush=True,
        )
    print("[build_workloads] Done! All workloads are self-contained under Mosaic/datasets/.", flush=True)


if __name__ == "__main__":
    main()

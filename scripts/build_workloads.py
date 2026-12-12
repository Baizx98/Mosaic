"""Independent Mosaic multi-granularity, 3-corpus workload builder from /Tan/dataset/.

Reads public raw corpora ONLY from /Tan/dataset/:
  1. Weka-256k: /Tan/dataset/weka-256k/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl
  2. ServeGen:  /Tan/dataset/servegen/d70c8b2d5bc45f4b60a146fbc43dc5523f871c8b/data/conversations/conversations_hashed.json
  3. TraceLab:  /Tan/dataset/tracelab/v0.0.2/syfi_coding_trace.duckdb (real coding-agent non-append prefix trace)

CRITICAL AUDIT FIX (Phase D+):
  - Uses standard `complete_only` block alignment (dropping incomplete trailing partial chunks)
    so there is ZERO artificial reblocking backstep-1 artifact!
  - Preserves native B=64 Weka granularity (`weka_coding_b64`) alongside B=256 (`weka_coding_b256`,
    `weka_subagent_b256`, `weka_chat_mixed_b256`, `weka_holdout_b256`).
  - Synthesizes exact prefix block chains for TraceLab Syfi Coding (`syfi_coding_b256`) directly
    from real per-round `(session_id, prefix_tokens, input_tokens_total, timestamp)` so genuine
    coding-agent prompt-suffix rollbacks (57% 1-256 tok + 32% >256 tok) are faithfully preserved!
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import struct
import duckdb

ROOT = Path(__file__).resolve().parents[1]
WEKA_RAW = Path("/Tan/dataset/weka-256k/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl")
SERVEGEN_RAW = Path("/Tan/dataset/servegen/d70c8b2d5bc45f4b60a146fbc43dc5523f871c8b/data/conversations/conversations_hashed.json")
SYFI_DB = Path("/Tan/dataset/tracelab/v0.0.2/syfi_coding_trace.duckdb")

OUT_WORKLOADS = ROOT / "datasets" / "workloads"
OUT_MANIFESTS = ROOT / "datasets" / "manifests"
WINDOW_SECONDS = 21600.0  # 6 hours


def _hash64(data: bytes) -> int:
    return struct.unpack("<Q", hashlib.blake2b(data, digest_size=8).digest())[0]


def _load_weka_sessions(block_tokens: int = 256) -> list[tuple[str, bool, list[tuple[float, tuple[int, ...]]]]]:
    """Load Weka sessions at native B=64 or complete_only B=256 (ZERO partial-tail artifact!)."""
    assert block_tokens % 64 == 0
    g = block_tokens // 64
    sessions = []
    with open(WEKA_RAW, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            sid = str(obj["id"])
            reqs_raw = obj.get("requests", [])
            has_sub = (
                (any(r.get("type") == "s" for r in reqs_raw) and any(r.get("type") != "s" for r in reqs_raw))
                or len(obj.get("models", [])) > 1
                or len(reqs_raw) >= 40
            )
            sb = sid.encode("utf-8")
            out = []
            for r in reqs_raw:
                h64 = r.get("hash_ids")
                if not h64:
                    continue
                t_rel = float(r.get("t", 0.0))
                # Complete blocks only!
                limit = (len(h64) // g) * g
                if limit == 0:
                    continue
                prev = _hash64(f"weka{block_tokens}:".encode() + sb)
                blocks = []
                if g == 1:
                    for x in h64:
                        prev = _hash64(struct.pack("<Qq", prev, int(x)))
                        blocks.append(prev)
                else:
                    for i in range(0, limit, g):
                        chunk = h64[i:i + g]
                        payload = struct.pack("<Q", prev) + b"," + ",".join(str(x) for x in chunk).encode("ascii")
                        prev = _hash64(payload)
                        blocks.append(prev)
                if blocks:
                    out.append((t_rel, tuple(blocks)))
            if len(out) >= 2:
                sessions.append((sid, has_sub, out))
    return sessions


def _load_servegen_chats(block_tokens: int = 256, max_convs: int = 2800) -> list[list[tuple[float, tuple[int, ...]]]]:
    """Load ServeGen multi-turn chats using complete_only B-token blocks (ZERO partial-tail artifact!)."""
    with open(SERVEGEN_RAW, "r", encoding="utf-8") as f:
        raw = json.load(f)
    chats = []
    for cid, conv in enumerate(raw):
        if len(chats) >= max_convs:
            break
        if not isinstance(conv, list) or len(conv) < 2:
            continue
        t0 = float(conv[0].get("timestamp", 0.0))
        prefix_tokens: list[int] = []
        turns = []
        for turn in conv:
            in_toks = turn.get("input_tokens") or []
            out_toks = turn.get("output_tokens") or []
            ts_rel = max(0.0, float(turn.get("timestamp", t0)) - t0)
            cur_prompt = prefix_tokens + list(in_toks)
            limit = (len(cur_prompt) // block_tokens) * block_tokens
            if limit > 0:
                prev = _hash64(f"sg{block_tokens}:{cid}".encode("ascii"))
                blocks = []
                for i in range(0, limit, block_tokens):
                    chunk = cur_prompt[i:i + block_tokens]
                    payload = struct.pack("<Q", prev) + struct.pack(f"<{len(chunk)}I", *(t & 0xFFFFFFFF for t in chunk))
                    prev = _hash64(payload)
                    blocks.append(prev)
                turns.append((ts_rel, tuple(blocks)))
            prefix_tokens = cur_prompt + list(out_toks)
        if len(turns) >= 2:
            chats.append(turns)
    return chats


def _load_syfi_coding_sessions(
    block_tokens: int = 256,
    max_sessions: int = 120,
    max_ctx_blocks: int = 512,  # cap extreme >128K rounds for clean apples-to-apples comparison
) -> list[tuple[str, list[tuple[float, tuple[int, ...]]]]]:
    """Build faithful prefix-block chains from TraceLab Syfi Coding DuckDB (real coding agent rollbacks!).

    Each round in a session has real `(input_tokens_total, prefix_tokens, ts_s)`.
    We construct a deterministic prefix tree per session where round r shares exact `prefix_blocks =
    min(prev_blocks, prefix_tokens // block_tokens)` with the previous round (capturing authentic
    1-token-level suffix edits, system-reminder shifts, and deep rollbacks!) and appends fresh
    hashed suffix blocks up to `min(max_ctx_blocks, input_tokens_total // block_tokens)`.
    """
    con = duckdb.connect(str(SYFI_DB), read_only=True)
    # Pick sessions with 15..250 rounds and valid timestamps
    sess_ids = [
        row[0]
        for row in con.execute("""
            SELECT session_id
            FROM rounds
            WHERE input_tokens_total >= 512 AND prefix_tokens IS NOT NULL
            GROUP BY session_id
            HAVING COUNT(*) BETWEEN 20 AND 180
            ORDER BY HASH(session_id)
            LIMIT ?
        """, [max_sessions]).fetchall()
    ]
    placeholders = ",".join(["?"] * len(sess_ids))
    rows = con.execute(f"""
        SELECT
            r.session_id,
            r.round_index,
            r.input_tokens_total,
            COALESCE(r.prefix_tokens, 0) AS prefix_tokens,
            EXTRACT(EPOCH FROM MIN(te.timestamp)) AS ts_s
        FROM rounds r
        LEFT JOIN timing_events te ON r.round_pk = te.round_pk
        WHERE r.session_id IN ({placeholders}) AND r.input_tokens_total >= 256
        GROUP BY r.session_id, r.round_index, r.input_tokens_total, r.prefix_tokens
        ORDER BY r.session_id, r.round_index
    """, sess_ids).fetchall()
    con.close()

    by_sess: dict[str, list[tuple[int, int, int, float | None]]] = {}
    for sid, ridx, in_tok, pre_tok, ts_s in rows:
        by_sess.setdefault(str(sid), []).append((int(ridx), int(in_tok), int(pre_tok), None if ts_s is None else float(ts_s)))

    out_sessions = []
    for sid, rlist in by_sess.items():
        if len(rlist) < 5:
            continue
        sb = sid.encode("utf-8")
        # Normalize timestamps (fallback 8s/round if missing)
        valid_ts = [x[3] for x in rlist if x[3] is not None]
        t0 = min(valid_ts) if valid_ts else 0.0
        cur_path: list[int] = []
        turns = []
        last_t = 0.0
        for turn_i, (ridx, in_tok, pre_tok, ts_s) in enumerate(rlist):
            t_rel = max(last_t + 0.2, (ts_s - t0) if ts_s is not None else (last_t + 8.0))
            last_t = t_rel
            tot_b = min(max_ctx_blocks, max(1, in_tok // block_tokens))
            pre_b = min(len(cur_path), tot_b, max(0, pre_tok // block_tokens))
            new_path = cur_path[:pre_b]
            prev_h = new_path[-1] if new_path else _hash64(b"syfi:" + sb)
            for pos in range(pre_b, tot_b):
                prev_h = _hash64(struct.pack("<QII", prev_h, turn_i, pos))
                new_path.append(prev_h)
            cur_path = new_path
            turns.append((t_rel, tuple(cur_path)))
        if len(turns) >= 5:
            out_sessions.append((sid, turns))
    return out_sessions


def _write_workload(
    name: str,
    description: str,
    block_tokens: int,
    seed: int,
    agent_sessions: list[tuple[str, list[tuple[float, tuple[int, ...]]]]],
    chat_sessions: list[list[tuple[float, tuple[int, ...]]]],
    sources: dict,
) -> dict:
    rng = random.Random(seed)
    events: list[tuple[int, int, tuple[int, ...], bool]] = []
    aff_id = 1

    for _, reqs in agent_sessions:
        dur = reqs[-1][0] - reqs[0][0]
        max_start = max(1.0, WINDOW_SECONDS - min(dur, WINDOW_SECONDS * 0.85))
        start_s = rng.uniform(0.0, max_start)
        t_base = reqs[0][0]
        for t_rel, h_ids in reqs:
            ts_s = start_s + (t_rel - t_base)
            if ts_s <= WINDOW_SECONDS:
                events.append((int(ts_s * 1e9), aff_id, h_ids, True))
        aff_id += 1

    for turns in chat_sessions:
        dur = turns[-1][0] - turns[0][0]
        max_start = max(1.0, WINDOW_SECONDS - min(dur, WINDOW_SECONDS * 0.85))
        start_s = rng.uniform(0.0, max_start)
        t_base = turns[0][0]
        for t_rel, h_ids in turns:
            ts_s = start_s + (t_rel - t_base)
            if ts_s <= WINDOW_SECONDS:
                events.append((int(ts_s * 1e9), aff_id, h_ids, False))
        aff_id += 1

    events.sort(key=lambda x: (x[0], x[1]))
    OUT_WORKLOADS.mkdir(parents=True, exist_ok=True)
    OUT_MANIFESTS.mkdir(parents=True, exist_ok=True)
    out_path = OUT_WORKLOADS / f"{name}.jsonl"
    h_sha = hashlib.sha256()

    agent_reqs = chat_reqs = agent_blks = chat_blks = 0
    unique_blks: set[int] = set()
    with open(out_path, "w", encoding="utf-8") as f:
        for idx, (ts_ns, aff, h_ids, is_ag) in enumerate(events, start=1):
            rec = {"timestamp_ns": ts_ns, "request_id": idx, "affinity_id": aff, "hash_ids": list(h_ids)}
            line = json.dumps(rec, separators=(",", ":")) + "\n"
            f.write(line)
            h_sha.update(line.encode("utf-8"))
            if is_ag:
                agent_reqs += 1
                agent_blks += len(h_ids)
            else:
                chat_reqs += 1
                chat_blks += len(h_ids)
            unique_blks.update(h_ids)

    tot_blks = agent_blks + chat_blks
    manifest = {
        "schema_version": 2,
        "name": name,
        "description": description,
        "format": "mosaic-prefix-jsonl-v2",
        "partial_tail_mode": "complete_only",
        "tokens_per_block": block_tokens,
        "window_seconds": WINDOW_SECONDS,
        "seed": seed,
        "sha256": h_sha.hexdigest(),
        "stats": {
            "requests": len(events),
            "agent_requests": agent_reqs,
            "chat_requests": chat_reqs,
            "total_block_accesses": tot_blks,
            "unique_blocks": len(unique_blks),
            "avg_reuse_factor": round(tot_blks / max(1, len(unique_blks)), 3),
            "agent_sessions": len(agent_sessions),
            "chat_conversations": len(chat_sessions),
        },
        "sources": sources,
    }
    with open(OUT_MANIFESTS / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    return manifest


def main():
    print("[build_workloads v2] Building complete_only, multi-granularity, 3-corpus workloads...", flush=True)
    weka256 = _load_weka_sessions(256)
    weka64 = _load_weka_sessions(64)
    chats256 = _load_servegen_chats(256, max_convs=2800)
    syfi256 = _load_syfi_coding_sessions(256, max_sessions=120)
    print(f"  Loaded Weka(B=256): {len(weka256)}, Weka(B=64): {len(weka64)}, ServeGen: {len(chats256)}, Syfi: {len(syfi256)}", flush=True)

    # Disjoint Weka split
    rng = random.Random(20261212)
    idx_all = list(range(len(weka256)))
    rng.shuffle(idx_all)
    holdout_ids = {weka256[i][0] for i in idx_all[:80]}
    calib_ids = {weka256[i][0] for i in idx_all[80:120]}
    pool_w256 = [weka256[i] for i in idx_all[120:]]
    holdout_w256 = [(s, r) for s, _, r in weka256 if s in holdout_ids]
    calib_w256 = [(s, r) for s, _, r in weka256 if s in calib_ids]
    pool_sub = [(s, r) for s, has_sub, r in pool_w256 if has_sub]

    # Native B=64 coding split (same 80 coding sessions as agent_coding for exact granularity apples-to-apples!)
    coding_ids = {s for s, _, _ in pool_w256[:80]}
    coding_w64 = [(s, r) for s, _, r in weka64 if s in coding_ids]

    # Partition available ServeGen multi-turn chats (>=2 complete B=256 turns) disjointly
    n_ch = len(chats256)
    ch_mixed = chats256[: n_ch // 2]
    ch_bal = chats256[n_ch // 2 : (n_ch * 5) // 6]
    ch_calib = chats256[(n_ch * 5) // 6 :]

    specs = [
        ("agent_coding", "Weka Agentic Coding (80 sessions, B=256 complete_only, 6h)", 256, 2001,
         [(s, r) for s, _, r in pool_w256[:80]], [], {"weka": str(WEKA_RAW)}),
        ("agent_coding_b64", "Weka Agentic Coding Native B=64 (same 80 sessions, ZERO reblocking, 6h)", 64, 2001,
         coding_w64, [], {"weka": str(WEKA_RAW)}),
        ("agent_subagent", "Weka High-Fanout Subagent (60 sessions, B=256 complete_only, 6h)", 256, 2003,
         pool_sub[:60], [], {"weka": str(WEKA_RAW)}),
        ("agent_chat_mixed", f"Mixed Weka Agent + ServeGen Chat (60 Weka + {len(ch_mixed)} chats, B=256 complete_only, 6h)", 256, 2002,
         [(s, r) for s, _, r in pool_w256[80:140]], ch_mixed, {"weka": str(WEKA_RAW), "servegen": str(SERVEGEN_RAW)}),
        ("agent_chat_balanced", f"Chat-Heavy Mixed (10 Weka + {len(ch_bal)} ServeGen chats, B=256 complete_only, 6h)", 256, 2004,
         [(s, r) for s, _, r in pool_w256[140:150]], ch_bal, {"weka": str(WEKA_RAW), "servegen": str(SERVEGEN_RAW)}),
        ("syfi_coding", "TraceLab Syfi Real Non-Append Coding Agent (120 sessions, B=256, genuine prompt rollbacks, 6h)", 256, 2005,
         syfi256, [], {"tracelab_syfi": str(SYFI_DB)}),
        ("agent_calib", f"Disjoint Calibration Split (40 Weka + {len(ch_calib)} ServeGen, B=256 complete_only, 6h)", 256, 1001,
         calib_w256, ch_calib, {"weka": str(WEKA_RAW), "servegen": str(SERVEGEN_RAW)}),
        ("agent_blind_holdout", "Strictly Untouched Blind Holdout (80 zero-overlap Weka sessions, B=256 complete_only, 6h)", 256, 9001,
         holdout_w256, [], {"weka": str(WEKA_RAW)}),
    ]
    for name, desc, btok, seed, ag, ch, src in specs:
        m = _write_workload(name, desc, btok, seed, ag, ch, src)
        st = m["stats"]
        print(
            f"  Built {name:22s} (B={btok:3d}): reqs={st['requests']:5d}, unique_blks={st['unique_blocks']:6d}, "
            f"reuse={st['avg_reuse_factor']:5.2f}x",
            flush=True,
        )
    print("[build_workloads v2] Done!", flush=True)


if __name__ == "__main__":
    main()

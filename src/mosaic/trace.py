"""Fast loader and prefix-tree builder for DWPDSim-JSONL prefix traces."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterator


@dataclass(frozen=True, slots=True)
class PrefixRequest:
    index: int
    timestamp_ns: int
    request_id: int
    affinity_id: int
    hash_ids: tuple[int, ...]

    @property
    def num_blocks(self) -> int:
        return len(self.hash_ids)

    @property
    def timestamp_s(self) -> float:
        return self.timestamp_ns * 1e-9


def load_trace(path: str | Path, max_requests: int | None = None) -> list[PrefixRequest]:
    """Load a dwpdsim-jsonl-v1 trace sorted by timestamp_ns."""
    reqs: list[PrefixRequest] = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if max_requests is not None and idx >= max_requests:
                break
            obj = json.loads(line)
            reqs.append(
                PrefixRequest(
                    index=idx,
                    timestamp_ns=int(obj["timestamp_ns"]),
                    request_id=int(obj["request_id"]),
                    affinity_id=int(obj.get("affinity_id", 0)),
                    hash_ids=tuple(int(h) for h in obj["hash_ids"]),
                )
            )
    return reqs


def iter_trace(path: str | Path) -> Iterator[PrefixRequest]:
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            obj = json.loads(line)
            yield PrefixRequest(
                index=idx,
                timestamp_ns=int(obj["timestamp_ns"]),
                request_id=int(obj["request_id"]),
                affinity_id=int(obj.get("affinity_id", 0)),
                hash_ids=tuple(int(h) for h in obj["hash_ids"]),
            )

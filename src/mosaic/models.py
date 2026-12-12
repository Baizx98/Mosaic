"""Model and workload specifications grounded in real config.json files."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import yaml


@dataclass(frozen=True)
class ModelSpec:
    name: str
    display_name: str
    arch_family: str  # pure_full | full_linear | full_swa | full_swa_linear
    source_config: str
    verified: bool
    block_tokens: int
    num_layers: int
    num_full_layers: int
    num_swa_layers: int
    num_linear_layers: int
    full_kv_bytes_per_token: int
    swa_kv_bytes_per_token: int
    swa_window_tokens: int
    recurrent_state_bytes: int
    conv_state_bytes: int
    active_params_b: float
    hidden_size: int

    @property
    def full_kv_bytes_per_block(self) -> int:
        return self.full_kv_bytes_per_token * self.block_tokens

    @property
    def swa_kv_bytes_per_block(self) -> int:
        return self.swa_kv_bytes_per_token * self.block_tokens

    @property
    def swa_window_blocks(self) -> int:
        if self.swa_window_tokens <= 0:
            return 0
        return (self.swa_window_tokens + self.block_tokens - 1) // self.block_tokens

    @property
    def swa_window_bytes(self) -> int:
        return self.swa_kv_bytes_per_token * self.swa_window_tokens

    @property
    def checkpoint_bytes(self) -> int:
        return self.recurrent_state_bytes + self.conv_state_bytes

    @property
    def has_linear(self) -> bool:
        return self.num_linear_layers > 0 and self.checkpoint_bytes > 0

    @property
    def has_swa(self) -> bool:
        return self.num_swa_layers > 0 and self.swa_kv_bytes_per_block > 0

    def with_block_tokens(self, block_tokens: int) -> "ModelSpec":
        """Return a ModelSpec copy adjusted to a specific KV block granularity (e.g. 64 or 256)."""
        if block_tokens == self.block_tokens:
            return self
        return replace(self, block_tokens=block_tokens)

    def prefill_flops_estimate(self, num_tokens: int, prefix_len_tokens: int) -> float:
        """Analytical prefill FLOPs for computing `num_tokens` starting after `prefix_len_tokens`.

        Linear projections/FFN scale as 2 * active_params * num_tokens.
        Full-attention QK^T and AV scale quadratically with context length for full layers only:
            per full layer: 4 * d_attn * num_tokens * (prefix_len + num_tokens / 2)
        SWA layers scale linearly with min(window, context).
        Linear/GDN layers scale linearly with num_tokens (included in active_params + state update).
        """
        if num_tokens <= 0:
            return 0.0
        n = float(num_tokens)
        p = float(prefix_len_tokens)
        # FFN + QKV/O/SSM projections: ~2 * N_active * n
        proj_flops = 2.0 * (self.active_params_b * 1e9) * n
        # Full attention score + value aggregation (4 * num_full * d_model * n * avg_ctx)
        full_attn_flops = 4.0 * self.num_full_layers * self.hidden_size * n * (p + 0.5 * n)
        # SWA attention (bounded by window)
        eff_w = min(float(self.swa_window_tokens), p + 0.5 * n) if self.swa_window_tokens > 0 else 0.0
        swa_attn_flops = 4.0 * self.num_swa_layers * self.hidden_size * n * eff_w
        # Linear/GDN recurrent state matrix multiply (~4 * num_linear * h_v * d_k * d_v * n)
        # Approximate using recurrent_state_bytes / 4 (float32 elements)
        linear_state_elems = self.recurrent_state_bytes / 4.0
        linear_flops = 4.0 * linear_state_elems * n
        return proj_flops + full_attn_flops + swa_attn_flops + linear_flops


@dataclass(frozen=True)
class WorkloadSpec:
    name: str
    path: Path
    manifest: Path
    label: str
    window_seconds: float
    block_tokens: int = 256


def load_config(config_path: str | Path) -> tuple[dict[str, ModelSpec], dict[str, WorkloadSpec]]:
    cfg_path = Path(config_path).resolve()
    repo_root = cfg_path.parent.parent
    with open(cfg_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    models = {
        name: ModelSpec(name=name, **cfg)
        for name, cfg in raw["models"].items()
    }
    def _resolve(p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else (repo_root / pp)
    workloads = {
        name: WorkloadSpec(
            name=name,
            path=_resolve(cfg["path"]),
            manifest=_resolve(cfg["manifest"]),
            label=cfg["label"],
            window_seconds=float(cfg["window_seconds"]),
            block_tokens=int(cfg.get("block_tokens", 256)),
        )
        for name, cfg in raw["workloads"].items()
    }
    return models, workloads

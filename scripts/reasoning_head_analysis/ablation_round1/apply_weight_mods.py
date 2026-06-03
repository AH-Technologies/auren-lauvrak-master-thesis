"""Generic weight modification: scale individual attention heads (via o_proj
columns) and/or individual MLPs (via down_proj rows).

Two interventions, two scalars per target:
  - heads: list of [layer, head, scale] — scale = 0.0 ablates, scale > 1 amplifies
  - mlps:  list of [layer, scale]       — scales the whole MLP-out by `scale`

Identical mathematical effect to a forward-hook intervention, but baked into
the safetensors so vLLM (CUDA graphs, no hooks) can serve the modified weights.

Reused from `ablation_eval_vllm.ablate_o_proj_weights` but generalized to
arbitrary scale (zero == ablate) and adds MLP-out scaling via down_proj.

down_proj math (Qwen2 MLP):
    mlp_out = down_proj(silu(gate_proj(x)) * up_proj(x))
Scaling down_proj.weight by `s` scales mlp_out by `s` uniformly across the
hidden dim — equivalent to a residual-stream rescale of that layer's MLP
contribution.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import List

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig


def apply_weight_mods(src_dir: Path, dst_dir: Path,
                       heads: List[List] | None = None,
                       mlps: List[List] | None = None) -> None:
    """Modify model weights and save to dst_dir.

    Args:
      heads: [[layer, head, scale], ...]  — scale a self_attn head's
             contribution via o_proj columns. scale=0 -> ablate, =1 -> no-op.
      mlps:  [[layer, scale], ...]        — scale an MLP's contribution via
             down_proj weights. scale=0 -> ablate, =1 -> no-op.
    """
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    heads = heads or []
    mlps = mlps or []

    dst_dir.mkdir(parents=True, exist_ok=True)
    config = AutoConfig.from_pretrained(src_dir)
    n_heads_total = config.num_attention_heads
    head_dim = config.hidden_size // n_heads_total

    # Group by layer for efficient lookup during weight iteration
    heads_by_layer: dict[int, list[tuple[int, float]]] = {}
    for L, H, s in heads:
        heads_by_layer.setdefault(int(L), []).append((int(H), float(s)))
    mlps_by_layer: dict[int, float] = {int(L): float(s) for L, s in mlps}

    # Copy non-tensor files (config, tokenizer, etc.)
    for f in src_dir.iterdir():
        if f.suffix == ".safetensors":
            continue
        if f.is_file():
            shutil.copy(f, dst_dir / f.name)
        elif f.is_dir() and f.name != "global_step_0":
            # symlinks to subdirs (rare) — skip
            pass

    # Process all safetensors
    for st_file in sorted(src_dir.glob("*.safetensors")):
        tensors = {}
        with safe_open(str(st_file), framework="pt") as f:
            for key in f.keys():
                t = f.get_tensor(key)

                if ".self_attn.o_proj.weight" in key:
                    layer = _parse_layer(key)
                    for H, s in heads_by_layer.get(layer, []):
                        if s == 1.0:
                            continue
                        t = t.clone() if not t.is_contiguous() else t.clone()
                        t[:, H * head_dim:(H + 1) * head_dim] *= s

                elif ".mlp.down_proj.weight" in key:
                    layer = _parse_layer(key)
                    s = mlps_by_layer.get(layer)
                    if s is not None and s != 1.0:
                        t = t.clone()
                        t *= s

                tensors[key] = t
        save_file(tensors, str(dst_dir / st_file.name))


def _parse_layer(key: str) -> int:
    """Extract layer index from a Qwen2 weight key like
    'model.layers.17.self_attn.o_proj.weight'."""
    return int(key.split("model.layers.")[1].split(".")[0])

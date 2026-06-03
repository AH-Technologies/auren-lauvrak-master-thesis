"""vLLM-worker callables for the AIR precompute pass.

These functions are sent across the worker-process boundary by
`vllm.LLM.apply_model` via pickle, which means they have to be importable
by qualified name (`sft.pruning._air_workers.<fn>`) from the worker.
That excludes:
  - nested local functions (no `__qualname__` resolvable from a top-level import)
  - functions defined in `__main__` (worker doesn't share our `__main__`)

So they live here, in a tiny module that's neither `__main__` nor a
closure target. The main precompute script (`compute_air_scores.py`,
itself run as `python -m`, hence loaded as `__main__`) imports them.

The behaviour mirrors `reasoning_head_analysis.ablate_heads_v2_vllm`'s
weight-surgery helpers — kept byte-identical so the partner's validation
of the o_proj column scaling still applies.
"""

from __future__ import annotations


def save_originals(model):
    """Snapshot every layer's o_proj weight on `model` (worker-side)."""
    originals = {}
    for i, layer in enumerate(model.model.layers):
        originals[i] = layer.self_attn.o_proj.weight.data.clone()
    model._oproj_originals = originals
    return len(originals)


def apply_scale(model, layer_heads, scale):
    """Restore o_proj from the snapshot, then scale columns for each
    (layer, head) pair by `scale`. `scale=0.0` zeroes the head's
    contribution to the residual stream entirely.
    """
    cfg = model.config
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    for layer_idx, h_indices in layer_heads.items():
        o_proj = model.model.layers[layer_idx].self_attn.o_proj
        # Restore from snapshot first so successive ablations don't compound.
        o_proj.weight.data.copy_(model._oproj_originals[layer_idx])
        for h in h_indices:
            col_start = h * head_dim
            col_end = (h + 1) * head_dim
            o_proj.weight.data[:, col_start:col_end] *= scale

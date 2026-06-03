# LLM Training Memory Estimation: Methodology & Formulas

## 1. Goals

Estimate **peak GPU memory** for:
- **SFT** (Supervised Fine-Tuning)
- **GRPO** (Group Relative Policy Optimization)

across arbitrary model sizes (0.5B–1000B+ parameters), using the **verl** framework with two backends:
- **Megatron** (primary): Tensor parallelism (TP) shards both parameters and activations across GPUs. Used for both SFT (via mbridge) and GRPO.
- **FSDP** (legacy/fallback): Shards model states across GPUs but activations are NOT sharded.

CPU offloading is always available (GH200 unified memory with 900 GB/s NVLink-C2C bandwidth).

---

## 2. Configurable Parameters

| Symbol | Description | Typical Values |
|--------|-------------|----------------|
| `P` | Total model parameters | 0.5B – 1000B |
| `h` | Hidden dimension | 896 – 18432 |
| `L` | Number of transformer layers | 24 – 126 |
| `a` | Number of attention heads | 14 – 128 |
| `V` | Vocabulary size | 32K – 152K |
| `N` | Number of GPUs (total, = T × D × DP) | 1 – 256 |
| `B` | Micro-batch size per GPU | 1 – 128 |
| `S` | Total sequence length (prompt + response) | 512 – 8192 |
| `S_p` | Prompt length (GRPO) | 256 – 2048 |
| `S_r` | Response length (GRPO) | 256 – 4096 |
| `G` | GRPO rollout group size (responses per prompt) | 4 – 16 |
| `GC` | Gradient checkpointing enabled | True / False |
| `bp` | Bytes per parameter (bf16=2, fp32=4) | 2 |

### Architecture Reference Table

These are **verified values** from official model config.json files on HuggingFace (retrieved Feb 2026):

| Family | Size | P (B) | h | L | a | a_kv | d_ff | V |
|--------|------|-------|------|-----|-----|------|-------|--------|
| **Qwen2.5** | 0.5B | 0.49 | 896 | 24 | 14 | 2 | 4864 | 151936 |
| | 1.5B | 1.54 | 1536 | 28 | 12 | 2 | 8960 | 151936 |
| | 3B | 3.09 | 2048 | 36 | 16 | 2 | 11008 | 151936 |
| | 7B | 7.62 | 3584 | 28 | 28 | 4 | 18944 | 152064 |
| | 14B | 14.77 | 5120 | 48 | 40 | 8 | 13824 | 152064 |
| | 32B | 32.76 | 5120 | 64 | 40 | 8 | 27648 | 152064 |
| | 72B | 72.71 | 8192 | 80 | 64 | 8 | 29568 | 152064 |
| **Llama 3.x** | 1B | 1.24 | 2048 | 16 | 32 | 8 | 8192 | 128256 |
| | 3B | 3.21 | 3072 | 28 | 24 | 8 | 8192 | 128256 |
| | 8B | 8.03 | 4096 | 32 | 32 | 8 | 14336 | 128256 |
| | 70B | 70.55 | 8192 | 80 | 64 | 8 | 28672 | 128256 |
| | 405B | 405.0 | 16384 | 126 | 128 | 8 | 53248 | 128256 |

Where: `h` = hidden_size, `L` = num_layers, `a` = attention heads, `a_kv` = KV heads (GQA), `d_ff` = intermediate/FFN size, `V` = vocab_size.

### Architecture Scaling Heuristics

When only `P` is known (and no specific model is selected), we use interpolation from the table above. Key observed patterns:

**1. Hidden dimension scales roughly as `h ∝ P^0.4`:**

```
h ≈ 1500 × (P_billions)^0.4      (rough fit for 1B–400B range)
```

Spot-check: P=7B → h ≈ 1500 × 7^0.4 ≈ 1500 × 2.43 ≈ 3645 (actual Qwen 7B: 3584, Llama 8B: 4096) ✓

**2. Number of layers scales as `L ∝ P^0.35`:**

```
L ≈ 16 × (P_billions)^0.35       (rough fit)
```

Spot-check: P=70B → L ≈ 12 × 70^0.35 ≈ 12 × 6.65 ≈ 80 (actual: 80) ✓

**3. Attention heads: `a = h / d_head` where `d_head` is typically 64 or 128:**

Most modern models use `d_head = 128`:
```
a ≈ h / 128
```

For smaller models (< 3B), `d_head = 64` is common.

**4. KV heads (GQA ratio):**

- Qwen family: `a_kv = 2` for ≤3B, scales up to 8 for larger models
- Llama 3 family: consistently `a_kv = 8` across all sizes
- **Default heuristic**: `a_kv = max(2, min(8, a / 8))`

**5. FFN intermediate dimension:**

Typically `d_ff ≈ 2.5h to 3.5h` (with SwiGLU, the effective expansion is 2/3 of this due to the gate projection). A reasonable default:
```
d_ff ≈ round_to_256(3.5 × h)
```

Some models (Qwen 14B, 32B) deviate significantly from this due to architectural choices.

**6. Vocabulary size:**

| Family | V |
|--------|------|
| Qwen 2 / 2.5 | 151936–152064 |
| Llama 3 | 128256 |
| Mistral / Mixtral | 32000–32768 |
| DeepSeek V2/V3 | 102400 |
| Gemma 2 | 256000 |
| Generic default | 128000 |

**Embedding parameters** (not included in layer count heuristics):
```
P_embedding = V × h    (often tied input/output embeddings)
```

For large vocabularies this can be significant: V=152K, h=8192 → P_emb ≈ 1.25B params.

>**Note**: We use the vocab size of Qwen for the calcualtions.

> **Note**: For MoE models, `P` refers to total parameters but only a fraction is active per token. This methodology focuses on **dense** models unless stated otherwise. For MoE, substitute `P_active` (the active parameter count per token) in activation calculations, but use `P_total` for model state calculations.

---

## 3. Precision & Bytes

We assume **mixed-precision training** (the standard for modern LLM training):
- Forward/backward computation: **bf16** (2 bytes per value)
- Optimizer states and master weights: **fp32** (4 bytes per value)

| Component | Precision | Bytes per parameter |
|-----------|-----------|---------------------|
| Model weights (training) | bf16 | 2 |
| Gradients | bf16 | 2 |
| Optimizer master weights | fp32 | 4 |
| Optimizer momentum (Adam β₁) | fp32 | 4 |
| Optimizer variance (Adam β₂) | fp32 | 4 |
| **Total "model states"** | mixed | **16** |

---

## 4. Memory Components Overview

Total GPU memory = **Model States** + **Activations** + **Temporary Buffers** + **Framework Overhead**

### 4.1 Model States (per parameter)

Without any sharding or offloading:

```
M_states = P × 16 bytes
         = P × (2 + 2 + 4 + 4 + 4) bytes
              weights  grads  master  momentum  variance
```

For a 7B model: `7 × 10⁹ × 16 = 112 GB`

### 4.2 Activation Memory

Activations are the intermediate tensors saved during the forward pass for use in the backward pass. This is where batch size and sequence length have the biggest impact.

#### Without Gradient Checkpointing

Per transformer layer, the saved activations include (in bf16, 2 bytes each):

| Saved Tensor | Shape | Size (bytes) |
|-------------|-------|--------------|
| Input to layer norm | `B × S × h` | `2BSh` |
| Attention input (Q, K, V) | `3 × B × S × h` | `6BSh` |
| Attention weights (softmax output) | `B × a × S × S` | `2BaS²` |
| Attention output | `B × S × h` | `2BSh` |
| Post-attention residual | `B × S × h` | `2BSh` |
| MLP input | `B × S × h` | `2BSh` |
| MLP intermediate (up + gate) | `2 × B × S × 4h` | `16BSh` |
| MLP output | `B × S × h` | `2BSh` |

**Per-layer activation memory (approximate)**:

```
A_layer ≈ BSh × (32 + 2aS/h) bytes     [Eq. 1]
```

The `2aS²/h` term is the attention score matrix. For long sequences with many heads, this can dominate.

**Simplified per-layer (ignoring attention scores for short sequences)**:

```
A_layer ≈ 32 × B × S × h bytes          [Eq. 1a]
```

**Total activation memory** (all layers):

```
A_total = L × A_layer                     [Eq. 2]
```

#### With Gradient Checkpointing (per-layer)

When gradient checkpointing is applied per layer (the standard in verl):
- Only the **input activation** of each layer is saved: `2BSh` bytes per layer
- During backward, each layer's internal activations are **recomputed** from the saved input
- Peak activation = stored boundaries + recomputation peak for one layer
- **Important**: During backward recomputation, the GPU briefly holds *both* the checkpointed layer input *and* the recomputed intermediate activations simultaneously. The true peak is therefore closer to **2 × A_layer**, not 1 × A_layer.

```
A_checkpoint = L × 2BSh + 2 × A_layer         [Eq. 3]
             = 2LBSh + 2 × BSh(32 + 2aS/h)
             ≈ BSh × (2L + 64 + 4aS/h)
```

**This is a major memory saving.** For Llama-3-8B (L=32, h=4096, a=32) with B=4, S=4096:
- Without checkpointing: ~L × B × S × h × 32 = 32 × 4 × 4096 × 4096 × 32 ≈ 69 GB
- With checkpointing: ~B × S × h × (2L + 64 + 4aS/h) = 4 × 4096 × 4096 × (64 + 64 + 128) ≈ 17.2 GB

> **We always assume gradient checkpointing is enabled** in our estimates, as it is standard practice for training models above ~1B parameters.

### 4.3 Temporary Buffers & Framework Overhead

These include:
- **All-reduce / all-gather communication buffers**: ~`2P/N` to `2P` bytes (FSDP all-gather)
- **Loss computation buffers**: `B × S × V × 2` bytes (logits in bf16)
- **CUDA memory fragmentation**: typically 5–15% overhead
- **PyTorch allocator overhead**: ~200–500 MB constant

We model this as:

```
M_overhead = α × (M_states + A) + M_logits + 500 MB       [Eq. 4]

M_logits = 2 × B × S × V bytes                            [Eq. 4a]
```

Where `α` is the fragmentation/overhead factor:
- **α = 0.15** (recommended default) — accounts for CUDA memory fragmentation, allocator overhead, and small temporary tensors
- **α = 0.20** for large distributed jobs with dynamic shapes (e.g., variable-length sequences in GRPO), where fragmentation can be significantly worse
- **α = 0.10** only for small single-GPU runs with fixed shapes

> **Note**: The logits tensor (`B × S × V`) can be significant. For V=152K, B=4, S=4096: `4 × 4096 × 152000 × 2 ≈ 4.7 GB`. verl uses chunked loss computation to mitigate this, but it's still a consideration.

---

## 5. SFT Memory Estimation

### 5.1 Without FSDP (Single GPU)

```
M_SFT = M_states + A_checkpoint + M_overhead              [Eq. 5]
      = 16P + BSh(2L + 32 + 2aS/h) + overhead
```

### 5.2 With FSDP (N GPUs, no offloading)

FSDP shards model states across N GPUs:

```
M_states_fsdp = 16P / N                                    [Eq. 6]
```

**But**: during forward/backward, FSDP performs **all-gather** to reconstruct full parameters for each FSDP unit. With `reshard_after_forward=True`, only **one FSDP unit** is fully materialized at a time:

```
M_allgather_peak = 2 × P_unit                              [Eq. 7]
```

Where `P_unit` is the number of parameters in the largest FSDP wrapping unit. With `min_num_params=0` (wrap every module), P_unit ≈ parameters of one transformer layer:

```
P_unit = h² + 2×h×(h×a_kv/a) + h² + 3×h×d_ff + 2×h
         \___ Q proj ___/  \_ K,V (GQA) _/  \_ O _/  \_ SwiGLU FFN _/  \_ LN _/
```

For models without GQA and with 4× MLP expansion, this simplifies to ≈ `12h²`.

Activations are **NOT sharded** — each GPU computes its own micro-batch:

```
M_SFT_FSDP = 16P/N + A_checkpoint(B_micro) + 2×P_unit + M_overhead   [Eq. 8]
```

Where `B_micro = B_global / N` (micro-batch size per GPU).

### 5.3 With FSDP + CPU Offloading

**Optimizer offloading** (most impactful):
- Moves master weights, momentum, variance to CPU: saves `12P/N` bytes on GPU
- GPU retains: bf16 weights `2P/N` + bf16 gradients `2P/N`

```
M_SFT_FSDP_optim_offload = 4P/N + A_checkpoint + 2×P_unit + M_overhead   [Eq. 9]
```

**Full param + optimizer offloading**:
- All model states on CPU, loaded on demand
- GPU only needs: current FSDP unit params + activations + gradients for current unit

```
M_SFT_FSDP_full_offload = 2×P_unit + A_checkpoint + grad_buffer + M_overhead   [Eq. 10]
```

This is extremely memory-efficient but slower (though GH200's C2C bandwidth mitigates the speed penalty significantly).

### 5.4 With Megatron TP (verl + mbridge)

**This is the recommended approach for SFT on all model sizes.** With the Megatron backend via verl's mbridge, tensor parallelism splits both parameters and activations across `T` GPUs within a node.

Key differences from FSDP:
- **Parameters are TP-sharded**: each GPU holds `P/(T×D)` params permanently (no allgather needed)
- **Activations are TP-sharded**: each GPU computes only `1/T` of attention heads and FFN columns
- **No FSDP unit peak**: since params stay in their TP shard, there's no allgather spike

#### Megatron SFT with optimizer offload (recommended)

```
M_SFT_megatron_optim_offload = 4P/(T×D) + A_checkpoint(L/D)/T + M_logits/T + M_overhead   [Eq. 10a]
```

Where `4P/(T×D)` = bf16 weights + bf16 grads for the TP×PP shard.

CPU offloaded: optimizer states `12P/(T×D×DP)` where `DP = N/(T×D)`.

#### Megatron SFT with full offload (param + optimizer)

```
M_SFT_megatron_full_offload = 2×P_layer/T + A_checkpoint(L/D)/T + M_logits/T + M_overhead   [Eq. 10b]
```

Where `P_layer/T` is one TP-sharded transformer layer (`P_layer = P_unit` as defined in Eq. 7). Params are streamed from CPU on demand.

CPU offloaded: optimizer states + bf16 params = `(12+2) × P/(T×D×DP)` per GPU.

**Example**: Qwen2.5-7B, TP=2, 4 GPUs, full offload:
- Activations: `A / (2×1) = A/2` — each GPU computes half the attention heads
- GPU peak: `2×P_unit/2 + A/2 + logits/2 + overhead ≈ small`
- Benchmark result: batch_size=128 fits at 72.1 GB peak, 3829 tok/s

**Example**: Qwen2.5-7B, TP=4, 4 GPUs, GRPO actor:
- Activations: `A / 4` — each GPU computes 1/4 of attention heads
- Benchmark result: batch_size=32 fits at 79.1 GB peak, 622 tok/s

---

## 6. GRPO Memory Estimation (verl)

### 6.1 verl Phase-Based Execution

verl runs GRPO in **sequential phases**, swapping models on/off GPU between phases. The peak GPU memory is determined by the **most expensive phase**, including the weight sync transition:

```
M_GRPO = max(M_rollout, M_ref, M_actor_update, M_weight_sync)   [Eq. 11]
```

#### Phase 1: Rollout Generation (vLLM)

vLLM generates `G` responses per prompt using the current policy.

```
M_rollout = M_vllm_weights + M_kv_cache + M_vllm_overhead   [Eq. 12]
```

- **vLLM model weights** (bf16): `2P` bytes (full model, no sharding during inference)
- **KV cache**: Controlled by `gpu_memory_utilization` (default 0.7). vLLM allocates:
  ```
  M_kv_cache = gpu_mem_util × GPU_total - M_vllm_weights - M_vllm_overhead   [Eq. 12a]
  ```

  Per-token KV cache size (per layer):
  ```
  kv_per_token_per_layer = 2 × 2 × h_kv bytes              [Eq. 12b]
                           K+V  bf16  kv_head_dim
  ```
  Where `h_kv = h / a × a_kv` (for GQA models, `a_kv < a`). For MHA, `h_kv = h`.

  Max concurrent tokens in KV cache:
  ```
  max_tokens = M_kv_cache / (L × kv_per_token_per_layer)   [Eq. 12c]
  ```

- **vLLM overhead**: ~1–2 GB for framework, CUDA graphs, etc.

> **Critical: TP-only rollout is the hard GRPO ceiling.** vLLM does **not** support pipeline parallelism — it only supports tensor parallelism (TP). This means the rollout phase shards across `T` GPUs (TP degree), while the actor update phase can use TP+PP+DP across all `N` GPUs. With TP capped at `gpus_per_node` (4 on Olivia), the rollout needs `2P/T` bytes per GPU. This creates a **hard maximum model size for GRPO**:
>
> ```
> P_max_grpo = (GPU_limit - overhead) × T / 2 ≈ (96 - 2) × 4 / 2 ≈ 188B params
> ```
>
> In practice, 200B barely fits (rollout ≈ 95 GB), but **300B+ is impossible** (rollout ≈ 140 GB > 96 GB). Adding more nodes does NOT help because the rollout bottleneck is per-GPU within a TP group. SFT does not have this limitation since it doesn't use vLLM.

Per-GPU rollout memory with TP:
```
M_rollout_per_gpu = (2P + M_kv_cache) / T + overhead       [Eq. 12d]
```

**Automatic TP+PP degree selection:**

  When `--tp-degree auto` (the default), the estimator jointly searches
  for the minimum (T, D) configuration that fits within both GPU and CPU
  memory limits. TP candidates are capped at `gpus_per_node` (4 on Olivia)
  since TP requires intra-node NVLink bandwidth. PP candidates are powers
  of 2 up to `num_nodes`.

  The search order prefers lower D first (fewer pipeline bubbles), then
  lower T:

      (T*, D*) = min { (T, D) : T ≤ gpus_per_node, D ≤ num_nodes,
                                  T×D ≤ N, DP = N/(T×D) ≥ 1,
                                  M_gpu_peak(T,D) ≤ GPU_limit,
                                  M_cpu_per_node(T,D) ≤ 808 GB }

  The estimator tries GRPO fit first (most demanding mode), then falls
  back to SFT optimizer-offload fit, then uses best-effort max T×D.
  A fixed T can still be specified with `--tp-degree <int>` for
  single-model analysis.

#### Phase 2: Reference Model Log-Probabilities

The frozen reference model computes log-probs for the generated responses.

```
M_ref = M_ref_weights + A_ref_forward + M_ref_overhead     [Eq. 13]
```

- **Reference weights**: `2P` bytes (bf16), or `2P/N` with FSDP param sharding
- **Forward-only activations** (no gradient storage needed): much smaller than training
  ```
  A_ref_forward ≈ B_micro × S × h × 2 bytes + M_logits    [Eq. 13a]
  ```
  (Only need current layer's activations + output logits, no saving for backward)

With **CPU param offloading** for reference model (verl default):
```
M_ref_offloaded = A_ref_forward + 2×P_unit + M_ref_overhead   [Eq. 13b]
```

This is typically very memory-efficient since the reference model weights stay on CPU and are streamed in per-layer.

#### Phase 3: Actor Update (Training Step)

This is equivalent to an SFT step on the rollout data, plus KL divergence computation:

```
M_actor = M_actor_states + A_checkpoint + M_kl_buffers + M_overhead   [Eq. 14]
```

- **Actor model states**: Same as SFT (Eq. 6 or 9 depending on offloading)
- **Activations**: Gradient checkpointing on, same as Eq. 3
- **KL buffers**: Store old and new log-probs, advantages
  ```
  M_kl = B_ppo × S_r × 4 × 2 bytes                        [Eq. 14a]
            (old_logprob, new_logprob, advantages, rewards — bf16)
  ```
  This is typically negligible compared to model states and activations.

- **verl uses `ppo_max_token_len_per_gpu`** to control peak activation memory during the actor update. This limits the total tokens processed per GPU in one micro-step.

### 6.2 GRPO Peak Memory Summary

| Phase | Primary Memory Consumer | Typical Bottleneck |
|-------|------------------------|-------------------|
| Rollout (vLLM) | Model weights + KV cache | KV cache for long sequences / many rollouts |
| Reference log-probs | Forward activations + logits | Logits tensor for large vocab |
| Actor update | Optimizer states + activations | Activations for large batch × seq |

In practice, the **actor update phase** is usually the memory bottleneck for small-to-medium models (optimizer states dominate), while the **rollout phase** can become the bottleneck for very large models (full model weights must fit on GPU for vLLM, no FSDP sharding during generation — unless tensor parallel is used).

### 6.3 GRPO with FSDP + CPU Offloading

Best-case per-GPU memory for each phase:

```
M_rollout_TP = (2P + KV_cache) / T + overhead              [Eq. 15a]

M_ref_offloaded = B_micro × S × h × 2 + M_logits + overhead   [Eq. 15b]

M_actor_FSDP_offload = 4P/N + A_checkpoint(B_micro) + overhead   [Eq. 15c]
    (with optimizer offloading, params on GPU)

M_actor_FSDP_full_offload = 2×P_unit + A_checkpoint(B_micro) + overhead   [Eq. 15d]
    (with full param + optimizer offloading)
```

```
M_GRPO_peak = max(M_rollout_TP, M_ref_offloaded, M_actor_FSDP_offload, M_weight_sync)   [Eq. 16]
```

See Section 7.3 for the weight sync spike formula (Eq. 18–19).

---

## 7. Special Considerations

### 7.1 verl's Dynamic Batch Sizing

verl supports `use_dynamic_bsz=True` with `ppo_max_token_len_per_gpu` which dynamically adjusts the micro-batch size during the actor update to fit within a token budget. This makes activation memory more predictable:

```
A_dynamic ≈ ppo_max_token_len × h × (2L + 64 + 4aS/h) / S   [Eq. 17]
```

### 7.2 Gradient Accumulation

If using gradient accumulation steps `GA`:
- Micro-batch per GPU: `B_micro = B_global / (N × GA)`
- Activation memory scales with `B_micro`, not `B_global`
- Model states unchanged

### 7.3 vLLM ↔ Training Weight Sync Spike (verl)

In verl, the vLLM rollout engine and the training actor **share weights** through a weight-sync mechanism. After the actor update, updated weights are synced from the FSDP-sharded training representation to vLLM's inference format.

**This sync creates a transient memory spike** that can exceed any individual phase:

During the sync, both representations coexist briefly on GPU:
- FSDP-sharded actor weights: `2P/N` bytes per GPU
- vLLM model weights being assembled: up to `2P/T` bytes per GPU (TP-sharded)
- Temporary all-gather buffers for FSDP → full weight reconstruction

```
M_weight_sync = 2P/N + 2P/T + allgather_buffer             [Eq. 18]
```

For configurations where `T << N` (e.g., N=32 FSDP GPUs, T=2 TP GPUs), the vLLM copy dominates: `2P/T` can be much larger than `2P/N`.

**This spike can be the true peak memory** rather than any individual training or inference phase. The estimation script should compute this alongside the three phases:

```
M_GRPO_true_peak = max(M_rollout, M_ref, M_actor, M_weight_sync)   [Eq. 19]
```

> In practice, verl mitigates this by streaming the sync and not materializing all weights simultaneously. The actual spike depends on the sync implementation, but budgeting for it is prudent.

### 7.4 Hardware: GH200 Node Configuration

Verified from cluster SLURM configuration (`sinfo`):

| Property | Per GPU | Per Node (4 GPUs) |
|----------|---------|-------------------|
| GPU type | H200 (GH200 superchip) | 4× H200 |
| GPU HBM3 | **96 GB** | 384 GB |
| CPU memory (LPDDR5X) | **~202 GB** | ~808 GB |
| CPU cores (ARM Grace) | 72 | 288 |
| CPU↔GPU bandwidth | **900 GB/s** (NVLink-C2C) | — |

> The 900 GB/s NVLink-C2C bandwidth between Grace CPU and Hopper GPU means CPU offloading has a much lower performance penalty than on PCIe systems (~12.5 GB/s → 900 GB/s, ~72× improvement). **Recommendation**: Always enable CPU offloading on GH200.

### 7.5 Feasibility Criteria: "Does It Fit?"

A training configuration **does not fit** if either of these per-GPU constraints is violated:

**Constraint 1 — GPU HBM (hard limit):**
```
M_gpu_peak ≤ 96 GB                                         [Eq. 20]
```
Where `M_gpu_peak` is the peak per-GPU memory from Eq. 5/8/9/10 (SFT) or Eq. 19 (GRPO). This is the memory that **must** reside on GPU: activations, currently-active weights, communication buffers.

**Constraint 2 — CPU memory for offloaded data:**
```
M_cpu_offloaded ≤ 202 GB                                   [Eq. 21]
```
What gets offloaded per GPU depends on the backend:

**Megatron (default):** Each GPU holds a TP×PP shard, so offload sizes are per-shard:
```
M_cpu_offloaded = 12P/(T×D×DP)                 (optimizer offload only)     [Eq. 21a']
M_cpu_offloaded = (12+2)P/(T×D×DP)             (full offload)              [Eq. 21b']
M_cpu_offloaded = 12P/(T×D×DP) + 2P            (GRPO: optimizer + ref)     [Eq. 21c']
```

**FSDP (legacy):** Each GPU holds a 1/N shard:
```
M_cpu_offloaded = 12P/N                        (optimizer offload only)     [Eq. 21a]
M_cpu_offloaded = 12P/N + 2P/N                 (full offload)              [Eq. 21b]
M_cpu_offloaded = 12P/N + 2P                   (GRPO: optimizer + ref)     [Eq. 21c]
```

> **Note**: The reference model in GRPO is NOT sharded — each GPU streams the full model from CPU. This means the ref model's `2P` bytes must fit in **each GPU's** CPU memory share, making it the tighter constraint for large models.

**Combined constraint — does the training configuration fit on K nodes?**

```
Fits if and only if:
  1. M_gpu_peak(N=4K, T) ≤ 96 GB        (per GPU)
  2. M_cpu_offloaded(N=4K) ≤ 202 GB      (per GPU)
  3. M_cpu_per_node(N=4K) ≤ 808 GB       (per node, see §7.5.1)
```

Where `K` = number of nodes, `N = 4K` GPUs total, and `T` = tensor parallelism degree for rollout.

> **Important**: Constraint 2 (per-GPU) is a simplified view. Constraint 3 (per-node) is the true hardware limit and accounts for costs that the per-GPU formula misses. See §7.5.1 for details.

**Example**: GRPO with a 70B model, 4 nodes (N=16), TP=4:
- Actor optimizer offload: `12 × 70B / 16 = 52.5 GB` CPU per GPU ✓
- Ref model offload: `2 × 70B = 140 GB` CPU per GPU ← **leaves only 62 GB for optimizer!**
- Total CPU: `52.5 + 140 = 192.5 GB` per GPU ≤ 202 GB ✓ (barely fits)
- Rollout: `2 × 70B / 4 = 35 GB` + KV cache GPU ✓
- Actor update: `4 × 70B / 16 = 17.5 GB` + activations GPU ✓

### 7.5.1 Per-Node CPU Memory: The True Constraint

The per-GPU formula (Eq. 21) computes CPU memory for offloaded model states only. The actual CPU memory consumed per node is significantly higher because it includes costs that are **not captured** in the per-GPU offload formula:

```
M_cpu_node = M_os_baseline + M_offloaded_states + M_grad_buffers + M_ds_buffers
           + M_process_overhead + M_dataloader + M_loading_peak               [Eq. 28]
```

| Component | Formula | Description |
|-----------|---------|-------------|
| OS baseline | `150 GB` | OS kernel, system services, runtime libraries (~147 GB measured from job logs before any model work) |
| Offloaded states | `G × (12P + 2P) / N` | Optimizer states (12 bytes/param) + params (2 bytes/param), summed across G GPUs on the node |
| Gradient buffers | `G × 4P / N` | During CPU optimizer step (DeepSpeed CPU Adam), gradients are cast to **fp32** (4 bytes/param, not bf16) |
| DS comm buffers | `G × 4 GB` | DeepSpeed `reduce_bucket_size` + `prefetch_bucket_size`, double-buffered — fixed-size staging areas per GPU (~4 GB each) |
| Process overhead | `G × (2.0 + 0.01 × P_B) GB` | Python runtime, PyTorch allocator, CUDA context per rank; scales slightly with model size P_B (in billions) due to larger param groups, metadata |
| Dataloader workers | `G × W × 0.5 GB` | W workers per rank (default W=2), each holds data batches |
| Loading peak (transient) | `G × P × 2 × 0.75` | During model loading with DeepSpeed ZeRO-3 init, each rank holds ~75% of full model before sharding (greedier than FSDP's ~50%). For Megatron with PP=D, each rank only loads its pipeline stage: `G × (P/D) × 2 × 0.50` |

Where `G` = GPUs per node (4 on GH200), `W` = dataloader workers per rank, `N` = total GPUs, `P_B` = P in billions.

**Steady-state** (during training):
```
M_cpu_steady = 150 GB + G/N × P × (12 + 2 + 4) + G × (4 + 2.0 + 0.01×P_B + W×0.5) GB   [Eq. 28a]
             = 150 GB + G/N × 18P + G × (5.0 + 0.01×P_B) GB
```

**Peak** (during model loading):
```
M_cpu_peak = max(M_cpu_steady, 150 GB + G × P × 1.5 + G × (5.0 + 0.01×P_B) GB)   [Eq. 28b]
```

**Example — Qwen2.5-32B, 1 node (4 GPUs), full offload**:
```
Steady state:
  OS baseline:    150 GB
  Optimizer:      4/4 × 32.76B × 12 = 393 GB
  Params:         4/4 × 32.76B × 2  =  66 GB
  Grad buffers:   4/4 × 32.76B × 4  = 131 GB  (fp32 for CPU Adam)
  DS comm bufs:   4 × 4 GB          =  16 GB
  Process:        4 × (2.0 + 0.33)  =   9 GB
  Dataloader:     4 × 2 × 0.5 GB    =   4 GB
  ─────────────────────────────────────────────
  Total:                              ~769 GB  (within 808 GB ✓)

Loading peak:
  4 × 32.76B × 2 × 0.75             = 197 GB
  + process + dataloader + OS        = 163 GB
  ─────────────────────────────────────────────
  Total:                              ~360 GB  (within 808 GB)

Peak = max(769, 360) = 769 GB
```

This is consistent with the observed ~571 GB at init (before optimizer states and grad buffers are fully allocated) followed by OOM during training for some configurations.

**Example — Qwen2.5-72B, 2 nodes (8 GPUs), full offload**:
```
Steady state:
  OS baseline:    150 GB
  Optimizer:      4/8 × 72.71B × 12 = 436 GB
  Params:         4/8 × 72.71B × 2  =  73 GB
  Grad buffers:   4/8 × 72.71B × 4  = 145 GB  (fp32 for CPU Adam)
  DS comm bufs:   4 × 4 GB          =  16 GB
  Process:        4 × 2.73 GB       =  11 GB
  Dataloader:     4 × 2 × 0.5 GB    =   4 GB
  ─────────────────────────────────────────────
  Total:                              ~835 GB  (exceeds 808 GB → OOM!)

→ Correctly predicts OOM; need 3+ nodes (12+ GPUs).
```

> **Key insight**: The per-GPU formula (Eq. 21b) gives `14 × 32.76B / 4 = 114.7 GB` per GPU × 4 = 459 GB. The actual node usage (~769 GB) is much higher because of three factors not in the per-GPU formula: (1) fp32 gradient copies for CPU Adam (+65 GB vs bf16), (2) OS baseline (~150 GB), and (3) DeepSpeed comm buffers + process overhead (~25 GB). For small models this difference is negligible, but for 32B+ it becomes the deciding factor between fitting and OOM.

### 7.5.2 Framework-Specific Factors

The CPU memory estimates in §7.5.1 differ between backends:

**Megatron (verl, current default):**
- Communication buffers are smaller (~0.5 GB/GPU for NCCL) vs DeepSpeed's ~4 GB/GPU for reduce/prefetch buckets
- Model loading via Ray actors: each loads HF model then converts to Megatron format (~50% per rank transient)
- **With PP=D, each rank only loads its pipeline stage** (`P/D` params), reducing loading peak by D×. This is critical for 100B+ models where the full-model loading peak would exceed 808 GB/node.
- Per-process overhead scales with stage size: `(2.0 + 0.01 × P_B/D) GB` per rank
- Optimizer offload via verl's `param_offload`/`optimizer_offload` flags
- No DeepSpeed-specific overheads (ZeRO-3 init, DS comm buffers)

**FSDP / DeepSpeed ZeRO-3 (legacy):**
- DeepSpeed's `CPUAdam` casts gradients to fp32, doubling gradient buffer cost
- DeepSpeed uses `reduce_bucket_size` + `prefetch_bucket_size` (~4 GB/GPU, double-buffered)
- ZeRO-3 init is greedy (~75% of full model per rank during loading)
- FSDP has lighter init (~50% per rank) but different all-gather/reduce-scatter buffers

**Common factors:**
- OS baseline: ~150 GB (measured on SUSE Linux / Grace ARM nodes)
- Per-process overhead: `2.0 + 0.01×P_B` GB (Python runtime, PyTorch, CUDA context)
- Dataloader workers: `W × 0.5` GB per rank

> **Bottom line**: The Megatron backend has significantly lower CPU overhead than DeepSpeed (no DS comm buffers, lighter init), which means larger models fit on fewer nodes.

### 7.6 Memory for Multi-Node Training

For multi-node setups with N_total = N_nodes × GPUs_per_node:
- FSDP shards across all N_total GPUs
- Communication buffers increase (inter-node bandwidth is lower)
- Add ~5% overhead for NCCL buffers in multi-node

### 7.7 SFT for 72B+ Models: Historical Context

> **Note (March 2026)**: With verl's Megatron backend + mbridge now supporting SFT with TP, the DeepSpeed ZeRO-3 approach below is **no longer the recommended path** for large-model SFT. Use Megatron SFT (Section 5.4) instead. This section is retained for historical reference and for users who may still use the FSDP/DeepSpeed pipeline.

#### The FSDP2+TP Problem

For SFT on 72B+ models, FSDP alone cannot fit the model on GPU — even with full CPU offloading, the bf16 weights of a 72B model (144 GB) exceed a single GPU's 96 GB HBM. The natural solution would be to combine FSDP with tensor parallelism (TP), where TP shards within a node and FSDP shards across nodes.

In theory, **FSDP2+TP** (via PyTorch's DTensor and Accelerate's `ParallelismConfig`) should work: TP=4 reduces per-GPU weight memory by 4×, and FSDP2 handles optimizer sharding across DP ranks. However, after extensive testing (7+ attempts across multiple approaches), we found this combination is **not production-ready** as of PyTorch 2.5 / Transformers 4.48:

- **DTensor + gradient clipping conflict**: `max_grad_norm` causes crashes when FSDP2 wraps TP-sharded parameters. The DTensor metadata is incompatible with the norm computation across mixed sharding dimensions.
- **CPU offload + FSDP2 + TP**: This three-way combination has no working examples in the PyTorch or HuggingFace ecosystem. Each pair works (FSDP2+TP without offload, FSDP2+offload without TP), but the triple combination fails with various internal errors.
- **Accelerate's ParallelismConfig**: While documented, it silently falls back to non-TP behavior in many configurations, making debugging extremely difficult.

#### The DeepSpeed ZeRO-3 Solution

**DeepSpeed ZeRO-3 with full CPU offload** is the proven alternative for large-model SFT. It is mathematically equivalent to FSDP with full sharding — ZeRO-3 partitions parameters, gradients, and optimizer states across all GPUs — but has mature, well-tested CPU offloading support.

Key properties:
- **No TP needed**: ZeRO-3 shards everything across all `N` GPUs, so with 8 GPUs each only holds `1/8` of model states
- **Full CPU offload**: Both parameters and optimizer states are offloaded to CPU, with on-demand streaming to GPU
- **Well-documented**: DeepSpeed ZeRO-3 + offload is one of the most widely used configurations for training large models on limited GPU memory

Memory formula (equivalent to `sft_fsdp_full_offload` with T=1, N=total_gpus):

```
M_SFT_DS_ZeRO3 ≈ 2×P_unit + A_checkpoint(B_micro) + 2×B_micro×S×V + 0.5 GB   [Eq. 10']
```

Where `P_unit` is the largest parameter group (one transformer layer, see Eq. 7 for exact formula), and all optimizer states + inactive parameters reside on CPU.

CPU memory per GPU:
```
M_cpu_per_gpu = (12P + 2P) / N = 14P / N                                       [Eq. 21b']
```

**Example**: Qwen2.5-72B on 2 nodes (8 GPUs):
- CPU offload per GPU: `14 × 72B / 8 ≈ 126 GB` (within 202 GB limit)
- GPU peak: `2×12×8192² + activation + logits ≈ 17 GB` (well within 96 GB)

#### Scaling Beyond: 405B+ SFT with Megatron TP+PP

> **Update (March 2026)**: With the Megatron backend now supporting automatic TP+PP search, 405B SFT fits at 16 nodes (64 GPUs) with TP=4, PP=4. The DeepSpeed ZeRO-3 approach described above is no longer needed for scale-out.

With Megatron TP+PP:
- **405B on 16 nodes (64 GPUs)**: TP=4, PP=4 → each GPU holds ~6.3B params, optimizer offload GPU ≈ 64 GB, CPU/node ≈ manageable
- **Key enabler**: PP-aware model loading — each rank only loads its pipeline stage (`P/D` params), keeping the loading peak within 808 GB/node
- **GRPO limitation**: 405B GRPO requires the reference model in CPU memory (`2P = 810 GB` per node), which exceeds the 808 GB node limit. GRPO for 405B would require either (a) sharding the ref model across nodes or (b) more CPU memory per node.

For models beyond 405B (hypothetical):
- SFT scales well with more PP stages — each doubling of PP halves per-stage memory
- GRPO is limited by the unsharded reference model on CPU
- The `estimate_nodes.py` tool can automatically determine minimum hardware for any model size

### 7.8 Megatron Backend for GRPO: Tensor & Pipeline Parallelism

#### Why FSDP Alone Has a Ceiling

FSDP shards **model states** (weights, gradients, optimizer) across GPUs, but **activations are not sharded** — each GPU computes a full forward/backward pass on its micro-batch independently. This means activation memory per GPU is fixed regardless of how many GPUs are added:

```
A_checkpoint(B_micro) = B_micro × S × h × (2L + 64 + 4aS/h)    [from Eq. 3]
```

For models where activation memory alone exceeds 96 GB (e.g., 70B+ with reasonable batch sizes), adding more FSDP GPUs does not help. **This is the fundamental limit of FSDP for GRPO actor training.**

#### Tensor Parallelism Shards Activations

Tensor parallelism (TP) splits individual matrix operations across `T` GPUs within a node. Each GPU computes only `1/T` of the attention heads and FFN columns, so activations are sharded by a factor of `T`:

```
A_checkpoint_TP = A_checkpoint / T                               [Eq. 22]
```

This directly addresses the FSDP ceiling. With TP=4 on a 4-GPU node, activation memory is reduced by 4×, enabling models that wouldn't fit with FSDP alone.

**Constraint**: TP requires all-reduce communication between GPUs at every transformer layer (twice per layer: after attention and after FFN). This must use high-bandwidth interconnect (NVLink), so **TP must stay within a single node**. On our GH200 nodes with 4 GPUs: `T ∈ {1, 2, 4}`.

#### Pipeline Parallelism Splits Layers Across Nodes

Pipeline parallelism (PP) partitions transformer layers across `D` pipeline stages, where each stage runs on a different set of GPUs:

```
L_per_stage = L / D                                              [Eq. 23]
```

This reduces per-GPU memory for model states proportionally, and activations partially:

```
M_states_per_stage = 16P / (N × D)    (approximate, layers aren't equal size)   [Eq. 23a]
A_per_stage = A_checkpoint(L/D) = BSh × (2L/D + 64 + 4aS/h)                    [Eq. 23b]
```

**Note**: `A_per_stage ≠ A_checkpoint / D`. Only the `2L` term (checkpoint storage across layers) scales with `1/D`. The per-layer recompute peak (`64 + 4aS/h`) is independent of PP degree since each stage still recomputes full per-layer activations. For large `L` the difference is small, but for models with few layers (e.g. 7B with L=28) and high PP degree, `A/D` would underestimate.

PP introduces pipeline bubbles (idle time), so it trades throughput for memory. The bubble fraction is approximately `(D-1) / (D-1 + micro_batches)`.

**When to use PP**: Only when TP alone is insufficient. For our hardware:
- TP=4 (one full node) is the first choice for large models
- PP=2+ is added automatically for models where TP=4 alone doesn't fit
- The estimator searches (T, D) jointly, preferring lower D (fewer pipeline bubbles)
- **TP is capped at `gpus_per_node`** (4 on Olivia) since TP requires intra-node NVLink bandwidth (~170 GB/s), while PP uses inter-node Slingshot CXI (~18-32 GB/s)
- Examples: 72B uses PP=2, 405B uses PP=4 for SFT

#### Combined Parallelism: TP + PP + DP

With Megatron, the total GPU count is partitioned as:

```
N_total = T × D × DP                                            [Eq. 24]
```

Where:
- `T` = tensor parallelism degree (within node, NVLink)
- `D` = pipeline parallelism degree (across nodes OK, uses inter-node network)
- `DP` = data parallelism degree (derived: `DP = N_total / (T × D)`)

**Batch size constraint**: The global batch must be divisible by `DP` (not `N_total` as with FSDP):

```
B_global mod DP = 0                                              [Eq. 24a]
```

#### Megatron Actor Update Memory

With Megatron TP+PP, the actor update phase memory becomes:

```
M_actor_megatron = M_states / DP + A_checkpoint(L/D) / T + M_overhead   [Eq. 25]
```

With distributed optimizer (Megatron's equivalent of FSDP optimizer sharding):

```
M_actor_megatron_dist_opt = (2P + 12P/DP) / (T × D) + A_checkpoint(L/D) / T + M_overhead   [Eq. 25a]
```

Where `12P/DP` accounts for optimizer states sharded across DP ranks, and `2P` is the bf16 weights for the local pipeline stage's TP shard.

#### Megatron Activation Recomputation

Megatron supports **selective activation recomputation**, which only recomputes specific modules (e.g., attention core) rather than entire layers. This provides a middle ground between full recomputation and no recomputation:

```
recompute_granularity=selective, recompute_modules=[core_attn]
```

This saves the memory-expensive attention softmax activations (`BaS²` per layer) while keeping the cheaper FFN activations cached.

#### Sequence Parallelism (SP)

When TP > 1, Megatron can additionally enable sequence parallelism, which shards the sequence dimension for operations that don't require cross-GPU communication (LayerNorm, dropout). This further reduces activation memory:

```
A_SP = A_non_parallel / T                                        [Eq. 26]
```

SP is essentially free when TP is already enabled — it adds no extra communication.

#### GRPO with Megatron: Phase Memory Summary

```
M_GRPO_megatron = max(
    (2P + KV_cache) / T + overhead,                    -- rollout (vLLM, TP-sharded)
    M_ref_megatron,                                    -- ref log-probs (TP+PP sharded)
    M_actor_megatron,                                  -- actor update (TP+PP+DP)
    M_weight_sync_megatron                             -- FSDP→vLLM weight sync
)                                                                [Eq. 27]
```

The key difference from FSDP-only is that the actor update phase now benefits from TP (activation sharding) and PP (layer sharding), breaking through the FSDP ceiling.

#### Benchmark Parallelism Configurations

The estimator automatically selects TP and PP based on model size and available GPUs. TP is capped at `gpus_per_node` (4) since it requires intra-node NVLink. PP is searched as powers of 2 up to `num_nodes`.

| Model Size | Min GPUs | Strategy | TP | PP | DP | Rationale |
|-----------|----------|----------|----|----|-----|-----------|
| 0.5B–7B | 1–4 | Megatron | 1 | 1 | N | Small enough for TP=1 |
| 14B | 4 | Megatron | 2 | 1 | 2 | GRPO needs TP=2 for activation sharding |
| 32B | 4 | Megatron | 4 | 1 | 1 | Full-node TP required |
| 72B (SFT) | 8 | Megatron | 4 | 2 | 1 | PP=2 splits layers across 2 nodes |
| 72B (GRPO) | 16 | Megatron | 4 | 2 | 2 | GRPO needs more DP for optimizer states |
| 405B (SFT) | 64 | Megatron | 4 | 4 | 4 | 126 layers ÷ 4 stages; 16 nodes |
| 405B (GRPO) | >256 | Megatron | 4 | — | — | Reference model CPU memory exceeds node limit |

> **Design choice**: The estimator searches (T, D) jointly at estimation time, preferring lower D (fewer pipeline bubbles) then lower T. TP is always capped at `gpus_per_node` since inter-node bandwidth is insufficient for TP's per-layer all-reduce.

---

## 8. Summary: Quick Estimation Formulas

All formulas use:
- `α = 0.15` (overhead factor, use 0.20 for large distributed jobs with dynamic shapes)
- Gradient checkpointing enabled (per-layer, with 2× recomputation peak)
- Activation term: `A = BSh × (2L + 64 + 4aS/h)` [from Eq. 3]
- **Default backend: Megatron** (via verl + mbridge for both SFT and GRPO)

### SFT (Megatron TP, optimizer offload) — RECOMMENDED
```
GPU: M_SFT ≈ (1+α) × 4P/(T×D) + A(B_micro, L/D)/T + 2×B_micro×S×V/T + 0.5 GB   [Eq. 10a]
CPU/gpu: optimizer states = 12P/(T×D×DP)
```

Key: activations are TP-sharded (÷T) and PP reduces layers (L/D), unlike FSDP where they are NOT split.

### SFT (Megatron TP, full offload) — RECOMMENDED for large models
```
GPU: M_SFT ≈ 2×P_unit/T + A(B_micro, L/D)/T + 2×B_micro×S×V/T + 0.5 GB          [Eq. 10b]
CPU/gpu: optimizer + params = (12+2)P/(T×D×DP)
```

### SFT (FSDP, full offload) — LEGACY
```
GPU: M_SFT ≈ 2×P_unit + A(B_micro) + 2×B_micro×S×V + 0.5 GB                      [Eq. 10]
CPU/node: M_cpu ≈ 150 GB + G/N × 18P + G × (5.0 + 0.01×P_B) GB                    [Eq. 28a]
```

> **Why Megatron is better for SFT**: With FSDP, activations are not sharded — adding more GPUs doesn't reduce activation memory. With Megatron TP=4, activation memory is 4× smaller, enabling much larger batch sizes. Measured: Qwen2.5-7B SFT with TP=2 fits batch_size=128 at 72.1 GB.

### GRPO (verl, Megatron backend, TP+PP+DP) — RECOMMENDED
```
M_GRPO_Megatron ≈ max(
    (2P + KV_cache) / T + 2 GB,                               -- rollout phase (vLLM, TP)
    2×P_unit/T + B_micro×S×h×2/T + 2×B_micro×S×V/T + 1 GB,    -- ref phase (TP-sharded, CPU-streamed)
    (1+α) × 4P/(T×D) + A(B_micro, L/D)/T + 2×B_micro×S×V/T,  -- actor phase (TP+PP, optim offloaded)
    2P/T + 0.5 GB                                              -- weight sync (TP→TP, no allgather)
)
```

> **Key insight**: With Megatron, the weight sync spike is much smaller than with FSDP because both actor and vLLM use the same TP degree — sync is TP-shard to TP-shard, no allgather needed. The FSDP version has a much larger spike: `2P/N + 2P/T + allgather_buffer`.

### GRPO (verl, FSDP backend) — LEGACY
```
M_GRPO_FSDP ≈ max(
    (2P + KV_cache) / T + 2 GB,                               -- rollout phase
    B_micro × S × h × 2 + 2×B_micro×S×V + 1 GB,              -- ref phase
    (1+α) × 4P/N + A(B_micro) + 2×B_micro×S×V + 0.5 GB,      -- actor phase
    2P/N + 2P/T + allgather_buffer                             -- weight sync spike
)
```

> **FSDP limitation**: Activations are NOT sharded by FSDP. For models 14B+, the actor update phase hits a memory ceiling that cannot be overcome by adding more GPUs. Megatron TP is required.

### When to Use Each Backend

> **As of March 2026**, we use **verl for everything** (both SFT and GRPO). The Megatron backend is the default for all model sizes, providing TP for activation sharding and CPU offloading via mbridge.

**SFT (recommended: Megatron via verl + mbridge):**

| Condition | Backend | Reason |
|-----------|---------|--------|
| All model sizes | Megatron TP + CPU offload | TP shards activations; CPU offload via param_offload/optimizer_offload; unified verl pipeline |
| Model ≤ 7B | Megatron TP=1–2 | Small enough for low TP; TP=2 doubles max batch size |
| Model 14B–32B | Megatron TP=4 | Full-node TP for activation headroom |
| Model 72B+ | Megatron TP=4, PP=2+ | Layers split across nodes via pipeline parallelism; PP degree auto-selected |

> **Legacy alternatives**: FSDP (Section 5.2–5.3) and DeepSpeed ZeRO-3 (Section 7.7) still work but are no longer the recommended path. Megatron SFT provides better throughput at all scales because TP shards activations, enabling larger batch sizes.

**GRPO (Megatron via verl):**

| Condition | Backend | Reason |
|-----------|---------|--------|
| Model ≤ 3B | Megatron TP=1 | Activations fit easily |
| Model 7B | Megatron TP=2–4 | TP=4 enables 4× larger batches than TP=2 (measured: 32 vs 8) |
| Model 14B–32B | Megatron TP=4 | Full-node TP required for actor training activations |
| Model 72B+ | Megatron TP=4, PP=2+ | Layers must be split across nodes; PP degree auto-selected |

### Rules of Thumb

| Model Size | Min GPUs (SFT) | TP/PP (SFT) | Min GPUs (GRPO) | TP/PP (GRPO) |
|------------|----------------|-------------|-----------------|--------------|
| 0.5B–3B | 1 | TP=1 | 1 | TP=1 |
| 7B–8B | 1 | TP=1 | 1 | TP=1 |
| 14B | 4 | TP=1 | 4 | TP=2 |
| 32B | 4 | TP=2 | 4 | TP=4 |
| 72B | 8 | TP=4, PP=2 | 16 | TP=4, PP=2 |
| 405B | 64 | TP=4, PP=4 | >256 | Does not fit (CPU) |

> All configurations use verl with Megatron backend. TP is capped at 4 (gpus_per_node on Olivia) since TP requires intra-node NVLink. PP is used across nodes for models that don't fit with TP alone.

> These are approximate lower bounds for B_micro=4, S=4096. Actual requirements depend on batch size and sequence length.

---

## 9. Notation Reference

| Symbol | Meaning |
|--------|---------|
| P | Total model parameters |
| h | Hidden dimension |
| L | Number of transformer layers |
| a | Number of attention heads |
| V | Vocabulary size |
| N | Number of GPUs (FSDP sharding / total) |
| T | Tensor parallelism degree (within node) |
| D | Pipeline parallelism degree (stages) |
| DP | Data parallelism degree = N / (T × D) |
| B | Global batch size |
| B_micro | Micro-batch size per GPU = B / (DP × GA) |
| S | Sequence length (total) |
| S_p, S_r | Prompt / response length |
| G | GRPO group size (rollouts per prompt) |
| GA | Gradient accumulation steps |
| GC | Gradient checkpointing flag |
| P_unit | Params in largest FSDP wrapping unit |
| SP | Sequence parallelism (enabled when T > 1) |
| G | GPUs per node (4 on GH200) |
| W | Dataloader workers per rank (default 2) |
| K | Number of nodes (N = G × K) |
| P_B | Model parameters in billions (P / 10⁹) |

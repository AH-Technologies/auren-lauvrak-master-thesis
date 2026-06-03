#!/usr/bin/env python3
"""Identify reasoning heads via EAP-IG circuit discovery.

Follows the Thinking Sparks (Park et al., 2025) methodology:
1. Build clean/corrupted prompt pairs (reasoning vs direct prefix)
2. Run EAP-IG attribution across all attention heads
3. Rank heads by importance and save results + heatmap

Supports GPU (fast) and CPU (slower, for when no GPUs available).

Requires: transformer_lens, eap (from hannamw/eap-ig), datasets, seaborn

Usage:
  python -m reasoning_head_analysis.identify_heads --model Qwen/Qwen2.5-1.5B-Instruct
  python -m reasoning_head_analysis.identify_heads --model path/to/checkpoint --device cpu --n_pairs 50
"""
import argparse
import gc
import json
import logging
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformer_lens import HookedTransformer
from transformer_lens.loading_from_pretrained import OFFICIAL_MODEL_NAMES
from eap.graph import Graph
from eap.attribute import attribute
import eap.utils


class _TokenizerShim:
    """Lightweight stand-in for HookedTransformer when only tokenization is needed.

    Avoids loading the full model weights on CPU for pair construction.
    """
    def __init__(self, model_name):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def to_tokens(self, text, prepend_bos=True):
        ids = self.tokenizer.encode(text, add_special_tokens=prepend_bos)
        return torch.tensor([ids])


def patch_eap_for_multidevice():
    """Monkey-patch eap.utils.make_hooks_and_matrices to handle multi-device models.

    The original activation_hook assumes all activations are on the same device as
    activation_difference. With pipeline parallelism, activations from different layers
    land on different GPUs. This patch moves them to activation_difference's device.
    """
    from functools import partial
    from einops import einsum

    def make_hooks_and_matrices_patched(model, graph, batch_size, n_pos, scores):
        # Force all EAP-IG internal tensors to cuda:0 (where embeddings live)
        eap_device = torch.device('cuda:0')
        separate_activations = model.cfg.use_normalization_before_and_after and scores is None
        if separate_activations:
            activation_difference = torch.zeros(
                (2, batch_size, n_pos, graph.n_forward, model.cfg.d_model),
                device=eap_device, dtype=model.cfg.dtype)
        else:
            activation_difference = torch.zeros(
                (batch_size, n_pos, graph.n_forward, model.cfg.d_model),
                device=eap_device, dtype=model.cfg.dtype)

        target_device = eap_device

        fwd_hooks_clean = []
        fwd_hooks_corrupted = []
        bwd_hooks = []

        def activation_hook(index, activations, hook, add=True):
            acts = activations.detach().to(target_device)
            if separate_activations:
                if add:
                    activation_difference[0, :, :, index] += acts
                else:
                    activation_difference[1, :, :, index] += acts
            else:
                if add:
                    activation_difference[:, :, index] += acts
                else:
                    activation_difference[:, :, index] -= acts

        _grad_hook_called = [False]  # mutable flag for debug

        def gradient_hook(prev_index, bwd_index, gradients, hook):
            if not _grad_hook_called[0]:
                print(f"[PATCH DEBUG] gradient_hook first call: gradients.device={gradients.device}, "
                      f"target_device={target_device}, act_diff.device={activation_difference.device}, "
                      f"scores.device={scores.device if scores is not None else 'None'}")
                _grad_hook_called[0] = True
            grads = gradients.detach().to(target_device)
            if grads.ndim == 3:
                grads = grads.unsqueeze(2)
            # CHUNKED einsum: a single contraction over the full
            # activation_difference[:, :, :prev_index] (~26.8 GB at pos=1024
            # on 32B) forces torch.einsum to materialize a contiguous copy
            # of the slice, OOMing cuda:0. Chunk over the forward dim so each
            # einsum sees only a slice that fits comfortably.
            chunk_size = 512  # 256 was correct memory-wise but had ~70k
                              # kernel launches per pair (3:32/pair × 72 ≈ 4h).
                              # 512 halves launches; chunk peak ~5.4 GB fits.
            for cs in range(0, prev_index, chunk_size):
                ce = min(cs + chunk_size, prev_index)
                s_chunk = einsum(
                    activation_difference[:, :, cs:ce], grads,
                    'batch pos forward hidden, batch pos backward hidden -> forward backward')
                s_chunk = s_chunk.squeeze(1)
                scores[cs:ce, bwd_index] += s_chunk.to(scores.device)

        node = graph.nodes['input']
        fwd_index = graph.forward_index(node)
        fwd_hooks_corrupted.append((node.out_hook, partial(activation_hook, fwd_index)))
        fwd_hooks_clean.append((node.out_hook, partial(activation_hook, fwd_index, add=False)))

        for layer in range(graph.cfg['n_layers']):
            node = graph.nodes[f'a{layer}.h0']
            fwd_index = graph.forward_index(node)
            fwd_hooks_corrupted.append((node.out_hook, partial(activation_hook, fwd_index)))
            fwd_hooks_clean.append((node.out_hook, partial(activation_hook, fwd_index, add=False)))
            prev_index = graph.prev_index(node)
            for i, letter in enumerate('qkv'):
                bwd_index = graph.backward_index(node, qkv=letter)
                bwd_hooks.append((node.qkv_inputs[i], partial(gradient_hook, prev_index, bwd_index)))

            node = graph.nodes[f'm{layer}']
            fwd_index = graph.forward_index(node)
            bwd_index = graph.backward_index(node)
            prev_index = graph.prev_index(node)
            fwd_hooks_corrupted.append((node.out_hook, partial(activation_hook, fwd_index)))
            fwd_hooks_clean.append((node.out_hook, partial(activation_hook, fwd_index, add=False)))
            bwd_hooks.append((node.in_hook, partial(gradient_hook, prev_index, bwd_index)))

        node = graph.nodes['logits']
        prev_index = graph.prev_index(node)
        bwd_index = graph.backward_index(node)
        bwd_hooks.append((node.in_hook, partial(gradient_hook, prev_index, bwd_index)))

        return (fwd_hooks_corrupted, fwd_hooks_clean, bwd_hooks), activation_difference

    # Apply the monkey-patch — must patch both the utils module AND the attribute
    # module (which imported the function at load time via `from .utils import ...`)
    import eap.attribute as eap_attribute
    eap.utils.make_hooks_and_matrices = make_hooks_and_matrices_patched
    eap_attribute.make_hooks_and_matrices = make_hooks_and_matrices_patched
    logger.info("Patched eap.utils.make_hooks_and_matrices for multi-device support")


def _auto_layer_split(n_layers, n_gpus):
    """Default non-uniform split: fewer layers on cuda:0 (which also holds embed
    and the EAP activation_difference buffer) and on cuda:n-1 (which holds
    unembed + ln_final). Mid GPUs get the spillover.

    For 64 layers / 4 GPUs returns [12, 18, 18, 16].
    """
    if n_gpus == 1:
        return [n_layers]
    base = n_layers // n_gpus
    # cuda:0 takes ~5 layers worth less (embed ~1.5GiB + activation_difference ~3GiB),
    # cuda:n-1 takes ~1.5 layers worth less (unembed ~1.5GiB). Redistribute to mid GPUs.
    cuda0_offset = min(4, base - 1)
    last_offset = min(2, base - 1) if n_gpus > 2 else 0
    split = [base] * n_gpus
    split[0] -= cuda0_offset
    if n_gpus > 1:
        split[-1] -= last_offset
    extra = cuda0_offset + last_offset + (n_layers - sum(split))
    # Distribute extra across mid GPUs (or cuda:1 if n_gpus==2)
    mid = list(range(1, n_gpus - 1)) if n_gpus > 2 else [1] if n_gpus > 1 else [0]
    for k in range(extra):
        split[mid[k % len(mid)]] += 1
    assert sum(split) == n_layers, f"split {split} != {n_layers}"
    return split


def distribute_model(model, n_gpus, layer_split=None):
    """Distribute a HookedTransformer across GPUs with a non-uniform layer split.

    Patches transformer_lens.utilities.devices.get_device_for_block_index so TL's
    forward loop transfers residuals to the correct GPU per block, even when the
    split is non-uniform.
    """
    n_layers = model.cfg.n_layers
    if layer_split is None:
        layer_split = _auto_layer_split(n_layers, n_gpus)
    assert len(layer_split) == n_gpus, f"layer_split has {len(layer_split)} entries, expected {n_gpus}"
    assert sum(layer_split) == n_layers, f"layer_split sums to {sum(layer_split)}, expected {n_layers}"

    # Build per-block device index map
    block_to_gpu = []
    for gpu_idx, count in enumerate(layer_split):
        block_to_gpu.extend([gpu_idx] * count)

    logger.info(f"Pipeline parallelism: distributing {n_layers} layers across {n_gpus} GPUs")
    logger.info(f"  Layer split: {layer_split}")

    # Configure TransformerLens's built-in multi-device support
    model.cfg.n_devices = n_gpus
    model.cfg.device = torch.device("cuda:0")

    # Move embedding to GPU 0
    model.embed.to("cuda:0")
    if hasattr(model, "pos_embed"):
        model.pos_embed.to("cuda:0")
    if hasattr(model, "hook_embed"):
        model.hook_embed.to("cuda:0")

    # Move blocks to their assigned GPUs and log boundaries
    cur = 0
    for gpu_idx, count in enumerate(layer_split):
        for j in range(count):
            model.blocks[cur + j].to(f"cuda:{gpu_idx}")
        logger.info(f"  cuda:{gpu_idx}: layers {cur}-{cur + count - 1} ({count} layers)")
        cur += count

    # Move final layernorm and unembed to last GPU
    last_dev = f"cuda:{n_gpus - 1}"
    model.ln_final.to(last_dev)
    model.unembed.to(last_dev)
    if hasattr(model, "hook_ln_final"):
        model.hook_ln_final.to(last_dev)

    # Patch TL's per-block device lookup to honor our non-uniform mapping.
    # HookedTransformer.forward calls devices.get_device_for_block_index(i, cfg)
    # to move the residual stream to the right GPU between blocks.
    import transformer_lens.utilities.devices as tl_devices
    def _patched_get_device(index, cfg, device=None):
        return torch.device(f"cuda:{block_to_gpu[index]}")
    tl_devices.get_device_for_block_index = _patched_get_device
    logger.info("Patched transformer_lens.utilities.devices.get_device_for_block_index")

    return model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
# Prompt construction (Thinking Sparks A.2)
# ═══════════════════════════════════════════════════════════════════════

# System prompt matches Qwen2.5-Math's tokenizer-default chat template — this
# is the distribution the base and GRPO checkpoints were trained on.
SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."

# Length-matched (clean, corrupted) assistant-prefix pairs. The clean prefix
# steers the model into CoT mode; the corrupted prefix steers it into
# direct-answer mode. Chosen empirically via the prefix-steering diagnostic
# (reasoning_head_analysis/test_reasoning_prefix.py): all three pairs produce
# 8–17 nats of KL divergence at the prefix boundary on both base and
# GRPO-trained Qwen2.5-Math-1.5B.
PREFIX_PAIRS = [
    # 6 tokens — strongest signal (~17 nats)
    ("To solve this problem, we",        "The answer is \\boxed{"),
    # 7 tokens
    ("Let's think step by step.",        "The final answer is \\boxed{"),
    # 8 tokens
    ("Let me solve this step by step.",  "The answer to this is \\boxed{"),
]


# Map from model architectures to known transformer_lens names
ARCH_TO_TL_NAME = {
    "Qwen2ForCausalLM": "Qwen/Qwen2.5-1.5B",
    "Qwen2_5_ForCausalLM": "Qwen/Qwen2.5-1.5B",
}


def load_hooked_model(model_name, device="cpu", dtype=torch.float32):
    """Load a model into HookedTransformer, handling local checkpoints.

    If model_name is in transformer_lens's registry, load directly.
    Otherwise, load via HuggingFace and pass as hf_model, using the
    architecture to find a compatible transformer_lens name.
    """
    # Check if it's a known transformer_lens model
    known_names = set(OFFICIAL_MODEL_NAMES)
    if model_name in known_names:
        logger.info(f"Loading {model_name} directly via transformer_lens")
        return HookedTransformer.from_pretrained(model_name, device=device, dtype=dtype)

    # Local checkpoint or unknown HF model — load via AutoModel
    logger.info(f"Loading {model_name} via HuggingFace AutoModel...")
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=dtype, trust_remote_code=True,
    )
    arch = type(hf_model).__name__
    logger.info(f"Architecture: {arch}")

    # Find a matching transformer_lens template
    tl_name = ARCH_TO_TL_NAME.get(arch)
    if tl_name is None:
        # Try to match by model config
        n_layers = hf_model.config.num_hidden_layers
        n_heads = hf_model.config.num_attention_heads
        hidden = hf_model.config.hidden_size
        logger.warning(f"Unknown arch {arch} ({n_layers}L/{n_heads}H/{hidden}D), "
                       f"trying Qwen/Qwen2.5-1.5B as template")
        tl_name = "Qwen/Qwen2.5-1.5B"

    logger.info(f"Using transformer_lens template: {tl_name}")
    model = HookedTransformer.from_pretrained(
        tl_name, hf_model=hf_model, device=device, dtype=dtype,
    )
    return model


def make_chat_prompt(question):
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def find_matched_prefixes(model):
    """Return the curated (clean, corrupted) prefix pairs, verifying equal
    token length under this model's tokenizer."""
    matched = []
    for clean, corrupt in PREFIX_PAIRS:
        cl = model.to_tokens(clean, prepend_bos=False).shape[1]
        dl = model.to_tokens(corrupt, prepend_bos=False).shape[1]
        if cl == dl:
            matched.append((clean, corrupt))
        else:
            logger.warning(
                f"Dropping length-mismatched pair ({cl} vs {dl} tokens): "
                f"{clean!r} / {corrupt!r}"
            )
    return matched


def load_control_prompts(n_per_type=100, seed=42):
    """Load non-reasoning control prompts from diverse NLP tasks.

    Returns a shuffled list of prompt strings (not wrapped in chat template).
    Sources:
      - SimpleQA: factual recall
      - Tatoeba: translation
      - PAWS: paraphrase detection
    """
    rng = random.Random(seed)
    prompts = []

    # 1. SimpleQA — factual recall
    logger.info("Loading SimpleQA (basicv8vc/SimpleQA)...")
    try:
        ds = load_dataset("basicv8vc/SimpleQA", split="test")
        indices = list(range(len(ds)))
        rng.shuffle(indices)
        for i in indices[:n_per_type]:
            prompts.append(ds[i]["problem"])
    except Exception as e:
        logger.warning(f"Failed to load SimpleQA: {e}")

    # 2. Tatoeba — translation
    logger.info("Loading Tatoeba (Helsinki-NLP/tatoeba_mt, eng-fra)...")
    try:
        ds = load_dataset("Helsinki-NLP/tatoeba_mt", "eng-fra", split="test")
        indices = list(range(len(ds)))
        rng.shuffle(indices)
        for i in indices[:n_per_type]:
            prompts.append(f"Translate to French: {ds[i]['sourceString']}")
    except Exception as e:
        logger.warning(f"Failed to load Tatoeba: {e}")

    # 3. PAWS — paraphrase
    logger.info("Loading PAWS (google-research-datasets/paws, labeled_final)...")
    try:
        ds = load_dataset("google-research-datasets/paws", "labeled_final", split="test")
        paraphrase_indices = [i for i in range(len(ds)) if ds[i]["label"] == 1]
        rng.shuffle(paraphrase_indices)
        for i in paraphrase_indices[:n_per_type]:
            prompts.append(f"Paraphrase: {ds[i]['sentence1']}")
    except Exception as e:
        logger.warning(f"Failed to load PAWS: {e}")

    logger.info(f"Loaded {len(prompts)} control prompts")
    rng.shuffle(prompts)
    return prompts


def pad_to_match(model, text_a, text_b):
    """Pad the shorter text with pad tokens so both tokenize to the same length.

    Returns (text_a, text_b) with padding applied, or None if alignment fails.
    """
    pad_token = model.tokenizer.pad_token
    if pad_token is None:
        logger.warning("No pad token available")
        return None

    len_a = model.to_tokens(text_a, prepend_bos=True).shape[1]
    len_b = model.to_tokens(text_b, prepend_bos=True).shape[1]

    # Iterative padding — some tokenizers merge pad tokens unpredictably
    for _ in range(10):
        if len_a == len_b:
            return (text_a, text_b)
        if len_a < len_b:
            text_a = text_a + pad_token * (len_b - len_a)
        else:
            text_b = text_b + pad_token * (len_a - len_b)
        len_a = model.to_tokens(text_a, prepend_bos=True).shape[1]
        len_b = model.to_tokens(text_b, prepend_bos=True).shape[1]

    if len_a == len_b:
        return (text_a, text_b)
    logger.warning(f"Padding failed: {len_a} vs {len_b} tokens after 10 iterations")
    return None


def build_pairs_differential(model, n_pairs=300, dataset="aime", seed=42, max_seq_len=None):
    """Build clean/corrupted pairs: math (clean) vs non-reasoning control (corrupted).

    Both sides use the same chat template and system prompt, so general language
    heads cancel out. Only heads differentially important for reasoning remain.
    """
    rng = random.Random(seed)

    # Load math questions (same logic as build_pairs)
    if dataset == "aime":
        logger.info("Loading AIME (AI-MO/aimo-validation-aime)...")
        ds = load_dataset("AI-MO/aimo-validation-aime", split="train")
        questions = [ds[i]["problem"] for i in range(len(ds))]
    elif dataset == "math":
        logger.info("Loading MATH (nlile/hendrycks-MATH-benchmark)...")
        ds = load_dataset("nlile/hendrycks-MATH-benchmark", split="train")
        indices = list(range(len(ds)))
        rng.shuffle(indices)
        questions = [ds[i]["problem"] for i in indices[:500]]
    else:
        logger.info("Loading GSM8K...")
        ds = load_dataset("openai/gsm8k", "main", split="train")
        indices = list(range(len(ds)))
        rng.shuffle(indices)
        questions = [ds[i]["question"] for i in indices[:500]]

    logger.info(f"Loaded {len(questions)} math questions")

    # Load control prompts
    control_prompts = load_control_prompts(n_per_type=100, seed=seed)
    if not control_prompts:
        raise RuntimeError("No control prompts loaded — check dataset availability")

    pairs = []
    skipped_long = 0
    for i, control in enumerate(control_prompts):
        if len(pairs) >= n_pairs:
            break
        math_q = rng.choice(questions)
        clean = make_chat_prompt(math_q)
        corrupted = make_chat_prompt(control)

        result = pad_to_match(model, clean, corrupted)
        if result is None:
            continue
        clean, corrupted = result
        if max_seq_len is not None:
            if model.to_tokens(clean, prepend_bos=True).shape[1] > max_seq_len:
                skipped_long += 1
                continue
        pairs.append((clean, corrupted, 0))

    if skipped_long:
        logger.info(f"Skipped {skipped_long} differential pairs exceeding max_seq_len={max_seq_len}")
    logger.info(f"Built {len(pairs)} differential prompt pairs")
    return pairs


def build_pairs(model, n_pairs=300, dataset="aime", max_seq_len=None):
    """Build clean/corrupted prompt pairs from math questions.

    Args:
        dataset: "aime" (AI-MO/aimo-validation-aime, as in Thinking Sparks)
                 or "gsm8k" (openai/gsm8k)
    """
    matched = find_matched_prefixes(model)
    assert matched, "No matched-length prefix pairs found!"
    logger.info(f"Found {len(matched)} matched prefix pairs")

    if dataset == "aime":
        logger.info("Loading AIME (AI-MO/aimo-validation-aime)...")
        ds = load_dataset("AI-MO/aimo-validation-aime", split="train")
        questions = [ds[i]["problem"] for i in range(len(ds))]
    elif dataset == "math":
        logger.info("Loading MATH (nlile/hendrycks-MATH-benchmark)...")
        ds = load_dataset("nlile/hendrycks-MATH-benchmark", split="train")
        indices = list(range(len(ds)))
        random.shuffle(indices)
        questions = [ds[i]["problem"] for i in indices[:500]]
    else:
        logger.info("Loading GSM8K...")
        ds = load_dataset("openai/gsm8k", "main", split="train")
        indices = list(range(len(ds)))
        random.shuffle(indices)
        questions = [ds[i]["question"] for i in indices[:500]]

    logger.info(f"Loaded {len(questions)} questions")

    pairs = []
    skipped_long = 0
    for q in questions:
        if len(pairs) >= n_pairs:
            break
        r, d = random.choice(matched)
        chat = make_chat_prompt(q)
        clean, corrupt = chat + r, chat + d
        n_clean = model.to_tokens(clean).shape[1]
        if n_clean != model.to_tokens(corrupt).shape[1]:
            continue
        if max_seq_len is not None and n_clean > max_seq_len:
            skipped_long += 1
            continue
        pairs.append((clean, corrupt, 0))

    if skipped_long:
        logger.info(f"Skipped {skipped_long} pairs exceeding max_seq_len={max_seq_len}")
    logger.info(f"Built {len(pairs)} prompt pairs")
    return pairs


# ═══════════════════════════════════════════════════════════════════════
# EAP-IG attribution
# ═══════════════════════════════════════════════════════════════════════

class EAPDataset(Dataset):
    def __init__(self, pairs):
        self.data = pairs
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.data[idx]


def collate_fn(batch):
    return [b[0] for b in batch], [b[1] for b in batch], [b[2] for b in batch]


class _CleanupDataLoader:
    """Wraps a DataLoader to call torch.cuda.empty_cache() + gc.collect()
    between iterations. Without this, on 32B at pos=1024 the cuda:0 watermark
    after pair 1 stays high enough that pair 2 OOMs on a routine forward
    allocation. Caching allocator's reserved-but-unallocated memory needs to
    be released to reclaim it for new allocation patterns."""
    def __init__(self, dl):
        self._dl = dl
    def __iter__(self):
        for item in self._dl:
            yield item
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    def __len__(self):
        return len(self._dl)


def kl_divergence_metric(logits, clean_logits, input_lengths, labels):
    """KL(clean || model) at the last non-padded position."""
    batch_size = logits.shape[0]
    kl_total = torch.tensor(0.0, device=logits.device, dtype=torch.float32)
    for i in range(batch_size):
        last_pos = input_lengths[i] - 1
        clean_lp = F.log_softmax(clean_logits[i, last_pos].float(), dim=-1)
        model_lp = F.log_softmax(logits[i, last_pos].float(), dim=-1)
        kl = (clean_lp.exp() * (clean_lp - model_lp)).sum()
        kl_total = kl_total + kl
    return kl_total / batch_size


def worker(rank, n_gpus, model_name, all_pairs, ig_steps, result_dict, device_override=None, load_lock=None):
    """Run EAP-IG on a shard of the data."""
    if device_override == "cpu":
        device = "cpu"
        dtype = torch.float32
    else:
        device = f"cuda:{rank}"
        torch.cuda.set_device(device)
        dtype = torch.float16

    shard_size = len(all_pairs) // n_gpus
    start = rank * shard_size
    end = start + shard_size if rank < n_gpus - 1 else len(all_pairs)
    shard = all_pairs[start:end]
    logger.info(f"[{device}] Processing pairs {start}-{end} ({len(shard)} pairs)")

    # Serialize model loading to avoid OOM from simultaneous CPU loads
    logger.info(f"[{device}] Waiting for load lock..." if load_lock else f"[{device}] Loading model ({dtype})...")
    t_load = time.time()
    if load_lock:
        load_lock.acquire()
        logger.info(f"[{device}] Loading model ({dtype})...")
    try:
        model = load_hooked_model(model_name, device=device, dtype=dtype)
    finally:
        if load_lock:
            load_lock.release()
    model.cfg.use_attn_result = True
    model.cfg.use_split_qkv_input = True
    model.cfg.use_hook_mlp_in = True
    model.cfg.ungroup_grouped_query_attention = True
    model.setup()
    # Freeze weights — EAP-IG only needs gradients w.r.t. interpolated input.
    for p in model.parameters():
        p.requires_grad_(False)
    logger.info(f"[{device}] Model loaded in {time.time() - t_load:.1f}s")

    graph = Graph.from_model(model)
    dataloader = DataLoader(EAPDataset(shard), batch_size=1, shuffle=False, collate_fn=collate_fn)

    logger.info(f"[{device}] Starting EAP-IG: {len(shard)} pairs x {ig_steps} IG steps")
    t0 = time.time()
    attribute(
        model=model, graph=graph, dataloader=dataloader,
        metric=kl_divergence_metric, method="EAP-IG-inputs",
        ig_steps=ig_steps, quiet=False,
    )
    elapsed = time.time() - t0
    logger.info(f"[{device}] EAP-IG done in {elapsed:.0f}s ({elapsed/60:.1f} min)")

    result_dict[rank] = graph.scores.cpu() * len(shard)


# ═══════════════════════════════════════════════════════════════════════
# Head scoring and visualization
# ═══════════════════════════════════════════════════════════════════════

def extract_head_importance(graph, n_layers, n_heads):
    """Compute per-head importance from EAP-IG edge scores."""
    head_scores = torch.zeros(n_layers, n_heads)
    for layer in range(n_layers):
        for head in range(n_heads):
            node = graph.nodes[f"a{layer}.h{head}"]
            fwd_idx = graph.forward_index(node, attn_slice=False)
            outgoing = graph.scores[fwd_idx, :].abs().sum().item()
            incoming = 0
            for letter in "qkv":
                bwd_idx = graph.backward_index(node, qkv=letter, attn_slice=False)
                incoming += graph.scores[:, bwd_idx].abs().sum().item()
            head_scores[layer, head] = outgoing + incoming
    return head_scores


def plot_heatmap(head_scores, output_path):
    """Save head importance heatmap."""
    n_layers, n_heads = head_scores.shape
    try:
        import seaborn as sns
        fig, ax = plt.subplots(figsize=(max(10, n_heads * 0.6), max(6, n_layers * 0.3)))
        sns.heatmap(
            head_scores.numpy(), ax=ax,
            xticklabels=[f"H{h}" for h in range(n_heads)],
            yticklabels=[f"L{l}" for l in range(n_layers)],
            cmap="Reds",
        )
    except ImportError:
        fig, ax = plt.subplots(figsize=(max(10, n_heads * 0.6), max(6, n_layers * 0.3)))
        im = ax.imshow(head_scores.numpy(), cmap="Reds", aspect="auto")
        ax.set_xticks(range(n_heads), [f"H{h}" for h in range(n_heads)])
        ax.set_yticks(range(n_layers), [f"L{l}" for l in range(n_layers)])
        fig.colorbar(im)

    ax.set_xlabel("Head")
    ax.set_ylabel("Layer")
    ax.set_title("EAP-IG: Attention Head Importance (reasoning vs direct)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info(f"Saved heatmap to {output_path}")


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Identify reasoning heads via EAP-IG")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-Math-1.5B")
    parser.add_argument("--n_pairs", type=int, default=100, help="Number of prompt pairs")
    parser.add_argument("--ig_steps", type=int, default=100, help="Integrated gradients steps")
    parser.add_argument("--top_n", type=int, default=5000, help="Top-n edges to keep")
    parser.add_argument("--threshold", type=float, default=0.1,
                        help="Edge-score threshold tau for circuit simplification "
                             "(Thinking Sparks A.2). Applied after top-n, with isolated-node pruning.")
    parser.add_argument("--dataset", type=str, default="aime", choices=["aime", "gsm8k", "math"],
                        help="Dataset for prompt pairs: 'aime' (default, as in paper), 'gsm8k', or 'math'")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--device", type=str, default=None,
                        help="Force device: 'cpu' or 'cuda' (default: auto-detect)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory (default: reasoning_head_analysis/results/<model>)")
    parser.add_argument("--method", type=str, default="eap_ig",
                        choices=["eap_ig", "differential_eap_ig"],
                        help="Attribution method: 'eap_ig' (CoT vs direct prefix) or "
                             "'differential_eap_ig' (math vs non-reasoning control)")
    parser.add_argument("--pipeline_gpus", type=int, default=0,
                        help="Split model across N GPUs via pipeline parallelism (for large models). "
                             "When set, uses all N GPUs for one model instead of data parallelism.")
    parser.add_argument("--pipeline_split", type=str, default=None,
                        help="Comma-separated layer counts per GPU (e.g. '12,18,18,16' for 64L/4GPU). "
                             "Default: auto-balance with fewer layers on cuda:0 (which also holds "
                             "the embed table and EAP activation_difference buffer).")
    parser.add_argument("--max_seq_len", type=int, default=None,
                        help="Skip prompt pairs whose tokenized length exceeds this. "
                             "Critical for large models on multi-GPU pipelines: backward-pass "
                             "memory scales as O(pos^2 * n_heads * n_layers) on cuda:0. "
                             "Recommended: 1024 for 32B on 4xH100/GH200.")
    parser.add_argument("--pairs_path", type=str, default=None,
                        help="Path to a jsonl with pre-built (clean, corrupted) pairs from "
                             "build_correctness_pairs.py. Bypasses prefix-based pair construction.")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Determine device
    if args.device:
        use_cpu = args.device == "cpu"
    else:
        use_cpu = not torch.cuda.is_available()

    n_gpus = 0 if use_cpu else torch.cuda.device_count()
    device_str = "cpu" if use_cpu else f"{n_gpus} GPU(s)"

    safe_model = args.model.replace("/", "_").replace(".", "_")
    output_dir = args.output_dir or os.path.join("reasoning_head_analysis", "results", safe_model)
    os.makedirs(output_dir, exist_ok=True)

    logger.info(f"Model: {args.model}")
    logger.info(f"Device: {device_str}")
    logger.info(f"Config: {args.n_pairs} pairs, {args.ig_steps} IG steps, top-{args.top_n} edges")
    logger.info(f"Output: {output_dir}")

    if use_cpu:
        n_threads = torch.get_num_threads()
        logger.info(f"CPU threads: {n_threads}")

    # Build dataset — use lightweight tokenizer shim to avoid loading full weights
    logger.info("Building prompt pairs...")
    t_build = time.time()
    if args.pairs_path:
        # Load pre-built correctness pairs.
        logger.info(f"Loading pre-built pairs from {args.pairs_path}")
        tokenizer_shim = _TokenizerShim(args.model)
        all_pairs = []
        skipped_roundtrip = 0
        skipped_too_long = 0
        with open(args.pairs_path) as f:
            for line in f:
                rec = json.loads(line)
                clean_text = rec["clean_text"]
                corr_text = rec["corrupted_text"]
                exp_len = rec["target_length"]
                # Verify length round-trip preserves expected length.
                n_clean = tokenizer_shim.to_tokens(clean_text, prepend_bos=True).shape[1]
                n_corr = tokenizer_shim.to_tokens(corr_text, prepend_bos=True).shape[1]
                if n_clean != n_corr:
                    skipped_roundtrip += 1
                    continue
                if args.max_seq_len is not None and n_clean > args.max_seq_len:
                    skipped_too_long += 1
                    continue
                all_pairs.append((clean_text, corr_text, 0))
        del tokenizer_shim
        logger.info(f"Loaded {len(all_pairs)} pairs (skipped {skipped_roundtrip} for length-roundtrip, "
                    f"{skipped_too_long} for exceeding max_seq_len)")
    else:
        tokenizer_shim = _TokenizerShim(args.model)
        if args.method == "differential_eap_ig":
            all_pairs = build_pairs_differential(
                tokenizer_shim, n_pairs=args.n_pairs, dataset=args.dataset,
                seed=args.seed, max_seq_len=args.max_seq_len)
        else:
            all_pairs = build_pairs(
                tokenizer_shim, n_pairs=args.n_pairs, dataset=args.dataset,
                max_seq_len=args.max_seq_len)
        del tokenizer_shim
    logger.info(f"Pairs built in {time.time() - t_build:.1f}s")

    # Run EAP-IG
    use_pipeline = args.pipeline_gpus > 1 and not use_cpu
    if use_pipeline:
        device_str = f"pipeline across {args.pipeline_gpus} GPUs"
    logger.info(f"Running EAP-IG ({len(all_pairs)} pairs x {args.ig_steps} steps on {device_str})...")
    t0 = time.time()

    if use_pipeline:
        # Pipeline parallelism: one model split across multiple GPUs
        logger.info(f"Loading model on CPU for pipeline distribution...")
        model = load_hooked_model(args.model, device="cpu", dtype=torch.float16)
        model.cfg.use_attn_result = True
        model.cfg.use_split_qkv_input = True
        model.cfg.use_hook_mlp_in = True
        model.cfg.ungroup_grouped_query_attention = True
        model.setup()
        layer_split = None
        if args.pipeline_split:
            layer_split = [int(x) for x in args.pipeline_split.split(",")]
        model = distribute_model(model, args.pipeline_gpus, layer_split=layer_split)
        # Freeze model weights — EAP-IG only needs gradients w.r.t. interpolated
        # input activations, not weights. Without this, autograd allocates a
        # gradient buffer the size of the model (~64 GiB for 32B in fp16),
        # distributed across all pipeline GPUs, which dominates peak memory.
        n_frozen = 0
        for p in model.parameters():
            p.requires_grad_(False)
            n_frozen += 1
        logger.info(f"Froze {n_frozen} parameter tensors (no weight gradients)")
        # Monkey-patch EAP-IG to move activations from other GPUs to cuda:0
        patch_eap_for_multidevice()
        logger.info("Model distributed. Running EAP-IG...")

        graph = Graph.from_model(model)
        dataloader = DataLoader(EAPDataset(all_pairs), batch_size=1, shuffle=False, collate_fn=collate_fn)
        dataloader = _CleanupDataLoader(dataloader)  # empty_cache between pairs
        attribute(
            model=model, graph=graph, dataloader=dataloader,
            metric=kl_divergence_metric, method="EAP-IG-inputs",
            ig_steps=args.ig_steps, quiet=False,
        )
        agg_scores = graph.scores.cpu()
    elif use_cpu:
        result_dict = {}
        worker(0, 1, args.model, all_pairs, args.ig_steps, result_dict, device_override="cpu")
    elif n_gpus > 1:
        manager = mp.Manager()
        result_dict = manager.dict()
        load_lock = manager.Lock()
        mp.spawn(worker, args=(n_gpus, args.model, all_pairs, args.ig_steps, result_dict, None, load_lock),
                 nprocs=n_gpus, join=True)
    else:
        result_dict = {}
        worker(0, 1, args.model, all_pairs, args.ig_steps, result_dict)

    elapsed = time.time() - t0
    logger.info(f"EAP-IG completed in {elapsed / 60:.1f} min")

    # Aggregate scores
    if not use_pipeline:
        logger.info("Aggregating scores...")
        n_workers = 1 if use_cpu else n_gpus
        agg_scores = sum(result_dict[r] for r in range(n_workers)) / len(all_pairs)

    if use_pipeline:
        # graph already has scores from attribute() call above
        graph.scores[:] = agg_scores
    else:
        logger.info("Loading model for graph construction...")
        load_device = "cpu" if use_cpu else "cuda:0"
        load_dtype = torch.float32 if use_cpu else torch.float16
        model = load_hooked_model(args.model, device=load_device, dtype=load_dtype)
        graph = Graph.from_model(model)
        graph.scores[:] = agg_scores

    logger.info(f"Applying top-{args.top_n} edge selection...")
    graph.apply_topn(n=args.top_n)
    logger.info(f"Edges in circuit: {graph.count_included_edges()}")

    # Extract head importance
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    logger.info(f"Extracting head importance ({n_layers} layers x {n_heads} heads)...")
    head_scores = extract_head_importance(graph, n_layers, n_heads)

    # Rank heads
    flat = head_scores.flatten()
    sorted_idx = flat.argsort(descending=True)
    logger.info("Top 20 reasoning heads:")
    for rank, idx in enumerate(sorted_idx[:20]):
        l, h = idx.item() // n_heads, idx.item() % n_heads
        score = flat[idx].item()
        logger.info(f"  #{rank+1}: L{l}H{h} = {score:.4f}")

    # Save full top-n circuit first (scores for all edges preserved, so threshold
    # can be re-applied offline from circuit.json).
    graph.to_json(os.path.join(output_dir, "circuit.json"))

    # Paper pipeline (Thinking Sparks A.2): simplify with threshold tau and prune
    # isolated nodes. This gives the set of "emergent" attention heads.
    logger.info(f"Applying threshold tau={args.threshold} with isolated-node pruning...")
    graph.apply_threshold(args.threshold, absolute=True, reset=True,
                          level="edge", prune=True)
    active_heads = sorted(
        (l, h) for l in range(n_layers) for h in range(n_heads)
        if graph.nodes[f"a{l}.h{h}"].in_graph
    )
    logger.info(f"Active heads after threshold+prune: {len(active_heads)}")

    # Also compute top-20 heads (for cross-method comparison)
    top20_heads = []
    for i in range(min(20, len(sorted_idx))):
        idx = sorted_idx[i].item()
        l, h = idx // n_heads, idx % n_heads
        top20_heads.append((l, h))
    top20_heads = sorted(top20_heads)

    importance_path = os.path.join(output_dir, "head_importance.pt")
    torch.save({
        "head_scores": head_scores,
        "active_heads": active_heads,
        "top20_heads": top20_heads,
        "config": {
            "model": args.model,
            "method": args.method,
            "ig_steps": args.ig_steps,
            "top_n": args.top_n,
            "threshold": args.threshold,
            "n_pairs": len(all_pairs),
            "dataset": args.dataset,
            "seed": args.seed,
            "device": device_str,
            "elapsed_minutes": elapsed / 60,
        },
    }, importance_path)
    logger.info(f"Saved head importance to {importance_path}")

    # Heatmap
    plot_heatmap(head_scores, os.path.join(output_dir, "head_importance_heatmap.png"))

    logger.info(f"Total time: {(time.time() - t0) / 60:.1f} min")
    logger.info("Done.")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()

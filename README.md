# LLM Training Experiments

Master's-thesis repo for training and mechanistic interpretability experiments on the Olivia HPC, with secondary use of IDUN HPC. Four parallel research lines live in one tree, sharing a single venv and SLURM setup.

## Research lines

| Line | What it studies | Where the code lives |
|---|---|---|
| `rlvr` | GRPO / RLVR on math reasoning with [verl](https://github.com/volcengine/verl). 1-shot RLVR (π1, π13), DeepScaler subsets, MATH500 as in-loop val. Time-series eval pipeline replays every checkpoint against held-out benchmarks. | `src/rlvr/`, `scripts/rlvr/` |
| `sft` | SFT data-efficiency on the s1K dataset — 15-epoch promotion sweep over scoring strategies (response length, skill count, base NLL, AIR), plus the 59k pool baseline. See `src/sft/pruning/README.md` for the full pipeline. | `src/sft/`, `scripts/sft/` |
| `reasoning_head_analysis` | Mechanistic interpretability on Qwen2.5-Math (1.5B and 32B). Identifying reasoning heads via retrieval-style and EAP-IG circuit attribution; entropy attribution; head-ablation evals through vLLM. | `src/reasoning_head_analysis/`, `scripts/reasoning_head_analysis/` |
| `benchmarks` | HPC throughput/memory benchmarks for GRPO and SFT at 7B–72B, FSDP and Megatron, single- and multi-node. | `src/benchmarks/`, `scripts/benchmarks/` |

## Structure

```
├── src/
│   ├── rlvr/                      # verl reward fns + checkpoint eval-timeseries pipeline
│   ├── sft/                       # s1K SFT + pruning strategies (see src/sft/pruning/README.md)
│   ├── reasoning_head_analysis/   # head identification, ablation, attention analysis
│   └── benchmarks/                # GRPO/SFT benchmark harness
│
├── scripts/                       # SLURM submitters + launch scripts, one folder per research line
│   ├── setup_env_olivia.sh        # Olivia GH200 (ARM) venv build — primary, run on a GPU node
│   ├── setup_env.sh               # Same as above, alternate project-dir variant
│   ├── rlvr/                      # run_grpo_*.sh + submit_*.slurm + dataset prep
│   ├── sft/                       # s1K eval, pool sweeps, pruning sweep
│   ├── reasoning_head_analysis/   # head id, ablation, entropy attribution
│   └── benchmarks/                # per-size benchmark slurms
│
├── data/msc.json                  # only tracked data file; parquets are built locally by prepare_*.py
├── configs/accelerate_fsdp.yaml
├── thesis_results/                # final plots + JSONs that go into the thesis
│   ├── rlvr/                      # entropy probes, headline pass@1, suffix/noent comparisons
│   ├── mech_interp/               # ablation + method-comparison figures
│   └── sft/{pool59k,pruning_sweep}/
└── pyproject.toml
```

## Setup

### Olivia (primary — NRIS GH200, ARM)

Login nodes are x86, compute nodes are ARM (`aarch64`), so the venv must be built on a GPU node:

```bash
srun --account=nn12068k --time=00:30:00 --partition=accel --qos=devel \
     --gpus=1 --cpus-per-task=4 --mem-per-cpu=16G ./scripts/setup_env_olivia.sh
```

The script pins vLLM 0.12.0 (compatible with verl 0.7.0), reinstalls PyTorch 2.9.0+cu128 with CUDA support, fetches a pre-built FlashAttention 2.8.3 ARM wheel, and pre-downloads tiktoken encodings (compute nodes have no internet). `scripts/setup_env.sh` is the same script pointed at an alternate project directory.

In subsequent sessions:

```bash
module load NRIS/GPU
module load Python/3.12.3-GCCcore-13.3.0
source venv/bin/activate
export HF_HOME=/cluster/projects/nn12068k/haaklau/.cache/huggingface
```

The explicit `HF_HOME` matters: `$HOME` is quota-tight (~1 GB), and HF will silently re-download to it and run out of disk without the override.

### IDUN (secondary — H100, x86)

Different account and partition:

```bash
srun --account=share-ie-idi --time=00:30:00 --partition=GPUQ \
     --gpus=1 --cpus-per-task=4 --mem-per-cpu=16G ./scripts/setup_env.sh
```

## Workflows

### rlvr — GRPO training + checkpoint evaluation

**1. Prepare a dataset.** Each `prepare_*.py` produces a verl-format parquet (single `{prompt, ground_truth}` row per training example, expanded by GRPO's `n_samples` at rollout time):

```bash
python scripts/rlvr/prepare_pi13_data.py     # 1-shot Pi-13
python scripts/rlvr/prepare_pi1_data.py      # 1-shot Pi-1
python scripts/rlvr/prepare_dsr_data.py      # DeepScaler subsets
python scripts/rlvr/prepare_val_datasets.py  # MATH500, AIME, etc.
```

**2. Launch training.** The slurm takes a task name that maps to `run_grpo_<task>.sh`:

```bash
sbatch scripts/rlvr/submit_training.slurm pi13_math500
# variants: pi13_math500_v2, pi13_math500_v2_noent, pi1_math500_v2,
#           pi1_nosuffix_v2, dsr_128_v2, dsr_full_v2, ...
```

Each `run_grpo_*.sh` sets the model, dataset, batch sizes, KL/entropy coefficients, and rollout config; checkpoints land in `checkpoints/<run_name>/global_step_*/actor/`.

**3. Extract HF checkpoints from verl's FSDP shards** (CPU-only, no GPU needed — pass the run name via `--export`):

```bash
sbatch --export=ALL,EXPERIMENT_NAME=grpo_pi13_math500_v2 \
       scripts/rlvr/submit_extract_to_models.slurm
```

Output: `models/<EXPERIMENT_NAME>/global_step_*/` with HF `config.json` + safetensors.

**4. Replay every checkpoint against held-out benchmarks** (4-GPU data-parallel vLLM, one worker per GH200):

```bash
MODELS="models/grpo_pi13_math500_v2 models/grpo_pi1_math500_v2" \
N_SAMPLES=8 MAX_TOKENS=8192 \
    sbatch scripts/rlvr/submit_eval_timeseries.slurm
```

Set `SMOKE=5` to cap each dataset at 5 problems for a quick correctness check.

**5. Plot.** `plot_eval_timeseries.py` produces per-run pass@1 curves; `plot_thesis_rlvr_figs.py` produces the headline/entropy/probe figures that land in `thesis_results/rlvr/`.

### sft — SFT data efficiency

Two parallel sweeps live here. Full pipeline doc: `src/sft/pruning/README.md`.

**s1K — 15-epoch promotion sweep (thirds).** Splits the paper's 1K dataset into top/middle/bottom thirds by each scoring strategy and trains all three at the compute-matched paper recipe (≈312 steps, 16384 ctx):

```bash
SWEEP_CELLS="response_length:top,response_length:middle,response_length:bottom" \
    sbatch scripts/sft/submit_prune_sweep_15ep.slurm

# Re-eval every Hub-archived cell on MATH500 + AIME24 + GPQA
sbatch scripts/sft/submit_eval_s1bench.slurm
```

To add a strategy: register a `@register("name")` function in `src/sft/pruning/strategies.py`, then add `name:top,name:middle,name:bottom` to `SWEEP_CELLS`.

**59K pool — top/bottom partition sweep.** Mirror of the 15-ep flow but on the s1 paper's 59K candidate pool (`simplescaling/data_ablation_full59K`), selecting 1K subsets via `top_k` (highest-scoring) or `s1div` (paper's diversity-aware sampler) and training with the paper recipe (5 epochs cosine, wd=1e-4):

```bash
# 1. Download the pool (one-off, ~10 min)
HF_NAME=simplescaling/data_ablation_full59K POOL=data_ablation_full59K \
    sbatch scripts/sft/submit_download_pool.slurm

# 2. Precompute base-model NLL on the pool (~15-20h on 59K, drives base_loss / ifd)
POOL=data_ablation_full59K MODE=both \
    sbatch scripts/sft/submit_compute_base_nll_pool.slurm

# 3. Precompute AIR-Samp scores (~10-15h on 59K, needs the base_nll parquet from step 2)
sbatch --dependency=afterok:<base_nll_jobid> \
    --export=ALL,POOL=data_ablation_full59K,SOURCE=eap_ig,MASK_FRACTION=0.05 \
    scripts/sft/submit_compute_air_pool.slurm

# 4. Train top/bottom partitions for each strategy (cells run SEQUENTIALLY — do not
#    submit parallel instances; concurrent Hub uploads of 65 GB checkpoints stall)
CELLS="air_eap:top,air_eap:bottom,ifd:top,ifd:bottom" SELECT_MODE=s1div \
    sbatch scripts/sft/submit_pool59k_sweep.slurm

# 5. Eval the same cells on MATH500 + AIME24 + GPQA (same CELLS string as step 4)
CELLS="air_eap:top,air_eap:bottom,ifd:top,ifd:bottom" SELECT_MODE=s1div \
    sbatch scripts/sft/submit_eval_pool59k.slurm
```

Random baselines: `CELLS="random,random:s2,random:s3"` runs three seed replicates as the noise floor.

### reasoning_head_analysis — finding and ablating reasoning heads

Three independent identification methods, each writes `head_importance.pt` (a `[n_layers, n_heads]` tensor of importance scores) to a different subdir under `results/reasoning_head_analysis/identification/`. Once you have an importance tensor, the ablation harness can target any top-K.

**Method A — Retrieval heads (Wu et al., needle-in-a-haystack copy heads).** Uses eager attention to read attention weights directly:

```bash
# 1.5B (default)
sbatch scripts/reasoning_head_analysis/identify_heads_retrieval.slurm

# 32B (multi-GPU pipeline-parallel)
sbatch scripts/reasoning_head_analysis/identify_heads_retrieval_32b.slurm

# Custom model
sbatch --export=ALL,MODEL="models/grpo_pi13_math500_v2/global_step_800",\
OUTPUT_DIR="results/reasoning_head_analysis/identification/retrieval/pi13_step800" \
    scripts/reasoning_head_analysis/identify_heads_retrieval.slurm
```

**Method B — EAP-IG circuit attribution.** Edge attribution patching with integrated gradients over correct/incorrect rollout pairs:

```bash
# 32B on AIME, 50 pairs, 50 IG steps, pipeline-parallel over 4 GH200
sbatch scripts/reasoning_head_analysis/identify_heads_eapig_32b.slurm

# Correctness-paired variant (uses pre-generated rollouts)
sbatch scripts/reasoning_head_analysis/submit_correctness_rollouts.slurm     # gen rollouts first
sbatch scripts/reasoning_head_analysis/submit_identify_heads_correctness_32b.slurm
```

The 32B EAP-IG run is sensitive to `MAX_SEQ_LEN` and `PIPELINE_SPLIT` (cuda:0 holds the embed table + activation_difference buffer; long pairs OOM if you give it too many layers).

**Method C — Entropy attribution.** Per-component grad×activation-difference attribution averaged over generated response positions:

```bash
sbatch --export=ALL,\
MODEL="models/grpo_pi1_math500_lr_increased_multi_val/global_step_800",\
LABEL="pi1_step800_chat_suffix",\
PROMPT_VARIANT="chat_suffix" \
    scripts/reasoning_head_analysis/submit_entropy_attribution_v2.slurm
```

Variants: `--prompt_variant chat_suffix` matches the verl training format with the π1 suffix; `chat_plain` drops the suffix. Use `--n_prompts` / `--n_response_tokens` to control sample size.

**Ablation evaluation.** Once `head_importance.pt` exists, sweep top-K heads at scale=0 (full zero-out) across math benchmarks via vLLM. The canonical comparison shards across nodes:

```bash
sbatch scripts/reasoning_head_analysis/submit_ablate_32b_top128.slurm
```

This runs the same K=16,32,...,128 sweep for `eap_ig_correctness`, `retrieval`, and a random control, on MATH500/AIME24/GPQA. Outputs land in `results/reasoning_head_analysis/ablation/systematic_32b_top128/<method>/`.

For a one-off targeted ablation outside the sweep, invoke the module directly:

```bash
python -m reasoning_head_analysis.ablate_systematic \
    --model Qwen/Qwen2.5-32B-Instruct \
    --importance_path results/.../head_importance.pt \
    --benchmarks "math500|aime24" \
    --scales 0.0 --max_incr 64 --incr_step 16 \
    --tensor_parallel_size 2 --output_dir results/abl_oneoff
```

### benchmarks — HPC throughput characterization

Per-size SLURM files for FSDP and Megatron, both GRPO and SFT, across 1–8 nodes:

```bash
sbatch scripts/benchmarks/grpo_fsdp_7b_singlenode.slurm
sbatch scripts/benchmarks/grpo_fsdp_32b_2node.slurm
sbatch scripts/benchmarks/grpo_fsdp_72b_8node.slurm
sbatch scripts/benchmarks/grpo_megatron_32b_4node.slurm
```

Use `src/benchmarks/estimate_memory_v2.py` and `estimate_nodes_v2.py` to pick a configuration before submitting. The underlying formulas and assumptions are documented in `src/benchmarks/MEMORY_ESTIMATION_METHOD.md`.

## Key dependencies

Installed by `scripts/setup_env.sh` — pinning matters because verl, vLLM, and the FlashAttention ARM wheel are tightly coupled:

- PyTorch 2.9.0 + CUDA 12.8 (ARM wheel)
- vLLM 0.12.0
- verl (latest, currently 0.7.x)
- FlashAttention 2.8.3 (pre-built `cp312 aarch64` wheel)
- Ray, transformers, wandb, hydra-core

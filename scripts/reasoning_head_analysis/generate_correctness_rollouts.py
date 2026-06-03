"""Generate rollouts on AIME 2024 for the correctness-contrast EAP-IG run.

Strategy:
  - Round 1: sample `initial_samples` per problem at T=0.6.
  - After each round, find problems still missing a correct OR an incorrect
    rollout; sample `extra_samples` more for those only.
  - Stop when every problem has >= 1 correct AND >= 1 incorrect, or after
    `max_rounds` total rounds (cap at `initial_samples + (max_rounds-1)*extra_samples`).

Output: jsonl with one line per rollout:
  {"problem_idx": int, "sample_idx": int, "response": str,
   "answer": str (gold), "extracted": str, "correct": bool}
"""
import argparse
import json
import os
import re

os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

from datasets import load_dataset
from vllm import LLM, SamplingParams


SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
_BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")


def load_aime24():
    """30 AIME 2024 problems. Tries Maxwell-Jia first, falls back to AI-MO."""
    try:
        ds = load_dataset("Maxwell-Jia/AIME_2024", split="train")
        return [{"question": r["Problem"], "answer": str(r["Answer"])} for r in ds]
    except Exception:
        ds = load_dataset("AI-MO/aimo-validation-aime", split="train")
        rows = []
        for r in ds:
            url = r.get("url") or ""
            if "2024" in url:
                rows.append({"question": r["problem"], "answer": str(r["answer"])})
        return rows


def build_prompt(tokenizer, question):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": question}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def grade(response: str, gold: str) -> tuple[str, bool]:
    """Extract first \\boxed{...} and compare normalized integer match to gold."""
    m = _BOXED_RE.search(response)
    if not m:
        return "", False
    extracted = m.group(1).strip()
    g = gold.strip()
    if extracted == g:
        return extracted, True
    try:
        return extracted, int(float(extracted)) == int(float(g))
    except ValueError:
        return extracted, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--initial_samples", type=int, default=16)
    ap.add_argument("--extra_samples", type=int, default=16)
    ap.add_argument("--max_rounds", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_tokens", type=int, default=8192)
    ap.add_argument("--max_model_len", type=int, default=12288)
    ap.add_argument("--tensor_parallel_size", type=int, default=2)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print(f"Loading {args.model} (TP={args.tensor_parallel_size}) ...", flush=True)
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype="bfloat16",
        seed=args.seed,
        trust_remote_code=True,
    )
    tokenizer = llm.get_tokenizer()

    problems = load_aime24()
    print(f"Loaded {len(problems)} AIME problems", flush=True)
    prompts = [build_prompt(tokenizer, p["question"]) for p in problems]

    # rollouts[problem_idx] = list of dicts
    rollouts: list[list[dict]] = [[] for _ in problems]

    needs_more = list(range(len(problems)))
    rng_seed = args.seed
    total_samples_per_problem = [0] * len(problems)

    for round_idx in range(args.max_rounds):
        if not needs_more:
            break
        n = args.initial_samples if round_idx == 0 else args.extra_samples
        print(f"\n=== Round {round_idx} ===  problems_needing_more={len(needs_more)}  "
              f"samples_this_round={n}", flush=True)

        sub_prompts = [prompts[i] for i in needs_more]
        sp = SamplingParams(
            n=n, temperature=args.temperature, top_p=args.top_p,
            max_tokens=args.max_tokens, seed=rng_seed + round_idx,
        )
        outputs = llm.generate(sub_prompts, sp)

        for local_i, out in enumerate(outputs):
            pi = needs_more[local_i]
            gold = problems[pi]["answer"]
            for s in out.outputs:
                resp = s.text
                extracted, correct = grade(resp, gold)
                rollouts[pi].append({
                    "problem_idx": pi,
                    "sample_idx": total_samples_per_problem[pi],
                    "response": resp,
                    "answer": gold,
                    "extracted": extracted,
                    "correct": bool(correct),
                })
                total_samples_per_problem[pi] += 1

        next_needs = []
        for pi in needs_more:
            ns = sum(1 for r in rollouts[pi] if r["correct"])
            ni = sum(1 for r in rollouts[pi] if not r["correct"])
            print(f"  problem {pi:2d}: {ns} correct / {ni} incorrect  "
                  f"(total {len(rollouts[pi])})", flush=True)
            if ns == 0 or ni == 0:
                next_needs.append(pi)
        needs_more = next_needs

    # Write all rollouts to jsonl
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for pi_rolls in rollouts:
            for r in pi_rolls:
                f.write(json.dumps(r) + "\n")

    # Summary
    print(f"\n=== Summary ===", flush=True)
    viable = sum(1 for p in rollouts
                 if any(r["correct"] for r in p) and any(not r["correct"] for r in p))
    all_correct = sum(1 for p in rollouts
                      if p and all(r["correct"] for r in p))
    all_wrong = sum(1 for p in rollouts
                    if p and all(not r["correct"] for r in p))
    print(f"  Viable (mixed) problems: {viable}/{len(problems)}", flush=True)
    print(f"  All-correct problems:    {all_correct}", flush=True)
    print(f"  All-wrong problems:      {all_wrong}", flush=True)
    print(f"  Total rollouts: {sum(len(p) for p in rollouts)}", flush=True)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

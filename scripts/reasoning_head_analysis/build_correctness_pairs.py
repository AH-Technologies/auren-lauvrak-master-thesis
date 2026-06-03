"""Build EAP-IG pairs (clean, corrupted, label) from correctness rollouts.

For each viable problem (has both correct and incorrect rollouts), sample
N pairs of (correct, incorrect) rollouts. Each pair:

  - Truncate both responses to END at the LAST '\\boxed{' substring
    (include the opening brace, exclude the answer digits and closing brace).
  - The position predicting the first token of the boxed answer is then the
    LAST position of each truncated input — exactly where `kl_divergence_metric`
    looks for KL.
  - Pad the shorter side with PAD tokens BETWEEN the chat-prefix header and
    the rollout content, so both inputs end at the same position with their
    '\\boxed{' tokens aligned.

Output: jsonl with {clean, corrupted, label, problem_idx, correct_sample_idx,
                    incorrect_sample_idx, target_position}
"""
import argparse
import json
import os
import random

from transformers import AutoTokenizer


SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."


def truncate_at_last_boxed(response: str) -> str | None:
    """Return response truncated to include up to and including the LAST '\\boxed{'.
    Returns None if no '\\boxed{' is found."""
    needle = "\\boxed{"
    pos = response.rfind(needle)
    if pos == -1:
        return None
    return response[: pos + len(needle)]


def build_chat_prefix(tokenizer, question: str) -> str:
    """Apply the chat template up to the assistant generation header (no response)."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": question}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True, help="rollouts.jsonl from piece 1")
    ap.add_argument("--questions_path", default=None,
                    help="Optional override: jsonl with {problem_idx, question}. "
                         "If omitted, reload AIME 2024 via the same loader.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-32B-Instruct")
    ap.add_argument("--pairs_per_problem", type=int, default=6)
    ap.add_argument("--max_seq_len", type=int, default=2048,
                    help="Skip pairs whose padded length would exceed this")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    print(f"Loading tokenizer {args.tokenizer}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id

    print(f"Loading rollouts from {args.rollouts}", flush=True)
    rolls_by_problem: dict[int, list[dict]] = {}
    with open(args.rollouts) as f:
        for line in f:
            r = json.loads(line)
            rolls_by_problem.setdefault(r["problem_idx"], []).append(r)

    # Load AIME 2024 problems to recover the question text per problem_idx.
    print("Loading AIME 2024 problem texts...", flush=True)
    from datasets import load_dataset
    try:
        ds = load_dataset("Maxwell-Jia/AIME_2024", split="train")
        questions = [r["Problem"] for r in ds]
    except Exception:
        ds = load_dataset("AI-MO/aimo-validation-aime", split="train")
        questions = [r["problem"] for r in ds if "2024" in (r.get("url") or "")]
    print(f"  Loaded {len(questions)} problem texts", flush=True)

    pairs_out = []
    skipped_no_box = 0
    skipped_too_long = 0

    for pi in sorted(rolls_by_problem):
        rolls = rolls_by_problem[pi]
        correct = [r for r in rolls if r["correct"]]
        incorrect = [r for r in rolls if not r["correct"]]
        if not correct or not incorrect:
            continue
        if pi >= len(questions):
            print(f"  problem {pi}: no question text, skipping")
            continue

        chat_prefix = build_chat_prefix(tok, questions[pi])
        chat_prefix_ids = tok(chat_prefix, add_special_tokens=False).input_ids
        prefix_len = len(chat_prefix_ids)

        # Sample pairs without replacement up to pairs_per_problem.
        all_candidates = [(c, ic) for c in correct for ic in incorrect]
        rng.shuffle(all_candidates)
        n_used = 0
        for c, ic in all_candidates:
            if n_used >= args.pairs_per_problem:
                break

            c_resp_trunc = truncate_at_last_boxed(c["response"])
            ic_resp_trunc = truncate_at_last_boxed(ic["response"])
            if c_resp_trunc is None or ic_resp_trunc is None:
                skipped_no_box += 1
                continue

            c_resp_ids = tok(c_resp_trunc, add_special_tokens=False).input_ids
            ic_resp_ids = tok(ic_resp_trunc, add_special_tokens=False).input_ids

            # Tail-truncate: if a rollout exceeds the budget, keep only its
            # last (max_seq_len - prefix_len) tokens — i.e. the tokens leading
            # up to and including '\boxed{'. This preserves the answer-region
            # context the attribution metric depends on while sacrificing the
            # early problem-setup reasoning.
            budget = args.max_seq_len - prefix_len
            if budget <= 0:
                skipped_too_long += 1
                continue
            if len(c_resp_ids) > budget:
                c_resp_ids = c_resp_ids[-budget:]
            if len(ic_resp_ids) > budget:
                ic_resp_ids = ic_resp_ids[-budget:]

            c_total = prefix_len + len(c_resp_ids)
            ic_total = prefix_len + len(ic_resp_ids)
            target_len = max(c_total, ic_total)
            assert target_len <= args.max_seq_len, (target_len, args.max_seq_len)

            # Pad shorter side by inserting pad tokens between chat_prefix and rollout
            # so both end at position (target_len - 1) — that's where '\boxed{' was
            # tokenized, and the metric will compute KL of the next token there.
            def build(side_ids):
                n_pad = target_len - prefix_len - len(side_ids)
                return chat_prefix_ids + [pad_id] * n_pad + side_ids

            clean_ids = build(c_resp_ids)
            corr_ids = build(ic_resp_ids)
            assert len(clean_ids) == len(corr_ids) == target_len

            clean_text = tok.decode(clean_ids, skip_special_tokens=False)
            corr_text = tok.decode(corr_ids, skip_special_tokens=False)

            # Sanity check: round-trip tokenization preserves length.
            # If the tokenizer's decode + retokenize round-trip changes the
            # length, the EAP framework will see a different length than we
            # expect. To be safe we'll emit the IDs directly.
            pairs_out.append({
                "problem_idx": pi,
                "correct_sample_idx": c["sample_idx"],
                "incorrect_sample_idx": ic["sample_idx"],
                "clean_text": clean_text,
                "corrupted_text": corr_text,
                "clean_ids": clean_ids,
                "corrupted_ids": corr_ids,
                "target_length": target_len,
                "label": 0,
            })
            n_used += 1

        print(f"  problem {pi}: emitted {n_used} pairs", flush=True)

    print(f"\nTotal pairs: {len(pairs_out)}", flush=True)
    print(f"Skipped (no \\boxed{{): {skipped_no_box}", flush=True)
    print(f"Skipped (too long): {skipped_too_long}", flush=True)

    with open(args.out, "w") as f:
        for p in pairs_out:
            f.write(json.dumps(p) + "\n")
    print(f"Wrote {args.out}")

    if pairs_out:
        lens = [p["target_length"] for p in pairs_out]
        import statistics
        print(f"\nPair length stats: median={statistics.median(lens)}, "
              f"min={min(lens)}, max={max(lens)}, mean={statistics.mean(lens):.0f}",
              flush=True)


if __name__ == "__main__":
    main()

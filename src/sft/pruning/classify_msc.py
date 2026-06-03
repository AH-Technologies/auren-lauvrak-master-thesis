"""LLM-driven MSC classification — paper-faithful and provider-agnostic.

Replicates the s1 paper's `data/featurization.py` stage: per-question, prompt
an LLM with the MSC (Mathematics Subject Classification) rubric and ask it
to emit a 2-digit subject code. The result feeds the s1div diversity sampler
(domain key) so cells balance over MSC categories rather than `source_type`.

Design notes:

  - **Provider-agnostic.** `--provider {anthropic, openai}` + `--model <id>`
    + `--api-key-env <VAR>` lets the same script run against either API
    (and trivially extends to others — add an entry to `_CALL_FNS`).
    Default provider is Anthropic (using `LLM_JUDGE_API_KEY` from `.env`,
    same convention as `generate_correct_claude.py`).

  - **Prompt-cache the rubric.** The MSC rubric (~2.5k tokens) is identical
    across all 51k calls, so we put it first in the user prompt with
    `cache_control: ephemeral` on Anthropic. OpenAI's auto-caching kicks
    in on stable prefixes ≥1024 tokens. Either way the rubric is paid for
    ~once, not 51k times — keeps the full pass under $400.

  - **Order divergence from paper.** The paper's `featurization.py` builds
    the user prompt as `"## Question\\n{q}\\n\\n## Classification rubrics\\n{r}"`
    (question first). We swap to rubric-first to enable caching. The
    content is identical; only the order differs. Per Anthropic docs,
    putting the variable content last is the canonical way to cache long
    rubrics.

  - **System prompt:** verbatim from the paper.

  - **Validation:** response must end in 2 digits (`completion[-2:].isdigit()`),
    matching the paper. Retry on validation failure or API error with
    exponential backoff. Drop rows that fail after `--max-retries` retries.

  - **Idempotent resume.** Writes to `data/<pool>/msc_domains.parquet`
    incrementally (flushed every `--flush-every` rows). On restart, the
    script skips rows already in the output. Killing and resuming the
    job loses at most `--flush-every` rows of work.

  - **Quality-filtered by default.** Only classifies rows that pass
    `pool.quality_filter` — no point spending API budget on rows we'll
    drop at selection time.

Usage:

  python -m sft.pruning.classify_msc \\
      --pool data_ablation_full59K \\
      --provider anthropic \\
      --model claude-3-5-sonnet-20241022 \\
      --api-key-env LLM_JUDGE_API_KEY \\
      --concurrency 20

  # pilot run on 50 rows
  python -m sft.pruning.classify_msc --pool ... --max-rows 50

  # OpenAI variant (e.g. gpt-4.1 for cost comparison)
  python -m sft.pruning.classify_msc --pool ... \\
      --provider openai --model gpt-4.1-mini --api-key-env OPENAI_API_KEY
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from sft.pruning.pool import pool_paths, quality_filter


# JSON-mode system prompt. Adapted from the paper's free-form version
# (data/featurization.py): same task, but requires a structured `{reasoning, code}`
# response so we can reliably extract the code without regex-on-tail games.
#
# The paper used last-2-digits-must-be-digits validation on free-form output —
# on Gemini 2.5 Flash/Flash-Lite that produces 14-54% "model refused to commit"
# failures (the model would write reasoning that never ended in a 2-digit
# token). Switching to JSON mode + an enum-constrained schema makes the
# emission lossless: the model still reasons, but `code` must come from
# the valid MSC set.
SYSTEM_PROMPT = (
    "You are a helpful assistant that classifies questions into different "
    "subjects based on the provided classification rubrics. You will be "
    "given a question and a list of subjects. You need to classify the "
    "question into one of the subjects. If the question has multiple "
    "subjects, you should classify the question into the most relevant "
    "subject.\n\n"
    "Respond ONLY with a JSON object of this exact shape:\n"
    '  {"reasoning": "<a short explanation of why this subject fits>", '
    '"code": "<the two-digit MSC code from the rubric>"}\n\n'
    "The `code` field must be exactly two digits, taken verbatim from "
    "the rubric. Do not include any text outside the JSON object."
)


def _build_response_format(valid_codes: list[str]) -> dict:
    """OpenAI-style `response_format` enforcing the `{reasoning, code}` shape
    with `code` constrained to the MSC enum. Used for openai + gemini paths
    (gemini's OpenAI-compat endpoint accepts the same parameter). Anthropic
    falls back to JSON-mode instructions in the system prompt + parsing —
    claude-3-5-sonnet handles this reliably."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "msc_classification",
            "schema": {
                "type": "object",
                "properties": {
                    "reasoning": {"type": "string"},
                    "code": {"type": "string", "enum": sorted(valid_codes)},
                },
                "required": ["reasoning", "code"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    }


def _load_msc_rubric(path: str = "data/msc.json") -> tuple[str, dict[str, str]]:
    """Load `data/msc.json` (vendored from simplescaling/s1) → (rubric_text, code_to_title).

    Rubric format: each entry has `prompt` (preformatted markdown block) joined
    by blank lines, matching the paper's `'\\n\\n'.join([node['prompt'] for node in msc])`.
    code_to_title maps the 2-digit code → human-readable title for downstream display.
    """
    with open(path) as f:
        nodes = json.load(f)
    rubric = "\n\n".join(node["prompt"] for node in nodes)
    code_to_title = {node["code"]: node["title"] for node in nodes}
    return rubric, code_to_title


# ── Provider abstraction ──────────────────────────────────────────────────


async def _call_anthropic(client, model: str, system: str, rubric: str, question: str,
                          response_format: dict | None = None,
                          max_tokens: int = 1024) -> str:
    """Anthropic Messages API call with explicit rubric caching.

    `response_format` is ignored here — the Anthropic Messages API doesn't
    use the OpenAI `response_format` parameter. Instead the system prompt
    instructs the model to emit a JSON object, and the model follows that
    instruction reliably on claude-3-5-sonnet+."""
    response = await client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": f"## Classification rubrics\n{rubric}",
                    "cache_control": {"type": "ephemeral"},
                },
                {"type": "text", "text": f"## Question\n{question}"},
            ],
        }],
    )
    return response.content[0].text


async def _call_openai_compat(client, model: str, system: str, rubric: str, question: str,
                              response_format: dict | None = None,
                              max_tokens: int = 1024) -> str:
    """OpenAI Chat Completions call. Used for both `--provider openai` (real
    OpenAI) and `--provider gemini` (Google's OpenAI-compatible endpoint at
    https://generativelanguage.googleapis.com/v1beta/openai, same convention
    the project uses for tag_skills.py / leakage_judge.py).

    Rubric-first prompt order so the stable prefix matches across calls —
    enables OpenAI's automatic prefix caching (~50% off on ≥1024-token
    repeated prefixes within ~5 min). Gemini's OpenAI-compat shim does not
    expose explicit prompt-caching parameters; pricing is the same whether
    or not the prefix repeats.

    When `response_format` is provided (json_schema), the model's emission
    is constrained to that schema — this is what eliminates the "model
    wandered and never emitted a code" failure mode we hit on Gemini Flash.
    """
    kwargs: dict = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": (
                    f"## Classification rubrics\n{rubric}\n\n"
                    f"## Question\n{question}"
                ),
            },
        ],
    }
    if response_format is not None:
        kwargs["response_format"] = response_format
    response = await client.chat.completions.create(**kwargs)
    return response.choices[0].message.content


# Per-provider preset: (env var holding the api key default, default model,
# default base_url override for the OpenAI client, or None for the real OpenAI).
_PROVIDER_PRESETS = {
    "anthropic": {
        "default_key_env":  "LLM_JUDGE_API_KEY",   # historically the Anthropic key (now Gemini-shared, override per-run)
        "default_model":    "claude-3-5-sonnet-20241022",
        "base_url":         None,
    },
    "openai": {
        "default_key_env":  "OPENAI_API_KEY",
        "default_model":    "gpt-4.1-mini",
        "base_url":         None,
    },
    "gemini": {
        # Google's OpenAI-compatible endpoint — matches the convention used in
        # tag_skills.py and leakage_judge.py. The project's `LLM_JUDGE_API_KEY`
        # holds the Google AI Studio key.
        "default_key_env":  "LLM_JUDGE_API_KEY",
        "default_model":    "gemini-2.5-flash-lite",
        "base_url":         "https://generativelanguage.googleapis.com/v1beta/openai",
    },
}


def _make_client(provider: str, api_key: str):
    """Instantiate the appropriate async SDK client. Lazy imports so a
    missing SDK doesn't break runs that don't need it. The `gemini` provider
    reuses the OpenAI SDK and just points `base_url` at Google's
    OpenAI-compatible endpoint — Gemini ships its own SDK too, but the
    OpenAI shim is what the rest of the project standardised on."""
    if provider == "anthropic":
        from anthropic import AsyncAnthropic
        return AsyncAnthropic(api_key=api_key)
    if provider in ("openai", "gemini"):
        from openai import AsyncOpenAI
        base_url = _PROVIDER_PRESETS[provider]["base_url"]
        return AsyncOpenAI(api_key=api_key, base_url=base_url) if base_url else AsyncOpenAI(api_key=api_key)
    raise ValueError(f"Unknown provider {provider!r}; expected one of {sorted(_PROVIDER_PRESETS)}")


_CALL_FNS = {
    "anthropic": _call_anthropic,
    "openai":    _call_openai_compat,
    "gemini":    _call_openai_compat,   # uses the same OpenAI-shaped HTTP call
}


# ── Code extraction ────────────────────────────────────────────────────────


def _extract_code(completion: str, valid_codes: set[str]) -> str | None:
    """Extract the 2-digit code from a completion.

    Primary path: parse as JSON and read the `code` field — matches the new
    JSON-schema system prompt. The response_format=json_schema constraint
    on OpenAI-compat providers (gemini/openai) guarantees this path
    succeeds; Anthropic's claude-3-5-sonnet also reliably follows the
    JSON instruction without a hard constraint.

    Fallback path (for older completions or models that fail JSON mode):
    strip trailing whitespace/punctuation and look for a 2-digit code in
    the last 30 chars that's in `valid_codes`. Matches the paper's
    `completion[-2:].isdigit()` check with light tolerance for trailing
    punctuation like "...so the answer is 03."
    """
    if not completion:
        return None

    # Primary: JSON object with a {"code": "XX"} field
    text = completion.strip()
    # Some models wrap JSON in markdown fences (```json ... ```); strip those.
    if text.startswith("```"):
        text = text.strip("`").lstrip("json").strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            code = obj.get("code")
            if isinstance(code, str) and code in valid_codes:
                return code
    except (json.JSONDecodeError, ValueError):
        pass

    # Fallback: regex on tail (paper-style free-form)
    tail = completion.rstrip().rstrip(".!?*")[-30:]
    candidates: list[str] = []
    for i in range(len(tail) - 1):
        if tail[i].isdigit() and tail[i + 1].isdigit():
            candidates.append(tail[i:i + 2])
    for cand in reversed(candidates):
        if cand in valid_codes:
            return cand
    return None


# ── Worker: classify one row with retries ─────────────────────────────────


async def _classify_row(
    client, provider: str, model: str, rubric: str, valid_codes: set[str],
    response_format: dict | None,
    question: str, semaphore: asyncio.Semaphore, max_retries: int = 5,
) -> tuple[str | None, str | None]:
    """Returns (code, raw_completion). code is None on permanent failure.

    Backoff schedule: 5s, 10s, 20s, 40s, 80s. Identifies rate-limit / overload
    errors by string match (works across both SDKs without typed-exception coupling).
    """
    call = _CALL_FNS[provider]
    async with semaphore:
        for attempt in range(max_retries):
            try:
                completion = await call(
                    client, model, SYSTEM_PROMPT, rubric, question,
                    response_format=response_format,
                )
                code = _extract_code(completion, valid_codes)
                if code is not None:
                    return code, completion
                # Valid response shape but no extractable code → retry once,
                # in case the model wandered. Failing that, give up on this row.
                if attempt >= 1:
                    return None, completion
                await asyncio.sleep(2)
            except Exception as e:
                msg = str(e).lower()
                transient = any(t in msg for t in (
                    "429", "rate_limit", "overload", "529", "500", "502", "503", "timeout"
                ))
                if not transient or attempt == max_retries - 1:
                    return None, f"<error: {type(e).__name__}: {e}>"
                wait = 5 * (2 ** attempt)
                await asyncio.sleep(wait)
        return None, None


# ── Output management (idempotent resume) ─────────────────────────────────


def _load_existing(out_path: Path) -> set[int]:
    """Return the set of source-table indices already classified."""
    if not out_path.exists():
        return set()
    table = pq.read_table(out_path, columns=["index"])
    return set(table.column("index").to_pylist())


def _append_rows(out_path: Path, rows: list[dict]) -> None:
    """Append new classified rows to the output parquet."""
    if not rows:
        return
    new_table = pa.Table.from_pylist(rows)
    if out_path.exists():
        existing = pq.read_table(out_path)
        combined = pa.concat_tables([existing, new_table])
        pq.write_table(combined, out_path)
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(new_table, out_path)


# ── Main async loop ───────────────────────────────────────────────────────


async def _run(args) -> None:
    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        print(f"ERROR: env var {args.api_key_env} is not set.", file=sys.stderr)
        sys.exit(2)

    paths = pool_paths(args.pool)
    out_path = Path(args.output) if args.output else (Path(paths["dir"]) / "msc_domains.parquet")

    table = pq.read_table(paths["source"])
    questions = table.column("question").to_pylist()
    n = table.num_rows

    # Apply paper-faithful quality filter unless explicitly disabled.
    if args.no_quality_filter:
        mask = [True] * n
        print(f"Quality filter SKIPPED ({n} rows).")
    else:
        mask = quality_filter(table)

    rubric, code_to_title = _load_msc_rubric(args.rubric)
    valid_codes = set(code_to_title)
    print(f"Loaded MSC rubric: {len(valid_codes)} codes from {args.rubric}")

    done = _load_existing(out_path)
    todo = [i for i in range(n) if mask[i] and i not in done]
    if args.max_rows is not None:
        todo = todo[:args.max_rows]
    print(f"Pool {args.pool}: {n} total, {sum(mask)} quality-passing, "
          f"{len(done)} already classified, {len(todo)} to do this run.")
    if not todo:
        print("Nothing to do. Exiting.")
        return

    client = _make_client(args.provider, api_key)
    semaphore = asyncio.Semaphore(args.concurrency)

    # Enable schema-constrained output for OpenAI-compat providers (gemini, openai).
    # Anthropic enforces the shape via system-prompt instructions instead.
    response_format = (
        _build_response_format(sorted(valid_codes))
        if args.provider in ("openai", "gemini") else None
    )

    print(f"Classifying with provider={args.provider} model={args.model} "
          f"concurrency={args.concurrency} "
          f"structured_output={'on' if response_format else 'off (anthropic JSON-in-prompt)'} ...")
    t0 = time.time()
    buffer: list[dict] = []
    n_ok = 0
    n_fail = 0

    async def worker(idx: int):
        nonlocal n_ok, n_fail
        code, raw = await _classify_row(
            client, args.provider, args.model, rubric, valid_codes,
            response_format,
            questions[idx], semaphore, args.max_retries,
        )
        if code is not None:
            n_ok += 1
            buffer.append({
                "index": idx,
                "msc_code": code,
                "msc_title": code_to_title[code],
            })
        else:
            n_fail += 1
            # Record the failure so we don't re-attempt forever; the strategy
            # can later treat null/unknown rows specially if needed.
            buffer.append({
                "index": idx,
                "msc_code": None,
                "msc_title": None,
            })
        if len(buffer) >= args.flush_every:
            _append_rows(out_path, buffer)
            buffer.clear()
            elapsed = time.time() - t0
            rate = (n_ok + n_fail) / max(1e-3, elapsed)
            eta_s = (len(todo) - (n_ok + n_fail)) / max(1e-3, rate)
            print(f"  [{n_ok + n_fail}/{len(todo)}] ok={n_ok} fail={n_fail} "
                  f"rate={rate:.1f}/s eta={eta_s/60:.1f}min")

    await asyncio.gather(*(worker(i) for i in todo))

    # Final flush
    _append_rows(out_path, buffer)
    elapsed = time.time() - t0
    print(f"\nDone in {elapsed/60:.1f} min. ok={n_ok}, fail={n_fail}, "
          f"wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pool", required=True, help="Pool name (data/<pool>/...).")
    parser.add_argument(
        "--rubric", default="data/msc.json",
        help="Path to the MSC rubric JSON (vendored from simplescaling/s1).",
    )
    parser.add_argument(
        "--provider", choices=sorted(_CALL_FNS), default="gemini",
        help=(
            "LLM provider preset. 'gemini' uses Google's OpenAI-compatible "
            "endpoint (default — matches tag_skills.py / leakage_judge.py). "
            "'anthropic' uses the paper's claude-3-5-sonnet recipe. "
            "'openai' uses the real OpenAI API."
        ),
    )
    parser.add_argument(
        "--model", default=None,
        help=(
            "Model ID. If omitted, uses the provider's default: gemini-2.5-flash-lite "
            "(gemini), claude-3-5-sonnet-20241022 (anthropic), gpt-4.1-mini (openai)."
        ),
    )
    parser.add_argument(
        "--api-key-env", default=None,
        help=(
            "Environment variable holding the API key. If omitted, uses the "
            "provider's default: LLM_JUDGE_API_KEY (gemini, anthropic) or "
            "OPENAI_API_KEY (openai)."
        ),
    )
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument(
        "--max-retries", type=int, default=5,
        help="Per-row retry budget for transient errors.",
    )
    parser.add_argument(
        "--flush-every", type=int, default=50,
        help="Write to parquet every N completions. Lower = less work lost on crash.",
    )
    parser.add_argument(
        "--max-rows", type=int, default=None,
        help="Cap on rows to classify in this run (for pilots).",
    )
    parser.add_argument("--output", default=None,
        help="Override output path. Default: data/<pool>/msc_domains.parquet.")
    parser.add_argument(
        "--no-quality-filter", action="store_true",
        help="Classify every row regardless of paper-faithful quality filter.",
    )
    args = parser.parse_args()
    # Fill in provider-specific defaults
    preset = _PROVIDER_PRESETS[args.provider]
    if args.model is None:
        args.model = preset["default_model"]
    if args.api_key_env is None:
        args.api_key_env = preset["default_key_env"]
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()

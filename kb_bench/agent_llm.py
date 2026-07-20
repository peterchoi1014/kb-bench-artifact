#!/usr/bin/env python3
"""agent_llm.py — LOCAL instruct-model backend + runner for the agent-trace harness (experiment 5).

This is the DEFERRED part of experiment 5: it wires a real, local instruct model into the
runtime-agnostic harness shipped in `agent_bench.py` and runs the *pre-registered* eval. The
deterministic core (`Environment`, `OraclePolicy`, `BM25RouterPolicy`, the byte model, the
scorer, the trace digest) lives in `agent_bench.py` and is imported UNCHANGED — this module adds
ONLY the torch/transformers backend, a frozen agent prompt, and an LLM episode runner.

Why a separate module
---------------------
`agent_bench.py` must stay torch-free (its `--self-test` runs under the system python3 with no
torch on any path). All torch/transformers imports therefore live here. `agent_bench.py` is not
modified, so the deterministic baseline digest it prints (`2273b4c1…`) still reproduces.

What it does (pre-registration, FROZEN before any score was seen)
----------------------------------------------------------------
  * Backend: a `complete(prompt) -> text` callable wrapping the model. Default
    meta-llama/Llama-3.1-8B-Instruct (fallback Qwen/Qwen2.5-7B-Instruct), bfloat16, sdpa
    attention (flash-attn does not build on this box), on cuda:0, GREEDY decoding
    (`do_sample=False`) -> deterministic single run, small `max_new_tokens`, the tokenizer
    chat template, a FROZEN system prompt authored once.
  * Policy plumbing: REUSES `agent_bench.LLMPolicy.render_prompt` (the observation/question/
    legal-actions renderer) and `agent_bench.LLMPolicy.parse_action` (the action grammar) as
    components. Because `render_prompt` emits only the COUNT of discovered files, this runner
    additionally appends the actual discovered file ENTRIES (path + summary) the env already
    holds in `obs.discovered`, so the agent can name an exact path to OPEN_FILE / ANSWER. This
    augmentation is a frozen design decision (see DEVIATIONS in RESULTS-agent-trace-llm.md), NOT
    a tuning knob — it is the honest observation the env provides; nothing about it was changed
    after seeing scores.
  * Parse-failure handling: a reply with no recognizable action token is a PARSE FAILURE. The
    runner retries AT MOST ONCE (a fixed corrective re-prompt); if it still fails, the step is
    counted as a wasted no-op (consumes no read, makes no progress) and logged. A no-progress
    guard terminates pathological spins as a failed episode.
  * Outputs: every episode trace frozen to results/agent-trace-llm-traces.jsonl, a
    per-(condition x R) CSV (data/agent-trace-llm.csv), and a sha256 trace digest computed by
    the SAME `agent_bench._digest` used for the deterministic baselines.

This file performs NO scoring logic of its own beyond the harness's: success, reads, grounding,
and the digest are all `agent_bench`'s. It only supplies the model and the run loop.

Usage:
  ~/.venvs/finetune/bin/python kb_bench/agent_llm.py                 # full pre-registered sweep
  ~/.venvs/finetune/bin/python kb_bench/agent_llm.py --limit 2 --budgets 5   # quick pilot
  ~/.venvs/finetune/bin/python kb_bench/agent_llm.py --smoke         # load model, 1 episode, print
"""

from __future__ import annotations

# CUBLAS_WORKSPACE_CONFIG must be set BEFORE torch initializes CUDA for deterministic cuBLAS.
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Import the UNCHANGED harness core. No torch is imported by agent_bench.
import agent_bench as ab  # noqa: E402
from agent_bench import (  # noqa: E402
    Action, Environment, EpisodeResult, LLMPolicy, ManifestWorld,
    ANSWER, OPEN_FILE, READ_ROUTER, READ_SHARD,
    build_world, _digest, _load_gold, DATA_DIR,
)
from bench import DEFAULT_READ_BUDGET, reads_for  # noqa: E402
from codebase_bench import DEFAULT_CONTAINERS, load_repo, _mean  # noqa: E402

# --------------------------------------------------------------------------------------
# FROZEN run-control + prompt constants (authored ONCE, before any score was seen).
# None of these are tuned against success; they bound prompt size and run time only.
# --------------------------------------------------------------------------------------
DEFAULT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
FALLBACK_MODEL = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_DEVICE = "cuda:0"
MAX_NEW_TOKENS = 64          # the agent emits ONE short action line
SEED = 0
LIST_CAP = 400               # max discovered file entries shown in the prompt
LIST_CHAR_BUDGET = 30000     # and a hard char budget for that listing (prefill bound)
SUMMARY_CHARS = 160          # per-entry summary truncation for display
NO_PROGRESS_LIMIT = 6        # consecutive non-progress steps -> terminate episode as failure

# The agent system prompt — FROZEN. It instructs exactly-one-action output in the grammar that
# agent_bench.LLMPolicy.parse_action accepts. Authored once; never revised against scores.
SYSTEM_PROMPT = (
    "You are a code-navigation agent. You explore a repository's file manifest under a strict "
    "read budget to locate the ONE file that answers the user's question. Every read costs "
    "budget, so route deliberately and answer as soon as you are confident.\n"
    "\n"
    "How the world works:\n"
    "- A sharded manifest has a ROUTER (a table listing shards by topic) plus one file listing "
    "per shard. A monolithic manifest is one flat file listing with no router.\n"
    "- READ_ROUTER reveals the next page of the router (or, in monolithic mode, of the flat "
    "listing).\n"
    "- READ_SHARD <name> reveals the next page of that shard's file listing (sharded mode only). "
    "Choose the shard whose topic best matches the question.\n"
    "- OPEN_FILE <path> reveals a discovered file's summary (optional; the listing already shows "
    "summaries).\n"
    "- ANSWER <path> commits to the single file that answers the question and ends the episode.\n"
    "\n"
    "Rules:\n"
    "- You may only OPEN_FILE or ANSWER an EXACT path shown in the discovered file entries.\n"
    "- Be decisive. As soon as the discovered file entries contain a file whose path or summary "
    "matches the question, ANSWER that exact path instead of reading more — every read costs "
    "budget.\n"
    "- Never repeat a read that returns no new files (a shard or the router you have already read "
    "to the end). If there is nothing new worth reading, ANSWER the best-matching discovered path.\n"
    "- Reply with EXACTLY ONE action and NOTHING else: no explanation, no extra lines.\n"
    "- The action MUST be exactly one of:\n"
    "    READ_ROUTER\n"
    "    READ_SHARD <name>\n"
    "    OPEN_FILE <path>\n"
    "    ANSWER <path>\n"
)

# Honest environment feedback injected when the previous action returned no new information
# (re-read an exhausted shard/router, an unknown shard, or a bad path). It breaks the greedy
# decode loop (an unchanged observation otherwise reproduces the identical action) and is neutral
# across all manifest modes. FROZEN; not tuned against any hypothesis.
NUDGE_TEXT = (
    "\n\nNOTE: your last action returned NO new information (you have already read it to the end, "
    "or it does not exist). Repeating it only wastes budget. Either READ_SHARD a DIFFERENT shard "
    "you have not read yet, or ANSWER the exact discovered path that best matches the question."
)

# Fixed corrective suffix used for the single allowed retry after a parse failure. FROZEN.
RETRY_SUFFIX = (
    "\n\nYour previous reply could not be parsed. Reply with EXACTLY ONE action line and nothing "
    "else, for example:\nANSWER <path>"
)

_ACTION_KINDS = {READ_ROUTER, READ_SHARD, OPEN_FILE, ANSWER}


# ======================================================================================
# Prompt building (reuses LLMPolicy.render_prompt) + parse-failure detection
# ======================================================================================

def build_prompt(obs) -> str:
    """User-content prompt = the harness's render_prompt + an explicit discovered-file listing.

    render_prompt only states the *count* of discovered files; the agent needs the actual paths
    to issue OPEN_FILE/ANSWER. We append the entries the env already exposes in obs.discovered
    (deterministic discovery order), bounded by LIST_CAP / LIST_CHAR_BUDGET to keep prefill small.
    """
    base = LLMPolicy.render_prompt(obs)              # REUSED from agent_bench, verbatim
    if not obs.discovered:
        return base
    lines = ["", "Discovered file entries (you may OPEN_FILE or ANSWER any EXACT path below):"]
    used = 0
    shown = 0
    for path, summary, _shard in obs.discovered:
        if shown >= LIST_CAP:
            break
        s = (summary or "").replace("\n", " ").strip()
        if len(s) > SUMMARY_CHARS:
            s = s[:SUMMARY_CHARS] + "…"
        entry = f"- {path} — {s}"
        if used + len(entry) > LIST_CHAR_BUDGET:
            break
        lines.append(entry)
        used += len(entry)
        shown += 1
    remaining = len(obs.discovered) - shown
    if remaining > 0:
        lines.append(f"… and {remaining} more discovered file(s) not shown (read more pages to reveal).")
    return base + "\n".join(lines)


def reply_is_parseable(reply: str) -> bool:
    """True iff the reply contains a line whose first token is a recognized action kind.

    Mirrors LLMPolicy.parse_action's tokenization so the two agree on what 'parseable' means.
    parse_action returns READ_ROUTER as a *safe default* on failure, which is indistinguishable
    from a real READ_ROUTER; this detector recovers the failure signal the harness needs.
    """
    for raw in reply.strip().splitlines():
        tok = raw.strip().strip("`").split()
        if tok and tok[0].upper() in _ACTION_KINDS:
            return True
    return False


# ======================================================================================
# Backend: a complete(prompt) -> text callable wrapping a local instruct model
# ======================================================================================

@dataclass
class Backend:
    model_id: str
    revision: str
    complete: Callable[[str], str]
    gen_config: dict


def load_backend(model_id: str, device: str, max_new_tokens: int,
                 fallback: Optional[str] = FALLBACK_MODEL) -> Backend:
    """Load the model and return a Backend whose `complete(prompt)` runs greedy chat generation.

    Determinism: seeds set; torch.use_deterministic_algorithms(True, warn_only=True) (the
    pre-registration accepts minor cuBLAS nondeterminism). bfloat16 + sdpa on the given device.
    """
    import random
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable — STOP (no CPU fallback per pre-registration).")

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception as e:  # pragma: no cover
        print(f"  [warn] use_deterministic_algorithms not fully available: {e}")

    def _try_load(mid: str):
        tok = AutoTokenizer.from_pretrained(mid)
        model = AutoModelForCausalLM.from_pretrained(
            mid, dtype=torch.bfloat16, attn_implementation="sdpa",
        ).to(device).eval()
        rev = getattr(getattr(model, "config", None), "_name_or_path", mid)
        # Best-effort resolved commit hash from the HF cache.
        commit = _resolve_revision(mid)
        return tok, model, (commit or rev)

    chosen = model_id
    try:
        print(f"  Loading {model_id} (bfloat16, sdpa) on {device} …", flush=True)
        tokenizer, model, revision = _try_load(model_id)
    except Exception as e:
        print(f"  [warn] failed to load {model_id}: {e}")
        if not fallback:
            raise SystemExit(f"model {model_id} failed to load and no fallback — STOP.")
        print(f"  Falling back to {fallback} …", flush=True)
        try:
            tokenizer, model, revision = _try_load(fallback)
            chosen = fallback
        except Exception as e2:
            raise SystemExit(f"both {model_id} and {fallback} failed to load — STOP. ({e2})")

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    gen_config = {
        "max_new_tokens": max_new_tokens, "do_sample": False, "num_beams": 1,
        "temperature": None, "top_p": None, "top_k": None,
    }

    @torch.no_grad()
    def complete(prompt: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        enc = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True,
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
            pad_token_id=tokenizer.pad_token_id,
        )
        gen = out[0][enc["input_ids"].shape[1]:]
        return tokenizer.decode(gen, skip_special_tokens=True)

    print(f"  Model ready: {chosen} @ {revision}", flush=True)
    return Backend(model_id=chosen, revision=str(revision), complete=complete, gen_config=gen_config)


def _resolve_revision(model_id: str) -> Optional[str]:
    """Best-effort: read the resolved snapshot commit hash from the local HF cache."""
    try:
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(model_id, local_files_only=True))
        # snapshots/<commit>/...
        return path.name
    except Exception:
        return None


# ======================================================================================
# LLM episode runner (mechanically reuses Environment + parse_action; adds parse-failure
# accounting + a no-progress guard). Produces an agent_bench.EpisodeResult for the digest.
# ======================================================================================

@dataclass
class LLMEpisode:
    result: EpisodeResult                # for the harness digest + aggregation
    parse_failures: int
    model_calls: int
    no_op_steps: int
    decisions: list = field(default_factory=list)   # rich per-step log for the JSONL freeze


def run_llm_episode(world: ManifestWorld, complete: Callable[[str], str], query: str, gold: set,
                    R: int, qid: str, max_steps: Optional[int] = None,
                    keep_raw: bool = True) -> LLMEpisode:
    monolithic = (world.mode == "monolithic")
    env = Environment(world, query, gold, R, monolithic)
    obs = env.reset()
    if max_steps is None:
        max_steps = 6 * R + 20
    parse_failures = 0
    model_calls = 0
    no_op_steps = 0
    no_progress = 0
    decisions: list = []
    steps = 0
    nudge = ""                       # honest "no new info" feedback for the next prompt

    while not env.done and steps < max_steps:
        prompt = build_prompt(obs)
        if nudge:
            prompt = prompt + nudge
        reply = complete(prompt)
        model_calls += 1
        retried = False
        if not reply_is_parseable(reply):
            # Exactly ONE corrective retry (greedy is deterministic, so the retry must differ).
            reply2 = complete(prompt + RETRY_SUFFIX)
            model_calls += 1
            retried = True
            if reply_is_parseable(reply2):
                reply = reply2
            else:
                # Parse failure: wasted no-op (no read consumed, no progress), logged.
                parse_failures += 1
                no_op_steps += 1
                no_progress += 1
                steps += 1
                nudge = NUDGE_TEXT
                decisions.append({
                    "step": steps, "kind": "PARSE_FAILURE", "retried": True,
                    "reads_after": env.reads_used,
                    "raw": (reply[:300] if keep_raw else None),
                    "raw_retry": (reply2[:300] if keep_raw else None),
                })
                if no_progress >= NO_PROGRESS_LIMIT and not env.done:
                    env.step(Action(ANSWER, ""))     # give up: terminal failure
                continue

        action = LLMPolicy.parse_action(reply)       # REUSED action grammar
        prev_reads = env.reads_used
        prev_disc = len(env.discovered)
        obs, _done = env.step(action)
        steps += 1
        progressed = (action.kind == ANSWER
                      or env.reads_used > prev_reads
                      or len(env.discovered) > prev_disc)
        if progressed:
            no_progress = 0
            nudge = ""
        else:
            no_progress += 1
            nudge = NUDGE_TEXT
        decisions.append({
            "step": steps, "kind": action.kind, "arg": action.arg, "retried": retried,
            "cost": env.reads_used - prev_reads, "reads_after": env.reads_used,
            "n_discovered": len(env.discovered),
            "raw": (reply[:300] if keep_raw else None),
        })
        if (not env.done) and no_progress >= NO_PROGRESS_LIMIT:
            env.step(Action(ANSWER, ""))             # spinning without progress: terminal failure
            decisions.append({"step": steps, "kind": "NO_PROGRESS_TERMINATE",
                              "reads_after": env.reads_used})
            break

    if not env.done:
        env.step(Action(ANSWER, ""))

    trace = [(repr(s.action), s.cost, s.reads_after, s.note) for s in env.history]
    res = EpisodeResult(world.mode, "llm", R, qid, env.success, env.reads_used,
                        env.answer or "", len(env.history), trace)
    return LLMEpisode(result=res, parse_failures=parse_failures, model_calls=model_calls,
                      no_op_steps=no_op_steps, decisions=decisions)


# ======================================================================================
# Driver: sweep modes x budgets x queries with the LLM policy; freeze traces + CSV + digest
# ======================================================================================

def run_llm_driver(repo: Path, gold_path: Path, modes: list, budgets: list, containers: set,
                   backend: Backend, traces_path: Path, csv_path: Path,
                   content_prefix: str = "content-shards", limit: Optional[int] = None,
                   query_ids: Optional[set] = None) -> dict:
    files = load_repo(repo, containers)
    if not files:
        raise SystemExit(f"No source files found under {repo}")
    gold_obj, queries = _load_gold(gold_path)
    by_path = {cf.path: cf for cf in files}
    queries = [q for q in queries if any(p in by_path for p in q["relevant"])]
    if query_ids:
        queries = [q for q in queries if q["id"] in query_ids]
    if limit:
        queries = queries[:limit]

    print(f"Repo: {gold_obj.get('repo','?')} @ {gold_obj.get('commit','?')[:12]}")
    print(f"Model: {backend.model_id} @ {backend.revision}  gen={backend.gen_config}")
    print(f"Files indexed: {len(files)}   Queries: {len(queries)}   "
          f"Modes: {', '.join(modes)}   Budget sweep R: {budgets}\n", flush=True)

    results: list[EpisodeResult] = []
    cells: dict = {}            # (mode, R) -> list[LLMEpisode]
    traces_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_eps = 0
    total_eps = len(modes) * len(budgets) * len(queries)

    with traces_path.open("w") as fh:
        for mode in modes:
            world = build_world(mode, files, containers, DEFAULT_READ_BUDGET,
                                content_prefix=content_prefix)
            for R in budgets:
                for q in queries:
                    gold = set(q["relevant"])
                    ep = run_llm_episode(world, backend.complete, q["query"], gold, R, qid=q["id"])
                    results.append(ep.result)
                    cells.setdefault((mode, R), []).append(ep)
                    rec = {
                        "model": backend.model_id, "revision": backend.revision,
                        "mode": mode, "policy": "llm", "budget": R, "qid": q["id"],
                        "query": q["query"], "gold": sorted(gold),
                        "success": ep.result.success, "reads": ep.result.reads,
                        "answer": ep.result.answer, "n_steps": ep.result.n_steps,
                        "parse_failures": ep.parse_failures, "model_calls": ep.model_calls,
                        "no_op_steps": ep.no_op_steps,
                        "trace": [[a, c, ra, n] for (a, c, ra, n) in ep.result.trace],
                        "decisions": ep.decisions,
                    }
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    n_eps += 1
                    dt = time.time() - t0
                    print(f"  [{n_eps:>3}/{total_eps}] {mode:<18} R={R:<3} {q['id']:<6} "
                          f"succ={int(ep.result.success)} reads={ep.result.reads:<3} "
                          f"pf={ep.parse_failures} calls={ep.model_calls} "
                          f"ans={ep.result.answer[:48] or '∅'}  ({dt:.0f}s)", flush=True)

    digest = _digest(results)
    rows = _aggregate_llm(cells, modes, budgets)
    _write_llm_csv(csv_path, rows)
    print(f"\nLLM trace digest (sha256 over all episodes): {digest}")
    print(f"Traces frozen: {traces_path}")
    print(f"Per-condition CSV: {csv_path}")
    return {"rows": rows, "digest": digest, "cells": cells,
            "n_episodes": len(results), "n_queries": len(queries),
            "model": backend.model_id, "revision": backend.revision,
            "gen_config": backend.gen_config}


def _aggregate_llm(cells: dict, modes: list, budgets: list) -> list:
    rows = []
    for mode in modes:
        for R in budgets:
            eps = cells.get((mode, R), [])
            if not eps:
                continue
            n = len(eps)
            succ = [e for e in eps if e.result.success]
            mean_reads = _mean([e.result.reads for e in eps])
            mean_rts = _mean([e.result.reads for e in succ]) if succ else 0.0
            total_steps = sum(e.result.n_steps for e in eps)
            total_pf = sum(e.parse_failures for e in eps)
            total_calls = sum(e.model_calls for e in eps)
            rows.append({
                "mode": mode, "policy": "llm", "budget": R, "n": n,
                "n_success": len(succ),
                "success_at_budget": round(len(succ) / n, 4),
                "mean_reads_to_success": round(mean_rts, 4),
                "mean_reads_consumed": round(mean_reads, 4),
                "parse_failures": total_pf, "model_calls": total_calls,
                # parse-failure rate = parse failures per model decision step.
                "parse_failure_rate": round(total_pf / total_calls, 4) if total_calls else 0.0,
            })
    return rows


def _write_llm_csv(csv_path: Path, rows: list) -> None:
    import csv as _csv
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["mode", "policy", "budget", "n", "n_success", "success_at_budget",
              "mean_reads_to_success", "mean_reads_consumed",
              "parse_failures", "model_calls", "parse_failure_rate"]
    with csv_path.open("w", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})


# ======================================================================================
# CLI
# ======================================================================================

def main(argv: list) -> int:
    ap = argparse.ArgumentParser(description="Local instruct-model backend + runner for the "
                                             "agent-trace read-budget harness (experiment 5).")
    ap.add_argument("--repo", default=str(HERE / ".cache/repos/react"))
    ap.add_argument("--gold", default=str(HERE / "gold/codebase_queries.json"))
    ap.add_argument("--modes", default=",".join(ab.DEFAULT_MODES))
    ap.add_argument("--budgets", default=",".join(str(b) for b in ab.DEFAULT_BUDGETS))
    ap.add_argument("--containers", default=",".join(sorted(DEFAULT_CONTAINERS)))
    ap.add_argument("--content-prefix", default="content-shards")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--fallback", default=FALLBACK_MODEL)
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--traces", default=str(HERE.parent / "results/agent-trace-llm-traces.jsonl"))
    ap.add_argument("--csv", default=str(DATA_DIR / "agent-trace-llm.csv"))
    ap.add_argument("--limit", type=int, default=None, help="cap #queries (pilot)")
    ap.add_argument("--query-ids", default=None, help="comma-list of query ids to run (pilot)")
    ap.add_argument("--smoke", action="store_true", help="load model, run ONE episode, print trace")
    args = ap.parse_args(argv)

    containers = {c.strip() for c in args.containers.split(",") if c.strip()}
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    budgets = [int(b) for b in args.budgets.split(",") if b.strip()]
    repo = Path(args.repo).expanduser().resolve()
    gold = Path(args.gold).expanduser().resolve()
    if not repo.exists():
        raise SystemExit(f"repo not found at {repo}; clone react at the pinned commit first — STOP.")
    query_ids = ({s.strip() for s in args.query_ids.split(",") if s.strip()}
                 if args.query_ids else None)

    backend = load_backend(args.model, args.device, args.max_new_tokens, fallback=args.fallback)

    if args.smoke:
        files = load_repo(repo, containers)
        gold_obj, queries = _load_gold(gold)
        by_path = {cf.path: cf for cf in files}
        queries = [q for q in queries if any(p in by_path for p in q["relevant"])]
        q = queries[0]
        world = build_world("sharded:semantic", files, containers, DEFAULT_READ_BUDGET,
                            content_prefix=args.content_prefix)
        ep = run_llm_episode(world, backend.complete, q["query"], set(q["relevant"]), 10, q["id"])
        print(f"\nSMOKE: {q['id']} gold={q['relevant']} success={ep.result.success} "
              f"reads={ep.result.reads} answer={ep.result.answer}")
        for d in ep.decisions:
            print("   ", d)
        return 0

    run_llm_driver(repo, gold, modes, budgets, containers, backend,
                   Path(args.traces).resolve(), Path(args.csv).resolve(),
                   content_prefix=args.content_prefix, limit=args.limit, query_ids=query_ids)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

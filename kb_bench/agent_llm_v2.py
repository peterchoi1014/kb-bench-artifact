#!/usr/bin/env python3
"""agent_llm_v2.py — v2 LOCAL instruct-model backend + runner for the agent-trace harness (exp 5).

This is the **v2 re-run** of experiment 5. v1 (`agent_llm.py`, RESULTS-agent-trace-llm.md) gave the
agent a router that listed only `shard_name | file_count`; for `sharded:semantic` the names are
opaque `sem-NN` ids, so the agent routed BLIND, and no shard ever carried a description while the
lexical BM25 baseline routed off full shard contents. v1's 1/336 success is therefore not a clean
measurement of agent navigation. v2 fixes exactly two things and re-runs the SAME pre-registered
claims, FROZEN before any score is seen:

  FIX 1 — descriptive NL manifest (the core fix). The sharded ROUTER now renders one content-derived
          description per shard (agent_bench `manifest_style="descriptive"`): directory shards show
          representative member basenames; semantic shards show `content_bench.top_terms()` over their
          member summaries. This is blind/content-only and compact (a summary, not the full shard).
          All policies (Oracle, BM25-content, BM25-manifest-matched, LLM) run under `descriptive`.
  FIX 2 — the agent prompt states the ANSWER task clearly and NEUTRALLY (task DEFINITION only — no
          hint about which shard/file/answer, no answer distribution, no gold example, no tuning vs
          scores). See SYSTEM_PROMPT_V2 below (frozen verbatim to results/agent-trace-llm-v2-prompt.txt).

Everything else is identical to v1: model meta-llama/Llama-3.1-8B-Instruct (cached), bf16, sdpa,
cuda:0, GREEDY (`do_sample=False`), tokenizer chat template; react @ pinned commit; the 28 single-
target blind gold; success = ANSWER(gold path) within budget; conditions {monolithic,
sharded:directory, sharded:semantic} × R∈{5,10,20,40}. The deterministic Environment / scorer /
digest in `agent_bench.py` are imported UNCHANGED; this module adds only the torch backend, the
frozen v2 prompt, the descriptive-manifest prompt rendering, and the run loop.

Pre-registered claims (UNCHANGED from v1; report each PASS/FAIL @ R=10; NO combined verdict):
  H1 sharding helps : LLM success sharded:semantic − monolithic ≥ +0.20
  H2 LLM > lexical  : LLM success sharded:semantic > 0.071   (the content-indexed BM25 value)
  H3 semantic ≥ dir : LLM success sharded:semantic ≥ sharded:directory

Usage:
  ~/.venvs/finetune/bin/python kb_bench/agent_llm_v2.py             # full pre-registered v2 sweep
  ~/.venvs/finetune/bin/python kb_bench/agent_llm_v2.py --limit 2 --budgets 5   # quick pilot
  ~/.venvs/finetune/bin/python kb_bench/agent_llm_v2.py --smoke     # load model, 1 episode, print
  ~/.venvs/finetune/bin/python kb_bench/agent_llm_v2.py --freeze-prompt-only      # write frozen prompt
"""

from __future__ import annotations

# CUBLAS_WORKSPACE_CONFIG must be set BEFORE torch initializes CUDA for deterministic cuBLAS.
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Import the UNCHANGED harness core (torch-free) + the v1 mechanical infra we reuse verbatim
# (parse-failure detector, no-progress nudge, retry suffix, prompt-size bounds). agent_llm imports
# no torch at module load, so importing it here is torch-free.
import agent_bench as ab  # noqa: E402
from agent_bench import (  # noqa: E402
    Action, Environment, EpisodeResult, LLMPolicy, ManifestWorld,
    ANSWER, OPEN_FILE, READ_ROUTER, READ_SHARD,
    build_world, descriptive_shard_router, _digest, _load_gold, DATA_DIR,
)
from agent_llm import (  # noqa: E402
    reply_is_parseable, NUDGE_TEXT, RETRY_SUFFIX,
    LIST_CAP, LIST_CHAR_BUDGET, SUMMARY_CHARS, NO_PROGRESS_LIMIT,
    MAX_NEW_TOKENS, SEED, _resolve_revision, Backend,
)
from bench import DEFAULT_READ_BUDGET  # noqa: E402
from codebase_bench import DEFAULT_CONTAINERS, load_repo, _mean  # noqa: E402

# --------------------------------------------------------------------------------------
# FROZEN constants (authored ONCE, before any score was seen). None are tuned against success.
# --------------------------------------------------------------------------------------
DEFAULT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
FALLBACK_MODEL = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_DEVICE = "cuda:0"
MANIFEST_STYLE = "descriptive"     # v2 runs everything under the descriptive NL manifest (FIX 1)
PROMPT_PATH = HERE.parent / "results" / "agent-trace-llm-v2-prompt.txt"

# ======================================================================================
# FIX 2 — the FROZEN v2 system prompt. It states the ANSWER task clearly and NEUTRALLY: the job is
# to locate the single file that answers the question and commit with ANSWER <path> under a limited
# read budget. It gives NO hint about which shard/file/answer, NO answer-distribution information,
# and NO example built from a gold answer (examples use placeholders only). Authored once; it will
# NOT be revised after seeing scores. If scores ever force a prompt change, the run STOPS instead.
# ======================================================================================
SYSTEM_PROMPT_V2 = (
    "You are a code-navigation agent. Your task is to find the ONE file in a repository that "
    "answers the user's question, and to commit to it.\n"
    "\n"
    "YOUR TASK\n"
    "- You are given a question about where something is implemented or defined in a codebase.\n"
    "- Your goal is to identify the single file that answers that question and commit to it with "
    "the action ANSWER <path>. Committing ends the episode.\n"
    "- You have a LIMITED read budget. Every READ action (READ_ROUTER, READ_SHARD, OPEN_FILE) "
    "costs one unit of budget; ANSWER costs nothing. You cannot read the whole repository, and if "
    "you run out of budget without answering, the episode fails.\n"
    "- So spend reads to gather enough information to identify the right file, and once you have "
    "identified the file that answers the question, ANSWER it. You do not have to keep reading "
    "after you have found it.\n"
    "\n"
    "HOW THE MANIFEST WORKS\n"
    "- A sharded manifest has a ROUTER you read first: a table listing every shard with its file "
    "count and a short DESCRIPTION of what that shard contains (for a directory shard the "
    "description lists some of its file names; for a topic shard it lists the shard's most common "
    "content terms). Use these descriptions to decide which shard is most relevant.\n"
    "- A monolithic manifest has no router; it is a single flat listing of all files, each with a "
    "short summary.\n"
    "- READ_ROUTER reveals the next page of the router (or, in monolithic mode, of the flat "
    "listing).\n"
    "- READ_SHARD <name> reveals the next page of one shard's file listing (sharded mode only). "
    "Choose the shard whose description best matches the question.\n"
    "- OPEN_FILE <path> reveals a discovered file's summary (optional; listings already show "
    "summaries).\n"
    "- ANSWER <path> commits to the single file that answers the question and ends the episode.\n"
    "\n"
    "RULES\n"
    "- You may only OPEN_FILE or ANSWER an EXACT path shown in the discovered file entries.\n"
    "- Do not repeat a read that returned nothing new (a shard or router already read to the end, "
    "or a name that does not exist).\n"
    "- Reply with EXACTLY ONE action and NOTHING else: no explanation, no extra lines.\n"
    "- The action MUST be exactly one of these forms (the <...> are placeholders you fill in):\n"
    "    READ_ROUTER\n"
    "    READ_SHARD <name>\n"
    "    OPEN_FILE <path>\n"
    "    ANSWER <path>\n"
)


# ======================================================================================
# v2 prompt building — descriptive shard lines (FIX 1) + the discovered-file listing
# ======================================================================================

def build_prompt_v2(obs) -> str:
    """User-content prompt for the v2 run. Unlike v1 (which appended file entries to the harness's
    count-only render_prompt), v2 renders the observation from scratch so it can surface, for every
    REVEALED shard, the NL description the descriptive router carries (FIX 1) — exactly the routing
    signal the manifest-matched BM25 baseline also sees. Discovered file entries are listed (bounded
    by LIST_CAP / LIST_CHAR_BUDGET, reused from v1) so the agent can name an exact OPEN_FILE/ANSWER
    path. No gold, query-expansion, or answer hint is injected — only what the env exposes."""
    lines = [
        f"Question: {obs.query}",
        f"Manifest mode: {obs.mode}",
        f"Read budget left: {obs.budget_left} of {obs.budget} (each READ costs 1; ANSWER is free).",
        f"Last result: {obs.text}",
    ]
    # Shards revealed by the router, with their descriptions (descriptive manifest).
    if obs.shards_seen:
        lines.append("")
        lines.append("Shards visible from the router (name | #files | description):")
        for name, count in obs.shards_seen[:80]:
            desc = obs.shard_descriptors.get(name, "")
            if desc:
                lines.append(f"- {name} ({count} files): {desc}")
            else:
                lines.append(f"- {name} ({count} files)")
    # Files discovered so far (paths the agent may OPEN_FILE / ANSWER).
    if obs.discovered:
        lines.append("")
        lines.append("Discovered file entries (you may OPEN_FILE or ANSWER any EXACT path below):")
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
            lines.append(f"… and {remaining} more discovered file(s) not shown "
                         "(read more pages to reveal).")
    lines.append("")
    lines.append("Legal actions: " + "; ".join(obs.available))
    lines.append("Reply with exactly one action.")
    return "\n".join(lines)


# ======================================================================================
# Backend: a complete(prompt) -> text callable wrapping a local instruct model (v2 system prompt)
# ======================================================================================

def load_backend_v2(model_id: str, device: str, max_new_tokens: int,
                    fallback: Optional[str] = FALLBACK_MODEL) -> Backend:
    """Load the model and return a Backend whose `complete(prompt)` runs greedy chat generation
    under the FROZEN v2 system prompt. Identical generation config to v1 (bf16, sdpa, greedy,
    seeded, deterministic-algorithms warn_only); only the system prompt differs."""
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
            {"role": "system", "content": SYSTEM_PROMPT_V2},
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


# ======================================================================================
# LLM episode runner (mechanically reuses Environment + parse_action; adds parse-failure
# accounting + a no-progress guard — identical mechanics to v1, only build_prompt differs).
# ======================================================================================

@dataclass
class LLMEpisode:
    result: EpisodeResult
    parse_failures: int
    model_calls: int
    no_op_steps: int
    decisions: list = field(default_factory=list)


def run_llm_episode_v2(world: ManifestWorld, complete: Callable[[str], str], query: str, gold: set,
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
    nudge = ""

    while not env.done and steps < max_steps:
        prompt = build_prompt_v2(obs)
        if nudge:
            prompt = prompt + nudge
        reply = complete(prompt)
        model_calls += 1
        retried = False
        if not reply_is_parseable(reply):
            reply2 = complete(prompt + RETRY_SUFFIX)
            model_calls += 1
            retried = True
            if reply_is_parseable(reply2):
                reply = reply2
            else:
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
                    env.step(Action(ANSWER, ""))
                continue

        action = LLMPolicy.parse_action(reply)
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
            env.step(Action(ANSWER, ""))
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
# Driver: sweep modes x budgets x queries with the LLM policy under the descriptive manifest;
# freeze traces + CSV + digest. (The deterministic Oracle/BM25 brackets are produced torch-free
# by agent_bench.run_driver(..., manifest_style="descriptive"); see the v2 memo + reproduce cmd.)
# ======================================================================================

def run_llm_driver_v2(repo: Path, gold_path: Path, modes: list, budgets: list, containers: set,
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
    print(f"Manifest style: {MANIFEST_STYLE}  Files indexed: {len(files)}   "
          f"Queries: {len(queries)}   Modes: {', '.join(modes)}   Budget sweep R: {budgets}\n",
          flush=True)

    results: list[EpisodeResult] = []
    cells: dict = {}            # (mode, R) -> list[LLMEpisode]
    traces_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_eps = 0
    total_eps = len(modes) * len(budgets) * len(queries)

    with traces_path.open("w") as fh:
        for mode in modes:
            world = build_world(mode, files, containers, DEFAULT_READ_BUDGET,
                                content_prefix=content_prefix, manifest_style=MANIFEST_STYLE)
            for R in budgets:
                for q in queries:
                    gold = set(q["relevant"])
                    ep = run_llm_episode_v2(world, backend.complete, q["query"], gold, R,
                                            qid=q["id"])
                    results.append(ep.result)
                    cells.setdefault((mode, R), []).append(ep)
                    rec = {
                        "model": backend.model_id, "revision": backend.revision,
                        "manifest_style": MANIFEST_STYLE,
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
    print(f"\nLLM v2 trace digest (sha256 over all episodes): {digest}")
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
            total_pf = sum(e.parse_failures for e in eps)
            total_calls = sum(e.model_calls for e in eps)
            rows.append({
                "mode": mode, "policy": "llm", "budget": R, "n": n,
                "n_success": len(succ),
                "success_at_budget": round(len(succ) / n, 4),
                "mean_reads_to_success": round(mean_rts, 4),
                "mean_reads_consumed": round(mean_reads, 4),
                "parse_failures": total_pf, "model_calls": total_calls,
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


def freeze_prompt(path: Path = PROMPT_PATH) -> str:
    """Write the FROZEN v2 system prompt verbatim to disk (audit artifact). Returns its sha256."""
    import hashlib
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(SYSTEM_PROMPT_V2)
    h = hashlib.sha256(SYSTEM_PROMPT_V2.encode("utf-8")).hexdigest()
    print(f"Frozen v2 system prompt written: {path}  sha256={h[:16]}…")
    return h


# ======================================================================================
# CLI
# ======================================================================================

def main(argv: list) -> int:
    ap = argparse.ArgumentParser(description="v2 local instruct-model backend + runner for the "
                                             "agent-trace read-budget harness (descriptive manifest).")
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
    ap.add_argument("--traces", default=str(HERE.parent / "results/agent-trace-llm-v2-traces.jsonl"))
    ap.add_argument("--csv", default=str(DATA_DIR / "agent-trace-llm-v2.csv"))
    ap.add_argument("--limit", type=int, default=None, help="cap #queries (pilot)")
    ap.add_argument("--query-ids", default=None, help="comma-list of query ids to run (pilot)")
    ap.add_argument("--smoke", action="store_true", help="load model, run ONE episode, print trace")
    ap.add_argument("--freeze-prompt-only", action="store_true",
                    help="write the frozen v2 system prompt to disk and exit (no model load)")
    args = ap.parse_args(argv)

    # Always (re)freeze the prompt artifact so the on-disk copy matches the run.
    freeze_prompt()
    if args.freeze_prompt_only:
        return 0

    containers = {c.strip() for c in args.containers.split(",") if c.strip()}
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    budgets = [int(b) for b in args.budgets.split(",") if b.strip()]
    repo = Path(args.repo).expanduser().resolve()
    gold = Path(args.gold).expanduser().resolve()
    if not repo.exists():
        raise SystemExit(f"repo not found at {repo}; clone react at the pinned commit first — STOP.")
    query_ids = ({s.strip() for s in args.query_ids.split(",") if s.strip()}
                 if args.query_ids else None)

    backend = load_backend_v2(args.model, args.device, args.max_new_tokens, fallback=args.fallback)

    if args.smoke:
        files = load_repo(repo, containers)
        gold_obj, queries = _load_gold(gold)
        by_path = {cf.path: cf for cf in files}
        queries = [q for q in queries if any(p in by_path for p in q["relevant"])]
        q = queries[0]
        world = build_world("sharded:semantic", files, containers, DEFAULT_READ_BUDGET,
                            content_prefix=args.content_prefix, manifest_style=MANIFEST_STYLE)
        ep = run_llm_episode_v2(world, backend.complete, q["query"], set(q["relevant"]), 10, q["id"])
        print(f"\nSMOKE: {q['id']} gold={q['relevant']} success={ep.result.success} "
              f"reads={ep.result.reads} answer={ep.result.answer}")
        for d in ep.decisions:
            print("   ", d)
        return 0

    run_llm_driver_v2(repo, gold, modes, budgets, containers, backend,
                      Path(args.traces).resolve(), Path(args.csv).resolve(),
                      content_prefix=args.content_prefix, limit=args.limit, query_ids=query_ids)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

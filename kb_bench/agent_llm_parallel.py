#!/usr/bin/env python3
"""Parallel execution adapter for the frozen agent-trace harness.

This changes execution scheduling only: every episode still uses the frozen v2
prompt, unchanged `run_llm_episode_v2`, and the same the internal endpoint backend call shape as
the selected backend. It exists so slow hosted models can be measured without
changing the prompt, gold, scorer, or success rule.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import agent_bench as ab  # noqa: E402
from agent_bench import DATA_DIR, _digest, _load_gold, build_world  # noqa: E402
from agent_llm_v2 import MANIFEST_STYLE, run_llm_episode_v2  # noqa: E402
from agent_llm_v3 import (  # noqa: E402
    TRAPI_API_VERSION,
    TRAPI_ENDPOINT,
    TRAPI_SCOPE,
    load_backend_trapi,
)
from agent_llm_reasoning import (  # noqa: E402
    DEFAULT_MAX_COMPLETION_TOKENS,
    REASONING_DEPLOYMENT,
    load_backend_reasoning,
)
from bench import DEFAULT_READ_BUDGET  # noqa: E402
from codebase_bench import DEFAULT_CONTAINERS, SKIP_DIRS, load_repo, _mean  # noqa: E402


CORPORA = {
    "react": {
        "repo": HERE / ".cache/repos/react",
        "gold": HERE / "gold/codebase_queries.json",
        "containers": sorted(DEFAULT_CONTAINERS),
        "content_prefix": "content-shards",
        "skip_dirs": SKIP_DIRS,
    },
    "django": {
        "repo": HERE / ".cache/repos/django",
        "gold": HERE / "gold/codebase_queries_django.json",
        "containers": ["django"],
        "content_prefix": "django-content-shards",
        "skip_dirs": SKIP_DIRS,
    },
    "kubernetes": {
        "repo": HERE / ".cache/repos/kubernetes",
        "gold": HERE / "gold/codebase_queries_kubernetes.json",
        "containers": ["pkg", "staging/src/k8s.io"],
        "content_prefix": "kubernetes-content-shards",
        "skip_dirs": SKIP_DIRS | {"vendor"},
    },
}


def _safe_model_name(name: str) -> str:
    return name.replace("/", "_").replace(":", "_")


def _parse_list(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def _load_inputs(repo: Path, gold: Path, containers: set[str], skip_dirs: set[str],
                 query_ids: set[str] | None, limit: int | None):
    files = load_repo(repo, containers, skip_dirs)
    gold_obj, queries = _load_gold(gold)
    by_path = {cf.path: cf for cf in files}
    queries = [q for q in queries if any(p in by_path for p in q["relevant"])]
    if query_ids:
        queries = [q for q in queries if q["id"] in query_ids]
    if limit:
        queries = queries[:limit]
    return files, gold_obj, queries


def _aggregate(records: list[dict], modes: list[str], budgets: list[int], reps: int) -> list[dict]:
    rows = []
    for run_index in range(1, reps + 1):
        for mode in modes:
            for budget in budgets:
                subset = [r for r in records if r["run_index"] == run_index
                          and r["mode"] == mode and r["budget"] == budget]
                if not subset:
                    continue
                n = len(subset)
                succ = [r for r in subset if r["success"]]
                calls = sum(r["model_calls"] for r in subset)
                pf = sum(r["parse_failures"] for r in subset)
                rows.append({
                    "run_index": run_index,
                    "mode": mode,
                    "policy": "llm",
                    "budget": budget,
                    "n": n,
                    "n_success": len(succ),
                    "success_at_budget": round(len(succ) / n, 4),
                    "mean_reads_to_success": round(_mean([r["reads"] for r in succ]), 4) if succ else 0.0,
                    "mean_reads_consumed": round(_mean([r["reads"] for r in subset]), 4),
                    "parse_failures": pf,
                    "model_calls": calls,
                    "parse_failure_rate": round(pf / calls, 4) if calls else 0.0,
                    "digest": _digest([r["_result"] for r in subset]),
                })
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = ["run_index", "mode", "policy", "budget", "n", "n_success", "success_at_budget",
              "mean_reads_to_success", "mean_reads_consumed", "parse_failures", "model_calls",
              "parse_failure_rate", "digest"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: row[k] for k in fields})


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Parallel adapter for frozen agent-trace LLM runs.")
    ap.add_argument("--backend", choices=("standard", "reasoning"), default="standard")
    ap.add_argument("--corpus", choices=sorted(CORPORA), default="react")
    ap.add_argument("--repo", default=None)
    ap.add_argument("--gold", default=None)
    ap.add_argument("--modes", default="monolithic,sharded:directory")
    ap.add_argument("--budgets", default="10")
    ap.add_argument("--containers", default=None)
    ap.add_argument("--content-prefix", default=None)
    ap.add_argument("--skip-dirs", default=None,
                    help="extra dirs to skip (comma-sep), unioned with the corpus preset "
                         "(mirrors agent_llm_regime.py --skip-dirs; needed e.g. for github-docs)")
    ap.add_argument("--deployment", default=None)
    ap.add_argument("--endpoint", default=TRAPI_ENDPOINT)
    ap.add_argument("--scope", default=TRAPI_SCOPE)
    ap.add_argument("--api-version", default=TRAPI_API_VERSION)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-completion-tokens", type=int, default=DEFAULT_MAX_COMPLETION_TOKENS)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--query-ids", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--traces", default=None)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--summary", default=None)
    args = ap.parse_args(argv)

    defaults = CORPORA[args.corpus]
    repo = Path(args.repo or defaults["repo"]).expanduser().resolve()
    gold = Path(args.gold or defaults["gold"]).expanduser().resolve()
    containers = set(_parse_list(args.containers)) if args.containers else set(defaults["containers"])
    content_prefix = args.content_prefix or defaults["content_prefix"]
    skip_dirs = set(defaults["skip_dirs"])
    if args.skip_dirs:
        skip_dirs |= set(_parse_list(args.skip_dirs))
    modes = _parse_list(args.modes)
    budgets = [int(x) for x in _parse_list(args.budgets)]
    query_ids = set(_parse_list(args.query_ids)) if args.query_ids else None
    deployment = args.deployment or (REASONING_DEPLOYMENT if args.backend == "reasoning" else None)
    if not deployment:
        raise SystemExit("--deployment is required for --backend standard")

    safe = _safe_model_name(deployment)
    traces = Path(args.traces or f"results/agent-trace-capability-curve-{safe}-{args.corpus}-traces.jsonl").resolve()
    csv_path = Path(args.csv or DATA_DIR / f"agent-trace-capability-curve-{safe}-{args.corpus}.csv").resolve()
    summary_path = Path(args.summary or f"results/agent-trace-capability-curve-{safe}-{args.corpus}-summary.json").resolve()

    files, gold_obj, queries = _load_inputs(repo, gold, containers, skip_dirs, query_ids, args.limit)
    worlds = {
        mode: build_world(mode, files, containers, DEFAULT_READ_BUDGET,
                          content_prefix=content_prefix, manifest_style=MANIFEST_STYLE)
        for mode in modes
    }
    print(f"Repo: {gold_obj.get('repo', '?')} @ {gold_obj.get('commit', '?')[:12]}")
    print(f"Parallel run: backend={args.backend} deployment={deployment} workers={args.workers} "
          f"corpus={args.corpus} queries={len(queries)} modes={modes} budgets={budgets} reps={args.reps}",
          flush=True)

    local = threading.local()
    backend_refs = []
    backend_lock = threading.Lock()

    def get_backend():
        if hasattr(local, "backend"):
            return local.backend
        if args.backend == "reasoning":
            backend = load_backend_reasoning(
                endpoint=args.endpoint,
                deployment=deployment,
                scope=args.scope,
                api_version=args.api_version,
                max_completion_tokens=args.max_completion_tokens,
            )
        else:
            backend = load_backend_trapi(
                endpoint=args.endpoint,
                deployment=deployment,
                scope=args.scope,
                api_version=args.api_version,
                max_tokens=args.max_tokens,
            )
        local.backend = backend
        with backend_lock:
            backend_refs.append(backend)
        return backend

    jobs = []
    q_order = {q["id"]: i for i, q in enumerate(queries)}
    for run_index in range(1, args.reps + 1):
        for mode_i, mode in enumerate(modes):
            for budget in budgets:
                for q in queries:
                    jobs.append((run_index, mode_i, mode, budget, q))

    t0 = time.time()
    done_count = 0

    def run_job(job):
        run_index, mode_i, mode, budget, q = job
        backend = get_backend()
        ep = run_llm_episode_v2(worlds[mode], backend.complete, q["query"],
                                set(q["relevant"]), budget, qid=q["id"])
        rec = {
            "run_index": run_index,
            "_mode_i": mode_i,
            "_q_i": q_order[q["id"]],
            "_result": ep.result,
            "model": backend.model_id,
            "revision": backend.revision,
            "manifest_style": MANIFEST_STYLE,
            "mode": mode,
            "policy": "llm",
            "budget": budget,
            "qid": q["id"],
            "query": q["query"],
            "gold": sorted(q["relevant"]),
            "success": ep.result.success,
            "reads": ep.result.reads,
            "answer": ep.result.answer,
            "n_steps": ep.result.n_steps,
            "parse_failures": ep.parse_failures,
            "model_calls": ep.model_calls,
            "no_op_steps": ep.no_op_steps,
            "trace": [[a, c, ra, n] for (a, c, ra, n) in ep.result.trace],
            "decisions": ep.decisions,
        }
        return rec

    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_job, job) for job in jobs]
        for fut in as_completed(futs):
            rec = fut.result()
            records.append(rec)
            done_count += 1
            print(f"  [{done_count:>3}/{len(jobs)}] run={rec['run_index']} {rec['mode']:<18} "
                  f"R={rec['budget']:<3} {rec['qid']:<7} succ={int(rec['success'])} "
                  f"reads={rec['reads']:<3} pf={rec['parse_failures']} calls={rec['model_calls']} "
                  f"ans={rec['answer'][:48] or '∅'} ({time.time() - t0:.0f}s)", flush=True)

    records.sort(key=lambda r: (r["run_index"], r["_mode_i"], r["budget"], r["_q_i"]))
    traces.parent.mkdir(parents=True, exist_ok=True)
    with traces.open("w") as fh:
        for rec in records:
            clean = {k: v for k, v in rec.items() if not k.startswith("_")}
            fh.write(json.dumps(clean) + "\n")

    rows = _aggregate(records, modes, budgets, args.reps)
    _write_csv(csv_path, rows)
    run_digests = []
    for run_index in range(1, args.reps + 1):
        subset = [r["_result"] for r in records if r["run_index"] == run_index]
        run_digests.append({"run_index": run_index, "digest": _digest(subset)})

    worker_stats = [getattr(b, "stats", {}) for b in backend_refs]
    total_stats = {
        "api_requests": sum(int(s.get("api_requests") or 0) for s in worker_stats),
        "retries": sum(int(s.get("retries") or 0) for s in worker_stats),
        "empty_contents": sum(int(s.get("empty_contents") or 0) for s in worker_stats),
        "served_models": sorted({str(s.get("served_model")) for s in worker_stats if s.get("served_model")}),
        "worker_count": len(worker_stats),
    }
    summary = {
        "kind": "parallel-llm",
        "backend": args.backend,
        "corpus": args.corpus,
        "repo": str(repo),
        "gold": str(gold),
        "manifest_style": MANIFEST_STYLE,
        "containers": sorted(containers),
        "skip_dirs": sorted(skip_dirs),
        "n_files": len(files),
        "n_queries": len(queries),
        "n_episodes": len(records),
        "model": deployment,
        "gen_config": {
            "max_tokens": args.max_tokens if args.backend == "standard" else None,
            "max_completion_tokens": args.max_completion_tokens if args.backend == "reasoning" else None,
            "temperature": 0 if args.backend == "standard" else "not_sent",
            "workers": args.workers,
        },
        "backend_stats": total_stats,
        "worker_stats": worker_stats,
        "run_digests": run_digests,
        "rows": rows,
        "traces": str(traces),
        "csv": str(csv_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n")
    print(f"\nRun digests: {run_digests}")
    print(f"Traces frozen: {traces}")
    print(f"Summary: {summary_path}")
    print(f"the internal endpoint stats: {total_stats}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

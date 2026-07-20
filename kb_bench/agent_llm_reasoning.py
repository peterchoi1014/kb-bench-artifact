#!/usr/bin/env python3
"""Reasoning-model backend for the frozen agent-trace harness.

This runner is only for models such as gpt-5 that reject the non-reasoning
`max_tokens` + `temperature=0` completion call. It reuses the frozen v2 prompt
and the unchanged agent episode loop; the backend call changes only:

  * `max_completion_tokens` instead of `max_tokens`
  * no `temperature` parameter

The runner can repeat a corpus/condition 3x and writes run-indexed traces plus
per-run digests so nondeterministic reasoning runs are auditable.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import agent_bench as ab  # noqa: E402
from agent_bench import DATA_DIR, build_world, _digest, _load_gold  # noqa: E402
from agent_llm import Backend  # noqa: E402
from agent_llm_v2 import MANIFEST_STYLE, run_llm_episode_v2  # noqa: E402
from agent_llm_v3 import (  # noqa: E402
    FROZEN_PROMPT_SHA_PREFIX,
    TRAPI_API_VERSION,
    TRAPI_DEPLOYMENT,
    TRAPI_ENDPOINT,
    TRAPI_SCOPE,
    load_frozen_prompt,
)
from bench import DEFAULT_READ_BUDGET  # noqa: E402
from codebase_bench import DEFAULT_CONTAINERS, SKIP_DIRS, load_repo, _mean  # noqa: E402


REASONING_DEPLOYMENT = "gpt-5_2025-08-07"
DEFAULT_MAX_COMPLETION_TOKENS = 4096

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


def _load_corpus(corpus: str, repo: Path, gold: Path, containers: set[str],
                 skip_dirs: set[str], query_ids: set[str] | None,
                 limit: int | None):
    files = load_repo(repo, containers, skip_dirs)
    if not files:
        raise SystemExit(f"No source files found under {repo}")
    gold_obj, queries = _load_gold(gold)
    by_path = {cf.path: cf for cf in files}
    queries = [q for q in queries if any(p in by_path for p in q["relevant"])]
    if query_ids:
        queries = [q for q in queries if q["id"] in query_ids]
    if limit:
        queries = queries[:limit]
    return files, gold_obj, queries


def load_backend_reasoning(
    endpoint: str = TRAPI_ENDPOINT,
    deployment: str = REASONING_DEPLOYMENT,
    scope: str = TRAPI_SCOPE,
    api_version: str = TRAPI_API_VERSION,
    max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
) -> Backend:
    """Return a Backend using the reasoning-model-compatible the internal endpoint call."""
    import random as _random
    from azure.identity import AzureCliCredential, get_bearer_token_provider
    from openai import AzureOpenAI
    from openai import (
        APIConnectionError,
        APIStatusError,
        APITimeoutError,
        AuthenticationError,
        InternalServerError,
        NotFoundError,
        PermissionDeniedError,
        RateLimitError,
    )

    system_prompt = load_frozen_prompt(sha_prefix=FROZEN_PROMPT_SHA_PREFIX)
    token_provider = get_bearer_token_provider(AzureCliCredential(), scope)
    client = AzureOpenAI(
        azure_endpoint=endpoint,
        azure_ad_token_provider=token_provider,
        api_version=api_version,
    )

    stats = {"api_requests": 0, "retries": 0, "empty_contents": 0, "served_model": None}
    gen_config = {
        "max_completion_tokens": max_completion_tokens,
        "endpoint": endpoint,
        "deployment": deployment,
        "api_version": api_version,
        "scope": scope,
        "backend": "internal-endpoint-azure-openai-reasoning",
        "temperature": "not_sent",
    }
    transient = (RateLimitError, InternalServerError, APITimeoutError, APIConnectionError)
    max_api_retries = 20
    backoff_cap_s = 60.0

    def complete(prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        last_err: Optional[Exception] = None
        for attempt in range(max_api_retries + 1):
            try:
                stats["api_requests"] += 1
                resp = client.chat.completions.create(
                    model=deployment,
                    messages=messages,
                    max_completion_tokens=max_completion_tokens,
                )
                if stats["served_model"] is None:
                    stats["served_model"] = getattr(resp, "model", None)
                content = resp.choices[0].message.content
                if content is None:
                    stats["empty_contents"] += 1
                    return ""
                if content == "":
                    stats["empty_contents"] += 1
                return content
            except NotFoundError as e:
                raise SystemExit(
                    f"the internal endpoint deployment '{deployment}' at {endpoint} returned 404 — STOP. [{e}]")
            except (AuthenticationError, PermissionDeniedError) as e:
                raise SystemExit(
                    f"the internal endpoint auth failed for scope '{scope}' — STOP "
                    f"(run `az account get-access-token --scope {scope}` first) [{e}]")
            except transient as e:
                last_err = e
                stats["retries"] += 1
                if attempt >= max_api_retries:
                    break
                time.sleep(min(backoff_cap_s, 2.0 ** attempt) + _random.uniform(0, 0.5))
            except APIStatusError as e:
                code = getattr(e, "status_code", None)
                if code is not None and (code in (424, 429) or 500 <= code < 600):
                    last_err = e
                    stats["retries"] += 1
                    if attempt >= max_api_retries:
                        break
                    backoff = (1.0 + _random.uniform(0, 0.5)
                               if code in (424, 503)
                               else min(backoff_cap_s, 2.0 ** attempt) + _random.uniform(0, 0.5))
                    time.sleep(backoff)
                else:
                    raise SystemExit(f"the internal endpoint non-retryable API error (status={code}) — STOP [{e}]")
        raise SystemExit(
            f"the internal endpoint transient errors exhausted {max_api_retries} retries — STOP [{last_err}]")

    probe = complete("PROBE: reply with the single action READ_ROUTER and nothing else.")
    revision = stats["served_model"] or f"{endpoint}@{api_version}"
    print(f"  the internal endpoint reasoning backend ready: deployment={deployment} "
          f"served_model={stats['served_model']} endpoint={endpoint} api_version={api_version} "
          f"max_completion_tokens={max_completion_tokens}")
    print(f"  Probe reply: {probe!r}")

    backend = Backend(model_id=deployment, revision=str(revision),
                      complete=complete, gen_config=gen_config)
    backend.stats = stats  # type: ignore[attr-defined]
    return backend


def _aggregate_run(cells: dict, modes: list[str], budgets: list[int], run_index: int) -> list[dict]:
    rows = []
    for mode in modes:
        for R in budgets:
            eps = cells.get((run_index, mode, R), [])
            if not eps:
                continue
            n = len(eps)
            succ = [e for e in eps if e.result.success]
            total_pf = sum(e.parse_failures for e in eps)
            total_calls = sum(e.model_calls for e in eps)
            rows.append({
                "run_index": run_index,
                "mode": mode,
                "policy": "llm",
                "budget": R,
                "n": n,
                "n_success": len(succ),
                "success_at_budget": round(len(succ) / n, 4),
                "mean_reads_to_success": round(_mean([e.result.reads for e in succ]), 4) if succ else 0.0,
                "mean_reads_consumed": round(_mean([e.result.reads for e in eps]), 4),
                "parse_failures": total_pf,
                "model_calls": total_calls,
                "parse_failure_rate": round(total_pf / total_calls, 4) if total_calls else 0.0,
                "digest": _digest([e.result for e in eps]),
            })
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "run_index", "mode", "policy", "budget", "n", "n_success",
        "success_at_budget", "mean_reads_to_success", "mean_reads_consumed",
        "parse_failures", "model_calls", "parse_failure_rate", "digest",
    ]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: row[k] for k in fields})


def run_reasoning_driver(
    corpus: str,
    repo: Path,
    gold_path: Path,
    modes: list[str],
    budgets: list[int],
    containers: set[str],
    skip_dirs: set[str],
    content_prefix: str,
    backend: Backend,
    traces_path: Path,
    csv_path: Path,
    summary_path: Path,
    reps: int,
    query_ids: set[str] | None = None,
    limit: int | None = None,
) -> dict:
    files, gold_obj, queries = _load_corpus(corpus, repo, gold_path, containers, skip_dirs, query_ids, limit)
    print(f"Repo: {gold_obj.get('repo', '?')} @ {gold_obj.get('commit', '?')[:12]}")
    print(f"Corpus: {corpus}  Model: {backend.model_id} @ {backend.revision}  gen={backend.gen_config}")
    print(f"Manifest style: {MANIFEST_STYLE}  Files indexed: {len(files)}  Queries: {len(queries)}  "
          f"Modes: {', '.join(modes)}  R={budgets}  reps={reps}", flush=True)

    traces_path.parent.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    run_digests: list[dict] = []
    cells: dict = {}
    t0 = time.time()
    total = reps * len(modes) * len(budgets) * len(queries)
    n_eps = 0

    with traces_path.open("w") as fh:
        for run_index in range(1, reps + 1):
            run_results = []
            for mode in modes:
                world = build_world(mode, files, containers, DEFAULT_READ_BUDGET,
                                    content_prefix=content_prefix, manifest_style=MANIFEST_STYLE)
                print(f"  world {mode}: shards={len(world.shard_docs)} "
                      f"router_pages={world.router_pages} flat_pages={world.flat_pages()} "
                      f"run={run_index}", flush=True)
                for R in budgets:
                    for q in queries:
                        ep = run_llm_episode_v2(world, backend.complete, q["query"],
                                                set(q["relevant"]), R, qid=q["id"])
                        run_results.append(ep.result)
                        cells.setdefault((run_index, mode, R), []).append(ep)
                        rec = {
                            "run_index": run_index,
                            "model": backend.model_id,
                            "revision": backend.revision,
                            "manifest_style": MANIFEST_STYLE,
                            "mode": mode,
                            "policy": "llm",
                            "budget": R,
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
                        fh.write(json.dumps(rec) + "\n")
                        fh.flush()
                        n_eps += 1
                        print(f"  [{n_eps:>3}/{total}] run={run_index} {mode:<18} R={R:<3} "
                              f"{q['id']:<7} succ={int(ep.result.success)} reads={ep.result.reads:<3} "
                              f"pf={ep.parse_failures} calls={ep.model_calls} "
                              f"ans={ep.result.answer[:48] or '∅'} ({time.time() - t0:.0f}s)",
                              flush=True)
            run_digests.append({"run_index": run_index, "digest": _digest(run_results)})
            all_rows.extend(_aggregate_run(cells, modes, budgets, run_index))

    _write_csv(csv_path, all_rows)
    backend_stats = getattr(backend, "stats", {})
    summary = {
        "kind": "reasoning-llm",
        "corpus": corpus,
        "repo": str(repo),
        "gold": str(gold_path),
        "manifest_style": MANIFEST_STYLE,
        "containers": sorted(containers),
        "skip_dirs": sorted(skip_dirs),
        "n_files": len(files),
        "n_queries": len(queries),
        "n_episodes": n_eps,
        "model": backend.model_id,
        "revision": backend.revision,
        "gen_config": backend.gen_config,
        "backend_stats": backend_stats,
        "run_digests": run_digests,
        "rows": all_rows,
        "traces": str(traces_path),
        "csv": str(csv_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n")
    print(f"\nReasoning run digests: {run_digests}")
    print(f"Traces frozen: {traces_path}")
    print(f"CSV: {csv_path}")
    print(f"Summary: {summary_path}")
    print(f"the internal endpoint stats: {backend_stats}")
    return summary


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        description="Reasoning-model backend for frozen agent-trace harness.")
    ap.add_argument("--corpus", choices=sorted(CORPORA), default="react")
    ap.add_argument("--repo", default=None)
    ap.add_argument("--gold", default=None)
    ap.add_argument("--modes", default="monolithic,sharded:directory")
    ap.add_argument("--budgets", default="10")
    ap.add_argument("--containers", default=None)
    ap.add_argument("--content-prefix", default=None)
    ap.add_argument("--deployment", default=REASONING_DEPLOYMENT)
    ap.add_argument("--endpoint", default=TRAPI_ENDPOINT)
    ap.add_argument("--scope", default=TRAPI_SCOPE)
    ap.add_argument("--api-version", default=TRAPI_API_VERSION)
    ap.add_argument("--max-completion-tokens", type=int, default=DEFAULT_MAX_COMPLETION_TOKENS)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--traces", default=None)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--summary", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--query-ids", default=None)
    args = ap.parse_args(argv)

    defaults = CORPORA[args.corpus]
    repo = Path(args.repo or defaults["repo"]).expanduser().resolve()
    gold = Path(args.gold or defaults["gold"]).expanduser().resolve()
    containers = set(_parse_list(args.containers)) if args.containers else set(defaults["containers"])
    content_prefix = args.content_prefix or str(defaults["content_prefix"])
    skip_dirs = set(defaults["skip_dirs"])
    modes = _parse_list(args.modes)
    budgets = [int(x) for x in _parse_list(args.budgets)]
    query_ids = set(_parse_list(args.query_ids)) if args.query_ids else None

    if not repo.exists():
        raise SystemExit(f"repo not found: {repo}")
    if not gold.exists():
        raise SystemExit(f"gold not found: {gold}")

    safe = _safe_model_name(args.deployment)
    traces = Path(args.traces or Path(f"results/agent-trace-capability-curve-{safe}-{args.corpus}-traces.jsonl")).resolve()
    csv_path = Path(args.csv or DATA_DIR / f"agent-trace-capability-curve-{safe}-{args.corpus}.csv").resolve()
    summary = Path(args.summary or Path(f"results/agent-trace-capability-curve-{safe}-{args.corpus}-summary.json")).resolve()

    backend = load_backend_reasoning(
        endpoint=args.endpoint,
        deployment=args.deployment,
        scope=args.scope,
        api_version=args.api_version,
        max_completion_tokens=args.max_completion_tokens,
    )
    run_reasoning_driver(
        args.corpus,
        repo,
        gold,
        modes,
        budgets,
        containers,
        skip_dirs,
        content_prefix,
        backend,
        traces,
        csv_path,
        summary,
        reps=args.reps,
        query_ids=query_ids,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

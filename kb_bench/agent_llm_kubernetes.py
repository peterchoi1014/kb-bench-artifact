#!/usr/bin/env python3
"""Kubernetes corpus adapter for the frozen agent-trace harness.

This is a thin corpus/path wrapper around the audited agent-trace mechanics:
`agent_bench.py` stays byte-identical, the v2 prompt stays frozen, and the only
corpus-specific behavior here is indexing kubernetes with `vendor/` skipped and
the pre-declared directory shard containers {"pkg", "staging/src/k8s.io"}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import agent_bench as ab  # noqa: E402
from agent_bench import (  # noqa: E402
    BM25RouterPolicy,
    DEFAULT_READ_BUDGET,
    OraclePolicy,
    build_world,
    run_episode,
)
from agent_llm_v2 import (  # noqa: E402
    MANIFEST_STYLE,
    _aggregate_llm,
    _write_llm_csv,
    run_llm_episode_v2,
)
from agent_llm_v3 import (  # noqa: E402
    TRAPI_API_VERSION,
    TRAPI_DEPLOYMENT,
    TRAPI_ENDPOINT,
    TRAPI_SCOPE,
    load_backend_trapi,
)
from agent_llm import MAX_NEW_TOKENS  # noqa: E402
from codebase_bench import SKIP_DIRS, load_repo  # noqa: E402


K8S_REPO = str(HERE / ".cache/repos/kubernetes")
K8S_GOLD = str(HERE / "gold/codebase_queries_kubernetes.json")
K8S_CONTAINERS = "pkg,staging/src/k8s.io"
K8S_CONTENT_PREFIX = "kubernetes-content-shards"
K8S_MODES = "monolithic,sharded:directory"
K8S_BUDGETS = "10"
K8S_SKIP_DIRS = SKIP_DIRS | {"vendor"}


def _safe_model_name(name: str) -> str:
    return name.replace("/", "_").replace(":", "_")


def _parse_set(s: str) -> set[str]:
    return {x.strip() for x in s.split(",") if x.strip()}


def _parse_list(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def load_k8s_files(repo: Path, containers: set[str]) -> list:
    return load_repo(repo, containers, K8S_SKIP_DIRS)


def load_queries(gold_path: Path, files: list, query_ids: set[str] | None, limit: int | None):
    gold_obj, queries = ab._load_gold(gold_path)
    by_path = {cf.path: cf for cf in files}
    queries = [q for q in queries if any(p in by_path for p in q["relevant"])]
    if query_ids:
        queries = [q for q in queries if q["id"] in query_ids]
    if limit:
        queries = queries[:limit]
    return gold_obj, queries


def _aggregate_reference(cells: dict, modes: list[str], budgets: list[int], policy_names: list[str]) -> list[dict]:
    rows = []
    for mode in modes:
        for policy_name in policy_names:
            for budget in budgets:
                eps = cells.get((mode, policy_name), {}).get(budget, [])
                if not eps:
                    continue
                n = len(eps)
                succ = [e for e in eps if e.success]
                rows.append({
                    "mode": mode,
                    "policy": policy_name,
                    "budget": budget,
                    "n": n,
                    "n_success": len(succ),
                    "success_at_budget": round(len(succ) / n, 4),
                    "mean_reads_to_success": round(sum(e.reads for e in succ) / len(succ), 4) if succ else 0.0,
                    "mean_reads_consumed": round(sum(e.reads for e in eps) / n, 4),
                })
    return rows


def _write_reference_csv(csv_path: Path, rows: list[dict]) -> None:
    import csv

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "mode", "policy", "budget", "n", "n_success", "success_at_budget",
        "mean_reads_to_success", "mean_reads_consumed",
    ]
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: row[k] for k in fields})


def run_reference_driver(
    repo: Path,
    gold_path: Path,
    modes: list[str],
    budgets: list[int],
    containers: set[str],
    traces_path: Path,
    csv_path: Path,
    summary_path: Path,
    route_topk: int = ab.DEFAULT_ROUTE_TOPK,
    content_prefix: str = K8S_CONTENT_PREFIX,
    query_ids: set[str] | None = None,
    limit: int | None = None,
) -> dict:
    files = load_k8s_files(repo, containers)
    if not files:
        raise SystemExit(f"No source files found under {repo}")
    gold_obj, queries = load_queries(gold_path, files, query_ids, limit)
    policy_names = ["oracle", "bm25-router"]

    print(f"Repo: {gold_obj.get('repo', '?')} @ {gold_obj.get('commit', '?')[:12]}")
    print(f"Manifest style: {MANIFEST_STYLE}  Files indexed: {len(files)}  "
          f"Queries: {len(queries)}  Modes: {', '.join(modes)}  R={budgets}")
    print(f"Containers: {sorted(containers)}  Skip dirs include: vendor")

    results = []
    cells: dict = {}
    traces_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    with traces_path.open("w") as fh:
        n_eps = 0
        total = len(modes) * len(policy_names) * len(budgets) * len(queries)
        for mode in modes:
            world = build_world(mode, files, containers, DEFAULT_READ_BUDGET,
                                content_prefix=content_prefix, manifest_style=MANIFEST_STYLE)
            print(f"  world {mode}: shards={len(world.shard_docs)} router_pages={world.router_pages} "
                  f"flat_pages={world.flat_pages()}")
            for policy_name in policy_names:
                for budget in budgets:
                    mono = (mode == "monolithic")
                    if policy_name == "oracle":
                        policy = OraclePolicy(world, monolithic=mono)
                    elif policy_name == "bm25-router":
                        policy = BM25RouterPolicy(world, monolithic=mono, route_topk=route_topk)
                    else:
                        raise SystemExit(f"unknown policy {policy_name}")
                    for q in queries:
                        res = run_episode(world, policy, q["query"], set(q["relevant"]),
                                          budget, qid=q["id"])
                        results.append(res)
                        cells.setdefault((mode, policy_name), {}).setdefault(budget, []).append(res)
                        fh.write(json.dumps({
                            "model": "deterministic",
                            "revision": "agent_bench",
                            "manifest_style": MANIFEST_STYLE,
                            "mode": mode,
                            "policy": policy_name,
                            "budget": budget,
                            "qid": q["id"],
                            "query": q["query"],
                            "gold": sorted(q["relevant"]),
                            "success": res.success,
                            "reads": res.reads,
                            "answer": res.answer,
                            "n_steps": res.n_steps,
                            "trace": [[a, c, ra, n] for (a, c, ra, n) in res.trace],
                        }) + "\n")
                        n_eps += 1
                        print(f"  [{n_eps:>3}/{total}] {mode:<18} {policy_name:<11} "
                              f"R={budget:<3} {q['id']:<7} succ={int(res.success)} "
                              f"reads={res.reads:<3} ans={res.answer[:48] or '∅'} "
                              f"({time.time() - t0:.0f}s)", flush=True)

    digest = ab._digest(results)
    rows = _aggregate_reference(cells, modes, budgets, policy_names)
    _write_reference_csv(csv_path, rows)
    summary = {
        "kind": "reference",
        "repo": str(repo),
        "gold": str(gold_path),
        "manifest_style": MANIFEST_STYLE,
        "containers": sorted(containers),
        "skip_dirs": sorted(K8S_SKIP_DIRS),
        "route_topk": route_topk,
        "n_files": len(files),
        "n_queries": len(queries),
        "n_episodes": len(results),
        "digest": digest,
        "rows": rows,
        "traces": str(traces_path),
        "csv": str(csv_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"\nReference trace digest: {digest}")
    print(f"Traces frozen: {traces_path}")
    print(f"Summary: {summary_path}")
    return summary


def run_llm_driver_k8s(
    repo: Path,
    gold_path: Path,
    modes: list[str],
    budgets: list[int],
    containers: set[str],
    backend,
    traces_path: Path,
    csv_path: Path,
    summary_path: Path,
    content_prefix: str = K8S_CONTENT_PREFIX,
    query_ids: set[str] | None = None,
    limit: int | None = None,
) -> dict:
    files = load_k8s_files(repo, containers)
    if not files:
        raise SystemExit(f"No source files found under {repo}")
    gold_obj, queries = load_queries(gold_path, files, query_ids, limit)

    print(f"Repo: {gold_obj.get('repo', '?')} @ {gold_obj.get('commit', '?')[:12]}")
    print(f"Model: {backend.model_id} @ {backend.revision}  gen={backend.gen_config}")
    print(f"Manifest style: {MANIFEST_STYLE}  Files indexed: {len(files)}  "
          f"Queries: {len(queries)}  Modes: {', '.join(modes)}  R={budgets}")
    print(f"Containers: {sorted(containers)}  Skip dirs include: vendor\n", flush=True)

    results = []
    cells: dict = {}
    traces_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_eps = 0
    total = len(modes) * len(budgets) * len(queries)

    with traces_path.open("w") as fh:
        for mode in modes:
            world = build_world(mode, files, containers, DEFAULT_READ_BUDGET,
                                content_prefix=content_prefix, manifest_style=MANIFEST_STYLE)
            print(f"  world {mode}: shards={len(world.shard_docs)} router_pages={world.router_pages} "
                  f"flat_pages={world.flat_pages()}", flush=True)
            for budget in budgets:
                for q in queries:
                    ep = run_llm_episode_v2(world, backend.complete, q["query"], set(q["relevant"]),
                                            budget, qid=q["id"])
                    results.append(ep.result)
                    cells.setdefault((mode, budget), []).append(ep)
                    rec = {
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
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    n_eps += 1
                    print(f"  [{n_eps:>3}/{total}] {mode:<18} R={budget:<3} {q['id']:<7} "
                          f"succ={int(ep.result.success)} reads={ep.result.reads:<3} "
                          f"pf={ep.parse_failures} calls={ep.model_calls} "
                          f"ans={ep.result.answer[:48] or '∅'} ({time.time() - t0:.0f}s)",
                          flush=True)

    digest = ab._digest(results)
    rows = _aggregate_llm(cells, modes, budgets)
    _write_llm_csv(csv_path, rows)
    backend_stats = getattr(backend, "stats", {})
    summary = {
        "kind": "llm",
        "repo": str(repo),
        "gold": str(gold_path),
        "manifest_style": MANIFEST_STYLE,
        "containers": sorted(containers),
        "skip_dirs": sorted(K8S_SKIP_DIRS),
        "n_files": len(files),
        "n_queries": len(queries),
        "n_episodes": len(results),
        "model": backend.model_id,
        "revision": backend.revision,
        "gen_config": backend.gen_config,
        "backend_stats": backend_stats,
        "digest": digest,
        "rows": rows,
        "traces": str(traces_path),
        "csv": str(csv_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n")
    print(f"\nLLM trace digest: {digest}")
    print(f"Traces frozen: {traces_path}")
    print(f"Summary: {summary_path}")
    print(f"the internal endpoint stats: {backend_stats}")
    return summary


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        description="Kubernetes adapter for the frozen descriptive agent-trace harness.")
    ap.add_argument("--repo", default=K8S_REPO)
    ap.add_argument("--gold", default=K8S_GOLD)
    ap.add_argument("--modes", default=K8S_MODES)
    ap.add_argument("--budgets", default=K8S_BUDGETS)
    ap.add_argument("--containers", default=K8S_CONTAINERS)
    ap.add_argument("--content-prefix", default=K8S_CONTENT_PREFIX)
    ap.add_argument("--baseline", action="store_true", help="run Oracle + BM25-router only")
    ap.add_argument("--route-topk", type=int, default=ab.DEFAULT_ROUTE_TOPK)
    ap.add_argument("--deployment", default=TRAPI_DEPLOYMENT)
    ap.add_argument("--endpoint", default=TRAPI_ENDPOINT)
    ap.add_argument("--scope", default=TRAPI_SCOPE)
    ap.add_argument("--api-version", default=TRAPI_API_VERSION)
    ap.add_argument("--max-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--traces", default=None)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--summary", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--query-ids", default=None)
    args = ap.parse_args(argv)

    repo = Path(args.repo).expanduser().resolve()
    gold = Path(args.gold).expanduser().resolve()
    modes = _parse_list(args.modes)
    budgets = [int(x) for x in _parse_list(args.budgets)]
    containers = _parse_set(args.containers)
    query_ids = _parse_set(args.query_ids) if args.query_ids else None

    if not repo.exists():
        raise SystemExit(f"repo not found: {repo}")
    if not gold.exists():
        raise SystemExit(f"gold not found: {gold}")

    if args.baseline:
        traces = Path(args.traces or Path("results/agent-trace-kubernetes-baseline-traces.jsonl")).resolve()
        csv = Path(args.csv or Path("kb_bench/data/agent-trace-kubernetes-baseline.csv")).resolve()
        summary = Path(args.summary or Path("results/agent-trace-kubernetes-baseline-summary.json")).resolve()
        run_reference_driver(repo, gold, modes, budgets, containers, traces, csv, summary,
                             route_topk=args.route_topk, content_prefix=args.content_prefix,
                             query_ids=query_ids, limit=args.limit)
        return 0

    model_name = _safe_model_name(args.deployment)
    traces = Path(args.traces or Path(f"results/agent-trace-kubernetes-{model_name}-traces.jsonl")).resolve()
    csv = Path(args.csv or Path(f"kb_bench/data/agent-trace-kubernetes-{model_name}.csv")).resolve()
    summary = Path(args.summary or Path(f"results/agent-trace-kubernetes-{model_name}-summary.json")).resolve()
    backend = load_backend_trapi(endpoint=args.endpoint, deployment=args.deployment,
                                 scope=args.scope, api_version=args.api_version,
                                 max_tokens=args.max_tokens)
    run_llm_driver_k8s(repo, gold, modes, budgets, containers, backend,
                       traces, csv, summary, content_prefix=args.content_prefix,
                       query_ids=query_ids, limit=args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

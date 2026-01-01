#!/usr/bin/env python3
"""agent_llm_regime.py — CORPUS-AGNOSTIC adapter for the frozen agent-trace harness.

Purpose: widen the read-budget REGIME dataset (see kb_bench/regime_predictor.py) to new
public corpora WITHOUT touching the audited core. This is a thin corpus/path wrapper around
the byte-identical mechanics: `agent_bench.py` stays unchanged, the v2 descriptive prompt stays
frozen (`agent_llm_v2.MANIFEST_STYLE`), and the only per-corpus behavior is which repo, gold,
directory containers, and skip-dirs to use — all supplied on the CLI.

It runs the SAME two regime modes react/django/k8s/qiskit/union used:
    monolithic  vs  sharded:directory
under the SAME the internal endpoint frontier model (`gpt-4.1_2025-04-14`, temperature 0) and read-budget model,
and writes a frozen trace jsonl + per-cell CSV + summary json. The measured monolithic and
directory success at a budget are the `mono` / `dir` values of a new regime cell.

This module adds NO new evaluation logic: it re-exports the k8s adapter's proven driver bodies
generically. `agent_bench.py`, `codebase_bench.py`, `bench.py`, `stats.py` are UNCHANGED.

Usage:
  python kb_bench/agent_llm_regime.py --self-test                       # offline known-answer; PASS
  python kb_bench/agent_llm_regime.py \
      --repo kb_bench/.cache/repos/github-docs --gold kb_bench/gold/codebase_queries_githubdocs.json \
      --containers content --skip-dirs .agents,.devcontainer,.github,assets,config,contributing,data,patches,src \
      --modes monolithic,sharded:directory --budgets 10 --tag githubdocs
  python kb_bench/agent_llm_regime.py ... --baseline                    # Oracle + BM25-router only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import agent_bench as ab  # noqa: E402  (UNCHANGED core)
from agent_bench import (  # noqa: E402
    BM25RouterPolicy,
    DEFAULT_READ_BUDGET,
    OraclePolicy,
    build_world,
    run_episode,
)
from agent_llm_v2 import (  # noqa: E402  (FROZEN v2 prompt + aggregation)
    MANIFEST_STYLE,
    _aggregate_llm,
    _write_llm_csv,
    run_llm_episode_v2,
)
from agent_llm_v3 import (  # noqa: E402  (the internal endpoint backend)
    TRAPI_API_VERSION,
    TRAPI_DEPLOYMENT,
    TRAPI_ENDPOINT,
    TRAPI_SCOPE,
    load_backend_trapi,
)
from agent_llm import MAX_NEW_TOKENS  # noqa: E402
from codebase_bench import SKIP_DIRS, load_repo  # noqa: E402


def _safe_model_name(name: str) -> str:
    return name.replace("/", "_").replace(":", "_")


def _parse_set(s: str) -> set[str]:
    return {x.strip() for x in s.split(",") if x.strip()}


def _parse_list(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def load_files(repo: Path, containers: set[str], skip_dirs: set[str]) -> list:
    return load_repo(repo, containers, skip_dirs)


def load_queries(gold_path: Path, files: list, query_ids: set[str] | None, limit: int | None):
    """Load frozen gold and keep only queries whose gold file exists in the loaded corpus.

    This is the SAME filter the k8s adapter uses; for externally-authored (CodeSearchNet) gold it
    also absorbs any path drift between the pinned parquet and the cloned tree by dropping queries
    whose gold path is not present (N shrinks; the kept set is always gold-in-corpus)."""
    gold_obj, queries = ab._load_gold(gold_path)
    by_path = {cf.path: cf for cf in files}
    queries = [q for q in queries if any(p in by_path for p in q["relevant"])]
    if query_ids:
        queries = [q for q in queries if q["id"] in query_ids]
    if limit:
        queries = queries[:limit]
    return gold_obj, queries


def run_llm_driver(
    repo: Path,
    gold_path: Path,
    modes: list[str],
    budgets: list[int],
    containers: set[str],
    skip_dirs: set[str],
    backend,
    traces_path: Path,
    csv_path: Path,
    summary_path: Path,
    content_prefix: str,
    query_ids: set[str] | None = None,
    limit: int | None = None,
) -> dict:
    files = load_files(repo, containers, skip_dirs)
    if not files:
        raise SystemExit(f"No source files found under {repo}")
    gold_obj, queries = load_queries(gold_path, files, query_ids, limit)
    if not queries:
        raise SystemExit(f"No gold queries survive the gold-in-corpus filter for {repo}")

    print(f"Repo: {gold_obj.get('repo', '?')} @ {str(gold_obj.get('commit', '?'))[:12]}")
    print(f"Model: {backend.model_id} @ {backend.revision}  gen={backend.gen_config}")
    print(f"Manifest style: {MANIFEST_STYLE}  Files indexed: {len(files)}  "
          f"Queries: {len(queries)}  Modes: {', '.join(modes)}  R={budgets}")
    print(f"Containers: {sorted(containers)}  Skip dirs: {sorted(skip_dirs)}\n", flush=True)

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
                    print(f"  [{n_eps:>3}/{total}] {mode:<18} R={budget:<3} {q['id']:<10} "
                          f"succ={int(ep.result.success)} reads={ep.result.reads:<3} "
                          f"pf={ep.parse_failures} calls={ep.model_calls} "
                          f"ans={ep.result.answer[:40] or '.'} ({time.time() - t0:.0f}s)",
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
        "skip_dirs": sorted(skip_dirs),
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
    for r in rows:
        print(f"  CELL  mode={r['mode']:<18} R={r['budget']:<3} "
              f"success@budget={r['success_at_budget']:.4f}  n={r['n']}")
    return summary


def run_baseline_driver(
    repo: Path,
    gold_path: Path,
    modes: list[str],
    budgets: list[int],
    containers: set[str],
    skip_dirs: set[str],
    traces_path: Path,
    csv_path: Path,
    summary_path: Path,
    content_prefix: str,
    route_topk: int = ab.DEFAULT_ROUTE_TOPK,
    query_ids: set[str] | None = None,
    limit: int | None = None,
) -> dict:
    """Deterministic Oracle + BM25-router reference (no the internal endpoint). Sanity + a-priori manifest stats."""
    files = load_files(repo, containers, skip_dirs)
    if not files:
        raise SystemExit(f"No source files found under {repo}")
    gold_obj, queries = load_queries(gold_path, files, query_ids, limit)
    policy_names = ["oracle", "bm25-router"]
    print(f"Repo: {gold_obj.get('repo', '?')}  Files: {len(files)}  Queries: {len(queries)}")
    results = []
    cells: dict = {}
    traces_path.parent.mkdir(parents=True, exist_ok=True)
    with traces_path.open("w") as fh:
        for mode in modes:
            world = build_world(mode, files, containers, DEFAULT_READ_BUDGET,
                                content_prefix=content_prefix, manifest_style=MANIFEST_STYLE)
            print(f"  world {mode}: shards={len(world.shard_docs)} router_pages={world.router_pages} "
                  f"flat_pages={world.flat_pages()}", flush=True)
            for policy_name in policy_names:
                for budget in budgets:
                    mono = (mode == "monolithic")
                    if policy_name == "oracle":
                        policy = OraclePolicy(world, monolithic=mono)
                    else:
                        policy = BM25RouterPolicy(world, monolithic=mono, route_topk=route_topk)
                    for q in queries:
                        res = run_episode(world, policy, q["query"], set(q["relevant"]),
                                          budget, qid=q["id"])
                        results.append(res)
                        cells.setdefault((mode, policy_name), {}).setdefault(budget, []).append(res)
                        fh.write(json.dumps({
                            "model": "deterministic", "revision": "agent_bench",
                            "manifest_style": MANIFEST_STYLE, "mode": mode, "policy": policy_name,
                            "budget": budget, "qid": q["id"], "query": q["query"],
                            "gold": sorted(q["relevant"]), "success": res.success,
                            "reads": res.reads, "answer": res.answer, "n_steps": res.n_steps,
                        }) + "\n")
    digest = ab._digest(results)
    summary = {"kind": "baseline", "repo": str(repo), "gold": str(gold_path),
               "n_files": len(files), "n_queries": len(queries), "n_episodes": len(results),
               "digest": digest, "traces": str(traces_path)}
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"\nReference trace digest: {digest}\nTraces: {traces_path}")
    return summary


def _self_test() -> int:
    """Offline known-answer: build a tiny synthetic corpus, and confirm a deterministic
    OraclePolicy episode routes to and answers the gold file within budget (no the internal endpoint)."""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "pkg" / "auth").mkdir(parents=True)
        (root / "pkg" / "net").mkdir(parents=True)
        (root / "pkg" / "auth" / "login.py").write_text(
            '"""Handle user login and token issue."""\n\ndef login(u, p):\n    return True\n')
        (root / "pkg" / "net" / "http.py").write_text(
            '"""HTTP client helpers."""\n\ndef get(url):\n    return 200\n')
        files = load_files(root, {"pkg"}, SKIP_DIRS)
        assert len(files) == 2, f"expected 2 files, got {len(files)}"
        gold = "pkg/auth/login.py"
        assert any(cf.path == gold for cf in files), "gold not indexed"
        world = build_world("sharded:directory", files, {"pkg"}, DEFAULT_READ_BUDGET,
                            content_prefix="regime-selftest", manifest_style=MANIFEST_STYLE)
        policy = OraclePolicy(world, monolithic=False)
        res = run_episode(world, policy, "where is user login handled", {gold}, 10, qid="st1")
        assert res.success, "oracle must succeed on the gold shard within budget"
        assert res.answer == gold, f"oracle answered {res.answer!r}, expected {gold!r}"
        # monolithic oracle must also find it (single flat listing)
        wmono = build_world("monolithic", files, {"pkg"}, DEFAULT_READ_BUDGET,
                            content_prefix="regime-selftest", manifest_style=MANIFEST_STYLE)
        res2 = run_episode(wmono, OraclePolicy(wmono, monolithic=True),
                           "where is user login handled", {gold}, 10, qid="st2")
        assert res2.success and res2.answer == gold, "monolithic oracle must also succeed"
    print("agent_llm_regime self-test: PASS")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Corpus-agnostic adapter for the regime agent-trace harness.")
    ap.add_argument("--self-test", action="store_true", help="offline known-answer checks; PASS")
    ap.add_argument("--repo")
    ap.add_argument("--gold")
    ap.add_argument("--tag", default="regime", help="short corpus tag for output filenames")
    ap.add_argument("--modes", default="monolithic,sharded:directory")
    ap.add_argument("--budgets", default="10")
    ap.add_argument("--containers", default="")
    ap.add_argument("--skip-dirs", default="", help="extra dirs to skip (comma-separated)")
    ap.add_argument("--content-prefix", default="regime-content-shards")
    ap.add_argument("--baseline", action="store_true", help="run Oracle + BM25-router only (no the internal endpoint)")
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

    if args.self_test:
        return _self_test()
    if not args.repo or not args.gold:
        raise SystemExit("--repo and --gold are required (or use --self-test)")

    repo = Path(args.repo).expanduser().resolve()
    gold = Path(args.gold).expanduser().resolve()
    modes = _parse_list(args.modes)
    budgets = [int(x) for x in _parse_list(args.budgets)]
    containers = _parse_set(args.containers)
    skip_dirs = SKIP_DIRS | _parse_set(args.skip_dirs)
    query_ids = _parse_set(args.query_ids) if args.query_ids else None
    tag = args.tag

    if not repo.exists():
        raise SystemExit(f"repo not found: {repo}")
    if not gold.exists():
        raise SystemExit(f"gold not found: {gold}")

    if args.baseline:
        traces = Path(args.traces or f"results/agent-trace-{tag}-baseline-traces.jsonl").resolve()
        csv = Path(args.csv or f"kb_bench/data/agent-trace-{tag}-baseline.csv").resolve()
        summary = Path(args.summary or f"results/agent-trace-{tag}-baseline-summary.json").resolve()
        run_baseline_driver(repo, gold, modes, budgets, containers, skip_dirs, traces, csv, summary,
                            content_prefix=args.content_prefix, route_topk=args.route_topk,
                            query_ids=query_ids, limit=args.limit)
        return 0

    model_name = _safe_model_name(args.deployment)
    traces = Path(args.traces or f"results/agent-trace-{tag}-{model_name}-traces.jsonl").resolve()
    csv = Path(args.csv or f"kb_bench/data/agent-trace-{tag}-{model_name}.csv").resolve()
    summary = Path(args.summary or f"results/agent-trace-{tag}-{model_name}-summary.json").resolve()
    backend = load_backend_trapi(endpoint=args.endpoint, deployment=args.deployment,
                                 scope=args.scope, api_version=args.api_version,
                                 max_tokens=args.max_tokens)
    run_llm_driver(repo, gold, modes, budgets, containers, skip_dirs, backend,
                   traces, csv, summary, content_prefix=args.content_prefix,
                   query_ids=query_ids, limit=args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

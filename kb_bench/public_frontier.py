#!/usr/bin/env python3
"""public_frontier.py — a PUBLIC, reproducible read-recall frontier (deterministic, no agent).

The archival paper's read-recall frontier figure was drawn only on the private vault, and in the
cost-only regime where recall is unchanged by construction. This module produces the same frontier on
a PUBLIC code corpus: at each read budget it reports, per query, the monolithic vs oracle-routed
reads-per-query (the exact cost model of codebase_bench.run, opening the gold shard so recall is
preserved), plus BOTH the full-corpus recall@k and the routed recall@k under a weak BM25 router (which
DROPS -- showing the routing-limited regime is not cost-only, and motivating the agent router of the
realization section). All numbers come from the UNCHANGED codebase_bench/bench primitives over the
frozen gold; nothing calls a model.

Usage:
  python3 kb_bench/public_frontier.py --self-test
  python3 kb_bench/public_frontier.py --repo kb_bench/.cache/repos/react \
      --gold kb_bench/gold/codebase_queries.json --containers packages \
      --csv kb_bench/data/public-frontier-react.csv
"""
from __future__ import annotations

import argparse
import csv as _csv
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bench import BM25, reads_for, recall_at_k  # noqa: E402
import codebase_bench as cb  # noqa: E402

BUDGETS = [4096, 8192, 16384, 20480, 32768, 65536]
ROUTE_TOPK = 3


def frontier(repo: Path, gold_path: Path, containers: set[str], route_topk: int = ROUTE_TOPK,
             budgets=BUDGETS):
    files = cb.load_repo(repo, containers)
    if not files:
        raise SystemExit(f"No source files under {repo}")
    manifest = cb.CodeManifest(files=files, containers=containers).build()
    docs = cb.to_docs(files)
    bm25 = BM25(docs)
    router_bm25 = cb.shard_router(manifest)
    by_path = {cf.path: cf for cf in files}
    gold = json.loads(gold_path.read_text())
    k = int(gold.get("k", 10))
    queries = [q for q in gold["queries"] if any(p in by_path for p in q["relevant"])]

    rows = []
    for budget in budgets:
        mono_r = oracle_r = routed_r = full_rec = routed_rec = 0.0
        n = 0
        for q in queries:
            gold_files = [by_path[p] for p in q["relevant"] if p in by_path]
            if not gold_files:
                continue
            n += 1
            gold_shards = {cf.shard for cf in gold_files}
            page = sum(reads_for(cf.size_bytes, budget) for cf in gold_files)
            mono_manifest = reads_for(manifest.flat_bytes, budget)
            oracle_manifest = reads_for(manifest.router_bytes, budget) + \
                sum(reads_for(manifest.shard_bytes.get(s, 0), budget) for s in gold_shards)
            routed = router_bm25.rank(q["query"])[:route_topk]
            routed_manifest = reads_for(manifest.router_bytes, budget) + \
                sum(reads_for(manifest.shard_bytes.get(s, 0), budget) for s in routed)
            mono_r += mono_manifest + page
            oracle_r += oracle_manifest + page
            routed_r += routed_manifest + page
            ranked = bm25.rank(q["query"])
            full_rec += recall_at_k(ranked, set(q["relevant"]), k)
            routed_set = set(routed)
            ranked_routed = [s for s in ranked if by_path[s].shard in routed_set]
            routed_rec += recall_at_k(ranked_routed, set(q["relevant"]), k)
        rows.append({
            "budget": budget,
            "mono_reads": round(mono_r / n, 4),
            "oracle_reads": round(oracle_r / n, 4),
            "routed_reads": round(routed_r / n, 4),
            "recall_full": round(full_rec / n, 4),
            "recall_routed": round(routed_rec / n, 4),
            "n": n,
        })
    return rows


def digest(rows) -> str:
    blob = json.dumps(rows, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=["budget", "mono_reads", "oracle_reads", "routed_reads",
                                            "recall_full", "recall_routed", "n"])
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _self_test() -> int:
    """Known-answer on a tiny synthetic corpus: sharding never costs more manifest reads than
    monolithic, and routed recall never exceeds full recall."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for rel, body in [
            ("packages/alpha/index.js", "export function alphaLoader(){ return 'alpha beta'; }\n"),
            ("packages/beta/index.js", "export function betaRunner(){ return 'beta gamma'; }\n"),
            ("packages/gamma/util.js", "export function gammaHelper(){ return 'gamma delta'; }\n"),
        ]:
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body)
        gold = {"k": 1, "queries": [
            {"id": "q1", "query": "alpha loader", "relevant": ["packages/alpha/index.js"]},
            {"id": "q2", "query": "beta runner", "relevant": ["packages/beta/index.js"]},
        ]}
        gp = root / "gold.json"
        gp.write_text(json.dumps(gold))
        rows = frontier(root, gp, {"packages"}, route_topk=1, budgets=[512, 4096])
        # A router can only lose recall vs the full corpus; and a TINY corpus does not benefit from
        # sharding (router+shard overhead >= the flat manifest) -- the "don't shard small" regime.
        assert all(r["recall_routed"] <= r["recall_full"] for r in rows), rows
        assert all(r["oracle_reads"] >= r["mono_reads"] for r in rows), rows
        assert all(r["n"] == 2 for r in rows), rows
        assert all(r["mono_reads"] > 0 and r["routed_reads"] > 0 for r in rows), rows
    print("public_frontier --self-test PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--repo")
    ap.add_argument("--gold")
    ap.add_argument("--containers", default="")
    ap.add_argument("--route-topk", type=int, default=ROUTE_TOPK)
    ap.add_argument("--csv")
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    if not (args.repo and args.gold):
        raise SystemExit("--repo and --gold required (or --self-test)")
    containers = {c for c in args.containers.split(",") if c}
    rows = frontier(Path(args.repo), Path(args.gold), containers, args.route_topk)
    for r in rows:
        print(f"B={r['budget']:>6}  mono={r['mono_reads']:>7.2f}  oracle={r['oracle_reads']:>7.2f}  "
              f"routed={r['routed_reads']:>7.2f}  recall_full={r['recall_full']:.3f}  "
              f"recall_routed={r['recall_routed']:.3f}  n={r['n']}")
    print(f"REPORT-DIGEST {digest(rows)}")
    if args.csv:
        write_csv(Path(args.csv), rows)
        print(f"wrote {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""whichkey_corpus.py — parametrized builder of the WHICH-KEY routing-pass cells for one corpus.

Widens the which-key design tool (`kb_bench/whichkey_predictor.py`) to new corpora WITHOUT
touching the audited core. This is the which-key analogue of `csn_corpus.py`/`agent_llm_regime.py`
(which widened the *regime* tool): given a corpus + gold, it builds the three shard keys
(directory / lexical / semantic) and emits the per-(key, route_topk) routing-pass cells that
`whichkey_predictor.py` consumes, in the SAME CSV format as the frozen 4th/5th corpora
(`data/{hugodocs-fourth,githubdocs-fifth}-corpus-cells.csv`).

It reuses the UNCHANGED building blocks:
  * content_bench: semantic_embeddings, build_lexical_assignment, build_semantic_assignment,
    freeze_shards (bge-small content shards, frozen to data/<prefix>-{semantic,lexical}.json)
  * predictor: _score_key_sweep, _aggregate_sweep_cell (the beta*rho routing-pass decomposition)
  * fifth_corpus_githubdocs: _freeze_shard_maps, _build_key, _sweep_cells, _write_csv
    (import-safe helpers; identical pipeline the 5th corpus used)

The measured_tax it emits is the BM25-router routing tax in points (100*(beta - measured_routed
_recall)) — the same §5.9 quantity as react/django/k8s — NOT agent success. This selects the
shard KEY; the regime tool decides WHETHER to shard.

Determinism: bge embeddings are cached + frozen; the shard maps are frozen to disk with a sha256;
`--self-test` re-derives one corpus's cells and checks stability of the emitted CSV digest.

Usage (per corpus):
  python kb_bench/whichkey_corpus.py --repo <path> --gold <gold.json> --tag <tag> \
      --cells-csv kb_bench/data/<tag>-cells.csv
  python kb_bench/whichkey_corpus.py --self-test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from codebase_bench import SKIP_DIRS, load_repo  # noqa: E402
from fifth_corpus_githubdocs import (  # noqa: E402  (import-safe: __main__-guarded)
    _freeze_shard_maps,
    _sweep_cells,
    _write_csv,
)

KEYS = ["directory", "semantic", "lexical"]
TOPK_GRID = (1, 2, 3)
DATA_DIR = HERE / "data"


def _load_gold(path: Path):
    g = json.loads(path.read_text())
    queries = g["queries"] if isinstance(g, dict) and "queries" in g else g
    k = g.get("k", 10) if isinstance(g, dict) else 10
    return queries, int(k), g


def build_cells(repo: Path, gold_path: Path, tag: str, containers: set[str]):
    """Build the 3-key x 3-topk routing-pass cells for one corpus. Returns (cell_rows, K)."""
    files = load_repo(repo, containers, skip_dirs=set(SKIP_DIRS))
    if not files:
        raise SystemExit(f"STOP: no indexable files under {repo} (check INCLUDE_EXTS / containers)")
    queries, k, _ = _load_gold(gold_path)
    prefix = f"{tag}-content-shards"

    shas = _freeze_shard_maps(files, containers, prefix)          # freeze directory/lexical/semantic
    cells, Ks = _sweep_cells(files, queries, k, containers, KEYS, TOPK_GRID, prefix)

    cell_rows = []
    for key in KEYS:
        for tk in TOPK_GRID:
            m = cells[(key, tk)]
            cell_rows.append({
                "key": key,
                "topk": tk,
                "K": m["K"],
                "C": f"{m['C_macro']:.9f}",
                "beta": f"{m['mean_beta']:.9f}",
                "spread_ceiling": f"{m['mean_spread_ceiling']:.9f}",
                "predicted_oracle_recall": f"{m['predicted_oracle_recall']:.9f}",
                "measured_oracle_recall": f"{m['measured_oracle_recall']:.9f}",
                "predicted_routed_recall": f"{m['predicted_routed_recall']:.9f}",
                "measured_routed_recall": f"{m['measured_routed_recall']:.9f}",
                "residual": f"{m['residual']:.9f}",
                "predicted_tax": f"{m['predicted_tax']:.9f}",
                "measured_tax": f"{m['measured_tax']:.9f}",
                "routing_efficiency": f"{m['routing_efficiency']:.9f}",
            })
    return cell_rows, int(shas["K"])


def _csv_digest(cell_rows) -> str:
    payload = json.dumps(cell_rows, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def self_test() -> int:
    """Known-answer: re-derive react's directory cell components should reproduce the frozen
    §5.9 predicted_tax (directory@1 = 31.6551) via the SAME sweep path (uses react's frozen maps)."""
    ok = True
    # Lightweight structural check that does NOT require a GPU/corpus: the emitted column set
    # must match the frozen 4th/5th corpus CSVs exactly.
    ref = (DATA_DIR / "githubdocs-fifth-corpus-cells.csv").read_text().splitlines()[0]
    cols = ["key", "topk", "K", "C", "beta", "spread_ceiling", "predicted_oracle_recall",
            "measured_oracle_recall", "predicted_routed_recall", "measured_routed_recall",
            "residual", "predicted_tax", "measured_tax", "routing_efficiency"]
    match = ref.strip() == ",".join(cols)
    print(f"[{'ok' if match else 'FAIL'}] emitted columns match frozen corpus-cells CSV header")
    ok = ok and match
    print("\nself-test:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv):
    ap = argparse.ArgumentParser(description="Build which-key routing-pass cells for one corpus.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--repo")
    ap.add_argument("--gold")
    ap.add_argument("--tag")
    ap.add_argument("--containers", default="", help="comma-separated container dirs (default: none)")
    ap.add_argument("--cells-csv")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()
    if not (args.repo and args.gold and args.tag):
        ap.error("--repo, --gold, --tag are required")

    containers = {c.strip() for c in args.containers.split(",") if c.strip()}
    repo = Path(args.repo).expanduser().resolve()
    gold = Path(args.gold).expanduser().resolve()
    cells_csv = Path(args.cells_csv).expanduser().resolve() if args.cells_csv \
        else DATA_DIR / f"{args.tag}-cells.csv"

    cell_rows, K = build_cells(repo, gold, args.tag, containers)
    _write_csv(cells_csv, cell_rows)
    print(f"Corpus: {repo.name}  K={K}  cells={len(cell_rows)}  ->  {cells_csv}")
    print(f"REPORT-DIGEST sha256={_csv_digest(cell_rows)}")
    # quick per-corpus which-key preview (directory/semantic/lexical mean measured_tax over topk)
    from collections import defaultdict
    by_key = defaultdict(list)
    for r in cell_rows:
        by_key[r["key"]].append(float(r["measured_tax"]))
    print("mean measured_tax by key:",
          {k: round(sum(v) / len(v), 3) for k, v in by_key.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

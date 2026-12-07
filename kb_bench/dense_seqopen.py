#!/usr/bin/env python3
"""Compute sequential-open read costs for frozen dense and agent traces.

Sequential-open opens the dense ranking one file at a time, stops at the
first relevant file, and consumes the entire budget when no relevant file is
within that budget.  Document embeddings are loaded from dense_strong's cache.

Run:
    ~/.venvs/kb-bench/bin/python kb_bench/dense_seqopen.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final

ROOT: Final = Path(__file__).resolve().parent
RESULTS: Final = ROOT.parent / "results"
sys.path.insert(0, str(ROOT))

BUDGETS: Final = (2, 3, 5, 10)
CORPORA: Final = {
    "react": {
        "repo": ROOT / ".cache" / "repos" / "react",
        "gold": ROOT / "gold" / "codebase_queries.json",
        "containers": {"packages"},
        "small": RESULTS / "dense-rag-react-rankings.json",
        "tight": RESULTS / "agent-trace-sharded-tight-react-traces.jsonl",
        "wide": RESULTS / "agent-trace-llm-v3-traces.jsonl",
    },
    "django": {
        "repo": ROOT / ".cache" / "repos" / "django",
        "gold": ROOT / "gold" / "codebase_queries_django.json",
        "containers": {"django"},
        "small": RESULTS / "dense-rag-django-rankings.json",
        "tight": RESULTS / "agent-trace-sharded-tight-django-traces.jsonl",
        "wide": RESULTS / "agent-trace-llm-v4-django-traces.jsonl",
    },
}


@dataclass(frozen=True, slots=True)
class Cell:
    corpus: str
    budget: int
    sharded: float
    small: float
    large: float

    @property
    def edge(self) -> float:
        return min(self.small, self.large) / self.sharded


def _first_gold_rank(ranking: list[str], gold: set[str]) -> int:
    for position, path in enumerate(ranking, start=1):
        if path in gold:
            return position
    raise SystemExit("a gold path is missing from the ranking; STOP")


def _mean_seqopen(ranks: dict[str, int], budget: int) -> float:
    return sum(min(rank, budget) for rank in ranks.values()) / len(ranks)


def _gold_by_id(path: Path) -> dict[str, set[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {query["id"]: set(query["relevant"]) for query in data["queries"]}


def _small_ranks(path: Path, gold_by_id: dict[str, set[str]]) -> dict[str, int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, int] = {}
    for qid, gold in gold_by_id.items():
        entry = data["rankings"][qid]
        ranking = entry if isinstance(entry, list) else [item["path"] for item in entry["top"]]
        out[qid] = _first_gold_rank(ranking, gold) if gold & set(ranking) else 11
    return out


def _large_ranks(corpus: str, gold_by_id: dict[str, set[str]]) -> dict[str, int]:
    from bench import DenseRetriever
    from dense_rag_agent import load_queries
    from dense_strong import EMB_CACHE, STRONG_MODEL, _dense_docs_pathsummary

    cfg = CORPORA[corpus]
    files, _, _, queries = load_queries(cfg["repo"], cfg["gold"], cfg["containers"])
    dense = DenseRetriever(_dense_docs_pathsummary(files), model_name=STRONG_MODEL, cache_dir=EMB_CACHE)
    if dense.slugs != [file.path for file in files]:
        raise SystemExit("dense embedding row order != corpus file order; STOP")
    ranks: dict[str, int] = {}
    for query in queries:
        scores = dense.emb @ dense.embed_query(query["query"])
        order = sorted(range(len(dense.slugs)), key=lambda index: (-float(scores[index]), dense.slugs[index]))
        ranks[query["id"]] = _first_gold_rank([dense.slugs[index] for index in order], gold_by_id[query["id"]])
    if set(ranks) != set(gold_by_id):
        raise SystemExit("gold-in-corpus query set differs from frozen rankings; STOP")
    return ranks


def _sharded_means(corpus: str) -> dict[int, float]:
    cfg = CORPORA[corpus]
    paths = {2: cfg["tight"], 3: cfg["tight"], 5: cfg["wide"], 10: cfg["wide"]}
    means: dict[int, float] = {}
    for budget, path in paths.items():
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        reads = [row["reads"] for row in rows if row.get("mode") == "sharded:directory" and row.get("budget") == budget]
        if not reads:
            raise SystemExit(f"{path}: no sharded:directory rows at B={budget}; STOP")
        means[budget] = sum(reads) / len(reads)
    return means


def cells() -> list[Cell]:
    out: list[Cell] = []
    for corpus, cfg in CORPORA.items():
        gold = _gold_by_id(cfg["gold"])
        small = _small_ranks(cfg["small"], gold)
        large = _large_ranks(corpus, gold)
        sharded = _sharded_means(corpus)
        out.extend(Cell(corpus, budget, sharded[budget], _mean_seqopen(small, budget), _mean_seqopen(large, budget)) for budget in BUDGETS)
    return out


def _rank_rows(corpus: str) -> list[tuple[str, int]]:
    cfg = CORPORA[corpus]
    return sorted(_large_ranks(corpus, _gold_by_id(cfg["gold"])).items())


def _self_test() -> int:
    """Check sequential-open costs on invented rankings without corpus or model inputs."""
    distractors = ["a.py", "b.py", "c.py", "d.py", "e.py"]
    gold = {
        "first": {"ok.py"},
        "multiple": {"earlier.py", "later.py"},
        "late": {"ok.py"},
        "missing": {"absent.py"},
    }
    fixture = {
        "first": ["ok.py", "a.py"],
        "multiple": {"top": [{"path": p} for p in ["a.py", "b.py", "earlier.py", "later.py"]]},
        "late": [*distractors, "ok.py"],
        "missing": ["a.py"],
    }
    with TemporaryDirectory() as directory:
        path = Path(directory) / "rankings.json"
        _ = path.write_text(json.dumps({"rankings": fixture}), encoding="utf-8")
        ranks = _small_ranks(path, gold)

    # First hit at 1, 3 (of two gold files), and 6; the miss spends the full budget.
    for budget, expected in ((2, 1.75), (3, 2.5), (5, 3.5), (10, 5.0)):
        actual = _mean_seqopen(ranks, budget)
        if actual != expected:
            raise SystemExit(f"sequential-open fixture B={budget}: expected {expected}, got {actual}")
    for small, large, expected in ((3.0, 7.0, 1.5), (4.0, 1.0, 0.5)):
        cell = Cell("fixture", 10, 2.0, small, large)
        if cell.edge != expected:
            raise SystemExit(f"sequential-open fixture edge: expected {expected}, got {cell.edge}")
    print("[ok] synthetic sequential-open policy and cost checks pass")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show-ranks", action="store_true")
    parser.add_argument("--self-test", action="store_true", help="check the cost policy on offline synthetic rankings")
    args = parser.parse_args()
    if args.self_test:
        return _self_test()
    rows = cells()
    expected = {
        ("react", 5): (2.3214, 4.1429),
        ("react", 10): (2.3571, 7.1429),
        ("django", 5): (2.1667, 3.4167),
        ("django", 10): (2.2500, 5.5833),
    }
    for cell in rows:
        target = expected.get((cell.corpus, cell.budget))
        if target is not None and not (math.isclose(cell.sharded, target[0], abs_tol=0.0001) and math.isclose(cell.small, target[1], abs_tol=0.0001)):
            raise SystemExit(f"cross-check failed for {cell.corpus} B={cell.budget}; STOP")
    if args.show_ranks:
        for corpus in CORPORA:
            print(f"{corpus} bge-large(path+summary) first-gold ranks")
            for qid, rank in _rank_rows(corpus):
                print(f"{qid}\t{rank}")
    print("| corpus | B | sharded mean reads | bge-small seq-open mean reads | bge-large(p+s) seq-open mean reads | agent read-edge |")
    print("|---|---:|---:|---:|---:|---:|")
    for cell in rows:
        print(f"| {cell.corpus} | {cell.budget} | {cell.sharded:.4f} | {cell.small:.4f} | {cell.large:.4f} | {cell.edge:.4f}x |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

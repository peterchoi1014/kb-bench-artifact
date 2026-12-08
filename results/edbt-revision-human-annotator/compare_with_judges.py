#!/usr/bin/env python3
"""Compare the human annotator's multi-target worksheets with the author gold and both model judges."""
from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from kb_bench.human_eval.agreement import Comparison, against_author, compare, load_labels
from kb_bench.human_eval.study import CORPORA, load_gold

HERE: Final = Path(__file__).resolve().parent
JUDGES: Final = {
    "judge_1": ROOT / "results/edbt-revision-model-judge/submissions",
    "judge_2": ROOT / "results/edbt-revision-model-judge/judge-2/submissions",
}
OTHERS: Final = ("author", "judge_1", "judge_2")


def counts(part: Comparison) -> dict[str, float | int]:
    return {"n_queries": part["n_queries"], "exact_matches": part["exact_matches"],
            "mean_jaccard": part["mean_jaccard"], "left_path_count": part["left_path_count"],
            "right_path_count": part["right_path_count"], "intersection_count": part["intersection_count"]}


def pooled(parts: Sequence[Comparison]) -> dict[str, float | int]:
    n = sum(p["n_queries"] for p in parts)
    left = sum(p["left_path_count"] for p in parts)
    right = sum(p["right_path_count"] for p in parts)
    shared = sum(p["intersection_count"] for p in parts)
    return {"n_queries": n, "exact_matches": sum(p["exact_matches"] for p in parts),
            "mean_jaccard": sum(p["mean_jaccard"] * p["n_queries"] for p in parts) / n,
            "left_path_count": left, "right_path_count": right, "intersection_count": shared,
            "micro_precision": shared / left, "micro_recall": shared / right}


def main() -> None:
    parts: dict[str, list[Comparison]] = {name: [] for name in OTHERS}
    by_corpus: dict[str, dict[str, dict[str, float | int]]] = {}
    relation: Counter[str] = Counter()
    for corpus in CORPORA:
        gold = load_gold(corpus, multi=True)
        prompts = {q.id: q.prompt for q in gold.queries}
        sheet = f"{corpus}-multitarget-queries.csv"
        human = load_labels(HERE / "submissions" / sheet, prompts, multi=True)
        others: dict[str, Mapping[str, frozenset[str]]] = {"author": {q.id: q.relevant for q in gold.queries}}
        for name, folder in JUDGES.items():
            others[name] = load_labels(folder / sheet, prompts, multi=True)
        rows: dict[str, Comparison] = {"author": against_author(human, others["author"])}
        for name in JUDGES:
            rows[name] = compare(human, others[name])
        by_corpus[corpus] = {name: counts(rows[name]) for name in OTHERS}
        for name in OTHERS:
            parts[name].append(rows[name])
        for qid, chosen in human.items():
            same = [name for name in OTHERS if chosen == others[name][qid]]
            relation["identical to " + (" and ".join(same) if same else "none")] += 1
    print(json.dumps({"human_vs": {name: pooled(parts[name]) for name in OTHERS},
                      "by_corpus": by_corpus, "per_query_relation": dict(sorted(relation.items()))}, indent=1))


if __name__ == "__main__":
    main()

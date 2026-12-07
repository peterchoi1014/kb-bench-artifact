#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: supplied kb-bench Python -B prepare_judge.py, after the baseline stage.
"""Construct alternate gold from submitted sets without changing query identity or text."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Final

OUT: Final = Path(__file__).resolve().parent
GOLD: Final = OUT / "src/kb_bench/gold"
SUBMISSIONS: Final = OUT / "src/results/edbt-revision-model-judge/submissions"
FILES: Final = {
    "react": "codebase_multitarget_queries.json",
    "django": "codebase_multitarget_queries_django.json",
    "kubernetes": "codebase_multitarget_queries_kubernetes.json",
    "githubdocs": "codebase_multitarget_queries_githubdocs.json",
    "hugodocs": "codebase_multitarget_queries_hugodocs.json",
}


def main() -> None:
    """Require all five baseline runs, then replace only relevant file sets."""
    audit = {}
    target = OUT / "judge-gold"
    target.mkdir(exist_ok=True)
    for name, filename in FILES.items():
        baseline = json.loads((OUT / "runs" / f"{name}-original.json").read_text())
        original = json.loads((GOLD / filename).read_text())
        source = SUBMISSIONS / f"{name}-multitarget-queries.csv"
        with source.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        by_id = {r["id"]: r for r in rows}
        assert len(by_id) == len(rows)
        assert set(by_id) == {q["id"] for q in original["queries"]}
        corpus_paths = {p["path"] for p in baseline["input_manifest"]}
        changes = []
        for q in original["queries"]:
            judge = by_id[q["id"]]
            assert judge["query"] == q["query"], q["id"]
            relevant = sorted({p.strip() for p in judge["answer_file_path"].split(";") if p.strip()})
            changes.append({
                "id": q["id"], "query": q["query"], "original_relevant": q["relevant"],
                "judge_relevant": relevant, "empty": not relevant,
                "absent_from_loaded_corpus": sorted(set(relevant) - corpus_paths),
            })
            q["relevant"] = relevant
        original["_label_source"] = "model judge; unadjudicated; submitted file sets"
        path = target / filename
        path.write_text(json.dumps(original, indent=2) + "\n")
        audit[name] = {
            "submission": str(source),
            "submission_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "alternate_gold": str(path),
            "alternate_gold_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "same_query_ids_and_text": True, "query_count": len(changes),
            "empty_count": sum(c["empty"] for c in changes),
            "absent_path_queries": sum(bool(c["absent_from_loaded_corpus"]) for c in changes),
            "queries": changes,
            "policy": "Retain each submitted set after whitespace trimming and deduplication. "
                      "Retain absent paths in recall denominators; coverage uses corpus-present "
                      "paths. Empty or wholly absent sets are skipped by _score_key_sweep. "
                      "Report all skips and scored-query counts.",
        }
        print(f"JUDGE_GOLD {name} empty={audit[name]['empty_count']} "
              f"absent={audit[name]['absent_path_queries']}", flush=True)
    (OUT / "label-audit.json").write_text(json.dumps(
        {"command": [sys.executable, "-B", str(Path(__file__).resolve())], "corpora": audit},
        indent=2) + "\n")


if __name__ == "__main__":
    main()

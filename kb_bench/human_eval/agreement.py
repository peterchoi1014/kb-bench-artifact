#!/usr/bin/env python3
"""Compare independent file selections with the frozen author and, optionally, each other."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final, TypedDict

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kb_bench.human_eval.study import CORPORA, StudyInputError, load_gold
from kb_bench.stats import wilson_ci

AUTHOR: Final = "agreement to frozen author"
HUMANS: Final = "human-human IAA (A vs B)"


class QueryOverlap(TypedDict):
    id: str
    left_paths: list[str]
    right_paths: list[str]
    intersection_count: int
    union_count: int
    exact: bool
    jaccard: float


class Comparison(TypedDict):
    n_queries: int
    exact_matches: int
    exact_set_agreement: float
    exact_set_ci95: tuple[float, float]
    mean_jaccard: float
    left_path_count: int
    right_path_count: int
    intersection_count: int
    queries: list[QueryOverlap]
    disagreement_ids: list[str]


class AuthorComparison(Comparison):
    micro_precision: float
    micro_recall: float


class Arguments(argparse.Namespace):
    corpus: str | None = None
    query_set: str = "single"
    labeled: Path | None = None
    labeled2: Path | None = None
    json: bool = False
    self_test: bool = False
    annotator_kind: str = "human"


def load_labels(path: Path, prompts: Mapping[str, str], *, multi: bool) -> Mapping[str, frozenset[str]]:
    """Parse a complete worksheet without modifying the submitted file."""
    labels: dict[str, frozenset[str]] = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.reader(file, strict=True)
        columns = next(rows, ())
        if (len(set(columns)) != len(columns)
                or not {"id", "answer_file_path"} <= set(columns)):
            raise StudyInputError(f"{path}: expected unique columns including id and answer_file_path")
        for values in rows:
            location = f"{path}:{rows.line_num}"
            if len(values) != len(columns):
                raise StudyInputError(f"{location}: CSV row has the wrong number of columns")
            row = dict(zip(columns, values))
            qid = row["id"].strip()
            if not qid:
                raise StudyInputError(f"{location}: missing query ID")
            if qid in labels:
                raise StudyInputError(f"{location}: duplicate query ID {qid!r}")
            if qid not in prompts:
                raise StudyInputError(f"{location}: unknown query ID {qid!r}")
            if "query" in row and row["query"] != prompts[qid]:
                raise StudyInputError(f"{location}: original query text changed for {qid}")
            answer = row["answer_file_path"].strip()
            if answer == "NO_RELEVANT_FILE":
                labels[qid] = frozenset()
                continue
            paths = [part.strip() for part in answer.split(";")]
            if not all(paths) or (not multi and len(paths) != 1):
                expected = "one or more semicolon-separated paths" if multi else "exactly one path"
                raise StudyInputError(f"{location}: incomplete or invalid answer for {qid}; expected {expected}")
            if len(set(paths)) != len(paths):
                raise StudyInputError(f"{location}: duplicate file paths for {qid}")
            for item in paths:
                if (not item.isprintable() or "\\" in item or ":" in item
                        or any(part in {"", ".", ".."} for part in item.split("/"))):
                    raise StudyInputError(f"{location}: invalid repository-relative path {item!r} for {qid}")
            labels[qid] = frozenset(paths)
    if missing := prompts.keys() - labels.keys():
        raise StudyInputError(f"{path}: missing query IDs: {', '.join(sorted(missing))}")
    return labels


def compare(left: Mapping[str, frozenset[str]], right: Mapping[str, frozenset[str]]) -> Comparison:
    """Compare two complete selections directly, with no projection through author correctness."""
    queries: list[QueryOverlap] = []
    for qid, a in left.items():
        b = right[qid]
        intersection = len(a & b)
        union = len(a | b)
        queries.append({"id": qid, "left_paths": sorted(a), "right_paths": sorted(b),
                        "intersection_count": intersection, "union_count": union,
                        "exact": a == b, "jaccard": intersection / union if union else 1.0})
    disagreements = [row["id"] for row in queries if not row["exact"]]
    n = len(queries)
    return {"n_queries": n, "exact_matches": n - len(disagreements),
            "exact_set_agreement": (n - len(disagreements)) / n,
            "exact_set_ci95": wilson_ci(n - len(disagreements), n),
            "mean_jaccard": sum(row["jaccard"] for row in queries) / n,
            "left_path_count": sum(len(a) for a in left.values()),
            "right_path_count": sum(len(b) for b in right.values()),
            "intersection_count": sum(row["intersection_count"] for row in queries),
            "queries": queries, "disagreement_ids": disagreements}


def against_author(human: Mapping[str, frozenset[str]], author: Mapping[str, frozenset[str]]) -> AuthorComparison:
    comparison = compare(human, author)
    shared = comparison["intersection_count"]
    return {**comparison, "micro_precision": (
                shared / comparison["left_path_count"] if comparison["left_path_count"] else 0.0),
            "micro_recall": shared / comparison["right_path_count"]}


def print_comparison(title: str, comparison: Comparison) -> None:
    fraction = f"{comparison['exact_matches']}/{comparison['n_queries']}"
    print(f"\n{title}: exact-set {fraction} = {comparison['exact_set_agreement']:.4f}; "
          + f"mean Jaccard {comparison['mean_jaccard']:.4f}")
    lower, upper = comparison["exact_set_ci95"]
    print(f"  exact-set agreement 95% Wilson interval: [{lower:.4f}, {upper:.4f}]")
    counts = "/".join(str(comparison[key]) for key in ("left_path_count", "right_path_count", "intersection_count"))
    print(f"  file counts (left/right/shared): {counts}; disagreements: {len(comparison['disagreement_ids'])}")
    for row in comparison["queries"]:
        prefix = "agree" if row["exact"] else "disagree"
        fraction = f"{row['intersection_count']}/{row['union_count']}"
        line = f"  {prefix} [{row['id']}] Jaccard {row['jaccard']:.4f} ({fraction})"
        if not row["exact"]:
            line += f" left={row['left_paths']} right={row['right_paths']}"
        print(line)


def self_test() -> int:
    author = {"q1": frozenset({"a.py", "b.py"})}
    human = {"q1": frozenset({"a.py", "x.py", "z.py"})}
    partial = against_author(human, author)
    assert partial["exact_matches"] == 0 and partial["disagreement_ids"] == ["q1"]
    assert partial["queries"][0]["jaccard"] == 0.25
    assert (partial["micro_precision"], partial["micro_recall"]) == (1 / 3, 1 / 2)
    assert (partial["left_path_count"], partial["right_path_count"], partial["intersection_count"]) == (3, 2, 1)

    author = {"q1": frozenset({"a.py"}), "q2": frozenset({"b.py"})}
    human = {"q1": frozenset({"x.py"}), "q2": frozenset({"z.py"})}
    human_b = {"q1": frozenset({"y.py"}), "q2": frozenset({"z.py"})}
    assert against_author(human, author)["exact_matches"] == against_author(human_b, author)["exact_matches"] == 0
    iaa = compare(human, human_b)
    assert iaa["exact_matches"] == 1 and iaa["disagreement_ids"] == ["q1"]
    assert iaa["mean_jaccard"] == 0.5
    assert iaa["exact_set_ci95"] == wilson_ci(1, 2)

    prompts = {"q1": "Question one", "q2": "Question two"}
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "SYNTHETIC-FIXTURE.csv"
        _ = path.write_text("id,answer_file_path\nq2,c.py; d.py\nq1,b.py; a.py\n", encoding="utf-8-sig")
        unordered = load_labels(path, prompts, multi=True)
        expected = {"q1": frozenset({"a.py", "b.py"}), "q2": frozenset({"c.py", "d.py"})}
        assert compare(unordered, expected)["exact_matches"] == 2

        _ = path.write_text(
            "id,answer_file_path\nq1,a.py\nq2,NO_RELEVANT_FILE\n", encoding="utf-8"
        )
        independent = load_labels(path, prompts, multi=True)
        assert independent == {"q1": frozenset({"a.py"}), "q2": frozenset()}
        other: dict[str, frozenset[str]] = {"q1": frozenset({"b.py"}), "q2": frozenset()}
        assert compare(independent, other)["mean_jaccard"] == 0.5
        empty: dict[str, frozenset[str]] = {"q1": frozenset()}
        empty_report = against_author(empty, {"q1": frozenset({"a.py"})})
        assert empty_report["exact_matches"] == 0 and empty_report["micro_precision"] == 0.0

        for rows, multi, diagnostic in (
            ("q1,a.py\n", False, "missing query IDs: q2"),
            ("q1,a.py\nq2,b.py\nq1,c.py\n", False, "duplicate query ID 'q1'"),
            ("q1,a.py\nq2,b.py\nq3,c.py\n", False, "unknown query ID 'q3'"),
            ("q1,a.py\n,b.py\n", False, "missing query ID"),
            ("q1,\nq2,b.py\n", False, "incomplete or invalid answer for q1"),
            ("q1,a.py; b.py\nq2,c.py\n", False, "expected exactly one path"),
            ("q1,a.py;\nq2,b.py;c.py\n", True, "expected one or more semicolon-separated paths"),
            ("q1, ; \nq2,b.py;c.py\n", True, "expected one or more semicolon-separated paths"),
            ("q1,a.py; a.py\nq2,b.py;c.py\n", True, "duplicate file paths"),
            ("q1,../a.py\nq2,b.py\n", False, "invalid repository-relative path"),
            ("q1,a.py,unexpected\nq2,b.py\n", False, "wrong number of columns"),
        ):
            _ = path.write_text("id,answer_file_path\n" + rows, encoding="utf-8")
            try:
                _ = load_labels(path, prompts, multi=multi)
            except StudyInputError as error:
                assert diagnostic in str(error), f"expected {diagnostic!r}, got {error}"
            else:
                raise AssertionError(f"accepted invalid fixture: expected {diagnostic!r}")
    print("[ok] agreement self-test PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--corpus", choices=CORPORA)
    _ = parser.add_argument("--query-set", choices=("single", "multi"))
    _ = parser.add_argument("--labeled", type=Path, help="first independent labeler's completed CSV")
    _ = parser.add_argument("--labeled2", type=Path, help="optional second independent labeler's completed CSV")
    _ = parser.add_argument("--json", action="store_true", help="emit a private machine-readable report")
    _ = parser.add_argument("--annotator-kind", choices=("human", "model-judge"), default="human",
                            help="who produced the labeled CSVs; model-judge output is never reported as human")
    _ = parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(namespace=Arguments())
    if args.self_test:
        return self_test()
    if not (args.corpus and args.labeled):
        parser.error("--corpus and --labeled are required")

    multi = args.query_set == "multi"
    try:
        gold = load_gold(args.corpus, multi=multi)
        prompts = {q.id: q.prompt for q in gold.queries}
        author = {q.id: q.relevant for q in gold.queries}
        human_a = load_labels(args.labeled, prompts, multi=multi)
        human_b = None
        if args.labeled2:
            if args.labeled.samefile(args.labeled2):
                raise StudyInputError("--labeled and --labeled2 must be separate submissions")
            human_b = load_labels(args.labeled2, prompts, multi=multi)
    except (OSError, UnicodeError, StudyInputError, csv.Error, json.JSONDecodeError) as error:
        parser.error(str(error))

    who = "human" if args.annotator_kind == "human" else "model_judge"
    reports = {f"{who}_a_vs_author": against_author(human_a, author)}
    iaa = None
    if human_b is not None:
        reports[f"{who}_b_vs_author"] = against_author(human_b, author)
        iaa = compare(human_a, human_b)

    if args.json:
        print(json.dumps({"corpus": args.corpus, "query_set": args.query_set, "source_commit": gold.commit,
                          "annotator_kind": args.annotator_kind, **reports,
                          ("human_human_iaa" if who == "human" else "model_judge_pair_agreement"): iaa}, indent=2))
    else:
        print(f"[{args.corpus}/{args.query_set}] {gold.repo} @ {gold.commit}")
        for name, result in reports.items():
            labeler = "A" if name.endswith("_a_vs_author") else "B"
            print_comparison(f"Labeler {labeler} [{args.annotator_kind}]: {AUTHOR} (labeler left, author right)", result)
            print(f"  micro precision {result['micro_precision']:.4f}; micro recall {result['micro_recall']:.4f}")
        if iaa is not None:
            print_comparison(HUMANS if who == "human" else "model-judge pair agreement (A vs B)", iaa)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

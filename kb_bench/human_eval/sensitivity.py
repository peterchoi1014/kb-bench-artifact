#!/usr/bin/env python3
"""Re-score archived single-answer localization episodes against one alternate file-set CSV."""
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# Run from the repository root: python3 -B -m kb_bench.human_eval.sensitivity --help

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, TypedDict

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kb_bench.human_eval.agreement import load_labels
from kb_bench.human_eval.sensitivity_checks import (
    Group,
    Replay,
    json_row,
    relative_path,
    replay,
    require_row,
    self_test,
    text_field,
)
from kb_bench.human_eval.study import CORPORA, Gold, StudyInputError, load_gold
from kb_bench.stats import paired_bootstrap_diff

KINDS: Final = ("human", "model-judge", "adjudicated", "fixture")


@dataclass(frozen=True, slots=True)
class Inputs:
    corpus: str
    labels: Path
    labels_kind: str
    labels_commit: str
    trace: Path
    trace_receipt: Path
    candidate_index: Path | None = None


class OutsideIndex(TypedDict):
    qid: str
    path: str


class Summary(TypedDict):
    group: Group
    n_queries: int
    original_successes: int
    alternate_successes: int
    original_success_rate: float
    alternate_success_rate: float
    wrong_to_correct: list[str]
    correct_to_wrong: list[str]
    delta: float
    delta_ci95: tuple[float, float]
    bootstrap_samples: int


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_labels(path: Path, prompts: Mapping[str, str]) -> tuple[Mapping[str, frozenset[str]], str]:
    raw = path.read_bytes()
    rows = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    header = next(rows, None)
    if header is None or "query" not in header or "id" not in header:
        raise StudyInputError(f"{path}: sensitivity requires id and exact query text")
    column = header.index("id")
    if any(len(row) > column and row[column] != row[column].strip() for row in rows):
        raise StudyInputError(f"{path}: query IDs must match exactly (including whitespace)")
    selections = load_labels(path, prompts, multi=True)
    if any("NO_RELEVANT_FILE" in paths for paths in selections.values()):
        raise StudyInputError(f"{path}: NO_RELEVANT_FILE must be the whole answer cell")
    if path.read_bytes() != raw:
        raise StudyInputError(f"{path}: labels changed during validation")
    return selections, sha256(raw)


def _candidate_paths(path: Path, expected_hash: str) -> frozenset[str]:
    raw = path.read_bytes()
    if sha256(raw) != expected_hash:
        raise StudyInputError(f"{path}: candidate index SHA-256 disagrees with trace receipt")
    members = require_row(json_row(raw).get("file_to_shard"))
    if not members or not all(relative_path(k) and isinstance(v, str) and v for k, v in members.items()):
        raise StudyInputError(f"{path}: expected nonempty file_to_shard mapping of paths to shard names")
    return frozenset(members)


def _summarize(group: Group, original: Mapping[str, bool], alternate: Mapping[str, bool]) -> Summary:
    qids = sorted(original)
    n = len(qids)
    before, after = sum(original.values()), sum(alternate.values())
    paired = paired_bootstrap_diff((float(alternate[q]) for q in qids), (float(original[q]) for q in qids))
    return {"group": group, "n_queries": n, "original_successes": before, "alternate_successes": after,
            "original_success_rate": before / n, "alternate_success_rate": after / n,
            "wrong_to_correct": [q for q in qids if not original[q] and alternate[q]],
            "correct_to_wrong": [q for q in qids if original[q] and not alternate[q]],
            "delta": paired["point"], "delta_ci95": (paired["lo"], paired["hi"]),
            "bootstrap_samples": int(paired["n_boot"])}


def evaluate(inputs: Inputs, gold: Gold) -> str:
    """Validate all inputs and emit the report only after the declared roster is complete."""
    if inputs.labels_kind not in KINDS:
        raise StudyInputError("labels kind must be human, model-judge, adjudicated, or fixture")
    if not re.fullmatch(r"[0-9a-f]{40}", inputs.labels_commit) or inputs.labels_commit != gold.commit:
        raise StudyInputError("label source commit must equal the frozen worksheet's full pin")
    raw_receipt = inputs.trace_receipt.read_bytes()
    receipt = json_row(raw_receipt)
    raw_trace = inputs.trace.read_bytes()
    trace_hash = sha256(raw_trace)
    if text_field(receipt, "trace_sha256") != trace_hash:
        raise StudyInputError("trace SHA-256 disagrees with trace receipt")
    if (text_field(receipt, "source_repo"), text_field(receipt, "source_commit")) != (gold.repo, gold.commit):
        raise StudyInputError("trace receipt source pin differs from label/worksheet source pin")
    source_evidence = text_field(receipt, "source_evidence")
    roster = receipt.get("groups")
    if not isinstance(roster, list) or not roster:
        raise StudyInputError("trace receipt requires a nonempty expected groups roster")
    groups: dict[Group, dict[str, Replay]] = {}
    for spec in roster:
        group = Group.parse(require_row(spec))
        if group in groups:
            raise StudyInputError(f"duplicate declared group: {group}")
        groups[group] = {}
    index_hash, candidates = None, None
    if "candidate_index_sha256" in receipt or inputs.candidate_index is not None:
        index_hash = text_field(receipt, "candidate_index_sha256")
        if inputs.candidate_index is None:
            raise StudyInputError("trace receipt lists a candidate index; supply --candidate-index")
        candidates = _candidate_paths(inputs.candidate_index, index_hash)
    queries = {query.id: query for query in gold.queries}
    prompts = {qid: query.prompt for qid, query in queries.items()}
    alternate, label_hash = _read_labels(inputs.labels, prompts)
    for line_no, line in enumerate(io.StringIO(raw_trace.decode("utf-8")), 1):
        try:
            row = json_row(line)
            group, qid = Group.parse(row), text_field(row, "qid")
            if group not in groups or qid not in queries:
                raise StudyInputError(f"unexpected group or QID: {group}, {qid}")
            if qid in groups[group]:
                raise StudyInputError(f"duplicate episode for {group}, {qid}")
            query = queries[qid]
            if row.get("policy") != "llm" or row.get("query") != query.prompt:
                raise StudyInputError(f"{qid}: expected llm policy and exact frozen query text")
            if row.get("gold") != sorted(query.relevant):
                raise StudyInputError(f"{qid}: trace gold disagrees with frozen single-target gold")
            for key, expected in (("source_repo", gold.repo), ("source_commit", gold.commit)):
                if key in row and row[key] != expected:
                    raise StudyInputError(f"{qid}: trace {key} disagrees with source receipt")
            episode = replay(row, group, query)
            if candidates is not None and (query.relevant - candidates
                                           or (episode.grounded and episode.answer not in candidates)):
                raise StudyInputError(f"{qid}: claimed candidate index contradicts trace/frozen gold")
            groups[group][qid] = episode
        except (StudyInputError, json.JSONDecodeError) as error:
            raise StudyInputError(f"{inputs.trace}:{line_no}: {error}") from error
    summaries: list[Summary] = []
    for group, episodes in groups.items():
        if missing := queries.keys() - episodes.keys():
            raise StudyInputError(f"incomplete group {group}: missing QIDs {', '.join(sorted(missing))}")
        summaries.append(_summarize(group, {q: ep.hits(queries[q].relevant) for q, ep in episodes.items()},
                                    {q: ep.hits(alternate[q]) for q, ep in episodes.items()}))
    outside: list[OutsideIndex] | None = None
    if candidates is not None:
        outside = [{"qid": qid, "path": path} for qid in sorted(alternate)
                   for path in sorted(alternate[qid] - candidates)]
    gold_projection = [gold.repo, gold.commit,
                       [(qid, queries[qid].prompt, sorted(queries[qid].relevant)) for qid in sorted(queries)]]
    return json.dumps({
        "analysis": "bounded single-answer localization sensitivity",
        "corpus": inputs.corpus, "labels_kind": inputs.labels_kind,
        "labels_source_repo": gold.repo,
        "fixture_only": inputs.labels_kind == "fixture", "labels_source_commit": inputs.labels_commit,
        "labels_sha256": label_hash, "trace_sha256": trace_hash, "trace_receipt_sha256": sha256(raw_receipt),
        "original_gold_projection_sha256": sha256(json.dumps(gold_projection, separators=(",", ":")).encode()),
        "trace_source_identity": {"repo": gold.repo, "commit": gold.commit,
                                  "status": "operator-attested; checkout not independently verified",
                                  "evidence": source_evidence},
        "candidate_index_sha256": index_hash, "labels_outside_candidate_index": outside,
        "candidate_coverage": "unknown" if outside is None else "operator-attested candidate index",
        "empty_label_qids": sorted(q for q, paths in alternate.items() if not paths),
        "groups": [{**r, "group": asdict(r["group"])} for r in summaries],
    }, indent=2, allow_nan=False)


def _evaluate_fixture(gold: Gold, root: Path) -> str:
    return evaluate(Inputs("react", root / "SYNTHETIC-FIXTURE.csv", "fixture", gold.commit,
                           root / "trace.jsonl", root / "receipt.json", root / "index.json"), gold)


class Arguments(argparse.Namespace):
    self_test: bool = False
    corpus: str | None = None
    labeled: Path | None = None
    labels_kind: str | None = None
    labels_commit: str | None = None
    trace: Path | None = None
    trace_receipt: Path | None = None
    candidate_index: Path | None = None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--self-test", action="store_true", help="run synthetic fixture checks")
    _ = parser.add_argument("--corpus", choices=CORPORA)
    _ = parser.add_argument("--labeled", type=Path, help="complete alternate file-set CSV")
    _ = parser.add_argument("--labels-kind", choices=KINDS)
    _ = parser.add_argument("--labels-commit", help="full source commit used to collect these labels")
    _ = parser.add_argument("--trace", type=Path, help="archived episode JSONL")
    _ = parser.add_argument("--trace-receipt", type=Path, help="hash-bound source and group provenance JSON")
    _ = parser.add_argument("--candidate-index", type=Path, help="optional original file_to_shard JSON")
    args = parser.parse_args(namespace=Arguments())
    corpus, labels, kind, commit = args.corpus, args.labeled, args.labels_kind, args.labels_commit
    trace, receipt = args.trace, args.trace_receipt
    if args.self_test:
        if any((corpus, labels, kind, commit, trace, receipt, args.candidate_index)):
            parser.error("--self-test cannot be combined with study inputs")
        self_test(_evaluate_fixture)
        return 0
    if not (corpus and labels and kind and commit and trace and receipt):
        parser.error("--corpus, --labeled, --labels-kind, --labels-commit, --trace and --trace-receipt are required")
    try:
        print(evaluate(Inputs(corpus, labels, kind, commit, trace, receipt, args.candidate_index),
                       load_gold(corpus, multi=False)))
    except (OSError, UnicodeError, StudyInputError, csv.Error, json.JSONDecodeError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

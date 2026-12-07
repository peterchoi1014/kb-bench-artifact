#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Analyze complete receipts: python3 -m kb_bench.revision_analysis RUN_DIR [RUN_DIR ...]."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Final

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kb_bench import stats
from kb_bench.revision_data import Json, decode_json
from kb_bench.revision_matrix import Contrast, StudyError

SEED: Final = 0
HELP_DELTA: Final = 0.10
Key = tuple[str, str]


@dataclass(frozen=True, slots=True)
class Design:
    ids: tuple[str, ...]
    cells: dict[str, str]
    contrasts: tuple[Contrast, ...]


@dataclass(frozen=True, slots=True)
class Outcome:
    success: bool
    reads: int
    router_pages_read: int
    flat_pages_read: int
    relevant_shard_read: bool | None


@dataclass(frozen=True, slots=True)
class Evidence:
    outcomes: dict[Key, Outcome]
    worlds: dict[str, dict[str, Json]]


def parse_design(config: Json) -> Design:
    """Recover the expected episode grid and contrasts declared before scoring."""
    match config:
        case {"schema": 1, "status": "complete", "query_ids": list() as raw_ids,
              "cells": list() as raw_cells, "contrasts": list() as raw_pairs,
              "episodes_planned": int() as planned, "episodes_completed": int() as completed}:
            pass
        case _:
            raise StudyError("analysis requires a complete revision receipt")
    ids = {qid for qid in raw_ids if isinstance(qid, str) and qid}
    if not ids or len(ids) != len(raw_ids):
        raise StudyError("missing, empty or duplicate original query IDs")
    cells: dict[str, str] = {}
    for cell in raw_cells:
        match cell:
            case {"cell_id": str() as cell_id, "visibility": "complete" | "legacy" as visibility} if cell_id not in cells:
                cells[cell_id] = visibility
            case _:
                raise StudyError("invalid or duplicate planned cell")
    contrasts: list[Contrast] = []
    for pair in raw_pairs:
        match pair:
            case {"suite": str() as suite, "treatment": str() as treatment, "reference": str() as reference} if (
                treatment in cells and reference in cells and treatment != reference):
                contrasts.append(Contrast(suite, treatment, reference))
            case _:
                raise StudyError("invalid planned contrast")
    if not contrasts or planned != completed or completed != len(cells) * len(ids):
        raise StudyError("receipt counts or contrasts do not match the query grid")
    return Design(tuple(sorted(ids)), cells, tuple(contrasts))


def load_events(path: Path, design: Design) -> Evidence:
    """Refuse partial grids, including runs where every arm omitted the same query."""
    expected = {(cell, qid) for cell in design.cells for qid in design.ids}
    started: set[Key] = set()
    done: dict[Key, Outcome] = {}
    worlds: dict[str, dict[str, Json]] = {}
    active: Key | None = None
    in_flight = False
    calls = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = decode_json(line)
            match row:
                case {"event": "world", "cell_id": str() as cell,
                      "flat_pages": int(), "shard_sizes": dict()} as world:
                    if cell not in design.cells or cell in worlds or active is not None:
                        raise StudyError(f"unmatched or duplicate world: {cell}")
                    worlds[cell] = world
                    continue
                case {"event": str() as event, "cell_id": str() as cell, "qid": str() as qid,
                      "visibility": str() as visibility}:
                    key = (cell, qid)
                case _:
                    raise StudyError("malformed event in trace")
            if key not in expected or cell not in worlds or design.cells[cell] != visibility:
                raise StudyError(f"unmatched query, world or visibility: {key}")
            match event:
                case "started" if active is None and key not in started:
                    started.add(key)
                    active = key
                    calls = 0
                case "completion_started" if key == active and not in_flight:
                    in_flight = True
                case "completion_returned" if key == active and in_flight:
                    in_flight = False
                    calls += 1
                case "finished" if key == active and not in_flight and row.get("model_calls", 0) == calls:
                    match row:
                        case {"success": bool() as success, "reads": int() as reads,
                              "router_pages_read": int() as rp, "flat_pages_read": int() as fp,
                              "relevant_shard_read": (bool() | None) as routed} if (
                                  type(reads) is int and min(reads, rp, fp) >= 0 and rp + fp <= reads):
                            done[key] = Outcome(success, reads, rp, fp, routed)
                            active = None
                        case _:
                            raise StudyError(f"invalid outcome: {key}")
                case _:
                    raise StudyError(f"unsuccessful execution or invalid lifecycle: {key} {event}")
    if done.keys() != expected or worlds.keys() != design.cells.keys() or active is not None:
        raise StudyError("partial or mismatched query grid")
    return Evidence(done, worlds)


def summarize(outcomes: list[Outcome]) -> dict[str, Json]:
    successes = [row.reads for row in outcomes if row.success]
    coverage = [row.relevant_shard_read for row in outcomes if row.relevant_shard_read is not None]
    return {"n": len(outcomes), "successes": len(successes), "success": len(successes) / len(outcomes),
            "mean_reads": mean(row.reads for row in outcomes),
            "mean_reads_on_success": mean(successes) if successes else None,
            "mean_router_pages_read": mean(row.router_pages_read for row in outcomes),
            "mean_flat_pages_read": mean(row.flat_pages_read for row in outcomes),
            "any_relevant_shard_read_rate": sum(coverage) / len(coverage) if coverage else None}


def compare(pair: Contrast, design: Design, evidence: Evidence) -> dict[str, Json]:
    """Use one QID order and identical draw streams for both metrics and all contrasts."""
    a = [evidence.outcomes[pair.treatment, qid] for qid in design.ids]
    b = [evidence.outcomes[pair.reference, qid] for qid in design.ids]
    success = stats.paired_bootstrap_diff((float(row.success) for row in a),
                                          (float(row.success) for row in b), seed=SEED)
    reads = stats.paired_bootstrap_diff((row.reads for row in a), (row.reads for row in b), seed=SEED)
    report: dict[str, Json] = {
        "suite": pair.suite, "treatment": pair.treatment, "reference": pair.reference,
        "success_diff": {k: success[k] for k in ("point", "lo", "hi", "n", "n_boot")},
        "reads_diff": {k: reads[k] for k in ("point", "lo", "hi", "n", "n_boot")},
        "treatment_only_success": sum(x.success and not y.success for x, y in zip(a, b, strict=True)),
        "reference_only_success": sum(y.success and not x.success for x, y in zip(a, b, strict=True)),
        "both_success": sum(x.success and y.success for x, y in zip(a, b, strict=True)),
    }
    if pair.suite == "boundary":
        flat = evidence.worlds[pair.reference]["flat_pages"]
        sizes = evidence.worlds[pair.treatment]["shard_sizes"]
        if not isinstance(flat, int) or not isinstance(sizes, dict) or not sizes:
            raise StudyError("missing flat pages or realized K for boundary contrast")
        successes = sum(x.success for x in a) - sum(y.success for y in b)
        report["fixed_rule"] = {"flat_pages": flat, "k": len(sizes), "predicts_help": flat > 5 and len(sizes) < 200,
                                "observed_delta_ge_point_10": successes / len(a) >= HELP_DELTA}
    return report


def analyze(directory: Path) -> dict[str, Json]:
    config = decode_json((directory / "receipt.json").read_text(encoding="utf-8"))
    design = parse_design(config)
    evidence = load_events(directory / "events.jsonl", design)
    return {
        "run_directory": str(directory), "receipt": config, "bootstrap_seed": SEED, "alpha": stats.ALPHA,
        "multiplicity": ("Pointwise, unadjusted intervals; shared original-query draws within corpus. " +
                         "Overlapping contrasts are dependent; no pooled or family-wise inference."),
        "fixed_rule_scope": "Lexical/oracle fixed-rule outcomes do not validate LLM-agent predictions.",
        "cells": {cell: {**summarize([evidence.outcomes[cell, qid] for qid in design.ids]),
                         "world": evidence.worlds[cell]} for cell in design.cells},
        "paired": [compare(pair, design, evidence) for pair in design.contrasts],
    }


class Arguments(argparse.Namespace):
    runs: list[Path] | None = None
    self_test: bool = False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("runs", type=Path, nargs="*")
    _ = parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(namespace=Arguments())
    if args.self_test:
        if args.runs:
            parser.error("--self-test cannot be combined with run directories")
        result = subprocess.run(
            (sys.executable, "-m", "kb_bench.revision_run_checks", "--check", "analysis"),
            cwd=Path(__file__).resolve().parents[1], check=False, timeout=90,
        )
        raise SystemExit(result.returncode)
    if not args.runs:
        parser.error("at least one run directory is required")
    try:
        print(json.dumps([analyze(run) for run in args.runs],
                         indent=2, allow_nan=False))
    except (OSError, StudyError, json.JSONDecodeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

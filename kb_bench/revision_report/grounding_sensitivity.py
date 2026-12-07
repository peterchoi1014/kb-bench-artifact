#!/usr/bin/env python3
"""Recount retained agent episodes with and without the grounding rule; makes no model call.

Usage: python3 -m kb_bench.revision_report.grounding_sensitivity [RUN_DIR ...] > report.json
The scorer credits an ANSWER only if a paid read has revealed its path. Each episode is
counted twice here: "scored" is the harness outcome, and "credited" also counts an answer that names
a gold file before that (harness note "miss (ungrounded)"). The report covers the
17-corpus gpt-4.1 traces and, by default, the complete agent runs in results/edbt-revision-runs,
with read-budget use per arm, and splits the native-versus-flat contrasts by whether the query text
names a gold path or its dotted module path. This recount is post hoc: it is outside the frozen
revision protocol.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kb_bench import regime_bootstrap, stats
from kb_bench.revision_analysis import HELP_DELTA, SEED, compare, load_events, parse_design
from kb_bench.revision_data import load_queries

REPO = Path(__file__).resolve().parents[2]
AGENT_RUNS = tuple(REPO / "results" / "edbt-revision-runs" / name
                   for name in ("sympy-trapi", "astropy-trapi", "nfcorpus-trapi-2"))
RULE_TABLE = REPO / "kb_bench" / "data" / "regime-predictor-k17.csv"
GPT5_CAPABILITY = {corpus: REPO / "results" / f"agent-trace-capability-curve-gpt-5_2025-08-07-{corpus}-traces.jsonl"
                   for corpus in ("react", "django", "kubernetes")}
RULE_TABLE_NAME = {"kubernetes": "k8s", "csn-union": "union", "flink": "flink-java", "go-ethereum": "goeth-go",
                   "cdk": "cdk-java", "moby": "moby-go", "influxdb": "influx-go"}
HELD_OUT = frozenset({"cdk", "moby", "influxdb", "sympy", "astropy", "dask", "sqlglot"})
SIZE_FLOOR = 5
SCORINGS = ("scored", "credited")
CUES = ("path", "module", "none")


@dataclass(frozen=True, slots=True)
class Episode:
    scored: bool
    credited: bool
    reads: int
    budget: int
    ungrounded: bool
    answered: bool
    path_in_query: bool
    gold_shard_read: bool | None


def episode(success: bool, answer: str | None, gold: set[str], trace: list[list[Any]], reads: int, budget: int,
            query: str, gold_shard_read: bool | None = None) -> Episode:
    ungrounded = bool(trace) and "(ungrounded)" in str(trace[-1][-1])
    return Episode(success, success or (ungrounded and answer in gold), reads, budget, ungrounded, bool(answer),
                   bool(answer) and str(answer) in query, gold_shard_read)


def budget_use(episodes: list[Episode]) -> dict[str, float | int]:
    return {
        "n": len(episodes),
        "mean_reads": mean(row.reads for row in episodes),
        "exhausted_budget": sum(row.reads >= row.budget for row in episodes),
        "ungrounded_answers": sum(row.ungrounded for row in episodes),
        "ungrounded_gold_answers": sum(row.credited and not row.scored for row in episodes),
        "ungrounded_gold_answers_path_in_query": sum(row.credited and not row.scored and row.path_in_query
                                                     for row in episodes),
        "wrong_answers": sum(row.answered and not row.credited for row in episodes),
        "no_answer": sum(not row.answered for row in episodes),
    }


def shard_access(episodes: list[Episode]) -> dict[str, int]:
    flagged = [row for row in episodes if row.gold_shard_read is not None]
    if not flagged:
        return {}
    return {"gold_shard_read": sum(bool(row.gold_shard_read) for row in flagged),
            "failures_before_gold_shard_read": sum(not row.scored and not row.gold_shard_read for row in flagged),
            "failures_after_gold_shard_read": sum(not row.scored and bool(row.gold_shard_read) for row in flagged)}


def oracle_choice(corpora: dict[str, Any], scoring: str) -> dict[str, float | int]:
    flat = [row["flat_success"][scoring] for row in corpora.values()]
    chosen = [row["sharded_success" if row["rule_shard"] else "flat_success"][scoring] for row in corpora.values()]
    best = [max(row["flat_success"][scoring], row["sharded_success"][scoring]) for row in corpora.values()]
    return {"matches": sum(abs(got - top) < 1e-9 for got, top in zip(chosen, best)),
            "always_flat": mean(flat), "rule": mean(chosen), "oracle": mean(best),
            "gain_captured": (mean(chosen) - mean(flat)) / (mean(best) - mean(flat))}


def original_corpora() -> dict[str, Any]:
    with RULE_TABLE.open(encoding="utf-8") as handle:
        table = list(csv.DictReader(handle))
    rule_shard = {row["corpus"]: row["rule_shard"] == "1" for row in table}
    size_shard = {row["corpus"]: int(row["flat_reads"]) > SIZE_FLOOR for row in table}
    corpora: dict[str, Any] = {}
    pooled: dict[str, list[Episode]] = {"flat": [], "sharded": []}
    for corpus, stub in regime_bootstrap.CORPUS_TRACE.items():
        arms: dict[tuple[str, int], dict[str, Episode]] = defaultdict(dict)
        for line in (REPO / "results" / f"{stub}-traces.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("mode") in (regime_bootstrap.MONO, regime_bootstrap.DIR):
                arms[row["qid"], row["budget"]][row["mode"]] = episode(
                    bool(row["success"]), row.get("answer"), set(row["gold"]), row["trace"], row["reads"], row["budget"],
                    row["query"])
        pairs = {key: both for key, both in arms.items() if len(both) == 2}
        flat = [both[regime_bootstrap.MONO] for both in pairs.values()]
        sharded = [both[regime_bootstrap.DIR] for both in pairs.values()]
        pooled["flat"] += flat
        pooled["sharded"] += sharded
        advantage: dict[str, dict[str, float]] = {}
        for scoring in SCORINGS:
            per_query: dict[str, list[int]] = defaultdict(list)
            for (qid, _budget), both in sorted(pairs.items()):
                per_query[qid].append(getattr(both[regime_bootstrap.DIR], scoring) - getattr(both[regime_bootstrap.MONO], scoring))
            advantage[scoring] = regime_bootstrap.bootstrap_ci({qid: mean(diffs) for qid, diffs in per_query.items()})
        if advantage["scored"] != regime_bootstrap.KNOWN[corpus]:
            raise SystemExit(f"{corpus}: scored advantage differs from regime_bootstrap: {advantage['scored']}")
        rule = rule_shard[RULE_TABLE_NAME.get(corpus, corpus)]
        size = size_shard[RULE_TABLE_NAME.get(corpus, corpus)]
        helps = {scoring: advantage[scoring]["mean"] >= regime_bootstrap.HELP_THRESHOLD for scoring in SCORINGS}
        corpora[corpus] = {
            "held_out": corpus in HELD_OUT, "rule_shard": rule,
            "budgets": sorted({budget for _qid, budget in pairs}),
            "flat_success": {scoring: mean(getattr(row, scoring) for row in flat) for scoring in SCORINGS},
            "sharded_success": {scoring: mean(getattr(row, scoring) for row in sharded) for scoring in SCORINGS},
            "advantage": advantage, "helps": helps,
            "rule_matches": {scoring: helps[scoring] == rule for scoring in SCORINGS},
            "size_condition_shard": size,
            "size_condition_matches": {scoring: helps[scoring] == size for scoring in SCORINGS},
            "budget_use": {"flat": budget_use(flat), "sharded": budget_use(sharded)},
        }
    totals = {scoring: {
        "help_corpora": sum(row["helps"][scoring] for row in corpora.values()),
        "rule_matches": sum(row["rule_matches"][scoring] for row in corpora.values()),
        "held_out_rule_matches": sum(row["rule_matches"][scoring] for row in corpora.values() if row["held_out"]),
        "size_condition_matches": sum(row["size_condition_matches"][scoring] for row in corpora.values()),
        "held_out_size_condition_matches": sum(row["size_condition_matches"][scoring]
                                               for row in corpora.values() if row["held_out"]),
        "oracle_choice": oracle_choice(corpora, scoring),
    } for scoring in SCORINGS}
    return {"corpora": corpora, "totals": totals, "n_corpora": len(corpora), "n_held_out": len(HELD_OUT),
            "budget_use": {arm: budget_use(rows) for arm, rows in pooled.items()}}


def gpt5_capability() -> dict[str, Any]:
    arms = {regime_bootstrap.MONO: "flat", regime_bootstrap.DIR: "sharded"}
    corpora: dict[str, Any] = {}
    for corpus, path in GPT5_CAPABILITY.items():
        episodes: dict[str, list[Episode]] = defaultdict(list)
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            episodes[arms[row["mode"]]].append(episode(
                bool(row["success"]), row.get("answer"), set(row["gold"]), row["trace"], row["reads"], row["budget"],
                row["query"]))
        corpora[corpus] = {
            arm: {"n": len(rows), "budgets": sorted({row.budget for row in rows}),
                  "successes": {scoring: sum(getattr(row, scoring) for row in rows) for scoring in SCORINGS}}
            for arm, rows in episodes.items()}
    return corpora


def query_cue(text: str, gold: set[str]) -> str:
    if any(path in text for path in gold):
        return "path"
    if any(path.rsplit(".", 1)[0].replace("/", ".") in text for path in gold):
        return "module"
    return "none"


def cue_split(treatment: str, reference: str, episodes: dict[tuple[str, str], Episode],
              cues: dict[str, str]) -> dict[str, Any]:
    strata = {"path_or_module": [qid for qid, cue in cues.items() if cue != "none"],
              "neither": [qid for qid, cue in cues.items() if cue == "none"]}
    split: dict[str, Any] = {}
    for name, members in strata.items():
        if len(members) < 2:
            continue
        split[name] = {"n": len(members)}
        for scoring in SCORINGS:
            diff = stats.paired_bootstrap_diff([float(getattr(episodes[treatment, qid], scoring)) for qid in members],
                                               [float(getattr(episodes[reference, qid], scoring)) for qid in members],
                                               seed=SEED)
            split[name][scoring] = {key: diff[key] for key in ("point", "lo", "hi")}
    return split


def prospective_run(directory: Path) -> dict[str, Any]:
    receipt: dict[str, Any] = json.loads((directory / "receipt.json").read_text(encoding="utf-8"))
    design = parse_design(receipt)
    evidence = load_events(directory / "events.jsonl", design)
    queries = {query.qid: query for query in load_queries(REPO / receipt["gold"])}
    budgets = {cell["cell_id"]: cell["reads"] for cell in receipt["cells"]}
    episodes: dict[tuple[str, str], Episode] = {}
    with (directory / "events.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if '"event": "finished"' not in line:
                continue
            row = json.loads(line)
            query = queries[row["qid"]]
            episodes[row["cell_id"], row["qid"]] = episode(
                row["success"], row["answer"], set(query.relevant), row["trace"], row["reads"], budgets[row["cell_id"]],
                query.text, row["relevant_shard_read"])
    qids = design.ids
    cues = {qid: query_cue(queries[qid].text, set(queries[qid].relevant)) for qid in qids}
    ungrounded_gold = [qid for (_cell, qid), row in episodes.items() if row.credited and not row.scored]
    cells = {cell: {"successes": {scoring: sum(getattr(episodes[cell, qid], scoring) for qid in qids) for scoring in SCORINGS},
                    **budget_use([episodes[cell, qid] for qid in qids]),
                    **shard_access([episodes[cell, qid] for qid in qids])} for cell in budgets}
    paired = []
    boundary: list[dict[str, Any]] = []
    for contrast in design.contrasts:
        scored = compare(contrast, design, evidence)
        treatment = [float(episodes[contrast.treatment, qid].credited) for qid in qids]
        reference = [float(episodes[contrast.reference, qid].credited) for qid in qids]
        credited = stats.paired_bootstrap_diff(treatment, reference, seed=SEED)
        row: dict[str, Any] = {
            "suite": contrast.suite, "treatment": contrast.treatment, "reference": contrast.reference,
            "success_diff": {"scored": scored["success_diff"],
                             "credited": {key: credited[key] for key in ("point", "lo", "hi", "n", "n_boot")}}}
        rule = scored.get("fixed_rule")
        if isinstance(rule, dict):
            observed = (sum(treatment) - sum(reference)) / len(qids) >= HELP_DELTA
            row["fixed_rule"] = {**rule, "credited_delta_ge_point_10": observed}
            boundary.append(row["fixed_rule"])
        if contrast.suite == "boundary" and ".sharded.native." in contrast.treatment:
            row["by_query_cue"] = cue_split(contrast.treatment, contrast.reference, episodes, cues)
        paired.append(row)
    agreement = {"cells": len(boundary),
                 "scored": sum(rule["predicts_help"] == rule["observed_delta_ge_point_10"] for rule in boundary),
                 "credited": sum(rule["predicts_help"] == rule["credited_delta_ge_point_10"] for rule in boundary)}
    query_cues = {"queries": {cue: sum(found == cue for found in cues.values()) for cue in CUES},
                  "ungrounded_gold_answers": {cue: sum(cues[qid] == cue for qid in ungrounded_gold) for cue in CUES}}
    return {"corpus": receipt["corpus"], "freeze_commit": receipt["freeze_commit"], "queries": len(qids),
            "cells": cells, "paired": paired, "fixed_rule_agreement": agreement, "query_cues": query_cues}


def main() -> None:
    runs = [Path(arg) for arg in sys.argv[1:]] or list(AGENT_RUNS)
    print(json.dumps({
        "scope": "Post hoc recount of retained traces; outside the frozen revision protocol. No model call.",
        "credited": "scored success, or an ANSWER naming a gold file that the harness marked ungrounded",
        "original_17_corpora": original_corpora(),
        "gpt5_capability_traces": gpt5_capability(),
        "prospective": {run.name: prospective_run(run) for run in runs},
    }, indent=1))


if __name__ == "__main__":
    main()

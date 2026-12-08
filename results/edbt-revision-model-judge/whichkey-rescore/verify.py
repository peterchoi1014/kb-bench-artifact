#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: python3 -B verify.py. The packaged copy of the report (it carries a "packaging" note)
# is checked against the archive; the source-machine report is checked against its recorded inputs.
"""Verify the report's arithmetic and picks, then its labels, maps and inputs where they exist."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Final

OUT: Final = Path(__file__).resolve().parent
ROOT: Final = OUT.parents[2]
JUDGE2: Final = OUT.parent / "judge-2"
HUMAN: Final = ROOT / "results/edbt-revision-human-annotator"
SOURCE_TREES: Final = {
    "<scratch>/whichkey-judge-rescore/src/": ROOT,
    "<scratch>/whichkey-judge2-rescore/submissions/": JUDGE2 / "submissions",
    "<scratch>/whichkey-sub3-rescore/submissions/": HUMAN / "submissions",
}
KEYS: Final = ("directory", "semantic", "lexical")


def near(a: float, b: float) -> None:
    assert math.isfinite(a) and math.isfinite(b)
    assert abs(a - b) < 1e-9, (a, b)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_selection(selection: dict[str, Any], metrics: dict[str, Any]) -> None:
    raw = min(KEYS, key=lambda k: (metrics[k]["predicted_tax"], k))
    corrected = min(KEYS, key=lambda k: (
        metrics[k]["corrected_score"], metrics[k]["predicted_tax"], k))
    oracle = min(KEYS, key=lambda k: (metrics[k]["measured_tax"], k))
    assert selection["raw"] == raw
    assert selection["corrected"] == corrected
    assert selection["oracle"] == oracle
    near(selection["raw_regret"],
         metrics[raw]["measured_tax"] - metrics[oracle]["measured_tax"])
    near(selection["corrected_regret"],
         metrics[corrected]["measured_tax"] - metrics[oracle]["measured_tax"])


def check_runs(report: dict[str, Any]) -> tuple[int, int]:
    """Recompute only report arithmetic from saved query-level measurements."""
    assert len(report["corpora"]) == 5
    assert len(report["unchanged"]) == 4
    for stage in report["commands"]:
        assert len(stage["runs"]) == 5
        assert all(r["returncode"] == 0 for r in stage["runs"])
    checked_cells = 0
    checked_queries = 0
    for corpus in report["corpora"].values():
        original, judge = corpus["original_run"], corpus["judge_run"]
        assert original["input_manifest_sha256"] == judge["input_manifest_sha256"]
        assert original["snapshot_commit"] == judge["snapshot_commit"]
        assert original["commit_matches"] and judge["commit_matches"]
        assert original["embedding"]["revision"] == judge["embedding"]["revision"]
        assert original["embedding"]["device"] == judge["embedding"]["device"] == "cpu"
        assert original["embedding"]["cache_sha256"] == judge["embedding"]["cache_sha256"]
        for run in (original, judge):
            for key in KEYS:
                record = run["keys"][key]
                assert record["full_frozen_map_matches"]
                assert not record["reclustered"]
                for topk, cell in record["cells"].items():
                    rows = record["per_query"][topk]
                    assert cell["n"] == len(rows)
                    assert cell["n"] == run["query_count"]
                    n = len(rows)
                    beta = sum(r["beta"] for r in rows) / n
                    pred = sum(r["r_hat"] for r in rows) / n
                    measured = sum(r["recall_routed"] for r in rows) / n
                    c_values = []
                    for row in rows:
                        near(row["r_hat"], row["beta"] * row["rho"])
                        counts = row["shard_counts"]
                        total = sum(counts.values())
                        entropy = -sum(v / total * math.log(v / total) for v in counts.values())
                        c_values.append(1 - entropy / math.log(record["K"]))
                    near(cell["predicted_tax"], 100 * (beta - pred))
                    near(cell["measured_tax"], 100 * (beta - measured))
                    near(cell["C_macro"], sum(c_values) / n)
                    checked_cells += 1
                    checked_queries += n
                near(record["predicted_tax"], sum(
                    c["predicted_tax"] for c in record["cells"].values()) / 3)
                near(record["measured_tax"], sum(
                    c["measured_tax"] for c in record["cells"].values()) / 3)
                near(record["corrected_score"], record["predicted_tax"] * (1 - record["C"]))
            check_selection(run["selection"], run["keys"])
    selections = [x["judge_run"]["selection"] for x in report["corpora"].values()]
    for scope, values in (
        ("rescorable", selections),
        ("nine_corpora", selections + [x["selection"] for x in report["unchanged"].values()]),
    ):
        assert report["counts"][scope]["n"] == len(values)
        assert report["counts"][scope]["raw_equals_oracle"] == sum(
            x["raw"] == x["oracle"] for x in values)
        assert report["counts"][scope]["corrected_equals_oracle"] == sum(
            x["corrected"] == x["oracle"] for x in values)
    originals = ([x["original_run"]["selection"] for x in report["corpora"].values()]
                 + [x["selection"] for x in report["unchanged"].values()])
    assert sum(x["raw"] == x["oracle"] for x in originals) == 8
    assert sum(x["corrected"] == x["oracle"] for x in originals) == 9
    return checked_cells, checked_queries


def archived(recorded: str) -> Path:
    for prefix, base in SOURCE_TREES.items():
        if recorded.startswith(prefix):
            return base / recorded.removeprefix(prefix)
    raise AssertionError(recorded)


def check_carried(report: dict[str, Any]) -> int:
    with (ROOT / "kb_bench" / "data" / "whichkey-widened.csv").open(encoding="utf-8", newline="") as handle:
        frozen = list(csv.DictReader(handle))
    cells = 0
    for corpus in report["unchanged"].values():
        tag = corpus["cells"][0]["corpus"]
        assert corpus["cells"] == [row for row in frozen if row["corpus"] == tag]
        for key in KEYS:
            rows = [row for row in corpus["cells"] if row["key"] == key]
            assert len(rows) == 3
            record = corpus["keys"][key]
            near(record["predicted_tax"], sum(float(row["predicted_tax"]) for row in rows) / 3)
            near(record["measured_tax"], sum(float(row["measured_tax"]) for row in rows) / 3)
            near(record["corrected_score"], record["predicted_tax"] * (1 - record["C"]))
        check_selection(corpus["selection"], corpus["keys"])
        cells += len(corpus["cells"])
    return cells


def check_archive(report: dict[str, Any]) -> int:
    sys.path.insert(0, str(ROOT))
    from kb_bench.human_eval.agreement import load_labels

    files = 0
    for name, corpus in report["corpora"].items():
        original = corpus["original_run"]
        audit = report["label_audit"]["corpora"][name]
        gold_path = archived(original["gold_path"])
        assert digest(gold_path) == original["gold_sha256"]
        authored = {q["id"]: q for q in json.loads(gold_path.read_text())["queries"]}
        submitted = load_labels(
            archived(audit["submission"]), {q["id"]: q["query"] for q in audit["queries"]}, multi=True)
        assert len(audit["queries"]) == len(authored) == len(submitted) == 24
        for query in audit["queries"]:
            assert query["query"] == authored[query["id"]]["query"]
            assert query["original_relevant"] == authored[query["id"]]["relevant"]
            assert set(query["judge_relevant"]) == submitted[query["id"]]
        files += 2
        for key in ("semantic", "lexical"):
            record = original["keys"][key]
            assert digest(archived(record["frozen_map_path"])) == record["frozen_map_sha256"]
            files += 1
    return files


def check_source_machine(report: dict[str, Any], path: Path, cells: int, queries: int) -> None:
    for item in report["inputs"]:
        assert digest(Path(item["path"])) == item["sha256"]
    for audit in report["label_audit"]["corpora"].values():
        actual_gold = json.loads(Path(audit["alternate_gold"]).read_text())
        assert len(actual_gold["queries"]) == 24
        expected = {q["id"]: q for q in audit["queries"]}
        for q in actual_gold["queries"]:
            assert q["query"] == expected[q["id"]]["query"]
            assert q["relevant"] == expected[q["id"]]["judge_relevant"]
    integrity = report["repository_integrity"]
    before = json.loads((OUT / "repository-before.json").read_text())
    after = json.loads((OUT / "repository-after.json").read_text())
    bmap = {x["path"]: x for x in before["files"]}
    amap = {x["path"]: x for x in after["files"]}
    assert sorted(set(amap) - set(bmap)) == sorted(integrity["delta"]["added"])
    assert sorted(set(bmap) - set(amap)) == sorted(integrity["delta"]["removed"])
    changed = [p for p in set(amap) & set(bmap) if amap[p] != bmap[p]]
    assert sorted(changed) == sorted(x["path"] for x in integrity["delta"]["modified"])
    assert not any(p.startswith(".git/") or "/.cache/" in p for p in changed)
    repository_unchanged = integrity["status_matches"] and integrity["all_file_metadata_matches"]
    scripts = list(OUT.glob("*.py"))
    for script in scripts:
        compile(script.read_text(), str(script), "exec")
    report["verification"] = {
        "command": [sys.executable, "-B", str(Path(__file__).resolve())],
        "passed": repository_unchanged, "measurement_passed": True,
        "repository_globally_unchanged": repository_unchanged,
        "cells_checked": cells, "query_cells_checked": queries,
        "hashed_inputs_checked": len(report["inputs"]), "scripts_syntax_checked": len(scripts),
        "checks": ["input hashes", "original/judge corpus and embedding equality",
                   "query identity and relevant-set substitution", "full frozen-map equality",
                   "per-query and per-cell arithmetic", "picks and regret", "development counts",
                   "all command return codes", "source repository file metadata and status"] }
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("VERIFIED " + json.dumps(report["verification"]), flush=True)
    if not repository_unchanged:
        sys.exit(1)


def packaged_summary(report: dict[str, Any], cells: int, queries: int) -> dict[str, Any]:
    return {
        "cells_checked": cells, "query_cells_checked": queries,
        "archive_files_checked": check_archive(report),
        "carried_cells_checked": check_carried(report),
        "nine_corpora": report["counts"]["nine_corpora"],
        "not_checked": "recorded source-machine inputs; rankings need the pinned corpora and embeddings",
    }


def main() -> None:
    path = OUT / "whichkey-judge-rescore.json"
    report = json.loads(path.read_text())
    cells, queries = check_runs(report)
    if "packaging" not in report:
        check_source_machine(report, path, cells, queries)
        return
    print("PACKAGED_VERIFIED " + json.dumps(packaged_summary(report, cells, queries)), flush=True)
    second = json.loads((JUDGE2 / "whichkey-judge2-rescore.json").read_text())
    print("PACKAGED_VERIFIED_JUDGE2 " + json.dumps(packaged_summary(second, *check_runs(second))), flush=True)
    third = json.loads((HUMAN / "whichkey-human-rescore.json").read_text())
    print("PACKAGED_VERIFIED_HUMAN " + json.dumps(packaged_summary(third, *check_runs(third))), flush=True)


if __name__ == "__main__":
    main()

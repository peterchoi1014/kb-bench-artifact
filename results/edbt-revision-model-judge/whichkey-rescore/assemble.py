#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: supplied kb-bench Python -B assemble.py, after both measurement stages.
"""Assemble measured comparisons, retained references, input hashes and a concise report."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Final

OUT: Final = Path(__file__).resolve().parent
SRC: Final = OUT / "src"
NAMES: Final = ("react", "django", "kubernetes", "githubdocs", "hugodocs")
TAGS: Final = {"kubernetes": "k8s", "githubdocs": "githubdocs",
              "react": "react", "django": "django", "hugodocs": "hugodocs"}
UNCHANGED: Final = {
    "flink": "flink-java", "go-ethereum": "goeth-go",
    "thredds": "thredds-java", "juju": "juju-go",
}
KEYS: Final = ("directory", "semantic", "lexical")


def main() -> None:
    """Compute summaries from recorded measurements; do not infer missing results."""
    setup = json.loads((OUT / "setup.json").read_text())
    result = {"setup": setup, "command": [sys.executable, "-B", str(Path(__file__).resolve())],
              "corpora": {}, "unchanged": {}, "inputs": [],
              "selection_rule": "Means over topk={1,2,3}. Raw: (predicted_tax,key). "
                                "Corrected: (predicted_tax*(1-C),predicted_tax,key). "
                                "Oracle: (measured_tax,key).",
              "failed_attempt": "Missing refs/main prevented default loading; resolved the prescribed revision explicitly."}
    with (SRC / "kb_bench/data/whichkey-widened.csv").open(newline="") as handle:
        retained = list(csv.DictReader(handle))
    table_text = (SRC / "paper/edbt/tables/whichkey-table.tex").read_text()
    table = {}
    for line in table_text.splitlines():
        columns = [c.strip() for c in line.split("&")]
        if len(columns) == 6 and re.fullmatch(r"-?\d+\.\d+", columns[1]):
            table[columns[0]] = {
                "tax": dict(zip(KEYS, map(float, columns[1:4]))),
                "corrected": columns[4].split("~")[0], "oracle": columns[5].split()[0],
                "literal_row": line}
    baseline_lines = []
    mismatch_lines = []
    metric_lines = []
    pick_lines = []
    corpora = {}
    unchanged_corpora = {}
    inputs = []
    for name in NAMES:
        original = json.loads((OUT / "runs" / f"{name}-original.json").read_text())
        judge = json.loads((OUT / "runs" / f"{name}-judge.json").read_text())
        display = "github-docs" if name == "githubdocs" else name
        comparison = {"keys": {}, "selection_changes": {}, "table_reference": table[display]}
        mismatches = []
        for key in KEYS:
            a, b = original["keys"][key], judge["keys"][key]
            references = [r for r in retained if r["corpus"] == TAGS[name] and r["key"] == key]
            ref_pred = sum(float(r["predicted_tax"]) for r in references) / len(references)
            ref_meas = sum(float(r["measured_tax"]) for r in references) / len(references)
            ref_c = float(references[0]["C"])
            comparison["keys"][key] = {
                "original": {f: a[f] for f in ("predicted_tax", "measured_tax", "C", "corrected_score")},
                "judge": {f: b[f] for f in ("predicted_tax", "measured_tax", "C", "corrected_score")},
                "delta": {f: b[f] - a[f] for f in ("predicted_tax", "measured_tax", "C", "corrected_score")},
                "retained": {"predicted_tax": ref_pred, "measured_tax": ref_meas, "C": ref_c},
                "table_tax_matches": round(a["measured_tax"], 1) == table[display]["tax"][key],
                "literal_cells": references,
            }
            mismatches.extend({"key": key, **c} for c in a["retained_cell_comparison"]
                              if not c["matches_at_retained_precision"])
            metric_lines.append(f"| {display} | {key} | {a['predicted_tax']:.4f} / "
                                f"{b['predicted_tax']:.4f} | {a['measured_tax']:.4f} / "
                                f"{b['measured_tax']:.4f} | {a['C']:.6f} / {b['C']:.6f} |")
        selection = original["selection"]
        new_selection = judge["selection"]
        for field in ("raw", "corrected", "oracle"):
            comparison["selection_changes"][field] = {
                "original": selection[field], "judge": new_selection[field],
                "changes": selection[field] != new_selection[field]}
        comparison["retained_cell_mismatches"] = mismatches
        comparison["table_all_tax_matches"] = all(
            x["table_tax_matches"] for x in comparison["keys"].values())
        comparison["baseline_table_pick_matches"] = (
            selection["corrected"][:3] == table[display]["corrected"]
            and selection["oracle"][:3] == table[display]["oracle"])
        retained_keys = {k: comparison["keys"][k]["retained"] for k in KEYS}
        retained_raw = min(KEYS, key=lambda k: (retained_keys[k]["predicted_tax"], k))
        comparison["baseline_raw_pick_matches_retained"] = selection["raw"] == retained_raw
        for m in mismatches:
            mismatch_lines.append(f"- {display} {m['key']} at topk={m['topk']}: "
                                  f"{m['field']} retained `{m['retained_text']}`, "
                                  f"run `{m['actual']}` (delta `{m['delta']}`).")
        original["harness_path"] = str(OUT / "attempts/baseline/measure.py")
        original["harness_sha256"] = hashlib.sha256(
            (OUT / "attempts/baseline/measure.py").read_bytes()).hexdigest()
        judge["harness_path"] = str(OUT / "measure.py")
        judge["harness_sha256"] = hashlib.sha256((OUT / "measure.py").read_bytes()).hexdigest()
        corpora[name] = {"original_run": original, "judge_run": judge,
                                   "comparison": comparison, "excluded": False}
        baseline_lines.append(f"| {display} | "
                              f"{'match' if comparison['table_all_tax_matches'] else 'MISMATCH'} | "
                              f"{'match' if comparison['baseline_table_pick_matches'] else 'MISMATCH'} | "
                              f"{len(mismatches)} |")
        pick_lines.append(f"| {display} | {selection['raw']} / {new_selection['raw']} | "
                          f"{selection['corrected']} / {new_selection['corrected']} | "
                          f"{selection['oracle']} / {new_selection['oracle']} | "
                          f"{new_selection['raw_regret']:.4f} / "
                          f"{new_selection['corrected_regret']:.4f} |")
    for display, tag in UNCHANGED.items():
        by_key = defaultdict(list)
        rows = [r for r in retained if r["corpus"] == tag]
        for row in rows:
            by_key[row["key"]].append(row)
        keys = {}
        for key, cells in by_key.items():
            p = sum(float(c["predicted_tax"]) for c in cells) / len(cells)
            m = sum(float(c["measured_tax"]) for c in cells) / len(cells)
            c = float(cells[0]["C"])
            keys[key] = {"predicted_tax": p, "measured_tax": m, "C": c,
                         "corrected_score": p * (1 - c)}
        raw = min(KEYS, key=lambda k: (keys[k]["predicted_tax"], k))
        corrected = min(KEYS, key=lambda k: (
            keys[k]["corrected_score"], keys[k]["predicted_tax"], k))
        oracle = min(KEYS, key=lambda k: (keys[k]["measured_tax"], k))
        unchanged_corpora[display] = {
            "reason": "Single-target developer-docstring CodeSearchNet gold; no matching judge sets.",
            "gold": f"kb_bench/gold/codesearchnet_{tag}.json",
            "origin": "Retained whichkey-widened.csv; not rerun.", "cells": rows, "keys": keys,
            "selection": {"raw": raw, "corrected": corrected, "oracle": oracle,
                          "raw_regret": keys[raw]["measured_tax"] - keys[oracle]["measured_tax"],
                          "corrected_regret": keys[corrected]["measured_tax"] - keys[oracle]["measured_tax"]}}
    measured = [x["judge_run"]["selection"] for x in corpora.values()]
    unchanged = [x["selection"] for x in unchanged_corpora.values()]
    result["counts"] = {
        "rescorable": {"n": len(measured),
                      "raw_equals_oracle": sum(s["raw"] == s["oracle"] for s in measured),
                      "corrected_equals_oracle": sum(s["corrected"] == s["oracle"] for s in measured)},
        "nine_corpora": {"n": len(measured + unchanged),
                        "raw_equals_oracle": sum(s["raw"] == s["oracle"] for s in measured + unchanged),
                        "corrected_equals_oracle": sum(
                            s["corrected"] == s["oracle"] for s in measured + unchanged)}}
    result["label_audit"] = json.loads((OUT / "label-audit.json").read_text())
    result["diagnostics"] = json.loads((OUT / "diagnostics.json").read_text())
    result["commands"] = [json.loads((OUT / f"commands-{mode}.json").read_text())
                          for mode in ("original", "judge")]
    result["failed_commands"] = json.loads(
        (OUT / "attempts/unpinned/commands-original.json").read_text())
    before = json.loads((OUT / "repository-before.json").read_text())
    after = json.loads((OUT / "repository-after.json").read_text())
    result["repository_integrity"] = {
        "status_command": setup["status_command"], "status_before": setup["status_before"],
        "status_after": after["status"], "status_matches": setup["status_before"] == after["status"],
        "manifest_before_sha256": before["manifest_sha256"],
        "manifest_after_sha256": after["manifest_sha256"],
        "all_file_metadata_matches": before["files"] == after["files"],
        "files_checked": len(before["files"]), "delta": json.loads((OUT / "repository-delta.json").read_text())}
    paths = list((SRC / "kb_bench/gold").glob("*.json"))
    paths += list((SRC / "kb_bench").glob("*.py"))
    paths += list((SRC / "kb_bench/data").glob("*content-shards*.json"))
    paths += [SRC / "kb_bench/data/whichkey-predictor.csv",
              SRC / "kb_bench/data/whichkey-widened.csv",
              SRC / "kb_bench/data/githubdocs-fifth-corpus-cells.csv",
              SRC / "kb_bench/data/hugodocs-fourth-corpus-cells.csv",
              SRC / "paper/edbt/tables/whichkey-table.tex", SRC / "paper/edbt/main.tex",
              SRC / "paper/edbt/figures/build_paper_assets.py",
              SRC / "results/edbt-revision-model-judge/README.md"]
    paths += list((OUT / "references").glob("*"))
    paths += list((OUT / "judge-gold").glob("*.json"))
    paths += list((SRC / "results/edbt-revision-model-judge/submissions").glob("*multitarget*.csv"))
    paths += [p for p in (OUT / "hf-home/hub/models--BAAI--bge-small-en-v1.5/snapshots/"
                          "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a").rglob("*") if p.is_file()]
    paths += list(OUT.glob("*.py"))
    paths += [OUT / "attempts/baseline/measure.py", OUT / "attempts/unpinned/measure.py",
              OUT / "setup.json", OUT / "pyrightconfig.json",
              OUT / "label-audit.json", OUT / "diagnostics.json", OUT / "repository-delta.json",
              OUT / "repository-before.json", OUT / "repository-after.json"]
    for path in sorted(set(paths)):
        inputs.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                 "size_bytes": path.stat().st_size})
    result["limitations"] = [
        "Model-judge labels are unadjudicated; this measures sensitivity, not human agreement.",
        "GitHub Docs and HugoDocs retain their 24 original single-target queries and replace "
        "only their 24 multi-target sets; their reported means cover 48 queries.",
        "The four external-gold corpora are carried forward from retained cells and not rerun.",
        "Retained concentration and tax cells have rounded precision. All literal mismatches, "
        "including nominal K differences, are retained without tuning.",
        "The successful model loader explicitly pins the cached revision; default unpinned "
        "loading is not possible offline because refs/main is missing.",
        "The caption specifies corrected ties by raw tax; the frozen selector code ties by key "
        "name. This measurement follows the caption. Both tie conventions select directory "
        "on the four unchanged corpora; measured five-corpus selections have no corrected ties.",
        "Repository-wide unchanged verification failed: unrelated grounding-sensitivity files appeared and artifact/make_artifact.sh changed; git files, caches and measurement inputs were unchanged.",
        f"Harness diagnostics: {result['diagnostics']['summary']['errorCount']} errors and "
        f"{result['diagnostics']['summary']['warningCount']} warnings; warnings are unsuppressed "
        "and chiefly concern untyped JSON/repository interfaces."
    ]
    result["skipped_corpora"] = []
    result["corpora"] = corpora
    result["unchanged"] = unchanged_corpora
    result["inputs"] = inputs
    (OUT / "whichkey-judge-rescore.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    counts = result["counts"]
    notes = [
        "# Which-key model-judge rescore",
        "",
        f"Exported HEAD `{setup['exported_commit']}`; original baselines ran first using frozen maps.",
        "Unchanged helpers compute predicted tax `100*(beta-beta*rho)`, measured tax "
        "`100*(beta-recall_routed)`, and macro entropy C with nominal K; Table 7 means average "
        "routing budgets 1, 2, and 3. Picks follow the paper's corrected tie rule.",
        "",
        "Query IDs/text stay identical; submitted sets are trimmed and deduplicated. "
        "Empty/wholly absent sets follow the helper's skip rule; partly absent paths stay in recall "
        "denominators. Actual empty sets: "
        f"{sum(x['empty_count'] for x in result['label_audit']['corpora'].values())}; "
        "queries with corpus-absent paths: "
        f"{sum(x['absent_path_queries'] for x in result['label_audit']['corpora'].values())}.",
        "",
        "Values below are **original run / judge run**; tax and regret are recall percentage points.",
        "",
        "| Corpus | Key | Predicted tax O / J | Measured tax O / J | C O / J |",
        "|---|---|---:|---:|---:|", *metric_lines, "",
        "| Corpus | Raw O / J | Corrected O / J | Oracle O / J | Judge regret raw / corrected |",
        "|---|---|---|---|---:|", *pick_lines, "",
        f"Eligible-corpus counts under judge labels: raw {counts['rescorable']['raw_equals_oracle']}/5, "
        f"corrected {counts['rescorable']['corrected_equals_oracle']}/5. Combined with the four "
        f"unchanged corpora: raw {counts['nine_corpora']['raw_equals_oracle']}/9, "
        f"corrected {counts['nine_corpora']['corrected_equals_oracle']}/9.",
        "",
        "| Corpus | Table 7 measured taxes | Table corrected/oracle | Retained cell field mismatches |",
        "|---|---|---|---:|", *baseline_lines, "",
        "Every mismatch is recorded with retained text, actual value, and signed delta in the JSON. "
        "Comparisons use the decimal precision literally retained in the CSV. No partitions, "
        "labels, or scoring constants were adjusted to obtain agreement.",
        "", *mismatch_lines,
        *["- " + text for text in result["limitations"]],
        "- Unchanged gold: `codesearchnet_{flink-java,goeth-go,thredds-java,juju-go}.json`.",
        "- Copied missing timing references: "
        "`results/edbt-revision-whichkey-timing/{NOTES.md,timing.py,semantic_timing.py}`; "
        "copied the shared model cache. Scoring code, gold, maps and submissions came from HEAD.",
        "- No web access, paid calls, package installation, reclustering, or source-repository writes.",
        f"- Repository status unchanged: {result['repository_integrity']['status_matches']}; "
        f"all {len(before['files'])} file/symlink metadata entries, including `.git` and caches, "
        f"unchanged: {result['repository_integrity']['all_file_metadata_matches']}.",
        "- Skipped corpora: none. JSON contains commands, outputs, environment, hashes and per-query data.",
        ""
    ]
    (OUT / "NOTES.md").write_text("\n".join(notes))
    print(json.dumps({"counts": counts, "baseline": baseline_lines, "picks": pick_lines}, indent=2))
    print("ASSEMBLY_DONE", flush=True)


if __name__ == "__main__":
    main()

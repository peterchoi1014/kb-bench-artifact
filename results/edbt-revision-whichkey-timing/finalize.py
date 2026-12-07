#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: <home>/.venvs/kb-bench/bin/python finalize.py
"""Validate every reported median and merge the evidence receipts."""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path


def main() -> None:
    """Require complete measured repetitions and unchanged read-only input bytes."""
    out = Path(__file__).resolve().parent
    result = json.loads((out / "whichkey-timing.json").read_text())
    before = json.loads((out / "integrity-before.json").read_text())
    after = json.loads((out / "integrity-after.json").read_text())
    assert after["bytes_unchanged"], after["changed_paths"]
    assert after["status_matches"]
    assert before["export_commit"] == after["export_commit"] == result["export_commit"]
    for corpus in result["corpora"].values():
        assert len(corpus["repetitions"]) == 3
        for step, median in corpus["medians_seconds"].items():
            values = [run["steps"][step]["seconds"] for run in corpus["repetitions"]]
            if median is None:
                assert all(value is None for value in values)
            else:
                assert all(value >= 0 and math.isfinite(value) for value in values)
                assert median == statistics.median(values)
        assert all(not run["embedding_cache_existed_before"] for run in corpus["repetitions"])
    result["sanity_check"] = json.loads((out / "sanity.json").read_text())
    result["input_integrity"] = {
        "git_status_before": before["git_status_short"],
        "git_status_after": after["git_status_short"],
        "bytes_unchanged": after["bytes_unchanged"],
        "status_matches": after["status_matches"],
        "changed_paths": after["changed_paths"],
        "manifest_entries": {name: len(entries) for name, entries in after["roots"].items()},
        "manifest_files": [str(out / "integrity-before.json"), str(out / "integrity-after.json")],
    }
    result["scripts_sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in out.glob("*.py")
    }
    result["commands"]["input_after"] = f"cd {out} && <home>/.venvs/kb-bench/bin/python integrity.py after"
    result["commands"]["final_validation"] = f"cd {out} && <home>/.venvs/kb-bench/bin/python finalize.py"
    diagnostic = json.loads((out / "diagnostics.json").read_text())
    result["diagnostics"] = {
        "command": "basedpyright --project pyrightconfig.json --outputjson",
        "summary": diagnostic["summary"],
        "output_path": str(out / "diagnostics.json"),
        "note": "Warnings retained for untyped repository interfaces and deliberate private-function instrumentation.",
        "syntax_check": "py_compile of five measurement scripts exited 0; bytecode under output/tmp",
    }
    result["validation"] = {
        "median_recomputed_from_raw": True, "three_repetitions_per_corpus": True,
        "finite_nonnegative_measured_times": True, "all_unmeasured_steps_null": True,
        "original_repository_and_snapshots_bytes_unchanged": True,
    }
    _ = (out / "whichkey-timing.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("FINAL_VALIDATION_PASS", flush=True)
    for name, corpus in result["corpora"].items():
        print(name, json.dumps(corpus["medians_seconds"], sort_keys=True))


if __name__ == "__main__":
    main()

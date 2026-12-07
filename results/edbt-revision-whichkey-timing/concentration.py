#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: <home>/.venvs/kb-bench/bin/python concentration.py
"""Time concentration with the nominal K used by the frozen-map predictor."""
from __future__ import annotations

import json
import statistics
from pathlib import Path
from dataclasses import asdict

from timing import Gold, counts_for, timed
import predictor


def main() -> None:
    """Keep original observed-K measurements and add nominal-K measurements."""
    out = Path(__file__).resolve().parent
    result = json.loads((out / "whichkey-timing.json").read_text())
    for name, corpus in result["corpora"].items():
        gold: Gold = json.loads(Path(corpus["gold_path"]).read_text())
        samples = []
        for run in corpus["repetitions"]:
            fresh = json.loads(Path(run["lexical_freeze_path"]).read_text())
            labels = fresh["file_to_shard"]
            nominal_K = int(fresh["K"])
            metric, step = timed(
                lambda: predictor.concentration(counts_for(labels, gold["queries"]), nominal_K)
            )
            run["steps"]["concentration_lexical_observed_K"] = run["steps"]["concentration_lexical"]
            run["concentrations"]["lexical_observed_K"] = run["concentrations"]["lexical"]
            run["steps"]["concentration_lexical"] = asdict(step)
            run["concentrations"]["lexical"] = metric
            for cell in run["cells"]["lexical"].values():
                cell["K"] = nominal_K
                cell["C_macro"] = metric["C_macro"]
            samples.append(step.seconds)
        corpus["medians_seconds"]["concentration_lexical_observed_K"] = corpus["medians_seconds"]["concentration_lexical"]
        corpus["medians_seconds"]["concentration_lexical"] = statistics.median(samples)
        print(f"NOMINAL_CONCENTRATION_DONE {name}", flush=True)
    result["protocol"]["concentration_followup"] = (
        "The initial lexical concentration used nonempty K. The repository uses nominal K. "
        "Three follow-up timings use each fresh frozen map's nominal K; original timings "
        "are retained as concentration_lexical_observed_K. Partitions were not changed."
    )
    result["commands"]["concentration_followup"] = (
        f"cd {out} && <home>/.venvs/kb-bench/bin/python concentration.py"
    )
    _ = (out / "whichkey-timing.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

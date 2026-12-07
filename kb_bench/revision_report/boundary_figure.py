#!/usr/bin/env python3
"""Plot the registered boundary contrasts from revision_analysis reports.

Usage: python3 kb_bench/revision_report/boundary_figure.py --run LABEL=ANALYSIS.json [--run ...] --out FILE.pdf
Needs matplotlib.
Each ANALYSIS.json is the stdout of `python3 -m kb_bench.revision_analysis RUN_DIR`.
"""
import argparse
import json
import re
from pathlib import Path
from typing import Any, NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RULE_K = 200
BUDGET = re.compile(r"\.r(\d+)\.")


class Contrast(NamedTuple):
    realized_k: int
    success_diff: float
    ci_low: float
    ci_high: float
    native_partition: bool


def boundary_by_budget(report: dict[str, Any]) -> dict[int, list[Contrast]]:
    series: dict[int, list[Contrast]] = {}
    for pair in report["paired"]:
        if pair["suite"] != "boundary":
            continue
        budget = BUDGET.search(pair["treatment"])
        if budget is None:
            raise SystemExit(f"no read budget in cell id: {pair['treatment']}")
        diff = pair["success_diff"]
        series.setdefault(int(budget[1]), []).append(Contrast(
            pair["fixed_rule"]["k"], diff["point"], diff["lo"], diff["hi"], ".sharded.native." in pair["treatment"]))
    return {budget: sorted(rows) for budget, rows in sorted(series.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, metavar="LABEL=ANALYSIS.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = [(label, json.loads(Path(path).read_text(encoding="utf-8"))[0])
            for label, path in (item.split("=", 1) for item in args.run)]
    fig, axes = plt.subplots(1, len(runs), figsize=(3.4, 1.85), sharey=True, squeeze=False)
    styles = {5: ("o", "#1f77b4", -0.012), 10: ("s", "#d62728", 0.012)}
    for axis, (label, report) in zip(axes[0], runs):
        for budget, rows in boundary_by_budget(report).items():
            marker, color, shift = styles.get(budget, ("^", "#555555", 0.0))
            xs = [row.realized_k * (1 + shift) for row in rows]
            ys = [row.success_diff for row in rows]
            errors = [[row.success_diff - row.ci_low for row in rows], [row.ci_high - row.success_diff for row in rows]]
            axis.errorbar(xs, ys, yerr=errors, fmt=marker, color=color, markersize=2.6, linewidth=0.7,
                          capsize=1.2, label=f"$R{{=}}{budget}$")
            for x, row in zip(xs, rows):
                if row.native_partition:
                    axis.plot([x], [row.success_diff], marker=marker, color=color, markersize=5.2,
                              fillstyle="none", linewidth=0)
        axis.axhline(0.0, color="black", linewidth=0.5)
        axis.axhline(0.10, color="gray", linewidth=0.5, linestyle=":")
        axis.axvline(RULE_K, color="gray", linewidth=0.6, linestyle="--")
        axis.set_xscale("log")
        axis.set_xticks([50, 100, 200, 500])
        axis.set_xticklabels(["50", "100", "200", "500"])
        axis.minorticks_off()
        axis.set_title(label, fontsize=7, pad=2)
        axis.set_xlabel("shard count $K$", fontsize=7, labelpad=1)
        axis.tick_params(labelsize=6, length=2, pad=1)
    axes[0][0].set_ylabel("sharded $-$ monolithic\nagent success", fontsize=7, labelpad=1)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=6, frameon=False, loc="upper right", ncol=len(labels),
               handletextpad=0.2, columnspacing=0.8, borderaxespad=0.1)
    fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0, 1, 0.93))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)


if __name__ == "__main__":
    main()

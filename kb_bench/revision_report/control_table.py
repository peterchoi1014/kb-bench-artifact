#!/usr/bin/env python3
"""Write the revision control table from revision_analysis reports.

Usage: python3 kb_bench/revision_report/control_table.py --run LABEL=ANALYSIS.json [--run ...] --out FILE.tex
Every row is a registered paired contrast in agent success at R=10; seeded controls show the range
of the three seeds' point estimates. Missing contrasts fail the build.
"""
import argparse
import json
from pathlib import Path
from typing import Any

Report = dict[str, Any]


def contrasts(report: Report, suite: str, treatment: str, reference: str) -> list[dict[str, Any]]:
    found = [pair for pair in report["paired"]
             if pair["suite"] == suite and treatment in pair["treatment"] and reference in pair["reference"]]
    if not found:
        raise SystemExit(f"no registered contrast: {suite} {treatment!r} vs {reference!r}")
    return found


def signed(value: float) -> str:
    text = f"{value:+.2f}".replace("0.", ".")
    return text.replace("+", "{+}").replace("-", "{-}")


def single(report: Report, suite: str, treatment: str, reference: str) -> str:
    (pair,) = contrasts(report, suite, treatment, reference)
    diff = pair["success_diff"]
    return f"${signed(diff['point'])}$\\,{{\\scriptsize[${signed(diff['lo'])},{signed(diff['hi'])}$]}}"


def seed_range(report: Report, suite: str, treatment: str, reference: str) -> str:
    points = sorted(pair["success_diff"]["point"] for pair in contrasts(report, suite, treatment, reference))
    if len(points) != 3:
        raise SystemExit(f"expected three seeds for {suite} {treatment!r}, found {len(points)}")
    return f"${signed(points[0])}$ to ${signed(points[-1])}$"


CURRENT, NATIVE, K200 = ".current.natural.", ".sharded.native.k0", ".sharded.contiguous.k200"
ROWS = (
    ("\\emph{Display: complete $-$ historical}", None),
    ("\\quad flat manifest", (single, "visibility", ".monolithic.", ".legacy")),
    ("\\quad native directories", (single, "visibility", NATIVE, ".legacy")),
    ("\\quad $K{=}100$", (single, "visibility", ".contiguous.k100.", ".legacy")),
    ("\\quad $K{=}200$", (single, "visibility", ".contiguous.k200.", ".legacy")),
    ("\\quad $K{=}500$", (single, "visibility", ".contiguous.k500.", ".legacy")),
    ("\\quad $K{=}680$", (single, "visibility", ".contiguous.k680.", ".legacy")),
    ("\\emph{Partition at $K{=}200$, vs.\\ contiguous}", None),
    ("\\quad shuffled (3 seeds)", (seed_range, "controls", ".sharded.shuffled.k200.", K200)),
    ("\\quad skewed (3 seeds)", (seed_range, "controls", ".sharded.skewed.k200.", K200)),
    ("\\emph{Shuffled flat manifest $-$ native sharding}", None),
    ("\\quad 3 seeds", (seed_range, "flat-order", ".shuffle.s", NATIVE)),
    ("\\emph{Size at $K{=}100$: sharded $-$ flat}", None),
    ("\\quad $N{=}256$", (single, "size", "n256.sharded.", "n256.monolithic.")),
    ("\\quad $N{=}512$", (single, "size", "n512.sharded.", "n512.monolithic.")),
    ("\\quad $N{=}1024$", (single, "size", "n1024.sharded.", "n1024.monolithic.")),
    ("\\emph{Descriptions, vs.\\ basenames}", None),
    ("\\quad native, names only", (single, "descriptions", NATIVE + ".names.natural.", NATIVE + CURRENT)),
    ("\\quad native, content terms", (single, "descriptions", NATIVE + ".terms.natural.", NATIVE + CURRENT)),
    ("\\quad $K{=}200$, names only", (single, "descriptions", K200 + ".names.natural.", K200 + CURRENT)),
    ("\\quad $K{=}200$, content terms", (single, "descriptions", K200 + ".terms.natural.", K200 + CURRENT)),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, metavar="LABEL=ANALYSIS.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = [(label, json.loads(Path(path).read_text(encoding="utf-8"))[0])
            for label, path in (item.split("=", 1) for item in args.run)]
    lines = ["\\begin{tabular}{@{}l" + "r" * len(runs) + "@{}}", "\\toprule",
             "contrast & " + " & ".join(f"{label} ($n{{=}}{next(iter(report['cells'].values()))['n']}$)"
                                        for label, report in runs) + " \\\\", "\\midrule"]
    for label, spec in ROWS:
        if spec is None:
            lines.append(f"\\multicolumn{{{len(runs) + 1}}}{{@{{}}l}}{{{label}}} \\\\")
            continue
        render, suite, treatment, reference = spec
        lines.append(label + " & " + " & ".join(render(report, suite, treatment, reference) for _, report in runs) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Plot the read-recall frontier for the read-budget-aware retrieval paper (§5.2).

Reads the sweep rows of `data/read-cost.csv` (emitted by `bench.py --read-cost --read-csv`)
and renders two panels:
  (A) mean reads/query vs read budget B — sharded dominates monolithic (fewer reads, every B).
  (B) relevance-per-read (Recall@10 / mean total reads) vs read budget B — sharded strictly higher.

Benchmark-only dependency (matplotlib); not imported by the stdlib core. Run with the
kb-bench venv:  ~/.venvs/kb-bench/bin/python kb_bench/plot_frontier.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CSV = HERE / "data" / "read-cost.csv"
OUT = HERE / "assets" / "read-recall-frontier.png"


def load_sweep(csv_path: Path):
    rows = []
    with csv_path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["section"] == "sweep":
                rows.append(r)
    rows.sort(key=lambda r: int(r["budget"]))
    budgets = [int(r["budget"]) // 1024 for r in rows]  # KB
    mono = [float(r["mono_total_reads"]) for r in rows]
    shard = [float(r["sharded_total_reads"]) for r in rows]
    recall = [float(r["recall_at_k"]) for r in rows]
    return budgets, mono, shard, recall


def main() -> int:
    if not CSV.exists():
        print(f"missing {CSV} — run: bench.py --read-cost --read-csv {CSV}", file=sys.stderr)
        return 1
    budgets, mono, shard, recall = load_sweep(CSV)
    rpr_mono = [rc / m for rc, m in zip(recall, mono)]
    rpr_shard = [rc / s for rc, s in zip(recall, shard)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.plot(budgets, mono, "o-", color="#c0392b", label="monolithic manifest")
    ax1.plot(budgets, shard, "s-", color="#27ae60", label="sharded (Tier 0)")
    ax1.fill_between(budgets, shard, mono, color="#27ae60", alpha=0.10)
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(budgets)
    ax1.set_xticklabels([str(b) for b in budgets])
    ax1.set_xlabel("read budget B (KB / read)")
    ax1.set_ylabel("mean reads / query (lower is better)")
    ax1.set_title("(A) Sharding dominates at every budget\n(same recall, strictly fewer reads)")
    ax1.legend(frameon=False)
    ax1.grid(True, alpha=0.25)

    ax2.plot(budgets, rpr_mono, "o-", color="#c0392b", label="monolithic manifest")
    ax2.plot(budgets, rpr_shard, "s-", color="#27ae60", label="sharded (Tier 0)")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(budgets)
    ax2.set_xticklabels([str(b) for b in budgets])
    ax2.set_xlabel("read budget B (KB / read)")
    ax2.set_ylabel("relevance per read  (Recall@10 / reads)")
    ax2.set_title("(B) Relevance-per-read frontier\n(sharded ~2.4\u00d7 at 20 KB)")
    ax2.legend(frameon=False)
    ax2.grid(True, alpha=0.25)

    fig.suptitle(
        "Read\u2013recall frontier \u2014 personal vault (n=52, Recall@10=0.737 across regimes)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150)
    print(f"wrote {OUT}  ({OUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

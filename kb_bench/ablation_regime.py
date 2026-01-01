#!/usr/bin/env python3
"""Trivial-baseline ablation of the whether-to-shard rule (paper/edbt Table~\\ref{tab:ablation}).

Reproduces the corpus-level decision-match of the rule R=(flat_reads>5 and K<200) against size-only
baselines, from the frozen gpt-4.1 Table 2 (data/regime-predictor-k17.csv). Deterministic, stdlib.
    python3 kb_bench/ablation_regime.py
"""
from __future__ import annotations
import csv
from pathlib import Path

CSV = Path(__file__).resolve().parent / "data" / "regime-predictor-k17.csv"
HELP, KMAX = 0.10, 200


def load_corpora() -> dict:
    rows: dict = {}
    with open(CSV) as f:
        for r in csv.DictReader(f):
            rows.setdefault(r["corpus"], []).append(r)
    out: dict = {}
    for corpus, rs in rows.items():
        advs = [float(x["adv"]) for x in rs]
        r0 = rs[0]
        out[corpus] = {"flat": int(r0["flat_reads"]), "K": int(r0["K"]),
                       "files": int(r0["n_files"]),
                       "help": 1 if sum(advs) / len(advs) >= HELP else 0}
    return out


def main() -> int:
    corp = load_corpora()
    names = sorted(corp)
    rule = lambda c: 1 if (c["flat"] > 5 and c["K"] < KMAX) else 0
    a1 = lambda c: 1 if c["flat"] > 5 else 0
    match = lambda pred: sum(1 for c in names if pred(corp[c]) == corp[c]["help"])
    n_star = max({corp[c]["files"] for c in names},
                 key=lambda N: sum(1 for c in names
                                   if (1 if corp[c]["files"] > N else 0) == corp[c]["help"]))
    a2m = sum(1 for c in names if (1 if corp[c]["files"] > n_star else 0) == corp[c]["help"])
    print(f"corpora={len(names)} (oracle helps: {sum(corp[c]['help'] for c in names)})")
    print(f"R  = flat>5 AND K<{KMAX} : {match(rule)}/17")
    print(f"A1 = flat>5             : {match(a1)}/17")
    print(f"A2 = files>{n_star}          : {a2m}/17")
    print(f"always-shard            : {match(lambda c: 1)}/17")
    print(f"never-shard             : {match(lambda c: 0)}/17")
    print(f"K-gate differs on       : {[c for c in names if rule(corp[c]) != a1(corp[c])]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

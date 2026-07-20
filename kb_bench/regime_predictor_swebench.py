#!/usr/bin/env python3
"""regime_predictor_swebench.py — SECOND-SOURCE test of the whether-to-shard rule.

The 13-corpus out-of-sample validation of `SHARD iff flat_reads > 5 AND K < 200`
(`regime_predictor_sqrtk.py`, LOCO 0.907) rests, for its EXTERNAL gold, on a single benchmark:
9 of the 13 corpora are CodeSearchNet (developer docstring -> documented file). This module tests
the SAME index-free rule on a SECOND, INDEPENDENT, HUMAN-VERIFIED benchmark with a completely
different query distribution:

  SWE-bench Verified (500 human-validated GitHub issue -> fix-patch instances). QUERY = the
  maintainer's issue text (`problem_statement`, capped 2000 chars); GOLD = the single .py file the
  human-verified fix patch modifies. Corpus = the real repo cloned at a pinned base_commit.

Both SWE-bench corpora sit in the rule's SHARD region (flat>5 AND K<200); SWE-bench has no small
(flat<=5) repo, so this second source can only test the SHARD side (the NO-SHARD side is covered
out-of-sample by cdk-java at k=13). See `results/PREREG-regime-swebench.md` (locked before scoring).

  sympy   (Python, K=52, flat=14, n=50)   pin a36caf5c74fe
  astropy (Python, K=31, flat=10, n=19)   pin b16c7d12ccbc

Pre-registered (report each PASS/FAIL; no combined verdict):
  H-SB1  BOTH corpora HELP (mean directory advantage over R in {5,10,20,40} >= 0.10).
  H-SB2  LOCO(flat>5 AND K<200) >= 0.85 over all 15 corpora.
  H-SB3  (descriptive) directory-advantage band vs the docstring/where-is corpora.

Conventions: pure-stdlib, deterministic; imports the UNCHANGED k=13 cells and appends the 2 measured
SWE-bench corpora; `--self-test` (known-answer incl. the H-SB outcomes); REPORT-DIGEST sha256. Writes
`data/regime-predictor-k15.csv` + `results/RESULTS-regime-swebench.md`. Draws no verdict. STOP.

Usage:
  python3 kb_bench/regime_predictor_swebench.py --self-test
  python3 kb_bench/regime_predictor_swebench.py --csv kb_bench/data/regime-predictor-k15.csv \
                                                --memo results/RESULTS-regime-swebench.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from regime_predictor_sqrtk import ALL_CELLS as K13_CELLS, cell  # noqa: E402
from regime_predictor_widened10 import KMAX  # noqa: E402

HELP = 0.10

# Two NEW second-source corpora (SWE-bench Verified), measured gpt-4.1 the internal endpoint temp0.
# corpus, budget, flat_reads, router_reads, K, n_files, n, mono, dir
SWEBENCH_CELLS = [
    ("sympy", 5, 14, 1, 52, 1534, 50, 0.220, 0.620),
    ("sympy", 10, 14, 1, 52, 1534, 50, 0.280, 0.580),
    ("sympy", 20, 14, 1, 52, 1534, 50, 0.440, 0.580),
    ("sympy", 40, 14, 1, 52, 1534, 50, 0.380, 0.620),
    ("astropy", 5, 10, 1, 31, 1040, 19, 0.263, 0.895),
    ("astropy", 10, 10, 1, 31, 1040, 19, 0.526, 0.895),
    ("astropy", 20, 10, 1, 31, 1040, 19, 0.526, 0.895),
    ("astropy", 40, 10, 1, 31, 1040, 19, 0.579, 0.895),
]
ALL_CELLS = list(K13_CELLS) + SWEBENCH_CELLS
SECOND_SOURCE = ("sympy", "astropy")


def _cells():
    cells = [cell(r) for r in ALL_CELLS]
    for c in cells:
        c["adv"] = round(c["dir"] - c["mono"], 4)
        c["label"] = 1 if c["adv"] >= HELP else 0
    return cells


def _rule(c):
    return c["flat_reads"] > 5 and c["K"] < KMAX


def _loco(cells):
    ok = 0
    per = {}
    for c in cells:
        p = 1 if _rule(c) else 0
        hit = p == c["label"]
        ok += hit
        per.setdefault(c["corpus"], []).append(hit)
    return round(ok / len(cells), 4), {k: round(sum(v) / len(v), 4) for k, v in per.items()}


def _corpus_help():
    cells = _cells()
    out = {}
    for corpus in SECOND_SOURCE:
        cs = [c for c in cells if c["corpus"] == corpus]
        mean_adv = round(sum(c["adv"] for c in cs) / len(cs), 4)
        out[corpus] = {"mean_adv": mean_adv, "help": mean_adv >= HELP,
                       "K": cs[0]["K"], "flat_reads": cs[0]["flat_reads"], "n": cs[0]["n"]}
    return out


def evaluate():
    cells = _cells()
    corpora = sorted({c["corpus"] for c in cells})
    loco15 = _loco(cells)
    loco13 = _loco([c for c in cells if c["corpus"] not in SECOND_SOURCE])
    ch = _corpus_help()
    hsb1 = all(v["help"] for v in ch.values())
    hsb2 = loco15[0] >= 0.85
    return {
        "cells": cells, "n_corpora": len(corpora), "n_cells": len(cells),
        "loco15": loco15, "loco13": loco13, "corpus_help": ch,
        "HSB1": hsb1, "HSB2": hsb2,
    }


def digest(res) -> str:
    payload = {
        "n_cells": res["n_cells"], "n_corpora": res["n_corpora"],
        "loco15": res["loco15"][0], "loco13": res["loco13"][0],
        "corpus_help": {k: v["mean_adv"] for k, v in res["corpus_help"].items()},
        "HSB1": res["HSB1"], "HSB2": res["HSB2"],
    }
    blob = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def _self_test() -> int:
    res = evaluate()
    assert res["n_corpora"] == 15, res["n_corpora"]
    # both second-source corpora present with 4 budgets each
    for corpus in SECOND_SOURCE:
        n = sum(1 for c in res["cells"] if c["corpus"] == corpus)
        assert n == 4, (corpus, n)
    # frozen expectations (filled after scoring)
    exp = {
        "loco15": 0.9216,
        "sympy_help": True,
        "astropy_help": True,
        "HSB1": True,
        "HSB2": True,
        "digest": "c5ab699542be8cdfe80101bb015f980fd6d6513d404c89c7e240bc8a33d58967",
    }
    assert res["loco15"][0] == exp["loco15"], (res["loco15"][0], exp["loco15"])
    assert res["corpus_help"]["sympy"]["help"] == exp["sympy_help"]
    assert res["corpus_help"]["astropy"]["help"] == exp["astropy_help"]
    assert res["HSB1"] == exp["HSB1"] and res["HSB2"] == exp["HSB2"]
    d = digest(res)
    assert d == exp["digest"], (d, exp["digest"])
    print("regime_predictor_swebench --self-test PASS")
    print(f"REPORT-DIGEST {d}")
    return 0


def _write_csv(path: Path, cells):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["corpus,budget,flat_reads,router_reads,K,n_files,n,mono,dir,adv,label,rule_shard"]
    for c in cells:
        lines.append(f'{c["corpus"]},{c["budget"]},{c["flat_reads"]},{c["router_reads"]},'
                     f'{c["K"]},{c["n_files"]},{c["n"]},{c["mono"]},{c["dir"]},{c["adv"]},'
                     f'{c["label"]},{1 if _rule(c) else 0}')
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--csv")
    ap.add_argument("--memo")
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    res = evaluate()
    print(f"corpora={res['n_corpora']} cells={res['n_cells']}")
    print(f"LOCO(flat>5 AND K<200) k=15: {res['loco15'][0]}  (k=13 baseline: {res['loco13'][0]})")
    for corpus, v in res["corpus_help"].items():
        print(f"  {corpus:<8} flat={v['flat_reads']:<3} K={v['K']:<3} n={v['n']:<3} "
              f"mean_adv={v['mean_adv']:+.3f}  HELP={v['help']}  rule=SHARD")
    print(f"H-SB1 (both HELP): {res['HSB1']}   H-SB2 (LOCO>=0.85): {res['HSB2']}")
    print(f"REPORT-DIGEST {digest(res)}")
    if args.csv:
        _write_csv(Path(args.csv), res["cells"])
        print(f"wrote {args.csv}")
    print("\nSTOP for operator review. Verdict is the persona's to pronounce.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

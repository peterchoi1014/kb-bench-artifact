#!/usr/bin/env python3
"""regime_predictor_locbench.py — THIRD-BENCHMARK test of the whether-to-shard rule's NO-SHARD side.

The 15-corpus validation of `SHARD iff flat_reads > 5 AND K < 200` (`regime_predictor_swebench.py`,
LOCO 0.9216) covers the SHARD side heavily but the NO-SHARD side rests on a single out-of-sample
corpus (cdk-java): every SWE-bench and CodeSearchNet corpus is a large repository the rule tells to
shard. This module tests the SAME index-free rule's NO-SHARD predictions on a THIRD, independently
curated localization benchmark:

  LocBench (Loc-Bench_V1, the LocAgent benchmark). QUERY = issue text; GOLD = the single .py file the
  fix patch modifies. Two BALANCED, SMALL-flat-manifest corpora the rule predicts NOT to shard:

  dask    (Python, K=46, flat=4, n=20)   pin 076b1f4d5928
  sqlglot (Python, K=29, flat=1, n=14)   pin 946cd4234a2c

MEASURED (gpt-4.1 the internal endpoint temp0, mean directory advantage over R in {5,10,20,40}):
  dask    +0.013  (no help -- nothing to save; sharding neither helps nor hurts)
  sqlglot -0.125  (HURTS -- routing overhead over a 1-read flat manifest)

OUTCOME -- both NO-SHARD predictions are CORRECT (sharding does not help either), so the NO-SHARD side
now rests on THREE corpora (cdk-java, dask, sqlglot) rather than one.
  H-NS1  BOTH corpora do NOT help (mean advantage < +0.10)      -> PASS (both)
  H-NS2  LOCO(flat>5 AND K<200) >= 0.85 over all 17 corpora     -> reported below

See `results/PREREG-regime-locbench-noshard.md` (locked before scoring).

Conventions: pure-stdlib, deterministic; imports the UNCHANGED k=15 cells and appends the 2 measured
LocBench corpora; `--self-test` (known-answer incl. the H-NS outcomes); REPORT-DIGEST. Writes
`data/regime-predictor-k17.csv`. Draws no verdict. STOP for operator review.

Usage:
  python3 kb_bench/regime_predictor_locbench.py --self-test
  python3 kb_bench/regime_predictor_locbench.py --csv kb_bench/data/regime-predictor-k17.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from regime_predictor_swebench import ALL_CELLS as K15_CELLS, cell  # noqa: E402
from regime_predictor_widened10 import KMAX  # noqa: E402

HELP = 0.10

# Two NEW third-benchmark NO-SHARD-side corpora (LocBench), measured gpt-4.1 the internal endpoint temp0.
# corpus, budget, flat_reads, router_reads, K, n_files, n, mono, dir
LOCBENCH_CELLS = [
    ("dask", 5, 4, 1, 46, 272, 20, 0.600, 0.600),
    ("dask", 10, 4, 1, 46, 272, 20, 0.700, 0.700),
    ("dask", 20, 4, 1, 46, 272, 20, 0.650, 0.650),
    ("dask", 40, 4, 1, 46, 272, 20, 0.600, 0.650),
    ("sqlglot", 5, 1, 1, 29, 136, 14, 0.571, 0.429),
    ("sqlglot", 10, 1, 1, 29, 136, 14, 0.643, 0.571),
    ("sqlglot", 20, 1, 1, 29, 136, 14, 0.643, 0.500),
    ("sqlglot", 40, 1, 1, 29, 136, 14, 0.571, 0.429),
]
ALL_CELLS = list(K15_CELLS) + LOCBENCH_CELLS
NOSHARD = ("dask", "sqlglot")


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
    for c in cells:
        ok += (1 if _rule(c) else 0) == c["label"]
    return round(ok / len(cells), 4)


def _corpus_help():
    cells = _cells()
    out = {}
    for corpus in NOSHARD:
        cs = [c for c in cells if c["corpus"] == corpus]
        mean_adv = round(sum(c["adv"] for c in cs) / len(cs), 4)
        out[corpus] = {"mean_adv": mean_adv, "help": mean_adv >= HELP,
                       "K": cs[0]["K"], "flat_reads": cs[0]["flat_reads"], "n": cs[0]["n"],
                       "rule_shard": _rule(cs[0])}
    return out


def evaluate():
    cells = _cells()
    corpora = sorted({c["corpus"] for c in cells})
    loco17 = _loco(cells)
    loco15 = _loco([c for c in cells if c["corpus"] not in NOSHARD])
    ch = _corpus_help()
    hns1 = all(not v["help"] for v in ch.values())        # both do NOT help
    hns2 = loco17 >= 0.85
    return {"cells": cells, "n_corpora": len(corpora), "n_cells": len(cells),
            "loco17": loco17, "loco15": loco15, "corpus_help": ch, "HNS1": hns1, "HNS2": hns2}


def digest(res) -> str:
    payload = {"n_cells": res["n_cells"], "n_corpora": res["n_corpora"],
               "loco17": res["loco17"], "loco15": res["loco15"],
               "corpus_help": {k: v["mean_adv"] for k, v in res["corpus_help"].items()},
               "HNS1": res["HNS1"], "HNS2": res["HNS2"]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _self_test() -> int:
    res = evaluate()
    assert res["n_corpora"] == 17, res["n_corpora"]
    assert res["corpus_help"]["dask"]["mean_adv"] == 0.0125, res["corpus_help"]["dask"]
    assert res["corpus_help"]["sqlglot"]["mean_adv"] == -0.1247, res["corpus_help"]["sqlglot"]
    for corpus in NOSHARD:
        assert res["corpus_help"][corpus]["help"] is False, corpus
        assert res["corpus_help"][corpus]["rule_shard"] is False, corpus  # rule says NO-SHARD
    assert res["HNS1"] is True and res["HNS2"] is True, res
    assert res["loco17"] == 0.9322, res["loco17"]
    d = digest(res)
    assert d == "1dda798b83571145a9bd65161f4d236ebc0532b8f029db4f85a49502f43534ef", d
    print("regime_predictor_locbench --self-test PASS")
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
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    res = evaluate()
    print(f"corpora={res['n_corpora']} cells={res['n_cells']}")
    print(f"LOCO(flat>5 AND K<200) k=17: {res['loco17']}  (k=15 baseline: {res['loco15']})")
    for corpus, v in res["corpus_help"].items():
        print(f"  {corpus:<8} flat={v['flat_reads']:<3} K={v['K']:<3} n={v['n']:<3} "
              f"mean_adv={v['mean_adv']:+.3f}  HELP={v['help']}  rule={'SHARD' if v['rule_shard'] else 'NO-SHARD'}")
    print(f"H-NS1 (both NO help): {res['HNS1']}   H-NS2 (LOCO>=0.85): {res['HNS2']}")
    print(f"REPORT-DIGEST {digest(res)}")
    if args.csv:
        _write_csv(Path(args.csv), res["cells"])
        print(f"wrote {args.csv}")
    print("\nSTOP for operator review. Verdict is the persona's to pronounce.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

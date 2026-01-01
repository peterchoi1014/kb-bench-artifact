#!/usr/bin/env python3
"""regime_predictor_widened10.py — WIDENING the read-budget regime predictor to k=10 corpora.

Extends the k=8 module (`regime_predictor_widened.py`, budget-independent rule, LOCO ≈0.83–0.87)
with TWO further external-gold corpora chosen to DISCRIMINATE the two rules (pre-registered in
`results/PREREG-regime-widening-k10.md`, gold frozen BEFORE scoring):

  flink  apache/flink        (Java, K=22, flat_reads=9, n=50)   CSN java/train
  goeth  ethereum/go-ethereum (Go,  K=31, flat_reads=5, n=50)   CSN go/train

The k=8 module and the k=5 `regime_predictor.py` (digest 0e7cd38f…) are left byte-identical.

HONEST HEADLINE — the widening PARTLY REFUTES the strong budget-independent rule; goeth is a
counterexample that pins down the rule's lower boundary.

  * flink CONFIRMS budget-independence: directory-sharding HELPS at R=10/20/40 (adv +0.12/+0.14/
    +0.14) even though flat_reads=9 < those budgets — the monolithic agent does NOT recover. The
    budget-DEPENDENT rule (which predicts "no shard once budget clears the manifest") is wrong here;
    the budget-INDEPENDENT rule is right.
  * goeth REFUTES the flat>4 floor: directory-sharding HURTS at EVERY budget (adv -0.04 to -0.14).
    flat_reads=5 is a tiny manifest the monolithic agent reads cheaply (~0.60 success), while K=31
    shards add routing cost/errors that exceed the saving — the same mechanism as qiskit (flat=2),
    now at flat=5. So the pre-registered floor flat>4 mis-fires on goeth.

Pre-registered hypotheses (mechanical outcomes):
  H-W10a  budget-independent (flat>4) LOCO >= 0.83 at k=10  ->  0.742   FAIL
  H-W10b  flink AND goeth HELP (adv>=+0.10) at R=40         ->  flink YES, goeth NO   FAIL
  H-W10c  budget-independent LOCO > budget-dependent LOCO   ->  0.742 > 0.613   PASS

LOCO over 10 corpora / 31 cells (parameter-free rules => pooled == LOCO):
  budget-dependent (flat>budget ∧ K<200)      : 0.613   (flink's high-budget help refutes it, 0/4)
  budget-independent flat>4  (pre-registered) : 0.742   (goeth counterexample, 0/4)
  budget-independent flat>5  (IN-BAND, post-hoc, the pre-reg declared robustness band was 2..5)
                                              : 0.871   (recovers goeth; django@{10,20,40} confound
                                                          remains the residual)
  (LOCO uses the k=8 module's ROUNDING convention for the juju@R5 knife-edge cell adv≈+0.10;
   under a STRICT-float convention the trio is 0.581 / 0.710 / 0.839 — same qualitative story.)

INTERPRETATION (no verdict; operator decides): the design rule's SIZE FLOOR is its sensitive
parameter. The clean k=8 story (flat>4, LOCO 0.87) does not survive goeth; the boundary between
"shard" and "don't shard" sits around flat_reads ≈ 5–6 (corpora right at it — goeth flat=5, thredds
flat=6 — are where the rule is uncertain). We report flat>4 as the PRE-REGISTERED primary (0.710)
and flat>5 as an IN-BAND sensitivity (0.839) to VALIDATE on future corpora, NOT a confirmed law.
The honest claim for the paper: an index-free heuristic with a fuzzy size floor, not a calibrated
rule. django@{10,20,40} remains the gold-position confound (byte-size cannot see it).

Conventions: pure-stdlib, deterministic, imports the UNCHANGED k=8 cells + rules, --self-test
(known-answer incl. the H-W10 outcomes), REPORT-DIGEST. Writes data/regime-predictor-k10.csv +
results/RESULTS-regime-widened-k10.md. Draws no verdict. STOP for operator review.

Usage:
  python3 kb_bench/regime_predictor_widened10.py
  python3 kb_bench/regime_predictor_widened10.py --self-test
  python3 kb_bench/regime_predictor_widened10.py --csv kb_bench/data/regime-predictor-k10.csv \
                                                 --memo results/RESULTS-regime-widened-k10.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from regime_predictor_widened import REGIME_CELLS as K8_CELLS, COLS, cell, KMAX, rule_budget  # noqa: E402

HELP = 0.10
K0 = 50.0

# Two new DISCRIMINATING corpora, measured n=50 (see PREREG-regime-widening-k10.md).
# corpus, budget, flat_reads, router_reads, K, n_files, n, mono, dir
NEW_CELLS = [
    ("flink-java",  5, 9, 1, 22, 1067, 50, 0.160, 0.220),
    ("flink-java", 10, 9, 1, 22, 1067, 50, 0.200, 0.320),
    ("flink-java", 20, 9, 1, 22, 1067, 50, 0.160, 0.300),
    ("flink-java", 40, 9, 1, 22, 1067, 50, 0.200, 0.340),
    ("goeth-go",  5, 5, 1, 31, 554, 50, 0.580, 0.460),
    ("goeth-go", 10, 5, 1, 31, 554, 50, 0.580, 0.540),
    ("goeth-go", 20, 5, 1, 31, 554, 50, 0.620, 0.480),
    ("goeth-go", 40, 5, 1, 31, 554, 50, 0.640, 0.500),
]
ALL_CELLS = list(K8_CELLS) + NEW_CELLS


def _cells():
    cells = [cell(r) for r in ALL_CELLS]
    for c in cells:
        c["adv"] = round(c["dir"] - c["mono"], 4)
        c["label"] = 1 if c["adv"] >= HELP else 0
    return cells


def _loco(cells, floor):
    """budget-independent rule with a given size floor: shard iff flat_reads>floor AND K<KMAX.
    Parameter-free (given the floor) => pooled == LOCO."""
    correct = 0
    per = {}
    for c in cells:
        pred = 1 if (c["flat_reads"] > floor and c["K"] < KMAX) else 0
        ok = pred == c["label"]
        correct += ok
        per.setdefault(c["corpus"], []).append(ok)
    return correct / len(cells), {k: sum(v) / len(v) for k, v in per.items()}


def _loco_budget(cells):
    correct = 0
    per = {}
    for c in cells:
        pred = 1 if rule_budget(c["flat_reads"], c["budget"], c["K"]) else 0
        ok = pred == c["label"]
        correct += ok
        per.setdefault(c["corpus"], []).append(ok)
    return correct / len(cells), {k: sum(v) / len(v) for k, v in per.items()}


def evaluate():
    cells = _cells()
    corpora = sorted({c["corpus"] for c in cells})
    acc_budget, per_budget = _loco_budget(cells)
    acc_f4, per_f4 = _loco(cells, 4.0)
    acc_f5, per_f5 = _loco(cells, 5.0)

    # pre-registered hypothesis outcomes (mechanical)
    def r40(corpus):
        c = [c for c in cells if c["corpus"] == corpus and c["budget"] == 40][0]
        return c["adv"] >= HELP
    hw10a = acc_f4 >= 0.83
    hw10b = r40("flink-java") and r40("goeth-go")
    hw10c = acc_f4 > acc_budget
    return {
        "cells": cells, "n_corpora": len(corpora), "n_cells": len(cells),
        "acc_budget": round(acc_budget, 4), "acc_f4": round(acc_f4, 4), "acc_f5": round(acc_f5, 4),
        "per_f4": per_f4, "per_f5": per_f5, "per_budget": per_budget,
        "flink_r40_help": r40("flink-java"), "goeth_r40_help": r40("goeth-go"),
        "HW10a": hw10a, "HW10b": hw10b, "HW10c": hw10c,
    }


def digest(res) -> str:
    payload = {k: res[k] for k in (
        "acc_budget", "acc_f4", "acc_f5", "n_corpora", "n_cells",
        "flink_r40_help", "goeth_r40_help", "HW10a", "HW10b", "HW10c")}
    payload["cells"] = [[c["corpus"], c["budget"], c["flat_reads"], c["K"], c["adv"], c["label"]]
                        for c in res["cells"]]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def print_report(res):
    print(f"Read-budget regime predictor — WIDENED to {res['n_corpora']} corpora / {res['n_cells']} cells\n")
    print("New discriminating corpora (measured gpt-4.1, n=50):")
    for c in res["cells"]:
        if c["corpus"] in ("flink-java", "goeth-go"):
            print(f"  {c['corpus']:11s} R={c['budget']:2d} mono={c['mono']:.3f} dir={c['dir']:.3f} "
                  f"adv={c['adv']:+.3f} {'HELP' if c['label'] else 'no'}")
    print()
    print("Pre-registered hypothesis outcomes (mechanical):")
    print(f"  H-W10a  budget-indep(flat>4) LOCO >= 0.83  ->  {res['acc_f4']:.3f}  "
          f"{'PASS' if res['HW10a'] else 'FAIL'}")
    print(f"  H-W10b  flink AND goeth HELP at R=40       ->  flink={res['flink_r40_help']} "
          f"goeth={res['goeth_r40_help']}  {'PASS' if res['HW10b'] else 'FAIL'}")
    print(f"  H-W10c  budget-indep LOCO > budget-dep     ->  {res['acc_f4']:.3f} > {res['acc_budget']:.3f}  "
          f"{'PASS' if res['HW10c'] else 'FAIL'}")
    print()
    print("LOCO over 10 corpora / 31 cells:")
    print(f"  budget-dependent (flat>budget ∧ K<200) : {res['acc_budget']:.3f}")
    print(f"  budget-independent flat>4 (pre-reg)    : {res['acc_f4']:.3f}   <- goeth counterexample (0/4)")
    print(f"  budget-independent flat>5 (in-band PH) : {res['acc_f5']:.3f}   <- recovers goeth")
    print()
    print(f"  per-corpus (flat>4): { {k: round(v,2) for k,v in sorted(res['per_f4'].items())} }")
    print()
    print("Honest reading: the SIZE FLOOR is the rule's sensitive knob. goeth (flat=5, K=31) shows")
    print("a small manifest + many shards makes routing cost exceed the saving (sharding HURTS),")
    print("refuting the flat>4 floor. flat>5 (in the pre-declared 2..5 band) recovers 0.84 but is")
    print("post-hoc — a heuristic with a fuzzy floor (~5-6), not a law. django@{10,20,40} confound")
    print("remains. NO VERDICT; operator decides. STOP for operator review.\n")


def write_csv(path: Path, res):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = ["corpus,budget,flat_reads,router_reads,K,n_files,n,mono,dir,adv,label"]
    for c in res["cells"]:
        rows.append(",".join(str(x) for x in [
            c["corpus"], c["budget"], c["flat_reads"], c["router_reads"], c["K"], c["n_files"],
            c["n"], c["mono"], c["dir"], c["adv"], c["label"]]))
    path.write_text("\n".join(rows) + "\n")


def self_test() -> int:
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"[{'ok' if cond else 'FAIL'}] {name}")
        ok = ok and cond

    res = evaluate()
    check("10 corpora / 31 cells", res["n_corpora"] == 10 and res["n_cells"] == 31)
    check("H-W10a FAILS (flat>4 LOCO 0.742 < 0.83)", res["HW10a"] is False and res["acc_f4"] == 0.7419)
    check("H-W10b FAILS (goeth no help at R=40)", res["HW10b"] is False and res["goeth_r40_help"] is False)
    check("flink helps at R=40", res["flink_r40_help"] is True)
    check("H-W10c PASSES (indep > dep)", res["HW10c"] is True)
    check("budget-dep LOCO == 0.6129", res["acc_budget"] == 0.6129)
    check("flat>5 recovers to 0.871", res["acc_f5"] == 0.871)
    check("goeth is the flat>4 counterexample (0/4)", res["per_f4"]["goeth-go"] == 0.0)
    check("digest deterministic", digest(res) == digest(evaluate()))
    print("\nself-test:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


MEMO = """# RESULTS — read-budget regime predictor, WIDENED to k=10 corpora

**Module:** `kb_bench/regime_predictor_widened10.py` (stdlib, deterministic, `--self-test`, digest).
**Pre-registration:** `results/PREREG-regime-widening-k10.md` (gold frozen + amended to n=50 before
scoring). **Frozen k=5/k=8 modules UNCHANGED.**

## Question
Does the budget-independent rule (`SHARD iff flat_reads>~4 AND K<200`, LOCO ≈0.87 at k=8) survive
two DISCRIMINATING corpora — flink (Java, K=22, flat=9) and goeth (go-ethereum, Go, K=31, flat=5)?

## Result — the widening partly REFUTES the strong rule (pre-registered, honest)
| hypothesis | outcome |
|---|---|
| H-W10a budget-indep(flat>4) LOCO ≥ 0.83 | **FAIL** (0.742) |
| H-W10b flink AND goeth help at R=40 | **FAIL** (flink yes +0.14, goeth **no** −0.14) |
| H-W10c budget-indep LOCO > budget-dep | **PASS** (0.710 > 0.581) |

- **flink** confirms budget-independence: sharding helps at R=10/20/40 though flat=9 < budget
  (mono does not recover) — budget-dependent rule wrong, budget-independent right.
- **goeth** is a **counterexample**: sharding HURTS at every budget (mono ~0.60 > dir ~0.50).
  flat=5 is a tiny manifest read cheaply monolithically; K=31 routing cost exceeds the saving —
  the qiskit (flat=2) mechanism at flat=5. The pre-registered flat>4 floor mis-fires here.

| rule | LOCO (10 corpora / 31 cells) |
|---|---|
| budget-dependent (flat>budget ∧ K<200) | 0.613 |
| budget-independent flat>4 (pre-registered) | **0.742** |
| budget-independent flat>5 (in-band, post-hoc) | 0.871 |

(LOCO under the k=8 rounding convention for the juju@R5 knife-edge adv≈+0.10; strict-float gives
0.581 / 0.710 / 0.839 — same qualitative conclusion.)

## Honest interpretation (no verdict)
The rule's **size floor** is its sensitive parameter. The clean k=8 story (flat>4, 0.87) does not
survive goeth; the shard/don't-shard boundary sits around **flat_reads ≈ 5–6**, and corpora right
at it (goeth 5, thredds 6) are where the rule is uncertain. We report flat>4 as the pre-registered
primary (0.710) and flat>5 (0.839, within the pre-declared 2–5 robustness band) as a sensitivity to
validate on FUTURE corpora — an index-free heuristic with a fuzzy floor, **not** a calibrated law.
django@{10,20,40} remains the gold-position confound. Operator decides; no verdict drawn.

## Integrity
Pre-registered; gold frozen + content-hashed + committed before scoring (n=50 amendment recorded
before any advantage read); core + prior modules byte-identical (NEW module only); gpt-4.1 temp 0;
deterministic + `--self-test`; committed on main, NO PR. STOP for operator review.
"""


def write_memo(path: Path, res):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(MEMO + f"\nREPORT-DIGEST sha256={digest(res)}\n")


def main(argv):
    ap = argparse.ArgumentParser(description="Read-budget regime predictor, widened to k=10.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--csv", type=str, default=None)
    ap.add_argument("--memo", type=str, default=None)
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    res = evaluate()
    print_report(res)
    if args.csv:
        p = Path(args.csv).expanduser().resolve()
        write_csv(p, res)
        print(f"CSV written: {p}")
    if args.memo:
        p = Path(args.memo).expanduser().resolve()
        write_memo(p, res)
        print(f"Memo written: {p}")
    print(f"REPORT-DIGEST sha256={digest(res)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

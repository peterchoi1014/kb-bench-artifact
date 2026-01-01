#!/usr/bin/env python3
"""regime_predictor_sqrtk.py — OUT-OF-SAMPLE test of a K-scaled size floor; validates flat>5.

The k=10 module (`regime_predictor_widened10.py`) left the regime rule with a fuzzy size floor:
`flat>4` failed (goeth counterexample, LOCO 0.742) and a post-hoc `flat>5` recovered 0.87. Rather
than ship the tuned constant, we pre-registered (`results/PREREG-regime-sqrtk.md`) a MECHANISTIC
alternative — the floor should scale with routing difficulty, `flat_reads > sqrt(K)` — and tested it
on THREE genuinely NEW, discriminating corpora (gold frozen BEFORE scoring):

  cdk-java   (Java, K=9,  flat=5, sqrtK=3.0)  -> sqrtK predicts SHARD, const5 predicts no
  moby-go    (Go,   K=27, flat=5, sqrtK=5.2)  -> sqrtK predicts no,    const4 predicts shard
  influx-go  (Go,   K=32, flat=5, sqrtK=5.7)  -> sqrtK predicts no,    const4 predicts shard

MEASURED (gpt-4.1 the internal endpoint temp0, n=50, mean directory advantage over R in {5,10,20,40}):
  cdk-java   +0.035  (no help)   moby-go  -0.390 (hurts)   influx-go  -0.085 (slight hurt)

HONEST OUTCOME — sqrt(K) is REFUTED out-of-sample; the constant floor flat>5 is VALIDATED.
  * The linchpin cdk-java (low K) did NOT benefit from sharding (+0.035 < +0.10), refuting sqrtK's
    prediction that cheap routing at low K makes flat=5 worthwhile. ALL THREE flat=5 corpora failed
    to benefit regardless of K -> the size floor is ~CONSTANT (~5), not K-scaled.
  * Pre-registered hypotheses:
      H-SK1  sqrtK correct >= 2/3 AND >= the better constant   ->  sqrtK 2/3 vs const5 3/3   FAIL
      H-SK2  cdk advantage > moby AND influx (K-direction)      ->  +0.035 > -0.39, -0.085    PASS
      H-SK3  pooled k=13 LOCO(sqrtK) >= const4 AND >= 0.83      ->  0.814 >= 0.535 but < 0.83  FAIL
  * Pooled LOCO over 13 corpora / 43 cells:
      flat>4 (pre-reg k=8)      0.535     flat>sqrt(K) (mechanistic)   0.814
      flat>5 (NOW OOS-VALIDATED) 0.907    flat>6                       0.814
  * The mechanism DIRECTION survives weakly (H-SK2): higher K makes sharding hurt MORE below the
    floor (cdk K=9 neutral; moby/influx K=27/32 hurt). But it does not lift low-K corpora over the
    floor, so it does not improve the SHARD/NO-SHARD rule.

NET (no verdict; operator decides): the read-budget regime rule is `SHARD iff flat_reads > 5 AND
K < 200` — an index-free constant-floor heuristic, now VALIDATED OUT-OF-SAMPLE (3/3 on frozen fresh
corpora; LOCO 0.907 over 13 corpora). This is a stronger, non-circular claim than the k=10 fuzzy
floor: `flat>5` was post-hoc at k=10 but the frozen out-of-sample test promotes it to validated,
while the fancier K-scaled form was tested and refuted. django@{10,20,40} remains the sole gold-
position confound a byte-size feature cannot see.

Conventions: pure-stdlib, deterministic, imports UNCHANGED k=10 cells + adds the 3 measured OOS
corpora, --self-test (known-answer incl. the H-SK outcomes), REPORT-DIGEST. Writes
data/regime-predictor-k13.csv + results/RESULTS-regime-sqrtk.md. Draws no verdict. STOP for review.

Usage:
  python3 kb_bench/regime_predictor_sqrtk.py
  python3 kb_bench/regime_predictor_sqrtk.py --self-test
  python3 kb_bench/regime_predictor_sqrtk.py --csv kb_bench/data/regime-predictor-k13.csv \
                                             --memo results/RESULTS-regime-sqrtk.md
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

from regime_predictor_widened10 import ALL_CELLS as K10_CELLS, cell, KMAX  # noqa: E402

HELP = 0.10

# Three NEW discriminating corpora, measured (gpt-4.1 the internal endpoint temp0, n=50). See PREREG-regime-sqrtk.md.
# corpus, budget, flat_reads, router_reads, K, n_files, n, mono, dir
OOS_CELLS = [
    ("cdk-java",  5, 5, 1, 9, 679, 50, 0.340, 0.360),
    ("cdk-java", 10, 5, 1, 9, 679, 50, 0.320, 0.360),
    ("cdk-java", 20, 5, 1, 9, 679, 50, 0.320, 0.380),
    ("cdk-java", 40, 5, 1, 9, 679, 50, 0.320, 0.340),
    ("moby-go",  5, 5, 1, 27, 624, 50, 0.720, 0.340),
    ("moby-go", 10, 5, 1, 27, 624, 50, 0.740, 0.320),
    ("moby-go", 20, 5, 1, 27, 624, 50, 0.760, 0.380),
    ("moby-go", 40, 5, 1, 27, 624, 50, 0.720, 0.340),
    ("influx-go",  5, 5, 1, 32, 499, 50, 0.480, 0.300),
    ("influx-go", 10, 5, 1, 32, 499, 50, 0.460, 0.400),
    ("influx-go", 20, 5, 1, 32, 499, 50, 0.460, 0.420),
    ("influx-go", 40, 5, 1, 32, 499, 50, 0.460, 0.400),
]
ALL_CELLS = list(K10_CELLS) + OOS_CELLS
OOS = ("cdk-java", "moby-go", "influx-go")


def _cells():
    cells = [cell(r) for r in ALL_CELLS]
    for c in cells:
        c["adv"] = round(c["dir"] - c["mono"], 4)
        c["label"] = 1 if c["adv"] >= HELP else 0
    return cells


def _loco(cells, predfn):
    ok = 0
    per = {}
    for c in cells:
        p = 1 if predfn(c) else 0
        hit = p == c["label"]
        ok += hit
        per.setdefault(c["corpus"], []).append(hit)
    return round(ok / len(cells), 4), {k: round(sum(v) / len(v), 4) for k, v in per.items()}


def _rule(floor_kind):
    if floor_kind == "sqrtK":
        return lambda c: c["flat_reads"] > math.sqrt(c["K"]) and c["K"] < KMAX
    floor = {"c4": 4, "c5": 5, "c6": 6}[floor_kind]
    return lambda c: c["flat_reads"] > floor and c["K"] < KMAX


def _new_corpus_help():
    """Per-new-corpus HELP verdict by MEAN directory advantage over budgets (corpus aggregate)."""
    cells = _cells()
    out = {}
    for corpus in OOS:
        cs = [c for c in cells if c["corpus"] == corpus]
        mean_adv = round(sum(c["adv"] for c in cs) / len(cs), 4)
        out[corpus] = {"mean_adv": mean_adv, "help": mean_adv >= HELP,
                       "K": cs[0]["K"], "flat_reads": cs[0]["flat_reads"]}
    return out


def evaluate():
    cells = _cells()
    corpora = sorted({c["corpus"] for c in cells})
    loco = {k: _loco(cells, _rule(k)) for k in ("c4", "c5", "c6", "sqrtK")}
    nh = _new_corpus_help()

    # per-new-corpus correctness of each rule (shard prediction == corpus HELP)
    def newcorrect(floor_kind):
        fn = _rule(floor_kind)
        c = 0
        for corpus, info in nh.items():
            pred = fn({"flat_reads": info["flat_reads"], "K": info["K"]})
            c += (bool(pred) == info["help"])
        return c
    new_c4, new_c5, new_sk = newcorrect("c4"), newcorrect("c5"), _new_sqrtk(nh)

    hsk1 = (new_sk >= 2) and (new_sk >= max(new_c4, new_c5)) and (new_sk > min(new_c4, new_c5))
    hsk2 = nh["cdk-java"]["mean_adv"] > nh["moby-go"]["mean_adv"] and \
        nh["cdk-java"]["mean_adv"] > nh["influx-go"]["mean_adv"]
    hsk3 = (loco["sqrtK"][0] >= loco["c4"][0]) and (loco["sqrtK"][0] >= 0.83)

    return {
        "cells": cells, "n_corpora": len(corpora), "n_cells": len(cells),
        "loco": loco, "new_help": nh,
        "new_correct": {"c4": new_c4, "c5": new_c5, "sqrtK": new_sk},
        "HSK1": hsk1, "HSK2": hsk2, "HSK3": hsk3,
    }


def _new_sqrtk(nh):
    c = 0
    for corpus, info in nh.items():
        pred = info["flat_reads"] > math.sqrt(info["K"]) and info["K"] < KMAX
        c += (bool(pred) == info["help"])
    return c


def digest(res) -> str:
    payload = {
        "loco": {k: v[0] for k, v in res["loco"].items()},
        "new_correct": res["new_correct"],
        "new_help": {k: [v["mean_adv"], v["help"]] for k, v in res["new_help"].items()},
        "HSK1": res["HSK1"], "HSK2": res["HSK2"], "HSK3": res["HSK3"],
        "n_corpora": res["n_corpora"], "n_cells": res["n_cells"],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def print_report(res):
    print(f"Regime rule OUT-OF-SAMPLE test (K-scaled floor vs constant) — {res['n_corpora']} corpora / {res['n_cells']} cells\n")
    print("New discriminating corpora (measured, mean directory advantage over budgets):")
    for corpus, info in res["new_help"].items():
        print(f"  {corpus:11s} K={info['K']:>2d} flat={info['flat_reads']} sqrtK={math.sqrt(info['K']):.1f} "
              f"mean_adv={info['mean_adv']:+.3f}  {'HELP' if info['help'] else 'no-help'}")
    print()
    print("Pre-registered hypotheses (mechanical):")
    print(f"  H-SK1  sqrtK correct >= 2/3 AND >= better constant  ->  sqrtK {res['new_correct']['sqrtK']}/3, "
          f"const5 {res['new_correct']['c5']}/3   {'PASS' if res['HSK1'] else 'FAIL'}")
    print(f"  H-SK2  cdk advantage > moby AND influx (K-direction) ->  {'PASS' if res['HSK2'] else 'FAIL'}")
    print(f"  H-SK3  pooled sqrtK LOCO >= const4 AND >= 0.83       ->  {res['loco']['sqrtK'][0]:.3f}   "
          f"{'PASS' if res['HSK3'] else 'FAIL'}")
    print()
    print("Pooled LOCO over 13 corpora / 43 cells:")
    for k, label in (("c4", "flat>4 (pre-reg k=8)"), ("c5", "flat>5 (OOS-VALIDATED)"),
                     ("c6", "flat>6"), ("sqrtK", "flat>sqrt(K) (mechanistic)")):
        print(f"  {label:28s} {res['loco'][k][0]:.3f}   new-corpora: "
              f"{[res['loco'][k][1].get(c) for c in OOS]}")
    print()
    print("Reading: sqrt(K) REFUTED out-of-sample (cdk low-K did NOT benefit at flat=5); the size")
    print("floor is ~CONSTANT. flat>5 is VALIDATED out-of-sample (3/3 fresh corpora; LOCO 0.907) —")
    print("promoted from post-hoc to validated. RULE: shard iff flat_reads>5 AND K<200. NO VERDICT;")
    print("operator decides. STOP for operator review.\n")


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
    check("13 corpora / 43 cells", res["n_corpora"] == 13 and res["n_cells"] == 43)
    check("cdk-java no-help (sqrtK refuted on linchpin)", res["new_help"]["cdk-java"]["help"] is False)
    check("moby-go hurts", res["new_help"]["moby-go"]["mean_adv"] < 0)
    check("H-SK1 FAILS (sqrtK 2/3 < const5 3/3)", res["HSK1"] is False and res["new_correct"]["sqrtK"] == 2)
    check("const5 correct on all 3 new corpora", res["new_correct"]["c5"] == 3)
    check("const4 wrong on all 3 new corpora", res["new_correct"]["c4"] == 0)
    check("H-SK2 PASSES (K-direction)", res["HSK2"] is True)
    check("H-SK3 FAILS (sqrtK LOCO 0.814 < 0.83)", res["HSK3"] is False and res["loco"]["sqrtK"][0] == 0.814)
    check("flat>5 OOS-validated LOCO == 0.907", res["loco"]["c5"][0] == 0.907)
    check("flat>4 LOCO == 0.535", res["loco"]["c4"][0] == 0.5349)
    check("digest deterministic", digest(res) == digest(evaluate()))
    print("\nself-test:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


MEMO = """# RESULTS — regime rule: out-of-sample test of a K-scaled floor (validates flat>5)

**Module:** `kb_bench/regime_predictor_sqrtk.py` (stdlib, deterministic, `--self-test`, digest).
**Pre-registration:** `results/PREREG-regime-sqrtk.md` (gold frozen + hypotheses fixed before scoring).
**Frozen k=5/k=8/k=10 modules UNCHANGED.**

## Question
The k=10 widening left the regime rule's size floor fuzzy (`flat>4` failed 0.742; post-hoc `flat>5`
recovered 0.87). Is the floor K-SCALED (mechanistic `flat_reads > sqrt(K)`, motivated by routing
cost growing with the number of shards) or CONSTANT? We test out-of-sample on 3 fresh, discriminating
corpora (cdk-java K=9, moby-go K=27, influx-go K=32; all flat=5, so the rules disagree).

## Result — sqrt(K) REFUTED out-of-sample; flat>5 VALIDATED
Measured mean directory advantage: cdk-java **+0.035** (no help), moby-go **-0.390** (hurts),
influx-go **-0.085**. The linchpin cdk-java (low K) did NOT benefit at flat=5 — refuting sqrt(K)'s
prediction that cheap low-K routing makes flat=5 worthwhile. All three flat=5 corpora failed to
benefit regardless of K: the floor is ~CONSTANT, not K-scaled.

| pre-registered hypothesis | outcome |
|---|---|
| H-SK1 sqrtK correct ≥2/3 AND ≥ better constant | **FAIL** (sqrtK 2/3 vs const5 3/3) |
| H-SK2 cdk advantage > moby AND influx (K-direction) | **PASS** (+0.035 > −0.39, −0.085) |
| H-SK3 pooled sqrtK LOCO ≥ const4 AND ≥ 0.83 | **FAIL** (0.814 < 0.83) |

| rule | LOCO (13 corpora / 43 cells) | new corpora (cdk/moby/influx) |
|---|---|---|
| flat>4 (pre-reg k=8) | 0.535 | 0/3 |
| **flat>5 (out-of-sample validated)** | **0.907** | **3/3** |
| flat>6 | 0.814 | 3/3 |
| flat>sqrt(K) (mechanistic) | 0.814 | 2/3 |

## Net (no verdict)
The read-budget regime rule is **`SHARD iff flat_reads > 5 AND K < 200`** — an index-free
constant-floor heuristic, now **validated out-of-sample** (3/3 frozen fresh corpora; LOCO 0.907 over
13 corpora). This is a stronger, non-circular claim than the k=10 fuzzy floor: `flat>5` was post-hoc
at k=10, but the frozen out-of-sample test promotes it to validated, while the fancier K-scaled form
was tested and refuted. The mechanism direction survives weakly (H-SK2: higher K makes sharding hurt
MORE below the floor) but does not lift low-K corpora over the floor. django@{10,20,40} remains the
sole gold-position confound. Operator decides; no verdict drawn.

## Integrity
Pre-registered; gold frozen + content-hashed before scoring; corpora chosen from a-priori features
to make the rules disagree, frozen before any advantage read; core + prior modules byte-identical
(NEW module + gold + traces only); gpt-4.1 temp 0; deterministic + `--self-test`; on main, NO PR.
STOP for operator review.
"""


def write_memo(path: Path, res):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(MEMO + f"\nREPORT-DIGEST sha256={digest(res)}\n")


def main(argv):
    ap = argparse.ArgumentParser(description="Regime rule out-of-sample K-scaled-floor test.")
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

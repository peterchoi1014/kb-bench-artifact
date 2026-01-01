#!/usr/bin/env python3
"""whichkey_swebench_oos.py — OUT-OF-SAMPLE test of the which-key (1-C) correction. REFUTED.

The which-key selector picks a shard key by score = predicted_tax * (1 - C). On the frozen 9 corpora
the (1-C) correction is inert on the single-target corpora and was decisive on exactly ONE
(kubernetes), so its generalization was untested. We pre-registered (results/PREREG-whichkey-swebench-
oos.md) a test on THREE new, strongly multi-target corpora with EXTERNAL gold (full SWE-bench 2-5-.py-
file developer-fix patches -> query=issue, gold=file set), where C is far below any existing corpus so
the correction is highly active:

  sympy (n=64), matplotlib (n=35), sklearn (n=21)   (cells built by the UNCHANGED whichkey_corpus.py)

MEASURED (routing-pass tax in points; oracle key = lowest measured tax):
  sympy      oracle=directory   raw pick=directory   corrected pick=directory   regret +0.00
  sklearn    oracle=semantic    raw pick=directory   corrected pick=directory   regret +0.26  (near-tie)
  matplotlib oracle=semantic    raw pick=directory   corrected pick=directory   regret +2.06

HONEST OUTCOME -- the (1-C) correction is REFUTED out-of-sample.
  * It is INERT here: the corrected pick equals the raw routing-probe pick on ALL THREE corpora -- it
    never changes a pick, so it cannot rescue the two semantic-oracle cases the probe mis-picks.
  * Exact-key match is 1/3 (sympy only); the oracle is semantic on sklearn+matplotlib but both the
    probe and the correction pick directory.
  * Mechanism: developer fixes touch multiple files that usually sit in the SAME directory, so
    directory concentration C stays HIGH (0.84-0.90) even though the gold is multi-file. The (1-C)
    correction discounts high-C keys, so it discounts directory MOST -- reinforcing directory exactly
    when the semantic key is the oracle. The correction is miscalibrated for this gold.
  * Pre-registered hypotheses:
      H-WK1  corrected picks oracle >= 2/3            -> 1/3          FAIL
      H-WK2  corrected >= raw AND > raw on >= 1 corpus -> equal, 0 flips  FAIL
      H-WK3  pooled 12-corpus correct-key rate         -> raw 9/12, corrected 10/12 (OOS both 1/3)
  * Tax-regret stays small on 2/3 (0.00, +0.26) but is a real +2.06 pt miss on matplotlib.

NET (no verdict; operator decides): the which-key routing-probe selector is useful in-sample (8/9) but
its novel (1-C) concentration correction does NOT generalize to externally-authored multi-target gold;
we report it as an unvalidated heuristic with a characterized failure mode, not a second design law.
Frozen k=5 / k=9 which-key modules + digests unchanged.

Conventions: pure-stdlib, deterministic; reads the frozen new-corpus cells CSVs + the UNCHANGED
whichkey_predictor_widened for the in-sample 9; --self-test (known-answer incl. H-WK outcomes);
REPORT-DIGEST. Writes results/RESULTS-whichkey-swebench-oos.md. Draws no verdict. STOP for review.

Usage:
  python3 kb_bench/whichkey_swebench_oos.py --self-test
  python3 kb_bench/whichkey_swebench_oos.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
KEYS = ("directory", "semantic", "lexical")
OOS = ("sympy", "matplotlib", "sklearn")


def _agg(tag):
    rows = [r for r in csv.DictReader(open(DATA / f"whichkey-swebench-{tag}-cells.csv"))
            if r["key"] in KEYS]
    byk = defaultdict(list)
    for r in rows:
        byk[r["key"]].append(r)
    out = {}
    for k, cs in byk.items():
        out[k] = {
            "pt": sum(float(c["predicted_tax"]) for c in cs) / len(cs),
            "mt": sum(float(c["measured_tax"]) for c in cs) / len(cs),
            "C": float(cs[0]["C"]),
        }
    return out


def _picks(a):
    oracle = min(a, key=lambda k: (a[k]["mt"], k))
    raw = min(a, key=lambda k: (a[k]["pt"], k))
    conc = min(a, key=lambda k: (a[k]["pt"] * (1 - a[k]["C"]), a[k]["pt"], k))
    regret = round(a[conc]["mt"] - a[oracle]["mt"], 4)
    return {"oracle": oracle, "raw": raw, "conc": conc, "regret": regret}


def evaluate():
    per = {tag: _picks(_agg(tag)) for tag in OOS}
    raw_ok = sum(1 for p in per.values() if p["raw"] == p["oracle"])
    conc_ok = sum(1 for p in per.values() if p["conc"] == p["oracle"])
    flips = sum(1 for p in per.values() if p["conc"] != p["raw"])
    hwk1 = conc_ok >= 2
    hwk2 = (conc_ok >= raw_ok) and (conc_ok > raw_ok)  # strictly better somewhere
    # pooled over 9 in-sample (frozen) + 3 OOS
    try:
        sys.path.insert(0, str(HERE))
        from whichkey_predictor_widened import evaluate as wk_eval  # noqa: E402
        wr = wk_eval()
        raw_in = wr["raw_h"] if "raw_h" in wr else None
        conc_in = wr["conc_h"] if "conc_h" in wr else None
    except Exception:
        raw_in = conc_in = None
    return {"per": per, "raw_ok": raw_ok, "conc_ok": conc_ok, "flips": flips,
            "HWK1": hwk1, "HWK2": hwk2, "raw_in9": raw_in, "conc_in9": conc_in}


def digest(res) -> str:
    payload = {"per": {t: {k: res["per"][t][k] for k in ("oracle", "raw", "conc", "regret")}
                       for t in res["per"]},
               "raw_ok": res["raw_ok"], "conc_ok": res["conc_ok"], "flips": res["flips"],
               "HWK1": res["HWK1"], "HWK2": res["HWK2"]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _self_test() -> int:
    res = evaluate()
    exp = {
        "sympy": ("directory", "directory", "directory", 0.0),
        "sklearn": ("semantic", "directory", "directory", 0.26),
        "matplotlib": ("semantic", "directory", "directory", 2.06),
    }
    for tag, (o, r, c, reg) in exp.items():
        p = res["per"][tag]
        assert p["oracle"] == o and p["raw"] == r and p["conc"] == c, (tag, p)
        assert abs(p["regret"] - reg) < 0.02, (tag, p["regret"], reg)
    assert res["conc_ok"] == 1 and res["raw_ok"] == 1 and res["flips"] == 0, res
    assert res["HWK1"] is False and res["HWK2"] is False, res
    print("whichkey_swebench_oos --self-test PASS")
    print(f"REPORT-DIGEST {digest(res)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    res = evaluate()
    print(f"{'corpus':11} {'oracle':10} {'raw':10} {'corrected':10} regret")
    for tag in OOS:
        p = res["per"][tag]
        print(f"{tag:11} {p['oracle']:10} {p['raw']:10} {p['conc']:10} {p['regret']:+.2f}")
    print(f"\nH-WK1 corrected>=2/3 oracle: {res['HWK1']} ({res['conc_ok']}/3)")
    print(f"H-WK2 corrected>raw:        {res['HWK2']} (flips={res['flips']}, raw {res['raw_ok']}/3)")
    print("Correction is INERT out-of-sample (0 flips) and REFUTED (1/3). See memo.")
    print(f"REPORT-DIGEST {digest(res)}")
    print("\nSTOP for operator review. An honest negative; verdict is the persona's to pronounce.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

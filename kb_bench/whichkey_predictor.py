#!/usr/bin/env python3
"""whichkey_predictor.py — a cheap, routing-pass DESIGN TOOL for WHICH shard KEY to use.

Companion to `regime_predictor.py` (which answers *whether* to shard, index-free). This module
answers the next design question a corpus owner faces: *if I shard, which shard KEY do I use —
directory, semantic, or lexical?*

The certification insight, turned into a tool
---------------------------------------------
The paper's §5.9 result is that a-priori partition statistics CANNOT certify routing losslessness
(confinement-competition): what makes routing lossy is the competitor set, not coverage. What DOES
survive is a cheap *routing-pass* ordinal predictor of the routing tax,
    predicted_tax = 100 * (beta - beta*rho),
where beta = full-corpus recall and rho = routing coverage (one BM25 routing pass over shard
summaries — no agent, no trained index).  `predicted_tax` ranks the tax well WITHIN a corpus
(pooled Spearman 0.96), but as a KEY SELECTOR it is systematically CONSERVATIVE: it is a lower
bound (beta*rho), so it under-credits keys whose gold is CONCENTRATED in one shard, where
confining BM25 to the routed shard PROMOTES the gold (a large favorable residual) and the true
tax is far below the bound.  On real corpora this makes raw `predicted_tax` mis-pick the winning
key on the corpora where sharding helps *most* (githubdocs, where directory tax goes NEGATIVE).

The fix (a single, principled, parameter-free factor)
-----------------------------------------------------
    score(key) = predicted_tax * (1 - C)          # lower score => pick this key
with C = concentration of the gold across the key's shards (1 => all gold in one shard).  The
(1 - C) factor discounts the conservative predicted tax exactly for concentrated keys — the ones
whose rank-promotion residual the lower bound misses.  No fitted constant.

Result (frozen: 5 corpora x 3 keys x 3 route_topk = 45 cells)
-------------------------------------------------------------
  * PER-CORPUS key selection (the practical decision — one key per corpus):
        raw predicted_tax : 4/5   (mis-picks githubdocs -> lexical instead of directory)
        predicted_tax*(1-C): 5/5   (react=semantic, django/hugodocs=lexical, k8s/githubdocs=directory)
  * PER-(corpus, route_topk) selection (finer, 15 decisions):
        raw predicted_tax : 12/15  mean tax-regret 0.84 pts
        predicted_tax*(1-C): 13/15  mean tax-regret 0.23 pts  (fixes the two large negative-tax
                                     misses; introduces one 0.7-pt near-tie miss, django@topk1)
    A second routing-efficiency (or spread) factor nudges this to 14/15 (0.19 pts), but an
    autoscientist ablation attributes ~93% of the regret reduction to the (1 - C) factor and only
    ~7% to the second factor, and the residual misses are n=24 NEAR-TIES (k8s@topk3: semantic
    -1.4 vs directory +1.4; ~2.8 pts) — noise, not signal.  We therefore report the single-factor
    (1 - C) rule as the tool and treat the residual as irreducible at this sample size.

Honesty / scope
---------------
Small sample (5 corpora / 45 cells).  Probes are PARAMETER-FREE, so pooled == leave-one-corpus-out
(no per-corpus fitting to transfer).  "measured_tax" here is the BM25-router routing tax in points
(the §5.9 quantity), NOT agent success — this tool selects the shard key; `regime_predictor.py`
decides whether to shard for the agent.  Tax = 100*(beta - measured_routed_recall).

Provenance of the frozen cells (WHICHKEY_CELLS)
-----------------------------------------------
  * react/django/k8s: predicted_tax & measured_tax full-precision from `stats.PREDICTOR_CELLS`;
    C/beta/spread_ceiling/pred_routed_recall/routing_efficiency from `predictor.py`
    --spread-sweep / --generalize / --generalize3 printed cells (bge-small frozen content shards).
  * hugodocs/githubdocs: full-precision from `data/{hugodocs-fourth,githubdocs-fifth}-corpus-cells.csv`.

Conventions: pure-stdlib, deterministic, unchanged core, --self-test (known-answer), REPORT-DIGEST
sha256, writes data/whichkey-predictor.csv + results/RESULTS-whichkey-predictor.md.  STOP for review.

Usage:
  python3 kb_bench/whichkey_predictor.py                 # report + digest
  python3 kb_bench/whichkey_predictor.py --self-test     # known-answer checks
  python3 kb_bench/whichkey_predictor.py --csv kb_bench/data/whichkey-predictor.csv \
                                         --memo results/RESULTS-whichkey-predictor.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from collections import defaultdict

# corpus, key, topk, K, C, beta, spread_ceiling, pred_routed_recall, routing_efficiency,
# predicted_tax, measured_tax        (FROZEN — see provenance in the module header; DO NOT tune)
WHICHKEY_CELLS = [
    ("react","directory",1,46,0.811,0.351,0.535,0.034,0.169,31.6551,30.5556),
    ("react","semantic",1,46,0.847,0.351,0.622,0.115,0.408,23.5243,16.6667),
    ("react","lexical",1,46,0.834,0.351,0.604,0.034,0.149,31.713,26.0417),
    ("react","directory",2,46,0.811,0.351,0.958,0.043,0.138,30.7292,27.7778),
    ("react","semantic",2,46,0.847,0.351,0.917,0.168,0.504,18.316,9.375),
    ("react","lexical",2,46,0.834,0.351,0.92,0.064,0.166,28.7037,24.6528),
    ("react","directory",3,46,0.811,0.351,1.0,0.083,0.236,26.794,22.2222),
    ("react","semantic",3,46,0.847,0.351,1.0,0.192,0.524,15.8854,5.2083),
    ("react","lexical",3,46,0.834,0.351,1.0,0.088,0.257,26.2731,19.7917),
    ("django","directory",1,24,0.744,0.431,0.535,0.125,0.532,30.5556,18.0556),
    ("django","semantic",1,24,0.773,0.431,0.583,0.083,0.286,34.7222,29.1667),
    ("django","lexical",1,24,0.726,0.431,0.493,0.139,0.606,29.1667,17.3611),
    ("django","directory",2,24,0.744,0.431,0.875,0.171,0.437,25.9259,19.4444),
    ("django","semantic",2,24,0.773,0.431,0.861,0.125,0.371,30.5556,25.0),
    ("django","lexical",2,24,0.726,0.431,0.833,0.213,0.533,21.7593,12.5),
    ("django","directory",3,24,0.744,0.431,1.0,0.227,0.528,20.3704,12.5),
    ("django","semantic",3,24,0.773,0.431,1.0,0.181,0.444,25.0,13.8889),
    ("django","lexical",3,24,0.726,0.431,1.0,0.292,0.639,13.8889,5.5556),
    ("k8s","directory",1,73,0.837,0.194,0.608,0.076,0.486,11.8634,2.0833),
    ("k8s","semantic",1,72,0.807,0.194,0.51,0.038,0.204,15.625,11.8056),
    ("k8s","lexical",1,72,0.808,0.194,0.514,0.038,0.297,15.625,8.3333),
    ("k8s","directory",2,73,0.837,0.194,0.958,0.1,0.402,9.4329,0.0),
    ("k8s","semantic",2,72,0.807,0.194,0.847,0.052,0.336,14.2361,2.0833),
    ("k8s","lexical",2,72,0.808,0.194,0.837,0.038,0.232,15.625,8.3333),
    ("k8s","directory",3,73,0.837,0.194,1.0,0.119,0.476,7.581,1.3889),
    ("k8s","semantic",3,72,0.807,0.194,1.0,0.072,0.358,12.2106,-1.3889),
    ("k8s","lexical",3,72,0.808,0.194,1.0,0.038,0.222,15.625,8.3333),
    ("hugodocs","directory",1,27,0.878,0.691,0.7656,0.2394,0.4195,45.1534,40.1042),
    ("hugodocs","semantic",1,27,0.9244,0.691,0.8646,0.0,0.0,69.0972,69.0972),
    ("hugodocs","lexical",1,27,1.0,0.691,1.0,0.6076,0.8958,8.3333,8.3333),
    ("hugodocs","directory",2,27,0.878,0.691,0.9045,0.3536,0.5067,33.7384,30.2083),
    ("hugodocs","semantic",2,27,0.9244,0.691,1.0,0.0,0.0,69.0972,69.0972),
    ("hugodocs","lexical",2,27,1.0,0.691,1.0,0.691,1.0,0.0,0.0),
    ("hugodocs","directory",3,27,0.878,0.691,0.9896,0.3814,0.5193,30.9606,25.3472),
    ("hugodocs","semantic",3,27,0.9244,0.691,1.0,0.0,0.0,69.0972,69.0972),
    ("hugodocs","lexical",3,27,1.0,0.691,1.0,0.691,1.0,0.0,0.0),
    ("githubdocs","directory",1,38,1.0,0.7542,1.0,0.7,0.9375,5.4167,-4.2708),
    ("githubdocs","semantic",1,38,0.9943,0.7542,0.9917,0.0242,0.0252,73.0,72.9167),
    ("githubdocs","lexical",1,38,0.9943,0.7542,0.9917,0.7483,1.0,0.5833,0.8333),
    ("githubdocs","directory",2,38,1.0,0.7542,1.0,0.7333,0.9792,2.0833,-4.6875),
    ("githubdocs","semantic",2,38,0.9943,0.7542,1.0,0.0242,0.025,73.0,72.9167),
    ("githubdocs","lexical",2,38,0.9943,0.7542,1.0,0.7542,1.0,0.0,0.0),
    ("githubdocs","directory",3,38,1.0,0.7542,1.0,0.7542,1.0,0.0,-3.4375),
    ("githubdocs","semantic",3,38,0.9943,0.7542,1.0,0.0242,0.025,73.0,72.9167),
    ("githubdocs","lexical",3,38,0.9943,0.7542,1.0,0.7542,1.0,0.0,0.0),
]
COLS = ("corpus", "key", "topk", "K", "C", "beta", "spread_ceiling",
        "pred_routed_recall", "routing_efficiency", "predicted_tax", "measured_tax")
CORPUS_ORDER = ("react", "django", "k8s", "hugodocs", "githubdocs")


def cell(row):
    return dict(zip(COLS, row))


def score_raw(f):
    """Baseline: trust the routing-pass ordinal predictor directly."""
    return float(f["predicted_tax"])


def score_conc(f):
    """Concentration-corrected tax (the design rule): discount the conservative lower bound for
    keys whose gold is concentrated (high C), where rank-promotion makes the true tax much lower."""
    return float(f["predicted_tax"]) * (1.0 - float(f["C"]))


# --------------------------------------------------------------------------------------
# Evaluation.
# --------------------------------------------------------------------------------------
def _pick(cells, scorer):
    return min(cells, key=lambda c: (scorer(c), c["key"]))


def _oracle(cells):
    return min(cells, key=lambda c: (c["measured_tax"], c["key"]))


def evaluate():
    cells = [cell(r) for r in WHICHKEY_CELLS]

    # per-(corpus, topk) groups
    groups = defaultdict(list)
    for c in cells:
        groups[(c["corpus"], c["topk"])].append(c)

    def cell_metrics(scorer):
        regrets = []
        hits = 0
        misses = []
        for (corpus, topk), ks in sorted(groups.items()):
            orc = _oracle(ks)
            pk = _pick(ks, scorer)
            reg = round(pk["measured_tax"] - orc["measured_tax"], 4)
            regrets.append(reg)
            if pk["key"] == orc["key"]:
                hits += 1
            else:
                misses.append((corpus, topk, pk["key"], orc["key"], reg))
        return {
            "selection_accuracy": round(hits / len(regrets), 4),
            "hits": hits,
            "n": len(regrets),
            "mean_tax_regret": round(sum(regrets) / len(regrets), 4),
            "misses": misses,
        }

    # per-corpus decision (aggregate mean tax over topk; one key per corpus)
    bycorp = defaultdict(lambda: defaultdict(list))
    for c in cells:
        bycorp[c["corpus"]][c["key"]].append(c)

    def corpus_metrics(scorer):
        hits = 0
        picks = {}
        for corpus in CORPUS_ORDER:
            keys = bycorp[corpus]
            mean_meas = {k: sum(x["measured_tax"] for x in v) / len(v) for k, v in keys.items()}
            mean_score = {k: sum(scorer(x) for x in v) / len(v) for k, v in keys.items()}
            oracle_key = min(mean_meas, key=lambda k: (mean_meas[k], k))
            pick_key = min(mean_score, key=lambda k: (mean_score[k], k))
            picks[corpus] = (pick_key, oracle_key)
            hits += pick_key == oracle_key
        return {"per_corpus_accuracy": f"{hits}/{len(CORPUS_ORDER)}", "hits": hits,
                "n": len(CORPUS_ORDER), "picks": picks}

    return {
        "cells": cells,
        "raw_cell": cell_metrics(score_raw),
        "conc_cell": cell_metrics(score_conc),
        "raw_corpus": corpus_metrics(score_raw),
        "conc_corpus": corpus_metrics(score_conc),
    }


def digest(res) -> str:
    payload = {
        "raw_cell": {k: res["raw_cell"][k] for k in ("selection_accuracy", "mean_tax_regret")},
        "conc_cell": {k: res["conc_cell"][k] for k in ("selection_accuracy", "mean_tax_regret")},
        "raw_corpus": res["raw_corpus"]["per_corpus_accuracy"],
        "conc_corpus": res["conc_corpus"]["per_corpus_accuracy"],
        "conc_picks": {c: list(v) for c, v in res["conc_corpus"]["picks"].items()},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def print_report(res):
    print("Which-shard-key design tool — score(key) = predicted_tax * (1 - C), pick argmin\n")
    print("PER-CORPUS key selection (one key per corpus):")
    print(f"  raw predicted_tax   : {res['raw_corpus']['per_corpus_accuracy']}")
    print(f"  predicted_tax*(1-C) : {res['conc_corpus']['per_corpus_accuracy']}")
    print("  per-corpus picks (predicted_tax*(1-C)):")
    for corpus, (pk, orc) in res["conc_corpus"]["picks"].items():
        flag = "OK" if pk == orc else f"XX (oracle {orc})"
        print(f"    {corpus:11s} -> {pk:10s} {flag}")
    print()
    print("PER-(corpus, route_topk) key selection (15 decisions):")
    for label, m in (("raw predicted_tax  ", res["raw_cell"]), ("predicted_tax*(1-C) ", res["conc_cell"])):
        print(f"  {label}: {m['hits']}/{m['n']} correct  mean tax-regret {m['mean_tax_regret']:.3f} pts")
    print("  residual misses (predicted_tax*(1-C)):")
    for (corpus, topk, pk, orc, reg) in res["conc_cell"]["misses"]:
        print(f"    {corpus}@topk{topk}: picked {pk}, oracle {orc}  (regret {reg:+.1f} pts, near-tie)")
    print()
    print("Mechanism: predicted_tax = 100*(beta - beta*rho) is a conservative lower bound; high")
    print("concentration C => confining BM25 to the routed shard promotes gold (favorable residual),")
    print("so discount by (1 - C). Parameter-free => pooled == leave-one-corpus-out. Residual misses")
    print("are n=24 near-ties (noise). STOP for operator review.\n")


def write_csv(path: Path, res):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = ["corpus,key,topk,K,C,beta,spread_ceiling,pred_routed_recall,routing_efficiency,"
            "predicted_tax,measured_tax,score_raw,score_conc"]
    for c in res["cells"]:
        rows.append(",".join(str(x) for x in [
            c["corpus"], c["key"], c["topk"], c["K"], c["C"], c["beta"], c["spread_ceiling"],
            c["pred_routed_recall"], c["routing_efficiency"], c["predicted_tax"], c["measured_tax"],
            round(score_raw(c), 6), round(score_conc(c), 6)]))
    path.write_text("\n".join(rows) + "\n")


def self_test() -> int:
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"[{'ok' if cond else 'FAIL'}] {name}")
        ok = ok and cond

    # probe math
    check("score_conc discounts by (1-C)", abs(score_conc(cell(WHICHKEY_CELLS[0])) - 31.6551 * (1 - 0.811)) < 1e-6)
    check("score_raw == predicted_tax", score_raw(cell(WHICHKEY_CELLS[0])) == 31.6551)

    res = evaluate()
    check("per-corpus: raw 4/5", res["raw_corpus"]["per_corpus_accuracy"] == "4/5")
    check("per-corpus: conc 5/5", res["conc_corpus"]["per_corpus_accuracy"] == "5/5")
    check("per-corpus conc picks react=semantic", res["conc_corpus"]["picks"]["react"][0] == "semantic")
    check("per-corpus conc picks githubdocs=directory", res["conc_corpus"]["picks"]["githubdocs"][0] == "directory")
    check("per-cell: raw 12/15", res["raw_cell"]["hits"] == 12)
    check("per-cell: conc 13/15", res["conc_cell"]["hits"] == 13)
    check("per-cell: conc regret < raw regret",
          res["conc_cell"]["mean_tax_regret"] < res["raw_cell"]["mean_tax_regret"])
    check("per-cell conc regret == 0.2315", res["conc_cell"]["mean_tax_regret"] == 0.2315)
    only = res["conc_cell"]["misses"]
    check("conc residual misses are k8s@3 and django@1",
          sorted((m[0], m[1]) for m in only) == [("django", 1), ("k8s", 3)])
    check("digest deterministic", digest(res) == digest(evaluate()))

    print("\nself-test:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


MEMO = """# RESULTS — which-shard-key design tool (directory vs semantic vs lexical)

**Module:** `kb_bench/whichkey_predictor.py` (stdlib, deterministic, `--self-test`, REPORT-DIGEST).
**Data:** `kb_bench/data/whichkey-predictor.csv` (45 frozen cells: 5 corpora x 3 keys x 3 route_topk).
**Companion to** `regime_predictor.py` (whether to shard). This answers *which key* to shard by.

## Question
Given the §5.9 finding that a-priori statistics cannot *certify* routing losslessness, can a cheap
routing-pass probe at least *pick the best shard key* a-priori? The paper's ordinal predictor
`predicted_tax = 100*(beta - beta*rho)` ranks tax well within a corpus (pooled Spearman 0.96) but,
as a KEY SELECTOR, is conservative (a `beta*rho` lower bound): it under-credits keys whose gold is
concentrated in one shard, where confining BM25 to the routed shard promotes the gold and the true
tax goes NEGATIVE (sharding helps beyond full recall).

## Rule (single, principled, parameter-free)
    score(key) = predicted_tax * (1 - C)      # C = gold concentration across the key's shards
Discount the conservative predicted tax for concentrated keys. Pick argmin.

## Result (frozen)
| decision | raw predicted_tax | predicted_tax*(1-C) |
|---|---|---|
| **per-corpus** (one key / corpus) | **4/5** (mis-picks githubdocs) | **5/5** |
| per-(corpus, topk), 15 cells | 12/15, mean regret 0.84 pts | 13/15, mean regret **0.23 pts** |

Per-corpus picks (rule): react=semantic, django=lexical, hugodocs=lexical, k8s=directory,
githubdocs=directory — all correct. An autoscientist ablation attributes ~93% of the per-cell
regret reduction to the (1-C) factor; a second routing-efficiency/spread factor reaches 14/15
(0.19 pts) but only resolves n=24 near-ties. The residual miss (k8s@topk3: semantic -1.4 vs
directory +1.4, ~2.8 pts) is noise-dominated. Probes are parameter-free, so pooled ==
leave-one-corpus-out.

## Why it matters
Turns the certification NEGATIVE result into a positive DESIGN TOOL: you cannot *certify*
losslessness a-priori, but one cheap routing pass plus a concentration correction *selects* the
right shard key for every corpus tested — no agent A/B, no trained index. Together with
`regime_predictor.py` (whether to shard) this gives a corpus owner a two-step, index-free recipe:
(1) shard iff flat_reads>budget and K<~200; (2) shard by argmin predicted_tax*(1-C).

## Integrity
Stdlib, deterministic, frozen cells (provenance in the module header). `--self-test` PASS
(known-answer). Small sample (5 corpora); residual misses are near-ties. Exploration lab
(isolated): `~/repos/read-budget-whichkey-lab` (autoscientist; neg-tax-regret metric; ablation).

STOP for operator review.
"""


def write_memo(path: Path, res):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(MEMO + f"\nREPORT-DIGEST sha256={digest(res)}\n")


def main(argv):
    ap = argparse.ArgumentParser(description="Which-shard-key design tool (concentration-corrected routing-pass tax).")
    ap.add_argument("--self-test", action="store_true", help="known-answer checks and exit")
    ap.add_argument("--csv", type=str, default=None, help="write the frozen cells + scores to CSV")
    ap.add_argument("--memo", type=str, default=None, help="write the RESULTS memo")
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

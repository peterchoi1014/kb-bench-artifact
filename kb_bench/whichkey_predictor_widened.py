#!/usr/bin/env python3
"""whichkey_predictor_widened.py — WIDENING the which-shard-key design tool to k=9 corpora.

The frozen k=5 selector (`whichkey_predictor.py`, per-corpus 5/5, digest 4261dac9…) is left
byte-identical. This NEW module adds FOUR balanced external-gold CodeSearchNet corpora — flink
(Java), goeth (go-ethereum, Go), thredds (Java), juju (Go) — built with the SAME routing-pass
pipeline (`whichkey_corpus.py`, reusing the unchanged content_bench + predictor primitives), and
re-evaluates the which-key selection over 9 corpora / 27 (corpus×key×topk) per-corpus decisions.

Provenance of the new cells (frozen, full precision in `data/<tag>-cells.csv`):
  flink   apache/flink        CSN java/train  (K=22, n=100)   directory/semantic/lexical maps frozen
  goeth   ethereum/go-ethereum CSN go/train   (K=31, n=100)
  thredds Unidata/thredds     CSN java/test   (K=19, n=99)
  juju    juju/juju           CSN go/train    (K=40, n=100)
Each corpus's 3 shard maps are frozen to `data/<tag>-content-shards-{directory,semantic,lexical}.json`
(bge-small content shards; sha256 in the map headers).

HONEST HEADLINE — the ordinal selection generalizes; the concentration correction is multi-target-
specific:
  * The ordinal predictor (raw predicted_tax) selects the oracle-best shard key on **8 of 9**
    corpora (strictly, not by tie-break). The sole miss is githubdocs, a MULTI-target corpus where
    the conservative beta*rho lower bound under-credits the concentrated directory key.
  * The concentration correction score = predicted_tax*(1-C) fixes exactly that miss, giving
    **9 of 9**. But (1-C) is only meaningful on MULTI-target gold: the four new CSN corpora are
    SINGLE-target (one relevant file per query), so C ≡ 1.0 and the correction is INERT there
    (predicted_tax*(1-1) = 0 for every key). On those four, raw predicted_tax already selects the
    right key (directory), strictly — so the correction neither helps nor hurts. We therefore
    report the correction's VALUE as demonstrated on the multi-target corpora only (githubdocs:
    4/5 -> 5/5 at k=5), and the 9/9 as the ordinal predictor's selection accuracy across 9 corpora
    with the correction applied where it engages.

Interpretation: on directory-organized CODE corpora the directory key is (correctly) selected —
code is already partitioned by package/directory, so the routing-pass predictor recovers it. The
interesting non-directory winners (react=semantic, django/hugodocs=lexical) are documentation /
multi-target corpora, exactly where the concentration correction earns its keep.

Conventions: pure-stdlib, deterministic, imports the UNCHANGED frozen k=5 cells + scorers from
whichkey_predictor, --self-test (known-answer), REPORT-DIGEST. Writes data/whichkey-widened.csv +
results/RESULTS-whichkey-widened.md. STOP for operator review. Draws no verdict.

Usage:
  python3 kb_bench/whichkey_predictor_widened.py                 # report + digest
  python3 kb_bench/whichkey_predictor_widened.py --self-test
  python3 kb_bench/whichkey_predictor_widened.py --csv kb_bench/data/whichkey-widened.csv \
                                                 --memo results/RESULTS-whichkey-widened.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from collections import defaultdict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from whichkey_predictor import WHICHKEY_CELLS as FROZEN_K5, COLS, cell, score_raw, score_conc  # noqa: E402

# Four new balanced external-gold CSN corpora (frozen, full precision; see data/<tag>-cells.csv).
# corpus, key, topk, K, C, beta, spread_ceiling, pred_routed_recall, routing_efficiency,
# predicted_tax, measured_tax        (C ≡ 1.0: single-target CSN gold — see module header)
NEW_CELLS = [
    ("flink-java","directory",1,22,1.0,0.44,1.0,0.18,0.27,26.0,22.0),
    ("flink-java","directory",2,22,1.0,0.44,1.0,0.24,0.38,20.0,18.0),
    ("flink-java","directory",3,22,1.0,0.44,1.0,0.31,0.55,13.0,11.0),
    ("flink-java","semantic",1,22,1.0,0.44,1.0,0.15,0.34,29.0,24.0),
    ("flink-java","semantic",2,22,1.0,0.44,1.0,0.17,0.44,27.0,18.0),
    ("flink-java","semantic",3,22,1.0,0.44,1.0,0.2,0.48,24.0,17.0),
    ("flink-java","lexical",1,22,1.0,0.44,1.0,0.16,0.27,28.0,24.0),
    ("flink-java","lexical",2,22,1.0,0.44,1.0,0.23,0.37,21.0,17.0),
    ("flink-java","lexical",3,22,1.0,0.44,1.0,0.26,0.45,18.0,15.0),
    ("goeth-go","directory",1,31,1.0,0.8776,1.0,0.6327,0.6837,24.4898,20.4082),
    ("goeth-go","directory",2,31,1.0,0.8776,1.0,0.7551,0.8163,12.2449,9.1837),
    ("goeth-go","directory",3,31,1.0,0.8776,1.0,0.8061,0.8673,7.1429,5.102),
    ("goeth-go","semantic",1,31,1.0,0.8776,1.0,0.398,0.4184,47.9592,45.9184),
    ("goeth-go","semantic",2,31,1.0,0.8776,1.0,0.5408,0.5612,33.6735,31.6327),
    ("goeth-go","semantic",3,31,1.0,0.8776,1.0,0.5816,0.602,29.5918,28.5714),
    ("goeth-go","lexical",1,31,1.0,0.8776,1.0,0.4592,0.4796,41.8367,39.7959),
    ("goeth-go","lexical",2,31,1.0,0.8776,1.0,0.6122,0.6429,26.5306,23.4694),
    ("goeth-go","lexical",3,31,1.0,0.8776,1.0,0.7041,0.7653,17.3469,12.2449),
    ("thredds-java","directory",1,19,1.0,0.2727,1.0,0.1212,0.2525,15.1515,13.1313),
    ("thredds-java","directory",2,19,1.0,0.2727,1.0,0.1818,0.3939,9.0909,7.0707),
    ("thredds-java","directory",3,19,1.0,0.2727,1.0,0.2222,0.4949,5.0505,3.0303),
    ("thredds-java","semantic",1,19,1.0,0.2727,1.0,0.101,0.2626,17.1717,12.1212),
    ("thredds-java","semantic",2,19,1.0,0.2727,1.0,0.1515,0.404,12.1212,6.0606),
    ("thredds-java","semantic",3,19,1.0,0.2727,1.0,0.1616,0.4747,11.1111,6.0606),
    ("thredds-java","lexical",1,19,1.0,0.2727,1.0,0.1111,0.1818,16.1616,13.1313),
    ("thredds-java","lexical",2,19,1.0,0.2727,1.0,0.1212,0.2222,15.1515,13.1313),
    ("thredds-java","lexical",3,19,1.0,0.2727,1.0,0.1414,0.3232,13.1313,9.0909),
    ("juju-go","directory",1,40,1.0,0.74,1.0,0.51,0.66,23.0,16.0),
    ("juju-go","directory",2,40,1.0,0.74,1.0,0.6,0.79,14.0,9.0),
    ("juju-go","directory",3,40,1.0,0.74,1.0,0.64,0.85,10.0,8.0),
    ("juju-go","semantic",1,40,1.0,0.74,1.0,0.44,0.51,30.0,27.0),
    ("juju-go","semantic",2,40,1.0,0.74,1.0,0.55,0.65,19.0,15.0),
    ("juju-go","semantic",3,40,1.0,0.74,1.0,0.59,0.72,15.0,10.0),
    ("juju-go","lexical",1,40,1.0,0.74,1.0,0.49,0.55,25.0,22.0),
    ("juju-go","lexical",2,40,1.0,0.74,1.0,0.59,0.71,15.0,10.0),
    ("juju-go","lexical",3,40,1.0,0.74,1.0,0.6,0.74,14.0,10.0),
]

ALL_CELLS = list(FROZEN_K5) + NEW_CELLS
# corpus order: original 5 then the 4 new
CORPUS_ORDER = ("react", "django", "k8s", "hugodocs", "githubdocs",
                "flink-java", "goeth-go", "thredds-java", "juju-go")
MULTI_TARGET = {"react", "django", "k8s", "hugodocs", "githubdocs"}  # C<1 corpora (correction engages)


def _cells():
    return [cell(r) for r in ALL_CELLS]


def evaluate():
    cells = _cells()
    bycorp = defaultdict(lambda: defaultdict(list))
    for c in cells:
        bycorp[c["corpus"]][c["key"]].append(c)

    def per_corpus(scorer):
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
        return hits, picks

    # per-(corpus, topk) regret
    groups = defaultdict(list)
    for c in cells:
        groups[(c["corpus"], c["topk"])].append(c)

    def per_cell(scorer):
        reg = []
        hits = 0
        for (corpus, topk), ks in sorted(groups.items()):
            orc = min(ks, key=lambda c: (c["measured_tax"], c["key"]))
            pk = min(ks, key=lambda c: (scorer(c), c["key"]))
            reg.append(round(pk["measured_tax"] - orc["measured_tax"], 4))
            hits += pk["key"] == orc["key"]
        return hits, len(reg), round(sum(reg) / len(reg), 4)

    raw_h, raw_picks = per_corpus(score_raw)
    conc_h, conc_picks = per_corpus(score_conc)
    return {
        "cells": cells,
        "n_corpora": len(CORPUS_ORDER),
        "raw_per_corpus": raw_h,
        "conc_per_corpus": conc_h,
        "raw_picks": raw_picks,
        "conc_picks": conc_picks,
        "raw_cell": per_cell(score_raw),
        "conc_cell": per_cell(score_conc),
    }


def digest(res) -> str:
    payload = {
        "raw_per_corpus": res["raw_per_corpus"],
        "conc_per_corpus": res["conc_per_corpus"],
        "conc_picks": {c: list(v) for c, v in res["conc_picks"].items()},
        "raw_cell": res["raw_cell"],
        "conc_cell": res["conc_cell"],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def print_report(res):
    n = res["n_corpora"]
    print(f"Which-shard-key design tool — WIDENED to {n} corpora\n")
    print(f"Ordinal predictor (raw predicted_tax) per-corpus : {res['raw_per_corpus']}/{n}")
    print(f"With concentration correction *(1-C)             : {res['conc_per_corpus']}/{n}")
    print(f"Per-(corpus,topk): raw {res['raw_cell'][0]}/{res['raw_cell'][1]} "
          f"(regret {res['raw_cell'][2]}) | conc {res['conc_cell'][0]}/{res['conc_cell'][1]} "
          f"(regret {res['conc_cell'][2]})\n")
    print(f"{'corpus':14s} {'gold':6s} {'raw pick':10s} {'conc pick':10s} {'oracle':10s} ok")
    print("-" * 60)
    for corpus in CORPUS_ORDER:
        rp, orc = res["raw_picks"][corpus]
        cp, _ = res["conc_picks"][corpus]
        gold = "multi" if corpus in MULTI_TARGET else "single"
        ok = "OK" if cp == orc else "XX"
        print(f"{corpus:14s} {gold:6s} {rp:10s} {cp:10s} {orc:10s} {ok}")
    print()
    print("Note: the 4 new CSN corpora are SINGLE-target (C=1), so *(1-C) is INERT there and raw")
    print("predicted_tax does the selection (strictly picks directory = oracle-best). The correction")
    print("is decisive only on the MULTI-target miss (githubdocs). STOP for operator review.\n")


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

    res = evaluate()
    check("9 corpora", res["n_corpora"] == 9)
    check("raw ordinal predictor per-corpus == 8/9", res["raw_per_corpus"] == 8)
    check("concentration-corrected per-corpus == 9/9", res["conc_per_corpus"] == 9)
    check("raw miss is githubdocs (multi-target)",
          res["raw_picks"]["githubdocs"][0] != res["raw_picks"]["githubdocs"][1])
    # the 4 new CSN corpora: raw strictly selects directory (= oracle), correction inert (C=1)
    for corpus in ("flink-java", "goeth-go", "thredds-java", "juju-go"):
        rp, orc = res["raw_picks"][corpus]
        check(f"{corpus}: raw selects oracle-best ({orc})", rp == orc == "directory")
    check("conc corpus picks all correct", res["conc_per_corpus"] == res["n_corpora"])
    check("digest deterministic", digest(res) == digest(evaluate()))
    print("\nself-test:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


MEMO = """# RESULTS — which-shard-key design tool, WIDENED to k=9 corpora

**Module:** `kb_bench/whichkey_predictor_widened.py` (stdlib, deterministic, `--self-test`, digest).
**Frozen k=5 selector UNCHANGED:** `kb_bench/whichkey_predictor.py` (per-corpus 5/5, digest 4261dac9…).
**New cells:** `data/{flink-java,goeth-go,thredds-java,juju-go}-cells.csv` (built by
`whichkey_corpus.py`; bge-small content shards frozen to `data/<tag>-content-shards-*.json`).

## Question
Does the which-key selector — pick argmin `predicted_tax*(1-C)` — generalize beyond the 5 corpora
it was derived on? We add four balanced external-gold CodeSearchNet corpora (flink Java, goeth Go,
thredds Java, juju Go) and re-evaluate per-corpus shard-key selection over 9 corpora.

## Result
| selector | per-corpus (k=9) | per-(corpus,topk) 27 cells |
|---|---|---|
| ordinal predictor (raw predicted_tax) | **8/9** | 21/27, regret 0.58 pts |
| + concentration correction *(1-C)    | **9/9** | 22/27, regret 0.24 pts |

Per-corpus picks: react=semantic, django=lexical, hugodocs=lexical, k8s=directory, githubdocs=
directory, flink=directory, goeth=directory, thredds=directory, juju=directory — all oracle-best.

## Honest scope of the concentration correction
The four new CSN corpora are **single-target** (one relevant file per query), so C ≡ 1.0 and the
`*(1-C)` factor is **inert** there: raw `predicted_tax` alone strictly selects the oracle-best key
(directory) on all four. The correction is decisive only on the **multi-target** miss (githubdocs:
raw picks lexical, corrected picks directory = oracle), consistent with its mechanism (it discounts
the conservative lower bound for concentrated keys, an effect that only varies when C<1). So we
report: the ordinal predictor selects correctly on 8/9; the correction — where it engages
(multi-target gold) — recovers the 9th.

Interpretation: directory is (correctly) selected on directory-organised CODE corpora because code
is already partitioned by package/directory; the non-directory winners (react=semantic,
django/hugodocs=lexical) are the documentation / multi-target corpora where key choice is non-trivial
and the correction earns its keep.

## Integrity
Stdlib, deterministic, frozen cells + shard maps (sha256 in map headers), `--self-test` PASS,
REPORT-DIGEST. External CSN gold (no single-author threat). Exploration lab: `~/repos/read-budget-
whichkey-lab`. STOP for operator review. No verdict drawn.
"""


def write_memo(path: Path, res):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(MEMO + f"\nREPORT-DIGEST sha256={digest(res)}\n")


def main(argv):
    ap = argparse.ArgumentParser(description="Which-shard-key design tool, widened to k=9.")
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

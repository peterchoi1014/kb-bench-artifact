#!/usr/bin/env python3
"""regime_predictor_widened.py — WIDENING the read-budget regime predictor to k=8 corpora.

The frozen 5-corpus predictor (`regime_predictor.py`, LOCO 0.909, digest 0e7cd38f…) is left
byte-identical. This NEW module adds THREE structurally distinct corpora — github-docs (hand
docs gold), thredds (external CodeSearchNet java/test), juju (external CodeSearchNet go/train) —
each swept over R∈{5,10,20,40} with the gpt-4.1 (the internal endpoint, temp 0) agent (mono vs sharded:directory),
and re-evaluates the design rule over 8 corpora / 23 cells. Provenance for the new cells:
  github-docs  results/agent-trace-githubdocs-gpt-4.1_2025-04-14-traces.jsonl   (n=24)
  thredds      results/agent-trace-thredds-java-gpt-4.1_2025-04-14-traces.jsonl (n=99, CSN java/test)
  juju         results/agent-trace-juju-go-gpt-4.1_2025-04-14-traces.jsonl      (n=100, CSN go/train)

HONEST HEADLINE (pre-registered predictions in results/PREREG-regime-widening.md FAILED for the
high-budget cells): the ORIGINAL rule's budget term does NOT generalize. On broad corpora the
monolithic agent does NOT recover as the read budget grows (github-docs mono=0.125 even at R=40),
so directory-sharding helps roughly BUDGET-INDEPENDENTLY whenever the flat manifest is non-trivial
and routing is tractable. Concretely:
  * BUDGET-DEPENDENT rule (canonical published form, ×1/(1+K/50)): shard iff flat_reads > budget
    AND K<200  ->  LOCO 0.783 / 23   (down from 0.909 at k=5)
  * BUDGET-INDEPENDENT rule (widened): shard iff flat_reads > ~4 AND K<200  ->  LOCO 0.870 / 23
The budget-independent LOCO is robust to the exact size floor (flat>2..5), the K-gate (200..300),
and the routing-tractability weight. The SOLE systematic error is django@{10,20,40}: the same
irreducible gold-position confound that was the single miss at k=5 (monolithic recovers only when
django's gold sits in the first flat-manifest pages, which byte-size cannot see).

KNIFE-EDGE / reconciliation with the exploration lab (~/repos/read-budget-regime-lab): juju@R5 has
advantage EXACTLY +0.10 (mono 0.11, dir 0.21). This module rounds the advantage (-> HELP, LOCO
0.870); the autoscientist lab harness uses a strict float compare (0.21-0.11=0.0999… < 0.10 -> no-
HELP, LOCO 0.826) and a slightly different algebraic budget baseline (flat>budget − K/500 -> 0.565).
The qualitative finding is identical under every convention: the budget term does NOT generalize,
the budget-independent size+K rule recovers LOCO to the mid-0.80s, and django is the only
systematic confound. Report the budget-independent rule as LOCO ≈ 0.83–0.87 (convention-dependent
on one knife-edge cell), a large, robust gain over the budget-dependent rule.

This module DRAWS NO VERDICT on whether to promote the budget-independent rule to the paper's
headline; it reports both forms and STOPS for operator review.

  python3 kb_bench/regime_predictor_widened.py --self-test
  python3 kb_bench/regime_predictor_widened.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

# corpus, budget, flat_reads, router_reads, K, n_files, n, mono, dir
REGIME_CELLS = [
    ("react",   5,  55,  1, 46,  6582,  28, 0.036, 0.714),
    ("react",  10,  55,  1, 46,  6582,  28, 0.036, 0.786),
    ("react",  20,  55,  1, 46,  6582,  28, 0.036, 0.750),
    ("react",  40,  55,  1, 46,  6582,  28, 0.036, 0.714),
    ("django",  5,  18,  1, 24,  2877,  24, 0.250, 0.958),
    ("django", 10,  18,  1, 24,  2877,  24, 0.917, 0.958),
    ("django", 20,  18,  1, 24,  2877,  24, 0.958, 0.958),
    ("django", 40,  18,  1, 24,  2877,  24, 0.958, 0.958),
    ("k8s",    10, 150,  1, 73, 16266,  30, 0.133, 0.500),
    ("qiskit", 10,   2,  1, 20,   165, 100, 0.670, 0.540),
    ("union",  10,  41,  2, 680,  4952, 100, 0.010, 0.010),
    # --- WIDENING (2026-07-09): 3 new corpora x R∈{5,10,20,40} = 12 cells ---
    ("github-docs",  5, 18, 1, 38, 3660, 24, 0.125, 0.9583),
    ("github-docs", 10, 18, 1, 38, 3660, 24, 0.125, 0.9583),
    ("github-docs", 20, 18, 1, 38, 3660, 24, 0.125, 0.9583),
    ("github-docs", 40, 18, 1, 38, 3660, 24, 0.125, 0.9583),
    ("thredds",  5,  6, 1, 19,  913, 99, 0.0505, 0.1616),
    ("thredds", 10,  6, 1, 19,  913, 99, 0.0505, 0.1717),
    ("thredds", 20,  6, 1, 19,  913, 99, 0.0505, 0.1515),
    ("thredds", 40,  6, 1, 19,  913, 99, 0.0505, 0.1515),
    ("juju",  5, 16, 1, 40, 1711, 100, 0.11, 0.21),
    ("juju", 10, 16, 1, 40, 1711, 100, 0.10, 0.22),
    ("juju", 20, 16, 1, 40, 1711, 100, 0.10, 0.23),
    ("juju", 40, 16, 1, 40, 1711, 100, 0.10, 0.24),
]
COLS = ("corpus", "budget", "flat_reads", "router_reads", "K", "n_files", "n", "mono", "dir")
HELP = 0.10
K0 = 50.0
KMAX = 200.0
FLAT_FLOOR = 4.0   # budget-independent size floor (flat_reads > FLAT_FLOOR); robust over 2..5


def cell(row):
    return dict(zip(COLS, row))


# ---- the two rules under comparison (both consume ONLY a-priori features) ---------------------
def score_budget(flat_reads, budget, K):
    """ORIGINAL (k=5) rule: manifest overflows the READ BUDGET, gated by routing tractability."""
    gate = 1.0 if flat_reads > budget else 0.0
    return gate * (1.0 / (1.0 + K / K0))


def rule_budget(flat_reads, budget, K):
    return (flat_reads > budget) and (K < KMAX)


def score_size(flat_reads, budget, K):
    """WIDENED rule: BUDGET-INDEPENDENT. Manifest is non-trivial (size floor) AND K tractable."""
    gate = 1.0 if (flat_reads > FLAT_FLOOR and K < KMAX) else 0.0
    return gate * (1.0 / (1.0 + K / K0))


def rule_size(flat_reads, budget, K):
    return (flat_reads > FLAT_FLOOR) and (K < KMAX)


# ---- metrics (stdlib) -------------------------------------------------------------------------
def spearman(xs, ys):
    n = len(xs)

    def rank(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2.0 + 1
            i = j + 1
        return r

    rx, ry = rank(xs), rank(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return 0.0 if dx == 0 or dy == 0 else num / (dx * dy)


def _best_split(scores, labels):
    cand = sorted(set(scores))
    splits = [-1e18] + [(cand[i] + cand[i + 1]) / 2 for i in range(len(cand) - 1)] + [1e18]
    best_acc, best_t = -1.0, 0.0
    for t in splits:
        acc = sum(1 for s, l in zip(scores, labels) if (1 if s >= t else 0) == l) / len(labels)
        if acc > best_acc:
            best_acc, best_t = acc, t
    return best_t, best_acc


def evaluate(score_fn, rule_fn):
    cells = [cell(r) for r in REGIME_CELLS]
    for c in cells:
        c["adv"] = round(c["dir"] - c["mono"], 4)
        c["label"] = 1 if c["adv"] >= HELP else 0
        c["score"] = score_fn(c["flat_reads"], c["budget"], c["K"])
        c["rule"] = 1 if rule_fn(c["flat_reads"], c["budget"], c["K"]) else 0
    corpora = sorted({c["corpus"] for c in cells})
    correct = total = 0
    per_corpus = {}
    for held in corpora:
        tr = [(c["score"], c["label"]) for c in cells if c["corpus"] != held]
        te = [(c["score"], c["label"]) for c in cells if c["corpus"] == held]
        if len({l for _, l in tr}) < 2:
            t = 0.0
        else:
            t, _ = _best_split([s for s, _ in tr], [l for _, l in tr])
        hits = sum(1 for s, l in te if (1 if s >= t else 0) == l)
        per_corpus[held] = (hits, len(te))
        correct += hits
        total += len(te)
    scores = [c["score"] for c in cells]
    advs = [c["adv"] for c in cells]
    labels = [c["label"] for c in cells]
    rule_hits = sum(1 for c in cells if c["rule"] == c["label"])
    return {
        "cells": cells,
        "loco_accuracy": round(correct / total, 4),
        "loco_per_corpus": per_corpus,
        "spearman": round(spearman(scores, advs), 4),
        "insample_accuracy": round(_best_split(scores, labels)[1], 4),
        "binary_rule_accuracy": round(rule_hits / len(cells), 4),
        "n_cells": len(cells),
        "n_corpora": len(corpora),
    }


def digest(res_b, res_s) -> str:
    payload = {
        "budget": {"loco": res_b["loco_accuracy"], "rule": res_b["binary_rule_accuracy"]},
        "size": {"loco": res_s["loco_accuracy"], "rule": res_s["binary_rule_accuracy"],
                 "spearman": res_s["spearman"]},
        "cells": [[c["corpus"], c["budget"], c["flat_reads"], c["K"], c["adv"], c["label"]]
                  for c in res_s["cells"]],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def print_report(res_b, res_s):
    print("Read-budget regime predictor — WIDENED to 8 corpora / 23 cells\n")
    print("Two candidate cheap, index-free rules (both use ONLY a-priori features):")
    print("  BUDGET-DEPENDENT (original): SHARD iff flat_reads > budget AND K < 200")
    print(f"  BUDGET-INDEPENDENT (widened): SHARD iff flat_reads > {FLAT_FLOOR:.0f} AND K < 200")
    print(f"Help label:  measured advantage (dir - mono) >= +{HELP:.2f}\n")
    hdr = (f"{'corpus':12s} {'R':>3s} {'flat':>5s} {'K':>4s} {'mono':>6s} {'dir':>6s} {'adv':>7s} "
           f"{'lab':>3s} {'ruleB':>5s} {'ruleS':>5s}")
    print(hdr)
    print("-" * len(hdr))
    cb = {(c["corpus"], c["budget"]): c for c in res_b["cells"]}
    for c in res_s["cells"]:
        b = cb[(c["corpus"], c["budget"])]
        print(f"{c['corpus']:12s} {c['budget']:>3d} {c['flat_reads']:>5d} {c['K']:>4d} "
              f"{c['mono']:>6.3f} {c['dir']:>6.3f} {c['adv']:>+7.3f} {c['label']:>3d} "
              f"{b['rule']:>5d} {c['rule']:>5d}")
    print()
    for name, res in (("BUDGET-DEPENDENT (original)", res_b), ("BUDGET-INDEPENDENT (widened)", res_s)):
        pcs = "  ".join(f"{k}:{h}/{n}" for k, (h, n) in sorted(res["loco_per_corpus"].items()))
        print(f"{name}")
        print(f"  LOCO (leave-one-corpus-out) : {res['loco_accuracy']:.4f}  "
              f"over {res['n_corpora']} corpora / {res['n_cells']} cells")
        print(f"  per-corpus LOCO             : {pcs}")
        print(f"  binary-rule accuracy        : {res['binary_rule_accuracy']:.4f}   "
              f"in-sample split: {res['insample_accuracy']:.4f}   "
              f"spearman(score,adv): {res['spearman']:.4f}\n")
    print("Finding: the budget term does NOT generalize (monolithic does not recover as the read")
    print("budget grows on broad corpora; github-docs mono=0.125 even at R=40). The budget-")
    print("independent size+K rule recovers LOCO to ~0.83-0.87 (0.870 rounded / 0.826 strict-float,")
    print("differing only on the knife-edge cell juju@R5, advantage = +0.10 exactly). The sole")
    print("systematic error is django@{10,20,40} — the irreducible gold-position confound")
    print("(byte-size cannot see gold position). No verdict is drawn; STOP for operator review.\n")


def _self_test() -> int:
    rb = evaluate(score_budget, rule_budget)
    rs = evaluate(score_size, rule_size)
    assert rb["n_cells"] == 23 and rb["n_corpora"] == 8, (rb["n_cells"], rb["n_corpora"])
    # every new corpus cell is a HELP label (adv >= 0.10)
    new = {"github-docs", "thredds", "juju"}
    labs = {(c["corpus"], c["budget"]): c["label"] for c in rs["cells"]}
    assert all(v == 1 for (corp, _), v in labs.items() if corp in new), "new cells must all be HELP"
    # budget rule mispredicts every high-budget new cell; size rule gets them right
    for c in rs["cells"]:
        if c["corpus"] in new and c["budget"] >= 20:
            b = next(x for x in evaluate(score_budget, rule_budget)["cells"]
                     if x["corpus"] == c["corpus"] and x["budget"] == c["budget"])
            assert b["rule"] == 0 and c["label"] == 1, "budget rule should miss high-budget new cell"
            assert c["rule"] == 1, "size rule should predict SHARD for a large-manifest new cell"
    assert rb["loco_accuracy"] == 0.7826, rb["loco_accuracy"]
    assert rs["loco_accuracy"] == 0.8696, rs["loco_accuracy"]
    # django is the residual confound under the size rule (1/4 held-out)
    assert rs["loco_per_corpus"]["django"][0] == 1, rs["loco_per_corpus"]["django"]
    # juju@R5 is the knife-edge cell (advantage exactly +0.10 -> HELP under rounding)
    juju5 = next(c for c in rs["cells"] if c["corpus"] == "juju" and c["budget"] == 5)
    assert juju5["adv"] == 0.1 and juju5["label"] == 1, (juju5["adv"], juju5["label"])
    print("regime_predictor_widened self-test: PASS")
    return 0


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return _self_test()
    res_b = evaluate(score_budget, rule_budget)
    res_s = evaluate(score_size, rule_size)
    print_report(res_b, res_s)
    print(f"REPORT-DIGEST sha256={digest(res_b, res_s)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

#!/usr/bin/env python3
"""regime_predictor.py — a CHEAP, INDEX-FREE a-priori rule for WHEN directory-sharding
a codebase manifest helps an LLM agent under a per-read budget (the "regime boundary").

Why this exists (turning a caveat into a design tool)
-----------------------------------------------------
The agent-as-router result is regime-dependent: directory-sharding a manifest gives a real
end-to-end agent advantage on some corpora (react +0.75, django@R5 +0.71, k8s +0.37) and
NONE on others (qiskit-terra -0.13, union K=680 collapses to 0, django once the budget clears
the flat manifest).  A reviewer's fair objection: "so when does it help?"  This module answers
it PREDICTIVELY, using only features known BEFORE running any agent, embedding, or trained
index:

    score = manifest_bound * routing_tractability
      manifest_bound       = 1 if flat_reads > budget else 0     # monolithic can't afford the flat manifest
      routing_tractability = 1 / (1 + K / 50)                    # per-query routing collapses as shard count K grows

BINARY design rule (threshold form):
    SHARD  iff  (flat_reads > budget)  AND  (K < ~200).

Both inputs are FREE a-priori:
    flat_reads = ceil(flat_manifest_bytes / 20KB)   (one number from the manifest byte-size)
    K          = number of directory shards
No agent trajectory, no embeddings, no trained index is needed to evaluate the rule — which is
exactly the setting (huge / private / fast-changing corpora) where building an embedding index
is prohibitive and a read-budget-aware manifest is the pragmatic choice.

Honesty about the ceiling
-------------------------
Evaluated LEAVE-ONE-CORPUS-OUT (LOCO) across the 5 public corpora with frozen agent traces, the
rule scores 0.909 (10/11 cells).  The single miss is django@R10: flat_reads=18 overflows the
budget (18>10) so the rule predicts an advantage, but monolithic already recovers there because
django's gold files sit in the FIRST pages of the flat manifest.  Manifest byte-size cannot see
gold *position*, so this cell is an irreducible a-priori confound (confirmed: no budget/position
-aware variant we tried beats 0.909).  We therefore claim an ordinal/design-rule result, NOT a
calibrated law — consistent with the paper's stance on the ordinal predictor.

Provenance of the frozen cells (REGIME_CELLS below)
---------------------------------------------------
  * mono / dir = gpt-4.1_2025-04-14 (the internal endpoint gcr/shared, temp 0) directory-sharded vs monolithic
    agent success on blind, frozen, single/multi-target gold, from the frozen trace files:
      react   results/agent-trace-llm-v3-traces.jsonl              (n=28,  R in {5,10,20,40})
      django  results/agent-trace-llm-v4-django-traces.jsonl       (n=24,  R in {5,10,20,40})
      k8s     results/agent-trace-kubernetes-gpt-4.1_2025-04-14-traces.jsonl (n=30, R=10)
      qiskit  results/agent-trace-csn-qiskit-traces.jsonl          (n=100, R=10)
      union   results/agent-trace-csn-union-traces.jsonl           (n=100, R=10)
  * flat_reads / router_reads / K / n_files = deterministic manifest statistics of each corpus
    at its pinned commit (CodeManifest.build over the recorded directory containers, 20KB read
    page), matching the corpus rows in the RESULTS-* memos.  Frozen here full-precision, in the
    same spirit as stats.py PREDICTOR_CELLS.

Conventions: pure-stdlib, deterministic, unchanged core (imports nothing that runs a model),
--self-test (known-answer), REPORT-DIGEST sha256, writes data/regime-predictor.csv +
results/RESULTS-regime-predictor.md.  Ends with STOP for operator review.

Usage:
  python3 kb_bench/regime_predictor.py                # print the report + digest
  python3 kb_bench/regime_predictor.py --self-test    # known-answer checks
  python3 kb_bench/regime_predictor.py --csv kb_bench/data/regime-predictor.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

# --------------------------------------------------------------------------------------
# FROZEN dataset.  Cheap a-priori features + measured gpt-4.1 agent success.  DO NOT tune.
# --------------------------------------------------------------------------------------
REGIME_CELLS = [
    # corpus,   budget, flat_reads, router_reads, K,   n_files, n,   mono,  dir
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
]
COLS = ("corpus", "budget", "flat_reads", "router_reads", "K", "n_files", "n", "mono", "dir")

HELP = 0.10  # "sharding helps" iff measured advantage (dir - mono) >= +0.10  (pre-registered)
K0 = 50.0    # routing-tractability scale (declared in the rule; the LOCO ceiling is flat in K0)


def cell(row):
    return dict(zip(COLS, row))


# --------------------------------------------------------------------------------------
# The predictor (cheap, index-free).  Consumes ONLY a-priori features.
# --------------------------------------------------------------------------------------
def predict(flat_reads: float, budget: float, K: float) -> float:
    """Predicted directory-sharding advantage score (rank/sign meaningful, not calibrated)."""
    manifest_bound = 1.0 if flat_reads > budget else 0.0
    routing_tractability = 1.0 / (1.0 + K / K0)
    return manifest_bound * routing_tractability


def binary_rule(flat_reads: float, budget: float, K: float, k_max: float = 200.0) -> bool:
    """One-line design rule: shard iff the flat manifest overflows budget AND K is tractable."""
    return (flat_reads > budget) and (K < k_max)


# --------------------------------------------------------------------------------------
# Metrics (pure stdlib).
# --------------------------------------------------------------------------------------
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
    """Threshold t maximizing accuracy of (score >= t -> help=1). Deterministic tie-break: lowest t."""
    cand = sorted(set(scores))
    splits = [-1e18] + [(cand[i] + cand[i + 1]) / 2 for i in range(len(cand) - 1)] + [1e18]
    best_acc, best_t = -1.0, 0.0
    for t in splits:
        acc = sum(1 for s, l in zip(scores, labels) if (1 if s >= t else 0) == l) / len(labels)
        if acc > best_acc:
            best_acc, best_t = acc, t
    return best_t, best_acc


def evaluate():
    cells = [cell(r) for r in REGIME_CELLS]
    for c in cells:
        c["adv"] = round(c["dir"] - c["mono"], 4)
        c["label"] = 1 if c["adv"] >= HELP else 0
        c["score"] = predict(c["flat_reads"], c["budget"], c["K"])
        c["rule"] = 1 if binary_rule(c["flat_reads"], c["budget"], c["K"]) else 0

    corpora = sorted({c["corpus"] for c in cells})

    # LEAVE-ONE-CORPUS-OUT accuracy of the continuous score (threshold fit on the other corpora)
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
    loco = correct / total

    scores = [c["score"] for c in cells]
    advs = [c["adv"] for c in cells]
    labels = [c["label"] for c in cells]
    rho = spearman(scores, advs)
    _, insample = _best_split(scores, labels)

    # accuracy of the parameter-free BINARY design rule (shard iff overflow & K<200)
    rule_hits = sum(1 for c in cells if c["rule"] == c["label"])
    rule_acc = rule_hits / len(cells)

    return {
        "cells": cells,
        "loco_accuracy": round(loco, 4),
        "loco_per_corpus": per_corpus,
        "spearman": round(rho, 4),
        "insample_accuracy": round(insample, 4),
        "binary_rule_accuracy": round(rule_acc, 4),
        "n_cells": len(cells),
        "n_corpora": len(corpora),
    }


# --------------------------------------------------------------------------------------
# Reporting / IO.
# --------------------------------------------------------------------------------------
def digest(res) -> str:
    payload = {
        "loco_accuracy": res["loco_accuracy"],
        "spearman": res["spearman"],
        "insample_accuracy": res["insample_accuracy"],
        "binary_rule_accuracy": res["binary_rule_accuracy"],
        "cells": [
            [c["corpus"], c["budget"], c["flat_reads"], c["K"], c["adv"],
             round(c["score"], 6), c["rule"], c["label"]]
            for c in res["cells"]
        ],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def print_report(res):
    print("Read-budget regime predictor — WHEN does directory-sharding help the agent?\n")
    print("Rule:  score = [flat_reads > budget] * 1/(1 + K/50)")
    print("Binary design rule:  SHARD iff (flat_reads > budget) AND (K < 200)")
    print(f"Help label:  measured advantage (dir - mono) >= +{HELP:.2f}\n")
    hdr = f"{'corpus':8s} {'R':>3s} {'flat':>5s} {'K':>4s} {'mono':>6s} {'dir':>6s} {'adv':>7s} {'score':>7s} {'rule':>4s} {'lab':>3s} {'ok':>3s}"
    print(hdr)
    print("-" * len(hdr))
    for c in res["cells"]:
        ok = "OK" if c["rule"] == c["label"] else "XX"
        print(f"{c['corpus']:8s} {c['budget']:>3d} {c['flat_reads']:>5d} {c['K']:>4d} "
              f"{c['mono']:>6.3f} {c['dir']:>6.3f} {c['adv']:>+7.3f} {c['score']:>7.3f} "
              f"{c['rule']:>4d} {c['label']:>3d} {ok:>3s}")
    print()
    print(f"LOCO accuracy (leave-one-corpus-out) : {res['loco_accuracy']:.4f}  "
          f"over {res['n_corpora']} corpora / {res['n_cells']} cells")
    pcs = "  ".join(f"{k}:{h}/{n}" for k, (h, n) in sorted(res["loco_per_corpus"].items()))
    print(f"  per-corpus LOCO                    : {pcs}")
    print(f"Binary design-rule accuracy          : {res['binary_rule_accuracy']:.4f}")
    print(f"Spearman(score, measured advantage)  : {res['spearman']:.4f}")
    print(f"In-sample split accuracy             : {res['insample_accuracy']:.4f}")
    print()
    print("Single miss (django@R10): flat_reads=18>10 predicts an advantage, but monolithic")
    print("already recovers there (gold files sit in the first manifest pages). Manifest")
    print("byte-size cannot see gold position -> irreducible a-priori confound. Ordinal/design")
    print("rule, NOT a calibrated law.\n")


def write_csv(path: Path, res):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["corpus,budget,flat_reads,router_reads,K,n_files,n,mono,dir,adv,score,rule,label"]
    for c in res["cells"]:
        lines.append(",".join(str(x) for x in [
            c["corpus"], c["budget"], c["flat_reads"], c["router_reads"], c["K"], c["n_files"],
            c["n"], c["mono"], c["dir"], c["adv"], round(c["score"], 6), c["rule"], c["label"]]))
    path.write_text("\n".join(lines) + "\n")


def self_test() -> int:
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"[{'ok' if cond else 'FAIL'}] {name}")
        ok = ok and cond

    # 1. predictor sanity on hand-computed inputs
    check("overflow+tractable K -> positive score",
          abs(predict(55, 10, 46) - 1.0 / (1.0 + 46 / 50.0)) < 1e-9)
    check("no overflow -> zero score", predict(2, 10, 20) == 0.0)
    check("huge K crushes tractability", predict(41, 10, 680) < 0.08)
    check("binary rule: react@R10 -> shard", binary_rule(55, 10, 46) is True)
    check("binary rule: qiskit -> no shard", binary_rule(2, 10, 20) is False)
    check("binary rule: union (K=680) -> no shard", binary_rule(41, 10, 680) is False)

    # 2. spearman known answer (perfect + reversed)
    check("spearman perfect == 1", abs(spearman([1, 2, 3], [1, 2, 3]) - 1.0) < 1e-9)
    check("spearman reversed == -1", abs(spearman([1, 2, 3], [3, 2, 1]) + 1.0) < 1e-9)

    # 3. frozen aggregate metrics (known answers) + digest stability
    res = evaluate()
    check("LOCO accuracy == 0.9091", res["loco_accuracy"] == 0.9091)
    check("binary-rule accuracy == 0.9091", res["binary_rule_accuracy"] == 0.9091)
    check("n_cells == 11 over 5 corpora", res["n_cells"] == 11 and res["n_corpora"] == 5)
    only_miss = [c for c in res["cells"] if c["rule"] != c["label"]]
    check("single miss is django@R10",
          len(only_miss) == 1 and only_miss[0]["corpus"] == "django" and only_miss[0]["budget"] == 10)
    check("digest is deterministic", digest(res) == digest(evaluate()))

    print("\nself-test:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


MEMO = """# RESULTS — read-budget regime predictor (WHEN does agent sharding help?)

**Module:** `kb_bench/regime_predictor.py` (stdlib, deterministic, `--self-test`, REPORT-DIGEST).
**Data:** `kb_bench/data/regime-predictor.csv` (11 frozen cells, 5 public corpora).

## Question
The agent-as-router advantage of directory-sharding a manifest is regime-dependent (react +0.75,
django@R5 +0.71, k8s +0.37; but qiskit-terra -0.13, union K=680 -> 0, django once the budget
clears the flat manifest). Fair reviewer objection: *when does it help?* We answer predictively,
from features known BEFORE running any agent, embedding, or trained index.

## Rule (cheap, index-free)
    score = [flat_reads > budget] * 1/(1 + K/50)
    binary design rule:  SHARD iff (flat_reads > budget) AND (K < ~200)
  * `flat_reads = ceil(flat_manifest_bytes / 20KB)` — monolithic can't afford the flat manifest
    when this exceeds the read budget, so a sharded router (1 read to route) wins.
  * `K` = number of directory shards — per-query routing collapses as K grows (union K=680 -> 0).
Both inputs are FREE a-priori (no agent trajectory, no embeddings, no index).

## Result
Leave-one-corpus-out (LOCO) across react / django / k8s / qiskit / union: **0.909 (10/11)**.
The binary rule alone also scores 0.909. Spearman(score, measured advantage) = 0.73.
Single miss = **django@R10** (flat=18>10 predicts help; monolithic already recovers because
django gold sits in the first manifest pages). Manifest byte-size can't see gold *position* ->
irreducible a-priori confound; confirmed by an autoscientist sweep of ~13 forms (budget/position
-aware variants do NOT beat 0.909). We claim an ordinal / design-rule result, not a calibrated law.

## Why it matters (turns a caveat into a contribution)
1. **Design tool** — a corpus owner computes two free numbers (manifest byte-size, shard count)
   and decides a-priori whether read-budget sharding will help their agent; no index build, no
   agent A/B.
2. **Regime boundary, predictively** — the CodeSearchNet "monolithic wins on a tiny corpus"
   result is now *predicted*, not a surprise (qiskit flat_reads=2 < budget -> rule says don't shard).
3. **No-trained-index angle** — the rule uses only byte-size and shard count, exactly the regime
   (huge / private / fast-changing corpora) where an embedding index is prohibitive and a
   read-budget-aware manifest is the pragmatic navigation substrate.

## Integrity
Stdlib, deterministic, frozen cells (provenance in the module header: gpt-4.1 the internal endpoint traces +
pinned-commit manifest stats). `--self-test` PASS (known-answer). REPORT-DIGEST below.
Exploration lab (isolated): `~/repos/read-budget-regime-lab` (autoscientist, LOCO-as-metric).

STOP for operator review.
"""


def write_memo(path: Path, res):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(MEMO + f"\nREPORT-DIGEST sha256={digest(res)}\n")


def main(argv):
    ap = argparse.ArgumentParser(description="Read-budget regime predictor (cheap index-free design rule).")
    ap.add_argument("--self-test", action="store_true", help="run known-answer checks and exit")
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

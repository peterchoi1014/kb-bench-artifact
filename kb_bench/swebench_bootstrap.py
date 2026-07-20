#!/usr/bin/env python3
"""swebench_bootstrap.py — reproducible query-level paired bootstrap CIs for the SWE-bench advantage.

The paper reports, for the two SWE-bench Verified second-source corpora, a query-level paired
bootstrap 95% CI on the mean directory-minus-monolithic agent-success advantage. This module makes
that number reproducible from the FROZEN traces (no model call): it reads
`results/agent-trace-swebench-{sympy,astropy}-traces.jsonl`, forms each query's advantage as the mean
over budgets of (sharded:directory success - monolithic success), and bootstraps the mean over queries
(resample queries with replacement). Pure-stdlib, deterministic (fixed seed), `--self-test`
(known-answer), REPORT-DIGEST.

Usage:
  python3 kb_bench/swebench_bootstrap.py --self-test
  python3 kb_bench/swebench_bootstrap.py            # prints the CIs + digest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SEED = 12345
N_BOOT = 10000
MONO = "monolithic"
DIR = "sharded:directory"


def _per_query_advantage(traces_path: Path) -> dict[str, float]:
    """Each query's advantage = mean over budgets of (dir success - mono success)."""
    by_qb: dict[tuple[str, int], dict[str, int]] = defaultdict(dict)
    budgets: set[int] = set()
    for line in traces_path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        by_qb[(r["qid"], r["budget"])][r["mode"]] = int(r["success"])
        budgets.add(r["budget"])
    budgets_sorted = sorted(budgets)
    qids = sorted({q for (q, _b) in by_qb})
    adv: dict[str, float] = {}
    for q in qids:
        diffs = []
        for b in budgets_sorted:
            cell = by_qb[(q, b)]
            if MONO in cell and DIR in cell:
                diffs.append(cell[DIR] - cell[MONO])
        if diffs:
            adv[q] = sum(diffs) / len(diffs)
    return adv


def bootstrap_ci(adv: dict[str, float], n_boot: int = N_BOOT, seed: int = SEED):
    vals = list(adv.values())
    k = len(vals)
    mean = sum(vals) / k
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(k):
            s += vals[rng.randrange(k)]
        means.append(s / k)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return {"n": k, "mean": round(mean, 4), "lo": round(lo, 4), "hi": round(hi, 4)}


def evaluate():
    out = {}
    for tag in ("sympy", "astropy"):
        p = REPO / "results" / f"agent-trace-swebench-{tag}-traces.jsonl"
        out[tag] = bootstrap_ci(_per_query_advantage(p))
    return out


def digest(res) -> str:
    blob = json.dumps(res, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def _self_test() -> int:
    res = evaluate()
    # Known-answer (paper §5 reports these to 2-3 places): sympy +0.27 [+0.18,+0.37];
    # astropy +0.42 [+0.24,+0.61]. Frozen 4-place values from the committed traces:
    assert res["sympy"] == {"n": 50, "mean": 0.27, "lo": 0.175, "hi": 0.37}, res["sympy"]
    assert res["astropy"] == {"n": 19, "mean": 0.4211, "lo": 0.2368, "hi": 0.6053}, res["astropy"]
    # both CIs strictly above the +0.10 HELP threshold
    for tag in ("sympy", "astropy"):
        assert res[tag]["lo"] > 0.10, (tag, res[tag])
    d = digest(res)
    print("swebench_bootstrap --self-test PASS")
    print(f"REPORT-DIGEST {d}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    res = evaluate()
    for tag, v in res.items():
        print(f"{tag:8} n={v['n']:<3} mean_adv={v['mean']:+.3f}  95% paired-bootstrap CI "
              f"[{v['lo']:+.3f}, {v['hi']:+.3f}]  (seed {SEED}, {N_BOOT} reps)")
    print(f"REPORT-DIGEST {digest(res)}")
    print("STOP for operator review.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""regime_bootstrap.py -- query-level paired bootstrap 95% CIs on the whether-to-shard advantage.

Reproduces, for every corpus in the 17-corpus regime table (Table 3), the query-level paired
bootstrap 95% CI on the mean directory-minus-monolithic agent-success advantage, from the FROZEN
committed traces (no model call). Same methodology as swebench_bootstrap.py: each query's advantage is
the mean over budgets of (sharded:directory success - monolithic success); the mean over queries is
bootstrapped by resampling queries with replacement. Pure-stdlib, deterministic (fixed seed, matching
swebench_bootstrap), --self-test (known-answer, incl. the two SWE-bench CIs the paper already reports),
REPORT-DIGEST.

Usage:
  python3 kb_bench/regime_bootstrap.py --self-test
  python3 kb_bench/regime_bootstrap.py            # prints all CIs + the help-corpora summary + digest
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
HELP_THRESHOLD = 0.10

CORPUS_TRACE = {
    "react": "agent-trace-llm-v3",
    "django": "agent-trace-llm-v4-django",
    "kubernetes": "agent-trace-kubernetes-gpt-4.1_2025-04-14",
    "github-docs": "agent-trace-githubdocs-gpt-4.1_2025-04-14",
    "sympy": "agent-trace-swebench-sympy",
    "astropy": "agent-trace-swebench-astropy",
    "thredds": "agent-trace-thredds-java-gpt-4.1_2025-04-14",
    "flink": "agent-trace-flink-java-gpt-4.1_2025-04-14",
    "juju": "agent-trace-juju-go-gpt-4.1_2025-04-14",
    "cdk": "agent-trace-cdk-java-gpt-4.1_2025-04-14",
    "moby": "agent-trace-moby-go-gpt-4.1_2025-04-14",
    "go-ethereum": "agent-trace-goeth-go-gpt-4.1_2025-04-14",
    "influxdb": "agent-trace-influx-go-gpt-4.1_2025-04-14",
    "qiskit": "agent-trace-csn-qiskit",
    "csn-union": "agent-trace-csn-union",
    "dask": "agent-trace-locbench-dask",
    "sqlglot": "agent-trace-locbench-sqlglot",
}
HELP = {"react", "django", "kubernetes", "github-docs", "sympy", "astropy", "thredds", "flink", "juju"}


def _per_query_advantage(traces_path: Path) -> dict[str, float]:
    by_qb: dict[tuple[str, int], dict[str, int]] = defaultdict(dict)
    for line in traces_path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("mode") in (MONO, DIR):
            by_qb[(r["qid"], r["budget"])][r["mode"]] = int(r["success"])
    budgets = sorted({b for (_q, b) in by_qb})
    adv: dict[str, float] = {}
    for q in sorted({q for (q, _b) in by_qb}):
        diffs = [by_qb[(q, b)][DIR] - by_qb[(q, b)][MONO]
                 for b in budgets if MONO in by_qb[(q, b)] and DIR in by_qb[(q, b)]]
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
    return {"n": k, "mean": round(mean, 3),
            "lo": round(means[int(0.025 * n_boot)], 3),
            "hi": round(means[int(0.975 * n_boot)], 3)}


def evaluate():
    out = {}
    for corpus, stub in CORPUS_TRACE.items():
        out[corpus] = bootstrap_ci(_per_query_advantage(REPO / "results" / f"{stub}-traces.jsonl"))
    return out


def help_excluding_threshold(res) -> int:
    return sum(1 for c in HELP if res[c]["lo"] > HELP_THRESHOLD)


def digest(res) -> str:
    return hashlib.sha256(json.dumps(res, sort_keys=True).encode()).hexdigest()


KNOWN = {
    "react": {"n": 28, "mean": 0.705, "lo": 0.545, "hi": 0.857},
    "django": {"n": 24, "mean": 0.188, "lo": 0.052, "hi": 0.302},
    "kubernetes": {"n": 30, "mean": 0.367, "lo": 0.133, "hi": 0.567},
    "github-docs": {"n": 24, "mean": 0.833, "lo": 0.667, "hi": 0.958},
    "sympy": {"n": 50, "mean": 0.27, "lo": 0.175, "hi": 0.37},
    "astropy": {"n": 19, "mean": 0.421, "lo": 0.237, "hi": 0.605},
    "thredds": {"n": 99, "mean": 0.109, "lo": 0.04, "hi": 0.179},
    "flink": {"n": 50, "mean": 0.115, "lo": -0.04, "hi": 0.27},
    "juju": {"n": 100, "mean": 0.122, "lo": 0.033, "hi": 0.21},
    "cdk": {"n": 50, "mean": 0.035, "lo": -0.07, "hi": 0.145},
    "moby": {"n": 50, "mean": -0.39, "lo": -0.525, "hi": -0.255},
    "go-ethereum": {"n": 50, "mean": -0.11, "lo": -0.275, "hi": 0.05},
    "influxdb": {"n": 50, "mean": -0.085, "lo": -0.265, "hi": 0.095},
    "qiskit": {"n": 100, "mean": -0.13, "lo": -0.22, "hi": -0.05},
    "csn-union": {"n": 100, "mean": 0.0, "lo": -0.03, "hi": 0.03},
    "dask": {"n": 20, "mean": 0.013, "lo": -0.237, "hi": 0.263},
    "sqlglot": {"n": 14, "mean": -0.125, "lo": -0.393, "hi": 0.143},
}


def _self_test() -> int:
    res = evaluate()
    assert res == KNOWN, {c: res[c] for c in res if res.get(c) != KNOWN.get(c)}
    assert help_excluding_threshold(res) == 5, help_excluding_threshold(res)
    for tag in ("sympy", "astropy"):
        assert res[tag]["lo"] > HELP_THRESHOLD, (tag, res[tag])
    print("regime_bootstrap --self-test PASS")
    print(f"REPORT-DIGEST {digest(res)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    res = evaluate()
    for c, v in res.items():
        flag = "HELP" if c in HELP else "    "
        excl = "CI>+.10" if v["lo"] > HELP_THRESHOLD else "       "
        print(f"{c:<12} {flag} n={v['n']:<3} adv={v['mean']:+.3f}  95% CI [{v['lo']:+.3f},{v['hi']:+.3f}]  {excl}")
    print(f"\nHELP corpora with 95% CI strictly excluding +{HELP_THRESHOLD:.2f}: "
          f"{help_excluding_threshold(res)}/{len(HELP)}")
    print(f"REPORT-DIGEST {digest(res)}")
    print("STOP for operator review.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

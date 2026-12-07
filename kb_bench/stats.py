#!/usr/bin/env python3
"""stats.py — STANDARD statistical rigor layer for the read-budget-retrieval benchmark
(roadmap #3): bootstrap confidence intervals + paired significance tests on the paper's key
claims, computed from FROZEN per-query / per-cell results.

Why this exists
---------------
The paper's marquee numbers (agent-trace success rates §5.10; the ordinal routing-tax predictor
§5.9; the codebase read-reduction / recall §5.6) have so far been reported as point estimates
with mechanical PASS/FAIL bars. A reviewer can reasonably ask: *are these point estimates stable,
or n=24-noise?* This module attaches the standard uncertainty machinery — percentile bootstrap
CIs, Wilson score intervals, exact McNemar, Wilcoxon signed-rank, and Spearman bootstrap CI +
permutation p — to the SAME frozen artifacts, deterministically, with no model run and no new
data. It computes numbers; it draws **no verdict** (the operator folds the CIs/p into §5.9/§5.10
+ §8 threats).

Pre-declared methods (FIXED before any number is read; verbatim from the plan)
-----------------------------------------------------------------------------
* 10 000-resample percentile bootstrap (`N_BOOT = 10000`), fixed `random.Random(seed=0)`.
* Wilson score interval for binomial proportions.
* Exact (binomial) McNemar for paired binary outcomes.
* Wilcoxon signed-rank (normal approximation, continuity- + tie-corrected — see `wilcoxon_signed_rank`).
* Spearman rank correlation + bootstrap CI + 10 000-shuffle permutation p.
* Two-sided tests throughout; significance level **alpha = 0.05** (95% CIs).

Declared choices (declared before any number is read)
-----------------------------------------------------
* DETERMINISM. Every resampling/permutation routine takes an explicit integer seed and uses a
  fresh `random.Random(seed)`; re-runs are byte-identical and the program prints a
  `REPORT-DIGEST sha256=...` over every reported number. Stdlib only (no numpy/scipy): the core
  is deliberately stdlib and numpy is not installed.
* PERCENTILE BOOTSTRAP. CIs are the [alpha/2, 1-alpha/2] empirical percentiles of the bootstrap
  statistic (linear interpolation between order statistics). The percentile method is reported
  (not BCa) — declared; it is the simplest defensible interval and needs no second-order terms.
* FROZEN INPUTS. Per-query agent success is read from the committed trace JSONLs; per-query
  codebase read-cost from the committed CSV; the per-(shard-key x route_topk) predictor cells and
  the deterministic BM25-router per-query success are embedded as FROZEN constants (their sources
  — the gitignored `.cache` repos/embeddings — cannot be committed; each constant cites the memo
  it reproduces and, for BM25-router, the byte-identical harness digest).
* NON-INDEPENDENCE CAVEAT (predictor cells). The 9 cells per corpus are the SAME queries scored at
  route_topk in {1,2,3} (nested), so the cells are NOT i.i.d.; the bootstrap CI and permutation p
  over cells are therefore DIRECTIONAL (they treat cells as exchangeable, which over-states
  independence). Flagged in the report and the memo.
* SMALL-n ITEMS. The within-wiki concentration r (n=5 class points) and the purity->demotion
  rates (single-digit event counts) are reported as DIRECTIONAL only, with their n and an
  "underpowered" note; they are deliberately NOT over-tested.

Targets (all from FROZEN artifacts)
-----------------------------------
1. Agent-trace §5.10 (marquee): Wilson CIs on each success rate (react/django x
   {monolithic, sharded:directory, sharded:semantic}, + the agent overall) at R=10 (R=5 noted);
   exact McNemar p for (directory vs monolithic) and (agent-directory vs BM25-router-directory),
   paired on the same queries.
2. Ordinal predictor §5.9: Spearman + bootstrap CI + permutation p over the 9 (predTax, measTax)
   cells per corpus (react/django/k8s) and pooled (27), with the non-independence caveat.
3. Codebase read-reduction / recall §5.6 (react): bootstrap CI on the oracle read-reduction % and
   on Recall@10, resampled over the 28 queries.
4. Small-n (DIRECTIONAL only): within-wiki r (n=5) and purity->demotion rates (single-digit events).
5. Vault §5.1/§5.3 (private; not recomputable here): a documented `--stats-from-csv` entry point +
   a recipe so the operator runs the same bootstrap/Wilcoxon on the vault per-query recall outputs.

Stdlib-only, deterministic. Reuses the FROZEN artifacts; does NOT modify any existing module and
runs no model.

Usage:
  python3 kb_bench/stats.py --self-test                 # known-answer checks; PASS, torch-free
  python3 kb_bench/stats.py                              # full report over the frozen artifacts
  python3 kb_bench/stats.py --csv kb_bench/data/statistics.csv
  python3 kb_bench/stats.py --stats-from-csv per_query.csv [--value-cols a,b,c] [--id-col qid]
"""

from __future__ import annotations

import argparse
import csv as _csv
import hashlib
import json
import math
import random
import sys
from collections.abc import Iterable
from pathlib import Path

# ----- pre-declared constants (fixed before any run) -----------------------------------
ALPHA = 0.05            # two-sided; 95% intervals
N_BOOT = 10000          # bootstrap resamples
N_PERM = 10000          # permutation shuffles (Spearman)
SEED = 0                # master seed (each routine derives a fresh random.Random)
RECALL_K = 10           # the cutoff the frozen recall numbers use


# ======================================================================================
# Section 1 — core statistical primitives (pure-python stdlib)
# ======================================================================================

def _mean(v: Iterable[float]) -> float:
    v = list(v)
    return sum(v) / len(v) if v else float("nan")


def _avg_ranks(v):
    """Average-rank (fractional) ranking with tie handling. Ranks are 0-based here (the additive
    constant cancels in every correlation that consumes them)."""
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        avg = sum(range(i, j + 1)) / (j - i + 1)
        for t in range(i, j + 1):
            r[order[t]] = avg
        i = j + 1
    return r


def spearman(xs, ys):
    """Spearman rho with average-rank ties (stdlib; identical formula to predictor.py / qpp.py).
    Returns nan when either side has zero variance (rho undefined)."""
    if len(xs) != len(ys) or len(xs) < 2:
        return float("nan")
    rx, ry = _avg_ranks(list(xs)), _avg_ranks(list(ys))
    mx, my = _mean(rx), _mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return float("nan")
    return num / (dx * dy)


def pearson(xs, ys):
    """Pearson product-moment correlation (stdlib). nan on zero variance."""
    if len(xs) != len(ys) or len(xs) < 2:
        return float("nan")
    mx, my = _mean(xs), _mean(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = math.sqrt(sum((a - mx) ** 2 for a in xs))
    dy = math.sqrt(sum((b - my) ** 2 for b in ys))
    if dx == 0.0 or dy == 0.0:
        return float("nan")
    return num / (dx * dy)


def _norm_cdf(z):
    """Standard-normal CDF via the error function (stdlib math.erf)."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _norm_ppf(p):
    """Inverse standard-normal CDF (probit). Acklam's rational approximation + one Halley
    refinement step against math.erf -> machine precision on (0,1). Used so any alpha is
    supported (not just a hard-coded z=1.96)."""
    if not (0.0 < p < 1.0):
        if p == 0.0:
            return float("-inf")
        if p == 1.0:
            return float("inf")
        return float("nan")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    elif p <= phigh:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    # one Halley step to polish
    e = _norm_cdf(x) - p
    u = e * math.sqrt(2.0 * math.pi) * math.exp(x * x / 2.0)
    x = x - u / (1.0 + x * u / 2.0)
    return x


def _z_for_alpha(alpha):
    """Two-sided critical z for a (1-alpha) interval, e.g. alpha=0.05 -> 1.959963985."""
    return _norm_ppf(1.0 - alpha / 2.0)


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolation percentile of an already-sorted list. q in [0,1]."""
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def bootstrap_ci(values, statistic, n_boot=N_BOOT, seed=SEED, alpha=ALPHA):
    """Percentile bootstrap CI for `statistic` over `values` (a list of i.i.d. observations; an
    observation may itself be a tuple, e.g. paired (oracle, mono) reads). Deterministic via a
    fixed random.Random(seed). Returns {point, lo, hi, n, n_boot}."""
    vals = list(values)
    n = len(vals)
    point = statistic(vals)
    if n == 0:
        return {"point": float("nan"), "lo": float("nan"), "hi": float("nan"),
                "n": 0, "n_boot": n_boot}
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        sample = [vals[rng.randrange(n)] for _ in range(n)]
        boots.append(statistic(sample))
    boots.sort()
    return {"point": point, "lo": _percentile(boots, alpha / 2.0),
            "hi": _percentile(boots, 1.0 - alpha / 2.0), "n": n, "n_boot": n_boot}


def paired_bootstrap_diff(
    a: Iterable[float], b: Iterable[float], n_boot: int = N_BOOT, seed: int = SEED,
    alpha: float = ALPHA,
) -> dict[str, float]:
    """Percentile bootstrap CI + two-sided bootstrap p for the mean paired difference
    mean(a_i - b_i). Resamples the PAIRED indices (so the pairing is preserved). The bootstrap p
    is the percentile two-sided p: 2 * min(P(boot<=0), P(boot>=0)), clipped to [0,1] — i.e. how
    often the resampled mean difference falls on the null side of 0. Returns
    {point, lo, hi, p, n, n_boot}."""
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError("paired_bootstrap_diff: a and b must be the same length")
    n = len(a)
    diffs = [a[i] - b[i] for i in range(n)]
    point = _mean(diffs)
    if n == 0:
        return {"point": float("nan"), "lo": float("nan"), "hi": float("nan"),
                "p": float("nan"), "n": 0, "n_boot": n_boot}
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        m = 0.0
        for _ in range(n):
            m += diffs[rng.randrange(n)]
        boots.append(m / n)
    boots.sort()
    le = sum(1 for x in boots if x <= 0.0)
    ge = sum(1 for x in boots if x >= 0.0)
    p = min(1.0, 2.0 * min(le, ge) / n_boot)
    return {"point": point, "lo": _percentile(boots, alpha / 2.0),
            "hi": _percentile(boots, 1.0 - alpha / 2.0), "p": p, "n": n, "n_boot": n_boot}


def wilson_ci(k: int, n: int, alpha: float = ALPHA) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n (Wilson 1927). Returns (lo, hi).
    Defined and well-behaved at k=0 and k=n (unlike the normal/Wald interval)."""
    if n == 0:
        return (float("nan"), float("nan"))
    z = _z_for_alpha(alpha)
    phat = k / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2.0 * n)) / denom
    margin = (z / denom) * math.sqrt(phat * (1.0 - phat) / n + z * z / (4.0 * n * n))
    return (center - margin, center + margin)


def mcnemar_exact(b, c):
    """Exact (binomial) two-sided McNemar p for paired binary outcomes with discordant counts
    b and c (concordant pairs are uninformative and excluded). Under H0 the b+c discordant pairs
    split 50/50, so the count on the smaller arm ~ Binomial(b+c, 0.5); the two-sided p is twice
    the lower tail, clipped to 1.0. Returns p (and is exact — no chi-square approximation)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def wilcoxon_signed_rank(diffs):
    """Wilcoxon signed-rank test on paired differences `diffs` (already a list of a_i - b_i).

    APPROXIMATION (declared): the NORMAL approximation to the signed-rank statistic, with a
    continuity correction (|W+ - muW| - 0.5) AND the standard tie correction subtracted from the
    variance. Zero differences are dropped (Wilcoxon's original treatment). This is the textbook
    large-sample test; for small n (roughly < 10-20 nonzero diffs) it is APPROXIMATE — use the
    exact signed-rank distribution if an exact small-n p is required. Returns
    {statistic, w_plus, w_minus, n_nonzero, z, p} where `statistic` = min(W+, W-)."""
    d = [x for x in diffs if x != 0]
    nz = len(d)
    if nz == 0:
        return {"statistic": 0.0, "w_plus": 0.0, "w_minus": 0.0, "n_nonzero": 0,
                "z": float("nan"), "p": float("nan")}
    mags = [abs(x) for x in d]
    ranks = _one_based_avg_ranks(mags)
    w_plus = sum(r for r, x in zip(ranks, d) if x > 0)
    w_minus = sum(r for r, x in zip(ranks, d) if x < 0)
    statistic = min(w_plus, w_minus)
    mu = nz * (nz + 1) / 4.0
    var = nz * (nz + 1) * (2 * nz + 1) / 24.0
    # tie correction: subtract sum(t^3 - t)/48 over tie groups of size t
    tie_term = 0.0
    counts = {}
    for m in mags:
        counts[m] = counts.get(m, 0) + 1
    for t in counts.values():
        if t > 1:
            tie_term += (t ** 3 - t)
    var -= tie_term / 48.0
    if var <= 0.0:
        return {"statistic": statistic, "w_plus": w_plus, "w_minus": w_minus,
                "n_nonzero": nz, "z": float("nan"), "p": float("nan")}
    z = (abs(w_plus - mu) - 0.5) / math.sqrt(var)
    if z < 0.0:
        z = 0.0
    p = 2.0 * (1.0 - _norm_cdf(z))
    return {"statistic": statistic, "w_plus": w_plus, "w_minus": w_minus,
            "n_nonzero": nz, "z": z, "p": min(1.0, p)}


def _one_based_avg_ranks(v):
    """1-based average ranks (so the smallest gets rank 1) — the convention Wilcoxon needs."""
    return [r + 1.0 for r in _avg_ranks(v)]


def spearman_bootstrap_ci(xs, ys, n_boot=N_BOOT, seed=SEED, alpha=ALPHA):
    """Percentile bootstrap CI for Spearman rho, resampling PAIRED (x_i, y_i) points. Bootstrap
    replicates that degenerate to zero variance (rho=nan) are skipped; the CI is over the valid
    replicates. Returns {point, lo, hi, n, n_boot, n_valid}."""
    pairs = list(zip(xs, ys))
    n = len(pairs)
    point = spearman(xs, ys)
    if n < 2:
        return {"point": point, "lo": float("nan"), "hi": float("nan"),
                "n": n, "n_boot": n_boot, "n_valid": 0}
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        rho = spearman([p[0] for p in sample], [p[1] for p in sample])
        if not math.isnan(rho):
            boots.append(rho)
    boots.sort()
    if not boots:
        return {"point": point, "lo": float("nan"), "hi": float("nan"),
                "n": n, "n_boot": n_boot, "n_valid": 0}
    return {"point": point, "lo": _percentile(boots, alpha / 2.0),
            "hi": _percentile(boots, 1.0 - alpha / 2.0), "n": n,
            "n_boot": n_boot, "n_valid": len(boots)}


def spearman_permutation_p(xs, ys, n_perm=N_PERM, seed=SEED):
    """Two-sided permutation p for Spearman rho: shuffle ONE side and count how often
    |rho_perm| >= |rho_obs|. Reports the (count+1)/(n_perm+1) estimator (never 0). Returns
    {point, p, n_perm}."""
    xs, ys = list(xs), list(ys)
    obs = spearman(xs, ys)
    if math.isnan(obs):
        return {"point": obs, "p": float("nan"), "n_perm": n_perm}
    rng = random.Random(seed)
    ys_shuf = list(ys)
    ge = 0
    a = abs(obs)
    for _ in range(n_perm):
        rng.shuffle(ys_shuf)
        rho = spearman(xs, ys_shuf)
        if not math.isnan(rho) and abs(rho) >= a - 1e-12:
            ge += 1
    return {"point": obs, "p": (ge + 1) / (n_perm + 1), "n_perm": n_perm}


# ======================================================================================
# Section 2 — FROZEN data (cite the source memo; .cache sources are gitignored)
# ======================================================================================

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
RESULTS_DIR = REPO_ROOT / "results"
DATA_DIR = HERE / "data"

V3_TRACES = RESULTS_DIR / "agent-trace-llm-v3-traces.jsonl"          # react, 28q, gpt-4.1 (§5.10)
V4_TRACES = RESULTS_DIR / "agent-trace-llm-v4-django-traces.jsonl"   # django, 24q, gpt-4.1 (§5.10)
CODEBASE_READCOST = DATA_DIR / "codebase-read-cost.csv"             # react §5.6 per-query frozen

AGENT_MODES = ["monolithic", "sharded:directory", "sharded:semantic"]

# --- Ordinal predictor cells §5.9 (full-precision predicted_tax/measured_tax, points) ---------
# Reproduced byte-identically from `predictor.py` over the FROZEN gold + shard maps; the displayed
# 1-decimal cells live in the memos. Each list is the 9 cells in (key, route_topk) order
# directory{1,2,3}, semantic{1,2,3}, lexical{1,2,3}. Spearman over these reproduces the memo value
# EXACTLY (react 0.9500, django 0.9328, k8s 0.8358; pooled-27 0.9616).
#   react  : RESULTS-spread-binding.md (predictor.py --spread-sweep), beta=0.350694
#   django : RESULTS-second-repo-generalization.md (predictor.py --generalize), beta=0.430556
#   k8s    : RESULTS-third-corpus-generalization.md (predictor.py --generalize3), beta=0.194444
PREDICTOR_CELLS = {
    "react": [
        ("directory", 1, 31.65509259259259, 30.555555555555554),
        ("directory", 2, 30.729166666666664, 27.777777777777775),
        ("directory", 3, 26.793981481481477, 22.22222222222222),
        ("semantic", 1, 23.524305555555554, 16.666666666666664),
        ("semantic", 2, 18.31597222222222, 9.374999999999995),
        ("semantic", 3, 15.885416666666663, 5.208333333333331),
        ("lexical", 1, 31.71296296296296, 26.041666666666664),
        ("lexical", 2, 28.703703703703702, 24.652777777777775),
        ("lexical", 3, 26.273148148148145, 19.791666666666664),
    ],
    "django": [
        ("directory", 1, 30.555555555555554, 18.055555555555554),
        ("directory", 2, 25.925925925925924, 19.444444444444446),
        ("directory", 3, 20.37037037037037, 12.5),
        ("semantic", 1, 34.72222222222222, 29.166666666666664),
        ("semantic", 2, 30.555555555555554, 24.999999999999996),
        ("semantic", 3, 24.999999999999996, 13.888888888888884),
        ("lexical", 1, 29.166666666666664, 17.36111111111111),
        ("lexical", 2, 21.75925925925926, 12.5),
        ("lexical", 3, 13.888888888888884, 5.555555555555553),
    ],
    "kubernetes": [
        ("directory", 1, 11.863425925925924, 2.0833333333333344),
        ("directory", 2, 9.432870370370368, 0.0),
        ("directory", 3, 7.581018518518516, 1.3888888888888866),
        ("semantic", 1, 15.624999999999996, 11.805555555555554),
        ("semantic", 2, 14.236111111111107, 2.0833333333333344),
        ("semantic", 3, 12.210648148148145, -1.3888888888888924),
        ("lexical", 1, 15.624999999999996, 8.333333333333332),
        ("lexical", 2, 15.624999999999996, 8.333333333333332),
        ("lexical", 3, 15.624999999999996, 8.333333333333332),
    ],
}

# --- Deterministic BM25-router per-query success, sharded:directory, R=10 (§5.10 contrast) -----
# Recomputed from the UNCHANGED `agent_bench.py` (descriptive manifest, route_topk=3); the react
# run reproduces the FROZEN baseline digest d935e1ab3a311ac6... (RESULTS-agent-trace-llm-v3-trapi.md),
# and django reproduces kb_bench/data/agent-trace-baseline-descriptive-django.csv (8/24 = 0.3333).
# Stored as the set of qids the BM25-router answers correctly; the qid universe is taken from the
# agent traces (same queries), guaranteeing alignment. Reproduce:
#   agent_bench.run_driver(repo, gold, AGENT_MODES, [5,10,20,40], containers,
#                          route_topk=DEFAULT_ROUTE_TOPK, csv_path=None,
#                          content_prefix=..., manifest_style="descriptive")
#   -> cells[("sharded:directory","bm25-router")][10]
BM25_ROUTER_DIR_R10_SUCCESS = {
    "react": {"cb-22", "cb-23"},
    "django": {"dj-02", "dj-03", "dj-05", "dj-07", "dj-09", "dj-21", "dj-23", "dj-24"},
}

# --- Small-n DIRECTIONAL items (item 4) --------------------------------------------------------
# Within-wiki concentration vs measured read-reduction, by query class (n=5 class points).
# Source: RESULTS-routing-precondition.md, Experiment 2 (Pearson r = +0.988).
WIKI_CLASS_POINTS = [
    # (class, nq, C_macro, read_reduction_pct)
    ("exact", 10, 1.000, 77.0),
    ("provenance", 6, 1.000, 84.0),
    ("semantic", 21, 1.000, 74.0),
    ("multihop", 9, 0.736, 31.0),
    ("sensemaking", 6, 0.780, 35.0),
]

# Oracle-confined demotion rate D_key = events/opportunities (single-digit event counts).
# Source: RESULTS-second-repo-generalization.md (react, django) + RESULTS-third-corpus-generalization.md (k8s).
DEMOTION_RATES = {
    "react": {"directory": (7, 39), "semantic": (5, 32), "lexical": (4, 38)},
    "django": {"directory": (5, 56), "semantic": (6, 50), "lexical": (3, 59)},
    "kubernetes": {"directory": (6, 49), "semantic": (5, 55), "lexical": (3, 55)},
}


# ======================================================================================
# Section 3 — frozen-artifact loaders
# ======================================================================================

def load_agent_success(jsonl_path):
    """Read a frozen agent-trace JSONL -> {(mode, budget): {qid: bool success}}. Deterministic."""
    cells = {}
    with open(jsonl_path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            key = (r["mode"], int(r["budget"]))
            cells.setdefault(key, {})[r["qid"]] = bool(r["success"])
    return cells


def load_codebase_readcost(csv_path):
    """Read the frozen per-query codebase read-cost CSV -> list of dicts with the numeric columns
    parsed (mono_total, oracle_total, routed_total, recall_at_k, recall_routed, routing hits)."""
    rows = []
    with open(csv_path, newline="") as fh:
        for r in _csv.DictReader(fh):
            rows.append({
                "qid": r["qid"], "cls": r["class"],
                "mono": float(r["mono_total"]), "oracle": float(r["oracle_total"]),
                "routed": float(r["routed_total"]), "recall": float(r["recall_at_k"]),
                "recall_routed": float(r["recall_routed"]),
                "hit1": int(r["routing_hit_top1"]), "hit3": int(r["routing_hit_top3"]),
            })
    return rows


# ======================================================================================
# Section 4 — report record helpers
# ======================================================================================

def _rec(target, group, metric, n, point, lo=None, hi=None, p=None, test="", detail=""):
    return {"target": target, "group": group, "metric": metric, "n": n,
            "point": point, "lo": lo, "hi": hi, "p": p, "test": test, "detail": detail}


def _discordant(a, b):
    """Aligned discordant counts over the common qids. Returns (b_count, c_count, n_pairs) where
    b_count = a-success & b-fail, c_count = b-success & a-fail."""
    qids = sorted(set(a) & set(b))
    bc = sum(1 for q in qids if a[q] and not b[q])
    cc = sum(1 for q in qids if b[q] and not a[q])
    return bc, cc, len(qids)


def _succ_count(d):
    return sum(1 for v in d.values() if v), len(d)


# ======================================================================================
# Section 4a — Target 1: Agent-trace §5.10 (Wilson CIs + exact McNemar)
# ======================================================================================

def compute_agent_trace():
    """Wilson 95% CIs on each success rate (react/django x 3 conditions + overall) at R=10 (R=5
    noted), and exact McNemar p for the paired contrasts (directory vs monolithic; agent-directory
    vs BM25-router-directory). Returns a list of report records."""
    recs = []
    react = load_agent_success(V3_TRACES)
    django = load_agent_success(V4_TRACES)
    corpora = {"react": react, "django": django}

    # ---- Wilson CIs per (corpus, mode) at R=10 (primary) and R=5 (noted) ----
    pooled_by_mode_r10 = {m: {} for m in AGENT_MODES}
    overall_r10 = {}
    for cname, cells in corpora.items():
        for R, tag in [(10, "R=10"), (5, "R=5(noted)")]:
            for mode in AGENT_MODES:
                d = cells.get((mode, R), {})
                k, n = _succ_count(d)
                lo, hi = wilson_ci(k, n)
                recs.append(_rec("agent-trace §5.10", f"{cname}/{mode}", f"success ({tag})",
                                 n, k / n if n else float("nan"), lo, hi, None, "Wilson",
                                 f"k={k}"))
                if R == 10:
                    pooled_by_mode_r10[mode].update({f"{cname}:{q}": v for q, v in d.items()})
                    overall_r10.update({f"{cname}:{mode}:{q}": v for q, v in d.items()})
        # per-corpus overall at R=10
        allq = {}
        for mode in AGENT_MODES:
            allq.update({f"{mode}:{q}": v for q, v in cells.get((mode, 10), {}).items()})
        k, n = _succ_count(allq)
        recs.append(_rec("agent-trace §5.10", f"{cname}/overall", "success (R=10)", n,
                         k / n, *wilson_ci(k, n), None, "Wilson", f"k={k}"))

    # per-mode pooled (both corpora) + grand overall at R=10
    for mode in AGENT_MODES:
        k, n = _succ_count(pooled_by_mode_r10[mode])
        recs.append(_rec("agent-trace §5.10", f"pooled/{mode}", "success (R=10)", n,
                         k / n, *wilson_ci(k, n), None, "Wilson", f"k={k}"))
    k, n = _succ_count(overall_r10)
    recs.append(_rec("agent-trace §5.10", "agent overall", "success (R=10)", n,
                     k / n, *wilson_ci(k, n), None, "Wilson", f"k={k}"))

    # ---- McNemar exact: (directory vs monolithic), paired on the SAME queries, R=10 ----
    dm_pooled_b = dm_pooled_c = 0
    for cname, cells in corpora.items():
        dirc = cells[("sharded:directory", 10)]
        mono = cells[("monolithic", 10)]
        b, c, npairs = _discordant(dirc, mono)   # b=dir&!mono, c=mono&!dir
        p = mcnemar_exact(b, c)
        recs.append(_rec("agent-trace §5.10", f"{cname}: directory vs monolithic",
                         "paired success", npairs, None, None, None, p, "McNemar-exact",
                         f"b(dir+,mono-)={b} c(dir-,mono+)={c}"))
        dm_pooled_b += b
        dm_pooled_c += c
        # complementary: bootstrap CI on the success-rate DIFFERENCE (directory - monolithic)
        qids = sorted(set(dirc) & set(mono))
        da = [1.0 if dirc[q] else 0.0 for q in qids]
        mo = [1.0 if mono[q] else 0.0 for q in qids]
        pb = paired_bootstrap_diff(da, mo)
        recs.append(_rec("agent-trace §5.10", f"{cname}: directory - monolithic",
                         "success-rate diff", pb["n"], pb["point"], pb["lo"], pb["hi"],
                         pb["p"], "paired-bootstrap", ""))
    recs.append(_rec("agent-trace §5.10", "pooled: directory vs monolithic", "paired success",
                     dm_pooled_b + dm_pooled_c, None, None, None,
                     mcnemar_exact(dm_pooled_b, dm_pooled_c), "McNemar-exact",
                     f"b={dm_pooled_b} c={dm_pooled_c} (react+django discordants pooled)"))

    # ---- McNemar exact: (agent-directory vs BM25-router-directory), paired, R=10 ----
    ab_pooled_b = ab_pooled_c = 0
    for cname, cells in corpora.items():
        agent_dir = cells[("sharded:directory", 10)]
        succ = BM25_ROUTER_DIR_R10_SUCCESS[cname]
        bm25 = {q: (q in succ) for q in agent_dir}      # aligned on the agent's qids (same queries)
        b, c, npairs = _discordant(agent_dir, bm25)     # b=agent&!bm25, c=bm25&!agent
        p = mcnemar_exact(b, c)
        ak, an = _succ_count(agent_dir)
        bk, bn = _succ_count(bm25)
        recs.append(_rec("agent-trace §5.10", f"{cname}: agent-dir vs BM25-router-dir",
                         "paired success", npairs, None, None, None, p, "McNemar-exact",
                         f"agent={ak}/{an} bm25={bk}/{bn} b(agent+,bm25-)={b} c(agent-,bm25+)={c}"))
        ab_pooled_b += b
        ab_pooled_c += c
    recs.append(_rec("agent-trace §5.10", "pooled: agent-dir vs BM25-router-dir", "paired success",
                     ab_pooled_b + ab_pooled_c, None, None, None,
                     mcnemar_exact(ab_pooled_b, ab_pooled_c), "McNemar-exact",
                     f"b={ab_pooled_b} c={ab_pooled_c} (react+django discordants pooled)"))
    return recs


# ======================================================================================
# Section 4b — Target 2: Ordinal predictor §5.9 (Spearman + bootstrap CI + permutation p)
# ======================================================================================

NONINDEP_NOTE = ("cells nested by route_topk (same queries at topk 1/2/3) -> NOT i.i.d.; "
                 "CI/p DIRECTIONAL")


def compute_predictor():
    recs = []
    pooled27 = []
    pooled18 = []   # react + django
    for corpus in ["react", "django", "kubernetes"]:
        cells = PREDICTOR_CELLS[corpus]
        pred = [c[2] for c in cells]
        meas = [c[3] for c in cells]
        if corpus != "kubernetes":
            pooled18 += list(zip(pred, meas))
        pooled27 += list(zip(pred, meas))
        ci = spearman_bootstrap_ci(pred, meas)
        pp = spearman_permutation_p(pred, meas)
        recs.append(_rec("ordinal predictor §5.9", corpus, "Spearman(predTax,measTax)",
                         len(cells), ci["point"], ci["lo"], ci["hi"], pp["p"],
                         "spearman+boot+perm", NONINDEP_NOTE))
    for label, pairs in [("pooled-27 (react+django+k8s)", pooled27),
                         ("pooled-18 (react+django)", pooled18)]:
        pr = [p[0] for p in pairs]
        me = [p[1] for p in pairs]
        ci = spearman_bootstrap_ci(pr, me)
        pp = spearman_permutation_p(pr, me)
        recs.append(_rec("ordinal predictor §5.9", label, "Spearman(predTax,measTax)",
                         len(pairs), ci["point"], ci["lo"], ci["hi"], pp["p"],
                         "spearman+boot+perm", NONINDEP_NOTE + " (+across-corpus pooling)"))
    return recs


# ======================================================================================
# Section 4c — Target 3: Codebase read-reduction / recall §5.6 (bootstrap CIs)
# ======================================================================================

def compute_codebase():
    recs = []
    rows = load_codebase_readcost(CODEBASE_READCOST)
    n = len(rows)

    def reduction(sample):           # ratio-of-means reduction over resampled queries
        mo = _mean([r["oracle"] for r in sample])
        mm = _mean([r["mono"] for r in sample])
        return (1.0 - mo / mm) * 100.0 if mm else float("nan")

    def reduction_routed(sample):
        mr = _mean([r["routed"] for r in sample])
        mm = _mean([r["mono"] for r in sample])
        return (1.0 - mr / mm) * 100.0 if mm else float("nan")

    ci = bootstrap_ci(rows, reduction)
    recs.append(_rec("codebase §5.6", "react", "oracle read-reduction %", n,
                     ci["point"], ci["lo"], ci["hi"], None, "bootstrap", "resample over queries"))
    ci = bootstrap_ci(rows, reduction_routed)
    recs.append(_rec("codebase §5.6", "react", "BM25-routed read-reduction %", n,
                     ci["point"], ci["lo"], ci["hi"], None, "bootstrap", "resample over queries"))
    ci = bootstrap_ci([r["recall"] for r in rows], _mean)
    recs.append(_rec("codebase §5.6", "react", "Recall@10 (full corpus)", n,
                     ci["point"], ci["lo"], ci["hi"], None, "bootstrap", "resample over queries"))
    ci = bootstrap_ci([r["recall_routed"] for r in rows], _mean)
    recs.append(_rec("codebase §5.6", "react", "Recall@10 (BM25-routed)", n,
                     ci["point"], ci["lo"], ci["hi"], None, "bootstrap", "resample over queries"))
    # paired reads saved per query (monolithic - oracle)
    pb = paired_bootstrap_diff([r["mono"] for r in rows], [r["oracle"] for r in rows])
    recs.append(_rec("codebase §5.6", "react", "reads saved/query (mono-oracle)", pb["n"],
                     pb["point"], pb["lo"], pb["hi"], pb["p"], "paired-bootstrap", ""))
    return recs


# ======================================================================================
# Section 4d — Target 4: small-n DIRECTIONAL items (no over-testing)
# ======================================================================================

def compute_small_n():
    recs = []
    C = [pt[2] for pt in WIKI_CLASS_POINTS]
    RR = [pt[3] for pt in WIKI_CLASS_POINTS]
    r = pearson(C, RR)
    recs.append(_rec("small-n (DIRECTIONAL)", "within-wiki", "Pearson r(C, read-reduction%)",
                     len(WIKI_CLASS_POINTS), r, None, None, None, "pearson",
                     "n=5 class points; UNDERPOWERED; directional only (no CI/p emphasized)"))
    for corpus, keys in DEMOTION_RATES.items():
        for key, (ev, opp) in keys.items():
            recs.append(_rec("small-n (DIRECTIONAL)", f"{corpus}/{key}",
                             "oracle-confined demotion rate", opp,
                             ev / opp if opp else float("nan"), None, None, None, "rate",
                             f"events={ev}/opps={opp}; single-digit events; UNDERPOWERED; directional"))
    return recs


# ======================================================================================
# Section 5 — printing
# ======================================================================================

def _f(x, nd=4):
    if x is None:
        return "—"
    if isinstance(x, float) and math.isnan(x):
        return "nan"
    return f"{x:.{nd}f}"


def _fp(x):
    if x is None:
        return "—"
    if isinstance(x, float) and math.isnan(x):
        return "nan"
    return f"{x:.4g}"


def print_report(records):
    order = ["agent-trace §5.10", "ordinal predictor §5.9", "codebase §5.6", "small-n (DIRECTIONAL)"]
    # include any other targets (e.g. the --stats-from-csv "from-csv" target) after the known ones
    seen = list(order)
    for r in records:
        if r["target"] not in seen:
            seen.append(r["target"])
    print("=" * 100)
    print("STATISTICAL RIGOR — bootstrap CIs + paired significance over FROZEN artifacts (roadmap #3)")
    print("=" * 100)
    print(f"methods: {N_BOOT}-resample percentile bootstrap | Wilson score | exact McNemar | "
          f"Wilcoxon (normal approx) | Spearman+perm({N_PERM}) | alpha={ALPHA} (95% CI) | seed={SEED}")
    print("NUMBERS ONLY — no verdict. CI = 95% percentile/Wilson interval; p = two-sided.\n")
    for target in seen:
        rs = [r for r in records if r["target"] == target]
        if not rs:
            continue
        print(f"## {target}")
        print(f"{'group':<42}{'metric':<32}{'n':>4}{'point':>10}{'95% CI':>22}{'p':>10}  test")
        print("-" * 100)
        for r in rs:
            ci = f"[{_f(r['lo'])}, {_f(r['hi'])}]" if r["lo"] is not None else "—"
            print(f"{r['group']:<42}{r['metric']:<32}{r['n']:>4}{_f(r['point']):>10}"
                  f"{ci:>22}{_fp(r['p']):>10}  {r['test']}")
            if r["detail"]:
                print(f"{'':<42}    ↳ {r['detail']}")
        print()


# ======================================================================================
# Section 6 — CSV output
# ======================================================================================

def write_csv(csv_path, records):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["target", "group", "metric", "n", "point", "ci_lo", "ci_hi", "p_value",
              "test", "detail"]
    with csv_path.open("w", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in records:
            w.writerow({
                "target": r["target"], "group": r["group"], "metric": r["metric"], "n": r["n"],
                "point": _csvnum(r["point"]), "ci_lo": _csvnum(r["lo"]),
                "ci_hi": _csvnum(r["hi"]), "p_value": _csvnum(r["p"]),
                "test": r["test"], "detail": r["detail"],
            })


def _csvnum(x):
    if x is None:
        return ""
    if isinstance(x, float) and math.isnan(x):
        return "nan"
    return f"{x:.6f}"


# ======================================================================================
# Section 7 — determinism digest
# ======================================================================================

def digest(records):
    parts = [f"alpha={ALPHA}", f"n_boot={N_BOOT}", f"n_perm={N_PERM}", f"seed={SEED}"]
    for r in records:
        parts.append("|".join([
            r["target"], r["group"], r["metric"], str(r["n"]),
            _csvnum(r["point"]), _csvnum(r["lo"]), _csvnum(r["hi"]), _csvnum(r["p"]), r["test"],
        ]))
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


VAULT_RECIPE = """\
Vault §5.1/§5.3 (private; NOT recomputable here — the vault is not in this repo)
--------------------------------------------------------------------------------
Run the SAME stats on the operator's machine over the vault per-query recall outputs
(reformulated-BM25 vs dense vs HyDE, n=21):

  python3 kb_bench/stats.py --stats-from-csv <per-query.csv> \\
      --id-col qid --value-cols reformulated_bm25,dense,hyde

where <per-query.csv> has one row per query and one numeric column per method (per-query
recall@k). The entry point reports, for EACH method, a bootstrap 95% CI on mean recall; and for
EACH method pair, a paired-bootstrap mean-difference CI + p AND a Wilcoxon signed-rank p on the
per-query differences (same 10k bootstrap, Wilson, exact-McNemar-where-binary, Wilcoxon, alpha=0.05
declared here). Numbers are printed; no verdict is drawn."""


# ======================================================================================
# Section 8 — generic per-query CSV entry point (vault §5.1/§5.3; operator-run)
# ======================================================================================

def run_stats_from_csv(csv_path, id_col=None, value_cols=None, binary=False):
    """Operator entry point for an arbitrary per-query CSV (one row per query, one numeric column
    per method). For each method: bootstrap 95% CI on the mean. For each method PAIR: paired
    bootstrap mean-difference CI + p, Wilcoxon signed-rank p, and (if --binary) exact McNemar p.
    Stdlib, deterministic. Prints numbers + a REPORT-DIGEST; draws NO verdict."""
    with open(csv_path, newline="") as fh:
        rows = list(_csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"STOP: no rows in {csv_path}")
    header = list(rows[0].keys())
    if value_cols:
        cols = [c for c in value_cols if c in header]
        missing = [c for c in value_cols if c not in header]
        if missing:
            raise SystemExit(f"STOP: --value-cols not in CSV header: {missing}")
    else:
        cols = []
        for c in header:
            if c == id_col:
                continue
            try:
                [float(r[c]) for r in rows]
                cols.append(c)
            except (ValueError, KeyError):
                continue
    if len(cols) < 1:
        raise SystemExit("STOP: no numeric value columns found")
    data = {c: [float(r[c]) for r in rows] for c in cols}
    n = len(rows)
    recs = []
    for c in cols:
        ci = bootstrap_ci(data[c], _mean)
        recs.append(_rec("from-csv", c, "mean", n, ci["point"], ci["lo"], ci["hi"], None,
                         "bootstrap", ""))
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = cols[i], cols[j]
            pb = paired_bootstrap_diff(data[a], data[b])
            recs.append(_rec("from-csv", f"{a} - {b}", "mean diff", n, pb["point"], pb["lo"],
                             pb["hi"], pb["p"], "paired-bootstrap", ""))
            wx = wilcoxon_signed_rank([data[a][k] - data[b][k] for k in range(n)])
            recs.append(_rec("from-csv", f"{a} vs {b}", "Wilcoxon signed-rank",
                             wx["n_nonzero"], None, None, None, wx["p"], "Wilcoxon",
                             f"W+={wx['w_plus']:.1f} W-={wx['w_minus']:.1f} z={_f(wx['z'],3)}"))
            if binary:
                aa = {str(k): data[a][k] >= 0.5 for k in range(n)}
                bb = {str(k): data[b][k] >= 0.5 for k in range(n)}
                bc, cc, npair = _discordant(aa, bb)
                recs.append(_rec("from-csv", f"{a} vs {b}", "McNemar (binary>=0.5)", npair,
                                 None, None, None, mcnemar_exact(bc, cc), "McNemar-exact",
                                 f"b={bc} c={cc}"))
    print_report(recs)
    print(f"REPORT-DIGEST sha256={digest(recs)}")
    return recs


# ======================================================================================
# Section 9 — self-test (KNOWN-ANSWER; stdlib; torch-free)
# ======================================================================================

def self_test():
    import itertools
    ok = True

    # 1) Wilson score interval — KNOWN ANSWER wilson_ci(8,10) = (0.49016247…, 0.94331784…)
    lo, hi = wilson_ci(8, 10)
    if abs(lo - 0.4901624715366419) < 1e-9 and abs(hi - 0.9433178485456248) < 1e-9:
        print(f"  [ok] wilson_ci(8,10) = ({lo:.8f}, {hi:.8f})")
    else:
        print(f"  [FAIL] wilson_ci(8,10) = ({lo!r}, {hi!r})"); ok = False
    # edge cases: k=0 and k=n are bounded inside [0,1]
    l0, h0 = wilson_ci(0, 10)
    ln, hn = wilson_ci(10, 10)
    if abs(l0) < 1e-9 and 0.2 < h0 < 0.3 and 0.7 < ln < 0.73 and abs(hn - 1.0) < 1e-9:
        print(f"  [ok] wilson edge cases: (0,10)->[0,{h0:.4f}]  (10,10)->[{ln:.4f},1]")
    else:
        print(f"  [FAIL] wilson edges (0,10)=({l0},{h0}) (10,10)=({ln},{hn})"); ok = False

    # 2) exact McNemar — hand values
    checks = [(mcnemar_exact(4, 0), 0.125), (mcnemar_exact(8, 2), 0.109375),
              (mcnemar_exact(1, 0), 1.0), (mcnemar_exact(0, 0), 1.0),
              (mcnemar_exact(3, 3), 1.0)]
    if all(abs(g - e) < 1e-12 for g, e in checks):
        print("  [ok] mcnemar_exact: (4,0)=0.125  (8,2)=0.109375  (1,0)=1  (0,0)=1  (3,3)=1")
    else:
        print(f"  [FAIL] mcnemar checks {checks}"); ok = False
    # cross-check the exact binomial tail against math.comb enumeration for a mid case
    b, c = 9, 3
    n = b + c
    hand = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / (2 ** n))
    if abs(mcnemar_exact(b, c) - hand) < 1e-12:
        print(f"  [ok] mcnemar_exact(9,3) = {mcnemar_exact(9, 3):.6f} matches binomial tail")
    else:
        print(f"  [FAIL] mcnemar_exact(9,3) {mcnemar_exact(9, 3)} != {hand}"); ok = False

    # 3) Spearman — KNOWN ANSWERS (+1 / -1 / one tie / zero-variance nan)
    sp = [(spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0),
          (spearman([1, 2, 3, 4], [40, 30, 20, 10]), -1.0),
          (spearman([1, 2, 3, 4], [1, 2, 2, 3]), 0.9486832980505138)]
    if all(abs(g - e) < 1e-9 for g, e in sp) and math.isnan(spearman([1, 1, 1], [1, 2, 3])):
        print("  [ok] spearman known-answers: +1 / -1 / tie=0.94868… / zero-var=nan")
    else:
        print(f"  [FAIL] spearman {sp}"); ok = False
    # Pearson known answer
    if abs(pearson([1, 2, 3, 4, 5], [2, 4, 6, 8, 10]) - 1.0) < 1e-12:
        print("  [ok] pearson perfect-line = 1.0")
    else:
        print("  [FAIL] pearson"); ok = False

    # 4) inverse-normal — KNOWN ANSWER probit(0.975) = 1.959963985
    z = _z_for_alpha(0.05)
    if abs(z - 1.959963984540054) < 1e-9 and abs(_norm_cdf(z) - 0.975) < 1e-12:
        print(f"  [ok] z_for_alpha(0.05) = {z:.9f}  (norm_cdf round-trips)")
    else:
        print(f"  [FAIL] z_for_alpha {z}"); ok = False

    # 5) bootstrap_ci — REPRODUCIBLE (byte-identical across two calls) + sane mean CI
    b1 = bootstrap_ci(list(range(1, 11)), _mean, n_boot=2000, seed=0)
    b2 = bootstrap_ci(list(range(1, 11)), _mean, n_boot=2000, seed=0)
    if b1 == b2 and b1["point"] == 5.5 and b1["lo"] < 5.5 < b1["hi"]:
        print(f"  [ok] bootstrap_ci reproducible: mean=5.5 CI=[{b1['lo']:.3f},{b1['hi']:.3f}]")
    else:
        print(f"  [FAIL] bootstrap_ci {b1} {b2}"); ok = False
    # paired_bootstrap_diff reproducible + obvious shift has small p
    pb1 = paired_bootstrap_diff([5, 6, 7, 8, 9], [1, 2, 3, 4, 5], n_boot=2000, seed=0)
    pb2 = paired_bootstrap_diff([5, 6, 7, 8, 9], [1, 2, 3, 4, 5], n_boot=2000, seed=0)
    if pb1 == pb2 and abs(pb1["point"] - 4.0) < 1e-12 and pb1["p"] < 0.05:
        print(f"  [ok] paired_bootstrap_diff reproducible: diff=4.0 p={pb1['p']:.4f}")
    else:
        print(f"  [FAIL] paired_bootstrap_diff {pb1}"); ok = False

    # 6) Wilcoxon normal-approx — validate against EXACT enumeration (no ties) within tolerance
    def exact_wsr(diffs):
        d = [x for x in diffs if x != 0]
        ranks = _one_based_avg_ranks([abs(x) for x in d])
        wp_obs = sum(r for r, x in zip(ranks, d) if x > 0)
        mu = sum(ranks) / 2.0
        dev = abs(wp_obs - mu)
        tot = cnt = 0
        for signs in itertools.product([0, 1], repeat=len(d)):
            wp = sum(r for r, s in zip(ranks, signs) if s == 1)
            tot += 1
            if abs(wp - mu) >= dev - 1e-12:
                cnt += 1
        return cnt / tot
    wok = True
    for diffs in [[-1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6, 7, 8], [-2, -1, 3, 4, 5, 6, 7]]:
        na = wilcoxon_signed_rank(diffs)["p"]
        ex = exact_wsr(diffs)
        if abs(na - ex) > 0.03:
            wok = False
            print(f"  [FAIL] wilcoxon {diffs}: normal={na:.4f} exact={ex:.4f}")
    if wok:
        print("  [ok] wilcoxon normal-approx within 0.03 of exact enumeration (3 cases)")
    ok = ok and wok
    # zeros dropped; all-positive -> small p; W+ statistic correct
    w = wilcoxon_signed_rank([0, 1, 2, 3, 4, 5])
    if w["n_nonzero"] == 5 and w["w_plus"] == 15.0 and w["p"] < 0.1:
        print(f"  [ok] wilcoxon drops zeros: n_nonzero=5 W+=15 p={w['p']:.4f}")
    else:
        print(f"  [FAIL] wilcoxon zero-drop {w}"); ok = False

    # 7) Spearman bootstrap CI + permutation p — REPRODUCIBLE; perfect monotone -> tiny p
    c1 = spearman_bootstrap_ci([1, 2, 3, 4, 5, 6, 7, 8], [2, 1, 4, 3, 6, 5, 8, 7],
                               n_boot=2000, seed=0)
    c2 = spearman_bootstrap_ci([1, 2, 3, 4, 5, 6, 7, 8], [2, 1, 4, 3, 6, 5, 8, 7],
                               n_boot=2000, seed=0)
    p1 = spearman_permutation_p(list(range(10)), list(range(10)), n_perm=2000, seed=0)
    p2 = spearman_permutation_p(list(range(10)), list(range(10)), n_perm=2000, seed=0)
    if c1 == c2 and p1 == p2 and p1["p"] < 0.01:
        print(f"  [ok] spearman boot/perm reproducible: rho={c1['point']:.4f} "
              f"CI=[{c1['lo']:.3f},{c1['hi']:.3f}] perm-p={p1['p']:.4f}")
    else:
        print(f"  [FAIL] spearman boot/perm {c1} {c2} {p1} {p2}"); ok = False

    # 8) FROZEN predictor cells reproduce the published per-corpus Spearman EXACTLY
    exp = {"react": 0.9500, "django": 0.9328, "kubernetes": 0.8358}
    sok = True
    for corpus, e in exp.items():
        pr = [c[2] for c in PREDICTOR_CELLS[corpus]]
        me = [c[3] for c in PREDICTOR_CELLS[corpus]]
        got = spearman(pr, me)
        if abs(round(got, 4) - e) > 1e-4:
            sok = False
            print(f"  [FAIL] {corpus} spearman {got:.4f} != memo {e}")
    pooled = [(c[2], c[3]) for k in PREDICTOR_CELLS for c in PREDICTOR_CELLS[k]]
    gp = spearman([p[0] for p in pooled], [p[1] for p in pooled])
    if sok and abs(round(gp, 4) - 0.9616) < 1e-4:
        print("  [ok] frozen predictor cells reproduce memo Spearman: react .95 / django .9328 / "
              "k8s .8358 / pooled-27 .9616")
    else:
        ok = False
        if sok:
            print(f"  [FAIL] pooled-27 spearman {gp:.4f} != 0.9616")

    # 9) digest stable across two builds of the same record list
    rs = [_rec("t", "g", "m", 5, 0.5, 0.1, 0.9, 0.03, "x", "d")]
    if digest(rs) == digest(rs):
        print(f"  [ok] digest stable sha256={digest(rs)[:16]}…")
    else:
        print("  [FAIL] digest unstable"); ok = False

    # 10) stdlib-only path: no numpy/scipy/torch imported
    if any(m in sys.modules for m in ("numpy", "scipy", "torch")):
        print("  [FAIL] numpy/scipy/torch imported on the stdlib self-test path"); ok = False
    else:
        print("  [ok] no numpy/scipy/torch imported (stdlib-only path)")

    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


# ======================================================================================
# Section 10 — CLI
# ======================================================================================

def run_full(csv_out=None):
    records = []
    records += compute_agent_trace()
    records += compute_predictor()
    records += compute_codebase()
    records += compute_small_n()
    print_report(records)
    print(VAULT_RECIPE)
    print()
    if csv_out:
        write_csv(csv_out, records)
        print(f"CSV written: {csv_out}")
    print(f"REPORT-DIGEST sha256={digest(records)}")
    return records


def main(argv):
    ap = argparse.ArgumentParser(
        description="Statistical rigor layer (roadmap #3): bootstrap CIs + paired significance "
                    "over the FROZEN read-budget-retrieval artifacts. Numbers only; no verdict.")
    ap.add_argument("--self-test", action="store_true",
                    help="run the known-answer self-test (stdlib, torch-free)")
    ap.add_argument("--csv", help="write the per-statistic table to this CSV path")
    ap.add_argument("--stats-from-csv",
                    help="operator entry point: run bootstrap/Wilcoxon over an arbitrary per-query "
                         "CSV (one row/query, one numeric column/method) — e.g. the vault recall CSV")
    ap.add_argument("--id-col", default=None, help="(--stats-from-csv) id column to ignore")
    ap.add_argument("--value-cols", default=None,
                    help="(--stats-from-csv) comma-list of method columns (default: all numeric)")
    ap.add_argument("--binary", action="store_true",
                    help="(--stats-from-csv) also run exact McNemar treating values>=0.5 as success")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    if args.stats_from_csv:
        value_cols = ([c.strip() for c in args.value_cols.split(",") if c.strip()]
                      if args.value_cols else None)
        run_stats_from_csv(Path(args.stats_from_csv).expanduser().resolve(),
                           id_col=args.id_col, value_cols=value_cols, binary=args.binary)
        return 0

    for pth in (V3_TRACES, V4_TRACES, CODEBASE_READCOST):
        if not pth.exists():
            raise SystemExit(f"STOP: frozen artifact not found: {pth}")
    run_full(Path(args.csv).expanduser().resolve() if args.csv else None)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))



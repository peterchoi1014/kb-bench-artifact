#!/usr/bin/env python3
"""Pre-registered certification construction + corpus-respecting robustness.

Stdlib-only extension module. It does not edit or recompute the frozen
``stats.py::PREDICTOR_CELLS`` inputs for Part B1.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
RESULTS_PATH = REPO_ROOT / "results" / "RESULTS-certification-and-robustness.md"
CSV_PATH = REPO_ROOT / "data" / "certification-robustness.csv"
PREREG_COMMIT = "5807ee97bf27005ebeaeec9dde302e197f0c911d"

# Import the unchanged repo primitives. Keep this script runnable by path from repo root.
sys.path.insert(0, str(HERE))
import stats as kb_stats  # noqa: E402
from bench import BM25, Doc, recall_at_k  # noqa: E402

ALPHA = 0.05
STAT_TOL = 1e-12
PART_A_MARGIN = 0.20
HS1_THRESHOLD = 0.80
HS2_MIN_CORPORA = 2
HS3_THRESHOLD = 0.80
B2_BOOTSTRAP_MIN = 2000
KEYS = ("directory", "semantic", "lexical")
TOPK_GRID = (1, 2, 3)
CORPORA = ("react", "django", "kubernetes")
N_EFF_PER_CORPUS = 9


@dataclass(frozen=True)
class SyntheticDoc:
    slug: str
    shard: str
    body: str
    relevant: bool = False


class FixedRouter:
    """Same deterministic router for both Part-A synthetic corpora."""

    def rank(self, query: str) -> list[str]:
        _ = query
        return ["gold", "other"]


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _fmt(x: Any, digits: int = 6) -> str:
    if isinstance(x, float):
        if math.isnan(x):
            return "nan"
        return f"{x:.{digits}f}"
    return str(x)


def _concentration_from_counts(counts: dict[str, int], k_shards: int) -> float:
    total = sum(counts.values())
    if total <= 0:
        return float("nan")
    logk = math.log(k_shards) if k_shards > 1 else 1.0
    h = -sum((c / total) * math.log(c / total) for c in counts.values() if c > 0)
    return 1.0 - h / logk


def _part_a_variant(name: str) -> list[SyntheticDoc]:
    # A and B hold the same relevant document in the same routed shard. B adds a
    # same-shard non-relevant competitor whose shorter text gives it a higher BM25 score.
    docs = [
        SyntheticDoc("rel", "gold", "alpha beta gamma", relevant=True),
        SyntheticDoc("far-noise", "other", "omega theta", relevant=False),
    ]
    if name == "B":
        docs.append(SyntheticDoc("competitor", "gold", "alpha beta", relevant=False))
    return docs


def _routed_recall_for_synthetic(docs: list[SyntheticDoc], query: str, k: int) -> tuple[float, list[str]]:
    router = FixedRouter()
    routed = set(router.rank(query)[:1])
    bm25_docs = [Doc(slug=d.slug, title="", aliases=[], dtype=d.shard, body=d.body) for d in docs]
    ranked = BM25(bm25_docs).rank(query)
    shard_by_slug = {d.slug: d.shard for d in docs}
    ranked_routed = [slug for slug in ranked if shard_by_slug[slug] in routed]
    relevant = {d.slug for d in docs if d.relevant}
    return recall_at_k(ranked_routed, relevant, k), ranked_routed


def compute_part_a() -> dict[str, Any]:
    rows = []
    query = "alpha beta"
    k = 1
    for label in ("A", "B"):
        docs = _part_a_variant(label)
        rel_counts: dict[str, int] = {}
        for d in docs:
            if d.relevant:
                rel_counts[d.shard] = rel_counts.get(d.shard, 0) + 1
        routed_shards = set(FixedRouter().rank(query)[:1])
        n_rel = sum(rel_counts.values())
        coverage = sum(c for s, c in rel_counts.items() if s in routed_shards) / n_rel
        spread_ceiling = sum(sorted(rel_counts.values(), reverse=True)[:1]) / n_rel
        recall, ranked_routed = _routed_recall_for_synthetic(docs, query, k)
        rows.append({
            "partition": label,
            "C(P,W)": _concentration_from_counts(rel_counts, 2),
            "coverage_rho": coverage,
            "spread_ceiling": spread_ceiling,
            "routed_recall@1": recall,
            "ranked_routed": ranked_routed,
            "n_nonrel_in_routed_shard": sum(1 for d in docs if (not d.relevant) and d.shard == "gold"),
        })
    max_stat_delta = max(
        abs(rows[0][metric] - rows[1][metric])
        for metric in ("C(P,W)", "coverage_rho", "spread_ceiling")
    )
    recall_delta = abs(rows[0]["routed_recall@1"] - rows[1]["routed_recall@1"])
    passed = max_stat_delta <= STAT_TOL and recall_delta >= PART_A_MARGIN
    return {
        "query": query,
        "k": k,
        "rows": rows,
        "max_stat_delta": max_stat_delta,
        "recall_delta": recall_delta,
        "pass": passed,
        "claim": (
            "Coverage/concentration/spread statistics are insufficient to certify routed "
            "losslessness: there exist two partitions with identical such statistics and "
            "different routed recall under the same router and ranker; certification therefore "
            "requires a retrieval probe (it cannot be read off partition statistics)."
        ),
    }


def exact_spearman_permutation_p(xs: list[float], ys: list[float]) -> dict[str, Any]:
    """Exact two-sided permutation p by enumerating all n! shuffles of y positions."""
    obs = kb_stats.spearman(xs, ys)
    if math.isnan(obs):
        return {"point": obs, "p": float("nan"), "n_perm": 0, "method": "exact-enumeration"}
    ge = 0
    total = 0
    threshold = abs(obs) - 1e-12
    for perm in itertools.permutations(ys):
        rho = kb_stats.spearman(xs, list(perm))
        if not math.isnan(rho) and abs(rho) >= threshold:
            ge += 1
        total += 1
    return {"point": obs, "p": ge / total, "n_perm": total, "method": "exact-enumeration"}


def fisher_z_meta(rhos: list[float], n_eff: list[int], mode: str) -> dict[str, Any]:
    if len(rhos) != len(n_eff):
        raise ValueError("rhos and n_eff must align")
    zs = [math.atanh(max(min(r, 1.0 - 1e-15), -1.0 + 1e-15)) for r in rhos]
    variances = [1.0 / (n - 3.0) for n in n_eff]
    if mode == "equal":
        weights = [1.0 for _ in zs]
        denom = sum(weights)
        mean_z = sum(w * z for w, z in zip(weights, zs)) / denom
        var_z = sum(((w / denom) ** 2) * v for w, v in zip(weights, variances))
    elif mode == "inverse_variance":
        weights = [1.0 / v for v in variances]
        denom = sum(weights)
        mean_z = sum(w * z for w, z in zip(weights, zs)) / denom
        var_z = 1.0 / denom
    else:
        raise ValueError(f"unknown meta mode: {mode}")
    zcrit = kb_stats._z_for_alpha(ALPHA)  # unchanged stats.py primitive
    se = math.sqrt(var_z)
    lo_z = mean_z - zcrit * se
    hi_z = mean_z + zcrit * se
    return {
        "method": mode,
        "k_corpora": len(rhos),
        "n_eff_per_corpus": list(n_eff),
        "rho": math.tanh(mean_z),
        "lo": math.tanh(lo_z),
        "hi": math.tanh(hi_z),
        "z": mean_z,
        "se_z": se,
    }


def kendall_tau_three(pred_scores: dict[str, float], meas_scores: dict[str, float]) -> float:
    concordant = 0
    discordant = 0
    total = 0
    for a, b in itertools.combinations(KEYS, 2):
        ps = (pred_scores[a] > pred_scores[b]) - (pred_scores[a] < pred_scores[b])
        ms = (meas_scores[a] > meas_scores[b]) - (meas_scores[a] < meas_scores[b])
        total += 1
        prod = ps * ms
        if prod > 0:
            concordant += 1
        elif prod < 0:
            discordant += 1
    return (concordant - discordant) / total if total else float("nan")


def _order_from_scores(scores: dict[str, float]) -> list[str]:
    return sorted(scores, key=lambda key: (scores[key], key))


def compute_part_b1() -> dict[str, Any]:
    per_corpus = []
    pooled_pairs: list[tuple[float, float]] = []
    for corpus in CORPORA:
        cells = kb_stats.PREDICTOR_CELLS[corpus]
        pred = [c[2] for c in cells]
        meas = [c[3] for c in cells]
        pooled_pairs.extend(zip(pred, meas))
        exact_p = exact_spearman_permutation_p(pred, meas)
        stats_perm = kb_stats.spearman_permutation_p(pred, meas)
        pred_by_key = {key: _mean([c[2] for c in cells if c[0] == key]) for key in KEYS}
        meas_by_key = {key: _mean([c[3] for c in cells if c[0] == key]) for key in KEYS}
        pred_order = _order_from_scores(pred_by_key)
        meas_order = _order_from_scores(meas_by_key)
        per_corpus.append({
            "corpus": corpus,
            "n_cells": len(cells),
            "spearman": exact_p["point"],
            "p_exact": exact_p["p"],
            "n_perm_exact": exact_p["n_perm"],
            "p_stats_shuffle_10000": stats_perm["p"],
            "predicted_tax_by_key": pred_by_key,
            "measured_tax_by_key": meas_by_key,
            "predicted_order_low_to_high_tax": pred_order,
            "measured_order_low_to_high_tax": meas_order,
            "order_exact_match": pred_order == meas_order,
            "kendall_tau": kendall_tau_three(pred_by_key, meas_by_key),
            "predicted_semantic_lowest": pred_order[0] == "semantic",
            "measured_semantic_lowest": meas_order[0] == "semantic",
        })
    pooled_rho = kb_stats.spearman([p for p, _m in pooled_pairs], [m for _p, m in pooled_pairs])
    rhos = [row["spearman"] for row in per_corpus]
    n_eff = [N_EFF_PER_CORPUS for _ in per_corpus]
    meta_equal = fisher_z_meta(rhos, n_eff, "equal")
    meta_inv = fisher_z_meta(rhos, n_eff, "inverse_variance")
    hs1_pass = meta_inv["rho"] >= HS1_THRESHOLD
    order_match_count = sum(1 for row in per_corpus if row["order_exact_match"])
    semantic_lowest_count = sum(1 for row in per_corpus if row["measured_semantic_lowest"])
    hs2_pass = order_match_count >= HS2_MIN_CORPORA and semantic_lowest_count >= HS2_MIN_CORPORA
    return {
        "per_corpus": per_corpus,
        "pooled27_spearman": pooled_rho,
        "meta_equal": meta_equal,
        "meta_inverse_variance": meta_inv,
        "n_eff_choice": (
            "n_eff=9 per corpus for Fisher-z variance, matching the 9 frozen cells within each "
            "corpus; route_topk nesting means this is a precision convention, not proof of iid cells."
        ),
        "order_match_count": order_match_count,
        "semantic_lowest_count": semantic_lowest_count,
        "hs1_pass": hs1_pass,
        "hs2_pass": hs2_pass,
    }


def assess_b2() -> dict[str, Any]:
    route_files = sorted(p.name for p in (HERE / "data").glob("*routes*semantic*.json"))
    needed = [
        "per-query routed recall rows for each corpus/key/route_topk cell", 
        "frozen semantic routes for the multi-target queries in react, django, and kubernetes",
    ]
    reasons = [
        "B1's authoritative input, stats.py::PREDICTOR_CELLS, stores only aggregate 9-cell taxes, not per-query rows.",
        "The original semantic router path in predictor.py::_build_key imports numpy and content_bench.semantic_embeddings/CentroidRouter to rank semantic shards.",
        "Committed semantic route artifacts are insufficient for this bootstrap: found "
        + (", ".join(route_files) if route_files else "none")
        + "; they do not cover all multi-target react/django/kubernetes query routes.",
        "Using frozen semantic shard maps with a BM25-over-shard router would change the router and would not reproduce the frozen 27-cell claim.",
    ]
    return {
        "ran": False,
        "status": "BLOCKED",
        "B_requested_min": B2_BOOTSTRAP_MIN,
        "needed": needed,
        "reasons": reasons,
        "hs3_pass": None,
    }


def _digest_payload(result: dict[str, Any]) -> str:
    key_numbers = {
        "part_a": {
            "rows": [
                {
                    "partition": r["partition"],
                    "C": r["C(P,W)"],
                    "rho": r["coverage_rho"],
                    "spread": r["spread_ceiling"],
                    "recall": r["routed_recall@1"],
                }
                for r in result["part_a"]["rows"]
            ],
            "max_stat_delta": result["part_a"]["max_stat_delta"],
            "recall_delta": result["part_a"]["recall_delta"],
            "pass": result["part_a"]["pass"],
        },
        "part_b": {
            "per_corpus": [
                {
                    "corpus": r["corpus"],
                    "spearman": r["spearman"],
                    "p_exact": r["p_exact"],
                    "order": r["measured_order_low_to_high_tax"],
                    "match": r["order_exact_match"],
                    "semantic_lowest": r["measured_semantic_lowest"],
                }
                for r in result["part_b1"]["per_corpus"]
            ],
            "pooled27": result["part_b1"]["pooled27_spearman"],
            "meta_equal": result["part_b1"]["meta_equal"],
            "meta_inverse_variance": result["part_b1"]["meta_inverse_variance"],
            "hs1": result["part_b1"]["hs1_pass"],
            "hs2": result["part_b1"]["hs2_pass"],
            "b2_status": result["b2"]["status"],
            "hs3": result["b2"]["hs3_pass"],
        },
    }
    return json.dumps(key_numbers, sort_keys=True, separators=(",", ":"), allow_nan=False)


def compute_all() -> dict[str, Any]:
    result = {
        "part_a": compute_part_a(),
        "part_b1": compute_part_b1(),
        "b2": assess_b2(),
    }
    digest = hashlib.sha256(_digest_payload(result).encode("utf-8")).hexdigest()
    result["digest"] = digest
    return result


def write_csv(result: dict[str, Any], path: Path = CSV_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["section", "scope", "metric", "value", "lo", "hi", "p", "n", "method", "pass", "notes"]
    rows: list[dict[str, Any]] = []
    pa = result["part_a"]
    for r in pa["rows"]:
        for metric in ("C(P,W)", "coverage_rho", "spread_ceiling", "routed_recall@1"):
            rows.append({
                "section": "part_a",
                "scope": r["partition"],
                "metric": metric,
                "value": r[metric],
                "lo": "",
                "hi": "",
                "p": "",
                "n": "1 query",
                "method": "synthetic-bm25",
                "pass": pa["pass"],
                "notes": f"n_nonrel_in_routed_shard={r['n_nonrel_in_routed_shard']}",
            })
    for row in result["part_b1"]["per_corpus"]:
        rows.append({
            "section": "part_b1",
            "scope": row["corpus"],
            "metric": "Spearman(predicted_tax,measured_tax)",
            "value": row["spearman"],
            "lo": "",
            "hi": "",
            "p": row["p_exact"],
            "n": row["n_cells"],
            "method": "stats.spearman + exact permutation enumeration",
            "pass": "",
            "notes": "route_topk nested; p enumerates cell-label permutations",
        })
        rows.append({
            "section": "part_b1",
            "scope": row["corpus"],
            "metric": "key_order_exact_match",
            "value": int(row["order_exact_match"]),
            "lo": "",
            "hi": "",
            "p": "",
            "n": 3,
            "method": "mean over route_topk={1,2,3}",
            "pass": "",
            "notes": "pred=" + " < ".join(row["predicted_order_low_to_high_tax"]) + "; meas=" + " < ".join(row["measured_order_low_to_high_tax"]),
        })
        rows.append({
            "section": "part_b1",
            "scope": row["corpus"],
            "metric": "semantic_lowest_measured_tax",
            "value": int(row["measured_semantic_lowest"]),
            "lo": "",
            "hi": "",
            "p": "",
            "n": 3,
            "method": "mean over route_topk={1,2,3}",
            "pass": "",
            "notes": "measured order low-to-high: " + " < ".join(row["measured_order_low_to_high_tax"]),
        })
    rows.append({
        "section": "part_b1",
        "scope": "pooled-27",
        "metric": "cell_pooled_spearman",
        "value": result["part_b1"]["pooled27_spearman"],
        "lo": "",
        "hi": "",
        "p": "",
        "n": 27,
        "method": "descriptive cell pooling",
        "pass": "",
        "notes": "reported alongside corpus-respecting meta-analysis",
    })
    for meta_name in ("meta_equal", "meta_inverse_variance"):
        meta = result["part_b1"][meta_name]
        rows.append({
            "section": "part_b1",
            "scope": meta_name,
            "metric": "Fisher-z meta rho",
            "value": meta["rho"],
            "lo": meta["lo"],
            "hi": meta["hi"],
            "p": "",
            "n": meta["k_corpora"],
            "method": meta["method"],
            "pass": result["part_b1"]["hs1_pass"] if meta_name == "meta_inverse_variance" else "",
            "notes": result["part_b1"]["n_eff_choice"],
        })
    rows.extend([
        {"section": "hypothesis", "scope": "HS1", "metric": "meta rho >= 0.80", "value": result["part_b1"]["meta_inverse_variance"]["rho"], "lo": result["part_b1"]["meta_inverse_variance"]["lo"], "hi": result["part_b1"]["meta_inverse_variance"]["hi"], "p": "", "n": 3, "method": "inverse-variance Fisher-z", "pass": result["part_b1"]["hs1_pass"], "notes": "CI reported separately from threshold"},
        {"section": "hypothesis", "scope": "HS2", "metric": "order match >=2/3 AND semantic lowest >=2/3", "value": f"order={result['part_b1']['order_match_count']}/3; semantic_lowest={result['part_b1']['semantic_lowest_count']}/3", "lo": "", "hi": "", "p": "", "n": 3, "method": "key-order transfer", "pass": result["part_b1"]["hs2_pass"], "notes": "semantic-lowest uses measured tax"},
        {"section": "hypothesis", "scope": "HS3", "metric": "bootstrap median rho >=0.80 on >=2/3", "value": "NA", "lo": "", "hi": "", "p": "", "n": "", "method": "query block bootstrap", "pass": "NA", "notes": "B2 blocked: " + result["b2"]["reasons"][0]},
        {"section": "integrity", "scope": "report", "metric": "REPORT-DIGEST sha256", "value": result["digest"], "lo": "", "hi": "", "p": "", "n": "", "method": "sha256 canonical key-number JSON", "pass": "", "notes": ""},
    ])
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def _markdown_table(headers: list[str], rows: list[list[Any]], digits: int = 6) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(_fmt(x, digits) for x in row) + " |")
    return "\n".join(out)


def render_report(result: dict[str, Any]) -> str:
    pa = result["part_a"]
    b1 = result["part_b1"]
    b2 = result["b2"]
    lines: list[str] = []
    lines.extend([
        "# Certification construction + corpus-respecting robustness",
        "",
        "## Pre-registration (frozen 2026-06-20T10:05:32-07:00 before computing these run numbers)",
        "",
        "### Part A — no-free-certification construction",
        "Claim: coverage rho, relevance concentration C(P,W), and spread_ceiling are insufficient to certify routed losslessness because two partitions/corpora can share those partition-level statistics yet differ in routed recall@k under the same router and BM25 ranker.",
        "",
        f"Integrity note: this pre-registration header was first committed before scoring as `{PREREG_COMMIT}`.",
        "",
        f"PASS iff C(P,W), coverage rho, and spread_ceiling match within tolerance {STAT_TOL:g} and routed recall@k differs by >= {PART_A_MARGIN:.2f}. n=2 synthetic partitions/corpora; same fixed router, same repo BM25 ranker, k=1.",
        "",
        "### Part B — corpus-level / dependence-aware robustness",
        "Frozen input for B1: `kb_bench/stats.py::PREDICTOR_CELLS`. No retrieval is recomputed for B1.",
        "",
        "B1 metrics: per-corpus Spearman(predicted_tax, measured_tax) over each corpus's 9 cells; exact two-sided permutation p by enumerating all 9! cell-label permutations using `stats.spearman` unchanged; Fisher-z meta-analysis over the 3 corpus-level Spearmans with equal and inverse-variance weights.",
        "",
        f"n_eff choice: {b1['n_eff_choice']}",
        "",
        "Shard-key transfer metric: rank directory/semantic/lexical by mean predicted tax and mean measured tax, averaging over route_topk={1,2,3}; report exact order match, Kendall tau, and whether semantic is the measured lowest-tax key.",
        "",
        "B2 metric: query block-bootstrap with B>=2000 only if the frozen stdlib-readable artifacts can reproduce the same 3x3 routed-tax grid by query; otherwise report blocked.",
        "",
        "Hypotheses:",
        f"- HS1: corpus-level meta-analytic rho point estimate >= {HS1_THRESHOLD:.2f}.",
        f"- HS2: predicted shard-key ordering matches measured on >= {HS2_MIN_CORPORA} of 3 corpora AND semantic lowest-tax is correct on >= {HS2_MIN_CORPORA} of 3.",
        f"- HS3: only if B2 runs, median per-corpus bootstrap rho >= {HS3_THRESHOLD:.2f} on >= {HS2_MIN_CORPORA} of 3 corpora.",
        "",
        "## Part A — construction result",
        "",
        f"Synthetic query: `{pa['query']}`. Router always routes `gold` first. BM25 ranking is the repo stdlib `bench.BM25`; routed recall uses the repo-style full BM25 ranking filtered to the routed shard.",
        "",
    ])
    lines.append(_markdown_table(
        ["partition", "C(P,W)", "coverage rho", "spread_ceiling", "routed recall@1", "nonrel docs in routed shard", "routed BM25 order"],
        [
            [r["partition"], r["C(P,W)"], r["coverage_rho"], r["spread_ceiling"], r["routed_recall@1"], r["n_nonrel_in_routed_shard"], ", ".join(r["ranked_routed"])]
            for r in pa["rows"]
        ],
    ))
    lines.extend([
        "",
        f"Mechanical rule: max statistic delta={pa['max_stat_delta']:.12g} <= {STAT_TOL:g}; recall delta={pa['recall_delta']:.6f} >= {PART_A_MARGIN:.2f} -> **{'PASS' if pa['pass'] else 'FAIL'}**.",
        "",
        "Licensed claim statement:",
        f"> {pa['claim']}",
        "",
        "No broader theorem is claimed.",
        "",
        "## Part B1 — corpus-respecting ordinal robustness",
        "",
        "Per-corpus Spearman uses the 9 frozen cells per corpus. Exact p enumerates all 9! permutations; the stats.py 10k-shuffle p is retained in CSV as an audit column, not as the primary p.",
        "",
    ])
    lines.append(_markdown_table(
        ["corpus", "n cells", "rho", "exact p", "9! perms"],
        [[r["corpus"], r["n_cells"], r["spearman"], r["p_exact"], r["n_perm_exact"]] for r in b1["per_corpus"]],
    ))
    lines.extend([
        "",
        f"Descriptive cell-pooled Spearman over 27 nested cells: **{b1['pooled27_spearman']:.6f}** (reported only alongside corpus-respecting analyses).",
        "",
        "### Fisher-z corpus-level meta-analysis",
        "",
    ])
    meta_rows = []
    for label, meta in (("equal weights", b1["meta_equal"]), ("inverse-variance", b1["meta_inverse_variance"])):
        meta_rows.append([label, meta["rho"], meta["lo"], meta["hi"], meta["z"], meta["se_z"], meta["k_corpora"]])
    lines.append(_markdown_table(["method", "rho", "95% CI lo", "95% CI hi", "Fisher z", "SE(z)", "k corpora"], meta_rows))
    lines.extend([
        "",
        "The CI uses the pre-registered Fisher-z variance convention above. k=3 corpora is still few; the interval and point estimate should be treated as corpus-level evidence with high fragility, not as 27 independent confirmations.",
        "",
        "### Shard-key tax ordering transfer",
        "",
    ])
    key_rows = []
    for r in b1["per_corpus"]:
        key_rows.append([
            r["corpus"],
            " < ".join(r["predicted_order_low_to_high_tax"]),
            " < ".join(r["measured_order_low_to_high_tax"]),
            r["order_exact_match"],
            r["kendall_tau"],
            r["measured_semantic_lowest"],
        ])
    lines.append(_markdown_table(["corpus", "predicted tax order (low→high)", "measured tax order (low→high)", "exact match", "Kendall tau", "semantic measured lowest"], key_rows))
    lines.extend([
        "",
        f"Order exact matches: {b1['order_match_count']}/3. Semantic measured lowest-tax: {b1['semantic_lowest_count']}/3.",
        "",
        "Mean tax by key (averaged over route_topk):",
        "",
    ])
    tax_rows = []
    for r in b1["per_corpus"]:
        for key in KEYS:
            tax_rows.append([r["corpus"], key, r["predicted_tax_by_key"][key], r["measured_tax_by_key"][key]])
    lines.append(_markdown_table(["corpus", "key", "mean predicted tax", "mean measured tax"], tax_rows))
    lines.extend([
        "",
        "## Part B2 — query block-bootstrap",
        "",
        f"Status: **{b2['status']}**; B2 did not run.",
        "",
        "Reasons:",
    ])
    for reason in b2["reasons"]:
        lines.append(f"- {reason}")
    lines.extend([
        "",
        "HS3 is therefore **NA** rather than PASS/FAIL.",
        "",
        "## Mechanical hypothesis outcomes",
        "",
        _markdown_table(
            ["hypothesis", "threshold", "measured", "outcome"],
            [
                ["HS1", f"meta rho >= {HS1_THRESHOLD:.2f}", b1["meta_inverse_variance"]["rho"], "PASS" if b1["hs1_pass"] else "FAIL"],
                ["HS2", "order match >=2/3 AND semantic lowest >=2/3", f"order={b1['order_match_count']}/3; semantic_lowest={b1['semantic_lowest_count']}/3", "PASS" if b1["hs2_pass"] else "FAIL"],
                ["HS3", "bootstrap median rho >=0.80 on >=2/3", "B2 blocked", "NA"],
            ],
        ),
        "",
        "## Reproduce",
        "",
        "```bash",
        "python3 kb_bench/certification_robustness.py --self-test",
        "python3 kb_bench/certification_robustness.py",
        "python3 kb_bench/stats.py --self-test",
        "python3 kb_bench/bench.py --self-test",
        "git diff --exit-code -- kb_bench/stats.py kb_bench/predictor.py",
        "```",
        "",
        f"REPORT-DIGEST sha256={result['digest']}",
        "",
        "CSV artifact: `data/certification-robustness.csv`.",
        "",
        "## Threats / limits",
        "",
        "- k=3 corpora is few; the corpus-level CI and HS1 point estimate can move materially with one new corpus.",
        "- The Part-A construction is synthetic. It proves insufficiency by example for these statistics, not a general theorem over all possible predictors.",
        "- B1 uses frozen aggregate cells only; route_topk cells are nested and not iid.",
        "- B2 is blocked because per-query routed rows/routes for the original semantic router are not frozen in stdlib-readable artifacts for all corpora.",
        "- The Fisher-z n_eff=9 convention may overstate precision under route_topk dependence; it is reported explicitly rather than tuned.",
        "",
    ])
    return "\n".join(lines)


def write_report(result: dict[str, Any], path: Path = RESULTS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(result), encoding="utf-8")


def print_console(result: dict[str, Any]) -> None:
    pa = result["part_a"]
    b1 = result["part_b1"]
    b2 = result["b2"]
    print("PART A")
    for r in pa["rows"]:
        print(
            f"  {r['partition']}: C={r['C(P,W)']:.6f} rho={r['coverage_rho']:.6f} "
            f"spread={r['spread_ceiling']:.6f} routed_R@1={r['routed_recall@1']:.6f} "
            f"ranked={r['ranked_routed']}"
        )
    print(f"  PASS={pa['pass']} max_stat_delta={pa['max_stat_delta']:.12g} recall_delta={pa['recall_delta']:.6f}")
    print("PART B1")
    for r in b1["per_corpus"]:
        print(
            f"  {r['corpus']}: rho={r['spearman']:.6f} exact_p={r['p_exact']:.6f} "
            f"order_match={r['order_exact_match']} semantic_lowest={r['measured_semantic_lowest']}"
        )
    mi = b1["meta_inverse_variance"]
    print(f"  pooled27_rho={b1['pooled27_spearman']:.6f}")
    print(f"  meta_iv_rho={mi['rho']:.6f} CI=[{mi['lo']:.6f},{mi['hi']:.6f}] HS1={b1['hs1_pass']}")
    print(f"  HS2={b1['hs2_pass']} order={b1['order_match_count']}/3 semantic_lowest={b1['semantic_lowest_count']}/3")
    print(f"PART B2: {b2['status']} HS3=NA")
    print(f"REPORT-DIGEST sha256={result['digest']}")


def self_test() -> int:
    ok = True
    rho = kb_stats.spearman([1, 2, 3, 4], [1, 3, 2, 4])
    if abs(rho - 0.8) > 1e-12:
        print(f"[FAIL] 4-point Spearman expected 0.8 got {rho}")
        ok = False
    else:
        print("[ok] 4-point Spearman known answer = 0.8")
    p = exact_spearman_permutation_p([1, 2, 3, 4], [1, 2, 3, 4])
    if abs(p["p"] - (2 / 24)) > 1e-12 or p["n_perm"] != 24:
        print(f"[FAIL] exact permutation p expected 2/24 got {p}")
        ok = False
    else:
        print("[ok] exact permutation p for n=4 perfect rho = 2/24")
    meta = fisher_z_meta([0.0, 0.5], [9, 9], "equal")
    expected = math.tanh(math.atanh(0.5) / 2.0)
    if abs(meta["rho"] - expected) > 1e-12:
        print(f"[FAIL] Fisher-z combine expected {expected} got {meta['rho']}")
        ok = False
    else:
        print(f"[ok] Fisher-z equal combine known answer = {meta['rho']:.12f}")
    tau = kendall_tau_three(
        {"directory": 3.0, "semantic": 1.0, "lexical": 2.0},
        {"directory": 2.0, "semantic": 1.0, "lexical": 3.0},
    )
    if abs(tau - (1 / 3)) > 1e-12:
        print(f"[FAIL] Kendall tau expected 1/3 got {tau}")
        ok = False
    else:
        print("[ok] 3-key Kendall tau known answer = 1/3")
    pa = compute_part_a()
    if not pa["pass"]:
        print(f"[FAIL] Part-A known construction should pass got {pa}")
        ok = False
    else:
        print("[ok] Part-A synthetic construction passes frozen rule")
    forbidden = {"numpy", "torch", "scipy"} & set(sys.modules)
    if forbidden:
        print(f"[FAIL] forbidden modules imported: {sorted(forbidden)}")
        ok = False
    else:
        print("[ok] no numpy/torch/scipy imported")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pre-registered certification/robustness analysis")
    ap.add_argument("--self-test", action="store_true", help="run known-answer checks and exit")
    ap.add_argument("--no-write", action="store_true", help="compute/print only; do not write memo/CSV")
    ap.add_argument("--report-path", type=Path, default=RESULTS_PATH)
    ap.add_argument("--csv-path", type=Path, default=CSV_PATH)
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    result = compute_all()
    if not args.no_write:
        write_csv(result, args.csv_path)
        write_report(result, args.report_path)
    print_console(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

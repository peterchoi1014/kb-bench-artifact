#!/usr/bin/env python3
"""Query-level block-bootstrap for the ordinal routing-tax predictor.

This module deliberately imports and reuses the existing predictor/statistics code instead of
editing it. It reconstructs per-query routed recall rows, checks that their cell aggregates
reproduce stats.PREDICTOR_CELLS, then bootstraps by query blocks so the route_topk nesting stays
inside each resampled unit.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
ROOT_DATA = REPO_ROOT / "data"
RESULTS_MD = REPO_ROOT / "results" / "RESULTS-query-bootstrap.md"

# Match predictor.py's direct-import style when this file is run as a script.
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import predictor  # noqa: E402  (must be imported after sys.path adjustment)
import stats  # noqa: E402

DEFAULT_KEYS = ["directory", "semantic", "lexical"]
TOPK_GRID = (1, 2, 3)
FAITHFULNESS_TOL_PTS = 0.5
DEFAULT_BOOT = 5000
DEFAULT_SEED = 0


@dataclass(frozen=True)
class CorpusSpec:
    name: str
    repo: Path
    gold: Path
    containers: set[str]
    content_prefix: str
    skip_dirs: set[str] | None = None


def corpus_specs() -> list[CorpusSpec]:
    return [
        CorpusSpec(
            "react",
            predictor.DEFAULT_REPO,
            predictor.MULTITARGET_GOLD,
            {"packages"},
            "content-shards",
        ),
        CorpusSpec(
            "django",
            predictor.DJANGO_REPO,
            predictor.DJANGO_GOLD,
            set(predictor.DJANGO_CONTAINERS),
            predictor.DJANGO_CONTENT_PREFIX,
        ),
        CorpusSpec(
            "kubernetes",
            predictor.K8S_REPO,
            predictor.K8S_GOLD,
            set(predictor.K8S_CONTAINERS),
            predictor.K8S_CONTENT_PREFIX,
            predictor._k8s_skip_dirs(),
        ),
    ]


def _mean(xs: Iterable[float]) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def _fmt_float(x: float, digits: int = 6) -> str:
    if x is None:
        return "NA"
    if isinstance(x, float) and math.isnan(x):
        return "nan"
    return f"{x:.{digits}f}"


def _clean_for_json(x: Any) -> Any:
    if isinstance(x, float):
        if math.isnan(x):
            return "NaN"
        if math.isinf(x):
            return "Infinity" if x > 0 else "-Infinity"
        return round(x, 12)
    if isinstance(x, dict):
        return {str(k): _clean_for_json(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, (list, tuple)):
        return [_clean_for_json(v) for v in x]
    return x


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_dumps(obj: Any) -> str:
    return json.dumps(_clean_for_json(obj), sort_keys=True, separators=(",", ":"))


def frozen_cell_map(corpus: str) -> dict[tuple[str, int], dict[str, float]]:
    out: dict[tuple[str, int], dict[str, float]] = {}
    for key, topk, pred_tax, meas_tax in stats.PREDICTOR_CELLS[corpus]:
        out[(key, int(topk))] = {"predicted_tax": float(pred_tax), "measured_tax": float(meas_tax)}
    return out


def load_scored_rows(spec: CorpusSpec, keys: list[str]) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, str]]:
    """Recompute per-query routed rows by importing predictor.py's existing functions unchanged."""
    from codebase_bench import load_repo

    gold_obj = json.loads(spec.gold.read_text())
    queries = gold_obj["queries"]
    k = int(gold_obj.get("k", 10))
    files = load_repo(spec.repo, spec.containers, spec.skip_dirs)
    if not files:
        raise SystemExit(f"No source files found for {spec.name} under {spec.repo}")
    by_path = {cf.path: cf for cf in files}

    all_rows: list[dict[str, Any]] = []
    Ks: dict[str, int] = {}
    errors: dict[str, str] = {}
    for key in keys:
        key_rows: list[dict[str, Any]] = []
        try:
            _labels, router, K = predictor._build_key(files, key, spec.containers, spec.content_prefix)
            Ks[key] = int(K)
            for topk in TOPK_GRID:
                scored = predictor._score_key(files, by_path, router, queries, k, topk)
                for r in scored:
                    q_by_id = {q["id"]: q for q in queries}
                    q = q_by_id.get(r["qid"], {})
                    row = dict(r)
                    row.update(
                        {
                            "corpus": spec.name,
                            "shard_key": key,
                            "route_topk": int(topk),
                            "query": q.get("query", ""),
                            "k": k,
                        }
                    )
                    key_rows.append(row)
        except SystemExit as exc:
            errors[key] = str(exc)
            continue
        except Exception as exc:  # dependency/model failures are recorded, not hidden
            errors[key] = f"{type(exc).__name__}: {exc}"
            continue
        all_rows.extend(key_rows)
    return all_rows, Ks, errors


def write_query_csv(corpus: str, rows: list[dict[str, Any]]) -> tuple[Path, str, int]:
    ROOT_DATA.mkdir(parents=True, exist_ok=True)
    path = ROOT_DATA / f"query-routes-{corpus}.csv"
    fieldnames = [
        "corpus",
        "qid",
        "query",
        "shard_key",
        "route_topk",
        "k",
        "n_gold",
        "beta",
        "rho",
        "r_hat",
        "recall_routed",
        "spread_ceiling",
        "gold_shards",
        "routed_shards",
        "shard_counts_json",
    ]
    ordered = sorted(rows, key=lambda r: (r["qid"], DEFAULT_KEYS.index(r["shard_key"]), r["route_topk"]))
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in ordered:
            w.writerow(
                {
                    "corpus": r["corpus"],
                    "qid": r["qid"],
                    "query": r.get("query", ""),
                    "shard_key": r["shard_key"],
                    "route_topk": r["route_topk"],
                    "k": r["k"],
                    "n_gold": r["n_gold"],
                    "beta": _fmt_float(float(r["beta"]), 12),
                    "rho": _fmt_float(float(r["rho"]), 12),
                    "r_hat": _fmt_float(float(r["r_hat"]), 12),
                    "recall_routed": _fmt_float(float(r["recall_routed"]), 12),
                    "spread_ceiling": _fmt_float(float(r["spread_ceiling"]), 12),
                    "gold_shards": ";".join(r["gold_shards"]),
                    "routed_shards": ";".join(r["routed"]),
                    "shard_counts_json": json.dumps(r["shard_counts"], sort_keys=True, separators=(",", ":")),
                }
            )
    return path, sha256_file(path), len(ordered)


def aggregate_cells(rows: list[dict[str, Any]], Ks: dict[str, int], keys: list[str]) -> dict[tuple[str, int], dict[str, float]]:
    out: dict[tuple[str, int], dict[str, float]] = {}
    for key in keys:
        for topk in TOPK_GRID:
            cell_rows = [r for r in rows if r["shard_key"] == key and int(r["route_topk"]) == topk]
            if not cell_rows:
                continue
            out[(key, topk)] = predictor._aggregate_key(cell_rows, Ks[key])
    return out


def faithfulness_rows(
    corpus: str,
    cells: dict[tuple[str, int], dict[str, float]],
    attempted_keys: list[str],
    errors: dict[str, str],
) -> list[dict[str, Any]]:
    frozen = frozen_cell_map(corpus)
    out: list[dict[str, Any]] = []
    for key in attempted_keys:
        for topk in TOPK_GRID:
            f = frozen.get((key, topk))
            if f is None:
                continue
            c = cells.get((key, topk))
            if c is None:
                reason = errors.get(key, "missing reproduced rows")
                out.append(
                    {
                        "corpus": corpus,
                        "shard_key": key,
                        "route_topk": topk,
                        "frozen_measured_tax": f["measured_tax"],
                        "reproduced_measured_tax": None,
                        "abs_drift_pts": None,
                        "pass": False,
                        "reason": reason,
                    }
                )
                continue
            drift = abs(float(c["measured_tax"]) - float(f["measured_tax"]))
            out.append(
                {
                    "corpus": corpus,
                    "shard_key": key,
                    "route_topk": topk,
                    "frozen_measured_tax": f["measured_tax"],
                    "reproduced_measured_tax": float(c["measured_tax"]),
                    "abs_drift_pts": drift,
                    "pass": drift <= FAITHFULNESS_TOL_PTS,
                    "reason": "",
                }
            )
    return out


def query_blocks(rows: list[dict[str, Any]], keys: list[str]) -> dict[str, list[dict[str, Any]]]:
    blocks: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if r["shard_key"] in keys:
            blocks.setdefault(r["qid"], []).append(r)
    expected = len(keys) * len(TOPK_GRID)
    bad = {qid: len(rs) for qid, rs in blocks.items() if len(rs) != expected}
    if bad:
        raise SystemExit(f"Incomplete query blocks: expected {expected} rows; got {bad}")
    return blocks


def cell_tax_vectors(cells: dict[tuple[str, int], dict[str, float]], keys: list[str]) -> tuple[list[float], list[float]]:
    order = [(key, topk) for key in keys for topk in TOPK_GRID]
    pred = [float(cells[c]["predicted_tax"]) for c in order]
    meas = [float(cells[c]["measured_tax"]) for c in order]
    return pred, meas


def key_order(cells: dict[tuple[str, int], dict[str, float]], keys: list[str], tax_field: str) -> list[str]:
    means = {key: _mean(cells[(key, topk)][tax_field] for topk in TOPK_GRID) for key in keys}
    return sorted(keys, key=lambda k: (means[k], k))


def bootstrap_corpus(
    rows: list[dict[str, Any]],
    Ks: dict[str, int],
    keys: list[str],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    blocks = query_blocks(rows, keys)
    qids = sorted(blocks)
    rng = random.Random(seed)
    rhos: list[float] = []
    order_matches = 0
    rho_ge_09 = 0
    skipped_nan = 0
    for _ in range(n_boot):
        sample_rows: list[dict[str, Any]] = []
        for _ in range(len(qids)):
            sample_rows.extend(blocks[qids[rng.randrange(len(qids))]])
        cells = aggregate_cells(sample_rows, Ks, keys)
        pred, meas = cell_tax_vectors(cells, keys)
        rho = stats.spearman(pred, meas)
        if math.isnan(rho):
            skipped_nan += 1
        else:
            rhos.append(rho)
            if rho >= 0.9:
                rho_ge_09 += 1
        if key_order(cells, keys, "predicted_tax") == key_order(cells, keys, "measured_tax"):
            order_matches += 1
    rhos_sorted = sorted(rhos)
    denom = len(rhos) if rhos else 0
    return {
        "n_queries": len(qids),
        "n_boot": n_boot,
        "n_valid_rho": denom,
        "n_nan_rho": skipped_nan,
        "rho_median": stats._percentile(rhos_sorted, 0.5) if rhos_sorted else float("nan"),
        "rho_lo": stats._percentile(rhos_sorted, stats.ALPHA / 2.0) if rhos_sorted else float("nan"),
        "rho_hi": stats._percentile(rhos_sorted, 1.0 - stats.ALPHA / 2.0) if rhos_sorted else float("nan"),
        "p_rho_ge_09": (rho_ge_09 / denom) if denom else float("nan"),
        "p_order_match": order_matches / n_boot if n_boot else float("nan"),
    }


def leave_one_corpus_out(full_cells: dict[str, dict[tuple[str, int], dict[str, float]]], keys: list[str]) -> list[dict[str, Any]]:
    out = []
    for held in ["react", "django", "kubernetes"]:
        train = [c for c in ["react", "django", "kubernetes"] if c != held]
        train_means: dict[str, float] = {}
        for key in keys:
            vals = []
            for corpus in train:
                vals.extend(full_cells[corpus][(key, topk)]["predicted_tax"] for topk in TOPK_GRID)
            train_means[key] = _mean(vals)
        predicted_order = sorted(keys, key=lambda k: (train_means[k], k))
        held_measured_order = key_order(full_cells[held], keys, "measured_tax")
        out.append(
            {
                "held_out": held,
                "training_corpora": train,
                "predicted_order_from_remaining": predicted_order,
                "held_out_measured_order": held_measured_order,
                "match": predicted_order == held_measured_order,
            }
        )
    return out


def self_test() -> int:
    rows: list[dict[str, Any]] = []
    keys = ["a", "b", "c"]
    for qid in ["q1", "q2", "q3"]:
        for key, r_hat, recall in [("a", 0.90, 0.92), ("b", 0.70, 0.75), ("c", 0.50, 0.55)]:
            rows.append(
                {
                    "qid": qid,
                    "shard_key": key,
                    "route_topk": 1,
                    "beta": 1.0,
                    "rho": 1.0 - r_hat,
                    "r_hat": r_hat,
                    "recall_routed": recall,
                    "spread_ceiling": 1.0,
                    "shard_counts": {key: 1},
                    "n_gold": 1,
                }
            )
    global TOPK_GRID
    old_grid = TOPK_GRID
    TOPK_GRID = (1,)
    try:
        res = bootstrap_corpus(rows, {"a": 1, "b": 1, "c": 1}, keys, n_boot=50, seed=7)
    finally:
        TOPK_GRID = old_grid
    checks = [
        abs(res["rho_median"] - 1.0) < 1e-12,
        abs(res["rho_lo"] - 1.0) < 1e-12,
        abs(res["rho_hi"] - 1.0) < 1e-12,
        abs(res["p_rho_ge_09"] - 1.0) < 1e-12,
        abs(res["p_order_match"] - 1.0) < 1e-12,
        res["n_queries"] == 3,
    ]
    if not all(checks):
        print("SELF-TEST FAIL", json.dumps(res, indent=2, sort_keys=True))
        return 1
    digest = sha256_text(_json_dumps(res))
    print("query_bootstrap self-test: PASS")
    print(f"REPORT-DIGEST sha256={digest}")
    return 0


def _max_drift(rows: list[dict[str, Any]], key: str | None = None) -> float | None:
    vals = [r["abs_drift_pts"] for r in rows if r["abs_drift_pts"] is not None and (key is None or r["shard_key"] == key)]
    return max(vals) if vals else None


def run_analysis(keys: list[str], n_boot: int, seed: int, write_csv: bool, write_report_flag: bool) -> dict[str, Any]:
    specs = corpus_specs()
    corpus_rows: dict[str, list[dict[str, Any]]] = {}
    corpus_Ks: dict[str, dict[str, int]] = {}
    full_cells_all: dict[str, dict[tuple[str, int], dict[str, float]]] = {}
    faithfulness_all: list[dict[str, Any]] = []
    key_errors: dict[str, dict[str, str]] = {}
    csv_artifacts: dict[str, dict[str, Any]] = {}

    for spec in specs:
        rows, Ks, errors = load_scored_rows(spec, keys)
        cells = aggregate_cells(rows, Ks, [k for k in keys if k in Ks])
        frows = faithfulness_rows(spec.name, cells, keys, errors)
        corpus_rows[spec.name] = rows
        corpus_Ks[spec.name] = Ks
        full_cells_all[spec.name] = cells
        faithfulness_all.extend(frows)
        key_errors[spec.name] = errors
        if write_csv:
            csv_path, csv_sha, n_rows = write_query_csv(spec.name, rows)
            csv_artifacts[spec.name] = {"path": str(csv_path.relative_to(REPO_ROOT)), "sha256": csv_sha, "rows": n_rows}

    included_keys = list(keys)
    semantic_exclusion_reason = ""
    if "semantic" in keys:
        semantic_rows = [r for r in faithfulness_all if r["shard_key"] == "semantic"]
        semantic_ok = semantic_rows and all(r["pass"] for r in semantic_rows)
        if not semantic_ok:
            included_keys = [k for k in included_keys if k != "semantic"]
            failing = [r for r in semantic_rows if not r["pass"]]
            if failing:
                bits = []
                for r in failing[:6]:
                    if r["abs_drift_pts"] is None:
                        bits.append(f"{r['corpus']}/semantic/topk{r['route_topk']}: {r['reason']}")
                    else:
                        bits.append(f"{r['corpus']}/semantic/topk{r['route_topk']}: drift={r['abs_drift_pts']:.6f} pts")
                semantic_exclusion_reason = "; ".join(bits)
            else:
                semantic_exclusion_reason = "semantic rows were not reproduced"

    non_semantic_fail = [
        r for r in faithfulness_all if r["shard_key"] in {"directory", "lexical"} and not r["pass"]
    ]
    if non_semantic_fail:
        raise SystemExit("Non-semantic faithfulness failed; STOP: " + _json_dumps(non_semantic_fail[:6]))

    # Restrict the analysis grid after the faithfulness gate, if needed.
    full_cells = {
        corpus: {c: m for c, m in cells.items() if c[0] in included_keys}
        for corpus, cells in full_cells_all.items()
    }
    boot: dict[str, dict[str, Any]] = {}
    point_cells: dict[str, dict[str, Any]] = {}
    for corpus in ["react", "django", "kubernetes"]:
        rows = [r for r in corpus_rows[corpus] if r["shard_key"] in included_keys]
        boot[corpus] = bootstrap_corpus(rows, corpus_Ks[corpus], included_keys, n_boot, seed)
        pred, meas = cell_tax_vectors(full_cells[corpus], included_keys)
        point_cells[corpus] = {
            "point_spearman": stats.spearman(pred, meas),
            "predicted_key_order": key_order(full_cells[corpus], included_keys, "predicted_tax"),
            "measured_key_order": key_order(full_cells[corpus], included_keys, "measured_tax"),
        }

    loco = leave_one_corpus_out(full_cells, included_keys)
    hs_a1_count = sum(1 for v in boot.values() if v["rho_median"] >= 0.80)
    hs_a2_count = sum(1 for v in boot.values() if v["p_order_match"] >= 0.80)
    hypotheses = {
        "HS-A1": {
            "threshold": "median per-corpus bootstrap Spearman >= 0.80 on >= 2 of 3 corpora",
            "count": hs_a1_count,
            "pass": hs_a1_count >= 2,
        },
        "HS-A2": {
            "threshold": "P(key-ordering matches measured) >= 0.80 on >= 2 of 3 corpora",
            "count": hs_a2_count,
            "pass": hs_a2_count >= 2,
        },
    }

    payload = {
        "config": {
            "B": n_boot,
            "seed": seed,
            "alpha": stats.ALPHA,
            "faithfulness_tolerance_pts": FAITHFULNESS_TOL_PTS,
            "attempted_keys": keys,
            "included_keys": included_keys,
            "topk_grid": list(TOPK_GRID),
            "semantic_exclusion_reason": semantic_exclusion_reason,
        },
        "csv_artifacts": csv_artifacts,
        "faithfulness": faithfulness_all,
        "point_cells": point_cells,
        "bootstrap": boot,
        "leave_one_corpus_out": loco,
        "hypotheses": hypotheses,
    }
    digest = sha256_text(_json_dumps(payload))
    payload["report_digest_sha256"] = digest
    if write_report_flag:
        write_report(payload)
    print(f"REPORT-DIGEST sha256={digest}")
    return payload


def _order_str(order: list[str]) -> str:
    return " < ".join(order)


def _passfail(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def write_report(payload: dict[str, Any]) -> None:
    if RESULTS_MD.exists():
        text = RESULTS_MD.read_text()
        marker = "## Result"
        idx = text.find(marker)
        header = text[:idx].rstrip() if idx >= 0 else text.rstrip()
    else:
        raise SystemExit(f"Missing pre-registration memo at {RESULTS_MD}")

    cfg = payload["config"]
    lines: list[str] = [header, "", "## Result (mechanical)", ""]
    lines.append(
        f"Analysis run uses B={cfg['B']} query-block bootstrap resamples, seed={cfg['seed']}, "
        f"faithfulness tolerance ≤ {cfg['faithfulness_tolerance_pts']} measured-tax points."
    )
    lines.append("")
    if "semantic" in cfg["included_keys"]:
        lines.append("Semantic status: **included**; centroid routes reproduced the frozen measured-tax cells within tolerance.")
    else:
        lines.append(f"Semantic status: **excluded**; {cfg['semantic_exclusion_reason']}.")
    lines.append("")

    lines.append("### Frozen per-query route artifacts")
    lines.append("")
    lines.append("| corpus | CSV | rows | sha256 |")
    lines.append("| --- | --- | ---: | --- |")
    for corpus in ["react", "django", "kubernetes"]:
        art = payload["csv_artifacts"].get(corpus, {})
        lines.append(f"| {corpus} | `{art.get('path','')}` | {art.get('rows','')} | `{art.get('sha256','')}` |")
    lines.append("")

    lines.append("### Faithfulness check: reproduced aggregate vs frozen cells")
    lines.append("")
    lines.append(f"Cell PASS iff absolute measured-tax drift ≤ {cfg['faithfulness_tolerance_pts']} points.")
    lines.append("")
    lines.append("| corpus | key | topk | frozen measured tax | reproduced measured tax | abs drift pts | PASS/FAIL |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | --- |")
    for r in payload["faithfulness"]:
        rep = "NA" if r["reproduced_measured_tax"] is None else f"{r['reproduced_measured_tax']:.6f}"
        drift = "NA" if r["abs_drift_pts"] is None else f"{r['abs_drift_pts']:.6f}"
        lines.append(
            f"| {r['corpus']} | {r['shard_key']} | {r['route_topk']} | "
            f"{r['frozen_measured_tax']:.6f} | {rep} | {drift} | {_passfail(bool(r['pass']))} |"
        )
    lines.append("")
    max_drift = _max_drift(payload["faithfulness"])
    lines.append(f"Maximum reproduced measured-tax drift over attempted cells: {max_drift:.6f} points.")
    lines.append("")

    lines.append("### Per-corpus query-block bootstrap")
    lines.append("")
    lines.append("| corpus | n queries | median ρ | 95% lo | 95% hi | P(ρ≥0.9) | P(order match) | point ρ | point key order pred | point key order measured |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |")
    for corpus in ["react", "django", "kubernetes"]:
        b = payload["bootstrap"][corpus]
        p = payload["point_cells"][corpus]
        lines.append(
            f"| {corpus} | {b['n_queries']} | {b['rho_median']:.6f} | {b['rho_lo']:.6f} | "
            f"{b['rho_hi']:.6f} | {b['p_rho_ge_09']:.6f} | {b['p_order_match']:.6f} | "
            f"{p['point_spearman']:.6f} | {_order_str(p['predicted_key_order'])} | {_order_str(p['measured_key_order'])} |"
        )
    lines.append("")

    lines.append("### Leave-one-corpus-out key-order transfer")
    lines.append("")
    lines.append("Training-side predicted key order is computed from the remaining two corpora's predicted tax, averaged over route_topk and corpus, then compared with the held-out corpus measured key order.")
    lines.append("")
    lines.append("| held-out corpus | training corpora | predicted order from remaining | held-out measured order | match |")
    lines.append("| --- | --- | --- | --- | --- |")
    for r in payload["leave_one_corpus_out"]:
        lines.append(
            f"| {r['held_out']} | {', '.join(r['training_corpora'])} | "
            f"{_order_str(r['predicted_order_from_remaining'])} | {_order_str(r['held_out_measured_order'])} | {r['match']} |"
        )
    lines.append("")

    lines.append("### Mechanical hypothesis outcomes")
    lines.append("")
    lines.append("| hypothesis | threshold | measured | outcome |")
    lines.append("| --- | --- | --- | --- |")
    for h in ["HS-A1", "HS-A2"]:
        rec = payload["hypotheses"][h]
        lines.append(f"| {h} | {rec['threshold']} | {rec['count']}/3 corpora | {_passfail(bool(rec['pass']))} |")
    lines.append("")

    lines.append("### Reproduce")
    lines.append("")
    lines.append("```bash")
    lines.append("python3 kb_bench/stats.py --self-test")
    lines.append("python3 kb_bench/bench.py --self-test")
    lines.append("python3 kb_bench/query_bootstrap.py --self-test")
    lines.append("~/.venvs/finetune/bin/python kb_bench/query_bootstrap.py")
    lines.append("git diff --exit-code -- kb_bench/predictor.py kb_bench/stats.py")
    lines.append("```")
    lines.append("")
    lines.append(f"REPORT-DIGEST sha256={payload['report_digest_sha256']}")
    lines.append("")

    lines.append("### Honest threats / limits")
    lines.append("")
    lines.append("- k=3 corpora is few; one corpus can materially change the count-based HS-A1/HS-A2 outcomes.")
    lines.append("- The cells within a corpus share the same queries and nested route_topk values; query-block resampling preserves this dependence by resampling the whole query block, but it does not create new independent corpora.")
    lines.append("- Semantic inclusion depends on reproducing the centroid-router path with the requested torch/transformers environment and cached bge embeddings; no fallback semantic router is used.")
    lines.append("- Route_topk remains a proxy for a tighter read budget, not a literal byte-budget intervention.")
    lines.append("- The leave-one-corpus-out key-order transfer is descriptive and low-n; it is not one of HS-A1/HS-A2's gates.")
    lines.append("")
    lines.append("This memo stops at frozen artifacts, mechanical PASS/FAIL, and threats; it does not pronounce a final research verdict.")
    lines.append("")
    RESULTS_MD.write_text("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="run known-answer self-test and exit")
    ap.add_argument("--bootstrap", type=int, default=DEFAULT_BOOT, help="query-block bootstrap resamples")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="bootstrap RNG seed")
    ap.add_argument("--keys", default=",".join(DEFAULT_KEYS), help="comma-separated shard keys to attempt")
    ap.add_argument("--no-write-csv", action="store_true", help="do not write data/query-routes-*.csv")
    ap.add_argument("--no-write-report", action="store_true", help="do not update results/RESULTS-query-bootstrap.md")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    keys = [k.strip() for k in args.keys.split(",") if k.strip()]
    if not keys:
        raise SystemExit("--keys must contain at least one key")
    if args.bootstrap < 2000:
        raise SystemExit("pre-registration requires --bootstrap >= 2000")
    run_analysis(keys, args.bootstrap, args.seed, not args.no_write_csv, not args.no_write_report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

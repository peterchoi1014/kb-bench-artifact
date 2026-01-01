#!/usr/bin/env python3
"""Render the missing paper figures for the read-budget-aware retrieval benchmark.

All three figures are built from **FROZEN** result artifacts only — committed CSVs in
`data/` and the per-cell tables already published in the `results/RESULTS-*.md` memos.
**No new experiments, no models, no network.** Deterministic: re-running on the same
machine produces byte-identical PNGs (Agg backend, version metadata stripped on save).

Figures (written to `assets/`):

  1. agent-capability-bracket.png   (§5.10) — end-to-end agent success@budget at R=10,
     grouped by router/agent {Oracle, BM25-router, Llama-3.1-8B, gpt-4.1} across the three
     manifest conditions {monolithic, sharded:directory, sharded:semantic}, one panel per
     corpus (react / django). Source: the frozen agent-trace CSVs (see SOURCES below).

  2. ordinal-predictor-3corpus.png  (§5.9) — predicted vs measured routing tax over the 27
     cells (3 shard keys x 3 route_topk x 3 corpora), colored by corpus, with the y=x line
     and an annotation box of per-corpus + pooled Spearman. Cells come from the predictor
     memo tables (statistics.csv only carries the Spearman *summary*, not the 27 cells); the
     Spearman annotation is read back from data/statistics.csv.

  3. routing-tax-by-key.png         (§5.x) — retrieval-side routing tax (pts) by shard key
     {directory, semantic, lexical} on react, computed directly from content-read-cost.csv
     as (mean Recall@10_full - mean Recall@10_routed) * 100.

Benchmark-only dependency (matplotlib); not imported by the stdlib core. Run with the
kb-bench venv:  ~/.venvs/kb-bench/bin/python kb_bench/plot_figures.py
Self-check (no plotting, validates the embedded numbers against the frozen sources):
                ~/.venvs/kb-bench/bin/python kb_bench/plot_figures.py --self-test

This module is additive: it does not import or modify any existing benchmark module.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ASSETS = HERE / "assets"

# Strip version-dependent metadata so re-runs are byte-identical (PNG carries no timestamp).
_PNG_META = {"Software": None}

# --------------------------------------------------------------------------------------
# Figure 1 — agent-trace capability bracket (§5.10)
# --------------------------------------------------------------------------------------
# success@budget is read straight from the frozen agent-trace CSVs at the R=10 budget row.
# Model identity per the RESULTS memos:
#   Oracle / BM25-router : results/RESULTS-agent-trace-harness.md  -> data/agent-trace-baseline-descriptive*.csv
#   Llama-3.1-8B (react) : results/RESULTS-agent-trace-llm-v2.md   -> data/agent-trace-llm-v2.csv
#       (v2 is the descriptive-NL-manifest 8B run; v3 is the SAME harness with the model
#        swapped to gpt-4.1, so v2 is the apples-to-apples 8B comparator.)
#   gpt-4.1 (react)      : results/RESULTS-agent-trace-llm-v3-internal-endpoint.md  -> data/agent-trace-llm-v3.csv
#   gpt-4.1 (django)     : results/RESULTS-agent-trace-llm-v4-django.md -> data/agent-trace-llm-v4.csv
# Llama-3.1-8B was never run on django (no such frozen CSV) -> rendered as "n/a".
R_BUDGET = 10
CONDITIONS = ["monolithic", "sharded:directory", "sharded:semantic"]

# (display label, csv filename, policy column value) ; None entry => not-run (n/a)
ROUTERS_REACT = [
    ("Oracle", "agent-trace-baseline-descriptive.csv", "oracle"),
    ("BM25-router", "agent-trace-baseline-descriptive.csv", "bm25-router"),
    ("Llama-3.1-8B", "agent-trace-llm-v2.csv", "llm"),
    ("gpt-4.1", "agent-trace-llm-v3.csv", "llm"),
]
ROUTERS_DJANGO = [
    ("Oracle", "agent-trace-baseline-descriptive-django.csv", "oracle"),
    ("BM25-router", "agent-trace-baseline-descriptive-django.csv", "bm25-router"),
    ("Llama-3.1-8B", None, None),  # not run on django
    ("gpt-4.1", "agent-trace-llm-v4.csv", "llm"),
]
ROUTER_COLORS = {
    "Oracle": "#34495e",        # dark slate — the upper bound
    "BM25-router": "#e67e22",   # orange — lexical baseline
    "Llama-3.1-8B": "#bdc3c7",  # light grey — "can't commit"
    "gpt-4.1": "#27ae60",       # green — the frontier agent that realizes the architecture
}


def _read_success(csv_name: str, policy: str, budget: int = R_BUDGET) -> dict[str, float]:
    """Return {condition -> success_at_budget} for one (csv, policy) at the given budget."""
    out: dict[str, float] = {}
    with (DATA / csv_name).open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["policy"] == policy and int(r["budget"]) == budget and r["mode"] in CONDITIONS:
                out[r["mode"]] = float(r["success_at_budget"])
    return out


def _bracket_panel(ax, routers, title: str) -> None:
    n = len(routers)
    width = 0.8 / n
    x = list(range(len(CONDITIONS)))
    for i, (label, csv_name, policy) in enumerate(routers):
        offset = (i - (n - 1) / 2) * width
        vals = _read_success(csv_name, policy) if csv_name else {}
        heights, positions = [], []
        for j, cond in enumerate(CONDITIONS):
            xpos = j + offset
            positions.append(xpos)
            if cond in vals:
                v = vals[cond]
                heights.append(v)
                ax.text(xpos, v + 0.015, f"{v:.2f}", ha="center", va="bottom",
                        fontsize=7, rotation=0)
            else:  # not-run -> no bar, explicit n/a marker
                heights.append(0.0)
                ax.text(xpos, 0.02, "n/a", ha="center", va="bottom", fontsize=7,
                        color="#7f8c8d", rotation=90)
        ax.bar(positions, heights, width=width * 0.92, color=ROUTER_COLORS[label],
               label=label, edgecolor="white", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(["monolithic", "sharded:\ndirectory", "sharded:\nsemantic"])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("success@budget  (R=10)")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.25)


def fig_agent_bracket(out: Path = ASSETS / "agent-capability-bracket.png") -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    _bracket_panel(ax1, ROUTERS_REACT, "(A) react  (n=28)")
    _bracket_panel(ax2, ROUTERS_DJANGO, "(B) django  (n=24)")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.005), fontsize=9)
    fig.suptitle(
        "Agent-trace capability bracket (\u00a75.10): a frontier agent realizes the read-budget "
        "architecture;\nthe local 8B can't commit (0 success everywhere)",
        fontsize=11, y=0.99,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.90))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, metadata=_PNG_META)
    plt.close(fig)
    print(f"wrote {out}  ({out.stat().st_size} bytes)")
    return out


# --------------------------------------------------------------------------------------
# Figure 2 — ordinal routing-tax predictor, 27 cells across 3 corpora (§5.9)
# --------------------------------------------------------------------------------------
# The 27 (corpus, key, route_topk) -> (predicted_tax, measured_tax) cells are transcribed
# verbatim from the frozen predictor memo tables (statistics.csv only stores the Spearman
# *summary*, not the per-cell taxes):
#   react      : results/RESULTS-spread-binding.md                (9-cell table)
#   django     : results/RESULTS-second-repo-generalization.md    (9-cell table)
#   kubernetes : results/RESULTS-third-corpus-generalization.md   (9-cell table)
# Each entry: (key, topk, predicted_tax_pts, measured_tax_pts). These 1-decimal memo values
# match kb_bench/stats.py PREDICTOR_CELLS (the full-precision authoritative copy) to 1 dp; in
# full precision react lexical@topk1 (31.713) > directory@topk1 (31.655) — the lone rounding-
# degenerate tie (both shown 31.7) — which is why the published react Spearman is 0.9500.
PREDICTOR_CELLS: dict[str, list[tuple[str, int, float, float]]] = {
    "react": [
        ("directory", 1, 31.7, 30.6), ("directory", 2, 30.7, 27.8), ("directory", 3, 26.8, 22.2),
        ("semantic", 1, 23.5, 16.7), ("semantic", 2, 18.3, 9.4), ("semantic", 3, 15.9, 5.2),
        ("lexical", 1, 31.7, 26.0), ("lexical", 2, 28.7, 24.7), ("lexical", 3, 26.3, 19.8),
    ],
    "django": [
        ("directory", 1, 30.6, 18.1), ("directory", 2, 25.9, 19.4), ("directory", 3, 20.4, 12.5),
        ("semantic", 1, 34.7, 29.2), ("semantic", 2, 30.6, 25.0), ("semantic", 3, 25.0, 13.9),
        ("lexical", 1, 29.2, 17.4), ("lexical", 2, 21.8, 12.5), ("lexical", 3, 13.9, 5.6),
    ],
    "kubernetes": [
        ("directory", 1, 11.9, 2.1), ("directory", 2, 9.4, 0.0), ("directory", 3, 7.6, 1.4),
        ("semantic", 1, 15.6, 11.8), ("semantic", 2, 14.2, 2.1), ("semantic", 3, 12.2, -1.4),
        ("lexical", 1, 15.6, 8.3), ("lexical", 2, 15.6, 8.3), ("lexical", 3, 15.6, 8.3),
    ],
}
CORPUS_STYLE = {
    "react": ("#2980b9", "o"),       # blue circle
    "django": ("#27ae60", "s"),      # green square
    "kubernetes": ("#8e44ad", "^"),  # purple triangle
}


def _spearman(xs: list[float], ys: list[float]) -> float:
    """Spearman rho with average-rank tie handling (stdlib only)."""
    def ranks(vals: list[float]) -> list[float]:
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        rk = [0.0] * len(vals)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0  # 1-based average rank for the tie group
            for k in range(i, j + 1):
                rk[order[k]] = avg
            i = j + 1
        return rk

    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx = sum(rx) / n
    my = sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    return cov / (vx * vy) ** 0.5


def _load_spearman_summary() -> dict[str, tuple[float, float, float]]:
    """Read the §5.9 ordinal-predictor Spearman summary rows from data/statistics.csv.

    Returns {group -> (point, ci_lo, ci_hi)}.
    """
    out: dict[str, tuple[float, float, float]] = {}
    with (DATA / "statistics.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["target"].startswith("ordinal predictor"):
                out[r["group"]] = (float(r["point"]), float(r["ci_lo"]), float(r["ci_hi"]))
    return out


def fig_ordinal_predictor(out: Path = ASSETS / "ordinal-predictor-3corpus.png") -> Path:
    summary = _load_spearman_summary()
    fig, ax = plt.subplots(figsize=(7.6, 7.0))

    all_vals: list[float] = []
    for corpus, cells in PREDICTOR_CELLS.items():
        color, marker = CORPUS_STYLE[corpus]
        px = [c[2] for c in cells]
        py = [c[3] for c in cells]
        all_vals.extend(px + py)
        ax.scatter(px, py, c=color, marker=marker, s=70, edgecolors="white",
                   linewidths=0.6, alpha=0.95, label=f"{corpus}  (n=9)", zorder=3)

    lo, hi = min(all_vals) - 3.0, max(all_vals) + 3.0
    ax.plot([lo, hi], [lo, hi], "--", color="#7f8c8d", linewidth=1.2, zorder=1,
            label="y = x (perfect)")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("predicted routing tax  (pts)")
    ax.set_ylabel("measured routing tax  (pts)")
    ax.set_title(
        "Ordinal routing-tax predictor (\u00a75.9):\npredicted vs measured over 27 cells "
        "(3 keys \u00d7 3 route_topk \u00d7 3 corpora)",
        fontsize=11,
    )
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", frameon=False, fontsize=9)

    def g(name: str) -> float:
        return summary[name][0]

    pooled_pt, pooled_lo, pooled_hi = summary["pooled-27 (react+django+k8s)"]
    box = (
        "Spearman(pred, meas):\n"
        f"  react        {g('react'):.2f}\n"
        f"  django       {g('django'):.2f}\n"
        f"  kubernetes   {g('kubernetes'):.2f}\n"
        f"  pooled-27    {pooled_pt:.2f}  [{pooled_lo:.2f}, {pooled_hi:.2f}]"
    )
    ax.text(0.03, 0.97, box, transform=ax.transAxes, va="top", ha="left",
            fontsize=9, family="monospace",
            bbox=dict(boxstyle="round,pad=0.5", fc="#fdf6e3", ec="#b7950b", alpha=0.95))

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, metadata=_PNG_META)
    plt.close(fig)
    print(f"wrote {out}  ({out.stat().st_size} bytes)")
    return out


# --------------------------------------------------------------------------------------
# Figure 3 — retrieval-side routing tax by shard key, react (§5.x)
# --------------------------------------------------------------------------------------
# Computed directly from the frozen per-query CSV: for each shard key,
#   tax_pts = (mean Recall@10_full - mean Recall@10_routed) * 100.
# This reproduces RESULTS-content-sharding.md exactly (directory 28.6 / semantic 10.7 /
# lexical 28.6; the semantic-BM25-router ablation 21.4 is shown as context).
TAX_KEYS = ["directory", "semantic", "lexical"]  # the three shard keys (semantic = centroid router)
TAX_KEY_COLORS = {
    "directory": "#c0392b",  # red — carries the full tax
    "semantic": "#27ae60",   # green — a semantic key recovers most of it
    "lexical": "#e67e22",    # orange — a cheap lexical proxy does not help
}


def _routing_tax_by_strategy(csv_name: str = "content-read-cost.csv") -> dict[str, float]:
    """{strategy -> routing tax pts} from per-query (recall_at_k, recall_routed)."""
    agg: dict[str, list[tuple[float, float]]] = {}
    with (DATA / csv_name).open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            agg.setdefault(r["strategy"], []).append(
                (float(r["recall_at_k"]), float(r["recall_routed"]))
            )
    out: dict[str, float] = {}
    for strat, pairs in agg.items():
        n = len(pairs)
        full = sum(a for a, _ in pairs) / n
        routed = sum(b for _, b in pairs) / n
        out[strat] = (full - routed) * 100.0
    return out


def fig_routing_tax_by_key(out: Path = ASSETS / "routing-tax-by-key.png") -> Path:
    tax = _routing_tax_by_strategy()
    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    xs = list(range(len(TAX_KEYS)))
    vals = [tax[k] for k in TAX_KEYS]
    colors = [TAX_KEY_COLORS[k] for k in TAX_KEYS]
    ax.bar(xs, vals, width=0.6, color=colors, edgecolor="white", linewidth=0.6)
    for xpos, v in zip(xs, vals):
        ax.text(xpos, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=10)

    # context line: the semantic centroid router vs a BM25-over-shard router on the same key.
    ablation = tax.get("semantic (BM25 router)")
    if ablation is not None:
        ax.axhline(ablation, color="#27ae60", linestyle=":", linewidth=1.2, alpha=0.8)
        ax.text(len(TAX_KEYS) - 0.5, ablation + 0.3,
                f"semantic key, BM25 router (ablation): {ablation:.1f}",
                ha="right", va="bottom", fontsize=8, color="#1e8449")

    ax.set_xticks(xs)
    ax.set_xticklabels(["directory", "semantic\n(centroid)", "lexical"])
    ax.set_ylabel("routing tax  (pts)   Recall@10: full \u2212 routed")
    ax.set_ylim(0, max(vals) * 1.28)
    ax.set_title(
        "Retrieval-side routing tax by shard key \u2014 react (\u00a75.x)\n"
        "a semantic key recovers most of the directory tax (28.6\u219210.7); lexical does not",
        fontsize=11,
    )
    ax.grid(True, axis="y", alpha=0.25)
    ax.text(0.5, -0.30,
            "Contrast \u00a75.10 (agent bracket): on the agent side the frontier agent prefers the "
            "*directory* key, not semantic.",
            transform=ax.transAxes, ha="center", va="top", fontsize=8, color="#555555")

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, metadata=_PNG_META)
    plt.close(fig)
    print(f"wrote {out}  ({out.stat().st_size} bytes)")
    return out


# --------------------------------------------------------------------------------------
# Self-test — validate embedded numbers against the frozen sources (no plotting)
# --------------------------------------------------------------------------------------
def self_test() -> int:
    failures: list[str] = []

    def check(name: str, got, want, tol: float = 0.0):
        ok = (abs(got - want) <= tol) if tol else (got == want)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: got={got} want={want}"
              + (f" (tol {tol})" if tol else ""))
        if not ok:
            failures.append(name)

    print("Figure 1 — agent bracket spot checks (from frozen CSVs, R=10):")
    react_gpt = _read_success("agent-trace-llm-v3.csv", "llm")
    check("react gpt-4.1 sharded:directory", react_gpt["sharded:directory"], 0.7857, 1e-4)
    check("react gpt-4.1 monolithic", react_gpt["monolithic"], 0.0357, 1e-4)
    react_8b = _read_success("agent-trace-llm-v2.csv", "llm")
    check("react 8B all-zero (max)", max(react_8b.values()), 0.0, 1e-9)
    dj_bm25 = _read_success("agent-trace-baseline-descriptive-django.csv", "bm25-router")
    check("django BM25 sharded:semantic", dj_bm25["sharded:semantic"], 0.5, 1e-9)
    dj_gpt = _read_success("agent-trace-llm-v4.csv", "llm")
    check("django gpt-4.1 sharded:semantic", dj_gpt["sharded:semantic"], 0.1667, 1e-4)

    print("Figure 2 — recompute Spearman from the 27 embedded cells vs data/statistics.csv:")
    summary = _load_spearman_summary()
    # django & kubernetes reproduce the published Spearman essentially exactly from the
    # 1-decimal memo tables (no rank-degenerate ties).
    for corpus in ("django", "kubernetes"):
        cells = PREDICTOR_CELLS[corpus]
        rho = _spearman([c[2] for c in cells], [c[3] for c in cells])
        check(f"Spearman {corpus}", rho, summary[corpus][0], 5e-3)
    # react has ONE rounding-degenerate tie: directory@topk1 and lexical@topk1 both round to
    # predTax=31.7 in the published table. Averaging ranks over that tie gives 0.9707; the memo
    # computed Spearman on full-precision taxes where lexical@topk1 is marginally above
    # directory@topk1, which reproduces the published 0.9500 EXACTLY. The figure annotation
    # itself reads 0.95 from statistics.csv, so this only sanity-checks the transcribed cells.
    rc = PREDICTOR_CELLS["react"]
    rho_react_tied = _spearman([c[2] for c in rc], [c[3] for c in rc])
    check("Spearman react (avg-rank tie, rounding band)", rho_react_tied, summary["react"][0], 3e-2)
    px = [c[2] for c in rc]
    px[0], px[6] = 31.69, 31.71  # break the degenerate 31.7 tie as the memo's full precision did
    rho_react_resolved = _spearman(px, [c[3] for c in rc])
    check("Spearman react (degenerate tie resolved)", rho_react_resolved, summary["react"][0], 1e-9)
    pooled = [c for cells in PREDICTOR_CELLS.values() for c in cells]
    rho_pool = _spearman([c[2] for c in pooled], [c[3] for c in pooled])
    check("Spearman pooled-27", rho_pool, summary["pooled-27 (react+django+k8s)"][0], 5e-3)
    check("predictor cell count", len(pooled), 27)

    print("Figure 3 — routing tax by key recomputed from content-read-cost.csv:")
    tax = _routing_tax_by_strategy()
    check("directory tax", round(tax["directory"], 1), 28.6, 1e-9)
    check("semantic tax", round(tax["semantic"], 1), 10.7, 1e-9)
    check("lexical tax", round(tax["lexical"], 1), 28.6, 1e-9)

    print("PASS" if not failures else f"FAIL ({len(failures)}): {failures}")
    return 0 if not failures else 1


def main(argv: list[str]) -> int:
    if "--self-test" in argv:
        return self_test()
    fig_agent_bracket()
    fig_ordinal_predictor()
    fig_routing_tax_by_key()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

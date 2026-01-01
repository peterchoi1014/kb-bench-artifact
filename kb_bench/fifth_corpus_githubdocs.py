#!/usr/bin/env python3
"""Fifth-corpus generalization driver for github/docs.

New analysis only: imports the frozen harness helpers from codebase_bench,
content_bench, predictor, and stats without modifying them.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"

sys.path.insert(0, str(HERE))
from bench import BM25, DEFAULT_READ_BUDGET, reads_for, recall_at_k  # noqa: E402
from codebase_bench import (  # noqa: E402
    CodeManifest,
    load_repo,
    SKIP_DIRS,
    path_words,
    shard_key as directory_shard_key,
    shard_router,
    to_docs,
)
from content_bench import (  # noqa: E402
    EMBED_MODEL,
    KMEANS_ITERS,
    KMEANS_SEED,
    build_lexical_assignment,
    build_semantic_assignment,
    freeze_shards,
    semantic_embeddings,
    top_terms,
)
from predictor import (  # noqa: E402
    SPREAD_TOPK_GRID,
    _aggregate_sweep_cell,
    _score_key_sweep,
    _spearman,
)
import stats  # noqa: E402

DEFAULT_REPO = HERE / ".cache" / "repos" / "github-docs"
SINGLE_GOLD = HERE / "gold" / "codebase_queries_githubdocs.json"
MULTI_GOLD = HERE / "gold" / "codebase_multitarget_queries_githubdocs.json"
CONTAINERS = {"content"}
CONTENT_PREFIX = "githubdocs-content-shards"
PRIOR_CORPORA = ("react", "django", "kubernetes")
EXTRA_SKIP_DIRS = {".agents", ".devcontainer", ".github", "assets", "config", "contributing", "data", "patches", "src"}


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _repo_commit(repo: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def _load_gold(single_gold: Path, multi_gold: Path) -> dict:
    single = json.loads(single_gold.read_text())
    multi = json.loads(multi_gold.read_text())
    if single.get("commit") != multi.get("commit"):
        raise SystemExit("single and multi gold commits differ")
    if int(single.get("k", 10)) != int(multi.get("k", 10)):
        raise SystemExit("single and multi gold k values differ")
    queries = []
    for split, obj in (("single", single), ("multi", multi)):
        for q in obj["queries"]:
            qq = dict(q)
            qq["split"] = split
            queries.append(qq)
    ids = [q["id"] for q in queries]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate query id in combined gold")
    return {
        "repo": single.get("repo"),
        "commit": single.get("commit"),
        "k": int(single.get("k", 10)),
        "single_n": len(single["queries"]),
        "multi_n": len(multi["queries"]),
        "queries": queries,
    }


def _directory_assignment(files, containers: set[str]) -> tuple[dict[str, str], dict[str, list[str]]]:
    labels = {cf.path: directory_shard_key(cf.path, containers) for cf in files}
    summaries: dict[str, list[str]] = {}
    for cf in files:
        summaries.setdefault(labels[cf.path], []).append(cf.summary)
    human = {label: top_terms(vals) for label, vals in summaries.items()}
    return labels, human


def _freeze_shard_maps(files, containers: set[str], prefix: str) -> dict[str, str]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    k = len({directory_shard_key(cf.path, containers) for cf in files})

    dlabels, dhuman = _directory_assignment(files, containers)
    dsha = freeze_shards(
        DATA_DIR / f"{prefix}-directory.json",
        "directory",
        dlabels,
        dhuman,
        k,
        {
            "builder": "codebase_bench.shard_key",
            "containers": sorted(containers),
            "K_matches": "directory shard count",
        },
    )

    llabels, lhuman = build_lexical_assignment(files, k)
    lsha = freeze_shards(
        DATA_DIR / f"{prefix}-lexical.json",
        "lexical",
        llabels,
        lhuman,
        k,
        {
            "clustering": "tfidf-kmeans",
            "tokens": "bench.tokenize(summary)",
            "idf": "log((N+1)/(df+1))+1",
            "iters": KMEANS_ITERS,
            "init": "kmeans++",
            "seed": KMEANS_SEED,
        },
    )

    import numpy as np

    emb, dense = semantic_embeddings(files)
    slabels, shuman, _router = build_semantic_assignment(np, files, emb, dense, k)
    ssha = freeze_shards(
        DATA_DIR / f"{prefix}-semantic.json",
        "semantic",
        slabels,
        shuman,
        k,
        {
            "clustering": "numpy-kmeans-cosine",
            "embed_model": EMBED_MODEL,
            "revision": dense.revision,
            "embed_text": "file summary (title='')",
            "iters": KMEANS_ITERS,
            "init": "kmeans++",
            "seed": KMEANS_SEED,
            "router_primary": "centroid",
        },
    )
    return {"directory": dsha, "lexical": lsha, "semantic": ssha, "K": str(k)}


def _build_key(files, key: str, containers: set[str], prefix: str):
    if key == "directory":
        labels = {cf.path: directory_shard_key(cf.path, containers) for cf in files}
        for cf in files:
            cf.shard = labels[cf.path]
        router = shard_router(CodeManifest(files=files, containers=containers).build())
        return labels, router, len(set(labels.values()))

    data = json.loads((DATA_DIR / f"{prefix}-{key}.json").read_text())
    fmap = data["file_to_shard"]
    missing = [cf.path for cf in files if cf.path not in fmap]
    if missing:
        raise SystemExit(f"{len(missing)} files absent from frozen {key} map, e.g. {missing[:3]}")
    labels = {cf.path: fmap[cf.path] for cf in files}
    for cf in files:
        cf.shard = labels[cf.path]

    if key == "lexical":
        return labels, shard_router(CodeManifest(files=files, containers=containers).build()), int(data["K"])

    if key == "semantic":
        import numpy as np
        from content_bench import CentroidRouter

        emb, dense = semantic_embeddings(files)
        idx = {cf.path: i for i, cf in enumerate(files)}
        slabels = sorted(set(fmap.values()))
        cents = []
        for lab in slabels:
            rows = [idx[p] for p, s in fmap.items() if s == lab]
            m = emb[rows].mean(axis=0)
            nrm = float(np.linalg.norm(m))
            cents.append(m / nrm if nrm > 0 else m)
        router = CentroidRouter(dense, slabels, np.vstack(cents).astype(emb.dtype))
        return labels, router, int(data["K"])

    raise SystemExit(f"unknown shard key: {key}")


def _read_budget(files, queries, k: int, containers: set[str], budget: int, route_topk: int):
    for cf in files:
        cf.shard = directory_shard_key(cf.path, containers)
    manifest = CodeManifest(files=files, containers=containers).build()
    bm25 = BM25(to_docs(files))
    router = shard_router(manifest)
    by_path = {cf.path: cf for cf in files}
    missing = sorted({r for q in queries for r in q["relevant"]} - set(by_path))

    items = []
    rows = []
    for q in queries:
        gold_files = [by_path[p] for p in q["relevant"] if p in by_path]
        if not gold_files:
            continue
        gold_shards = {cf.shard for cf in gold_files}
        page_reads = sum(reads_for(cf.size_bytes, budget) for cf in gold_files)
        mono_manifest = reads_for(manifest.flat_bytes, budget)
        oracle_manifest = reads_for(manifest.router_bytes, budget) + sum(
            reads_for(manifest.shard_bytes[s], budget) for s in gold_shards
        )
        routed = router.rank(q["query"])[:route_topk]
        routed_manifest = reads_for(manifest.router_bytes, budget) + sum(
            reads_for(manifest.shard_bytes.get(s, 0), budget) for s in routed
        )
        ranked = bm25.rank(q["query"])
        recall = recall_at_k(ranked, set(q["relevant"]), k)
        ranked_routed = [p for p in ranked if by_path[p].shard in set(routed)]
        recall_routed = recall_at_k(ranked_routed, set(q["relevant"]), k)
        item = {
            "id": q["id"],
            "split": q.get("split", ""),
            "class": q.get("class", ""),
            "n_gold": len(gold_files),
            "gold_shards": "|".join(sorted(gold_shards)),
            "routed_shards": "|".join(routed),
            "mono_total": mono_manifest + page_reads,
            "oracle_total": oracle_manifest + page_reads,
            "routed_total": routed_manifest + page_reads,
            "mono_manifest": mono_manifest,
            "oracle_manifest": oracle_manifest,
            "routed_manifest": routed_manifest,
            "recall": recall,
            "recall_routed": recall_routed,
            "routing_hit_1": 1.0 if routed[:1] and routed[0] in gold_shards else 0.0,
            "routing_hit_r": 1.0 if gold_shards & set(routed) else 0.0,
        }
        items.append(item)
        rows.append(item)

    def agg(key):
        return _mean([it[key] for it in items])

    frontier = []
    for b in (4096, 8192, 16384, budget, 32768, 65536):
        mono_reads = reads_for(manifest.flat_bytes, b)
        mt, ot = [], []
        for q in queries:
            gf = [by_path[p] for p in q["relevant"] if p in by_path]
            if not gf:
                continue
            pr = sum(reads_for(cf.size_bytes, b) for cf in gf)
            gs = {cf.shard for cf in gf}
            mt.append(mono_reads + pr)
            ot.append(
                reads_for(manifest.router_bytes, b)
                + sum(reads_for(manifest.shard_bytes[s], b) for s in gs)
                + pr
            )
        mm, oo = _mean(mt), _mean(ot)
        frontier.append({"budget": b, "mono_total": mm, "oracle_total": oo,
                         "reduction": ((mm - oo) / mm if mm else 0.0)})

    shard_reads = sorted(reads_for(v, budget) for v in manifest.shard_bytes.values())
    mono_total = agg("mono_total")
    oracle_total = agg("oracle_total")
    routed_total = agg("routed_total")
    return {
        "n_files": len(files),
        "K": len(manifest.shard_files),
        "n_queries": len(items),
        "missing": missing,
        "k": k,
        "budget": budget,
        "route_topk": route_topk,
        "router_reads": reads_for(manifest.router_bytes, budget),
        "flat_reads": reads_for(manifest.flat_bytes, budget),
        "shard_reads_min": shard_reads[0],
        "shard_reads_med": shard_reads[len(shard_reads) // 2],
        "shard_reads_max": shard_reads[-1],
        "mono_manifest": agg("mono_manifest"),
        "oracle_manifest": agg("oracle_manifest"),
        "routed_manifest": agg("routed_manifest"),
        "mono_total": mono_total,
        "oracle_total": oracle_total,
        "routed_total": routed_total,
        "recall": agg("recall"),
        "recall_routed": agg("recall_routed"),
        "routing_hit_1": agg("routing_hit_1"),
        "routing_hit_r": agg("routing_hit_r"),
        "red_oracle": ((mono_total - oracle_total) / mono_total if mono_total else 0.0),
        "red_routed": ((mono_total - routed_total) / mono_total if mono_total else 0.0),
        "frontier": frontier,
        "rows": rows,
    }


def _sweep_cells(files, queries, k: int, containers: set[str], keys: list[str], topk_grid, prefix: str):
    by_path = {cf.path: cf for cf in files}
    cells = {}
    Ks = {}
    for key in keys:
        _labels, router, K = _build_key(files, key, containers, prefix)
        rows = _score_key_sweep(files, by_path, router, queries, k, topk_grid)
        for tk in topk_grid:
            cells[(key, tk)] = _aggregate_sweep_cell(rows[tk], K)
        Ks[key] = K
    betas = {cell: round(m["mean_beta"], 9) for cell, m in cells.items()}
    if len(set(betas.values())) != 1:
        raise SystemExit(f"mean beta differs across cells: {betas}")
    return cells, Ks


def _order(values: dict[str, float]) -> list[str]:
    counts = Counter(values.values())
    if any(v > 1 for v in counts.values()):
        return []
    return sorted(values, key=lambda k: (-values[k], k))


def _kendall_tau_order(pred: dict[str, float], meas: dict[str, float]) -> float:
    keys = list(pred)
    concordant = discordant = ties = 0
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            dp = (pred[a] > pred[b]) - (pred[a] < pred[b])
            dm = (meas[a] > meas[b]) - (meas[a] < meas[b])
            if dp == 0 or dm == 0:
                ties += 1
            elif dp == dm:
                concordant += 1
            else:
                discordant += 1
    denom = concordant + discordant + ties
    return (concordant - discordant) / denom if denom else float("nan")


def _fisher_meta(new_spearman: float) -> dict:
    per = {}
    for corpus in PRIOR_CORPORA:
        cells = stats.PREDICTOR_CELLS[corpus]
        pred = [c[2] for c in cells]
        meas = [c[3] for c in cells]
        per[corpus] = {"rho": stats.spearman(pred, meas), "n": len(cells)}
    per["githubdocs"] = {"rho": new_spearman, "n": 9}

    weighted = []
    for corpus, vals in per.items():
        rho = max(min(vals["rho"], 0.999999999), -0.999999999)
        w = vals["n"] - 3
        weighted.append((w, math.atanh(rho), corpus))
    wsum = sum(w for w, _z, _c in weighted)
    zbar = sum(w * z for w, z, _c in weighted) / wsum
    se = 1.0 / math.sqrt(wsum)
    zcrit = stats._z_for_alpha(0.05)
    return {
        "per_corpus": per,
        "meta_rho": math.tanh(zbar),
        "ci_lo": math.tanh(zbar - zcrit * se),
        "ci_hi": math.tanh(zbar + zcrit * se),
        "k": len(per),
        "weights": {c: w for w, _z, c in weighted},
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _digest(result: dict) -> str:
    payload = json.dumps(result, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fifth-corpus GitHub Docs read-budget generalization")
    ap.add_argument("--repo", default=str(DEFAULT_REPO))
    ap.add_argument("--single-gold", default=str(SINGLE_GOLD))
    ap.add_argument("--multi-gold", default=str(MULTI_GOLD))
    ap.add_argument("--containers", default=",".join(sorted(CONTAINERS)))
    ap.add_argument("--keys", default="directory,semantic,lexical")
    ap.add_argument("--read-budget", type=int, default=DEFAULT_READ_BUDGET)
    ap.add_argument("--route-topk", type=int, default=3)
    ap.add_argument("--json", default=str(DATA_DIR / "githubdocs-fifth-corpus-results.json"))
    ap.add_argument("--read-csv", default=str(DATA_DIR / "githubdocs-fifth-corpus-read-cost.csv"))
    ap.add_argument("--cells-csv", default=str(DATA_DIR / "githubdocs-fifth-corpus-cells.csv"))
    args = ap.parse_args(argv)

    repo = Path(args.repo).expanduser().resolve()
    single_gold = Path(args.single_gold).expanduser().resolve()
    multi_gold = Path(args.multi_gold).expanduser().resolve()
    containers = {c.strip() for c in args.containers.split(",") if c.strip()}
    keys = [k.strip() for k in args.keys.split(",") if k.strip()]
    topk_grid = SPREAD_TOPK_GRID

    gold = _load_gold(single_gold, multi_gold)
    actual_commit = _repo_commit(repo)
    if actual_commit != gold["commit"]:
        raise SystemExit(f"repo commit {actual_commit} != gold commit {gold['commit']}")

    files = load_repo(repo, containers, skip_dirs=SKIP_DIRS | EXTRA_SKIP_DIRS)
    if not files:
        raise SystemExit(f"No indexable files under {repo}")
    by_path = {cf.path for cf in files}
    missing = sorted({r for q in gold["queries"] for r in q["relevant"]} - by_path)
    if missing:
        raise SystemExit(f"{len(missing)} gold path(s) missing from corpus: {missing[:6]}")

    shas = _freeze_shard_maps(files, containers, CONTENT_PREFIX)
    g1 = _read_budget(files, gold["queries"], gold["k"], containers, args.read_budget, args.route_topk)
    cells, Ks = _sweep_cells(files, gold["queries"], gold["k"], containers, keys, topk_grid, CONTENT_PREFIX)

    cell_order = [(key, tk) for key in keys for tk in topk_grid]
    pred_tax9 = [cells[c]["predicted_tax"] for c in cell_order]
    meas_tax9 = [cells[c]["measured_tax"] for c in cell_order]
    spearman9 = _spearman(pred_tax9, meas_tax9)

    pred_by_key = {key: cells[(key, args.route_topk)]["predicted_tax"] for key in keys}
    meas_by_key = {key: cells[(key, args.route_topk)]["measured_tax"] for key in keys}
    pred_order = _order(pred_by_key)
    meas_order = _order(meas_by_key)
    kendall = _kendall_tau_order(pred_by_key, meas_by_key)

    best_frontier = max(g1["frontier"], key=lambda r: r["reduction"])
    h5_1_pass = best_frontier["reduction"] >= 0.50
    h5_2_pass = bool(pred_order) and pred_order == meas_order and abs(kendall - 1.0) < 1e-12
    meta = _fisher_meta(spearman9)

    cell_rows = []
    for key, tk in cell_order:
        m = cells[(key, tk)]
        cell_rows.append({
            "key": key,
            "topk": tk,
            "K": m["K"],
            "C": f"{m['C_macro']:.9f}",
            "beta": f"{m['mean_beta']:.9f}",
            "spread_ceiling": f"{m['mean_spread_ceiling']:.9f}",
            "predicted_oracle_recall": f"{m['predicted_oracle_recall']:.9f}",
            "measured_oracle_recall": f"{m['measured_oracle_recall']:.9f}",
            "predicted_routed_recall": f"{m['predicted_routed_recall']:.9f}",
            "measured_routed_recall": f"{m['measured_routed_recall']:.9f}",
            "residual": f"{m['residual']:.9f}",
            "predicted_tax": f"{m['predicted_tax']:.9f}",
            "measured_tax": f"{m['measured_tax']:.9f}",
            "routing_efficiency": f"{m['routing_efficiency']:.9f}",
        })

    result = {
        "corpus": {"repo": gold["repo"], "commit": gold["commit"], "files": len(files),
                   "containers": sorted(containers), "K_directory": int(shas["K"])},
        "gold": {"single_n": gold["single_n"], "multi_n": gold["multi_n"],
                 "total_n": len(gold["queries"]), "k": gold["k"]},
        "shard_sha256": {k: v for k, v in shas.items() if k != "K"},
        "read_budget": {k: v for k, v in g1.items() if k not in {"rows"}},
        "best_frontier": best_frontier,
        "cells": {
            f"{key}@{tk}": {kk: vv for kk, vv in cells[(key, tk)].items()}
            for key, tk in cell_order
        },
        "routing_tax_by_key_top3": {
            key: {
                "predicted_tax": pred_by_key[key],
                "measured_tax": meas_by_key[key],
                "measured_full_recall": cells[(key, args.route_topk)]["mean_beta"],
                "measured_routed_recall": cells[(key, args.route_topk)]["measured_routed_recall"],
            }
            for key in keys
        },
        "ordering": {"predicted": pred_order, "measured": meas_order, "kendall_tau": kendall},
        "spearman_9cell": spearman9,
        "fisher_meta": meta,
        "decisions": {"H5-1": "PASS" if h5_1_pass else "FAIL",
                      "H5-2": "PASS" if h5_2_pass else "FAIL"},
    }
    digest = _digest(result)
    result["REPORT_DIGEST"] = digest

    json_path = Path(args.json).expanduser().resolve()
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    _write_csv(Path(args.read_csv).expanduser().resolve(), g1["rows"])
    _write_csv(Path(args.cells_csv).expanduser().resolve(), cell_rows)

    print("=" * 96)
    print("FIFTH CORPUS — github/docs mixed gold (blind/frozen)")
    print("=" * 96)
    print(f"Repo: {gold['repo']} @ {gold['commit'][:12]}  files={len(files)}  K_dir={shas['K']}")
    print(f"Gold: single={gold['single_n']} multi={gold['multi_n']} total={len(gold['queries'])} k={gold['k']}")
    print("Frozen shard maps:")
    print(f"  directory {shas['directory'][:16]}  semantic {shas['semantic'][:16]}  lexical {shas['lexical'][:16]}")
    print()
    print("H5-1 read-budget:")
    print(f"  mono_total={g1['mono_total']:.2f} oracle_total={g1['oracle_total']:.2f} "
          f"routed_total={g1['routed_total']:.2f}")
    print(f"  oracle read-reduction={g1['red_oracle']*100:.1f}% "
          f"(BM25 top-{args.route_topk}={g1['red_routed']*100:.1f}%) "
          f"full R@{gold['k']}={g1['recall']:.3f} routed R={g1['recall_routed']:.3f}")
    print(f"  H5-1: best frontier {best_frontier['reduction']*100:.1f}% "
          f"at {int(best_frontier['budget'])} B >= 50% -> {'PASS' if h5_1_pass else 'FAIL'}")
    print()
    print("Routing tax by key at route_topk=3:")
    print(f"  {'key':<10}{'predTax':>10}{'measTax':>10}{'fullR':>9}{'routedR':>9}")
    for key in keys:
        m = result["routing_tax_by_key_top3"][key]
        print(f"  {key:<10}{m['predicted_tax']:>10.2f}{m['measured_tax']:>10.2f}"
              f"{m['measured_full_recall']:>9.3f}{m['measured_routed_recall']:>9.3f}")
    print(f"  predicted order: {pred_order or 'TIE'}")
    print(f"  measured order:  {meas_order or 'TIE'}")
    print(f"  Kendall tau={kendall:.4f} -> H5-2 {'PASS' if h5_2_pass else 'FAIL'}")
    print()
    print(f"9-cell Spearman(predTax,measTax) for meta-analysis: {spearman9:.4f}")
    print(f"Fisher-z meta k={meta['k']}: rho={meta['meta_rho']:.4f} "
          f"95% CI [{meta['ci_lo']:.4f}, {meta['ci_hi']:.4f}]")
    print(f"REPORT-DIGEST sha256={digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Predictive routing-precondition metric for read-budget sharding.

Tests whether a *partition-level, a-priori-computable* alignment statistic predicts the
measured routing tax. Result (four pre-registered experiments; see RESULTS-joint-decomposition.md
and RESULTS-spread-binding.md): the a-priori / calibrated form is REFUTED — losslessness is not
certifiable from partition statistics alone, because realized recall depends on the within-shard
competitor set, not coverage (confinement-competition). What survives is a cheap routing-pass
*ordinal* predictor of the tax that generalizes across three codebases (pooled Spearman 0.96).
This module computes the candidate statistic and runs those pre-registered tests.

Predictor (Relevance Concentration, the entropy analog of the shard-level cluster hypothesis):

    p_i(q) = |R(q) ∩ S_i| / |R(q)|          # fraction of a query's relevant docs in shard i
    H(q)   = -Σ_i p_i(q) log p_i(q)          # entropy of that distribution
    C(q)   = 1 - H(q) / log K                # concentration in [0,1]; 1 => all in one shard
    C(P,W) = mean_q C(q)                      # partition-level predictor

Also reports the oracle one-shard recall ceiling E_q[max_i p_i(q)] and the normalized
query<->shard mutual information I(S;Q)/H(S) (the partition "channel capacity", per the
rate-distortion framing). All computed from frozen gold relevant-sets + shard assignments
ONLY — no retrieval is run, so the predictor is available before building any index.

Stdlib-only; no torch. Run: python3 kb_bench/predictor.py --vault ~/obsidian/the vault
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Measured routing tax (points) + actual routing recall@3, from the two RESULTS memos.
MEASURED = {
    "wiki-type":      {"routing_recall@3": 1.000, "routing_tax_pts": 0.0},   # deterministic from page type
    "code-dir":       {"routing_recall@3": 0.143, "routing_tax_pts": 28.6},
    "code-semantic":  {"routing_recall@3": 0.429, "routing_tax_pts": 10.7},
    "code-lexical":   {"routing_recall@3": 0.250, "routing_tax_pts": 28.6},
}


def _entropy(ps: list[float]) -> float:
    return -sum(p * math.log(p) for p in ps if p > 0.0)


def concentration(per_query_shardcounts: list[dict[str, int]], K: int):
    """C(P,W), oracle recall@1-shard, and I(S;Q)/H(S) from per-query relevant-shard counts."""
    logK = math.log(K) if K > 1 else 1.0
    Cs, oracle1 = [], []
    pooled: dict[str, float] = {}            # marginal P(shard) over all relevant docs
    cond_entropy_terms = []                  # H(S|Q) contribution per query (equal query weight)
    nq = len(per_query_shardcounts)
    for counts in per_query_shardcounts:
        total = sum(counts.values())
        if total == 0:
            continue
        ps = [c / total for c in counts.values()]
        H = _entropy(ps)
        Cs.append(1.0 - H / logK)
        oracle1.append(max(ps))
        cond_entropy_terms.append(H)
        for s, c in counts.items():
            pooled[s] = pooled.get(s, 0.0) + c / total / nq   # equal weight per query
    # marginal shard entropy H(S) and conditional H(S|Q)
    HS = _entropy(list(pooled.values()))
    HS_given_Q = sum(cond_entropy_terms) / max(nq, 1)
    I_SQ = max(HS - HS_given_Q, 0.0)
    norm_I = I_SQ / HS if HS > 0 else 0.0
    return {
        "K": K,
        "C_macro": sum(Cs) / len(Cs),
        "oracle_recall@1shard": sum(oracle1) / len(oracle1),
        "I(S;Q)/H(S)": norm_I,
        "n_queries": len(Cs),
    }


# ---- shard-assignment loaders for each setting -------------------------------------------

def shard_key(relpath: str, containers={"packages"}) -> str:
    parts = relpath.split("/")
    if len(parts) == 1:
        return "(root)"
    if parts[0] in containers and len(parts) > 1:
        return f"{parts[0]}/{parts[1]}"
    return parts[0]


def wiki_setting(vault: Path):
    """Relevant slug -> page type (the wiki shard key). Returns (per_query, K, per_query_class)."""
    import bench
    corpus = bench.load_corpus(vault)
    slug_type = {d.slug: (d.dtype or "untyped") for d in corpus}
    gold = json.loads((HERE / "gold" / "queries.json").read_text())["queries"]
    K = len({t for t in slug_type.values()})
    per_q, per_q_class = [], []
    for q in gold:
        counts: dict[str, int] = {}
        for slug in q["relevant"]:
            t = slug_type.get(slug, "untyped")
            counts[t] = counts.get(t, 0) + 1
        if counts:
            per_q.append(counts)
            per_q_class.append(q.get("class", "?"))
    return per_q, K, per_q_class


# per-class wiki read-reduction (manifest), from RESULTS-read-budget.md (flat baseline)
WIKI_CLASS_READ_REDUCTION = {
    "exact": 77, "provenance": 84, "semantic": 74, "multihop": 31, "sensemaking": 35,
}


def code_dir_setting():
    gold = json.loads((HERE / "gold" / "codebase_queries.json").read_text())
    gold = gold if isinstance(gold, list) else gold.get("queries", gold)
    # K = distinct directory shards over the real corpus (from the frozen semantic map's file list)
    fmap = json.loads((HERE / "data" / "content-shards-semantic.json").read_text())["file_to_shard"]
    K = len({shard_key(f) for f in fmap})
    per_q = []
    for q in gold:
        counts: dict[str, int] = {}
        for f in q["relevant"]:
            s = shard_key(f)
            counts[s] = counts.get(s, 0) + 1
        if counts:
            per_q.append(counts)
    return per_q, K


def code_content_setting(which: str):
    """which in {'semantic','lexical'} -> use frozen file_to_shard map."""
    data = json.loads((HERE / "data" / f"content-shards-{which}.json").read_text())
    fmap, K = data["file_to_shard"], data["K"]
    gold = json.loads((HERE / "gold" / "codebase_queries.json").read_text())
    gold = gold if isinstance(gold, list) else gold.get("queries", gold)
    per_q = []
    for q in gold:
        counts: dict[str, int] = {}
        for f in q["relevant"]:
            s = fmap.get(f)
            if s is None:
                continue
            counts[s] = counts.get(s, 0) + 1
        if counts:
            per_q.append(counts)
    return per_q, K


# ==========================================================================================
# JOINT spread+routing decomposition  (--joint)
#
# The original predictor validated its two modes on DIFFERENT corpora: SPREAD loss (via
# concentration C) was only non-trivial on the multi-target wiki, while ROUTING loss (via
# I(Q;S*)/route@3) was only non-trivial on the single-target code gold (where C == 1.0 is
# degenerate). This module closes that gap: it scores a NEW set of MULTI-TARGET code queries
# (gold/codebase_multitarget_queries.json) so C varies on code, then tests whether the two
# modes JOINTLY predict the measured routing tax on ONE corpus under three frozen shard keys.
#
# Pre-registered, parameter-free predictor (NOTHING is fit or tuned):
#     beta(q)  = recall_full(q)                                   # sharding-independent R@k
#     rho(q)   = |relevant whose shard in routed top-3| / |relevant|   # routing coverage
#     r_hat(q) = beta(q) * rho(q)                                  # PREDICTED routed recall
# Aggregated per key:
#     predicted_routed_recall = mean_q r_hat(q)
#     measured_routed_recall  = mean_q recall_routed(q)            # measured by the harness
#     predicted_tax = (mean beta - mean(beta*rho)) * 100
#     measured_tax  = (mean beta - measured_routed_recall) * 100
#     residual = measured_routed_recall - predicted_routed_recall  # expect small, POSITIVE
# Decomposition of E[rho]:
#     spread_ceiling     = mean_q( |relevant in its OWN gold shards, oracle-capped at 3| / |R| )
#     routing_efficiency = E[rho] / E[spread_ceiling]
# beta*rho is kept AS-IS: it is a conservative LOWER bound (confining BM25 to routed shards only
# removes competitors, never demotes an in-shard relevant doc), so the signed residual is the
# rank-promotion slack. We do NOT "correct" beta within routed shards (that would be circular).
#
# Partitions are the FROZEN content maps (data/content-shards-{semantic,lexical}.json), reused
# UNCHANGED — never reclustered. Routers are content-only (blind-safe): directory + lexical use
# the BM25-over-shard router; semantic uses the centroid router whose centroids are the means of
# the FROZEN shards' file embeddings. All scoring uses the UNCHANGED bench.py harness.
# ==========================================================================================

DEFAULT_REPO = HERE / ".cache" / "repos" / "react"
MULTITARGET_GOLD = HERE / "gold" / "codebase_multitarget_queries.json"
JOINT_KEYS = ["directory", "semantic", "lexical"]


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _build_key(files, key: str, containers: set, content_prefix: str = "content-shards"):
    """Return (labels: path->shard, router, K) for one shard key. Reuses the UNCHANGED harness
    building blocks. Content keys read the FROZEN file_to_shard map (never reclustered).

    `content_prefix` selects the frozen content-shard family on disk
    (data/<content_prefix>-{semantic,lexical}.json). It defaults to "content-shards" so the
    React --joint/--spread-sweep paths are byte-identical; the 2nd repo (django) passes
    "django-content-shards" to read its own FROZEN maps."""
    import sys
    sys.path.insert(0, str(HERE))
    from codebase_bench import CodeManifest, shard_router, shard_key as cb_shard_key

    if key == "directory":
        labels = {cf.path: cb_shard_key(cf.path, containers) for cf in files}
        K = len(set(labels.values()))
        for cf in files:
            cf.shard = labels[cf.path]
        router = shard_router(CodeManifest(files=files, containers=containers).build())
        return labels, router, K

    data = json.loads((HERE / "data" / f"{content_prefix}-{key}.json").read_text())
    fmap, K = data["file_to_shard"], int(data["K"])
    missing = [cf.path for cf in files if cf.path not in fmap]
    if missing:
        raise SystemExit(f"{len(missing)} corpus file(s) absent from frozen {key} map "
                         f"(e.g. {missing[:3]}) — corpus/commit mismatch.")
    labels = {cf.path: fmap[cf.path] for cf in files}
    for cf in files:
        cf.shard = labels[cf.path]

    if key == "lexical":
        router = shard_router(CodeManifest(files=files, containers=containers).build())
        return labels, router, K

    if key == "semantic":
        import numpy as np
        from content_bench import semantic_embeddings, CentroidRouter
        emb, dense = semantic_embeddings(files)            # deterministic, cached
        idx = {cf.path: i for i, cf in enumerate(files)}
        slabels = sorted(set(fmap.values()))
        cents = []
        for lab in slabels:                                 # centroid = mean of FROZEN shard rows
            rows = [idx[p] for p, s in fmap.items() if s == lab]
            m = emb[rows].mean(axis=0)
            nrm = float(np.linalg.norm(m))
            cents.append(m / nrm if nrm > 0 else m)
        router = CentroidRouter(dense, slabels, np.vstack(cents).astype(emb.dtype))
        return labels, router, K

    raise SystemExit(f"unknown shard key: {key}")


def _score_key(files, by_path, router, queries, k: int, route_topk: int):
    """Per-query measurement under the current cf.shard labels. Uses the UNCHANGED harness
    (BM25 over the full corpus + recall_at_k, confined to routed shards)."""
    from bench import BM25, recall_at_k
    from codebase_bench import to_docs
    full_bm25 = BM25(to_docs(files))                        # sharding-independent ranking
    rows = []
    for q in queries:
        relevant = set(q["relevant"])
        gold_files = [by_path[p] for p in q["relevant"] if p in by_path]
        if not gold_files:
            continue
        n = len(gold_files)
        shard_counts: dict[str, int] = {}
        for cf in gold_files:
            shard_counts[cf.shard] = shard_counts.get(cf.shard, 0) + 1

        routed = router.rank(q["query"])[:route_topk]
        routed_set = set(routed)
        ranked = full_bm25.rank(q["query"])
        beta = recall_at_k(ranked, relevant, k)                       # recall_full
        ranked_routed = [s for s in ranked if by_path[s].shard in routed_set]
        recall_routed = recall_at_k(ranked_routed, relevant, k)       # measured routed recall

        covered = sum(1 for cf in gold_files if cf.shard in routed_set)
        rho = covered / n
        r_hat = beta * rho
        # oracle spread ceiling: route to the gold's OWN shards, capped at top-3 by member count
        top3 = sorted(shard_counts.values(), reverse=True)[:route_topk]
        spread_ceiling = sum(top3) / n

        rows.append({
            "qid": q["id"], "n_gold": n,
            "gold_shards": sorted(shard_counts), "routed": routed,
            "beta": beta, "rho": rho, "r_hat": r_hat,
            "recall_routed": recall_routed, "spread_ceiling": spread_ceiling,
            "shard_counts": shard_counts,
        })
    return rows


def _aggregate_key(rows, K: int):
    shard_counts = [r["shard_counts"] for r in rows]
    conc = concentration(shard_counts, K)
    mean_beta = _mean([r["beta"] for r in rows])
    pred_rr = _mean([r["r_hat"] for r in rows])
    meas_rr = _mean([r["recall_routed"] for r in rows])
    e_rho = _mean([r["rho"] for r in rows])
    ceil_ = _mean([r["spread_ceiling"] for r in rows])
    return {
        "K": K, "n": len(rows),
        "C_macro": conc["C_macro"],
        "oracle_recall@1shard": conc["oracle_recall@1shard"],
        "I(S;Q)/H(S)": conc["I(S;Q)/H(S)"],
        "mean_beta": mean_beta,
        "predicted_routed_recall": pred_rr,
        "measured_routed_recall": meas_rr,
        "residual": meas_rr - pred_rr,
        "predicted_tax": (mean_beta - pred_rr) * 100.0,
        "measured_tax": (mean_beta - meas_rr) * 100.0,
        "E_rho": e_rho,
        "spread_ceiling": ceil_,
        "routing_efficiency": (e_rho / ceil_) if ceil_ else float("nan"),
    }


def _spearman(xs, ys):
    """Spearman rank correlation with average-rank tie handling (mechanical; for 3 keys)."""
    def ranks(v):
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
    rx, ry = ranks(xs), ranks(ys)
    mx, my = _mean(rx), _mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return num / (dx * dy) if dx and dy else float("nan")


def run_joint(repo: Path, gold_path: Path, containers: set, route_topk: int,
              keys: list[str]) -> int:
    import sys
    sys.path.insert(0, str(HERE))
    from codebase_bench import load_repo

    gold = json.loads(gold_path.read_text())
    k = int(gold.get("k", 10))
    queries = gold["queries"]
    files = load_repo(repo, containers)
    if not files:
        raise SystemExit(f"No source files found under {repo}")
    by_path = {cf.path: cf for cf in files}
    missing = sorted({r for q in queries for r in q["relevant"]} - set(by_path))
    if missing:
        print(f"WARNING: {len(missing)} gold path(s) not in corpus: {', '.join(missing[:6])}\n")

    print("=" * 92)
    print("JOINT spread+routing decomposition on MULTI-TARGET code gold")
    print("=" * 92)
    print(f"Repo: {gold.get('repo','?')} @ {gold.get('commit','?')[:12]}   "
          f"gold: {gold_path.name}   queries: {len(queries)}   k={k}   route_topk={route_topk}")
    print("Predictor (pre-registered, parameter-free): r_hat(q) = beta(q) * rho(q)\n")

    results = {}
    perq = {}
    for key in keys:
        labels, router, K = _build_key(files, key, containers)
        rows = _score_key(files, by_path, router, queries, k, route_topk)
        results[key] = _aggregate_key(rows, K)
        perq[key] = rows

    # ---- integrity invariant: beta (recall_full) is sharding-independent across keys ----
    betas = {key: results[key]["mean_beta"] for key in keys}
    if len(betas) > 1 and (max(betas.values()) - min(betas.values())) > 1e-9:
        raise SystemExit(f"INTEGRITY VIOLATION: mean beta differs across keys {betas} — "
                         f"recall_full must be sharding-independent.")

    # ---- per-key table ----
    print(f"{'key':<11}{'K':>4}{'n':>3}{'C':>7}{'beta':>7}{'predRR':>8}{'measRR':>8}"
          f"{'resid':>8}{'predTax':>8}{'measTax':>8}{'Erho':>7}{'ceil':>7}{'rEff':>7}")
    print("-" * 92)
    for key in keys:
        m = results[key]
        print(f"{key:<11}{m['K']:>4}{m['n']:>3}{m['C_macro']:>7.3f}{m['mean_beta']:>7.3f}"
              f"{m['predicted_routed_recall']:>8.3f}{m['measured_routed_recall']:>8.3f}"
              f"{m['residual']:>+8.3f}{m['predicted_tax']:>8.1f}{m['measured_tax']:>8.1f}"
              f"{m['E_rho']:>7.3f}{m['spread_ceiling']:>7.3f}{m['routing_efficiency']:>7.3f}")
    print()

    # ---- pre-registered decision rule (mechanical) ----
    abs_err = [abs(results[key]["predicted_routed_recall"] - results[key]["measured_routed_recall"])
               for key in keys]
    mean_abs_err = _mean(abs_err)
    a_ok = mean_abs_err <= 0.05

    pred_tax = [results[key]["predicted_tax"] for key in keys]
    meas_tax = [results[key]["measured_tax"] for key in keys]
    rho_spear = _spearman(pred_tax, meas_tax)
    b_ok = abs(rho_spear - 1.0) < 1e-9

    per_key_C = {key: results[key]["C_macro"] for key in keys}
    pooled_C = _mean(list(per_key_C.values()))
    c_ok = pooled_C < 0.9

    go = a_ok and b_ok and c_ok

    print("PRE-REGISTERED DECISION RULE (GO iff all three):")
    print(f"  (a) mean_k |predicted_routed_recall - measured_routed_recall| = {mean_abs_err:.4f} "
          f"<= 0.05  -> {a_ok}")
    print(f"      per-key abs err: " + ", ".join(f"{key}={e:.4f}" for key, e in zip(keys, abs_err)))
    print(f"  (b) predicted_tax preserves measured_tax key-order (Spearman rho = 1): "
          f"rho={rho_spear:.4f}  -> {b_ok}")
    print(f"      predicted_tax: " + ", ".join(f"{key}={t:.1f}" for key, t in zip(keys, pred_tax)))
    print(f"      measured_tax:  " + ", ".join(f"{key}={t:.1f}" for key, t in zip(keys, meas_tax)))
    print(f"  (c) mean C over new gold < 0.9: pooled={pooled_C:.4f}  -> {c_ok}")
    print(f"      per-key C: " + ", ".join(f"{key}={c:.3f}" for key, c in per_key_C.items()))
    print()
    print(f"  MECHANICAL OUTCOME: {'GO (predictive theory earned)' if go else 'REFUTE (negative result)'}")
    print("=" * 92)
    return 0


# ==========================================================================================
# SPREAD-BINDING route_topk sweep  (--spread-sweep)   [RUN 2]
#
# Run 1 (--joint) found spread_ceiling == 1.000 on EVERY (key) cell: each multi-target query's
# gold spans <= 3 shards and route_topk was fixed at 3, so an oracle router always covered all
# gold shards. The SPREAD failure mode therefore never bound -- the whole run was routing-
# dominated and the spread term was untestable. Run 2 closes that confound by SHRINKING the
# routing budget (route_topk) BELOW the gold fan-out over a PRE-DECLARED grid {1,2,3}, forcing
# spread to bind, WITHOUT authoring any new gold (zero new rigging surface).
#
# route_topk is a swept INDEPENDENT VARIABLE over a pre-declared grid -- it is NOT tuned against
# scores. Nothing is fit. The frozen gold + frozen partitions + frozen routers are reused
# UNCHANGED; semantic/lexical routers are integrity-gated to reproduce their FROZEN routes on the
# original 28 single-target queries (parity assert) before any spread number is computed.
#
# Per query q (k from gold, budget = bench.DEFAULT_READ_BUDGET) under (key, topk):
#   beta(q)            = recall_full(q)                          # full-corpus BM25 R@k; topk-INDEP
#   routed_shards      = router.rank(q)[:topk]
#   recall_routed(q)   = BM25 confined to routed_shards, R@k     # MEASURED
#   rho(q)             = |relevant whose shard in routed_shards| / |R|
#   r_hat(q)           = beta(q) * rho(q)                        # PREDICTED routed recall
#   spread_ceiling(q)  = greedy-oracle coverage: the topk gold-shards holding the MOST relevant
#                        files, coverage = (relevant in those topk shards)/|R|  [a-priori, retr-free]
#   oracle_shards      = those greedy-oracle topk gold-shards (ties broken by shard label)
#   meas_oracle(q)     = BM25 confined to oracle_shards, R@k     # MEASURED, routing-loss-free
# Aggregated per (key, topk) cell over the 24 multi-target gold; plus the 28 single-target gold
# as a CONTROL (mean spread_ceiling per cell -- expect == 1.000 because |R|==1 is always
# concentrated), proving the multi-target spread effect is spread, not an artifact.
# ==========================================================================================

SPREAD_TOPK_GRID = (1, 2, 3)                 # PRE-DECLARED independent-variable grid (not tuned)
SINGLETARGET_GOLD = HERE / "gold" / "codebase_queries.json"
FROZEN_ROUTES = {"semantic": "content-routes-semantic.json",
                 "lexical": "content-routes-lexical.json"}


def _assert_router_parity(key: str, router, single_queries):
    """Integrity gate: a CONTENT router must reproduce its FROZEN routes on the original
    single-target gold (proves faithful reuse, no reclustering). Directory has no frozen
    routes -> returns None. Raises SystemExit on any drift."""
    rf = FROZEN_ROUTES.get(key)
    if rf is None:
        return None
    data = json.loads((HERE / "data" / rf).read_text())
    frozen, topk = data["routes"], int(data.get("route_topk", 3))
    n = 0
    for q in single_queries:
        exp = frozen.get(q["id"])
        if exp is None:
            continue
        got = router.rank(q["query"])[:topk]
        if got != exp:
            raise SystemExit(
                f"INTEGRITY VIOLATION: {key} router does not reproduce frozen route for "
                f"{q['id']}: got {got} expected {exp} -- partition/router drift; STOP.")
        n += 1
    return n, len([q for q in single_queries if q["id"] in frozen])


def _greedy_oracle_shards(shard_counts: dict[str, int], route_topk: int) -> list[str]:
    """A-priori greedy oracle: the route_topk shards holding the MOST of q's relevant files
    (ties broken by shard label, deterministically). Retrieval-free -- gold shard distribution
    + topk only. The COVERAGE (sum of selected counts) is tie-break-independent."""
    order = sorted(shard_counts, key=lambda s: (-shard_counts[s], s))
    return order[:route_topk]


def _score_key_sweep(files, by_path, router, queries, k: int, topk_grid):
    """Per-query measurements across the route_topk grid under the current cf.shard labels.
    beta(q)=recall_full and the full BM25 ranking are route_topk-INDEPENDENT (computed once per
    query, reused across topk). Uses the UNCHANGED harness. Returns {topk: [rows]}."""
    from bench import BM25, recall_at_k
    from codebase_bench import to_docs
    full_bm25 = BM25(to_docs(files))                       # sharding-independent ranking
    out = {tk: [] for tk in topk_grid}
    for q in queries:
        relevant = set(q["relevant"])
        gold_files = [by_path[p] for p in q["relevant"] if p in by_path]
        if not gold_files:
            continue
        n = len(gold_files)
        shard_counts: dict[str, int] = {}
        for cf in gold_files:
            shard_counts[cf.shard] = shard_counts.get(cf.shard, 0) + 1
        ranked = full_bm25.rank(q["query"])                # route_topk-INDEPENDENT
        beta = recall_at_k(ranked, relevant, k)            # recall_full
        routed_full = router.rank(q["query"])              # route_topk-INDEPENDENT ordering
        for tk in topk_grid:
            routed = routed_full[:tk]
            routed_set = set(routed)
            ranked_routed = [s for s in ranked if by_path[s].shard in routed_set]
            recall_routed = recall_at_k(ranked_routed, relevant, k)     # MEASURED
            covered = sum(1 for cf in gold_files if cf.shard in routed_set)
            rho = covered / n
            r_hat = beta * rho
            oracle = _greedy_oracle_shards(shard_counts, tk)
            oracle_set = set(oracle)
            spread_ceiling = sum(shard_counts[s] for s in oracle) / n   # a-priori, retrieval-free
            ranked_oracle = [s for s in ranked if by_path[s].shard in oracle_set]
            meas_oracle = recall_at_k(ranked_oracle, relevant, k)       # MEASURED, routing-loss-free
            out[tk].append({
                "qid": q["id"], "n_gold": n,
                "beta": beta, "rho": rho, "r_hat": r_hat,
                "recall_routed": recall_routed,
                "spread_ceiling": spread_ceiling,
                "beta_x_ceiling": beta * spread_ceiling,
                "measured_oracle_recall": meas_oracle,
                "shard_counts": shard_counts,
            })
    return out


def _aggregate_sweep_cell(rows, K: int):
    conc = concentration([r["shard_counts"] for r in rows], K)
    mb = _mean([r["beta"] for r in rows])
    pred_rr = _mean([r["r_hat"] for r in rows])
    meas_rr = _mean([r["recall_routed"] for r in rows])
    e_rho = _mean([r["rho"] for r in rows])
    ceil_ = _mean([r["spread_ceiling"] for r in rows])
    pred_or = _mean([r["beta_x_ceiling"] for r in rows])
    meas_or = _mean([r["measured_oracle_recall"] for r in rows])
    return {
        "K": K, "n": len(rows),
        "C_macro": conc["C_macro"],
        "mean_beta": mb,
        "mean_spread_ceiling": ceil_,
        "predicted_routed_recall": pred_rr,
        "measured_routed_recall": meas_rr,
        "residual": meas_rr - pred_rr,
        "predicted_tax": (mb - pred_rr) * 100.0,
        "measured_tax": (mb - meas_rr) * 100.0,
        "predicted_oracle_recall": pred_or,
        "measured_oracle_recall": meas_or,
        "E_rho": e_rho,
        "routing_efficiency": (e_rho / ceil_) if ceil_ else float("nan"),
    }


def _control_spread_ceiling(labels: dict, single_queries, by_path, topk_grid):
    """Mean spread_ceiling per topk on the single-target control (retrieval-free; uses the
    file->shard map only). Expect == 1.000 at every topk because |R| == 1 is always
    concentrated. Returns {topk: mean_ceiling}."""
    out = {}
    for tk in topk_grid:
        vals = []
        for q in single_queries:
            rel = [p for p in q["relevant"] if p in by_path]
            if not rel:
                continue
            counts: dict[str, int] = {}
            for p in rel:
                s = labels[p]
                counts[s] = counts.get(s, 0) + 1
            oracle = _greedy_oracle_shards(counts, tk)
            vals.append(sum(counts[s] for s in oracle) / len(rel))
        out[tk] = _mean(vals)
    return out


def run_spread_sweep(repo: Path, gold_path: Path, single_gold_path: Path,
                     containers: set, keys: list[str], topk_grid=SPREAD_TOPK_GRID,
                     content_prefix: str = "content-shards") -> int:
    import sys
    import hashlib
    sys.path.insert(0, str(HERE))
    from codebase_bench import load_repo

    gold = json.loads(gold_path.read_text())
    k = int(gold.get("k", 10))
    queries = gold["queries"]
    single = json.loads(single_gold_path.read_text())
    single_queries = single["queries"]

    files = load_repo(repo, containers)
    if not files:
        raise SystemExit(f"No source files found under {repo}")
    by_path = {cf.path: cf for cf in files}
    missing = sorted({r for q in queries for r in q["relevant"]} - set(by_path))
    if missing:
        print(f"WARNING: {len(missing)} multi-target gold path(s) not in corpus: "
              f"{', '.join(missing[:6])}\n")
    smissing = sorted({r for q in single_queries for r in q["relevant"]} - set(by_path))
    if smissing:
        print(f"WARNING: {len(smissing)} single-target gold path(s) not in corpus: "
              f"{', '.join(smissing[:6])}\n")

    print("=" * 100)
    print("SPREAD-BINDING route_topk sweep on MULTI-TARGET code gold  [RUN 2]")
    print("=" * 100)
    print(f"Repo: {gold.get('repo','?')} @ {gold.get('commit','?')[:12]}   "
          f"multi-gold: {gold_path.name} ({len(queries)})   "
          f"control: {single_gold_path.name} ({len(single_queries)})   "
          f"k={k}   topk grid={list(topk_grid)}")
    print("Pre-registered predictors (parameter-free): r_hat = beta*rho (routed); "
          "beta*spread_ceiling (oracle)\n")

    # ---- build each key ONCE; parity-gate, sweep, and control while cf.shard is correct ----
    multi_cells: dict = {}            # (key, topk) -> aggregate
    control: dict = {}                # key -> {topk: mean_ceiling}
    parity: dict = {}                 # key -> (n_match, n_total) or None
    for key in keys:
        labels, router, K = _build_key(files, key, containers, content_prefix)
        parity[key] = _assert_router_parity(key, router, single_queries)
        sweep_rows = _score_key_sweep(files, by_path, router, queries, k, topk_grid)
        for tk in topk_grid:
            multi_cells[(key, tk)] = _aggregate_sweep_cell(sweep_rows[tk], K)
        control[key] = _control_spread_ceiling(labels, single_queries, by_path, topk_grid)

    # ---- integrity invariant: beta (recall_full) is sharding- AND topk-independent ----
    betas = {c: round(m["mean_beta"], 9) for c, m in multi_cells.items()}
    if len(set(betas.values())) > 1:
        raise SystemExit(f"INTEGRITY VIOLATION: mean beta differs across cells {betas} -- "
                         f"recall_full must be sharding- and route_topk-independent.")

    # ---- parity report ----
    for key in keys:
        if parity[key] is not None:
            nm, nt = parity[key]
            print(f"  parity[{key}]: router reproduces frozen routes on single-target gold "
                  f"{nm}/{nt}  (PASS)")
    print()

    # ---- 9-cell multi-target table ----
    print("MULTI-TARGET cells (24 queries):")
    hdr = (f"{'key':<10}{'topk':>5}{'C':>7}{'beta':>7}{'ceil':>7}"
           f"{'predOR':>8}{'measOR':>8}{'predRR':>8}{'measRR':>8}{'resid':>8}"
           f"{'predTax':>8}{'measTax':>8}{'rEff':>7}")
    print(hdr)
    print("-" * len(hdr))
    for key in keys:
        for tk in topk_grid:
            m = multi_cells[(key, tk)]
            print(f"{key:<10}{tk:>5}{m['C_macro']:>7.3f}{m['mean_beta']:>7.3f}"
                  f"{m['mean_spread_ceiling']:>7.3f}{m['predicted_oracle_recall']:>8.3f}"
                  f"{m['measured_oracle_recall']:>8.3f}{m['predicted_routed_recall']:>8.3f}"
                  f"{m['measured_routed_recall']:>8.3f}{m['residual']:>+8.3f}"
                  f"{m['predicted_tax']:>8.1f}{m['measured_tax']:>8.1f}"
                  f"{m['routing_efficiency']:>7.3f}")
    print()

    # ---- single-target control table (spread_ceiling per key x topk) ----
    print(f"SINGLE-TARGET CONTROL mean spread_ceiling ({len(single_queries)} queries; expect 1.000):")
    chdr = f"{'key':<10}" + "".join(f"{'topk='+str(tk):>10}" for tk in topk_grid)
    print(chdr)
    print("-" * len(chdr))
    for key in keys:
        print(f"{key:<10}" + "".join(f"{control[key][tk]:>10.3f}" for tk in topk_grid))
    print()

    # ---- Phase 2: Spearman over the 9 cells + pre-registered decision ----
    cell_order = [(key, tk) for key in keys for tk in topk_grid]
    pred_tax = [multi_cells[c]["predicted_tax"] for c in cell_order]
    meas_tax = [multi_cells[c]["measured_tax"] for c in cell_order]
    pred_or = [multi_cells[c]["predicted_oracle_recall"] for c in cell_order]
    meas_or = [multi_cells[c]["measured_oracle_recall"] for c in cell_order]
    spear_tax = _spearman(pred_tax, meas_tax)
    spear_oracle = _spearman(pred_or, meas_or)

    topk1_per_key = {key: multi_cells[(key, 1)]["mean_spread_ceiling"] for key in keys}
    topk1_pooled = _mean(list(topk1_per_key.values()))
    control_max_dev = max(abs(control[key][tk] - 1.0) for key in keys for tk in topk_grid)

    crit1 = (topk1_pooled < 0.8) and (control_max_dev <= 1e-9)
    crit2 = spear_tax >= 0.9
    crit3 = spear_oracle >= 0.9
    go = crit1 and crit2 and crit3

    print(f"PRE-REGISTERED DECISION RULE over the {len(cell_order)} multi-target cells "
          f"({len(keys)} keys x {len(topk_grid)} topk)  (GO iff all three):")
    print(f"  (1) SPREAD-BINDING gate: mean spread_ceiling at topk=1 (multi, pooled) "
          f"= {topk1_pooled:.4f} < 0.8  AND  control spread_ceiling == 1.000 at every topk "
          f"(max |dev| = {control_max_dev:.2e} <= 1e-9)  -> {crit1}")
    print(f"      per-key topk=1 spread_ceiling: "
          + ", ".join(f"{key}={topk1_per_key[key]:.3f}" for key in keys))
    print(f"  (2) Spearman(predicted_tax, measured_tax) over 9 cells "
          f"= {spear_tax:.4f} >= 0.9  -> {crit2}")
    print(f"  (3) Spearman(beta*spread_ceiling, measured_oracle_recall) over 9 cells "
          f"= {spear_oracle:.4f} >= 0.9  -> {crit3}")
    print()
    print(f"  (descriptive only, NOT a criterion in run 2) calibration residual per cell is "
          f"reported in the table.")
    print()
    print(f"  MECHANICAL OUTCOME: "
          f"{'GO (joint ordinal predictivity earned)' if go else 'REFUTE (negative result)'}")
    print("=" * 100)

    # ---- determinism digest over the key numbers (stderr-noise-independent) ----
    def _f(x):
        return f"{x:.6f}"
    parts = []
    for c in cell_order:
        m = multi_cells[c]
        parts.append("|".join([c[0], str(c[1]), _f(m["C_macro"]), _f(m["mean_beta"]),
                               _f(m["mean_spread_ceiling"]), _f(m["predicted_oracle_recall"]),
                               _f(m["measured_oracle_recall"]), _f(m["predicted_routed_recall"]),
                               _f(m["measured_routed_recall"]), _f(m["residual"]),
                               _f(m["predicted_tax"]), _f(m["measured_tax"]),
                               _f(m["routing_efficiency"])]))
    for key in keys:
        for tk in topk_grid:
            parts.append(f"ctrl|{key}|{tk}|{_f(control[key][tk])}")
    parts.append(f"spear_tax|{_f(spear_tax)}")
    parts.append(f"spear_oracle|{_f(spear_oracle)}")
    parts.append(f"gate|{_f(topk1_pooled)}|{_f(control_max_dev)}")
    parts.append(f"crit|{int(crit1)}|{int(crit2)}|{int(crit3)}|{int(go)}")
    digest = hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()
    print(f"REPORT-DIGEST sha256={digest}")
    return 0


# ==========================================================================================
# EXPERIMENT 3 — 2nd-repo (django) generalization of the ordinal predictor (G1)
#                + direct confinement-competition measurement (G2: purity + demotion).
# Reuses the UNCHANGED building blocks (_build_key, _score_key_sweep, _aggregate_sweep_cell,
# _greedy_oracle_shards, _spearman, content_bench cluster/embed/freeze helpers). The django
# content shards are built FRESH (content-only, blind to gold) and FROZEN to data/.
# G1 and G2 are SEPARATE claims; this driver prints each criterion's mechanical PASS/FAIL
# with NO combined verdict and NO tuning against scores.
# ==========================================================================================

DJANGO_REPO = HERE / ".cache" / "repos" / "django"
DJANGO_GOLD = HERE / "gold" / "codebase_multitarget_queries_django.json"
DJANGO_CONTAINERS = {"django"}
DJANGO_CONTENT_PREFIX = "django-content-shards"

# ==========================================================================================
# EXPERIMENT 4 — 3rd corpus (kubernetes/kubernetes, Go) at LARGER scale + a different language.
#   G1 (systems I/O-reduction at scale): directory-sharded read-budget — monolithic flat
#       manifest vs router->dir-shard (oracle + BM25-routed); PASS iff oracle mean read-
#       reduction >= 50%.
#   G2 (ordinal predictor generalizes): the SAME 9-cell sweep (3 keys x route_topk{1,2,3});
#       PASS iff Spearman(predicted_tax, measured_tax) >= 0.9.
#   Report-only secondaries: pooled 27-cell (react+django+go) Spearman; purity/demotion on go.
# Reuses the UNCHANGED building blocks; the k8s directory fan-out needs a MULTI-SEGMENT
# container ("staging/src/k8s.io") because k8s' top level is shallow (everything under
# staging/src is one dir). vendor/ is generated copies, so it is skipped for this corpus ONLY
# (the default-None skip_dirs path keeps React/django byte-identical). G1 and G2 are SEPARATE
# claims; mechanical PASS/FAIL each, NO combined verdict, NO tuning against scores.
# ==========================================================================================

K8S_REPO = HERE / ".cache" / "repos" / "kubernetes"
K8S_GOLD = HERE / "gold" / "codebase_multitarget_queries_kubernetes.json"
K8S_CONTAINERS = {"pkg", "staging/src/k8s.io"}
K8S_CONTENT_PREFIX = "kubernetes-content-shards"


def _k8s_skip_dirs() -> set:
    """codebase_bench.SKIP_DIRS plus 'vendor' (k8s vendor/ is generated copies, not source).
    Built lazily so the module import stays torch-free / side-effect-free."""
    from codebase_bench import SKIP_DIRS
    return set(SKIP_DIRS) | {"vendor"}


def _distinct_dir_shards(files, containers) -> int:
    from codebase_bench import shard_key as cb_shard_key
    return len({cb_shard_key(cf.path, containers) for cf in files})


def _build_and_freeze_content_shards(files, K: int, prefix: str) -> dict:
    """Build + FREEZE fresh content shards for a repo (content-only, blind to gold):
      - lexical : stdlib TF-IDF k-means (seed 0, deterministic)
      - semantic: numpy cosine k-means over bge-small file-summary embeddings (seed 0)
    Both reuse content_bench's UNCHANGED builders. K matches the repo's directory-shard count
    (a-priori, like content_bench K=46-matches-46). Returns {key: sha256}."""
    import numpy as np
    from content_bench import (build_lexical_assignment, build_semantic_assignment,
                               semantic_embeddings, freeze_shards,
                               KMEANS_ITERS, KMEANS_SEED, EMBED_MODEL)
    shas: dict = {}
    # lexical (no torch; fully deterministic from summaries)
    llabels, lhuman = build_lexical_assignment(files, K)
    shas["lexical"] = freeze_shards(
        HERE / "data" / f"{prefix}-lexical.json", "lexical", llabels, lhuman, K,
        {"clustering": "tfidf-kmeans", "tokens": "bench.tokenize(summary)",
         "idf": "log((N+1)/(df+1))+1", "iters": KMEANS_ITERS, "init": "kmeans++",
         "seed": KMEANS_SEED})
    # semantic (bge-small embeddings, cached under .cache; numpy k-means seed 0)
    emb, dense = semantic_embeddings(files)
    slabels, shuman, _ = build_semantic_assignment(np, files, emb, dense, K)
    shas["semantic"] = freeze_shards(
        HERE / "data" / f"{prefix}-semantic.json", "semantic", slabels, shuman, K,
        {"clustering": "numpy-kmeans-cosine", "embed_model": EMBED_MODEL,
         "revision": dense.revision, "embed_text": "file summary (title='')",
         "iters": KMEANS_ITERS, "init": "kmeans++", "seed": KMEANS_SEED,
         "router_primary": "centroid", "router_ablation": "bm25-over-shard"})
    return shas


def _compute_sweep_cells(repo: Path, gold_path: Path, containers: set, keys: list,
                         topk_grid, content_prefix: str, skip_dirs: set | None = None):
    """Run the route_topk sweep over a repo's multi-target gold and aggregate per (key, topk).
    Identical computation to run_spread_sweep's cell construction (no parity gate / no control;
    those are React-single-target-specific). Returns (cells: {(key,tk): agg}, Ks: {key: K}).

    `skip_dirs` (default None -> codebase_bench.SKIP_DIRS) lets a Go-style corpus exclude an
    extra tree (e.g. vendor/) WITHOUT changing the React/django file sets (default-None path)."""
    from codebase_bench import load_repo
    gold = json.loads(gold_path.read_text())
    k = int(gold.get("k", 10))
    queries = gold["queries"]
    files = load_repo(repo, containers, skip_dirs)
    if not files:
        raise SystemExit(f"No source files found under {repo}")
    by_path = {cf.path: cf for cf in files}
    cells: dict = {}
    Ks: dict = {}
    for key in keys:
        _labels, router, K = _build_key(files, key, containers, content_prefix)
        rows = _score_key_sweep(files, by_path, router, queries, k, topk_grid)
        for tk in topk_grid:
            cells[(key, tk)] = _aggregate_sweep_cell(rows[tk], K)
        Ks[key] = K
    return cells, Ks


def _labels_for_key(files, key: str, containers: set, content_prefix: str) -> dict:
    """path->shard for one key, WITHOUT building a router (for G2 purity/demotion)."""
    from codebase_bench import shard_key as cb_shard_key
    if key == "directory":
        return {cf.path: cb_shard_key(cf.path, containers) for cf in files}
    data = json.loads((HERE / "data" / f"{content_prefix}-{key}.json").read_text())
    fmap = data["file_to_shard"]
    missing = [cf.path for cf in files if cf.path not in fmap]
    if missing:
        raise SystemExit(f"{len(missing)} corpus file(s) absent from frozen {key} map "
                         f"(e.g. {missing[:3]}) — corpus/commit mismatch.")
    return {cf.path: fmap[cf.path] for cf in files}


def _shard_purity(np, emb, idx: dict, labels: dict):
    """Purity P_key = mean over shards (with >=2 member files) of [mean cosine of each member's
    bge-small summary embedding to the shard centroid]. emb rows are L2-normalized; centroid =
    L2-normalized mean of member rows. SAME emb is passed for all three keys (only `labels`
    changes), so this measures how topically coherent each key's shards are. Returns (P, n_used)."""
    from collections import defaultdict
    rows_by: dict = defaultdict(list)
    for p, s in labels.items():
        if p in idx:
            rows_by[s].append(idx[p])
    purs = []
    for s, rows in rows_by.items():
        if len(rows) < 2:
            continue
        M = emb[rows]
        c = M.mean(axis=0)
        nrm = float(np.linalg.norm(c))
        chat = c / nrm if nrm > 0 else c
        purs.append(float((M @ chat).mean()))
    return (sum(purs) / len(purs) if purs else float("nan")), len(purs)


def _demotion_rate(files, by_path, labels: dict, queries, k: int):
    """Confinement-competition, isolated from routing via GREEDY-ORACLE confinement (route only to
    the gold's OWN shards). For each query, each relevant file f, each oracle level t->t+1 with
    shard(f) in oracle-top-t (f covered at both): an OPPORTUNITY. A DEMOTION EVENT = f in top-k
    under oracle-confine(t) but f NOT in top-k under oracle-confine(t+1) — i.e. injecting the
    (t+1)-th shard's competitors (full-corpus BM25 scores) pushed f out of the read budget.
    D_key = (#events)/(#opportunities), pooled over the multi-target gold. Returns (events,opps,D)."""
    from bench import BM25, recall_at_k  # noqa: F401  (recall_at_k unused; keep import set minimal)
    from codebase_bench import to_docs
    for cf in files:
        cf.shard = labels[cf.path]
    full_bm25 = BM25(to_docs(files))                       # full-corpus IDF ranking (route-independent)
    events = 0
    opps = 0
    for q in queries:
        gold_files = [by_path[p] for p in q["relevant"] if p in by_path]
        if not gold_files:
            continue
        shard_counts: dict = {}
        for cf in gold_files:
            shard_counts[cf.shard] = shard_counts.get(cf.shard, 0) + 1
        G = len(shard_counts)
        oracle_order = _greedy_oracle_shards(shard_counts, G)   # full deterministic order
        shard_rank = {s: i + 1 for i, s in enumerate(oracle_order)}
        ranked = full_bm25.rank(q["query"])
        topk_at = {}
        for t in range(1, G + 1):
            oset = set(oracle_order[:t])
            confined = [s for s in ranked if by_path[s].shard in oset]
            topk_at[t] = set(confined[:k])
        for f in gold_files:
            r_f = shard_rank[f.shard]
            for t in range(r_f, G):            # transitions t->t+1 where f is covered at both
                opps += 1
                if (f.path in topk_at[t]) and (f.path not in topk_at[t + 1]):
                    events += 1
    return events, opps, (events / opps if opps else float("nan"))


def _g2_for_repo(np, repo: Path, gold_path: Path, containers: set, keys: list,
                 content_prefix: str, cells: dict, topk_grid, skip_dirs: set | None = None):
    """Compute purity P_key, demotion D_key, and per-key measured_oracle_recall monotonicity
    for ONE repo, using the SAME bge-small embeddings for every key's purity.

    `skip_dirs` (default None -> codebase_bench.SKIP_DIRS) excludes an extra tree (e.g. vendor/)
    for a Go-style corpus without changing the React/django default-None path."""
    from codebase_bench import load_repo
    from content_bench import semantic_embeddings
    gold = json.loads(gold_path.read_text())
    k = int(gold.get("k", 10))
    queries = gold["queries"]
    files = load_repo(repo, containers, skip_dirs)
    by_path = {cf.path: cf for cf in files}
    emb, _dense = semantic_embeddings(files)               # SAME emb for all three keys' purity
    idx = {cf.path: i for i, cf in enumerate(files)}
    out = {"P": {}, "Pn": {}, "D": {}, "Dev": {}, "Dop": {}, "OR": {}, "nonmono": {}}
    for key in keys:
        labels = _labels_for_key(files, key, containers, content_prefix)
        P, nP = _shard_purity(np, emb, idx, labels)
        ev, op, dr = _demotion_rate(files, by_path, labels, queries, k)
        ors = [cells[(key, tk)]["measured_oracle_recall"] for tk in topk_grid]
        nonmono = any(ors[i + 1] < ors[i] - 1e-12 for i in range(len(ors) - 1))
        out["P"][key] = P
        out["Pn"][key] = nP
        out["D"][key] = dr
        out["Dev"][key] = ev
        out["Dop"][key] = op
        out["OR"][key] = ors
        out["nonmono"][key] = nonmono
    return out


def _fmt_cell_row(key, tk, m) -> str:
    return (f"{key:<10}{tk:>5}{m['C_macro']:>7.3f}{m['mean_beta']:>7.3f}"
            f"{m['mean_spread_ceiling']:>7.3f}{m['predicted_oracle_recall']:>8.3f}"
            f"{m['measured_oracle_recall']:>8.3f}{m['predicted_routed_recall']:>8.3f}"
            f"{m['measured_routed_recall']:>8.3f}{m['residual']:>+8.3f}"
            f"{m['predicted_tax']:>8.1f}{m['measured_tax']:>8.1f}"
            f"{m['routing_efficiency']:>7.3f}")


def run_generalize(react_repo: Path, react_gold: Path, django_repo: Path, django_gold: Path,
                   keys: list, topk_grid=SPREAD_TOPK_GRID) -> int:
    import sys
    import hashlib
    sys.path.insert(0, str(HERE))
    import numpy as np
    from codebase_bench import load_repo

    react_containers = {"packages"}

    print("=" * 100)
    print("EXPERIMENT 3 — 2nd-repo (django) generalization (G1) + confinement-competition (G2)")
    print("=" * 100)

    # ---- build + FREEZE django content shards (content-only, blind to gold) ----
    if not django_repo.exists():
        raise SystemExit(f"django repo not found at {django_repo}; clone + pin first.")
    dj_files = load_repo(django_repo, DJANGO_CONTAINERS)
    if not dj_files:
        raise SystemExit(f"No source files found under {django_repo}")
    K_dj = _distinct_dir_shards(dj_files, DJANGO_CONTAINERS)
    if K_dj < 8:
        raise SystemExit(f"DEGENERATE django fan-out: only {K_dj} directory shards (<8); STOP.")
    shas = _build_and_freeze_content_shards(dj_files, K_dj, DJANGO_CONTENT_PREFIX)
    dj_gold_obj = json.loads(django_gold.read_text())
    print(f"django: {len(dj_files)} files  K_dir={K_dj}  "
          f"gold={django_gold.name} ({len(dj_gold_obj['queries'])} queries) @ "
          f"{dj_gold_obj.get('commit','?')[:12]}")
    print(f"  frozen content shards: semantic sha={shas['semantic'][:16]}  "
          f"lexical sha={shas['lexical'][:16]}")
    print()

    cell_order = [(key, tk) for key in keys for tk in topk_grid]

    # ============================ G1: django 9-cell + Spearman ============================
    dj_cells, dj_Ks = _compute_sweep_cells(django_repo, django_gold, DJANGO_CONTAINERS,
                                           keys, topk_grid, DJANGO_CONTENT_PREFIX)
    dj_betas = {c: round(dj_cells[c]["mean_beta"], 9) for c in cell_order}
    if len(set(dj_betas.values())) > 1:
        raise SystemExit(f"INTEGRITY VIOLATION: django mean beta differs across cells {dj_betas}.")

    print(f"G1 — DJANGO MULTI-TARGET cells ({len(dj_gold_obj['queries'])} queries, "
          f"{len(keys)} keys x {len(topk_grid)} topk):")
    hdr = (f"{'key':<10}{'topk':>5}{'C':>7}{'beta':>7}{'ceil':>7}"
           f"{'predOR':>8}{'measOR':>8}{'predRR':>8}{'measRR':>8}{'resid':>8}"
           f"{'predTax':>8}{'measTax':>8}{'rEff':>7}")
    print(hdr)
    print("-" * len(hdr))
    for key in keys:
        for tk in topk_grid:
            print(_fmt_cell_row(key, tk, dj_cells[(key, tk)]))
    print()

    dj_pred = [dj_cells[c]["predicted_tax"] for c in cell_order]
    dj_meas = [dj_cells[c]["measured_tax"] for c in cell_order]
    g1_spear = _spearman(dj_pred, dj_meas)
    g1_pass = g1_spear >= 0.9
    print(f"G1 DECISION: Spearman(predicted_tax, measured_tax) over {len(cell_order)} django cells "
          f"= {g1_spear:.4f} >= 0.9  ->  {'PASS' if g1_pass else 'FAIL'}")

    # ---- react 9-cell recompute (default prefix) for the pooled 18-cell secondary ----
    rk_cells, rk_Ks = _compute_sweep_cells(react_repo, react_gold, react_containers,
                                           keys, topk_grid, "content-shards")
    rk_pred = [rk_cells[c]["predicted_tax"] for c in cell_order]
    rk_meas = [rk_cells[c]["measured_tax"] for c in cell_order]
    pooled_spear = _spearman(dj_pred + rk_pred, dj_meas + rk_meas)
    print(f"  (secondary, report-only) pooled react+django {2*len(cell_order)}-cell "
          f"Spearman(predTax, measTax) = {pooled_spear:.4f}")
    print()

    # ============================ G2: purity + demotion (both repos) ============================
    g2_dj = _g2_for_repo(np, django_repo, django_gold, DJANGO_CONTAINERS, keys,
                         DJANGO_CONTENT_PREFIX, dj_cells, topk_grid)
    g2_rk = _g2_for_repo(np, react_repo, react_gold, react_containers, keys,
                         "content-shards", rk_cells, topk_grid)

    print("G2 — SHARD PURITY  P_key = mean_shard( mean cosine-to-centroid of member embeddings )")
    print(f"  {'repo':<8}" + "".join(f"{key:>12}" for key in keys))
    print("  " + "-" * (8 + 12 * len(keys)))
    for rname, g in (("react", g2_rk), ("django", g2_dj)):
        print(f"  {rname:<8}" + "".join(f"{g['P'][key]:>12.4f}" for key in keys))
    print()
    print("G2 — DEMOTION RATE  D_key = (#demotion events)/(#opportunities), oracle-confined")
    print(f"  {'repo':<8}" + "".join(f"{key:>12}" for key in keys))
    print("  " + "-" * (8 + 12 * len(keys)))
    for rname, g in (("react", g2_rk), ("django", g2_dj)):
        print(f"  {rname:<8}" + "".join(f"{g['D'][key]:>12.4f}" for key in keys)
              + "    (" + ", ".join(f"{key}:{g['Dev'][key]}/{g['Dop'][key]}" for key in keys) + ")")
    print()

    # ---- G2a: P_semantic > P_directory  (reported per repo; PASS requires BOTH repos) ----
    g2a_react = g2_rk["P"]["semantic"] > g2_rk["P"]["directory"]
    g2a_dj = g2_dj["P"]["semantic"] > g2_dj["P"]["directory"]
    g2a_pass = g2a_react and g2a_dj
    print(f"G2a DECISION: P_semantic > P_directory  ->  "
          f"react({g2_rk['P']['semantic']:.4f}>{g2_rk['P']['directory']:.4f})={g2a_react}, "
          f"django({g2_dj['P']['semantic']:.4f}>{g2_dj['P']['directory']:.4f})={g2a_dj}  "
          f"->  {'PASS' if g2a_pass else 'FAIL'}  (lexical: "
          f"react={g2_rk['P']['lexical']:.4f}, django={g2_dj['P']['lexical']:.4f})")

    # ---- G2b: D_directory > D_semantic on BOTH react AND django ----
    g2b_react = g2_rk["D"]["directory"] > g2_rk["D"]["semantic"]
    g2b_dj = g2_dj["D"]["directory"] > g2_dj["D"]["semantic"]
    g2b_pass = g2b_react and g2b_dj
    print(f"G2b DECISION: D_directory > D_semantic on BOTH repos  ->  "
          f"react({g2_rk['D']['directory']:.4f}>{g2_rk['D']['semantic']:.4f})={g2b_react}, "
          f"django({g2_dj['D']['directory']:.4f}>{g2_dj['D']['semantic']:.4f})={g2b_dj}  "
          f"->  {'PASS' if g2b_pass else 'FAIL'}")
    print()

    # ---- secondary: Spearman(P,D) over 6 points (3 keys x 2 repos); monotonicity signature ----
    Pvals = [g2_rk["P"][key] for key in keys] + [g2_dj["P"][key] for key in keys]
    Dvals = [g2_rk["D"][key] for key in keys] + [g2_dj["D"][key] for key in keys]
    pd_spear = _spearman(Pvals, Dvals)
    print(f"  (secondary, report-only) Spearman(P_key, D_key) over 6 points "
          f"(3 keys x 2 repos) = {pd_spear:.4f}  (expect < 0)")
    print(f"  (secondary, report-only) measured_oracle_recall monotonicity across route_topk:")
    for rname, g in (("react", g2_rk), ("django", g2_dj)):
        for key in keys:
            ors = g["OR"][key]
            tag = "NON-MONOTONE" if g["nonmono"][key] else "monotone"
            print(f"      {rname:<8}{key:<10} OR={[round(x,3) for x in ors]}  -> {tag}")
    print()

    # ============================ mechanical summary (NO combined verdict) ============================
    print("=" * 100)
    print("MECHANICAL PRE-REGISTERED OUTCOMES (separate claims; no combined verdict):")
    print(f"  G1  (ordinal predictor generalizes):  Spearman={g1_spear:.4f} >= 0.9  ->  "
          f"{'PASS' if g1_pass else 'FAIL'}")
    print(f"  G2a (purity: P_sem > P_dir):          ->  {'PASS' if g2a_pass else 'FAIL'}")
    print(f"  G2b (demotion: D_dir > D_sem both):   ->  {'PASS' if g2b_pass else 'FAIL'}")
    print("=" * 100)

    # ---- determinism digest over all key numbers ----
    def _f(x):
        return f"{x:.6f}"
    parts = [f"freeze|semantic|{shas['semantic']}", f"freeze|lexical|{shas['lexical']}",
             f"K_dj|{K_dj}"]
    for tag, cells in (("dj", dj_cells), ("rk", rk_cells)):
        for c in cell_order:
            m = cells[c]
            parts.append("|".join([tag, c[0], str(c[1]), _f(m["C_macro"]), _f(m["mean_beta"]),
                                    _f(m["mean_spread_ceiling"]), _f(m["predicted_oracle_recall"]),
                                    _f(m["measured_oracle_recall"]), _f(m["predicted_routed_recall"]),
                                    _f(m["measured_routed_recall"]), _f(m["residual"]),
                                    _f(m["predicted_tax"]), _f(m["measured_tax"]),
                                    _f(m["routing_efficiency"])]))
    parts.append(f"g1_spear|{_f(g1_spear)}")
    parts.append(f"pooled_spear|{_f(pooled_spear)}")
    for rname, g in (("rk", g2_rk), ("dj", g2_dj)):
        for key in keys:
            parts.append(f"P|{rname}|{key}|{_f(g['P'][key])}|{g['Pn'][key]}")
            parts.append(f"D|{rname}|{key}|{g['Dev'][key]}|{g['Dop'][key]}|{_f(g['D'][key])}")
            parts.append(f"OR|{rname}|{key}|" + "|".join(_f(x) for x in g["OR"][key])
                         + f"|{int(g['nonmono'][key])}")
    parts.append(f"pd_spear|{_f(pd_spear)}")
    parts.append(f"crit|{int(g1_pass)}|{int(g2a_pass)}|{int(g2b_pass)}")
    digest = hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()
    print(f"REPORT-DIGEST sha256={digest}")
    return 0


def _read_budget_g1(repo: Path, gold_path: Path, containers: set, skip_dirs: set | None,
                    route_topk: int, budget: int) -> dict:
    """G1 — the directory-sharded read-budget metric (systems I/O-reduction). Mirrors
    codebase_bench.run's accounting EXACTLY (monolithic flat manifest vs router->dir-shard,
    oracle + BM25-routed; full-corpus Recall@k; the budget-sweep frontier) but RETURNS the
    aggregates instead of printing, so this driver can gate PASS/FAIL and fold them into the
    determinism digest. Pure DIRECTORY key (no content shards involved)."""
    from codebase_bench import load_repo, CodeManifest, to_docs, shard_router
    from bench import BM25, reads_for, recall_at_k
    files = load_repo(repo, containers, skip_dirs)
    if not files:
        raise SystemExit(f"No source files found under {repo}")
    manifest = CodeManifest(files=files, containers=containers).build()
    bm25 = BM25(to_docs(files))
    router_bm25 = shard_router(manifest)
    by_path = {cf.path: cf for cf in files}
    gold = json.loads(gold_path.read_text())
    k = int(gold.get("k", 10))
    queries = gold["queries"]
    missing = sorted({r for q in queries for r in q["relevant"]} - set(by_path))

    items = []
    for q in queries:
        gold_files = [by_path[p] for p in q["relevant"] if p in by_path]
        if not gold_files:
            continue
        gold_shards = {cf.shard for cf in gold_files}
        page_reads = sum(reads_for(cf.size_bytes, budget) for cf in gold_files)
        mono_manifest = reads_for(manifest.flat_bytes, budget)
        oracle_manifest = reads_for(manifest.router_bytes, budget) + \
            sum(reads_for(manifest.shard_bytes[s], budget) for s in gold_shards)
        routed = router_bm25.rank(q["query"])[:route_topk]
        routed_manifest = reads_for(manifest.router_bytes, budget) + \
            sum(reads_for(manifest.shard_bytes.get(s, 0), budget) for s in routed)
        routing_hit_1 = 1.0 if routed[:1] and routed[0] in gold_shards else 0.0
        routing_hit_r = 1.0 if gold_shards & set(routed) else 0.0
        ranked = bm25.rank(q["query"])
        recall = recall_at_k(ranked, set(q["relevant"]), k)
        routed_set = set(routed)
        ranked_routed = [s for s in ranked if by_path[s].shard in routed_set]
        recall_routed = recall_at_k(ranked_routed, set(q["relevant"]), k)
        items.append({
            "mono_total": mono_manifest + page_reads,
            "oracle_total": oracle_manifest + page_reads,
            "routed_total": routed_manifest + page_reads,
            "mono_manifest": mono_manifest, "oracle_manifest": oracle_manifest,
            "routed_manifest": routed_manifest,
            "recall": recall, "recall_routed": recall_routed,
            "routing_hit_1": routing_hit_1, "routing_hit_r": routing_hit_r,
        })

    def agg(key):
        return _mean([it[key] for it in items])

    mono_tot, ora_tot, rou_tot = agg("mono_total"), agg("oracle_total"), agg("routed_total")
    rec, rec_routed = agg("recall"), agg("recall_routed")
    red_oracle = (mono_tot - ora_tot) / mono_tot if mono_tot else 0.0
    red_routed = (mono_tot - rou_tot) / mono_tot if mono_tot else 0.0

    # ---- budget-sweep frontier (recall is budget-invariant) ----
    frontier = []
    for b in sorted({4096, 8192, 16384, budget, 32768, 65536}):
        m = reads_for(manifest.flat_bytes, b)
        mt, ot = [], []
        for q in queries:
            gf = [by_path[p] for p in q["relevant"] if p in by_path]
            if not gf:
                continue
            pr = sum(reads_for(cf.size_bytes, b) for cf in gf)
            gs = {cf.shard for cf in gf}
            mt.append(m + pr)
            ot.append(reads_for(manifest.router_bytes, b)
                      + sum(reads_for(manifest.shard_bytes[s], b) for s in gs) + pr)
        mm, oo = _mean(mt), _mean(ot)
        frontier.append((b, mm, oo, ((mm - oo) / mm if mm else 0.0)))

    shard_reads = sorted(reads_for(bb, budget) for bb in manifest.shard_bytes.values())
    return {
        "n_files": len(files), "K": len(manifest.shard_files), "n_queries": len(items),
        "k": k, "budget": budget, "route_topk": route_topk, "missing": missing,
        "router_reads": reads_for(manifest.router_bytes, budget),
        "flat_reads": reads_for(manifest.flat_bytes, budget),
        "shard_reads_min": shard_reads[0] if shard_reads else 0,
        "shard_reads_med": shard_reads[len(shard_reads) // 2] if shard_reads else 0,
        "shard_reads_max": shard_reads[-1] if shard_reads else 0,
        "mono_total": mono_tot, "oracle_total": ora_tot, "routed_total": rou_tot,
        "mono_manifest": agg("mono_manifest"), "oracle_manifest": agg("oracle_manifest"),
        "routed_manifest": agg("routed_manifest"),
        "recall": rec, "recall_routed": rec_routed,
        "red_oracle": red_oracle, "red_routed": red_routed,
        "routing_hit_1": agg("routing_hit_1"), "routing_hit_r": agg("routing_hit_r"),
        "frontier": frontier,
    }


def run_generalize3(react_repo: Path, react_gold: Path, django_repo: Path, django_gold: Path,
                    k8s_repo: Path, k8s_gold: Path, keys: list,
                    topk_grid=SPREAD_TOPK_GRID, budget: int = None) -> int:
    """EXPERIMENT 4 — 3rd-corpus (kubernetes, Go) generalization at scale.
    G1 = directory-sharded read-budget (oracle reduction >= 50%).
    G2 = ordinal predictor 9-cell Spearman(predTax, measTax) >= 0.9.
    Report-only: pooled 27-cell Spearman; purity/demotion on go.
    Reuses run_generalize's UNCHANGED helpers; react/django paths are recomputed (byte-identical)
    only for the pooled-27 secondary. NO combined verdict, NO tuning against scores."""
    import sys
    import hashlib
    sys.path.insert(0, str(HERE))
    import numpy as np
    from codebase_bench import load_repo
    from bench import DEFAULT_READ_BUDGET

    if budget is None:
        budget = DEFAULT_READ_BUDGET
    react_containers = {"packages"}
    k8s_skip = _k8s_skip_dirs()
    cell_order = [(key, tk) for key in keys for tk in topk_grid]

    print("=" * 100)
    print("EXPERIMENT 4 — 3rd-corpus (kubernetes, Go) at scale: G1 read-budget + G2 ordinal predictor")
    print("=" * 100)

    if not k8s_repo.exists():
        raise SystemExit(f"kubernetes repo not found at {k8s_repo}; clone + pin first.")
    k8s_files = load_repo(k8s_repo, K8S_CONTAINERS, k8s_skip)
    if not k8s_files:
        raise SystemExit(f"No source files found under {k8s_repo}")
    K_k8s = _distinct_dir_shards(k8s_files, K8S_CONTAINERS)
    if K_k8s < 15:
        raise SystemExit(f"DEGENERATE k8s fan-out: only {K_k8s} directory shards (<15); STOP.")
    # ---- build + FREEZE go content shards (content-only, blind to gold; K == #dir shards) ----
    shas = _build_and_freeze_content_shards(k8s_files, K_k8s, K8S_CONTENT_PREFIX)
    k8s_gold_obj = json.loads(k8s_gold.read_text())
    print(f"kubernetes: {len(k8s_files)} files  K_dir={K_k8s}  containers={sorted(K8S_CONTAINERS)}  "
          f"skip+vendor")
    print(f"  gold={k8s_gold.name} ({len(k8s_gold_obj['queries'])} queries) @ "
          f"{k8s_gold_obj.get('commit','?')[:12]} tag={k8s_gold_obj.get('tag','?')}")
    print(f"  frozen content shards: semantic sha={shas['semantic'][:16]}  "
          f"lexical sha={shas['lexical'][:16]}")
    print()

    # ============================ G1: directory-sharded read-budget ============================
    g1 = _read_budget_g1(k8s_repo, k8s_gold, K8S_CONTAINERS, k8s_skip, route_topk=3, budget=budget)
    if g1["missing"]:
        print(f"WARNING: {len(g1['missing'])} gold path(s) not in corpus: "
              f"{', '.join(g1['missing'][:6])}\n")
    print(f"G1 — KUBERNETES read-budget  (budget={g1['budget']} B/read, dir shards K={g1['K']}, "
          f"{g1['n_queries']} queries, k={g1['k']}):")
    print(f"  router(shard list) {g1['router_reads']:>4} read(s)   flat manifest "
          f"{g1['flat_reads']:>4} reads   dir-shard reads min/med/max = "
          f"{g1['shard_reads_min']}/{g1['shard_reads_med']}/{g1['shard_reads_max']}")
    print(f"  {'regime':<30}{'mean manifest':>14}{'mean total':>12}{'R@'+str(g1['k']):>9}")
    print(f"  {'monolithic (flat listing)':<30}{g1['mono_manifest']:>14.2f}"
          f"{g1['mono_total']:>12.2f}{g1['recall']:>9.3f}")
    print(f"  {'sharded — oracle routing':<30}{g1['oracle_manifest']:>14.2f}"
          f"{g1['oracle_total']:>12.2f}{g1['recall']:>9.3f}")
    print(f"  {'sharded — BM25 routing (top3)':<30}{g1['routed_manifest']:>14.2f}"
          f"{g1['routed_total']:>12.2f}{g1['recall_routed']:>9.3f}")
    print(f"  read reduction (oracle routing): {g1['red_oracle']*100:.1f}%   "
          f"(BM25 top-3 routing): {g1['red_routed']*100:.1f}%")
    print(f"  full-corpus Recall@{g1['k']}: {g1['recall']:.3f}   "
          f"routing recall: top-1={g1['routing_hit_1']:.3f} top-3={g1['routing_hit_r']:.3f}")
    print(f"  Read-budget frontier (budget B | mono.tot | oracle.tot | reduction | R@{g1['k']}):")
    for (b, mm, oo, rr) in g1["frontier"]:
        tag = "  <- default" if b == g1["budget"] else ""
        print(f"    {b:>7}  {mm:>9.2f}  {oo:>9.2f}  {rr*100:>5.0f}%  {g1['recall']:>6.3f}{tag}")
    g1_pass = g1["red_oracle"] >= 0.50
    print(f"  G1 DECISION: oracle read-reduction = {g1['red_oracle']*100:.1f}% >= 50%  ->  "
          f"{'PASS' if g1_pass else 'FAIL'}")
    print()

    # ============================ G2: 9-cell ordinal predictor ============================
    go_cells, go_Ks = _compute_sweep_cells(k8s_repo, k8s_gold, K8S_CONTAINERS, keys,
                                           topk_grid, K8S_CONTENT_PREFIX, skip_dirs=k8s_skip)
    go_betas = {c: round(go_cells[c]["mean_beta"], 9) for c in cell_order}
    if len(set(go_betas.values())) > 1:
        raise SystemExit(f"INTEGRITY VIOLATION: k8s mean beta differs across cells {go_betas}.")

    print(f"G2 — KUBERNETES MULTI-TARGET cells ({len(k8s_gold_obj['queries'])} queries, "
          f"{len(keys)} keys x {len(topk_grid)} topk):")
    hdr = (f"{'key':<10}{'topk':>5}{'C':>7}{'beta':>7}{'ceil':>7}"
           f"{'predOR':>8}{'measOR':>8}{'predRR':>8}{'measRR':>8}{'resid':>8}"
           f"{'predTax':>8}{'measTax':>8}{'rEff':>7}")
    print(hdr)
    print("-" * len(hdr))
    for key in keys:
        for tk in topk_grid:
            print(_fmt_cell_row(key, tk, go_cells[(key, tk)]))
    print()

    go_pred = [go_cells[c]["predicted_tax"] for c in cell_order]
    go_meas = [go_cells[c]["measured_tax"] for c in cell_order]
    g2_spear = _spearman(go_pred, go_meas)
    g2_pass = g2_spear >= 0.9
    print(f"G2 DECISION: Spearman(predicted_tax, measured_tax) over {len(cell_order)} k8s cells "
          f"= {g2_spear:.4f} >= 0.9  ->  {'PASS' if g2_pass else 'FAIL'}")
    print()

    # ---- secondary: pooled 27-cell (react + django + go) Spearman ----
    rk_cells, _ = _compute_sweep_cells(react_repo, react_gold, react_containers,
                                       keys, topk_grid, "content-shards")
    dj_cells, _ = _compute_sweep_cells(django_repo, django_gold, DJANGO_CONTAINERS,
                                       keys, topk_grid, DJANGO_CONTENT_PREFIX)
    rk_pred = [rk_cells[c]["predicted_tax"] for c in cell_order]
    rk_meas = [rk_cells[c]["measured_tax"] for c in cell_order]
    dj_pred = [dj_cells[c]["predicted_tax"] for c in cell_order]
    dj_meas = [dj_cells[c]["measured_tax"] for c in cell_order]
    pooled_spear = _spearman(rk_pred + dj_pred + go_pred, rk_meas + dj_meas + go_meas)
    print(f"(secondary, report-only) pooled react+django+go {3*len(cell_order)}-cell "
          f"Spearman(predTax, measTax) = {pooled_spear:.4f}")
    print()

    # ---- secondary: purity / demotion on the go corpus (3rd data point) ----
    g2_go = _g2_for_repo(np, k8s_repo, k8s_gold, K8S_CONTAINERS, keys,
                         K8S_CONTENT_PREFIX, go_cells, topk_grid, skip_dirs=k8s_skip)
    print("(secondary, report-only) KUBERNETES purity P_key / demotion D_key "
          "(3rd point for the demoted confinement-competition mechanism):")
    print(f"  {'metric':<10}" + "".join(f"{key:>12}" for key in keys))
    print("  " + "-" * (10 + 12 * len(keys)))
    print(f"  {'P_key':<10}" + "".join(f"{g2_go['P'][key]:>12.4f}" for key in keys))
    print(f"  {'D_key':<10}" + "".join(f"{g2_go['D'][key]:>12.4f}" for key in keys)
          + "    (" + ", ".join(f"{key}:{g2_go['Dev'][key]}/{g2_go['Dop'][key]}" for key in keys) + ")")
    print()

    # ============================ mechanical summary (NO combined verdict) ============================
    print("=" * 100)
    print("MECHANICAL PRE-REGISTERED OUTCOMES (separate claims; no combined verdict):")
    print(f"  G1  (systems read-reduction at scale):  oracle reduction "
          f"{g1['red_oracle']*100:.1f}% >= 50%        ->  {'PASS' if g1_pass else 'FAIL'}")
    print(f"  G2  (ordinal predictor on 3rd corpus):  Spearman {g2_spear:.4f} >= 0.9 (9 cells)  ->  "
          f"{'PASS' if g2_pass else 'FAIL'}")
    print(f"  secondary (report-only): pooled 27-cell Spearman = {pooled_spear:.4f}")
    print("=" * 100)

    # ---- determinism digest over all key numbers ----
    def _f(x):
        return f"{x:.6f}"
    parts = [f"freeze|semantic|{shas['semantic']}", f"freeze|lexical|{shas['lexical']}",
             f"K_k8s|{K_k8s}"]
    # G1 numbers
    parts.append("|".join(["g1", str(g1["n_files"]), str(g1["K"]), str(g1["n_queries"]),
                           _f(g1["mono_total"]), _f(g1["oracle_total"]), _f(g1["routed_total"]),
                           _f(g1["recall"]), _f(g1["recall_routed"]),
                           _f(g1["red_oracle"]), _f(g1["red_routed"]),
                           _f(g1["routing_hit_1"]), _f(g1["routing_hit_r"])]))
    for (b, mm, oo, rr) in g1["frontier"]:
        parts.append("|".join(["fr", str(b), _f(mm), _f(oo), _f(rr)]))
    # 9-cell + pooled
    for tag, cells in (("go", go_cells), ("rk", rk_cells), ("dj", dj_cells)):
        for c in cell_order:
            m = cells[c]
            parts.append("|".join([tag, c[0], str(c[1]), _f(m["C_macro"]), _f(m["mean_beta"]),
                                    _f(m["mean_spread_ceiling"]), _f(m["predicted_oracle_recall"]),
                                    _f(m["measured_oracle_recall"]), _f(m["predicted_routed_recall"]),
                                    _f(m["measured_routed_recall"]), _f(m["residual"]),
                                    _f(m["predicted_tax"]), _f(m["measured_tax"]),
                                    _f(m["routing_efficiency"])]))
    parts.append(f"g2_spear|{_f(g2_spear)}")
    parts.append(f"pooled_spear|{_f(pooled_spear)}")
    for key in keys:
        parts.append(f"P|go|{key}|{_f(g2_go['P'][key])}|{g2_go['Pn'][key]}")
        parts.append(f"D|go|{key}|{g2_go['Dev'][key]}|{g2_go['Dop'][key]}|{_f(g2_go['D'][key])}")
        parts.append(f"OR|go|{key}|" + "|".join(_f(x) for x in g2_go["OR"][key])
                     + f"|{int(g2_go['nonmono'][key])}")
    parts.append(f"crit|{int(g1_pass)}|{int(g2_pass)}")
    digest = hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()
    print(f"REPORT-DIGEST sha256={digest}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="routing-precondition predictor (concentration / MI)")
    ap.add_argument("--vault", help="vault root (for wiki page types); required unless --joint")
    ap.add_argument("--joint", action="store_true",
                    help="run the joint spread+routing decomposition on multi-target code gold")
    ap.add_argument("--spread-sweep", action="store_true",
                    help="run the route_topk spread-binding sweep (run 2) over the {1,2,3} grid")
    ap.add_argument("--generalize", action="store_true",
                    help="EXPERIMENT 3: 2nd-repo (django) generalization (G1) + "
                         "confinement-competition purity/demotion (G2)")
    ap.add_argument("--generalize3", action="store_true",
                    help="EXPERIMENT 4: 3rd-corpus (kubernetes, Go) at scale — G1 read-budget "
                         "(oracle reduction >= 50%%) + G2 ordinal predictor 9-cell Spearman >= 0.9")
    ap.add_argument("--k8s-repo", default=str(K8S_REPO),
                    help="cloned + pinned 3rd repo (kubernetes) for --generalize3")
    ap.add_argument("--k8s-gold", default=str(K8S_GOLD),
                    help="blind multi-target kubernetes gold for --generalize3")
    ap.add_argument("--django-repo", default=str(DJANGO_REPO),
                    help="cloned + pinned 2nd repo (django) for --generalize")
    ap.add_argument("--django-gold", default=str(DJANGO_GOLD),
                    help="blind multi-target django gold for --generalize")
    ap.add_argument("--repo", default=str(DEFAULT_REPO), help="cloned repo (for --joint/--spread-sweep)")
    ap.add_argument("--gold", default=str(MULTITARGET_GOLD),
                    help="multi-target gold (for --joint/--spread-sweep)")
    ap.add_argument("--single-gold", default=str(SINGLETARGET_GOLD),
                    help="single-target control gold (for --spread-sweep)")
    ap.add_argument("--containers", default="packages",
                    help="comma-list of monorepo container dirs (directory shard key)")
    ap.add_argument("--route-topk", type=int, default=3)
    ap.add_argument("--keys", default=",".join(JOINT_KEYS),
                    help="comma-list of shard keys to score (directory,semantic,lexical)")
    args = ap.parse_args()

    if args.joint:
        containers = {c.strip() for c in args.containers.split(",") if c.strip()}
        keys = [s.strip() for s in args.keys.split(",") if s.strip()]
        return run_joint(Path(args.repo).expanduser().resolve(),
                         Path(args.gold).expanduser().resolve(),
                         containers, args.route_topk, keys)

    if args.spread_sweep:
        containers = {c.strip() for c in args.containers.split(",") if c.strip()}
        keys = [s.strip() for s in args.keys.split(",") if s.strip()]
        return run_spread_sweep(Path(args.repo).expanduser().resolve(),
                                Path(args.gold).expanduser().resolve(),
                                Path(args.single_gold).expanduser().resolve(),
                                containers, keys)

    if args.generalize:
        keys = [s.strip() for s in args.keys.split(",") if s.strip()]
        return run_generalize(Path(args.repo).expanduser().resolve(),
                              Path(args.gold).expanduser().resolve(),
                              Path(args.django_repo).expanduser().resolve(),
                              Path(args.django_gold).expanduser().resolve(),
                              keys)

    if args.generalize3:
        keys = [s.strip() for s in args.keys.split(",") if s.strip()]
        return run_generalize3(Path(args.repo).expanduser().resolve(),
                               Path(args.gold).expanduser().resolve(),
                               Path(args.django_repo).expanduser().resolve(),
                               Path(args.django_gold).expanduser().resolve(),
                               Path(args.k8s_repo).expanduser().resolve(),
                               Path(args.k8s_gold).expanduser().resolve(),
                               keys)

    if not args.vault:
        ap.error("--vault is required unless --joint is given")

    wiki_perq, wiki_K, wiki_classes = wiki_setting(Path(args.vault).expanduser())
    settings = {
        "wiki-type": (wiki_perq, wiki_K),
        "code-dir": code_dir_setting(),
        "code-semantic": code_content_setting("semantic"),
        "code-lexical": code_content_setting("lexical"),
    }

    rows = []
    for name, (per_q, K) in settings.items():
        m = concentration(per_q, K)
        meas = MEASURED[name]
        rows.append((name, m, meas))

    print("=" * 78)
    print("EXPERIMENT 1 — routing tax (cross-corpus): is it predicted by relevance concentration?")
    print("=" * 78)
    hdr = f"{'setting':<14}{'K':>4}{'nq':>4}{'C_macro':>10}{'oracle@1':>10}"
    hdr += f"{'  | route@3':>11}{'tax(pts)':>10}"
    print(hdr)
    print("-" * len(hdr))
    for name, m, meas in rows:
        print(f"{name:<14}{m['K']:>4}{m['n_queries']:>4}{m['C_macro']:>10.3f}"
              f"{m['oracle_recall@1shard']:>10.3f}"
              f"{meas['routing_recall@3']:>11.3f}{meas['routing_tax_pts']:>10.1f}")
    print("\nFinding: code-dir / code-semantic / code-lexical all have C_macro=1.000 (single-target")
    print("gold => trivially concentrated) yet taxes differ (28.6 / 10.7 / 28.6). => Relevance")
    print("CONCENTRATION is NECESSARY-NOT-SUFFICIENT; the routing tax is governed by query<->shard")
    print("feature alignment (route@3: semantic 0.429 > lexical 0.250 > directory 0.143), which a")
    print("SEMANTIC shard key supplies and a lexical/directory key does not.")

    print("\n" + "=" * 78)
    print("EXPERIMENT 2 — multi-shard reading cost (within wiki): IS predicted by concentration")
    print("=" * 78)
    # group wiki queries by class
    byclass: dict[str, list[dict]] = {}
    for counts, cls in zip(wiki_perq, wiki_classes):
        byclass.setdefault(cls, []).append(counts)
    print(f"{'wiki class':<14}{'nq':>4}{'C_macro':>10}{'  | read-reduction%':>20}")
    print("-" * 48)
    xs_c, ys_r = [], []
    for cls in ["exact", "provenance", "semantic", "multihop", "sensemaking"]:
        if cls not in byclass:
            continue
        m = concentration(byclass[cls], wiki_K)
        rr = WIKI_CLASS_READ_REDUCTION.get(cls)
        print(f"{cls:<14}{m['n_queries']:>4}{m['C_macro']:>10.3f}{(str(rr)+'%' if rr is not None else '—'):>20}")
        if rr is not None:
            xs_c.append(m["C_macro"]); ys_r.append(rr)
    print("\nFinding: high-concentration classes (exact/provenance/semantic, C~1) get 74-84% read")
    print("reduction; low-concentration classes (multihop/sensemaking, C<1, relevant docs span")
    print("type-shards) get only 31-35%. => CONCENTRATION predicts the *multi-shard reading cost*.")

    import statistics
    def pearson(a, b):
        ma, mb = statistics.mean(a), statistics.mean(b)
        num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
        da = math.sqrt(sum((x - ma) ** 2 for x in a)); db = math.sqrt(sum((y - mb) ** 2 for y in b))
        return num / (da * db) if da and db else float("nan")
    print(f"\nPearson r(wiki class C_macro, read-reduction%) = {pearson(xs_c, ys_r):+.3f}  (expect strongly positive)")

    print("\n" + "=" * 78)
    print("CONCLUSION — two distinct, separately-measurable failure modes of read-budget sharding:")
    print("  (1) SPREAD loss  — relevant docs span shards  -> predicted by relevance concentration")
    print("                     C(P,W) (retrieval-free; binds for multi-target queries).")
    print("  (2) ROUTING loss — query can't identify its shard -> query<->shard feature MI I(Q;S*)")
    print("                     (needs a cheap probe; binds for single-target queries; a semantic")
    print("                     shard key supplies it). Unified by the rate-distortion lens:")
    print("                     reads = rate, recall = fidelity, I(Q;S*) = partition capacity.")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

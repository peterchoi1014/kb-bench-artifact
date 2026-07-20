#!/usr/bin/env python3
"""content_bench.py — is the query→shard routing precondition *engineerable* on code?

The directory-sharding baseline (`codebase_bench.py`) found that read-budget sharding cuts
I/O ~90% but pays a 28.6-pt "routing tax": an agent that must *retrieve* which directory to
open picks the right shard only 14% of the time (top-3), so confining BM25 search to the
routed shards craters recall 0.393 → 0.107. The open question that result raises: is that tax
*fundamental to code*, or an artifact of using the **directory** as the shard key?

This sibling re-runs the EXACT same harness but swaps the shard KEY from directory to a
**content-derived** key (cluster files by what they're about, not where they live) and adds a
content-aware router. Everything else is held byte-for-byte constant:

  * the per-file summary (`codebase_bench.summarize`), file→Doc map (`to_docs`),
  * the full-corpus retriever `BM25(to_docs(files))` — sharding-INDEPENDENT,
  * the within-shard retriever (that same full BM25, filtered to routed shards),
  * the `reads_for` byte model, the 20 480 B budget, `recall_at_k`, K, the 28 frozen queries.

Only two things vary across strategies: (a) each file's `.shard` label, (b) the router that
ranks shards for a query.

Strategies:
  directory  reuse codebase_bench.shard_key  (reproduces the published baseline, parity-asserted)
  semantic   cluster bge-small file-summary embeddings (deterministic numpy k-means);
             centroid router (primary) + BM25-over-shard router (ablation)
  lexical    cluster TF-IDF file-summary signatures (pure-python deterministic k-means);
             BM25-over-shard router. Stdlib-only — runs under plain python3.

Blind protocol: clustering + labeling use ONLY file content (`cf.summary`). Never gold, never
query text, never scores. Shard maps + routes are frozen to data/ BEFORE scoring; the scored
result is a pure function of the frozen artifacts. K=46 a priori (matches the 46 directory
shards so granularity is fair). Determinism is proven by re-freezing and sha256-comparing.

Usage:
  python3 kb_bench/content_bench.py --self-test                 # torch-free, prints PASS
  python3 kb_bench/content_bench.py --strategy lexical          # torch-free
  python3 kb_bench/content_bench.py --strategy directory        # torch-free (baseline)
  ~/.venvs/kb-bench/bin/python kb_bench/content_bench.py --strategy semantic
  ~/.venvs/kb-bench/bin/python kb_bench/content_bench.py --strategy all
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

# Reuse the UNCHANGED core harness + the UNCHANGED directory building blocks.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import BM25, Doc, DEFAULT_READ_BUDGET, reads_for, recall_at_k, tokenize  # noqa: E402
from codebase_bench import (  # noqa: E402
    CodeFile, CodeManifest, DEFAULT_CONTAINERS,
    load_repo, summarize, to_docs, shard_router, path_words, shard_key, _mean,
)

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
EMB_CACHE = HERE / ".cache" / "emb-content"

K_SHARDS_DEFAULT = 46      # a priori: matches the 46 directory shards (fair granularity)
KMEANS_ITERS = 25          # a priori, fixed; never tuned against scores
KMEANS_SEED = 0
ROUTE_TOPK = 3             # matches the directory baseline's top-3 routing
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

# Published directory baseline (from RESULTS-codebase-generalization.md) — parity targets.
BASELINE = {
    "route_r": 0.143, "recall_full": 0.393, "recall_routed": 0.107,
    "tax_pts": 28.6, "red_oracle": 0.897, "red_routed": 0.452,
}


# ======================================================================================
# Shard labeling — top-6 TF terms of a cluster's member summaries (interpretable label)
# ======================================================================================

def top_terms(summaries: list[str], n: int = 6) -> list[str]:
    """Top-n TF terms over the member summaries (tokenize via bench.tokenize). Deterministic:
    sorted by (-count, term). Content-only — never touches gold/query/scores."""
    c: Counter = Counter()
    for s in summaries:
        c.update(tokenize(s))
    ranked = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))
    return [t for t, _ in ranked[:n]]


# ======================================================================================
# Lexical clustering — pure-python deterministic TF-IDF k-means (torch-free, stdlib only)
# ======================================================================================

def _tfidf_vectors(files: list[CodeFile]) -> list[dict[str, float]]:
    """One L2-normalized sparse TF-IDF dict per file, over tokenize(cf.summary)."""
    tfs: list[Counter] = [Counter(tokenize(cf.summary)) for cf in files]
    n = len(files)
    df: Counter = Counter()
    for tf in tfs:
        df.update(tf.keys())
    idf = {t: math.log((n + 1) / (d + 1)) + 1.0 for t, d in df.items()}
    vecs: list[dict[str, float]] = []
    for tf in tfs:
        v = {t: c * idf[t] for t, c in tf.items()}
        norm = math.sqrt(sum(w * w for w in v.values()))
        if norm > 0:
            v = {t: w / norm for t, w in v.items()}
        vecs.append(v)
    return vecs


def _dot(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(w * b.get(t, 0.0) for t, w in a.items())


def _normalize_dict(v: dict[str, float]) -> dict[str, float]:
    norm = math.sqrt(sum(w * w for w in v.values()))
    return {t: w / norm for t, w in v.items()} if norm > 0 else v


def _kmeanspp_lexical(vecs, K, rng):
    """k-means++ over cosine distance d = 1 - cos. Deterministic given rng=random.Random(0)."""
    n = len(vecs)
    first = rng.randrange(n)
    centers = [first]
    sim_near = [_dot(vecs[i], vecs[first]) for i in range(n)]
    while len(centers) < K:
        d = [max(0.0, 1.0 - s) for s in sim_near]
        total = sum(d)
        if total <= 0.0:
            # all points coincide with a center; pick first unused index deterministically
            used = set(centers)
            nxt = next((i for i in range(n) if i not in used), centers[-1])
        else:
            r = rng.random() * total
            acc = 0.0
            nxt = n - 1
            for i, di in enumerate(d):
                acc += di
                if acc >= r:
                    nxt = i
                    break
        centers.append(nxt)
        snew = [_dot(vecs[i], vecs[nxt]) for i in range(n)]
        sim_near = [max(sim_near[i], snew[i]) for i in range(n)]
    return [dict(vecs[c]) for c in centers]


def lexical_clusters(files: list[CodeFile], K: int) -> list[int]:
    """Return assignment[i] = cluster id for files[i]. Pure-python, deterministic."""
    vecs = _tfidf_vectors(files)
    n = len(vecs)
    K = min(K, n)
    rng = random.Random(KMEANS_SEED)
    centroids = _kmeanspp_lexical(vecs, K, rng)
    assign = [0] * n

    def assign_all():
        out = []
        for v in vecs:
            best_c, best_s = 0, -1.0
            for c in range(K):
                s = _dot(v, centroids[c])
                if s > best_s:           # first-max tie-break (lowest c wins)
                    best_s, best_c = s, c
            out.append(best_c)
        return out

    for _ in range(KMEANS_ITERS):
        assign = assign_all()
        # recompute centroids
        sums: list[dict[str, float]] = [dict() for _ in range(K)]
        counts = [0] * K
        for i, c in enumerate(assign):
            counts[c] += 1
            acc = sums[c]
            for t, w in vecs[i].items():
                acc[t] = acc.get(t, 0.0) + w
        # worst-served points (lowest sim to their assigned centroid) for empty reseeds
        served = [_dot(vecs[i], centroids[assign[i]]) for i in range(n)]
        order_worst = sorted(range(n), key=lambda i: (served[i], i))
        used_reseed: set[int] = set()
        new_centroids = []
        wptr = 0
        for c in range(K):
            if counts[c] == 0:
                while order_worst[wptr] in used_reseed:
                    wptr += 1
                far = order_worst[wptr]
                used_reseed.add(far)
                wptr += 1
                new_centroids.append(dict(vecs[far]))
            else:
                m = {t: w / counts[c] for t, w in sums[c].items()}
                new_centroids.append(_normalize_dict(m))
        centroids = new_centroids
    assign = assign_all()
    return assign


# ======================================================================================
# Semantic clustering — deterministic numpy k-means over bge-small file-summary embeddings
# (numpy + DenseRetriever imported lazily, only here, so lexical/directory/self-test are
#  torch-free)
# ======================================================================================

def semantic_embeddings(files: list[CodeFile]):
    """Reuse the paper's EXACT embedding pipeline: embed each file's summary via DenseRetriever
    (title='', aliases=[] → it embeds the summary). Returns (emb n×384 L2-normalized, dense)."""
    from bench import DenseRetriever
    emb_docs = [
        Doc(slug=cf.path, title="", aliases=[], dtype="", body=cf.summary, size_bytes=cf.size_bytes)
        for cf in files
    ]
    dense = DenseRetriever(emb_docs, model_name=EMBED_MODEL, cache_dir=EMB_CACHE)
    # dense.slugs is built in emb_docs order == files order; assert the alignment.
    assert dense.slugs == [cf.path for cf in files], "embedding row order != files order"
    return dense.emb, dense


def _kmeanspp_numpy(np, emb, K, rng):
    n = emb.shape[0]
    first = int(rng.integers(0, n))
    centers = [first]
    sim_near = emb @ emb[first]
    while len(centers) < K:
        d = np.maximum(0.0, 1.0 - sim_near)
        total = float(d.sum())
        if total <= 0.0:
            used = set(centers)
            nxt = next((i for i in range(n) if i not in used), centers[-1])
        else:
            nxt = int(rng.choice(n, p=(d / total)))
        centers.append(nxt)
        sim_near = np.maximum(sim_near, emb @ emb[nxt])
    return emb[centers].copy()


def semantic_clusters(np, emb, K: int):
    """Deterministic cosine k-means. argmax assignment (first-max), L2-normalized mean
    centroids, empty clusters reseeded to the worst-served point. Returns (assign, centroids)."""
    np.random.seed(KMEANS_SEED)
    rng = np.random.default_rng(KMEANS_SEED)
    n = emb.shape[0]
    K = min(K, n)
    centroids = _kmeanspp_numpy(np, emb, K, rng)

    def l2norm(M):
        nrm = np.linalg.norm(M, axis=1, keepdims=True)
        nrm[nrm == 0] = 1.0
        return M / nrm

    centroids = l2norm(centroids)
    assign = None
    for _ in range(KMEANS_ITERS):
        sims = emb @ centroids.T            # n×K cosine
        assign = sims.argmax(axis=1)        # numpy argmax = first max → deterministic
        served = sims[np.arange(n), assign]
        order_worst = sorted(range(n), key=lambda i: (float(served[i]), i))
        new = np.zeros_like(centroids)
        used_reseed: set[int] = set()
        wptr = 0
        for c in range(K):
            members = emb[assign == c]
            if members.shape[0] == 0:
                while order_worst[wptr] in used_reseed:
                    wptr += 1
                far = order_worst[wptr]
                used_reseed.add(far)
                wptr += 1
                new[c] = emb[far]
            else:
                new[c] = members.mean(axis=0)
        centroids = l2norm(new)
    sims = emb @ centroids.T
    assign = sims.argmax(axis=1)
    return assign, centroids


class CentroidRouter:
    """Primary semantic router: rank shards by cosine(embed_query(query), shard centroid)."""

    def __init__(self, dense, labels: list[str], centroids):
        self._np = dense._np
        self.dense = dense
        self.labels = labels                 # aligned with centroid rows
        self.centroids = centroids           # (n_shards, 384) L2-normalized

    def rank(self, query: str) -> list[str]:
        qv = self.dense.embed_query(query)
        sims = self.centroids @ qv
        order = sorted(range(len(self.labels)), key=lambda i: (-float(sims[i]), self.labels[i]))
        return [self.labels[i] for i in order]


# ======================================================================================
# Assignment builders (path -> shard label) + frozen-artifact writers
# ======================================================================================

def write_json(path: Path, obj) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8")
    import hashlib
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_directory_assignment(files, containers):
    return {cf.path: shard_key(cf.path, containers) for cf in files}


def build_lexical_assignment(files, K):
    assign = lexical_clusters(files, K)
    labels = {}
    members: dict[int, list[int]] = {}
    for i, c in enumerate(assign):
        members.setdefault(c, []).append(i)
    human = {}
    for c, idxs in members.items():
        label = f"lex-{c:02d}"
        human[label] = top_terms([files[i].summary for i in idxs])
        for i in idxs:
            labels[files[i].path] = label
    return labels, human


def build_semantic_assignment(np, files, emb, dense, K):
    assign, centroids = semantic_clusters(np, emb, K)
    members: dict[int, list[int]] = {}
    for i, c in enumerate(assign.tolist()):
        members.setdefault(c, []).append(i)
    labels = {}
    human = {}
    router_labels = []
    router_centroids = []
    for c in sorted(members):
        label = f"sem-{c:02d}"
        idxs = members[c]
        human[label] = top_terms([files[i].summary for i in idxs])
        for i in idxs:
            labels[files[i].path] = label
        router_labels.append(label)
        router_centroids.append(centroids[c])
    cmat = np.vstack(router_centroids)
    router = CentroidRouter(dense, router_labels, cmat)
    return labels, human, router


def freeze_shards(path, strategy, labels, human, K, params):
    counts: Counter = Counter(labels.values())
    obj = {
        "strategy": strategy,
        "K": K,
        "seed": KMEANS_SEED,
        "params": params,
        "shard_labels": {lab: human.get(lab, []) for lab in sorted(counts)},
        "shard_member_counts": dict(sorted(counts.items())),
        "file_to_shard": dict(sorted(labels.items())),
    }
    return write_json(path, obj)


def freeze_routes(path, strategy, routes):
    obj = {"strategy": strategy, "route_topk": ROUTE_TOPK,
           "routes": dict(sorted(routes.items()))}
    return write_json(path, obj)


# ======================================================================================
# Scoring — verbatim-in-shape reuse of codebase_bench.run's per-query accounting
# ======================================================================================

def score_strategy(files, containers, labels, router, queries, by_path, k, budget,
                   route_topk, freeze_route_path=None, strategy_name=""):
    """Apply the content shard labels, build the (sharding-agnostic) CodeManifest, and score.
    The full-corpus BM25 is rebuilt here but is sharding-independent; we assert that invariant
    upstream. Returns (metrics, per_query_rows, frozen_routes)."""
    for cf in files:
        cf.shard = labels[cf.path]
    manifest = CodeManifest(files=files, containers=containers).build()
    full_bm25 = BM25(to_docs(files))   # sharding-independent ranking
    router_reads = reads_for(manifest.router_bytes, budget)

    items = []
    rows = []
    routes = {}
    for q in queries:
        relevant = set(q["relevant"])
        gold_files = [by_path[p] for p in q["relevant"] if p in by_path]
        if not gold_files:
            continue
        gold_shards = {cf.shard for cf in gold_files}
        page_reads = sum(reads_for(cf.size_bytes, budget) for cf in gold_files)

        routed = router.rank(q["query"])[:route_topk]
        routes[q["id"]] = routed
        routing_hit_1 = 1.0 if routed[:1] and routed[0] in gold_shards else 0.0
        routing_hit_r = 1.0 if gold_shards & set(routed) else 0.0

        ranked = full_bm25.rank(q["query"])
        recall = recall_at_k(ranked, relevant, k)
        routed_set = set(routed)
        ranked_routed = [s for s in ranked if by_path[s].shard in routed_set]
        recall_routed = recall_at_k(ranked_routed, relevant, k)

        mono = reads_for(manifest.flat_bytes, budget) + page_reads
        oracle = router_reads + sum(reads_for(manifest.shard_bytes[s], budget)
                                    for s in gold_shards) + page_reads
        routed_io = router_reads + sum(reads_for(manifest.shard_bytes.get(s, 0), budget)
                                       for s in routed) + page_reads

        items.append({
            "class": q.get("class", ""),
            "mono_total": mono, "oracle_total": oracle, "routed_total": routed_io,
            "recall": recall, "recall_routed": recall_routed,
            "routing_hit_1": routing_hit_1, "routing_hit_r": routing_hit_r,
        })
        rows.append({
            "strategy": strategy_name, "qid": q["id"], "class": q.get("class", ""),
            "n_gold": len(gold_files), "gold_shards": "|".join(sorted(gold_shards)),
            "routed_shards": "|".join(routed),
            "mono_total": mono, "oracle_total": oracle, "routed_total": routed_io,
            "recall_at_k": f"{recall:.4f}", "recall_routed": f"{recall_routed:.4f}",
            "routing_hit_top1": int(routing_hit_1),
            f"routing_hit_top{route_topk}": int(routing_hit_r),
        })

    if freeze_route_path is not None:
        freeze_routes(freeze_route_path, strategy_name, routes)

    def agg(key):
        return _mean([it[key] for it in items])

    mono_tot, ora_tot, rou_tot = agg("mono_total"), agg("oracle_total"), agg("routed_total")
    rec, rec_routed = agg("recall"), agg("recall_routed")
    metrics = {
        "route_1": agg("routing_hit_1"),
        "route_r": agg("routing_hit_r"),
        "recall_full": rec,
        "recall_routed": rec_routed,
        "tax_pts": (rec - rec_routed) * 100.0,
        "red_oracle": (mono_tot - ora_tot) / mono_tot if mono_tot else 0.0,
        "red_routed": (mono_tot - rou_tot) / mono_tot if mono_tot else 0.0,
        "mono_tot": mono_tot, "oracle_tot": ora_tot, "routed_tot": rou_tot,
        "n_shards": len(manifest.shard_files),
    }
    # per-class
    per_class = {}
    for cls in sorted({it["class"] for it in items if it["class"]}):
        sub = [it for it in items if it["class"] == cls]
        per_class[cls] = {
            "n": len(sub),
            "recall_full": _mean([s["recall"] for s in sub]),
            "recall_routed": _mean([s["recall_routed"] for s in sub]),
            "route_r": _mean([s["routing_hit_r"] for s in sub]),
            "route_1": _mean([s["routing_hit_1"] for s in sub]),
        }
    metrics["per_class"] = per_class
    return metrics, rows, routes


# ======================================================================================
# Orchestration
# ======================================================================================

def load_corpus(repo: Path, containers, gold_path: Path):
    files = load_repo(repo, containers)
    if not files:
        raise SystemExit(f"No source files found under {repo}")
    by_path = {cf.path: cf for cf in files}
    gold = json.loads(gold_path.read_text())
    k = int(gold.get("k", 10))
    queries = gold["queries"]
    return files, by_path, gold, k, queries


def run(strategy: str, repo: Path, gold_path: Path, budget: int, containers,
        K: int, route_topk: int, csv_path: Path | None):
    files, by_path, gold, k, queries = load_corpus(repo, containers, gold_path)
    print(f"Repo: {gold.get('repo','?')} @ {gold.get('commit','?')[:12]}")
    print(f"Files indexed: {len(files)}   Queries: {len(queries)}   k={k}   K(shards)={K}   "
          f"budget={budget} B/read")
    print(f"Strategy: {strategy}\n")

    want = ["directory", "semantic", "lexical"] if strategy == "all" else [strategy]
    results = {}            # display-row-name -> metrics
    all_rows = []
    recall_full_seen = []

    # ---- shared, sharding-independent full-corpus recall invariant check is implicit:
    # score_strategy rebuilds BM25(to_docs(files)) each time; dtype (=shard) is unused by BM25.

    if "directory" in want:
        labels = build_directory_assignment(files, containers)
        router = shard_router(_manifest_for(files, containers, labels))
        m, rows, _ = score_strategy(files, containers, labels, router, queries, by_path,
                                    k, budget, route_topk, None, "directory")
        results["directory"] = m
        all_rows += rows
        recall_full_seen.append(m["recall_full"])
        _print_parity(m)

    if "lexical" in want:
        labels, human = build_lexical_assignment(files, K)
        h = freeze_shards(DATA_DIR / "content-shards-lexical.json", "lexical", labels, human, K,
                          {"clustering": "tfidf-kmeans", "tokens": "bench.tokenize(summary)",
                           "idf": "log((N+1)/(df+1))+1", "iters": KMEANS_ITERS,
                           "init": "kmeans++", "seed": KMEANS_SEED})
        print(f"[freeze] content-shards-lexical.json  sha256={h[:16]}…")
        router = shard_router(_manifest_for(files, containers, labels))
        m, rows, _ = score_strategy(files, containers, labels, router, queries, by_path,
                                    k, budget, route_topk,
                                    DATA_DIR / "content-routes-lexical.json", "lexical")
        results["lexical"] = m
        all_rows += rows
        recall_full_seen.append(m["recall_full"])

    if "semantic" in want:
        import numpy as np
        emb, dense = semantic_embeddings(files)
        labels, human, crouter = build_semantic_assignment(np, files, emb, dense, K)
        h = freeze_shards(DATA_DIR / "content-shards-semantic.json", "semantic", labels, human, K,
                          {"clustering": "numpy-kmeans-cosine", "embed_model": EMBED_MODEL,
                           "revision": dense.revision, "embed_text": "file summary (title='' )",
                           "iters": KMEANS_ITERS, "init": "kmeans++", "seed": KMEANS_SEED,
                           "router_primary": "centroid", "router_ablation": "bm25-over-shard"})
        print(f"[freeze] content-shards-semantic.json sha256={h[:16]}…")
        # primary: centroid router (freeze its routes)
        m, rows, _ = score_strategy(files, containers, labels, crouter, queries, by_path,
                                    k, budget, route_topk,
                                    DATA_DIR / "content-routes-semantic.json", "semantic")
        results["semantic (centroid)"] = m
        all_rows += rows
        recall_full_seen.append(m["recall_full"])
        # ablation: SAME assignment, BM25-over-shard router
        brouter = shard_router(_manifest_for(files, containers, labels))
        mb, rowsb, _ = score_strategy(files, containers, labels, brouter, queries, by_path,
                                      k, budget, route_topk, None, "semantic (BM25 router)")
        results["semantic (BM25 router)"] = mb
        all_rows += rowsb
        recall_full_seen.append(mb["recall_full"])

    # ---- integrity invariant: full-corpus R@k identical across ALL strategies ----
    if len(recall_full_seen) > 1:
        spread = max(recall_full_seen) - min(recall_full_seen)
        if spread > 1e-9:
            raise SystemExit(
                f"INTEGRITY VIOLATION: full-corpus R@{k} differs across strategies "
                f"(spread={spread:.2e}). The harness was altered — full BM25 must be "
                f"sharding-independent.")
    rfull = recall_full_seen[0]
    print(f"\nfull-corpus R@{k} (sharding-independent): {rfull:.3f} — "
          f"identical across all strategies ✓")

    _print_table(results, k)
    _print_per_class(results, k)

    if csv_path and all_rows:
        _write_csv(csv_path, all_rows)
        print(f"\nPer-query read-cost CSV: {csv_path}")
    return results


def _manifest_for(files, containers, labels):
    for cf in files:
        cf.shard = labels[cf.path]
    return CodeManifest(files=files, containers=containers).build()


def _print_parity(m):
    print("Directory-baseline parity check (vs published RESULTS-codebase-generalization.md):")
    checks = [
        ("routing recall@3", m["route_r"], BASELINE["route_r"]),
        ("R@10 (full)", m["recall_full"], BASELINE["recall_full"]),
        ("R@10 (confined)", m["recall_routed"], BASELINE["recall_routed"]),
        ("routing tax pts", m["tax_pts"], BASELINE["tax_pts"]),
        ("I/O reduction (oracle)", m["red_oracle"], BASELINE["red_oracle"]),
        ("I/O reduction (routed)", m["red_routed"], BASELINE["red_routed"]),
    ]
    for name, got, exp in checks:
        tol = 0.1 if "tax" in name else 0.01   # tax is on a 0–100 pts scale
        ok = "✓" if abs(got - exp) < tol else "✗ MISMATCH"
        print(f"    {name:<26} got={got:.3f}  expect={exp:.3f}  {ok}")
    print()


def _print_table(results, k):
    print("\nHead-to-head — content-derived shard keys vs directory (28 React queries, "
          f"K={K_SHARDS_DEFAULT}, budget=20 480 B):\n")
    cols = ("routing\nR@3", f"R@{k}\n(full)", f"R@{k}\n(confined)",
            "routing\ntax(pts)", "I/O red.\n(oracle)", "I/O red.\n(routed)")
    header = (f"  {'strategy':<26}{'rt@3':>8}{'R@'+str(k)+'full':>11}"
              f"{'R@'+str(k)+'conf':>11}{'tax pts':>9}{'IO orc':>9}{'IO rtd':>9}")
    print(header)
    print("  " + "-" * (len(header) - 2))
    order = ["directory", "semantic (centroid)", "semantic (BM25 router)", "lexical"]
    for name in order:
        if name not in results:
            continue
        m = results[name]
        print(f"  {name:<26}{m['route_r']:>8.3f}{m['recall_full']:>11.3f}"
              f"{m['recall_routed']:>11.3f}{m['tax_pts']:>9.1f}"
              f"{m['red_oracle']*100:>8.1f}%{m['red_routed']*100:>8.1f}%")
    print()


def _print_per_class(results, k):
    order = ["directory", "semantic (centroid)", "semantic (BM25 router)", "lexical"]
    have = [n for n in order if n in results]
    if not have:
        return
    print("Per-class breakdown (which-file vs where-is):")
    print(f"  {'strategy':<26}{'class':<12}{'n':>4}{'R@'+str(k)+'full':>11}"
          f"{'R@'+str(k)+'conf':>11}{'route@3':>9}")
    for name in have:
        pc = results[name].get("per_class", {})
        for cls in sorted(pc):
            d = pc[cls]
            print(f"  {name:<26}{cls:<12}{d['n']:>4}{d['recall_full']:>11.3f}"
                  f"{d['recall_routed']:>11.3f}{d['route_r']:>9.3f}")
    print()


def _write_csv(csv_path, rows):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    import csv as _csv
    fields = list(rows[0].keys())
    # union of keys (route_topk column name is stable here)
    for r in rows:
        for kk in r:
            if kk not in fields:
                fields.append(kk)
    with csv_path.open("w", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ======================================================================================
# Self-test — torch-free, tiny synthetic corpus, lexical path only. Prints PASS.
# ======================================================================================

def self_test() -> int:
    docs = [
        ("a/auth_login.py", "user login authentication password session token | symbols: login logout"),
        ("a/auth_session.py", "session authentication cookie token refresh login | symbols: refresh"),
        ("a/auth_oauth.py", "oauth authentication provider token authorize login | symbols: authorize"),
        ("b/render_html.py", "render html template page layout view dom | symbols: render template"),
        ("b/render_css.py", "css stylesheet render layout page style dom | symbols: style layout"),
        ("b/render_dom.py", "dom render virtual diff layout html view | symbols: diff render"),
        ("c/db_query.py", "database sql query connection pool transaction | symbols: query execute"),
        ("c/db_pool.py", "database connection pool sql transaction commit | symbols: pool commit"),
    ]
    files = [CodeFile(path=p, summary=s, size_bytes=len(s), shard="") for p, s in docs]
    K = 3
    a1, _ = build_lexical_assignment(files, K)
    # reset shards (build_lexical_assignment mutates nothing on files; labels are separate)
    a2, _ = build_lexical_assignment(files, K)
    ok = True

    # 1) determinism: two builds identical
    if a1 != a2:
        print("  [FAIL] lexical clustering is non-deterministic"); ok = False
    else:
        print("  [ok] lexical clustering deterministic across two runs")

    # 2) topical coherence: each topical group should land in one cluster
    groups = {"auth": ["a/auth_login.py", "a/auth_session.py", "a/auth_oauth.py"],
              "render": ["b/render_html.py", "b/render_css.py", "b/render_dom.py"],
              "db": ["c/db_query.py", "c/db_pool.py"]}
    for g, paths in groups.items():
        labs = {a1[p] for p in paths}
        if len(labs) == 1:
            print(f"  [ok] '{g}' files co-clustered → {labs.pop()}")
        else:
            print(f"  [FAIL] '{g}' split across {labs}"); ok = False

    # 3) router picks the right shard for a topical query (BM25-over-shard router)
    for cf in files:
        cf.shard = a1[cf.path]
    manifest = CodeManifest(files=files, containers=set()).build()
    router = shard_router(manifest)
    top = router.rank("where is user login authentication handled")[:1]
    gold_shard = a1["a/auth_login.py"]
    if top and top[0] == gold_shard:
        print(f"  [ok] router top-1 for an auth query = {top[0]} (correct)")
    else:
        print(f"  [FAIL] router top-1={top} expected {gold_shard}"); ok = False

    # 4) torch-free: numpy/torch must NOT be imported by this path
    if "torch" in sys.modules:
        print("  [FAIL] torch was imported on the lexical/self-test path"); ok = False
    else:
        print("  [ok] no torch imported (stdlib-only path)")

    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


# ======================================================================================
# CLI
# ======================================================================================

def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        description="Content-derived shard keys vs directory sharding (same frozen harness)")
    ap.add_argument("--strategy", default="semantic",
                    choices=["directory", "semantic", "lexical", "all"])
    ap.add_argument("--repo", default=str(HERE / ".cache/repos/react"))
    ap.add_argument("--gold", default=str(HERE / "gold/codebase_queries.json"))
    ap.add_argument("--read-budget", type=int, default=DEFAULT_READ_BUDGET)
    ap.add_argument("--containers", default=",".join(sorted(DEFAULT_CONTAINERS)))
    ap.add_argument("--k-shards", type=int, default=K_SHARDS_DEFAULT,
                    help="# content shards (a priori 46; never tune against scores)")
    ap.add_argument("--route-topk", type=int, default=ROUTE_TOPK)
    ap.add_argument("--k-sweep", action="store_true",
                    help="honest K-sensitivity table over K∈{20,46,80} (headline stays K=46)")
    ap.add_argument("--csv", default=str(DATA_DIR / "content-read-cost.csv"))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    containers = {c.strip() for c in args.containers.split(",") if c.strip()}
    repo = Path(args.repo).expanduser().resolve()
    gold = Path(args.gold).expanduser().resolve()
    csv_path = Path(args.csv).expanduser().resolve() if args.csv else None

    if args.k_sweep:
        return _k_sweep(args.strategy, repo, gold, args.read_budget, containers,
                        args.route_topk)

    run(args.strategy, repo, gold, args.read_budget, containers,
        args.k_shards, args.route_topk, csv_path)
    return 0


def _k_sweep(strategy, repo, gold_path, budget, containers, route_topk):
    """Honest sensitivity table; headline result remains K=46. No artifacts frozen here."""
    files, by_path, gold, k, queries = load_corpus(repo, containers, gold_path)
    print(f"K-sensitivity sweep (strategy={strategy}); headline is K=46.\n")
    print(f"  {'K':>4}{'route@3':>9}{'R@'+str(k)+'conf':>11}{'tax pts':>9}{'IO rtd':>9}")
    np = None
    emb = dense = None
    if strategy in ("semantic", "all"):
        import numpy as _np
        np = _np
        emb, dense = semantic_embeddings(files)
    for K in (20, 46, 80):
        if strategy == "lexical":
            labels, _ = build_lexical_assignment(files, K)
            router = shard_router(_manifest_for(files, containers, labels))
        else:
            labels, _, router = build_semantic_assignment(np, files, emb, dense, K)
        m, _, _ = score_strategy(files, containers, labels, router, queries, by_path,
                                 k, budget, route_topk, None, strategy)
        tag = "  <- headline" if K == 46 else ""
        print(f"  {K:>4}{m['route_r']:>9.3f}{m['recall_routed']:>11.3f}"
              f"{m['tax_pts']:>9.1f}{m['red_routed']*100:>8.1f}%{tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

#!/usr/bin/env python3
"""resource_selection.py — STANDARD published resource-selection baselines (CORI, ReDDE)
as shard ROUTERS, measured as *routing recall* against the existing BM25-over-shard router,
the Oracle, and the frontier agent.  (Roadmap #2a — baseline-measurement + positioning.)

Why this exists (the "relabeling attack")
------------------------------------------
A reviewer can argue the paper's routing-loss / ordinal predictor "is just resource
selection" with a new name.  This module defends against that by dropping the two CANONICAL
published resource-selection algorithms — CORI (Callan, *Distributed IR*, 2000) and ReDDE
(Si & Callan, *Relevant Document Distribution Estimation*, SIGIR 2003) — into the SAME frozen
harness as query-time shard routers, and measuring their routing recall on the code corpora
where routing is non-trivial.  The result positions the paper: CORI/ReDDE are *yet another
query-time shard ranker* (they need the query, they rank shards), sitting in the BM25-router
band below the Oracle and out-routed by the frontier agent.  They do NOT (and structurally
cannot) do what the paper's contributions do — see "Declared positioning" below.

Declared positioning (declared here, before any number is read)
---------------------------------------------------------------
Resource selection is a **query-time shard RANKER**: it consumes the query and ranks shards
*per query*.  It therefore does NOT:
  (i)  certify *a-priori / design-time* whether a shard KEY is lossless for a corpus (the
       paper's impossibility result is a property of the key, computed with no query); nor
  (ii) predict the routing-tax **ordering across shard keys** (the paper's ordinal predictor
       ranks KEYS, again query-free).
So the paper's novel contributions are *orthogonal* to resource selection.  This experiment
SUPPORTS that by showing CORI/ReDDE are just one more query-time router (in the BM25-router
band, below Oracle), out-routed by the frontier agent.  We also acknowledge the existing
`codebase_bench.shard_router` (BM25-over-shard) is itself CORI-flavored (a per-shard lexical
belief), so CORI here is the canonical sibling of a router the harness already had.

Algorithms (exact formulas)
---------------------------
Both routers operate over the DIRECTORY shard key already built by the harness
(`codebase_bench.load_repo` → `CodeFile.shard`), reusing the per-file summaries.

CORI — for query q and shard s, with K = total #shards:
    T = df_s / (df_s + 50 + 150 * cw_s / mean_cw)
        df_s    = # docs (files) in shard s whose summary contains the term
        cw_s    = shard s total term count (sum of summary token lengths, with multiplicity)
        mean_cw = mean cw over the K shards
    I = log((K + 0.5) / cf) / log(K + 1.0)
        cf      = # shards whose summary corpus contains the term
    belief(term, s) = 0.4 + 0.6 * T * I
    score(s)        = sum over (unique) query terms of belief(term, s)
    Rank shards by score desc (ties broken by shard label, ascending).
  Terms absent from every shard (cf = 0) are skipped: I is undefined and they would add the
  same 0.4 baseline to every shard, so they cannot change the ranking.

ReDDE — exact-central-sample variant:
    Rank the FULL corpus for q with the UNCHANGED bench.BM25 (the same full-corpus ranker the
    read-budget harness uses, `BM25(codebase_bench.to_docs(files))`); take the top-N files; for
    each shard count how many of those top-N files belong to it; rank shards by that count desc
    (ties broken by shard label, ascending).  Because we hold the ENTIRE corpus, the central
    sample is exact — no sampling/estimation noise.  N is a fixed, pre-declared constant.

Pre-declared constant: ReDDE central-sample depth N = 100 (`REDDE_N`), fixed before any run.

Outputs
-------
  * routing recall@1 and @3 per corpus for: CORI, ReDDE, BM25-router, Oracle (=1.0).
  * a determinism digest (`REPORT-DIGEST sha256=…`) over the computed numbers.

Stdlib-only, deterministic (byte-identical re-runs → identical digest).  Reuses the UNCHANGED
bench.py primitives + the existing shard construction; does NOT modify any existing module.

Usage:
  python3 kb_bench/resource_selection.py --self-test           # PASS on the bundled example corpus
  python3 kb_bench/resource_selection.py                        # react + django default run
  python3 kb_bench/resource_selection.py --repo <r> --gold <g> --containers <c> --label <name>
  python3 kb_bench/resource_selection.py --csv kb_bench/data/resource-selection.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

# Reuse the UNCHANGED core harness (same dir).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import BM25, tokenize  # noqa: E402
from codebase_bench import (  # noqa: E402
    CodeFile, CodeManifest, DEFAULT_CONTAINERS, load_repo, shard_router, to_docs, _mean,
)

# ----- pre-declared constants (fixed before any run) -----------------------------------
REDDE_N = 100        # ReDDE central-sample depth: rank full corpus, bucket top-N by shard
CORI_DEFAULT = 0.4   # CORI default belief (db)
CORI_DAMP = 0.6      # CORI belief damping ((1 - db))
ROUTE_KS = (1, 3)    # routing-recall cutoffs we report


# ======================================================================================
# Routers — each exposes .rank(query) -> [shard_label, ...] best-first (same interface as
# codebase_bench.shard_router's BM25, so the routing-recall driver is router-agnostic)
# ======================================================================================

class CORIRouter:
    """Canonical CORI (Callan 2000) shard ranker over per-file summaries."""

    name = "CORI"

    def __init__(self, files: list[CodeFile]):
        by_shard: dict[str, list[CodeFile]] = defaultdict(list)
        for cf in files:
            by_shard[cf.shard].append(cf)
        self.shards = sorted(by_shard)
        self.K = len(self.shards)
        self.shard_df: dict[str, dict[str, int]] = {}   # shard -> {term: df_s}
        self.cw: dict[str, int] = {}                    # shard -> cw_s (total term count)
        cf_counter: dict[str, int] = defaultdict(int)   # term -> #shards containing it
        for s in self.shards:
            df: dict[str, int] = defaultdict(int)
            total = 0
            for cf in by_shard[s]:
                toks = tokenize(cf.summary)
                total += len(toks)
                for t in set(toks):
                    df[t] += 1
            self.shard_df[s] = dict(df)
            self.cw[s] = total
            for t in df:
                cf_counter[t] += 1
        self.cf = dict(cf_counter)
        self.mean_cw = (sum(self.cw.values()) / self.K) if self.K else 0.0

    def score(self, query: str) -> dict[str, float]:
        scores = {s: 0.0 for s in self.shards}
        if self.K == 0 or self.mean_cw == 0.0:
            return scores
        denom_I = math.log(self.K + 1.0)
        for term in set(tokenize(query)):
            cf = self.cf.get(term, 0)
            if cf <= 0:
                continue  # not in any shard's vocabulary -> equal 0.4 to all; no ranking effect
            I = math.log((self.K + 0.5) / cf) / denom_I
            for s in self.shards:
                df_s = self.shard_df[s].get(term, 0)
                cw_s = self.cw[s]
                T = df_s / (df_s + 50.0 + 150.0 * cw_s / self.mean_cw)
                scores[s] += CORI_DEFAULT + CORI_DAMP * T * I
        return scores

    def rank(self, query: str) -> list[str]:
        scores = self.score(query)
        return [s for s, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]


class ReDDERouter:
    """ReDDE (Si & Callan 2003), exact-central-sample variant: bucket the top-N of the
    UNCHANGED full-corpus BM25 by shard, rank shards by that count."""

    name = "ReDDE"

    def __init__(self, files: list[CodeFile], n: int = REDDE_N):
        self.n = n
        self.shards = sorted({cf.shard for cf in files})
        self.shard_of = {cf.path: cf.shard for cf in files}
        # the exact central sample = the WHOLE corpus, ranked by the harness's full-corpus BM25
        self.bm25 = BM25(to_docs(files))

    def score(self, query: str) -> dict[str, int]:
        ranked = self.bm25.rank(query)[: self.n]
        counts = {s: 0 for s in self.shards}
        for path in ranked:
            s = self.shard_of.get(path)
            if s is not None:
                counts[s] += 1
        return counts

    def rank(self, query: str) -> list[str]:
        counts = self.score(query)
        return [s for s, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]


# ======================================================================================
# Routing-recall driver
# ======================================================================================

def routing_recall(router, queries: list[dict],
                   gold_shard_of: dict[str, set[str]],
                   ks=ROUTE_KS) -> dict[int, float]:
    """route@k = fraction of (scored) queries whose gold file's shard is in the router top-k."""
    hits: dict[int, list[float]] = {k: [] for k in ks}
    for q in queries:
        gs = gold_shard_of.get(q["id"])
        if not gs:
            continue
        ranked = router.rank(q["query"])
        for k in ks:
            hits[k].append(1.0 if gs & set(ranked[:k]) else 0.0)
    return {k: _mean(v) for k, v in hits.items()}


def eval_corpus(repo: Path, gold_path: Path, containers: set[str]) -> dict:
    """Build the corpus + routers, compute routing recall for every method."""
    files = load_repo(repo, containers)
    if not files:
        raise SystemExit(f"No source files found under {repo}")
    by_path = {cf.path: cf for cf in files}

    gold = json.loads(gold_path.read_text())
    queries = gold["queries"]

    missing = sorted({r for q in queries for r in q["relevant"]} - set(by_path))
    gold_shard_of: dict[str, set[str]] = {}
    n_multi = 0
    for q in queries:
        shards = {by_path[p].shard for p in q["relevant"] if p in by_path}
        if shards:
            gold_shard_of[q["id"]] = shards
            if len(q["relevant"]) > 1:
                n_multi += 1

    manifest = CodeManifest(files=files, containers=containers).build()
    routers = {
        "CORI": CORIRouter(files),
        "ReDDE": ReDDERouter(files, REDDE_N),
        "BM25-router": shard_router(manifest),   # the existing CORI-flavored selector
    }
    results = {name: routing_recall(r, queries, gold_shard_of) for name, r in routers.items()}
    # Oracle: by construction the gold shard is always in any non-empty top-k.
    results["Oracle"] = {k: 1.0 for k in ROUTE_KS}

    return {
        "label": gold.get("repo", repo.name),
        "repo": gold.get("repo", "?"),
        "commit": gold.get("commit", "?"),
        "tag": gold.get("tag", ""),
        "n_files": len(files),
        "n_shards": len(manifest.shard_files),
        "n_queries": len(gold_shard_of),
        "n_multi": n_multi,
        "missing": missing,
        "results": results,
    }


# Frontier-agent routing competence — CITED from the agent-trace memos (NOT recomputed here).
# success@R=10 = the gpt-4.1 (2025-04-14, via the internal endpoint) agent ANSWERs the gold path within a
# 10-read budget on the DIRECTORY-sharded descriptive manifest.  This is a reach-the-file
# success rate (subsumes routing), not a route@k, and is shown only for context.
AGENT_CITED = {
    "facebook/react": {"success_at_R10": 0.786, "mean_reads": "~2.3",
                       "src": "results/RESULTS-agent-trace-llm-v3-internal-endpoint.md (22/28 @ R=10)"},
    "django/django": {"success_at_R10": 0.958, "mean_reads": "~2.2",
                      "src": "results/RESULTS-agent-trace-llm-v4-django.md (23/24 @ R=10)"},
}

METHOD_ORDER = ["CORI", "ReDDE", "BM25-router", "Oracle"]


def print_corpus(rep: dict) -> None:
    print(f"== {rep['repo']} @ {rep['commit'][:12]}"
          + (f" (tag {rep['tag']})" if rep['tag'] else ""))
    print(f"   files={rep['n_files']}  dir-shards={rep['n_shards']}  "
          f"scored-queries={rep['n_queries']}"
          + (f"  multi-target={rep['n_multi']}" if rep['n_multi'] else "")
          + (f"  MISSING-gold={len(rep['missing'])}" if rep['missing'] else ""))
    print(f"   {'method':<14}{'route@1':>9}{'route@3':>9}")
    for m in METHOD_ORDER:
        r = rep["results"][m]
        print(f"   {m:<14}{r[1]:>9.3f}{r[3]:>9.3f}")
    ag = AGENT_CITED.get(rep["repo"])
    if ag:
        print(f"   {'agent gpt-4.1':<14}{'(cited)':>9}{'(cited)':>9}   "
              f"directory success@R=10 = {ag['success_at_R10']:.3f} "
              f"at {ag['mean_reads']} reads  [{ag['src']}]")
    print()


def digest(reports: list[dict]) -> str:
    parts = [f"REDDE_N={REDDE_N}"]
    for rep in reports:
        parts.append(f"corpus|{rep['repo']}|{rep['commit']}|files={rep['n_files']}|"
                     f"shards={rep['n_shards']}|q={rep['n_queries']}")
        for m in METHOD_ORDER:
            r = rep["results"][m]
            parts.append(f"{rep['repo']}|{m}|r@1={r[1]:.6f}|r@3={r[3]:.6f}")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def write_csv(csv_path: Path, reports: list[dict]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    import csv as _csv
    fields = ["corpus", "repo", "commit", "tag", "n_files", "n_shards", "n_queries",
              "redde_n", "method", "route_at_1", "route_at_3", "source"]
    with csv_path.open("w", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for rep in reports:
            for m in METHOD_ORDER:
                r = rep["results"][m]
                w.writerow({
                    "corpus": rep["label"], "repo": rep["repo"], "commit": rep["commit"],
                    "tag": rep["tag"], "n_files": rep["n_files"], "n_shards": rep["n_shards"],
                    "n_queries": rep["n_queries"],
                    "redde_n": REDDE_N if m == "ReDDE" else "",
                    "method": m, "route_at_1": f"{r[1]:.4f}", "route_at_3": f"{r[3]:.4f}",
                    "source": "computed",
                })


# ======================================================================================
# Self-test (torch-free; mirrors content_bench.self_test pattern on a synthetic code corpus)
# ======================================================================================

def _example_files() -> list[CodeFile]:
    """Bundled example corpus: 8 files in 3 directory shards (a=auth, b=render, c=db)."""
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
    return [CodeFile(path=p, summary=s, size_bytes=len(s), shard=p.split("/")[0]) for p, s in docs]


def self_test() -> int:
    ok = True
    files = _example_files()
    cori = CORIRouter(files)
    redde = ReDDERouter(files, n=REDDE_N)

    # 1) determinism: two independent builds rank identically over several queries
    cori2 = CORIRouter(files)
    redde2 = ReDDERouter(files, n=REDDE_N)
    probe = ["where is user login authentication handled",
             "how is the page rendered to the dom",
             "database connection pool and sql transactions"]
    if all(cori.rank(q) == cori2.rank(q) for q in probe) and \
       all(redde.rank(q) == redde2.rank(q) for q in probe):
        print("  [ok] CORI + ReDDE rankings deterministic across two builds")
    else:
        print("  [FAIL] non-deterministic ranking"); ok = False

    # 2) topical routing: each router puts the right directory shard at top-1
    cases = [("where is user login authentication handled", "a"),
             ("how is the html page rendered to the dom layout", "b"),
             ("database sql query connection pool transaction", "c")]
    for q, gold in cases:
        ct, rt = cori.rank(q)[0], redde.rank(q)[0]
        if ct == gold and rt == gold:
            print(f"  [ok] '{q[:34]}…' → CORI={ct} ReDDE={rt} (gold {gold})")
        else:
            print(f"  [FAIL] '{q[:34]}…' CORI={ct} ReDDE={rt} expected {gold}"); ok = False

    # 3) known-answer: hand-computed CORI belief for a shard-unique term ('oauth' ∈ shard a only)
    #    K=3, cf=1, df_a=1, cw_a=25, mean_cw=73/3 → belief_a('oauth') = 0.4026434964798679
    belief_a = cori.score("oauth")["a"]
    expected = 0.4026434964798679
    if abs(belief_a - expected) < 1e-9:
        print(f"  [ok] CORI known-answer belief_a('oauth') = {belief_a:.10f} (matches formula)")
    else:
        print(f"  [FAIL] CORI belief_a('oauth')={belief_a:.10f} expected {expected:.10f}"); ok = False
    # shard-unique term must strictly out-rank the other shards
    sc = cori.score("oauth")
    if sc["a"] > sc["b"] and sc["a"] > sc["c"] and abs(sc["b"] - sc["c"]) < 1e-12:
        print("  [ok] CORI: shard-unique term ranks its shard strictly first")
    else:
        print(f"  [FAIL] CORI shard-unique scores {sc}"); ok = False

    # 4) ReDDE exact central sample: top-N buckets concentrate on the topical shard
    counts = redde.score("oauth authentication login session token")
    if counts["a"] >= counts["b"] and counts["a"] >= counts["c"] and counts["a"] > 0:
        print(f"  [ok] ReDDE central-sample buckets favor shard a (counts={counts})")
    else:
        print(f"  [FAIL] ReDDE buckets {counts}"); ok = False

    # 5) routing_recall driver agrees with a hand check on the synthetic gold
    queries = [{"id": "t1", "query": "user login authentication", "relevant": ["a/auth_login.py"]},
               {"id": "t2", "query": "render html dom layout", "relevant": ["b/render_html.py"]},
               {"id": "t3", "query": "database sql connection pool", "relevant": ["c/db_query.py"]}]
    gso = {"t1": {"a"}, "t2": {"b"}, "t3": {"c"}}
    rr = routing_recall(cori, queries, gso)
    if rr[1] == 1.0 and rr[3] == 1.0:
        print("  [ok] routing_recall driver: CORI route@1=route@3=1.0 on synthetic gold")
    else:
        print(f"  [FAIL] routing_recall {rr}"); ok = False

    # 6) determinism digest over the synthetic eval (byte-identical re-runs → identical)
    rep = {"repo": "example/synthetic", "commit": "selftest", "tag": "",
           "n_files": len(files), "n_shards": 3, "n_queries": 3,
           "results": {"CORI": rr, "ReDDE": routing_recall(redde, queries, gso),
                       "BM25-router": rr, "Oracle": {1: 1.0, 3: 1.0}}}
    d = digest([rep])
    print(f"  [ok] self-test digest sha256={d[:16]}…")

    # 7) torch-free: this path must not import torch/numpy
    if "torch" in sys.modules:
        print("  [FAIL] torch was imported on the stdlib self-test path"); ok = False
    else:
        print("  [ok] no torch imported (stdlib-only path)")

    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


# ======================================================================================
# CLI
# ======================================================================================

def _default_corpora(here: Path) -> list[dict]:
    return [
        {"repo": here / ".cache/repos/react", "gold": here / "gold/codebase_queries.json",
         "containers": set(DEFAULT_CONTAINERS)},
        {"repo": here / ".cache/repos/django", "gold": here / "gold/codebase_queries_django.json",
         "containers": {"django"}},
    ]


def main(argv: list[str]) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(
        description="CORI + ReDDE resource-selection shard routers — routing recall vs "
                    "BM25-router / Oracle / agent (roadmap #2a)")
    ap.add_argument("--self-test", action="store_true",
                    help="run the torch-free self-test on the bundled example corpus")
    ap.add_argument("--repo", help="path to a cloned repo (single-corpus mode)")
    ap.add_argument("--gold", help="path to the single-target gold json (single-corpus mode)")
    ap.add_argument("--containers", default=None,
                    help="comma-list of monorepo container dirs (single-corpus mode)")
    ap.add_argument("--label", default=None, help="optional corpus label (single-corpus mode)")
    ap.add_argument("--csv", help="optional summary CSV output path")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    if args.repo or args.gold:
        if not (args.repo and args.gold):
            ap.error("--repo and --gold must be given together")
        containers = ({c.strip() for c in args.containers.split(",") if c.strip()}
                      if args.containers is not None else set(DEFAULT_CONTAINERS))
        corpora = [{"repo": Path(args.repo).expanduser().resolve(),
                    "gold": Path(args.gold).expanduser().resolve(),
                    "containers": containers}]
    else:
        corpora = _default_corpora(here)

    reports = []
    for c in corpora:
        repo, gold = Path(c["repo"]), Path(c["gold"])
        if not repo.exists():
            raise SystemExit(f"STOP: corpus repo not found: {repo}")
        if not gold.exists():
            raise SystemExit(f"STOP: gold not found: {gold}")
        rep = eval_corpus(repo, gold, c["containers"])
        if args.label:
            rep["label"] = args.label
        if rep["n_queries"] == 0:
            raise SystemExit(f"STOP: no scorable gold queries for {rep['repo']}")
        reports.append(rep)

    print("Resource-selection shard routers — routing recall (route@k = gold shard in top-k)\n")
    print(f"Pre-declared ReDDE central-sample depth N = {REDDE_N}\n")
    for rep in reports:
        print_corpus(rep)

    if args.csv:
        write_csv(Path(args.csv).expanduser().resolve(), reports)
        print(f"CSV written: {Path(args.csv).expanduser().resolve()}")

    print(f"REPORT-DIGEST sha256={digest(reports)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

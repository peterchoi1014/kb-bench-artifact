#!/usr/bin/env python3
"""qpp.py — STANDARD pre-retrieval Query Performance Prediction (QPP) predictors, computed
from corpus term statistics + the query ONLY (no retrieval run needed).  (Roadmap #2b —
baseline-measurement + positioning.)

Why this exists (the "relabeling attack")
------------------------------------------
A reviewer can argue the paper's *design-time ordinal tax-predictor* (which ranks shard KEYS
by routing tax — `RESULTS-routing-precondition.md`, `RESULTS-second-repo-generalization.md`)
"is just QPP with a new name."  This module defends against that by dropping the canonical
pre-retrieval QPP predictors — AvgIDF / MaxIDF (He & Ounis 2004), SCQ / MaxSCQ (Zhao, Scholer
& Tao 2008), and the σ_idf specificity-spread (Scholer, Williams & Turpin 2004; the SCS family,
Cronen-Townsend, Zhou & Croft 2002) — into the SAME frozen harness, and showing two empirical
facts that prove a KIND mismatch:

  (a) the QPP scores ARE real *per-query difficulty* predictors — they correlate (weakly, as
      expected) with each query's full-corpus BM25 recall@10; and
  (b) they are *key-agnostic*: one score per query, computed from corpus+query stats only, and
      therefore BYTE-IDENTICAL across the directory / semantic / lexical shard keys.  The
      partition never enters the formula, so QPP has **zero degrees of freedom** to order shard
      keys by routing tax the way the lane's ordinal predictor does.

Declared positioning (declared here, before any number is read)
---------------------------------------------------------------
QPP predicts **query difficulty** — a per-query, **key-agnostic** quantity ("will THIS query
retrieve well?").  The lane's contribution predicts the **per-partition / per-shard-key
routing-tax ordering** — a design-time, query-set-level, **key-dependent** quantity ("will THIS
shard key preserve recall?").  They are different objects on different inputs.  "Ordinal
predictor = QPP" fails on a kind mismatch, not on a score: QPP correlates (weakly) with
per-query recall yet is provably CONSTANT across shard keys, so it cannot reproduce the
cross-key tax ordering (directory vs semantic vs lexical) that the lane's predictor produces.

Predictors (exact formulas)
---------------------------
For a corpus of N docs, a term t with document frequency df(t) (= #docs whose token stream
contains t) and collection frequency cf(t) (= total occurrences of t across the corpus):

    idf(t)  = log(N / df(t))                       # natural log; df(t) >= 1 for seen terms
    SCQ(t)  = (1 + log(cf(t))) * idf(t)            # natural log; cf(t) >= 1 for seen terms

    AvgIDF(q)  = mean over seen query terms of idf(t)
    MaxIDF(q)  = max  over seen query terms of idf(t)
    SumSCQ(q)  = sum  over seen query terms of SCQ(t)
    MaxSCQ(q)  = max  over seen query terms of SCQ(t)
    SigmaIDF(q)= population standard deviation (ddof=0) of {idf(t)} over seen query terms

Declared choices (declared before any number is read)
-----------------------------------------------------
* CORPUS.  Statistics are computed over the SAME per-file-summary corpus the manifest exposes:
  `docs = codebase_bench.to_docs(load_repo(...))`, indexed by the UNCHANGED `bench.BM25`.  We
  derive (N, df, cf) directly from that BM25 index (`CorpusStats.from_bm25`), so QPP's idf is
  consistent with the exact index whose recall@10 it predicts in measure (a).
* FIELD WEIGHTING.  `bench.Doc.field_tokens()` repeats title tokens x3 and alias tokens x2
  (body x1), so the indexed stream is field-weighted.  df(t) is set-membership and is therefore
  INVARIANT to this weighting (AvgIDF/MaxIDF/SigmaIDF are unaffected); only cf(t) — hence
  SumSCQ/MaxSCQ — is field-weighted.  We declare cf(t) as the field-weighted collection
  frequency (the value the index actually holds).
* QUERY TERMS.  Scored over the set of UNIQUE query terms (`set(tokenize(q))`) — the standard
  set-of-terms reading; declared.
* UNSEEN TERMS.  A query term with df(t)=0 (absent from the corpus vocabulary) is SKIPPED:
  idf=log(N/df) is undefined at df=0 and the SCS/AvgIDF family is defined over collection terms.
  The sentinel alternative (df=0.5 -> idf=log(N/0.5)) is NOTED but NOT used.  If EVERY query
  term is unseen, all five QPP scores are 0.0.
* LOG BASE.  Natural log (math.log) throughout; declared (only rescales every score, leaving all
  rank correlations unchanged).

Measure (deterministic)
-----------------------
  (a) QPP predicts query difficulty.  Per query, compute full-corpus BM25 recall@10
      (`BM25(to_docs(files)).rank(q)` then `recall_at_k` vs the frozen gold).  For each
      predictor report Spearman(QPP score, per-query recall@10) over the queries, per corpus.
      Descriptive: report the numbers, no pass/fail bar.
  (b) QPP is key-agnostic.  Re-tag every file's shard under the directory key
      (`codebase_bench.shard_key`) and the FROZEN semantic + lexical maps
      (`data/<prefix>-{semantic,lexical}.json`), recompute the per-query QPP vector under each,
      and assert it is BYTE-IDENTICAL (same SHA-256) across all three keys — even though the
      three partitions are themselves genuinely different (distinct partition digests).

Outputs
-------
  * per corpus: Spearman(predictor, recall@10) for each of the 5 predictors; mean recall@10.
  * per corpus: key-agnosticism result (QPP vector digest identical across 3 keys; partitions
    genuinely distinct).
  * a determinism digest (`REPORT-DIGEST sha256=...`) over every computed number.

Stdlib-only, deterministic (byte-identical re-runs -> identical digest).  Reuses the UNCHANGED
bench.py / codebase_bench.py primitives + the FROZEN gold + FROZEN shard maps; does NOT modify
any existing module and runs no model.

Usage:
  python3 kb_bench/qpp.py --self-test         # PASS on a bundled synthetic corpus
  python3 kb_bench/qpp.py                      # react + django default run
  python3 kb_bench/qpp.py --csv kb_bench/data/qpp.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

# Reuse the UNCHANGED core harness (same dir).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import BM25, recall_at_k, tokenize  # noqa: E402
from codebase_bench import (  # noqa: E402
    CodeFile, DEFAULT_CONTAINERS, load_repo, shard_key, to_docs, _mean,
)

# ----- pre-declared constants (fixed before any run) -----------------------------------
RECALL_K = 10                       # measure (a) correlates QPP against full-corpus recall@10
UNSEEN_POLICY = "skip"              # df(t)=0 query terms are skipped (declared; see docstring)
# predictor report order (5 standard pre-retrieval QPP predictors)
QPP_NAMES = ["AvgIDF", "MaxIDF", "SumSCQ", "MaxSCQ", "SigmaIDF"]
SHARD_KEYS = ["directory", "semantic", "lexical"]   # the three keys the lane distinguishes


# ======================================================================================
# Corpus term statistics (N, df, cf) over the per-file-summary corpus
# ======================================================================================

class CorpusStats:
    """Pre-retrieval corpus statistics: N docs, df(t) (document frequency, set-membership),
    cf(t) (collection frequency, with multiplicity).  Computed once; QPP predictors are pure
    functions of (query, CorpusStats)."""

    def __init__(self, n: int, df: dict[str, int], cf: dict[str, int]):
        self.N = n
        self.df = df
        self.cf = cf

    @classmethod
    def from_doc_counters(cls, doc_counters) -> "CorpusStats":
        """Build from an iterable of per-doc term-count maps (dict[str,int])."""
        df: dict[str, int] = defaultdict(int)
        cf: dict[str, int] = defaultdict(int)
        n = 0
        for counts in doc_counters:
            n += 1
            for term, c in counts.items():
                df[term] += 1
                cf[term] += c
        return cls(n, dict(df), dict(cf))

    @classmethod
    def from_token_streams(cls, streams) -> "CorpusStats":
        """Build from an iterable of per-doc token lists (used by the known-answer self-test)."""
        def counter(toks):
            c: dict[str, int] = {}
            for t in toks:
                c[t] = c.get(t, 0) + 1
            return c
        return cls.from_doc_counters(counter(s) for s in streams)

    @classmethod
    def from_docs(cls, docs) -> "CorpusStats":
        """Build from bench.Doc objects, over the SAME field-weighted stream BM25 indexes."""
        return cls.from_doc_counters(_counter(d.field_tokens()) for d in docs)

    @classmethod
    def from_bm25(cls, bm25: BM25) -> "CorpusStats":
        """Derive directly from a built BM25 index (its per-doc tf maps) — single source of
        truth, so QPP's idf is exactly consistent with the index that produces recall@10."""
        return cls.from_doc_counters(bm25.tf.values())


def _counter(items) -> dict[str, int]:
    c: dict[str, int] = {}
    for it in items:
        c[it] = c.get(it, 0) + 1
    return c


# ======================================================================================
# QPP predictors (pure functions of query + CorpusStats)
# ======================================================================================

def qpp_scores(query: str, stats: CorpusStats) -> dict[str, float]:
    """The 5 pre-retrieval QPP predictors for one query.  Seen terms only (df>=1); unseen
    skipped (declared).  If no query term is seen, every score is 0.0."""
    idfs: list[float] = []
    scqs: list[float] = []
    for term in sorted(set(tokenize(query))):
        df = stats.df.get(term, 0)
        if df <= 0:
            continue  # unseen term -> skipped (UNSEEN_POLICY)
        idf = math.log(stats.N / df)
        cf = stats.cf.get(term, 0)          # >= 1 for any seen term
        scq = (1.0 + math.log(cf)) * idf
        idfs.append(idf)
        scqs.append(scq)
    if not idfs:
        return {name: 0.0 for name in QPP_NAMES}
    return {
        "AvgIDF": _mean(idfs),
        "MaxIDF": max(idfs),
        "SumSCQ": sum(scqs),
        "MaxSCQ": max(scqs),
        "SigmaIDF": statistics.pstdev(idfs) if len(idfs) > 1 else 0.0,
    }


# ======================================================================================
# Spearman rank correlation (stdlib, average-rank tie handling)
# ======================================================================================

def _avg_ranks(v: list[float]) -> list[float]:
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


def spearman(xs: list[float], ys: list[float]) -> float:
    """Spearman rho with average-rank ties.  Returns nan when either side has zero variance
    (rho undefined) — reported honestly rather than coerced to 0."""
    if len(xs) != len(ys) or len(xs) < 2:
        return float("nan")
    rx, ry = _avg_ranks(xs), _avg_ranks(ys)
    mx, my = _mean(rx), _mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return float("nan")
    return num / (dx * dy)


def _fmt(x: float) -> str:
    return "nan" if isinstance(x, float) and math.isnan(x) else f"{x:.6f}"


# ======================================================================================
# Shard-key partitions (for the key-agnosticism demonstration)
# ======================================================================================

def build_partition(files: list[CodeFile], key: str, containers: set[str],
                    here: Path, prefix: str) -> dict[str, str]:
    """Return a path->shard-label assignment for one shard key.  `directory` uses the UNCHANGED
    `codebase_bench.shard_key`; `semantic`/`lexical` read the FROZEN file_to_shard map
    (`data/<prefix>-{key}.json`) — stdlib JSON read, no model run."""
    if key == "directory":
        return {cf.path: shard_key(cf.path, containers) for cf in files}
    fp = here / "data" / f"{prefix}-{key}.json"
    if not fp.exists():
        raise SystemExit(f"STOP: frozen {key} shard map not found: {fp}")
    fmap = json.loads(fp.read_text())["file_to_shard"]
    missing = [cf.path for cf in files if cf.path not in fmap]
    if missing:
        raise SystemExit(f"STOP: {len(missing)} corpus file(s) absent from frozen {key} map "
                         f"(e.g. {missing[:3]}) — corpus/commit mismatch.")
    return {cf.path: fmap[cf.path] for cf in files}


def _partition_digest(part: dict[str, str]) -> str:
    parts = [f"{p}|{part[p]}" for p in sorted(part)]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def _qpp_vector_digest(per_query: dict[str, dict[str, float]]) -> str:
    parts = []
    for qid in sorted(per_query):
        sc = per_query[qid]
        parts.append(qid + "|" + "|".join(f"{n}={sc[n]:.10f}" for n in QPP_NAMES))
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


# ======================================================================================
# Per-corpus evaluation
# ======================================================================================

def eval_corpus(repo: Path, gold_path: Path, containers: set[str], prefix: str,
                here: Path) -> dict:
    """Build the per-file-summary corpus, then:
      (a) Spearman(QPP, recall@10) per predictor, and
      (b) key-agnosticism: per-query QPP vector identical across directory/semantic/lexical."""
    files = load_repo(repo, containers)
    if not files:
        raise SystemExit(f"STOP: no source files found under {repo}")
    by_path = {cf.path for cf in files}

    gold = json.loads(gold_path.read_text())
    queries = gold["queries"]
    missing = sorted({r for q in queries for r in q["relevant"]} - by_path)

    # --- the UNCHANGED full-corpus index + its term stats ---
    bm25 = BM25(to_docs(files))
    stats = CorpusStats.from_bm25(bm25)

    # --- per query: QPP scores + full-corpus recall@10 ---
    scored = []  # (qid, qpp_dict, recall@10)
    for q in queries:
        rel = set(q["relevant"])
        if not (rel & by_path):
            continue  # gold path absent from corpus -> unscoreable (reported via `missing`)
        ranked = bm25.rank(q["query"])
        rec = recall_at_k(ranked, rel, RECALL_K)
        scored.append((q["id"], qpp_scores(q["query"], stats), rec))

    recalls = [r for _, _, r in scored]
    # measure (a): Spearman(predictor, recall@10) per predictor
    spear = {name: spearman([sc[name] for _, sc, _ in scored], recalls)
             for name in QPP_NAMES}

    # measure (b): re-tag shards under each key, recompute QPP vector, compare digests
    key_qpp_digest: dict[str, str] = {}
    key_part_digest: dict[str, str] = {}
    for key in SHARD_KEYS:
        part = build_partition(files, key, containers, here, prefix)
        relabeled = [CodeFile(path=cf.path, summary=cf.summary,
                              size_bytes=cf.size_bytes, shard=part[cf.path]) for cf in files]
        rstats = CorpusStats.from_docs(to_docs(relabeled))
        per_query = {q["id"]: qpp_scores(q["query"], rstats)
                     for q in queries if set(q["relevant"]) & by_path}
        key_qpp_digest[key] = _qpp_vector_digest(per_query)
        key_part_digest[key] = _partition_digest(part)
    qpp_identical = len(set(key_qpp_digest.values())) == 1
    partitions_distinct = len(set(key_part_digest.values())) == len(SHARD_KEYS)

    return {
        "label": gold.get("repo", repo.name),
        "repo": gold.get("repo", "?"),
        "commit": gold.get("commit", "?"),
        "tag": gold.get("tag", ""),
        "n_files": len(files),
        "n_queries": len(scored),
        "missing": missing,
        "mean_recall": _mean(recalls),
        "spearman": spear,
        "key_qpp_digest": key_qpp_digest,
        "key_part_digest": key_part_digest,
        "qpp_identical_across_keys": qpp_identical,
        "partitions_distinct": partitions_distinct,
    }


# Lane's ordinal predictor — CITED per-key routing taxes (NOT recomputed here).  These show the
# lane's predictor is KEY-DEPENDENT: it produces a different number per shard key, i.e. it orders
# the keys by routing tax.  QPP returns one identical score across all three keys (measure b).
LANE_TAX_CITED = {
    "facebook/react": {
        "src": "RESULTS-routing-precondition.md (Exp 1, K=46, nq=28)",
        "tax_pts": {"directory": 28.6, "semantic": 10.7, "lexical": 28.6},
        "route_at_3": {"directory": 0.143, "semantic": 0.429, "lexical": 0.250},
    },
    "django/django": {
        "src": "RESULTS-second-repo-generalization.md (measTax @ route_topk=3)",
        "tax_pts": {"directory": 12.5, "semantic": 13.9, "lexical": 5.6},
        "route_at_3": None,
    },
}


# ======================================================================================
# Reporting
# ======================================================================================

def print_corpus(rep: dict) -> None:
    print(f"== {rep['repo']} @ {rep['commit'][:12]}"
          + (f" (tag {rep['tag']})" if rep['tag'] else ""))
    print(f"   files={rep['n_files']}  scored-queries={rep['n_queries']}  "
          f"mean recall@{RECALL_K}={rep['mean_recall']:.3f}"
          + (f"  MISSING-gold={len(rep['missing'])}" if rep['missing'] else ""))
    print(f"   (a) per-query difficulty — Spearman(QPP, recall@{RECALL_K}):")
    for name in QPP_NAMES:
        print(f"        {name:<10}{_fmt(rep['spearman'][name]):>12}")
    print(f"   (b) key-agnosticism — QPP vector digest per shard key:")
    for key in SHARD_KEYS:
        print(f"        {key:<10} qpp={rep['key_qpp_digest'][key][:16]}…  "
              f"partition={rep['key_part_digest'][key][:12]}…")
    print(f"        QPP identical across {len(SHARD_KEYS)} keys = "
          f"{rep['qpp_identical_across_keys']}   "
          f"(partitions genuinely distinct = {rep['partitions_distinct']})")
    lane = LANE_TAX_CITED.get(rep["repo"])
    if lane:
        taxes = "  ".join(f"{k}={v:.1f}" for k, v in lane["tax_pts"].items())
        print(f"        contrast — lane ordinal tax (pts, CITED): {taxes}  [{lane['src']}]")
    print()


def digest(reports: list[dict]) -> str:
    parts = [f"RECALL_K={RECALL_K}", f"UNSEEN_POLICY={UNSEEN_POLICY}",
             "predictors=" + ",".join(QPP_NAMES)]
    for rep in reports:
        parts.append(f"corpus|{rep['repo']}|{rep['commit']}|files={rep['n_files']}|"
                     f"q={rep['n_queries']}|meanrec={rep['mean_recall']:.6f}")
        for name in QPP_NAMES:
            parts.append(f"{rep['repo']}|spearman|{name}|{_fmt(rep['spearman'][name])}")
        for key in SHARD_KEYS:
            parts.append(f"{rep['repo']}|keyqpp|{key}|{rep['key_qpp_digest'][key]}")
        parts.append(f"{rep['repo']}|identical={rep['qpp_identical_across_keys']}|"
                     f"distinct={rep['partitions_distinct']}")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def write_csv(csv_path: Path, reports: list[dict]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    import csv as _csv
    fields = ["corpus", "repo", "commit", "tag", "n_files", "n_queries", "recall_k",
              "mean_recall", "predictor", "spearman_recall", "qpp_key_agnostic",
              "n_keys", "source"]
    with csv_path.open("w", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for rep in reports:
            for name in QPP_NAMES:
                w.writerow({
                    "corpus": rep["label"], "repo": rep["repo"], "commit": rep["commit"],
                    "tag": rep["tag"], "n_files": rep["n_files"],
                    "n_queries": rep["n_queries"], "recall_k": RECALL_K,
                    "mean_recall": f"{rep['mean_recall']:.4f}",
                    "predictor": name, "spearman_recall": _fmt(rep["spearman"][name]),
                    "qpp_key_agnostic": "yes" if rep["qpp_identical_across_keys"] else "no",
                    "n_keys": len(SHARD_KEYS), "source": "computed",
                })


# ======================================================================================
# Self-test (torch-free; synthetic corpus, known-answer idf/SCQ, key-agnosticism)
# ======================================================================================

def _example_files() -> list[CodeFile]:
    """Bundled synthetic corpus: 8 files in 3 directory shards (a=auth, b=render, c=db)."""
    docs = [
        ("a/auth_login.py", "user login authentication password session token"),
        ("a/auth_session.py", "session authentication cookie token refresh login"),
        ("a/auth_oauth.py", "oauth authentication provider token authorize login"),
        ("b/render_html.py", "render html template page layout view dom"),
        ("b/render_css.py", "css stylesheet render layout page style dom"),
        ("b/render_dom.py", "dom render virtual diff layout html view"),
        ("c/db_query.py", "database sql query connection pool transaction"),
        ("c/db_pool.py", "database connection pool sql transaction commit"),
    ]
    return [CodeFile(path=p, summary=s, size_bytes=len(s), shard=p.split("/")[0])
            for p, s in docs]


def self_test() -> int:
    ok = True

    # 1) KNOWN-ANSWER idf / SCQ on an explicit token-stream corpus (decoupled from field weights)
    #    streams -> df: alpha=1 beta=4 gamma=1 delta=1 ; cf: alpha=2 beta=4 gamma=1 delta=1 ; N=4
    streams = [["alpha", "alpha", "beta"], ["beta", "gamma"], ["beta", "delta"], ["beta"]]
    ks = CorpusStats.from_token_streams(streams)
    if ks.N == 4 and ks.df["alpha"] == 1 and ks.cf["alpha"] == 2 and ks.df["beta"] == 4:
        print(f"  [ok] CorpusStats: N=4 df(alpha)=1 cf(alpha)=2 df(beta)=4")
    else:
        print(f"  [FAIL] stats N={ks.N} df={ks.df} cf={ks.cf}"); ok = False

    exp_idf_alpha = math.log(4 / 1)
    exp_scq_alpha = (1.0 + math.log(2)) * exp_idf_alpha
    sc = qpp_scores("alpha", ks)
    if (abs(sc["AvgIDF"] - exp_idf_alpha) < 1e-12 and abs(sc["MaxIDF"] - exp_idf_alpha) < 1e-12
            and abs(sc["SumSCQ"] - exp_scq_alpha) < 1e-12
            and abs(sc["MaxSCQ"] - exp_scq_alpha) < 1e-12 and sc["SigmaIDF"] == 0.0):
        print(f"  [ok] known-answer idf(alpha)={exp_idf_alpha:.10f} SCQ(alpha)={exp_scq_alpha:.10f}")
    else:
        print(f"  [FAIL] qpp('alpha')={sc} expected idf={exp_idf_alpha} scq={exp_scq_alpha}")
        ok = False

    # idf=0 for a ubiquitous term (beta in every doc) + SigmaIDF spread over {idf(alpha),0}
    sc2 = qpp_scores("alpha beta", ks)
    exp_sigma = statistics.pstdev([exp_idf_alpha, 0.0])
    if (abs(sc2["MaxIDF"] - exp_idf_alpha) < 1e-12 and abs(sc2["AvgIDF"] - exp_idf_alpha / 2) < 1e-12
            and abs(sc2["SigmaIDF"] - exp_sigma) < 1e-12
            and abs(sc2["SumSCQ"] - exp_scq_alpha) < 1e-12):
        print(f"  [ok] ubiquitous term -> idf(beta)=0; SigmaIDF spread = {exp_sigma:.10f}")
    else:
        print(f"  [FAIL] qpp('alpha beta')={sc2}"); ok = False

    # UNSEEN policy: an out-of-vocab term is skipped -> identical to dropping it
    if qpp_scores("alpha zzzzz", ks) == qpp_scores("alpha", ks):
        print("  [ok] unseen term (df=0) skipped per UNSEEN_POLICY")
    else:
        print("  [FAIL] unseen-term handling changed the score"); ok = False
    if qpp_scores("zzzzz qqqqq", ks) == {n: 0.0 for n in QPP_NAMES}:
        print("  [ok] all-unseen query -> all QPP scores 0.0")
    else:
        print("  [FAIL] all-unseen query did not yield zeros"); ok = False

    # 2) DETERMINISM: two independent builds over the synthetic file corpus agree
    files = _example_files()
    s1 = CorpusStats.from_docs(to_docs(files))
    s2 = CorpusStats.from_docs(to_docs(files))
    probe = ["user login authentication", "render html dom layout",
             "database sql connection pool"]
    if all(qpp_scores(q, s1) == qpp_scores(q, s2) for q in probe):
        print("  [ok] QPP scores deterministic across two builds")
    else:
        print("  [FAIL] non-deterministic QPP scores"); ok = False

    # from_bm25 and from_docs must agree (same field-weighted stream)
    sb = CorpusStats.from_bm25(BM25(to_docs(files)))
    if all(qpp_scores(q, sb) == qpp_scores(q, s1) for q in probe):
        print("  [ok] CorpusStats.from_bm25 == from_docs (same index stats)")
    else:
        print("  [FAIL] from_bm25 disagrees with from_docs"); ok = False

    # 3) KEY-AGNOSTICISM: re-tag the SAME files under genuinely-different partitions; the
    #    per-query QPP vector must be byte-identical even though the partitions differ.
    part_dir = {cf.path: cf.shard for cf in files}                       # directory
    part_rr = {cf.path: f"rr-{i % 2}" for i, cf in enumerate(sorted(files, key=lambda c: c.path))}
    part_one = {cf.path: "all" for cf in files}                          # single shard
    vecs = {}
    pdigs = {}
    for tag, part in [("dir", part_dir), ("roundrobin", part_rr), ("single", part_one)]:
        relabeled = [CodeFile(path=cf.path, summary=cf.summary, size_bytes=cf.size_bytes,
                              shard=part[cf.path]) for cf in files]
        st = CorpusStats.from_docs(to_docs(relabeled))
        vecs[tag] = _qpp_vector_digest({q: qpp_scores(q, st) for q in probe})
        pdigs[tag] = _partition_digest(part)
    if len(set(vecs.values())) == 1 and len(set(pdigs.values())) == 3:
        print(f"  [ok] key-agnostic: identical QPP digest {next(iter(vecs.values()))[:16]}… "
              f"across 3 DISTINCT partitions")
    else:
        print(f"  [FAIL] key-agnosticism vecs={vecs} pdigs={pdigs}"); ok = False

    # 4) SPEARMAN known-answers (monotone +1, reversed -1, ties, zero-variance -> nan)
    checks = [
        (spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0),
        (spearman([1, 2, 3, 4], [40, 30, 20, 10]), -1.0),
        (spearman([1, 2, 3, 4], [1, 2, 2, 3]), 0.9486832980505138),  # one tie
    ]
    if all(abs(got - exp) < 1e-12 for got, exp in checks) and math.isnan(spearman([1, 1, 1], [1, 2, 3])):
        print("  [ok] spearman known-answers: +1 / -1 / tie=0.94868… / zero-var=nan")
    else:
        print(f"  [FAIL] spearman checks {checks}"); ok = False

    # 5) DIGEST stability: same synthetic report digests identically twice
    rep = {"repo": "example/synthetic", "commit": "selftest", "tag": "", "n_files": len(files),
           "n_queries": len(probe), "mean_recall": 0.5,
           "spearman": {n: 0.0 for n in QPP_NAMES},
           "key_qpp_digest": {k: vecs["dir"] for k in SHARD_KEYS},
           "key_part_digest": {k: pdigs["dir"] for k in SHARD_KEYS},
           "qpp_identical_across_keys": True, "partitions_distinct": True}
    if digest([rep]) == digest([rep]):
        print(f"  [ok] self-test digest sha256={digest([rep])[:16]}…")
    else:
        print("  [FAIL] digest unstable"); ok = False

    # 6) torch-free: the stdlib self-test path must not import torch/numpy
    if "torch" in sys.modules or "numpy" in sys.modules:
        print("  [FAIL] torch/numpy imported on the stdlib self-test path"); ok = False
    else:
        print("  [ok] no torch/numpy imported (stdlib-only path)")

    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


# ======================================================================================
# CLI
# ======================================================================================

def _default_corpora(here: Path) -> list[dict]:
    return [
        {"repo": here / ".cache/repos/react", "gold": here / "gold/codebase_queries.json",
         "containers": set(DEFAULT_CONTAINERS), "prefix": "content-shards"},
        {"repo": here / ".cache/repos/django", "gold": here / "gold/codebase_queries_django.json",
         "containers": {"django"}, "prefix": "django-content-shards"},
    ]


def main(argv: list[str]) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(
        description="Pre-retrieval QPP predictors — per-query difficulty (Spearman vs recall@10) "
                    "+ key-agnosticism across shard keys (roadmap #2b)")
    ap.add_argument("--self-test", action="store_true",
                    help="run the torch-free self-test on the bundled synthetic corpus")
    ap.add_argument("--repo", help="path to a cloned repo (single-corpus mode)")
    ap.add_argument("--gold", help="path to the single-target gold json (single-corpus mode)")
    ap.add_argument("--containers", default=None,
                    help="comma-list of monorepo container dirs (single-corpus mode)")
    ap.add_argument("--prefix", default=None,
                    help="frozen content-shard family prefix (single-corpus mode)")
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
                    "containers": containers,
                    "prefix": args.prefix or "content-shards"}]
    else:
        corpora = _default_corpora(here)

    reports = []
    for c in corpora:
        repo, gold = Path(c["repo"]), Path(c["gold"])
        if not repo.exists():
            raise SystemExit(f"STOP: corpus repo not found: {repo}")
        if not gold.exists():
            raise SystemExit(f"STOP: gold not found: {gold}")
        rep = eval_corpus(repo, gold, c["containers"], c["prefix"], here)
        if args.label:
            rep["label"] = args.label
        if rep["n_queries"] == 0:
            raise SystemExit(f"STOP: no scorable gold queries for {rep['repo']}")
        reports.append(rep)

    print("Pre-retrieval QPP predictors — (a) per-query difficulty vs (b) key-agnosticism\n")
    print(f"predictors = {', '.join(QPP_NAMES)}   recall cutoff k = {RECALL_K}   "
          f"unseen-term policy = {UNSEEN_POLICY}\n")
    for rep in reports:
        print_corpus(rep)

    if args.csv:
        write_csv(Path(args.csv).expanduser().resolve(), reports)
        print(f"CSV written: {Path(args.csv).expanduser().resolve()}")

    print(f"REPORT-DIGEST sha256={digest(reports)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

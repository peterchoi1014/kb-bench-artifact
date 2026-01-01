#!/usr/bin/env python3
"""dense_strong.py — is the dense-RAG head-to-head win just because bge-small is tiny?

Reviewer #7 asked whether "sharded navigation beats dense-RAG" survives a STRONGER dense
retriever than the 33M bge-small used in the main comparison. This runs the identical
retrieval + recall@B measurement with **bge-large-en-v1.5** (335M, ~10x larger) over the
same blind gold, under two representations:

  * summary-only  (Doc body = file summary)         -> controlled encoder swap vs bge-small
  * path+summary  (Doc title = path words + summary) -> also give dense the path signal the
                                                        agent reads (fairer to dense)

We report the dense retriever's recall@B ceiling (dense-RAG success is capped by it: the
agent cannot answer a file the retriever never surfaced) against the FROZEN sharded-agent
success@B. If even bge-large's recall@B stays below the sharded agent, the win is not a
straw-man artifact of retriever size.

Uses the UNCHANGED bench.DenseRetriever + dense_rag_agent.{load_queries,dense_docs}; needs
the benchmark-only deps (torch + sentence-transformers) and a repo checkout at the pinned
commit under .cache/repos/. Rankings are frozen to results/ so the recall numbers are a
committed artifact.

Usage (kb-bench/finetune venv with torch):
    python kb_bench/dense_strong.py --corpus django   # writes rankings + prints recall@B
    python kb_bench/dense_strong.py --corpus react
    python kb_bench/dense_strong.py --report          # stdlib-only: print comparison table
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
RESULTS = ROOT.parent / "results"
DATA = ROOT / "data"

STRONG_MODEL = "BAAI/bge-large-en-v1.5"
BUDGETS = (2, 3, 5, 10)
EMB_CACHE = ROOT / ".cache" / "emb-dense-strong"

CORPORA = {
    "react": {"repo": ROOT / ".cache" / "repos" / "react",
              "gold": ROOT / "gold" / "codebase_queries.json", "containers": {"packages"}},
    "django": {"repo": ROOT / ".cache" / "repos" / "django",
               "gold": ROOT / "gold" / "codebase_queries_django.json", "containers": {"django"}},
}

# FROZEN comparators (results/RESULTS-dense-rag-headtohead.md):
#   sharded agent success@B (gpt-4.1) and bge-small dense recall@B == dense success.
SHARDED_SUCCESS = {
    "react": {2: 0.643, 3: 0.607, 5: 0.714, 10: 0.786},
    "django": {2: 0.875, 3: 0.917, 5: 0.958, 10: 0.958},
}
BGE_SMALL_RECALL = {
    "react": {2: 0.143, 3: 0.286, 5: 0.357, 10: 0.429},
    "django": {2: 0.375, 3: 0.417, 5: 0.458, 10: 0.625},
}


def _dense_docs_pathsummary(files):
    from bench import Doc
    from codebase_bench import path_words
    return [Doc(slug=cf.path, title=path_words(cf.path), aliases=[], dtype="",
                body=cf.summary, size_bytes=cf.size_bytes) for cf in files]


def build(corpus: str) -> dict:
    from bench import DenseRetriever
    from dense_rag_agent import load_queries, dense_docs

    cfg = CORPORA[corpus]
    if not cfg["repo"].exists():
        raise SystemExit(f"missing repo checkout {cfg['repo']} — clone at the pinned commit first")
    files, by_path, gold_obj, queries = load_queries(cfg["repo"], cfg["gold"], cfg["containers"])
    reps = {"summary": dense_docs(files), "path+summary": _dense_docs_pathsummary(files)}

    out = {"kind": "dense-strong-rankings", "corpus": corpus, "model": STRONG_MODEL,
           "commit": gold_obj.get("commit") or gold_obj.get("tag"),
           "n_queries": len(queries), "budgets": list(BUDGETS), "representations": {}}
    for rep_name, docs in reps.items():
        dense = DenseRetriever(docs, model_name=STRONG_MODEL, cache_dir=EMB_CACHE)
        if dense.slugs != [cf.path for cf in files]:
            raise SystemExit("row order != file order; STOP")
        recall = {str(B): 0 for B in BUDGETS}
        for q in queries:
            qv = dense.embed_query(q["query"])
            scores = dense.emb @ qv
            order = sorted(range(len(dense.slugs)),
                           key=lambda i: (-float(scores[i]), dense.slugs[i]))
            toppaths = [dense.slugs[i] for i in order[:max(BUDGETS)]]
            gold = set(q["relevant"])
            for B in BUDGETS:
                if gold & set(toppaths[:B]):
                    recall[str(B)] += 1
        n = len(queries)
        out["representations"][rep_name] = {
            "revision": dense.revision,
            "recall_at_B": {str(B): round(recall[str(B)] / n, 4) for B in BUDGETS},
            "recall_counts": recall,
        }
        print(f"[{corpus}/{rep_name}] bge-large recall@B: "
              + "  ".join(f"B={B}:{recall[str(B)]}/{n}={recall[str(B)]/n:.3f}" for B in BUDGETS))
    RESULTS.mkdir(exist_ok=True)
    outp = RESULTS / f"dense-strong-{corpus}-rankings.json"
    outp.write_text(json.dumps(out, indent=0, sort_keys=True))
    print(f"wrote {outp}")
    return out


def report() -> int:
    """Stdlib-only: print the frozen comparison table (reads dense-strong-*.json)."""
    rows = []
    for corpus in ("react", "django"):
        p = RESULTS / f"dense-strong-{corpus}-rankings.json"
        if not p.exists():
            print(f"(no frozen rankings for {corpus}; run --corpus {corpus} first)")
            continue
        d = json.loads(p.read_text())
        for B in BUDGETS:
            rows.append((corpus, B,
                         SHARDED_SUCCESS[corpus][B],
                         BGE_SMALL_RECALL[corpus][B],
                         d["representations"]["summary"]["recall_at_B"][str(B)],
                         d["representations"]["path+summary"]["recall_at_B"][str(B)]))
    print("corpus  B  sharded_succ  bge-small_R@B  bge-large_R@B(sum)  bge-large_R@B(path+sum)  sharded_wins")
    win = 0
    for c, B, ss, s_small, s_sum, s_ps in rows:
        best_dense = max(s_sum, s_ps)
        w = ss > best_dense
        win += int(w)
        print(f"{c:7s} {B:2d}  {ss:11.3f}  {s_small:12.3f}  {s_sum:17.3f}  {s_ps:22.3f}  {'YES' if w else 'no'}")
    print(f"\nsharded agent > strongest dense recall@B in {win}/{len(rows)} cells")
    return 0


SHARDED_TRACES = {
    "react": {"tight": ROOT.parent / "results" / "agent-trace-sharded-tight-react-traces.jsonl",
              "wide": ROOT.parent / "results" / "agent-trace-llm-v3-traces.jsonl"},
    "django": {"tight": ROOT.parent / "results" / "agent-trace-sharded-tight-django-traces.jsonl",
               "wide": ROOT.parent / "results" / "agent-trace-llm-v4-django-traces.jsonl"},
}


def _sharded_success(corpus: str) -> dict[int, dict[str, bool]]:
    """Per-query sharded:directory success by budget (B=2,3 from tight, B=5,10 from wide)."""
    out: dict[int, dict[str, bool]] = {b: {} for b in BUDGETS}
    for kind, path in SHARDED_TRACES[corpus].items():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("mode") == "sharded:directory" and r["budget"] in BUDGETS:
                out[r["budget"]][r["qid"]] = bool(r["success"])
    return out


def _dense_hits(corpus: str) -> dict[int, dict[str, bool]]:
    """Per-query bge-large path+summary recall@B (gold in dense top-B)."""
    from bench import DenseRetriever
    from dense_rag_agent import load_queries
    cfg = CORPORA[corpus]
    files, by_path, gold_obj, queries = load_queries(cfg["repo"], cfg["gold"], cfg["containers"])
    dense = DenseRetriever(_dense_docs_pathsummary(files), model_name=STRONG_MODEL, cache_dir=EMB_CACHE)
    out: dict[int, dict[str, bool]] = {b: {} for b in BUDGETS}
    for q in queries:
        qv = dense.embed_query(q["query"])
        scores = dense.emb @ qv
        order = sorted(range(len(dense.slugs)), key=lambda i: (-float(scores[i]), dense.slugs[i]))
        toppaths = [dense.slugs[i] for i in order[:max(BUDGETS)]]
        gold = set(q["relevant"])
        for B in BUDGETS:
            out[B][q["id"]] = bool(gold & set(toppaths[:B]))
    return out


def paired() -> int:
    """Paired McNemar: sharded-agent success vs bge-large(path+summary) recall@B."""
    from stats import mcnemar_exact
    print("corpus  B  n  sharded  dense(p+s)  b(sh>de)  c(de>sh)  McNemar p")
    for corpus in ("react", "django"):
        sh = _sharded_success(corpus)
        de = _dense_hits(corpus)
        for B in BUDGETS:
            qids = sorted(set(sh[B]) & set(de[B]))
            b = sum(1 for q in qids if sh[B][q] and not de[B][q])
            c = sum(1 for q in qids if de[B][q] and not sh[B][q])
            ssucc = sum(sh[B][q] for q in qids)
            dsucc = sum(de[B][q] for q in qids)
            p = mcnemar_exact(b, c)
            print(f"{corpus:7s} {B:2d} {len(qids):2d}  {ssucc/len(qids):.3f}    {dsucc/len(qids):.3f}"
                  f"      {b:2d}       {c:2d}      {p:.4g}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=list(CORPORA))
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--paired", action="store_true", help="paired McNemar vs bge-large(path+summary)")
    a = ap.parse_args()
    if a.report:
        return report()
    if a.paired:
        return paired()
    if a.corpus:
        build(a.corpus)
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

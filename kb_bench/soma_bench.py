#!/usr/bin/env python3
"""soma_bench.py — score the SOMA graph/memory engine on the kb-bench gold.

Answers ONE question with real numbers: on the two query classes where embeddings just
won — sensemaking and multihop — can SOMA (a model-free, deterministic, graph-structured
retrieval engine; https://github.com/msr-central/soma, v0.2.x) beat the embedding-free
agent-augmented lexical stack (reformulated-BM25), and also dense / HyDE / ppr(graph)?

This is a standalone *adapter*, not part of bench.py's stdlib core: it shells out to the
`soma` binary, so it is optional and lives outside the `--self-test` path. It reuses
bench.py's UNCHANGED corpus loader, retrievers, metric functions, and gold `relevant`
labels — so SOMA is scored apples-to-apples with every other lane.

Fairness contract (frozen before the run; see RESULTS-soma-sensemaking.md for rationale):
  * Corpus = the EXACT `load_corpus(vault)` Doc list (same `_`-prefixed exclusions as
    every lane). Asserted slug-set equality; aborts on mismatch.
  * SOMA indexes a read-only reconstructed copy with OPAQUE filenames `doc_<i>.md` (never
    `<slug>.md`) so the source filename carries zero gold-label tokens — the dominant
    rigging risk is closed structurally. Each file is `---\ntitle: <Doc.title>\n---\n
    <Doc.body>`: the same title+body the other lanes see, never aliases/related/slug.
  * `--title-field title`; assembly `top_k` (primary, the fair analog to a full ranking)
    with `dropoff` (SOMA's shipped default) reported as a secondary row; page ranking by
    `score_rank` (SOMA's final post-rerank order), deduped chunk->slug keeping best rank.
  * SOMA is queried with the VERBATIM gold query (== reformulated on these two classes,
    since only `semantic` queries were reformulated).

Reproduce:
  ~/.venvs/kb-bench/bin/python kb_bench/soma_bench.py --vault ~/obsidian/the vault
(dense/HyDE need the benchmark-only venv: torch + sentence-transformers. SOMA + BM25 +
ppr run without it; dense/HyDE degrade to "n/a" with a note if torch is absent.)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench  # noqa: E402  (sibling module — the unchanged harness)

TARGET_CLASSES = ("sensemaking", "multihop")
DEFAULT_SOMA_BIN = Path.home() / "repos/soma/soma-core/target/release/soma"
# .soma/models/<...> is resolved by SOMA relative to CWD; symlink it from here.
DEFAULT_SOMA_DOTDIR = Path.home() / "repos/soma/.soma"


# --------------------------------------------------------------------------------------
# SOMA corpus construction + index/query (subprocess to the binary)
# --------------------------------------------------------------------------------------


def build_opaque_corpus(docs: list[bench.Doc], corpus_dir: Path) -> dict[str, str]:
    """Write each page as `doc_<i>.md` with reconstructed `---\ntitle\n---\nbody`.

    Returns {doc_id -> slug}. Opaque filenames guarantee SOMA's `source_file` leaks no
    gold-label tokens; the title/body are exactly what BM25/dense see (no aliases, no
    `related`, no slug).
    """
    if corpus_dir.exists():
        shutil.rmtree(corpus_dir)
    corpus_dir.mkdir(parents=True)
    docmap: dict[str, str] = {}
    for i, d in enumerate(docs):
        doc_id = f"doc_{i:04d}"
        docmap[doc_id] = d.slug
        title = d.title.replace("\n", " ").strip()
        (corpus_dir / f"{doc_id}.md").write_text(
            f"---\ntitle: {title}\n---\n{d.body}", encoding="utf-8"
        )
    return docmap


def soma_index(
    soma_bin: Path, work_dir: Path, corpus_dir: Path, name: str, dotdir: Path
) -> tuple[bool, str]:
    """Build the SOMA index. CWD=work_dir with a `.soma` symlink so the potion model
    (chunk embeddings / native reranking) resolves. Returns (ok, log_tail)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    link = work_dir / ".soma"
    if dotdir.exists() and not link.exists():
        link.symlink_to(dotdir)
    cmd = [
        str(soma_bin), "index", str(corpus_dir),
        "--name", name, "--title-field", "title", "--include-types", "md",
    ]
    proc = subprocess.run(cmd, cwd=work_dir, capture_output=True, text=True)
    log = (proc.stdout + "\n" + proc.stderr)
    ok = proc.returncode == 0 and "Index saved" in log
    if "retrieval quality will be reduced" in log.lower() or "Potion model not found" in log:
        ok = False  # refuse to score SOMA without its embedding model — that is a strawman
    tail = "\n".join(log.strip().splitlines()[-12:])
    return ok, tail


def soma_query(
    soma_bin: Path, work_dir: Path, name: str, query: str, assembly: str, max_tokens: int
) -> dict:
    """Query SOMA, return parsed JSON context bundle (`--output -` => pure JSON stdout)."""
    cmd = [
        str(soma_bin), "query", "--index", name, query,
        "--output", "-", "--max-tokens", str(max_tokens), "--assembly", assembly,
    ]
    proc = subprocess.run(cmd, cwd=work_dir, capture_output=True, text=True)
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"soma query failed ({proc.returncode}): {proc.stderr[-400:]}")
    return json.loads(proc.stdout)


def rank_pages(bundle: dict, docmap: dict[str, str], rank_field: str = "score_rank") -> list[str]:
    """Flatten chunks across communities, sort by `rank_field`, map source_file->slug,
    dedupe keeping the best (lowest) rank per slug. Returns a page-slug ranking."""
    chunks = [c for com in bundle.get("communities", []) for c in com.get("chunks", [])]
    chunks.sort(key=lambda c: c.get(rank_field, 1 << 30))
    seen: set[str] = set()
    ranked: list[str] = []
    for c in chunks:
        doc_id = c["source_file"][:-3] if c["source_file"].endswith(".md") else c["source_file"]
        slug = docmap.get(doc_id)
        if slug and slug not in seen:
            seen.add(slug)
            ranked.append(slug)
    return ranked


# --------------------------------------------------------------------------------------
# Scoring helpers (reuse bench.py's UNCHANGED metric functions)
# --------------------------------------------------------------------------------------


def class_metrics(ranks_by_qid: dict[str, list[str]], queries: list[dict], k: int) -> dict:
    agg = bench.Aggregate()
    for q in queries:
        agg.add(ranks_by_qid.get(q["id"], []), set(q["relevant"]), k)
    n = agg.n or 1
    return {"recall": agg.recall / n, "mrr": agg.mrr / n, "exact": agg.exact / n, "n": agg.n}


def fmt_row(name: str, m: dict) -> str:
    return f"  {name:<20}{m['recall']:>8.3f}{m['mrr']:>8.3f}{m['exact']:>9.3f}"


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Score SOMA on the kb-bench sensemaking+multihop gold")
    ap.add_argument("--vault", help="vault root (contains wiki/). Default: env/walk-up.")
    ap.add_argument("--soma-bin", default=str(DEFAULT_SOMA_BIN), help="path to the soma binary")
    ap.add_argument("--soma-dotdir", default=str(DEFAULT_SOMA_DOTDIR),
                    help="path to a .soma dir holding the potion model (symlinked into the workdir)")
    ap.add_argument("--max-tokens", type=int, default=60000, help="SOMA query budget (top_k depth)")
    ap.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    args = ap.parse_args(argv)

    vault = bench.find_vault(args.vault)
    docs = bench.load_corpus(vault)
    if not docs:
        raise SystemExit(f"No wiki pages under {vault}/wiki/")
    gold_path = HERE / "gold" / "queries.json"
    gold = json.loads(gold_path.read_text())
    k = int(gold.get("k", 10))
    targets = [q for q in gold["queries"] if q.get("class") in TARGET_CLASSES]
    by_class = {c: [q for q in targets if q["class"] == c] for c in TARGET_CLASSES}

    soma_bin = Path(args.soma_bin).expanduser()
    cache = HERE / ".cache" / "soma"
    corpus_dir, work_dir = cache / "corpus", cache / "work"
    name = "kbvault"

    print("=" * 78)
    print("SOMA on home turf — sensemaking + multihop head-to-head")
    print("=" * 78)
    # SOMA version
    soma_ver = "unknown"
    if soma_bin.exists():
        try:
            soma_ver = subprocess.run([str(soma_bin), "--version"], capture_output=True,
                                      text=True).stdout.strip()
        except Exception:
            pass
    print(f"vault={vault}")
    print(f"corpus: {len(docs)} pages   target queries: {len(targets)} "
          f"(sensemaking={len(by_class['sensemaking'])}, multihop={len(by_class['multihop'])})   k={k}")
    print(f"soma: {soma_ver}   bin={soma_bin}")

    # --- build SOMA corpus + index (or fall back) ---
    soma_ok = False
    soma_log = ""
    docmap: dict[str, str] = {}
    if not soma_bin.exists():
        soma_log = f"soma binary not found at {soma_bin}"
    else:
        docmap = build_opaque_corpus(docs, corpus_dir)
        # corpus-identity gate
        if set(docmap.values()) != {d.slug for d in docs}:
            raise SystemExit("FATAL: flattened SOMA corpus slug-set != load_corpus slug-set")
        print(f"corpus OK: {len(docmap)} slugs match load_corpus")
        t0 = time.perf_counter()
        soma_ok, soma_log = soma_index(soma_bin, work_dir, corpus_dir, name,
                                       Path(args.soma_dotdir).expanduser())
        if soma_ok:
            print(f"soma index built in {(time.perf_counter()-t0)*1000:.0f} ms")
        else:
            print("soma index FAILED — falling back to dense/hyde/ppr-only table:")
            print("  " + soma_log.replace("\n", "\n  "))

    # --- SOMA rankings (top_k primary, dropoff secondary) ---
    soma_topk: dict[str, list[str]] = {}
    soma_drop: dict[str, list[str]] = {}
    depth: dict[str, int] = {}
    if soma_ok:
        # determinism gate: query mh-02 twice, assert identical
        d1 = rank_pages(soma_query(soma_bin, work_dir, name, next(q["query"] for q in targets if q["id"] == "mh-02"),
                                   "top_k", args.max_tokens), docmap)
        d2 = rank_pages(soma_query(soma_bin, work_dir, name, next(q["query"] for q in targets if q["id"] == "mh-02"),
                                   "top_k", args.max_tokens), docmap)
        assert d1 == d2, "SOMA non-deterministic: mh-02 ranking differs across runs"
        print("determinism OK: mh-02 ranking identical across two runs")
        for q in targets:
            tk = soma_query(soma_bin, work_dir, name, q["query"], "top_k", args.max_tokens)
            soma_topk[q["id"]] = rank_pages(tk, docmap)
            depth[q["id"]] = len(soma_topk[q["id"]])
            dp = soma_query(soma_bin, work_dir, name, q["query"], "dropoff", args.max_tokens)
            soma_drop[q["id"]] = rank_pages(dp, docmap)

    # --- baseline lanes (reuse unchanged bench.py retrievers) ---
    bm25 = bench.BM25(docs)
    reform = {}
    rp = HERE / "gold" / "queries.reformulated.json"
    if rp.is_file():
        reform = {q["id"]: q["query"] for q in json.loads(rp.read_text())["queries"]}
    ppr = bench.GraphPPR(docs) if any(d.links for d in docs) else None

    reform_bm25: dict[str, list[str]] = {}
    ppr_ranks: dict[str, list[str]] = {}
    for q in targets:
        qid = q["id"]
        reform_bm25[qid] = bm25.rank(reform.get(qid, q["query"]))
        if ppr is not None:
            ppr_ranks[qid] = ppr.rank(q["query"])

    # dense + hyde (optional; need torch venv)
    dense_ranks: dict[str, list[str]] = {}
    hyde_ranks: dict[str, list[str]] = {}
    dense_note = ""
    try:
        dense = bench.DenseRetriever(docs, model_name=args.embed_model, cache_dir=cache.parent)
        hyde_blob = json.loads((HERE / "gold" / "hyde_docs.json").read_text())
        hyde_by_id = hyde_blob.get("docs", hyde_blob)
        hyde = bench.HydeRetriever(dense, hyde_by_id)
        for q in targets:
            dense_ranks[q["id"]] = dense.rank(q["query"])
            hyde_ranks[q["id"]] = hyde.rank_for(q["id"], q["query"])
    except SystemExit as e:
        dense_note = f"dense/HyDE unavailable (no torch venv): {str(e).splitlines()[0]}"
    except Exception as e:  # pragma: no cover
        dense_note = f"dense/HyDE error: {e}"

    # reformulated == verbatim on these two classes (only `semantic` queries were reformulated)
    reform_is_verbatim = all(reform.get(q["id"], q["query"]) == q["query"] for q in targets)

    # --- tables ---
    lanes: list[tuple[str, dict]] = []
    if soma_ok:
        lanes.append(("soma (top_k)", soma_topk))
    lanes.append(("reformulated-bm25", reform_bm25))
    if dense_ranks:
        lanes.append(("dense", dense_ranks))
        lanes.append(("hyde", hyde_ranks))
    if ppr is not None:
        lanes.append(("ppr (graph)", ppr_ranks))

    for cls in TARGET_CLASSES:
        qs = by_class[cls]
        print(f"\n=== {cls.upper()} (n={len(qs)}) ===")
        print(f"  {'lane':<20}{'R@'+str(k):>8}{'MRR':>8}{'exact@1':>9}")
        for label, ranks in lanes:
            print(fmt_row(label, class_metrics(ranks, qs, k)))
        if soma_ok:
            print(fmt_row("  soma (dropoff)", class_metrics(soma_drop, qs, k))
                  + "   <- SOMA's shipped-default assembly (concise-bundle policy)")

    # combined (both classes)
    both = targets
    print(f"\n=== COMBINED sensemaking+multihop (n={len(both)}) ===")
    print(f"  {'lane':<20}{'R@'+str(k):>8}{'MRR':>8}{'exact@1':>9}")
    for label, ranks in lanes:
        print(fmt_row(label, class_metrics(ranks, both, k)))
    if soma_ok:
        print(fmt_row("  soma (dropoff)", class_metrics(soma_drop, both, k)))

    # --- per-query Recall@10 win/loss grid ---
    print(f"\n=== Per-query Recall@{k} grid (the n is tiny — read per-query, not the mean) ===")
    cols = [lbl for lbl, _ in lanes]
    print(f"  {'qid':<8}{'class':<13}" + "".join(f"{c.split(' ')[0][:11]:>12}" for c in cols)
          + f"{'depth':>7}  query")
    for q in sorted(both, key=lambda x: (x["class"], x["id"])):
        rel = set(q["relevant"])
        cells = []
        for _, ranks in lanes:
            r = bench.recall_at_k(ranks.get(q["id"], []), rel, k)
            cells.append(f"{r:>12.2f}")
        d = depth.get(q["id"], 0)
        print(f"  {q['id']:<8}{q['class']:<13}" + "".join(cells) + f"{d:>7}  {q['query'][:46]}")

    # --- notes ---
    print("\nnotes:")
    print(f"  * reformulated-bm25 == verbatim-bm25 on these classes: {reform_is_verbatim} "
          "(only `semantic` queries were reformulated).")
    if soma_ok:
        print(f"  * SOMA top_k surfaced {min(depth.values())}-{max(depth.values())} distinct "
              f"docs/query (k={k}); MRR is well-defined. score_rank == semantic_rerank ordering.")
        print("  * SOMA sees title+body (frontmatter stripped => NO aliases, unlike dense/BM25); "
              "SOMA chunks full body while dense truncates at 2200 chars. Native configs, disclosed.")
    if dense_note:
        print(f"  * {dense_note}")
    print(f"  * soma index/query artifacts under {cache}/ (gitignored). Vault never written.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

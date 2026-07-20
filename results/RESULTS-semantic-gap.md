# Benchmark results — the semantic-recall gap (embedding-free options)

> Generated 2026-06-16 from `tools/kb-bench` against the live 363-page vault, gold set
> `gold/queries.json` (52 queries, 21 semantic). Reproduce: `python kb_bench/bench.py
> --vault <vault> --gold kb_bench/gold/queries.json`. Companion to `RESULTS-tier2.md`.

## TL;DR — **the semantic gap is real but embedding-free fixes don't close it cleanly**

After Tier 2 (graph) was deferred, the only remaining weakness was **semantic paraphrase**
(BM25 Recall@10 ≈ 0.67). Two embedding-free levers were measured:

- **Graph PPR (Tier 2):** marginal, deferred (see `RESULTS-tier2.md`).
- **RM3 pseudo-relevance feedback (this round):** lifts semantic recall +0.05 but **wrecks
  ranking** — it demotes the exact answer (exact@1 0.62 → 0.33, MRR 0.72 → 0.52 aggregate).

Net: no cheap, embedding-free fix closes the semantic gap without hurting the factual classes
(exact + provenance, already at **1.000**). Closing it properly needs **Tier 3 (local
embeddings)** — which is a real infra cost and trades against the "avoid embeddings" preference
— **or** accepting the gap, which is partly mitigated because the **LLM agent reformulates
queries into vault vocabulary** before searching (a semantic layer the benchmark's verbatim
paraphrases deliberately bypass).

## Stable baseline (52 queries)

| Retriever | R@10 | MRR | nDCG@10 | exact@1 |
|---|---|---|---|---|
| bm25 | 0.742 | **0.719** | **0.686** | **0.615** |
| bm25+rm3 | 0.755 | 0.516 | 0.553 | 0.327 |
| fts5 | 0.678 | 0.597 | 0.592 | 0.500 |
| ppr | 0.723 | 0.704 | 0.676 | 0.615 |
| rrf(bm25+ppr) | 0.752 | 0.716 | 0.690 | 0.615 |

BM25 per class: exact **1.000**, provenance **1.000**, multihop 0.643, semantic 0.667,
sensemaking 0.467.

## RM3 λ sweep (semantic vs factual)

Baseline BM25 — semantic R@10 **0.667** / MRR 0.589 · factual R@10 **1.000** / MRR 0.969.

| λ (weight on original query) | sem R@10 | sem MRR | fact R@10 | fact MRR |
|---|---|---|---|---|
| 0.6 | 0.714 | 0.420 | 1.000 | 0.689 |
| 0.7 | 0.714 | 0.431 | 1.000 | 0.768 |
| 0.8 | 0.714 | 0.487 | 1.000 | 0.938 |
| 0.9 | 0.714 | 0.553 | 1.000 | 0.938 |

Every setting buys **+0.047 semantic recall** at the cost of **worse MRR across all classes**
(query drift). For an agent that opens the top 1–3 hits, ranking precision matters more than
recall@10, so RM3 is a **net negative** and is **not** wired into `kb-query`.

## Decision (pending user call on Tier 3)

- **Ship:** the widened gold set (52 queries) + the `bm25+rm3` evaluation lane (evidence,
  not wired into the product). RM3 stays in `bench.py` as evaluated/rejected.
- **The semantic gap is a deliberate decision point**, not an auto-build:
  - **Option A — accept it.** Exact/provenance (the agent's bread-and-butter) are perfect;
    the agent itself bridges paraphrase by reformulating queries with vault vocabulary it sees
    in the router/shards. Zero infra. Recommended unless semantic recall becomes a real pain.
  - **Option A′ — zero-infra nudge.** Add a line to `kb-query` telling the agent to reformulate
    a paraphrased question into vault terms (and/or run a second search) before concluding
    "not found." Captures much of the gap for free.
  - **Option B — build Tier 3.** A local embedding sidecar (e.g. `sentence-transformers`
    all-MiniLM, CPU) + hybrid RRF. Closes the semantic gap but adds a torch dependency, model
    download, embed-on-edit pipeline, and query latency — and the in-vault SOMA evidence warns
    of diminishing returns vs lexical. Gate on a bigger semantic gold set first.

## Honest caveats

- 21 semantic queries is a starter set; directional, not definitive — but the gap is stable
  across the 10→21 widening (0.65 → 0.67).
- The benchmark issues paraphrases **verbatim**, which understates real-world performance: in
  practice the LLM agent rewrites the query first, so the lexical stack sees vault-vocabulary
  terms, not the raw paraphrase. The measured gap is closer to a worst case than a typical case.

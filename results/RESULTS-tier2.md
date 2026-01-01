# Benchmark results — Tier 2 (graph retrieval) decision

> Generated 2026-06-16 from `tools/kb-bench` against the live 363-page the vault vault,
> gold set `gold/queries.json` (39 queries). Reproduce: `python kb_bench/bench.py
> --vault <vault> --gold kb_bench/gold/queries.json`.

## TL;DR — **defer Tier 2 (graph PPR); it does not earn its keep yet**

The lexical stack (Tiers 0–1: BM25 / FTS5) already scores **R@10 = 0.77 overall and 1.00 on
exact + provenance**. BM25-seeded Personalized PageRank over the existing wikilink graph adds
only a **marginal lift** — best case **+0.06 recall on the multihop+sensemaking classes**,
diluting to **~+0.01 overall** — and PPR *alone* underperforms BM25. The complexity, latency,
and maintenance of a production graph lane are not justified by that. The larger remaining gap
is **semantic paraphrase** (R@10 = 0.65), which is **Tier 3 (embeddings)** territory, not
Tier 2.

This is the benchmark doing its job: catching a plausible-but-unsupported "it should help"
before it ships. Consistent with the prior in-vault SOMA verdict (BM25 + phrase + wikilinks
carried the wins; the heavier lane mostly added cost).

## Baseline (lexical) — aggregate

| Retriever | Recall@10 | MRR | nDCG@10 | exact@1 | p95 |
|---|---|---|---|---|---|
| naive-tf (grep-like) | 0.267 | 0.188 | 0.183 | 0.128 | 8 ms |
| **bm25** | **0.774** | **0.748** | 0.718 | **0.641** | 1 ms |
| fts5 | 0.735 | 0.636 | 0.640 | 0.538 | 2 ms |
| ppr (graph) | 0.765 | 0.732 | 0.707 | 0.641 | 12 ms |
| rrf(bm25+fts5) | 0.789 | 0.684 | 0.677 | 0.590 | <1 ms |
| rrf(bm25+ppr) | 0.787 | 0.745 | **0.724** | 0.641 | <1 ms |

## Per-class Recall@10 — where each lane wins

| Class (n) | bm25 | ppr | rrf(bm25+ppr) |
|---|---|---|---|
| exact (10) | **1.000** | 1.000 | 1.000 |
| provenance (6) | **1.000** | 1.000 | 1.000 |
| multihop (7) | 0.695 | 0.714 | 0.714 |
| semantic (10) | 0.650 | 0.650 | 0.650 |
| sensemaking (6) | 0.467 | 0.392 | 0.533 |

- **Lexical nails the factual classes** (exact, provenance = 1.000) — as predicted.
- **Graph helps only the gap classes, and only a little**: multihop +0.02, sensemaking +0.07
  (in fusion). PPR *alone* is **worse** on sensemaking (0.392).
- **Semantic is unchanged by graph** (0.650) — the vocabulary gap needs embeddings (Tier 3),
  not links.

## Why the graph doesn't help more

A reachability probe showed **100% of the multihop and (within 2 hops) sensemaking pages BM25
missed are graph-reachable** from a top-10 BM25 hit. So the answers *are* in the graph — but
PPR's probability diffusion spreads across many neighbors and doesn't rank them into the
top-10. A parameter sweep (seeds ∈ {3,5,8,12} × α ∈ {0.5,0.7,0.85}) confirmed the ceiling:
best **rrf(bm25+ppr) = 0.650 on the gap classes vs 0.590 for bm25 (+0.060)**. At seeds=12 PPR
*alone* reaches 0.669 on gap classes (real signal!), but fusing with BM25 — required to keep
the perfect exact/provenance scores — washes most of it out, and running PPR alone tanks the
factual classes.

## Decision

- **Ship:** the gold-query set and the upgraded harness (FTS5 + PPR lanes, per-class
  breakdown). These are the reusable evidence machinery for any future retrieval change.
- **Keep (not wired):** the `GraphPPR` prototype lives in `bench.py` as an *evaluated,
  deferred* lane — not added to the `kb-query` skill.
- **Defer:** a production Tier 2 graph lane. Revisit if (a) the vault grows much larger / more
  densely linked, or (b) sensemaking/multihop queries become a frequent, painful workload.
- **Bigger next opportunity:** Tier 3 (local embeddings) targets the semantic gap (0.65) — but
  weigh it against the vault's own SOMA evidence of diminishing returns before building.

## Honest caveats on this benchmark

- 39 queries is a *starter* set; the gap classes have only 6–7 queries each, so per-class
  numbers are directional, not precise. Widening to 60–100 (esp. more multihop/sensemaking)
  would sharpen the verdict — but the overall signal (graph ≈ lexical) is already clear.
- Relevant pages were labelled by topic, independent of any retriever's output, to avoid
  rigging. `fts5` underperforming the in-memory `bm25` reflects different field weighting /
  tokenization, not a bug — both are "BM25," tuned differently.

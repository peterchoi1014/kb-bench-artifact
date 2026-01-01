# Benchmark results — dense + HyDE vs. agent reformulation (does the semantic tier need embeddings?)

> Generated 2026-06-16 from `tools/kb-bench` against the live 368-page the vault vault, gold
> set `gold/queries.json` (52 queries, 21 semantic). Companion to `RESULTS-agent-reformulation.md`,
> `RESULTS-semantic-gap.md`, `RESULTS-tier2.md`. The dense/HyDE lanes are an optional,
> benchmark-only dependency (CPU `bge-small-en-v1.5`); the core harness stays stdlib-only.
> Reproduce:
> ```
> # core harness, no torch:
> python kb_bench/bench.py --self-test
> # dense/HyDE bake-off (needs the venv — see README "Benchmark-only deps"):
> ~/.venvs/kb-bench/bin/python kb_bench/bench.py --vault <vault> --compare
> ```

## TL;DR — **the strong claim holds *for paraphrase*: reformulated-BM25 ties HyDE and beats a real dense retriever on the semantic class, and dominates both on ranking — but embeddings still earn their keep on sensemaking/multihop**

`RESULTS-agent-reformulation.md` showed reformulated-BM25 lifts semantic Recall@10 0.667 → 0.952, but
only against a **verbatim-paraphrase strawman**. The load-bearing question — *does the semantic tier
belong in the agent's query reformulation or in an embedding index?* — needs reformulated-BM25 scored
against **real** semantic retrievers: a local **dense** lane and **HyDE** (the sibling a reviewer
demands). Measured here on one 368-page snapshot, all four lanes starting from the *same* raw paraphrase:

- **On the contested semantic class, embeddings are unnecessary.** reformulated-BM25 **R@10 0.952**
  ties HyDE (0.952) and beats dense (0.857), and **strictly dominates both on ranking**: MRR **0.935**
  vs 0.740 (HyDE) / 0.655 (dense), exact@1 **0.905** vs 0.619 / 0.571. For an agent that opens the
  top 1–3 hits, reformulation is decisively better — and it carries no torch, no index, no model.
- **The headline number survives the honest fixes.** Re-running the reformulation under a
  production-realistic **20 KB read budget** (titles-only, ~12 KB — aliases withheld) gives the
  **same 0.952**; a **weaker model** (claude-haiku-4.5) gives **0.881**. The bracket **[0.881, 0.952]**
  sits **at or above** the real dense retriever's 0.857 across the board.
- **But embeddings are *not* globally unnecessary.** dense/HyDE deliver a large, honest lift on the
  classes reformulation never touches: **sensemaking 0.467 → 0.825 (+0.358)** and **multihop 0.615 →
  0.715 (+0.100)**. That is why HyDE wins *aggregate* R@10 (0.911 vs 0.853). The strawman hid this.

**Verdict:** the paper's specific claim — *"the semantic-retrieval (paraphrase) tier belongs in the
agent's query reformulation, not in a dense index"* — **holds, and is robust.** The broader *"embeddings
unnecessary, period"* claim **does not**: a dense lane is the right tool for **sensemaking/multihop**,
not paraphrase. Embedding-free wins the fight it was picked for and loses the one it wasn't.

## What was tested (four lanes, one raw paraphrase, one snapshot)

| Lane | raw paraphrase is bridged to the corpus by… | extra cost vs in-process BM25 |
|---|---|---|
| `verbatim-bm25` | nothing — fed verbatim (the strawman floor) | none |
| `reformulated-bm25` | **one LLM rewrite** into vault vocabulary → BM25 | 1 LLM call (the agent already makes it) |
| `dense` | `bge-small-en-v1.5` query embedding → cosine | torch + model + index build + per-query embed |
| `hyde` | **one LLM** hypothetical answer doc → embed (passage) → cosine | dense **+** 1 extra LLM call per query |

Held constant: corpus (one `load_corpus` snapshot, **368 pages**), gold `relevant` labels, `k=10`, the
metric functions, and the shared page-embedding matrix (dense and HyDE rank against the *identical*
cache; only the query-side vector differs).

## Aggregate (52 queries)

| system | Recall@10 | MRR | nDCG@10 | exact@1 | p50 |
|---|---|---|---|---|---|
| verbatim-bm25 | 0.737 | 0.717 | 0.683 | 0.615 | 1.9 ms |
| reformulated-bm25 | 0.853 | **0.858** | 0.819 | **0.788** | **0.8 ms** |
| dense | 0.873 | 0.819 | 0.801 | 0.750 | 16.5 ms |
| **hyde** | **0.911** | 0.853 | **0.836** | 0.769 | 17.1 ms |

HyDE wins aggregate recall — but **entirely on the strength of sensemaking/multihop**, not paraphrase
(see per-class). reformulated-BM25 still has the best aggregate **MRR** and **exact@1**.

## Semantic only (21) — the contested class

| system | Recall@10 | MRR | nDCG@10 | exact@1 | p50 |
|---|---|---|---|---|---|
| verbatim-bm25 | 0.667 | 0.587 | 0.589 | 0.476 | 1.9 ms |
| **reformulated-bm25** | **0.952** | **0.935** | **0.926** | **0.905** | **0.8 ms** |
| dense | 0.857 | 0.655 | 0.699 | 0.571 | 16.5 ms |
| hyde | **0.952** | 0.740 | 0.786 | 0.619 | 17.1 ms |

reformulated-BM25 and HyDE **tie on recall (0.952)**, but reformulated-BM25 puts the right page at
**rank 1 in 90.5% of cases vs HyDE's 61.9%** — HyDE's generic hypothetical doc broadens recall but
blurs precision. dense alone closes most of the paraphrase gap (0.857) yet still trails reformulation
by **+0.095 recall, +0.280 MRR, +0.334 exact@1**.

## Per-class Recall@10 — where each tool actually wins

| Class (n) | verbatim-bm25 | reformulated-bm25 | dense | hyde |
|---|---|---|---|---|
| exact (10) | 1.000 | 1.000 | 1.000 | 1.000 |
| provenance (6) | 1.000 | 1.000 | 1.000 | 1.000 |
| **semantic (21)** | 0.667 | **0.952** | 0.857 | **0.952** |
| multihop (9) | 0.615 | 0.615 | **0.715** | **0.715** |
| sensemaking (6) | 0.467 | 0.467 | **0.825** | **0.825** |

The split is clean and honest:
- **Lexical (with or without reformulation) owns exact + provenance** (1.000) — embeddings add nothing.
- **Reformulation owns semantic paraphrase** (0.952) — matches HyDE, beats dense; embeddings add nothing it can't get for free.
- **Embeddings own sensemaking (+0.358) and multihop (+0.100)** — reformulation leaves these untouched
  because only the semantic class was reformulated, and these are vocabulary-divergent multi-page
  answers that no single-query rewrite reaches. This is the real, narrow case for a dense tier.

## Reformulation bracket — honest-version fixes (semantic Recall@10, BM25, unchanged harness)

The partner's critique of the 0.952: the reformulator saw the **full flat title+alias list (~38 KB) =
"perfect information,"** while a production agent reads a **sharded, ~20 KB-capped** slice. Two re-runs
bracket it (both blind to the gold key, frozen, scored by the unchanged harness):

| reformulation condition | vocabulary the (blind) reformulator saw | model | sem R@10 |
|---|---|---|---|
| full-vocab (the original 0.952) | titles **+ aliases**, all 368 (~38 KB — exceeds the budget) | strong | **0.952** |
| **shard-scoped** (honest fix a) | **titles only**, all 368 (~12 KB — **within** the 20 KB budget; aliases withheld) | strong | **0.952** |
| **weaker-model** (honest fix b) | titles + aliases (~38 KB) | **claude-haiku-4.5** | **0.881** |
| — context: verbatim (no reformulation) | — | — | 0.667 |
| — context: dense (raw paraphrase) | — | — | 0.857 |
| — context: HyDE (hypothetical doc) | — | — | 0.952 |

Two findings:
1. **The "perfect information" objection doesn't bite.** Dropping aliases and fitting the 20 KB budget
   (titles-only, ~12 KB) leaves R@10 **unchanged at 0.952** — the curated alias hooks were *not*
   load-bearing; page titles alone carry the vault's vocabulary. The 0.952 is a budget-feasible
   operating point, not a ceiling artifact.
2. **Agent quality matters, but the floor is still above dense.** A weaker model recovers **0.881** —
   below the strong model's 0.952, but still **> dense's 0.857** and far above the 0.667 floor. So the
   realistic production bracket **[0.881, 0.952]** brackets *the real dense retriever from above*.

## Method — kept honest (the integrity protocol)

Every LLM-in-the-loop step is **blind to the gold `relevant` key, frozen to a file once, then scored by
the unchanged metric functions.** No step was regenerated or tuned after a score was seen.

- **HyDE generation** (`gold/hyde_docs.json`): a blind sub-agent saw **only the 21 semantic query
  strings** — not the gold key, not the page titles/slugs, not the vault — and wrote one 2–4 sentence
  hypothetical answer passage each. Canonical HyDE: the passage is embedded **as a passage (no query
  prefix)** against the shared page matrix. The 31 non-semantic controls fall back to verbatim-query
  dense, so the over-52 column is defined; the semantic-21 column uses only frozen hypotheticals.
- **Shard-scoped reformulation** (`gold/queries.reformulated.shard.json`): a blind **strong** sub-agent
  saw **only page titles** (`.cache/_vocab_titles.txt`, ~12 KB) — no aliases, no bodies, no gold key.
- **Weaker-model reformulation** (`gold/queries.reformulated.weak.json`): a blind **claude-haiku-4.5**
  sub-agent saw titles + aliases (~38 KB) — same vocab as the original, isolating the model lever.
- **Controls are byte-identical.** All three artifacts keep the 31 non-semantic queries identical to
  `gold/queries.json`, so every cross-lane delta is attributable to the changed variable, not drift.
- **No leakage into the dense lane.** The embedded passage is **exactly `title + aliases + body`**
  (title/aliases lead so they survive 512-token truncation); the **slug is never embedded** — it *is*
  the gold label. Verified across all 368 pages. `related`/`[[wikilinks]]` are likewise excluded.
- **bge convention, pinned.** Queries get the official `Represent this sentence for searching relevant
  passages: ` prefix; passages get none; embeddings are L2-normalized so dot product = cosine; full
  deterministic ranking over every page, ties broken `(-score, slug)` — same tiebreak as the lexical
  lanes. Model revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, dim 384, CPU.
- **Cache is content-addressed.** Page embeddings are cached under `.cache/` (gitignored) keyed by
  model id + revision + normalization + prefix convention + truncation policy + `max_seq_length` +
  a content hash of the exact post-truncation passage strings + a `CACHE_VERSION` bust field. Two
  consecutive runs produce **byte-identical** numbers (cold build 28 s → warm load 7 s).

## Latency / cost contrast (why "competitive" understates it)

| | reformulated-BM25 | dense | HyDE |
|---|---|---|---|
| ranking latency (p50) | **0.8 ms** in-process | 16.5 ms (embed + cosine) | 17.1 ms (embed + cosine) |
| extra LLM calls / query | **1** (the agent already reformulates) | 0 | **2** (reformulation-equivalent generation **+** nothing saved) — i.e. 1 dedicated hypothetical-doc call on top of dense |
| one-time infra | **none** | 28 s index build (368 pp, CPU) + torch (~GB) + model (~130 MB) | same as dense |
| ongoing infra | **none** | embed-on-edit pipeline, cache sync, model in the hot path | dense + per-query generation cost/latency |
| stdlib-only product | **yes** | no (torch) | no (torch) |

reformulated-BM25 reaches the embedding lanes' semantic recall and beats them on ranking using **one
LLM call the agent already makes** and **sub-millisecond** in-process BM25 — no model, no index, no
torch. On the paraphrase problem, the dense tier buys negative value.

## Decision

- **Ship (evidence, not product):** the dense + HyDE lanes (`--compare`), the three frozen blind
  artifacts (`hyde_docs.json`, `queries.reformulated.shard.json`, `queries.reformulated.weak.json`),
  and this memo — the reproducible record that closes the strawman objection.
- **No Tier 3 build for paraphrase.** The semantic tier stays in the agent's query reformulation
  (the existing `kb-query` nudge). A local dense index would cost torch + an embed-on-edit pipeline to
  *lose* on the class it was proposed for.
- **Tier 3 is reopened for one narrow purpose:** sensemaking/multihop, where dense buys a real
  +0.36 / +0.10. That is a small, distinct workload — gate any build on whether those queries become a
  frequent, painful part of real usage (consistent with `RESULTS-tier2.md`'s deferral logic).
- **Paper go/no-go: GO, scoped.** Claim the measured, robust result — *embedding-free reformulation ≥
  dense/HyDE on paraphrase* — **not** an unconditional "embeddings unnecessary." Lead with the honest
  per-class split; it is more credible and more interesting than a flat win.
- **Venue: a workshop, not a systems track.** The contribution is a sharp, well-controlled mechanism
  result with a rigorous anti-rigging protocol on a personal KB — ideal workshop material (agentic
  retrieval / personal-RAG). It is **not** yet a systems-track result: single self-authored vault,
  n=21 semantic, one labeler, no second corpus, and no strong learned-sparse / graph (HippoRAG,
  LightRAG) baseline. Those are exactly the bar `RESULTS-tier2.md`/`-agent-reformulation.md` named for
  "true on my vault" → "citable." Workshop now; systems track after the second corpus + a real
  graph/learned-sparse baseline.

## Honest caveats

- **n=21 semantic, one vault, one labeler.** This measures the *mechanism* (reformulation vs embeddings
  on paraphrase), not generalization. The per-class numbers (sensemaking/multihop n=6/9) are
  directional.
- **dense was given a fair shot, not a tuned one.** bge-small-en-v1.5, standard prefixes, 512-token
  truncation, cosine on normalized vectors — defensible defaults, not a sweep. A larger model
  (bge-large, gte) or chunk-level indexing would likely lift dense/HyDE on sensemaking *and* maybe
  narrow the paraphrase gap; it would also widen the cost gap. The claim is scoped to "a sensible local
  dense lane," which is the honest production alternative.
- **HyDE's recall tie is real but its ranking loss is the story.** 0.952 R@10 with 0.619 exact@1 means
  HyDE *finds* the page but often not first; reformulated-BM25's 0.905 exact@1 is what an agent
  opening the top hit actually feels.
- **The aggregate "HyDE wins" line is honest and load-bearing** — it is the evidence that embeddings
  are not useless. It comes entirely from sensemaking/multihop, which is why the verdict is scoped
  rather than triumphal.

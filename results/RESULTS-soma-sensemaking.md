# Benchmark results — SOMA on its home turf (sensemaking + multihop): does a real graph/memory engine beat embedding-free lexical?

> Generated 2026-06-16 from `tools/kb-bench` against the live 368-page the vault vault,
> gold set `gold/queries.json` (52 queries; this memo scores only the **sensemaking (6)** and
> **multihop (9)** classes). Companion to `RESULTS-dense-hyde.md`, `RESULTS-agent-reformulation.md`,
> `RESULTS-tier2.md`. SOMA is `soma 0.2.1` (model-free, deterministic, graph-structured;
> chunk embeddings via the `model2vec/potion-base-32M` asset). The SOMA lane is an optional,
> benchmark-only adapter that shells out to the `soma` binary; the core harness stays stdlib-only.
> Reproduce:
> ```
> # core harness, no torch, no SOMA:
> python kb_bench/bench.py --self-test
> # SOMA head-to-head (needs the soma binary + the dense/HyDE venv — see README):
> ~/.venvs/kb-bench/bin/python kb_bench/soma_bench.py --vault ~/obsidian/the vault
> ```

## TL;DR — **SOMA is the best *embedding-free* retriever on these two classes (it beats reformulated-BM25 and clearly beats the naïve graph prototype), but it does NOT beat embeddings — dense/HyDE still win both classes on every metric. The lens-only verdict stands.**

The open question after `RESULTS-dense-hyde.md`: dense/HyDE win sensemaking (0.467→0.825) and
multihop (0.615→0.715) over embedding-free lexical, and the in-bench `ppr` graph prototype already
*lost* sensemaking (0.392). Does a **real** graph/memory engine — SOMA, the strongest-pedigree
model-free contender — earn its keep on exactly these two classes? Measured on one 368-page snapshot,
every lane starting from the **same raw user query**, scored by the **unchanged** metric functions
against the **unchanged** gold `relevant` labels:

- **SOMA beats embedding-free lexical on its home turf.** Combined R@10 **0.627 vs reformulated-BM25
  0.556** (+0.071); decisively on **sensemaking 0.600 vs 0.467 (+0.133)**, narrowly on **multihop
  0.644 vs 0.615 (+0.029)**. So this is *not* a case where lexical wins — a real graph engine does
  add recall where reformulation cannot reach (e.g. `sense-02 "everything I know about SOMA"`:
  lexical **0.00**, SOMA **0.60**).
- **SOMA clearly beats the naïve in-bench graph prototype on sensemaking.** SOMA 0.600 vs `ppr` 0.392
  (+0.208). The earlier "graph loses sensemaking" finding was a property of the *prototype*
  (BM25-seeded PPR over raw wikilinks), not of graph retrieval per se. On multihop the two are close
  and `ppr` actually edges ahead (0.694 vs 0.644) — see the per-query split below.
- **But SOMA does not beat embeddings.** dense/HyDE win both classes on **every** aggregate metric:
  combined R@10 **0.759 vs 0.627**, MRR **0.856 vs 0.647**, exact@1 **0.733 vs 0.467**. For an agent
  that opens the top 1–3 hits, the embedding lanes are still materially better on sensemaking/multihop.

**Verdict: lens-only (reinforced).** Among *embedding-free* retrievers, SOMA is the strongest option on
sensemaking/multihop — worth keeping as a read-only lens / model-free fallback. But it does **not**
displace a dense lane for these classes: embeddings remain the retrieval-quality ceiling. SOMA narrows
the embedding-free gap; it does not close it. **n=6 / n=9 are tiny — every number here is directional;
read the per-query grid, not the means.**

## What was tested (five lanes, one raw query, one snapshot)

| Lane | how the raw query reaches the corpus | model? |
|---|---|---|
| `soma (top_k)` | SOMA graph/memory index → assembled chunks → mapped to page slugs | model-free engine + `potion-base-32M` chunk-embed asset (no LLM, no API) |
| `reformulated-bm25` | LLM rewrite into vault vocab → BM25 (**== verbatim-BM25 here**, see note) | 1 LLM call (none on these classes) |
| `dense` | `bge-small-en-v1.5` query embedding → cosine | torch + embedding model |
| `hyde` | LLM hypothetical doc → embed (passage) → cosine | dense + 1 LLM call |
| `ppr (graph)` | BM25-seeded Personalized PageRank over `[[wikilinks]]`+`related` | none |

Held constant: corpus (one `load_corpus` snapshot, **368 pages**, `_`-prefixed derived/meta excluded),
gold `relevant` labels, `k=10`, and the metric functions. `reformulated-bm25 == verbatim-bm25` on these
two classes because only the **semantic** queries were ever reformulated — stated loudly so the column
isn't mistaken for an extra advantage.

### How SOMA was scored, and why it's fair (chunk → page-slug, opaque filenames)

SOMA retrieves at **chunk** granularity; the gold is **page-slug** granularity. The adapter
(`soma_bench.py`) honors an apples-to-apples contract, frozen *before* the run:

- **Same corpus as every lane.** The SOMA index is built from the exact `load_corpus(vault)` Doc list
  (asserted: `corpus OK: 368 slugs match load_corpus`), so the `_index.md` / `_index/` shard
  noise-attractors and other `_`-prefixed derived files are excluded identically.
- **Opaque filenames close the dominant rigging risk.** Each page is written to the read-only index
  copy as `doc_<i>.md`, **never** `<slug>.md` — because the gold label *is* the slug and the slugs are
  descriptive (`decision-soma-kb-read-only-lens`, `soma`). Opaque filenames mean SOMA's `source_file`
  carries zero gold-label tokens; we map `doc_<i>`→slug via a dict we control. This is strictly fairer
  than trusting SOMA's filename handling.
- **Leak-safe body.** Each file is `---\ntitle: <Doc.title>\n---\n<Doc.body>` — the same title+body the
  other lanes index, with `--title-field title` (never `_stem`, which would inject the slug). Never the
  `aliases`, `related`, or the slug. (Body keeps in-text `[[wikilinks]]`, identical to what BM25 and
  dense's body field already see — consistent, not a leak.)
- **Fair retrieval mode.** Assembly `top_k`, `--max-tokens 60000` (the analog to a full ranking; it
  surfaced **95–148 distinct docs/query**, so Recall@10/MRR are well-defined); page ranking by SOMA's
  final `score_rank` (verified identical to its `semantic_rerank_rank` ordering), deduped chunk→slug
  keeping the best rank per slug. Determinism asserted (`mh-02` ranking identical across two runs).
- **Disclosed native-config asymmetries** (not equalized — both directions): SOMA strips YAML
  frontmatter, so it does **not** see `aliases` (dense/BM25 do — a small edge to them); SOMA chunks the
  **full** body while dense truncates at 2200 chars (a small edge to SOMA on long pages).

`soma (dropoff)` — SOMA's **shipped-default** assembly, which cuts the bundle at a score cliff
(concise-context policy) — is reported as a secondary row for honesty about as-shipped behavior; it is
*not* the recall-maximizing config and is expected to trail `top_k`.

## Sensemaking (n=6)

| lane | Recall@10 | MRR | exact@1 |
|---|---|---|---|
| **soma (top_k)** | **0.600** | 0.722 | 0.500 |
| reformulated-bm25 | 0.467 | 0.611 | 0.500 |
| dense | **0.825** | **0.917** | **0.833** |
| hyde | 0.825 | 0.917 | 0.833 |
| ppr (graph) | 0.392 | 0.587 | 0.500 |
| _soma (dropoff)_ | _0.567_ | _0.611_ | _0.333_ |

SOMA beats lexical (+0.133) and crushes the `ppr` prototype (+0.208), but dense/HyDE are well clear.

## Multihop (n=9)

| lane | Recall@10 | MRR | exact@1 |
|---|---|---|---|
| **soma (top_k)** | **0.644** | 0.596 | 0.444 |
| reformulated-bm25 | 0.615 | **0.644** | 0.444 |
| dense | **0.715** | **0.815** | **0.667** |
| hyde | 0.715 | 0.815 | 0.667 |
| ppr (graph) | 0.694 | 0.631 | 0.444 |
| _soma (dropoff)_ | _0.617_ | _0.607_ | _0.444_ |

On multihop the embedding-free lanes bunch together (SOMA 0.644, `ppr` 0.694, lexical 0.615) and dense
leads. Note `ppr` edges SOMA on recall here — graph traversal over explicit wikilinks is genuinely
strong on link-chain queries (see grid).

## Combined sensemaking + multihop (n=15)

| lane | Recall@10 | MRR | exact@1 |
|---|---|---|---|
| dense | **0.759** | **0.856** | **0.733** |
| hyde | 0.759 | 0.856 | 0.733 |
| **soma (top_k)** | 0.627 | 0.647 | 0.467 |
| ppr (graph) | 0.573 | 0.613 | 0.467 |
| reformulated-bm25 | 0.556 | 0.631 | 0.467 |
| _soma (dropoff)_ | _0.597_ | _0.609_ | _0.400_ |

Ranking of the embedding-free lanes: **SOMA > ppr > reformulated-BM25**. Ranking overall:
**dense = HyDE > SOMA**.

## Per-query Recall@10 (the n is tiny — this is the real evidence)

| qid | class | soma | reform-bm25 | dense | hyde | ppr | depth |
|---|---|---|---|---|---|---|---|
| mh-01 | multihop | 0.67 | 0.67 | 0.67 | 0.67 | **1.00** | 95 |
| mh-02 | multihop | **0.75** | 0.50 | 0.50 | 0.50 | 0.50 | 128 |
| mh-03 | multihop | 0.50 | **0.75** | 0.75 | 0.75 | 0.75 | 133 |
| mh-04 | multihop | **0.80** | 0.20 | 0.60 | 0.60 | 0.00 | 132 |
| mh-05 | multihop | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 126 |
| mh-06 | multihop | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 148 |
| mh-07 | multihop | 0.50 | 0.50 | **0.75** | 0.75 | 0.75 | 114 |
| mh-08 | multihop | 0.25 | 0.25 | **0.50** | 0.50 | 0.25 | 148 |
| mh-09 | multihop | 0.33 | 0.67 | 0.67 | 0.67 | **1.00** | 103 |
| sense-01 | sensemaking | 0.60 | 0.40 | **1.00** | 1.00 | 0.60 | 146 |
| sense-02 | sensemaking | 0.60 | 0.00 | **1.00** | 1.00 | 0.00 | 140 |
| sense-03 | sensemaking | 0.60 | 0.60 | **1.00** | 1.00 | 0.40 | 141 |
| sense-04 | sensemaking | **1.00** | 1.00 | 0.75 | 0.75 | 0.75 | 116 |
| sense-05 | sensemaking | 0.60 | 0.40 | 0.60 | 0.60 | 0.40 | 137 |
| sense-06 | sensemaking | 0.20 | 0.40 | **0.60** | 0.60 | 0.20 | 106 |

`depth` = distinct docs SOMA surfaced under `top_k` (always ≥ 95, so SOMA was never starved for the
top-10 cut). What the grid shows:

- **SOMA's wins over lexical are real and concentrated where vocabulary fails.** `sense-02`
  ("everything I know about SOMA") — lexical **0.00**, SOMA **0.60**. `mh-04` (AI code-review
  failure-mode notes) — lexical **0.20**, SOMA **0.80**, and `ppr` **0.00**. `mh-02` — SOMA **0.75**
  alone. SOMA wins or ties lexical on **5/6** sensemaking and **7/9** multihop.
- **But SOMA rarely beats dense.** It tops dense on only **2/15** (`sense-04`, `mh-02`, both ties or
  +0.25); dense beats SOMA outright on 6 (`sense-01/02/03/06`, `mh-07/08`).
- **`ppr` owns the pure link-chain multihops.** `mh-01` (KV-cache↔Weiwei) and `mh-09` (Weiwei↔SEMA↔
  model-efficiency): `ppr` **1.00**, SOMA 0.67/0.33. Where the answer is genuinely reachable by
  following `[[wikilinks]]`, the explicit-graph prototype beats SOMA's embedding-graph assembly. SOMA's
  edge is on **thematic clusters that aren't wiki-linked** (`mh-04`), where `ppr` collapses to 0.

## Honest caveats

- **n is tiny.** 6 sensemaking + 9 multihop. A single query swings sensemaking recall by 0.167. Treat
  every mean as directional; the per-query grid is the evidence, the aggregates are a summary of it.
- **Chunk-vs-page granularity.** SOMA is judged on a page-slug projection of a chunk-level engine.
  The mapping (best-`score_rank` chunk per page, deduped) is the most faithful available, but it
  discards SOMA's within-page passage precision — a dimension this page-recall benchmark cannot credit.
- **MRR is directional for SOMA**, though well-defined here (returned depth 95–148 ≫ 10).
- **One snapshot, one vault, one query phrasing.** No averaging over corpus states or paraphrases.
- **dropoff (as-shipped) trails top_k**, as expected — but note even SOMA's concise default still beats
  reformulated-BM25 on sensemaking (0.567 vs 0.467). The recall gap to top_k is a budget-policy choice,
  not a retrieval-quality ceiling.
- No tuning was done to make SOMA win: chunking, assembly, title-field, max-tokens, and rank-field were
  frozen before the run (see the adapter's fairness contract).

## Decision

- **For the the vault (adopt-or-not):** **lens-only.** SOMA does not beat a dense lane on
  sensemaking/multihop, so it does not justify replacing or fronting embeddings for retrieval. Its real
  value is as a **read-only, model-free lens** — the strongest embedding-free option, and a useful
  citation-grounded graph view — consistent with `decision-soma-kb-read-only-lens`.
- **For the paper's spine** ("agent-augmented lexical is a strong baseline graph/memory engines must
  beat"): SOMA **does** clear reformulated-BM25 on these two classes (modestly), so the honest framing
  is *not* "lexical wins everywhere." The boundary is sharper: **graph/memory engines must beat
  *embeddings*, not just lexical** — and SOMA, the strongest model-free contender, does not (yet) clear
  that bar on sensemaking/multihop. Embedding-free retrieval's ceiling on these classes is set by dense,
  and SOMA narrows but does not close the gap.

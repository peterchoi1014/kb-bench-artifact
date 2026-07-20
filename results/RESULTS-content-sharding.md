# RESULTS — Is the query→shard routing precondition *engineerable* on code?

**Question (the one the directory experiment left open):** the directory-sharding baseline
(`RESULTS-codebase-generalization.md`) found that read-budget sharding cuts an agent's I/O
~90% but pays a **28.6-pt routing tax** — an agent that must *retrieve* which directory to open
picks the right shard only 14% of the time (top-3), so confining BM25 search to the routed
shards collapses recall 0.393 → 0.107. That left a fork: is the tax **fundamental to code**, or
just an artifact of using the **directory** as the shard key? This experiment swaps the shard
KEY from *location* to *content* (cluster files by what they're about) and re-measures, holding
everything else in the harness byte-for-byte constant.

**Verdict: POSITIVE (with a sharp qualifier) — the routing precondition IS engineerable on code,
but only with a *semantic* content key, not a lexical one.**

- ✅ **Semantic content sharding more than halves the routing tax: 28.6 → 10.7 pts.** Clustering
  bge-small embeddings of each file's summary and routing by cosine-to-centroid raises routing
  recall@3 from **0.143 → 0.429** (3×) and lifts confined Recall@10 from **0.107 → 0.286**, while
  *improving* routed-path I/O reduction from 45.2% → **84.2%** (content clusters are balanced;
  directory shards are not). The shard key, not the corpus, was carrying the tax.
- ❌ **Lexical content sharding does NOT help.** A pure-python TF-IDF clustering bumps routing
  recall@3 to 0.250 but leaves the routing tax **unchanged at 28.6 pts** (confined R@10 still
  0.107) — better routing hit-rate, zero recall payoff. The signal that fixes routing is
  *semantic*, and a cheap lexical proxy doesn't capture it.
- ◐ **The lift comes mostly from the embedding ROUTER, partly from the embedding KEY.** Holding
  the semantic shard assignment fixed but swapping the centroid router for a BM25-over-shard
  router (the ablation) gives tax = 21.4 pts — better than directory's 28.6 but well short of the
  centroid router's 10.7. So a content-derived *key* helps a little; a content-derived *router*
  helps a lot.

**One-line takeaway for the paper:** the directory experiment's "query→shard routing doesn't
generalize to code" was too strong. Routing is recoverable on code — but it takes a learned
(embedding) shard key *and* a learned router; lexical structure alone reproduces the directory
tax. The I/O reduction survives the swap intact (and improves), so this is a strict upgrade where
embeddings are affordable.

---

## Setup (frozen, blind, reproducible)

| | |
|---|---|
| Repo | `facebook/react` @ `ad78e251e2f6` (same shallow clone, `.cache/repos/react`) |
| Files indexed | 6 582 source files (identical corpus + summarizer as the directory baseline) |
| Shards (K) | **46, a priori** — matches the 46 directory shards so granularity is fair |
| Eval queries | the **same 28 frozen** blind queries (`gold/codebase_queries.json`) |
| Within-shard retriever | bench.py's **UNCHANGED** BM25 + `recall_at_k` + `reads_for` (the full-corpus BM25, filtered to routed shards) |
| Shard key | content: semantic (bge-small summary embeddings) / lexical (TF-IDF summary signatures) / directory (baseline) |
| Router | semantic→cosine-to-centroid (primary) + BM25-over-shard (ablation); lexical/directory→BM25-over-shard |

**What is held constant (the scientific control).** Only two things vary across strategies:
(a) each file's `.shard` label and (b) the router that ranks shards. The per-file summary, the
file→Doc mapping, the full-corpus `BM25(to_docs(files))`, the within-shard retriever, the
`reads_for` byte model, the 20 480 B budget, `recall_at_k`, K=46, and the 28 queries are all
identical. `content_bench.py` imports and reuses `bench.py` and `codebase_bench.py` unchanged —
the published directory baseline stays byte-for-byte reproducible (and is re-asserted to print
0.143 / 0.393 / 0.107 / 28.6 / 89.7% / 45.2% on every run).

**Integrity protocol honored.** Clustering and labeling read **only file content** (`cf.summary`)
— never the gold relevance key, never the query text, never any score. Shard maps and routes are
frozen to `data/` *before* scoring; the scored result is a pure function of the frozen artifacts.
K=46, seed=0, k-means++ init, and 25 iterations were fixed a priori and never tuned against
scores (a K-sensitivity table is reported below as an honest control, not a selection). The
full-corpus R@10 is asserted identical (within 1e-9) across all four strategies — it is BM25 over
the same summaries, so it MUST be sharding-independent; the run prints
`full-corpus R@10 (sharding-independent): 0.393 — identical across all strategies ✓`.

**Determinism.** Two consecutive runs produce **byte-identical** frozen artifacts:

```
content-shards-semantic.json   sha256 881e4d30b2b25bb5…   (run 1 == run 2 == run 3)
content-shards-lexical.json    sha256 6876d781eb0cf1e6…   (run 1 == run 2 == run 3)
content-routes-semantic.json   sha256 2e3c428e9d9953ac…   (centroid-router routes, stable)
content-routes-lexical.json    sha256 61505641844b6514…
```

---

## Head-to-head (28 queries, K=46, budget = 20 480 B)

```
strategy                      rt@3   R@10full   R@10conf  tax pts   IO orc   IO rtd
-----------------------------------------------------------------------------------
directory                    0.143      0.393      0.107     28.6    89.7%    45.2%
semantic (centroid)          0.429      0.393      0.286     10.7    89.3%    84.2%
semantic (BM25 router)       0.321      0.393      0.179     21.4    89.3%    84.7%
lexical                      0.250      0.393      0.107     28.6    86.1%    78.0%
```

`rt@3` = routing recall@3 · `R@10full` = file-level Recall@10 on the full corpus
(sharding-independent, identical everywhere) · `R@10conf` = Recall@10 confined to the routed
top-3 shards · `tax pts` = (full − confined) × 100 · `IO orc/rtd` = read-count reduction vs the
monolithic flat manifest under oracle / BM25-routed shard selection.

### Per-class (which-file vs where-is)

| strategy | class | n | R@10 (full) | R@10 (confined) | route@3 |
|---|---|---:|---:|---:|---:|
| directory | where-is | 20 | 0.300 | 0.100 | 0.100 |
| directory | which-file | 8 | 0.625 | 0.125 | 0.250 |
| **semantic (centroid)** | where-is | 20 | 0.300 | **0.300** | **0.450** |
| **semantic (centroid)** | which-file | 8 | 0.625 | 0.250 | 0.375 |
| semantic (BM25 router) | where-is | 20 | 0.300 | 0.100 | 0.250 |
| semantic (BM25 router) | which-file | 8 | 0.625 | 0.375 | 0.500 |
| lexical | where-is | 20 | 0.300 | 0.150 | 0.300 |
| lexical | which-file | 8 | 0.625 | 0.000 | 0.125 |

The headline win is on **where-is** queries — exactly the class the directory baseline failed
worst. The centroid router takes where-is confined-recall 0.100 → **0.300** (it fully closes the
where-is tax: confined == full) and where-is routing 0.100 → 0.450. These are the open-ended
"where is X *implemented/handled*" queries whose answer file doesn't name a directory; the
semantic key lets a query about "the fiber work loop" reach the cluster of reconciler-internals
files without the query ever naming `react-reconciler`.

Machine-readable per-query data (all four strategies): `data/content-read-cost.csv`.

---

## Why it splits this way — semantic vs lexical vs directory

| | directory | lexical (TF-IDF) | semantic (bge centroid) |
|---|---|---|---|
| Shard key | top-level dir | TF-IDF of summary | embedding of summary |
| Shard size (median / max) | 1 / 4 111 files | balanced | balanced (17 / 98 / 903) |
| Routing recall@3 | 0.143 | 0.250 | **0.429** |
| Routing tax | 28.6 pts | 28.6 pts | **10.7 pts** |
| Routed I/O reduction | 45.2% | 78.0% | 84.2% |

Two separate mechanisms move two separate numbers:

1. **Balanced shards fix I/O, regardless of key quality.** Both content keys shatter the
   directory baseline's pathology — one `compiler/` shard holding 4 111 test fixtures (37 reads),
   most other shards holding one file. Content clusters are size-balanced (semantic: median 98,
   max 903 of 6 582), so the routed-path I/O reduction jumps 45% → ~80% for *both* lexical and
   semantic. This is purely a partition-balance effect and needs no semantics.

2. **Only semantic similarity fixes routing.** Lexical clustering groups files that share
   *surface tokens* in their summaries — but React's file summaries are dominated by boilerplate
   (`symbols:`, `const`, `export`, `function`), so TF-IDF clusters on syntax, not topic, and a
   query like "where is the work loop" still doesn't lexically match the cluster. The bge
   embedding collapses that surface noise: the reconciler-internals files
   (`ReactFiberWorkLoop`, `ReactFiberHooks`, `ReactFiberLane`, `ReactFiber`) land in a few
   topically-coherent clusters, and the centroid router — which embeds the query in the same
   space — reaches them. Inspecting the frozen map: cb-01 ("fiber work loop") routes correctly
   into its cluster in the top-3; cb-02 ("hooks like useState") does too. The wins are
   concentrated exactly where surface-lexical routing is blind.

The ablation isolates the two contributions: semantic *key* + BM25 router = 21.4-pt tax (the key
alone buys ~7 pts over directory); semantic *key* + centroid router = 10.7-pt tax (the router
buys another ~11). Both pieces help; the router is the bigger lever.

---

## Honest caveats (what could move these numbers, and what couldn't)

- **The centroid router is an optimistic upper bound — just as the directory router was.** It
  ranks shards by a 384-d centroid of *full* member embeddings; a real agent reading only a slim
  router file would route worse. The comparison to directory is apples-to-apples (both routers
  see full shard contents), so the *delta* is fair, but the absolute 0.429 / 10.7 are ceilings.
- **Shard labels are noisy.** The human-readable label is the top-6 TF terms of each cluster's
  summaries; React summaries are boilerplate-heavy, so labels read like `symbols const let
  function` rather than `reconciler fiber hooks`. The labels are interpretability metadata only —
  they never touch routing or scoring (the centroid router routes on vectors, not labels) — but
  they make the frozen map harder to eyeball. A stopword-filtered labeler would help readability;
  it was deliberately *not* added to avoid any appearance of post-hoc tuning.
- **K is robust, not tuned.** Headline is K=46 (a priori = directory shard count). Sensitivity:

  | K | semantic tax (pts) | lexical tax (pts) |
  |---:|---:|---:|
  | 20 | −3.6 | 32.1 |
  | **46** | **10.7** | **28.6** |
  | 80 | −7.1 | 35.7 |

  Semantic beats directory's 28.6 at every K (and goes *negative* at K=20/80 — confining to a few
  hundred files promotes the gold file above rank 10 where the full 6 582-file BM25 buried it);
  lexical never materially beats directory at any K. The finding is not a lucky K.
- **Full-corpus recall is still the ceiling.** R@10 (full) = 0.393 caps confined recall: routing
  to the right shard can't surface a file BM25 never ranks. Semantic routing closes most of the
  *gap to that ceiling* (0.286 of 0.393 on where-is it fully closes it); a richer summarizer would
  raise the ceiling itself, orthogonally.
- **Corpus is noise-heavy** (4 111 of 6 582 files are `compiler/` test fixtures) and it's
  **n = 1 codebase, 28 queries**. Directional, not a leaderboard. The carry-forward finding is
  structural: *the routing tax is a property of the shard KEY, and a semantic key removes most of
  it.*
- **Determinism is seed-bound.** Semantic k-means uses `np.random.default_rng(0)` + `np.random.
  seed(0)`, k-means++ init, 25 iters, argmax-first tie-breaks; lexical uses `random.Random(0)`
  with the same protocol. Verified byte-identical across runs (hashes above). Embeddings are read
  from the on-disk bge cache, so the assignment is a pure function of the cached vectors.

---

## Reproduce

```bash
# torch-free paths (stdlib only):
python3 kb_bench/content_bench.py --self-test           # tiny synthetic corpus → PASS
python3 kb_bench/content_bench.py --strategy directory   # re-asserts the published baseline
python3 kb_bench/content_bench.py --strategy lexical

# semantic path needs the benchmark venv (torch + sentence-transformers; bge-small in HF cache):
~/.venvs/kb-bench/bin/python kb_bench/content_bench.py --strategy semantic

# the head-to-head table (all four strategies; writes data/ artifacts + CSV):
~/.venvs/kb-bench/bin/python kb_bench/content_bench.py --strategy all

# honest K-sensitivity (headline stays K=46):
~/.venvs/kb-bench/bin/python kb_bench/content_bench.py --strategy semantic --k-sweep
```

Frozen artifacts: `data/content-shards-{semantic,lexical}.json`,
`data/content-routes-{semantic,lexical}.json`, `data/content-read-cost.csv`.

---

## DRAFT — proposed replacement/addition for paper §5.6 *(for the Lead to route via kb-curator; not written to any vault)*

> **§5.6 The routing tax is a property of the shard key, not of code.** Our directory-sharding
> probe (§5.5) reported that read-budget sharding transfers to code as an I/O win but loses
> recall, because the query→shard routing the vault gets for free (page *type*) must be
> *retrieved* when the key is a directory — a 28.6-pt "routing tax." A controlled follow-up shows
> this tax is an artifact of the **key**, not of code. Holding the entire harness constant and
> varying *only* the shard label + router, we re-sharded `facebook/react` by **content** instead
> of location. A semantic key (k-means over bge-small embeddings of per-file summaries) with a
> cosine-to-centroid router cuts the tax **28.6 → 10.7 pts**, triples routing recall@3
> (0.143 → 0.429), and *raises* routed-path I/O reduction (45% → 84%, because content clusters are
> size-balanced where directories are not). A lexical (TF-IDF) key reproduces the directory tax
> exactly (28.6 pts) despite a higher routing hit-rate — surface tokens cluster on syntax, not
> topic. An ablation that keeps the semantic key but swaps in a BM25 router lands between
> (21.4 pts), so most of the lift is the *learned router* and the rest is the *learned key*. We
> conclude that read-budget sharding's recall-preservation is recoverable on code when the shard
> key is semantic: the precondition the vault enjoys (cheap query→shard routing) can be
> engineered, at the cost of an embedding index, rather than being intrinsic to typed corpora.
> *(n = 1 repo, 28 blind queries; centroid router is an optimistic upper bound matched to the
> directory router; result robust over K ∈ {20, 46, 80}.)*

## DRAFT — persona-update block *(for the Lead to route via kb-curator; not written to any vault)*

> **Update — codebase retrieval / sharding.** Earlier claim "query→shard routing doesn't
> generalize from the vault to code (28.6-pt routing tax)" is now **scoped, not retracted**: the
> tax is a property of the *directory* shard key. A **semantic content key** (cluster bge-small
> file-summary embeddings, route by cosine-to-centroid) cuts the tax to **10.7 pts**, triples
> routing recall@3 to 0.429, and improves routed I/O reduction to 84% on `facebook/react` / 28
> blind queries, deterministically. A **lexical** content key does *not* help (tax stays 28.6) —
> the routing signal is semantic. Bottom line: read-budget sharding's recall-preservation is
> *engineerable* on code with an embedding index; it is not intrinsic to typed corpora. Harness +
> the directory baseline are unchanged and still reproduce byte-for-byte; the new probe lives in
> `content_bench.py` / `RESULTS-content-sharding.md`.

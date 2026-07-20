# RESULTS — Does the read-budget-aware sharded manifest generalize to a real codebase?

**Question (the un-deferrable one for an n=1 architecture):** the Tier 0 *sharded manifest*
(router → per-type shard → page) cuts an agent's reads-per-query on the personal vault by
~64% with recall preserved (see `RESULTS-read-budget.md`). Does the **same idea** —
router → per-**directory** shard → file — give the same shape on a real, large public repo?

**Verdict: PARTIAL — the I/O-reduction generalizes strongly; the *retrieval quality* does not.**

- ✅ **Read-reduction generalizes (and then some).** Directory sharding cuts mean reads/query
  by **89.7%** (55 → 6 reads) under correct routing — a *larger* reduction than the vault's
  64%, because the flat code manifest is bigger (1.1 MB / 55 reads) and most directory shards
  are tiny (median 1 read).
- ❌ **Findability does not generalize.** A metadata-only manifest is a weak retrieval surface
  for code (file-level Recall@10 = **0.393**, vs 0.737 on the vault), and — the structural
  finding — **the codebase lacks the free query→shard routing signal the vault gets from page
  type**. An agent that must *retrieve* which directory to read picks the right shard only
  **14%** of the time (top-3); confining search to the routed shards collapses recall from
  0.393 → **0.107** (a **28.6-point routing tax**).

**One-line takeaway for the paper:** read-budget-aware sharding is an *I/O* optimization that
transfers to any tree-structured corpus, but its recall-preservation on the vault depends on a
property codebases don't share — that the query cheaply implies its shard. For code, the
manifest saves reads only if you *already know which directory to open*; you usually don't.

---

## Setup (frozen, blind, reproducible)

| | |
|---|---|
| Repo | `facebook/react` @ `ad78e251e2f6` (shallow clone, `.cache/repos/react`) |
| Files indexed | 6 582 source files (`.js/.ts/.md/.go/...`, skipping `node_modules`, build dirs) |
| Directory shards | 46 (monorepo container `packages/` sharded one level deeper → `packages/<pkg>`) |
| Eval queries | 28, **blind-authored** (`gold/codebase_queries.json`) |
| Retriever | bench.py's **UNCHANGED** BM25 + `recall_at_k` + `reads_for` (same harness as the vault) |
| Manifest entry | `` `path` — leading-comment + ≤14 top-level symbol names `` |

**Integrity protocol honored.** The 28 queries were authored by a sub-agent that read only the
React source — never the retriever, never any score — and every gold path was verified to
exist on disk (`test -f`). The directory-sharding adapter and its file-summarizer were written
**before** any score was seen; nothing was tuned against results (the summarizer's symbol cap,
license-strip, and path-tokenization are fixed, score-blind choices). Queries are frozen to
disk and scored by the unchanged harness. Re-running is byte-identical (verified twice).

## Read-count model (mirrors the vault exactly)

```
reads(file) = ceil(size_bytes / budget)            # budget = 20 480 B (Copilot 20 KB cap)
monolithic        = ceil(flat_manifest / budget) + answer-file reads     # one flat listing
sharded (oracle)  = ceil(router / budget) + ceil(gold_dir_shard / budget) + answer-file reads
sharded (routed)  = router + the BM25-picked top-3 dir shards + answer-file reads
```

`router` = 1 615 B (1 read; just the shard list + counts). `flat_manifest` = 1 117 441 B
(55 reads). Shard reads: min 1, median 1, max 37 (the `compiler/` package, 4 111 files of test
fixtures — the corpus is noise-dominated, which itself depresses recall).

---

## Results (28 queries, budget = 20 480 B)

```
regime                         mean manifest  mean total     R@10  rel/read
monolithic (flat listing)             55.00       58.50    0.393     0.007
sharded — oracle routing               2.50        6.00    0.393     0.065
sharded — BM25 routing (top-3)        28.54       32.04    0.107     0.003

read reduction (oracle routing): 89.7 %    (BM25 top-3 routing): 45.2 %
file-level Recall@10 (full corpus):           0.393
routing recall:  top-1 = 0.071   top-3 = 0.143
Recall@10 confined to BM25-routed top-3 shards: 0.107   (routing tax = 28.6 pts)
```

### Per-class

| class | n | mono reads | oracle reads | R@10 | route@1 | route@3 | R@10 (routed) |
|---|---:|---:|---:|---:|---:|---:|---:|
| which-file | 8 | 56.4 | 3.6 | **0.625** | 0.125 | 0.250 | 0.125 |
| where-is | 20 | 59.4 | 7.0 | 0.300 | 0.050 | 0.100 | 0.100 |

`which-file` queries do better (0.625) because they tend to be lexically close to the filename
(e.g. "feature flags" → `ReactFeatureFlags.js`); BM25 over path-words catches those. Open-ended
"where is X *handled/implemented*" queries (0.300) miss because the answering symbol
(`performUnitOfWork`, `renderWithHooks`) lives deep in a 4 000-line file, past the manifest's
14-symbol summary, and the query words don't appear in the path.

### Read-budget sweep (recall is budget-invariant; oracle reduction is stable)

| budget (B) | mono total | oracle total | reduction | R@10 |
|---:|---:|---:|---:|---:|
| 4 096 | 288.1 | 21.9 | 92 % | 0.393 |
| 8 192 | 144.9 | 11.9 | 92 % | 0.393 |
| 16 384 | 73.2 | 6.9 | 91 % | 0.393 |
| **20 480** | **58.5** | **6.0** | **90 %** | **0.393** |
| 32 768 | 37.4 | 4.4 | 88 % | 0.393 |
| 65 536 | 19.6 | 3.6 | 82 % | 0.393 |

Machine-readable per-query data: `data/codebase-read-cost.csv`.

---

## Why it splits this way — vault vs codebase

| | Vault (Tier 0) | Codebase (this experiment) |
|---|---|---|
| Shard key | page **type** | top-level **directory** |
| Query → shard routing | **~free** — a "concept" query implies the concepts shard | **must be retrieved** — "where is the work loop" doesn't name a directory |
| Routing recall (top-3) | ~1.0 (deterministic from type) | **0.143** |
| Manifest as a retrieval surface | curated title + aliases per page | leading-comment + truncated symbol list per file |
| File/page-level Recall@10 | 0.737 | 0.393 |
| Read reduction (correct routing) | 64 % | **90 %** |

The read-budget *mechanism* is corpus-agnostic and transfers cleanly — sharding always turns
one big linear scan into router + one small shard. What does **not** transfer is the vault's
lucky property that **the query cheaply reveals its shard**. The vault routes on page *type*,
which the agent already knows; a codebase would have to route on *directory*, which is exactly
the thing the user is asking the system to find. So the sharding that saves 90% of reads also
fragments the corpus into 46 pieces that an agent can't reliably choose between — and the
moment you confine retrieval to a guessed shard, recall craters.

## Honest caveats (what could move these numbers, and what couldn't)

- **A richer summarizer would lift file-level recall**, not routing recall. The manifest entry
  is a leading comment + ≤14 symbols; a full symbol table or signatures would help large files.
  But that's an *index-quality* fix orthogonal to the structural routing problem — even a
  perfect within-shard retriever can't help if the right shard is never opened.
- **Routing recall (0.143) is an optimistic upper bound.** The routing retriever ranks shards
  using their *full* contents; a real agent reading only the 1.6 KB router (shard names +
  counts) would route even worse. BM25's length normalization also penalizes the big, correct
  `react-reconciler`/`react-dom` shards — a real effect that hurts directory routing further.
- **Corpus is noise-heavy** (4 111 of 6 582 files are `compiler/` test fixtures). That is the
  honest state of the repo and depresses recall realistically; a `--containers`-tuned or
  test-filtered manifest is left as future work but, again, doesn't address routing.
- **n = 1 codebase, 28 queries.** Directional, not a leaderboard. The finding to carry forward
  is qualitative and structural: *I/O reduction generalizes; query→shard routing does not.*

## Reproduce

```bash
# 1. (one-time) shallow clone — already cached under .cache/ (gitignored)
git clone --depth 1 https://github.com/facebook/react.git \
    .cache/repos/react

# 2. run the directory-sharded generalization benchmark (stdlib-only; deterministic)
python3 kb_bench/codebase_bench.py \
    --repo kb_bench/.cache/repos/react \
    --gold kb_bench/gold/codebase_queries.json \
    --csv  data/codebase-read-cost.csv
```

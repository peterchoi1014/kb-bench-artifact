# RESULTS — Read-budget as a first-class retrieval metric (vault)

**What this memo does:** turns the central systems-track claim — *"the Tier 0 sharded
manifest reduces reads-per-query while preserving Recall@10"* — from an **architectural
assertion** (`docs/RETRIEVAL_ARCHITECTURE.md`: "27 → 2-3 reads, ~89–93 % fewer") into a
**measured, reproducible, instrumented benchmark output**. The instrument lives in the
stdlib-only core of `bench.py` (`--read-cost`); it reads the real manifest
byte-sizes off disk and the real gold pages, and is deterministic.

**Headline (measured, not asserted):** on the live vault the sharded manifest cuts
mean reads-per-query by **63.8 %** (flat baseline) / **50.2 %** (conservative registry
baseline) at the 20 KB read budget, while BM25 **Recall@10 stays 0.737** (identical across
regimes — sharding changes I/O, not ranking). On the cleanest single-entity lookups
(`exact` class) the reduction is **77 %**. The asserted **89–93 %** is **optimistic**: it
assumed every shard fits in one 20 KB read, but the vault has grown so that `concepts.md`
is 96 KB (5 reads) and `graph.md` is 128 KB (7 reads).

---

## The read-count model (what `--read-cost` computes)

An agent reads files in truncated chunks — the GitHub Copilot CLI caps each read at 20 KB.
So the cost unit is **reads**, not seconds or bytes:

```
reads(file) = ceil(size_bytes(file) / budget)         # budget default = 20480 B
```

Per query, with gold page(s) of known type(s):

| Regime | Manifest reads (locate the page) | + Answer-page reads |
|---|---|---|
| **monolithic** | `ceil(monolithic_bytes / budget)` — scan one flat manifest | `Σ ceil(page / budget)` |
| **sharded (Tier 0)** | `ceil(router/budget)` + `Σ ceil(type_shard/budget)` (+ `graph.md` for multi-hop/sensemaking) | `Σ ceil(page / budget)` |

Answer-page reads are **identical** in both regimes (they cancel in the reduction) but are
included in `mean total` so the absolute end-to-end cost is honest. Two monolithic
baselines are reported so the reduction can't be accused of cherry-picking:

- **flat** = 6 type shards **+ graph.md** = 439 522 B → 22 reads. This matches the
  historical pre-sharding flat `_index.md` (~525 KB / ~27 reads) that Tier 0 replaced.
- **registry** = 6 type shards only = 311 762 B → 16 reads (conservative; "all page metadata").

Manifest byte-sizes are read live off disk, so the model is auditable from `ls -l`:

```
router  wiki/_index.md            2 493 B ->  1 read
        wiki/_index/concepts.md  95 870 B ->  5 reads
        wiki/_index/projects.md  47 411 B ->  3 reads
        wiki/_index/people.md    35 434 B ->  2 reads
        wiki/_index/decisions.md 24 479 B ->  2 reads
        wiki/_index/tools.md     59 821 B ->  3 reads
        wiki/_index/meetings.md  48 747 B ->  3 reads
        wiki/_index/graph.md    127 760 B ->  7 reads
```

---

## Measured result (52 gold queries, 369 pages, budget = 20 480 B, baseline = flat)

```
regime                 mean manifest  mean total     R@10  rel/read
monolithic (flat)              22.00       24.15    0.737     0.031
sharded (Tier 0)                7.96       10.12    0.737     0.073

manifest-read reduction: 63.8 %   end-to-end reduction: 58.1 %
relevance-per-read: 0.031 -> 0.073  (2.4x)
```

### Per-class — where the reduction is real, and where it isn't

| class | mono manifest | sharded manifest | mono total | sharded total | R@10 | manifest reduction |
|---|---:|---:|---:|---:|---:|---:|
| exact (n=10) | 22.0 | 5.1 | 23.0 | 6.1 | 1.000 | **77 %** |
| provenance (n=6) | 22.0 | 3.5 | 23.0 | 4.5 | 1.000 | **84 %** |
| semantic (n=21) | 22.0 | 5.7 | 23.1 | 6.8 | 0.667 | **74 %** |
| multihop (n=9) | 22.0 | 15.2 | 26.7 | 19.9 | 0.615 | 31 % |
| sensemaking (n=6) | 22.0 | 14.3 | 27.2 | 19.5 | 0.467 | 35 % |

**Interpretation.** Single-target lookups — the dominant agent operation (`exact`,
`provenance`, `semantic`: 37 of 52 queries) — get a **74–84 %** read reduction. Multi-hop
and sensemaking queries get only **31–35 %**, and *honestly so*: their answers span several
linked pages across several types, so the read protocol legitimately pulls `graph.md`
(7 reads) **plus** multiple type shards **plus** multiple answer pages. The architecture's
benefit is real but **class-dependent**, and the aggregate is dragged down by the multi-hop
classes — a fact the headline "89–93 %" hid.

### Why the asserted "27 → 2-3 reads / 89–93 %" is optimistic

1. **Shards outgrew one read.** The projection assumed each shard ≤ 20 KB (= 1 read). Today
   `concepts.md` = 5 reads, `graph.md` = 7. A named-concept lookup is router + concepts =
   **6** manifest reads, not 2.
2. **It counted only the best single-shard case.** The real workload includes multi-type
   and multi-hop queries that read several shards + `graph.md`.

The corrected, measured story: **~64 % fewer manifest reads overall (flat baseline),
77 % on clean single-entity lookups, recall untouched** — still a strong systems result,
now defensible.

---

## Read–recall tradeoff (the "relevance per read" frontier)

Recall is budget-invariant (the ranker doesn't change), so the frontier is parameterised
by the per-read budget `B`. Sharding dominates monolithic at **every** budget — same recall,
strictly fewer reads, strictly higher relevance-per-read:

| budget (B) | mono manifest | sharded manifest | reduction | R@10 | rel/read (sharded) |
|---:|---:|---:|---:|---:|---:|
| 4 096 | 108.00 | 32.85 | 70 % | 0.737 | 0.020 |
| 8 192 | 54.00 | 17.02 | 68 % | 0.737 | 0.037 |
| 16 384 | 27.00 | 9.17 | 66 % | 0.737 | 0.064 |
| **20 480** | **22.00** | **7.96** | **64 %** | **0.737** | **0.073** |
| 32 768 | 14.00 | 5.13 | 63 % | 0.737 | 0.104 |
| 65 536 | 7.00 | 3.58 | 49 % | 0.737 | 0.133 |

Machine-readable: `data/read-cost.csv` (per-query rows + the sweep), for the
paper to plot the Recall@10-vs-mean-reads "relevance per read" figure.

---

## Reproduce (deterministic — identical across two runs, verified)

```bash
# headline metric + per-class + budget sweep (flat baseline, 20 KB read)
python3 kb_bench/bench.py --vault ~/obsidian/the vault --read-cost

# conservative registry baseline (50.2 %)
python3 kb_bench/bench.py --vault ~/obsidian/the vault --read-cost --read-baseline registry

# emit per-query + sweep CSV for plotting
python3 kb_bench/bench.py --vault ~/obsidian/the vault --read-cost \
        --read-csv kb_bench/data/read-cost.csv

# sweep a custom read budget
python3 kb_bench/bench.py --vault ~/obsidian/the vault --read-cost --read-budget 32768
```

Stdlib-only; no venv, no torch. `python3 kb_bench/bench.py --self-test` still PASSes
torch-free (the read-budget model is pure-stdlib core). Numbers are computed from live
file-sizes + the frozen `gold/queries.json`; re-running yields byte-identical output unless
the vault itself changes.

## Caveats / honesty notes

- Recall is **0.737** here, not the **0.774** quoted in older memos — the vault has grown
  to 369 indexed pages since that snapshot. The read-budget metric is **orthogonal** to
  recall (same BM25 ranker in both regimes), so "recall preserved" holds by construction;
  the absolute number just tracks the current corpus.
- The sharded cost assumes **correct routing** (the gold page's type → its shard). The
  router→shard map is deterministic given the page type, so for these gold queries routing
  is exact; a real agent that mis-routes would read an extra shard (still ≪ monolithic).
- `changelog.md` is excluded from the monolithic baseline (it is generation history, never
  read to answer a query); including it would inflate the reduction.

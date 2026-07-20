# RESULTS — CORI + ReDDE resource-selection router baselines (roadmap #2a)

> Generated 2026-06-18 from `python3 kb_bench/resource_selection.py`. Stdlib-only, deterministic
> (byte-identical re-runs; the program prints a `REPORT-DIGEST` line over every computed number —
> here `961e9f136a3eaaa6…`). This is a **baseline-measurement + positioning** memo: no model / LLM
> is invoked, no shard construction or gold is changed, and **no final research verdict is drawn**
> here — the numbers and the declared positioning are presented for **operator review**.
>
> Companion to `RESULTS-codebase-generalization.md` (the directory-sharded read-budget harness),
> `RESULTS-second-repo-generalization.md` (the ordinal routing-tax predictor across shard *keys*),
> and the agent-trace memos `RESULTS-agent-trace-llm-v3-internal-endpoint.md` (react) /
> `RESULTS-agent-trace-llm-v4-django.md` (django, frontier `gpt-4.1`).
>
> **Reproduce:**
> ```bash
> # corpora, pinned (same as the rest of the harness)
> git clone https://github.com/facebook/react.git  kb_bench/.cache/repos/react
> git -C kb_bench/.cache/repos/react  checkout ad78e251e2f64638a326c038fe130b5ed00a2726
> git clone https://github.com/django/django.git    kb_bench/.cache/repos/django
> git -C kb_bench/.cache/repos/django checkout 879e5d587b84e6fc961829611999431778eb9f6a   # tag 4.2
> # the experiment (stdlib only; no venv / torch / numpy needed)
> python3 kb_bench/resource_selection.py --self-test                         # PASS
> python3 kb_bench/resource_selection.py --csv kb_bench/data/resource-selection.csv
> # integrity / regression of the UNCHANGED harness it reuses
> python3 kb_bench/bench.py          --self-test                             # PASS
> python3 kb_bench/codebase_bench.py --repo kb_bench/.cache/repos/react  --gold kb_bench/gold/codebase_queries.json
> python3 kb_bench/codebase_bench.py --repo kb_bench/.cache/repos/django --gold kb_bench/gold/codebase_queries_django.json --containers django
> ```

## Why this memo exists — the "relabeling attack"

A reviewer can claim the paper's routing-loss / ordinal predictor is **"just resource selection
with a new name."** This memo defends against that the honest way: it drops the two **canonical,
published** resource-selection algorithms into the *same frozen harness* as query-time shard
**routers**, and measures their **routing recall** against the router the harness already had, the
Oracle, and the frontier agent — on the code corpora where query→directory routing is non-trivial.

* **CORI** — Callan, *Distributed Information Retrieval* (2000): the standard collection-selection
  inference network (per-collection lexical belief).
* **ReDDE** — Si & Callan, *Relevant Document Distribution Estimation* (SIGIR 2003): rank a central
  sample, then estimate each collection's share of the global relevant set.

Both are **query-time shard rankers**: they consume the query and rank shards per query. We
acknowledge up front that the existing `codebase_bench.shard_router` (BM25-over-shard) is itself
**CORI-flavored** — a per-shard lexical belief — so CORI here is the canonical sibling of a router
the harness already had; we add the *textbook* CORI and ReDDE and compare.

## Algorithms (exact formulas) and the pre-declared constant

Both routers operate over the **DIRECTORY** shard key the harness already builds
(`codebase_bench.load_repo` → `CodeFile.shard`; containers: react `{"packages"}`, django
`{"django"}`), reusing the **per-file summaries** as the text — the same text the manifest exposes —
tokenized with the **unchanged** `bench.tokenize`.

**CORI.** For query `q` and shard `s`, with `K` = total #shards:

```
T = df_s / (df_s + 50 + 150 * cw_s / mean_cw)
      df_s    = # files in shard s whose summary contains the term
      cw_s    = shard s total term count (Σ summary-token lengths, with multiplicity)
      mean_cw = mean cw over the K shards
I = log((K + 0.5) / cf) / log(K + 1.0)
      cf      = # shards whose summary corpus contains the term
belief(term, s) = 0.4 + 0.6 * T * I
score(s)        = Σ over (unique) query terms of belief(term, s)
```

Rank shards by `score` desc, ties broken by shard label (ascending). Query terms absent from
**every** shard (`cf = 0`) are skipped — `I` is undefined and such a term adds the same `0.4`
baseline to every shard, so it cannot change the ranking.

**ReDDE** (exact-central-sample variant). Rank the **full corpus** for `q` with the **unchanged**
`bench.BM25` — specifically `BM25(codebase_bench.to_docs(files))`, the *same* full-corpus ranker the
read-budget harness already uses — take the **top-N** files, count how many of those top-N belong to
each shard, and rank shards by that count desc (ties broken by shard label, ascending). Because we
hold the **entire** corpus, the central sample is **exact**: there is no sampling/estimation noise,
which is the most favorable possible setting for ReDDE.

> **Pre-declared constant (fixed before any number was read):** ReDDE central-sample depth
> **N = 100** (`REDDE_N` in the source). N = 100 is ~1.5 % of react's 6 582 files and ~3.5 % of
> django's 2 877 files.

## Results — routing recall (route@k = gold file's shard in the router top-k)

Single-target gold (one gold file → one gold shard): react `gold/codebase_queries.json` (28 queries,
46 directory shards) and django `gold/codebase_queries_django.json` (24 queries, 24 directory
shards). Both corpora are pinned; **0 gold paths missing** from either corpus. Higher is better;
Oracle = 1.0 by construction.

### react — facebook/react @ `ad78e251e2f6` (6 582 files · 46 dir shards · 28 queries)

| method | route@1 | route@3 |
|---|---:|---:|
| CORI | 0.107 | 0.321 |
| ReDDE (N=100) | 0.214 | 0.571 |
| BM25-router (existing `shard_router`) | 0.071 | 0.143 |
| **Oracle** | **1.000** | **1.000** |
| agent `gpt-4.1` (cited, context) | — | — |

> agent context: gpt-4.1 (2025-04-14, the internal endpoint) **directory** success@R=10 = **0.786** (22/28) at
> **~2.3 reads** — `RESULTS-agent-trace-llm-v3-internal-endpoint.md`. This is a *reach-the-gold-file-within-
> budget* success rate (it subsumes routing), **not** a route@k, shown only for context.

### django — django/django @ `879e5d587b84` (tag 4.2; 2 877 files · 24 dir shards · 24 queries)

| method | route@1 | route@3 |
|---|---:|---:|
| CORI | 0.083 | 0.667 |
| ReDDE (N=100) | 0.042 | 0.458 |
| BM25-router (existing `shard_router`) | 0.333 | 0.667 |
| **Oracle** | **1.000** | **1.000** |
| agent `gpt-4.1` (cited, context) | — | — |

> agent context: gpt-4.1 (2025-04-14, the internal endpoint) **directory** success@R=10 = **0.958** (23/24) at
> **~2.2 reads** — `RESULTS-agent-trace-llm-v4-django.md`. Same caveat: reach-the-file success,
> not route@k.

**Cross-check / invariant.** The BM25-router rows are produced by the harness's existing
`shard_router` and reproduce `codebase_bench.py` **exactly** — react `route@1=0.071, route@3=0.143`;
django `route@1=0.333, route@3=0.667` — confirming this module measures the same quantity the
harness already reported, only with two more rankers added.

**Reading the table (numbers only).** No resource-selection method dominates: on react the published
CORI/ReDDE *beat* the existing BM25-router (ReDDE best at 0.214 / 0.571); on django the existing
BM25-router is best at route@1 (0.333) while CORI ties it at route@3 (0.667) and ReDDE trails. Every
resource-selection method, on both corpora, sits in the **BM25-router band**, far **below the
Oracle** (1.0) and **below the frontier agent's** directory competence (0.786 react / 0.958 django).
That is the whole point of the experiment (see positioning) — not a ranking of CORI vs ReDDE.

## Declared positioning (declared in the source before any number was read)

Resource selection is a **query-time shard RANKER**: it needs the query and ranks shards *per query*.
It therefore does **NOT**, and structurally **cannot**, do either of the paper's two contributions:

1. **It does not certify, a-priori / at design time, whether a shard KEY is lossless** for a corpus.
   The paper's impossibility result is a property of the **key** (a partition of the file set),
   computed with **no query**. CORI/ReDDE produce nothing at design time — give them no query and
   they output no ranking.
2. **It does not predict the routing-tax ORDERING across shard keys.** The paper's ordinal predictor
   ranks **keys** (directory vs semantic vs lexical, across `route_topk`) — again query-free, an
   ordering *over partitions*. Resource selection ranks **shards within one fixed key**, per query;
   it says nothing about how one key's routing tax compares to another's.

So the paper's novel contributions are **orthogonal** to resource selection, and this experiment
**supports** that conclusion: CORI/ReDDE are *yet another query-time router*, living in the
BM25-router band below the Oracle and out-routed by the frontier agent. The relabeling attack — "the
ordinal predictor is just resource selection" — fails on the kind mismatch (per-query shard ranking
≠ query-free a-priori key certification ≠ query-free cross-key tax ordering), not on a score.

## Honest threats / caveats

* **Summary-only text.** Both routers see only the per-file summaries (`codebase_bench.summarize`:
  leading description + top-level symbol names). A production CORI/ReDDE could index full file
  bodies; that might raise absolute routing recall. It would **not** change the *kind* argument
  above (still a per-query shard ranker), which is the claim this memo makes.
* **ReDDE representation choice.** ReDDE inherits the harness's full-corpus ranker
  `BM25(to_docs(files))` (title = path words ×3, alias = basename ×2, body = summary ×1) as its exact
  central sample — chosen so ReDDE's central-sample ranking *is* the harness's full-corpus file
  ranking (genuine "exact sample", maximal reuse, no new ranking variant). A pure-summary BM25 would
  be a defensible alternative; declared, not silently chosen. **N = 100** is pre-declared, not tuned;
  ReDDE@N is not swept (sweeping N would be parameter-fishing against a fixed gold).
* **CORI constants.** The `50 / 150 / 0.4 / 0.6` constants are Callan's canonical defaults, not tuned
  to these corpora. Summing belief over **unique** query terms is the standard set-of-terms reading;
  declared.
* **Single-target gold, small n.** n = 28 (react) / 24 (django); route@k is a mean of 0/1 hits, so
  cells move in ~3.6 % (react) / ~4.2 % (django) steps. These are **baselines for positioning**, not
  a powered comparison of CORI vs ReDDE; no statistical claim is made about CORI-vs-ReDDE ordering.
* **Agent numbers are CITED, not recomputed**, and are a *reach-the-file success@R=10*, a different
  (more permissive, end-to-end) quantity than route@k — shown only to locate the resource-selection
  band relative to a frontier agent, never as a like-for-like cell.
* **BM25-router is CORI-flavored.** We do not claim CORI is "new" to this harness; we claim the
  *canonical* CORI/ReDDE land in the same band as the router already present — which is exactly the
  positioning evidence we want.

## Artifacts

* Code: `kb_bench/resource_selection.py` (stdlib, deterministic, `--self-test`).
* CSV: `kb_bench/data/resource-selection.csv` (per corpus × method × {route@1, route@3}, `computed`).
* Determinism digest: `REPORT-DIGEST sha256=961e9f136a3eaaa640a462582b5829d9ee13c77e27e8bf93d73443c16c24b2ca`.
* Self-test digest (bundled example corpus): `sha256=526573000d1b7d25…`, `PASS`.

## Status — STOP for operator review

The numbers and the declared positioning are presented above. **No final research verdict is drawn
in this memo** (e.g. "the relabeling attack is fully defeated") — that is an operator call. Open
items the operator may want before any verdict: (a) whether a full-body CORI/ReDDE variant is worth
running, (b) whether to add a like-for-like *agent route@k* (vs the cited success@R), (c) whether the
positioning paragraph is the wording to lift into the paper's related-work / threats section.

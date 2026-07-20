# RESULTS — fifth-corpus generalization (GitHub Docs, non-code docs)

> Generated 2026-06-23 from `kb_bench/fifth_corpus_githubdocs.py`.
> This is a pre-registered, blind-gold, no-tuning Stage-B extension to a
> fifth structurally distinct public corpus: `github/docs`, pinned to
> `6bbac12f692331057f64881bba6232c15e1e1fe8`. The indexed corpus is public
> Markdown documentation under `content/`, with repo app/source/support trees
> excluded by the driver through unchanged `codebase_bench.load_repo`.
>
> Gold was authored blind to all routing/BM25/score outputs and committed
> alone first: `c3ca372976742a752cf78534b8f6ec3472e019d3`
> (`test: add blind GitHub Docs gold`). Deterministic re-run reproduced the
> same digest:
> `REPORT-DIGEST sha256=c5ccd13c96fca8acc92c5baa0c2ea80e81993f1b0e3b6b1ff4eb58beb2b337d7`.

## Pre-registration (frozen before scoring)

Frozen in the gold-file `_protocol` fields before any score was observed:

- **Corpus:** `github/docs`, pinned to
  `6bbac12f692331057f64881bba6232c15e1e1fe8`.
- **Gold:** N = 48 mixed queries, authored from corpus tree/content only:
  24 single-target (`codebase_queries_githubdocs.json`) + 24 multi-target
  (`codebase_multitarget_queries_githubdocs.json`).
- **Shard keys:** directory via unchanged `codebase_bench.shard_key` with
  `containers={"content"}`; semantic and lexical via unchanged
  `content_bench` builders, K matched to directory K.
- **H5-1:** PASS iff oracle-routing mean read-reduction is ≥ 50% at **some**
  budget on the frozen frontier `{4096,8192,16384,20480,32768,65536}` B/read.
- **H5-2:** PASS iff predicted shard-key routing-tax ordering exactly matches
  measured ordering at `route_topk=3` (Kendall τ = 1.0).
- **Meta:** recompute Fisher-z over non-degenerate per-corpus Spearmans:
  react, django, kubernetes, and this corpus; exclude HugoDocs ρ = 1.0.

## Corpus and frozen artifacts

| item | value |
|---|---:|
| repo | `github/docs` |
| commit | `6bbac12f692331057f64881bba6232c15e1e1fe8` |
| indexed files | 3660 |
| directory shard K | 38 |
| gold queries | 48 (24 single, 24 multi) |
| directory shard map sha | `50896474423399ec…` |
| semantic shard map sha | `0708f455a39b684e…` |
| lexical shard map sha | `997ddffe79aadef6…` |

Excluded dirs: `.agents`, `.devcontainer`, `.github`, `assets`, `config`,
`contributing`, `data`, `patches`, `src`, plus unchanged default skips.

## H5-1 — directory read-budget

Default budget = 20,480 B/read, k = 10.

| regime | mean manifest reads | mean total reads | R@10 |
|---|---:|---:|---:|
| monolithic flat listing | 18.00 | 21.35 | 0.754 |
| sharded — oracle routing | 2.67 | 6.02 | 0.754 |
| sharded — BM25 routing top-3 | 5.77 | 9.12 | 0.789 |

- Oracle read-reduction at 20 KB: **71.8%**
- Best frontier oracle read-reduction: **84.3% at 4,096 B/read**
- BM25 top-3 read-reduction at 20 KB: **57.3%**
- Routing recall: top-1 = 0.938, top-3 = 1.000

### Read-budget frontier

| budget (B) | mono total | oracle total | reduction | R@10 |
|---:|---:|---:|---:|---:|
| 4096 | 95.29 | 14.96 | 84.3% | 0.754 |
| 8192 | 48.90 | 8.96 | 81.7% | 0.754 |
| 16384 | 25.44 | 6.25 | 75.4% | 0.754 |
| 20480 | 21.35 | 6.02 | 71.8% | 0.754 |
| 32768 | 14.06 | 5.31 | 62.2% | 0.754 |
| 65536 | 8.96 | 4.96 | 44.7% | 0.754 |

**H5-1 mechanical result:** 84.3% ≥ 50% at 4,096 B/read → **PASS**.

## H5-2 — predictor shard-key ordering

At `route_topk=3`, routing tax = full-corpus recall − routed recall.

| key | predicted tax (pts) | measured tax (pts) | full R@10 | routed R@10 |
|---|---:|---:|---:|---:|
| directory | 0.0 | -3.4 | 0.754 | 0.789 |
| semantic | 73.0 | 72.9 | 0.754 | 0.025 |
| lexical | 0.0 | 0.0 | 0.754 | 0.754 |

- Predicted order: `TIE` (directory and lexical both 0.0 predicted tax)
- Measured order: `semantic > lexical > directory`
- Kendall τ = **0.6667**

**H5-2 mechanical result:** τ = 0.6667 ≠ 1.0 → **FAIL**.

## 9-cell table for corpus-level meta-analysis

| key | topk | C | beta | ceil | predRR | measRR | predTax | measTax |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| directory | 1 | 1.000 | 0.754 | 1.000 | 0.700 | 0.797 | 5.4 | -4.3 |
| directory | 2 | 1.000 | 0.754 | 1.000 | 0.733 | 0.801 | 2.1 | -4.7 |
| directory | 3 | 1.000 | 0.754 | 1.000 | 0.754 | 0.789 | 0.0 | -3.4 |
| semantic | 1 | 0.994 | 0.754 | 0.992 | 0.024 | 0.025 | 73.0 | 72.9 |
| semantic | 2 | 0.994 | 0.754 | 1.000 | 0.024 | 0.025 | 73.0 | 72.9 |
| semantic | 3 | 0.994 | 0.754 | 1.000 | 0.024 | 0.025 | 73.0 | 72.9 |
| lexical | 1 | 0.994 | 0.754 | 0.992 | 0.748 | 0.746 | 0.6 | 0.8 |
| lexical | 2 | 0.994 | 0.754 | 1.000 | 0.754 | 0.754 | 0.0 | 0.0 |
| lexical | 3 | 0.994 | 0.754 | 1.000 | 0.754 | 0.754 | 0.0 | 0.0 |

GitHub Docs 9-cell Spearman(predTax, measTax) = **0.5639**.

## k=4 Fisher-z corpus meta-analysis

HugoDocs is excluded because its ρ = 1.0 is Fisher-z degenerate. Included
corpora are react, django, kubernetes, and GitHub Docs:

| corpus | n cells | Spearman ρ |
|---|---:|---:|
| react | 9 | 0.9500 |
| django | 9 | 0.9328 |
| kubernetes | 9 | 0.8358 |
| githubdocs | 9 | 0.5639 |

Fisher-z meta over k = 4 non-degenerate corpora: **ρ = 0.8715**, 95% CI
**[0.7348, 0.9401]**.

## Mechanical pre-registered outcomes

| hypothesis | criterion | number | PASS/FAIL |
|---|---|---:|:---:|
| H5-1 | oracle read-reduction ≥ 50% at some frontier budget | 84.3% | **PASS** |
| H5-2 | predicted key-tax order matches measured order / Kendall τ = 1.0 | τ = 0.6667 | **FAIL** |

No final verdict is pronounced here; this memo stops at frozen artifacts and
mechanical PASS/FAIL.

`REPORT-DIGEST sha256=c5ccd13c96fca8acc92c5baa0c2ea80e81993f1b0e3b6b1ff4eb58beb2b337d7`

## Reproduce

```bash
git clone --depth 1 https://github.com/github/docs.git kb_bench/.cache/repos/github-docs
git -C kb_bench/.cache/repos/github-docs checkout 6bbac12f692331057f64881bba6232c15e1e1fe8
~/.venvs/finetune/bin/python kb_bench/fifth_corpus_githubdocs.py

python3 kb_bench/bench.py --self-test
python3 kb_bench/content_bench.py --self-test
python3 kb_bench/stats.py --self-test
git diff --exit-code -- \
  kb_bench/codebase_bench.py kb_bench/content_bench.py kb_bench/predictor.py \
  kb_bench/stats.py kb_bench/agent_bench.py
```

## Honest threats

- **Single-author gold.** The 48 queries were authored by one person reading
  docs; multi-target co-relevance is judgemental.
- **Docs-corpus scope.** The driver excludes GitHub Docs app/source/support
  trees to keep the corpus documentation-shaped; that also excludes the
  `content/contributing` section because it matches the support-dir skip name.
- **Product-family semantics.** GitHub Docs is a large SaaS documentation site,
  not a private knowledge wiki; it broadens non-code coverage but is not the
  same genre as a personal or community wiki.
- **Rank promotion yields negative directory tax.** Directory routing at top-3
  covers all gold shards and filtering removes competitors, so routed R@10 can
  exceed full-corpus R@10. The predictor represents this as zero tax, producing
  the pre-registered H5-2 failure through a tie.
- **Cells are not iid.** As in prior memos, topk cells reuse the same queries,
  so corpus-level Spearman/meta summaries are directional.

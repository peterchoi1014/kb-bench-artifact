# RESULTS — fourth-corpus generalization (HugoDocs, non-code docs)

> Generated 2026-06-23 from `kb_bench/fourth_corpus_hugodocs.py`.
> This is a pre-registered, blind-gold, no-tuning extension of the §5.9
> corpus-generalization protocol to a structurally different public corpus:
> `gohugoio/hugoDocs`, pinned to
> `edc02f64025ced707dd49b9d33567bb8acb1045b`. The corpus is public
> Markdown documentation with natural `content/en/<section>` structure, not a
> code repository.
>
> Gold was authored blind to all routing/BM25/score outputs and committed
> alone first: `0c0ad67e677f492eaa2467ee6a462d61f41d0b20`
> (`test: add blind HugoDocs gold`). Deterministic re-run was byte-identical:
> `REPORT-DIGEST sha256=6cd9a42f1777778a6baa6d35e8c469ed1d12d5bc4a9d87f8f03d046f7d63f550`.

## Pre-registration (frozen before scoring)

Frozen in the gold-file `_protocol` fields before any number was observed:

- **Corpus:** `gohugoio/hugoDocs`, pinned to
  `edc02f64025ced707dd49b9d33567bb8acb1045b`.
- **Gold:** N = 48 mixed queries, authored from corpus tree/content only:
  24 single-target (`codebase_queries_hugodocs.json`) + 24 multi-target
  (`codebase_multitarget_queries_hugodocs.json`).
- **Shard keys:** directory via unchanged `codebase_bench.shard_key` with
  `containers={"content/en"}`; semantic and lexical via unchanged
  `content_bench` builders, K matched to directory K.
- **HS-B1:** PASS iff oracle-routing mean read-reduction at the default
  20,480 B/read budget is ≥ 50%.
- **HS-B2:** PASS iff predicted shard-key routing-tax ordering exactly matches
  measured ordering at `route_topk=3` (Kendall τ = 1.0).
- **Report-only:** 9-cell Spearman over keys × `route_topk ∈ {1,2,3}` feeds the
  k=4 Fisher-z corpus meta-analysis.

## Corpus and frozen artifacts

| item | value |
|---|---:|
| repo | `gohugoio/hugoDocs` |
| commit | `edc02f64025ced707dd49b9d33567bb8acb1045b` |
| indexed files | 1008 |
| directory shard K | 27 |
| gold queries | 48 (24 single, 24 multi) |
| directory shard map sha | `bea7d85067a58f18…` |
| semantic shard map sha | `949037a20d730555…` |
| lexical shard map sha | `79318a65ea633c42…` |

## HS-B1 — directory read-budget

Default budget = 20,480 B/read, k = 10.

| regime | mean manifest reads | mean total reads | R@10 |
|---|---:|---:|---:|
| monolithic flat listing | 2.00 | 5.17 | 0.691 |
| sharded — oracle routing | 1.73 | 4.90 | 0.691 |
| sharded — BM25 routing top-3 | 3.00 | 6.17 | 0.437 |

- Oracle read-reduction: **5.2%**
- BM25 top-3 read-reduction: **−19.4%**
- routing recall: top-1 = 0.500, top-3 = 0.625

### Read-budget frontier

| budget (B) | mono total | oracle total | reduction | R@10 |
|---:|---:|---:|---:|---:|
| 4096 | 17.85 | 7.46 | 58% | 0.691 |
| 8192 | 9.52 | 5.54 | 42% | 0.691 |
| 16384 | 6.23 | 4.96 | 20% | 0.691 |
| 20480 | 5.17 | 4.90 | 5% | 0.691 |
| 32768 | 4.17 | 4.90 | −17% | 0.691 |
| 65536 | 3.17 | 4.90 | −55% | 0.691 |

**HS-B1 mechanical result:** 5.2% < 50% → **FAIL**.

## HS-B2 — predictor shard-key ordering

At `route_topk=3`, routing tax = full-corpus recall − routed recall.

| key | predicted tax (pts) | measured tax (pts) | full R@10 | routed R@10 |
|---|---:|---:|---:|---:|
| directory | 31.0 | 25.3 | 0.691 | 0.437 |
| semantic | 69.1 | 69.1 | 0.691 | 0.000 |
| lexical | 0.0 | 0.0 | 0.691 | 0.691 |

- Predicted order: `semantic > directory > lexical`
- Measured order: `semantic > directory > lexical`
- Kendall τ = **1.0000**

**HS-B2 mechanical result:** exact match / τ = 1.0 → **PASS**.

## 9-cell table for corpus-level meta-analysis

| key | topk | C | beta | ceil | predRR | measRR | predTax | measTax |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| directory | 1 | 0.878 | 0.691 | 0.766 | 0.239 | 0.290 | 45.2 | 40.1 |
| directory | 2 | 0.878 | 0.691 | 0.905 | 0.354 | 0.389 | 33.7 | 30.2 |
| directory | 3 | 0.878 | 0.691 | 0.990 | 0.381 | 0.438 | 31.0 | 25.3 |
| semantic | 1 | 0.924 | 0.691 | 0.865 | 0.000 | 0.000 | 69.1 | 69.1 |
| semantic | 2 | 0.924 | 0.691 | 1.000 | 0.000 | 0.000 | 69.1 | 69.1 |
| semantic | 3 | 0.924 | 0.691 | 1.000 | 0.000 | 0.000 | 69.1 | 69.1 |
| lexical | 1 | 1.000 | 0.691 | 1.000 | 0.608 | 0.608 | 8.3 | 8.3 |
| lexical | 2 | 1.000 | 0.691 | 1.000 | 0.691 | 0.691 | 0.0 | 0.0 |
| lexical | 3 | 1.000 | 0.691 | 1.000 | 0.691 | 0.691 | 0.0 | 0.0 |

HugoDocs 9-cell Spearman(predTax, measTax) = **1.0000**.

## k=4 Fisher-z corpus meta-analysis

Prior per-corpus Spearmans are recomputed from unchanged `kb_bench/stats.py`
frozen cells: react 0.9500, django 0.9328, kubernetes 0.8358. Adding HugoDocs:

| corpus | n cells | Spearman ρ |
|---|---:|---:|
| react | 9 | 0.9500 |
| django | 9 | 0.9328 |
| kubernetes | 9 | 0.8358 |
| hugodocs | 9 | 1.0000 |

Fisher-z meta over k = 4 corpora: **ρ = 0.9991**, 95% CI
**[0.9980, 0.9996]**. Because HugoDocs has exact ρ = 1.0, the finite report
uses the driver’s deterministic clamp to `1 − 1e-9`; the unclamped Fisher-z
transform is infinite.

## Mechanical pre-registered outcomes

| hypothesis | criterion | number | PASS/FAIL |
|---|---|---:|:---:|
| HS-B1 | oracle read-reduction ≥ 50% | 5.2% | **FAIL** |
| HS-B2 | predicted key-tax order matches measured order / Kendall τ = 1.0 | τ = 1.0000 | **PASS** |

No final verdict is pronounced here; this memo stops at frozen artifacts and
mechanical PASS/FAIL.

`REPORT-DIGEST sha256=6cd9a42f1777778a6baa6d35e8c469ed1d12d5bc4a9d87f8f03d046f7d63f550`

## Reproduce

```bash
git clone --depth 1 https://github.com/gohugoio/hugoDocs.git kb_bench/.cache/repos/hugoDocs
git -C kb_bench/.cache/repos/hugoDocs checkout edc02f64025ced707dd49b9d33567bb8acb1045b
~/.venvs/finetune/bin/python kb_bench/fourth_corpus_hugodocs.py

python3 kb_bench/bench.py --self-test
python3 kb_bench/content_bench.py --self-test
git diff --exit-code -- \
  kb_bench/codebase_bench.py kb_bench/content_bench.py kb_bench/predictor.py \
  kb_bench/stats.py kb_bench/agent_bench.py
```

## Honest threats

- **Single-author gold.** The 48 queries were authored by one person reading
  docs; multi-target co-relevance is judgemental.
- **One non-code corpus.** HugoDocs widens external validity beyond code repos,
  but it is one documentation site at the lower edge of the requested size band.
- **Default read budget is coarse for this corpus.** At 20 KB/read the flat
  manifest is only two reads, so router + shard overhead largely erases the
  sharding advantage; HS-B1 fails at default even though the 4 KB frontier passes.
- **Mixed single + multi gold.** This follows the pre-registration for this run,
  but differs from the prior §5.9 multi-target-only per-corpus Spearmans.
- **Perfect Spearman degenerates Fisher-z.** The finite k=4 meta estimate uses a
  deterministic clamp for ρ = 1.0; interpret the CI as a numeric summary, not as
  an iid-cell inference.
- **Cells are not iid.** As in prior memos, topk cells reuse the same queries, so
  corpus-level Spearman/meta summaries are directional.

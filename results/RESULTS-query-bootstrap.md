# RESULTS — query-level block-bootstrap for ordinal predictor

## Pre-registration (frozen 2026-06-23T10:49:03.244-07:00, before computing query-bootstrap numbers)

Goal: upgrade the ordinal-predictor generalization evidence from corpus-level aggregate cells to a query-level block-bootstrap that resamples queries within each corpus and preserves the dependence among the nested route_topk cells for each query.

Frozen inputs and conditions:
- Corpora: `react`, `django`, `kubernetes`.
- Shard keys: `directory`, `semantic`, `lexical`.
- Route budgets: `route_topk ∈ {1,2,3}`.
- Query gold: committed multi-target gold files in `kb_bench/gold/codebase_multitarget_queries*.json`.
- Frozen aggregate target cells: `kb_bench/stats.py::PREDICTOR_CELLS`.
- Routing and recall harness: import and reuse `kb_bench/predictor.py` functions unchanged; import and reuse `kb_bench/stats.py` Spearman/bootstrap primitives unchanged. Do not edit `predictor.py`, `stats.py`, or `agent_bench.py`.
- Semantic routing: use the original centroid router from `predictor.py` over the frozen semantic shard maps in `kb_bench/data/*-semantic.json`, run with `~/.venvs/finetune/bin/python` when semantic dependencies are needed.

Faithfulness rule:
- For every `(corpus, shard_key, route_topk)` cell that is included, aggregate the reproduced per-query routed recall and compute `measured_tax = (mean_beta - mean_recall_routed) * 100`.
- PASS for a cell iff absolute drift from the corresponding frozen `PREDICTOR_CELLS` `measured_tax` is ≤ 0.5 points.
- If any semantic cell cannot be reproduced within the same tolerance because of embedding/model nondeterminism or missing semantic dependencies, exclude all semantic cells from the bootstrap and document the precise cause. Do not substitute a different semantic router.
- Freeze all per-query routed-recall rows to `data/query-routes-*.csv` before reporting bootstrap summaries.

Block-bootstrap design:
- Within each corpus, resample query IDs with replacement, preserving the complete block of that query's rows across all included keys and route_topk values.
- Bootstrap resamples: `B = 5000` (satisfies pre-registered `B ≥ 2000`).
- Seed: `0`.
- For each resample, recompute the full included per-condition tax grid and Spearman(`predicted_tax`, `measured_tax`) for that corpus.
- For key-ordering in each resample, average predicted and measured tax over route_topk for each included shard key; order keys from low tax to high tax; count an exact order match.

Metrics per corpus:
- Bootstrap Spearman distribution: median and 95% percentile interval.
- `P(ρ ≥ 0.9)`.
- `P(predicted shard-key tax ordering matches measured)`.
- Faithfulness table: reproduced vs frozen measured tax by cell, with PASS/FAIL against the 0.5-point tolerance.

Leave-one-corpus-out:
- For each held-out corpus, drop it from the training-side set, compute the predicted key ordering from the remaining corpora by averaging predicted tax over route_topk and corpora, then compare that order to the held-out corpus measured key ordering. Report mechanical match/mismatch only; do not tune.

Hypotheses and thresholds:
- HS-A1: median per-corpus bootstrap Spearman ≥ 0.80 on ≥ 2 of 3 corpora. Report PASS/FAIL mechanically.
- HS-A2: `P(key-ordering matches measured) ≥ 0.80` on ≥ 2 of 3 corpora. Report PASS/FAIL mechanically.

Integrity and deliverables:
- New module: `kb_bench/query_bootstrap.py` with `--self-test` known-answer block-bootstrap and deterministic `REPORT-DIGEST sha256=...`.
- Frozen CSV artifacts: `data/query-routes-*.csv`.
- Validation commands: `python3 kb_bench/stats.py --self-test`, `python3 kb_bench/bench.py --self-test`, `python3 kb_bench/query_bootstrap.py --self-test`, `git diff --exit-code -- kb_bench/predictor.py kb_bench/stats.py`.
- This memo reports numbers and mechanical PASS/FAIL only, with no final research verdict.

## Result (mechanical)

Analysis run uses B=5000 query-block bootstrap resamples, seed=0, faithfulness tolerance ≤ 0.5 measured-tax points.

Semantic status: **included**; centroid routes reproduced the frozen measured-tax cells within tolerance.

### Frozen per-query route artifacts

| corpus | CSV | rows | sha256 |
| --- | --- | ---: | --- |
| react | `data/query-routes-react.csv` | 216 | `970ac8fc0726577e72f414c9e79279c50605d5b836d6688f77b065d3dbd2b016` |
| django | `data/query-routes-django.csv` | 216 | `1ea7cf354dfcd20dd6cbd81710e98a6a2cf3f2e294efc24db4769108c84271f9` |
| kubernetes | `data/query-routes-kubernetes.csv` | 216 | `09fdf8f89c098e26af913934e47c3565b28f25a826cc4a9ed9554003a63df1d9` |

### Faithfulness check: reproduced aggregate vs frozen cells

Cell PASS iff absolute measured-tax drift ≤ 0.5 points.

| corpus | key | topk | frozen measured tax | reproduced measured tax | abs drift pts | PASS/FAIL |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| react | directory | 1 | 30.555556 | 30.555556 | 0.000000 | PASS |
| react | directory | 2 | 27.777778 | 27.777778 | 0.000000 | PASS |
| react | directory | 3 | 22.222222 | 22.222222 | 0.000000 | PASS |
| react | semantic | 1 | 16.666667 | 16.666667 | 0.000000 | PASS |
| react | semantic | 2 | 9.375000 | 9.375000 | 0.000000 | PASS |
| react | semantic | 3 | 5.208333 | 5.208333 | 0.000000 | PASS |
| react | lexical | 1 | 26.041667 | 26.041667 | 0.000000 | PASS |
| react | lexical | 2 | 24.652778 | 24.652778 | 0.000000 | PASS |
| react | lexical | 3 | 19.791667 | 19.791667 | 0.000000 | PASS |
| django | directory | 1 | 18.055556 | 18.055556 | 0.000000 | PASS |
| django | directory | 2 | 19.444444 | 19.444444 | 0.000000 | PASS |
| django | directory | 3 | 12.500000 | 12.500000 | 0.000000 | PASS |
| django | semantic | 1 | 29.166667 | 29.166667 | 0.000000 | PASS |
| django | semantic | 2 | 25.000000 | 25.000000 | 0.000000 | PASS |
| django | semantic | 3 | 13.888889 | 13.888889 | 0.000000 | PASS |
| django | lexical | 1 | 17.361111 | 17.361111 | 0.000000 | PASS |
| django | lexical | 2 | 12.500000 | 12.500000 | 0.000000 | PASS |
| django | lexical | 3 | 5.555556 | 5.555556 | 0.000000 | PASS |
| kubernetes | directory | 1 | 2.083333 | 2.083333 | 0.000000 | PASS |
| kubernetes | directory | 2 | 0.000000 | 0.000000 | 0.000000 | PASS |
| kubernetes | directory | 3 | 1.388889 | 1.388889 | 0.000000 | PASS |
| kubernetes | semantic | 1 | 11.805556 | 11.805556 | 0.000000 | PASS |
| kubernetes | semantic | 2 | 2.083333 | 2.083333 | 0.000000 | PASS |
| kubernetes | semantic | 3 | -1.388889 | -1.388889 | 0.000000 | PASS |
| kubernetes | lexical | 1 | 8.333333 | 8.333333 | 0.000000 | PASS |
| kubernetes | lexical | 2 | 8.333333 | 8.333333 | 0.000000 | PASS |
| kubernetes | lexical | 3 | 8.333333 | 8.333333 | 0.000000 | PASS |

Maximum reproduced measured-tax drift over attempted cells: 0.000000 points.

### Per-corpus query-block bootstrap

| corpus | n queries | median ρ | 95% lo | 95% hi | P(ρ≥0.9) | P(order match) | point ρ | point key order pred | point key order measured |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| react | 24 | 0.933333 | 0.621870 | 1.000000 | 0.661600 | 0.713800 | 0.950000 | semantic < lexical < directory | semantic < lexical < directory |
| django | 24 | 0.870301 | 0.493728 | 0.991632 | 0.390000 | 0.790600 | 0.932773 | lexical < directory < semantic | lexical < directory < semantic |
| kubernetes | 24 | 0.752164 | -0.085338 | 0.961599 | 0.125200 | 0.549000 | 0.814446 | directory < semantic < lexical | directory < semantic < lexical |

### Leave-one-corpus-out key-order transfer

Training-side predicted key order is computed from the remaining two corpora's predicted tax, averaged over route_topk and corpus, then compared with the held-out corpus measured key order.

| held-out corpus | training corpora | predicted order from remaining | held-out measured order | match |
| --- | --- | --- | --- | --- |
| react | django, kubernetes | directory < lexical < semantic | semantic < lexical < directory | False |
| django | react, kubernetes | semantic < directory < lexical | lexical < directory < semantic | False |
| kubernetes | react, django | semantic < lexical < directory | directory < semantic < lexical | False |

### Mechanical hypothesis outcomes

| hypothesis | threshold | measured | outcome |
| --- | --- | --- | --- |
| HS-A1 | median per-corpus bootstrap Spearman >= 0.80 on >= 2 of 3 corpora | 2/3 corpora | PASS |
| HS-A2 | P(key-ordering matches measured) >= 0.80 on >= 2 of 3 corpora | 0/3 corpora | FAIL |

### Reproduce

```bash
python3 kb_bench/stats.py --self-test
python3 kb_bench/bench.py --self-test
python3 kb_bench/query_bootstrap.py --self-test
~/.venvs/finetune/bin/python kb_bench/query_bootstrap.py
git diff --exit-code -- kb_bench/predictor.py kb_bench/stats.py
```

REPORT-DIGEST sha256=7d8e1fd8a63fd6d10ff80d3b80d5d288d2d13f930790ab4c89fac8f45c4918a0

### Honest threats / limits

- k=3 corpora is few; one corpus can materially change the count-based HS-A1/HS-A2 outcomes.
- The cells within a corpus share the same queries and nested route_topk values; query-block resampling preserves this dependence by resampling the whole query block, but it does not create new independent corpora.
- Semantic inclusion depends on reproducing the centroid-router path with the requested torch/transformers environment and cached bge embeddings; no fallback semantic router is used.
- Route_topk remains a proxy for a tighter read budget, not a literal byte-budget intervention.
- The leave-one-corpus-out key-order transfer is descriptive and low-n; it is not one of HS-A1/HS-A2's gates.

This memo stops at frozen artifacts, mechanical PASS/FAIL, and threats; it does not pronounce a final research verdict.

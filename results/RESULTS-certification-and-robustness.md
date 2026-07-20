# Certification construction + corpus-respecting robustness

## Pre-registration (frozen 2026-06-20T10:05:32-07:00 before computing these run numbers)

### Part A — no-free-certification construction
Claim: coverage rho, relevance concentration C(P,W), and spread_ceiling are insufficient to certify routed losslessness because two partitions/corpora can share those partition-level statistics yet differ in routed recall@k under the same router and BM25 ranker.

Integrity note: this pre-registration header was first committed before scoring as `5807ee97bf27005ebeaeec9dde302e197f0c911d`.

PASS iff C(P,W), coverage rho, and spread_ceiling match within tolerance 1e-12 and routed recall@k differs by >= 0.20. n=2 synthetic partitions/corpora; same fixed router, same repo BM25 ranker, k=1.

### Part B — corpus-level / dependence-aware robustness
Frozen input for B1: `kb_bench/stats.py::PREDICTOR_CELLS`. No retrieval is recomputed for B1.

B1 metrics: per-corpus Spearman(predicted_tax, measured_tax) over each corpus's 9 cells; exact two-sided permutation p by enumerating all 9! cell-label permutations using `stats.spearman` unchanged; Fisher-z meta-analysis over the 3 corpus-level Spearmans with equal and inverse-variance weights.

n_eff choice: n_eff=9 per corpus for Fisher-z variance, matching the 9 frozen cells within each corpus; route_topk nesting means this is a precision convention, not proof of iid cells.

Shard-key transfer metric: rank directory/semantic/lexical by mean predicted tax and mean measured tax, averaging over route_topk={1,2,3}; report exact order match, Kendall tau, and whether semantic is the measured lowest-tax key.

B2 metric: query block-bootstrap with B>=2000 only if the frozen stdlib-readable artifacts can reproduce the same 3x3 routed-tax grid by query; otherwise report blocked.

Hypotheses:
- HS1: corpus-level meta-analytic rho point estimate >= 0.80.
- HS2: predicted shard-key ordering matches measured on >= 2 of 3 corpora AND semantic lowest-tax is correct on >= 2 of 3.
- HS3: only if B2 runs, median per-corpus bootstrap rho >= 0.80 on >= 2 of 3 corpora.

## Part A — construction result

Synthetic query: `alpha beta`. Router always routes `gold` first. BM25 ranking is the repo stdlib `bench.BM25`; routed recall uses the repo-style full BM25 ranking filtered to the routed shard.

| partition | C(P,W) | coverage rho | spread_ceiling | routed recall@1 | nonrel docs in routed shard | routed BM25 order |
| --- | --- | --- | --- | --- | --- | --- |
| A | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0 | rel |
| B | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 1 | competitor, rel |

Mechanical rule: max statistic delta=0 <= 1e-12; recall delta=1.000000 >= 0.20 -> **PASS**.

Licensed claim statement:
> Coverage/concentration/spread statistics are insufficient to certify routed losslessness: there exist two partitions with identical such statistics and different routed recall under the same router and ranker; certification therefore requires a retrieval probe (it cannot be read off partition statistics).

No broader theorem is claimed.

## Part B1 — corpus-respecting ordinal robustness

Per-corpus Spearman uses the 9 frozen cells per corpus. Exact p enumerates all 9! permutations; the stats.py 10k-shuffle p is retained in CSV as an audit column, not as the primary p.

| corpus | n cells | rho | exact p | 9! perms |
| --- | --- | --- | --- | --- |
| react | 9 | 0.950000 | 0.000353 | 362880 |
| django | 9 | 0.932773 | 0.000623 | 362880 |
| kubernetes | 9 | 0.835762 | 0.008466 | 362880 |

Descriptive cell-pooled Spearman over 27 nested cells: **0.961592** (reported only alongside corpus-respecting analyses).

### Fisher-z corpus-level meta-analysis

| method | rho | 95% CI lo | 95% CI hi | Fisher z | SE(z) | k corpora |
| --- | --- | --- | --- | --- | --- | --- |
| equal weights | 0.917451 | 0.804315 | 0.966396 | 1.572683 | 0.235702 | 3 |
| inverse-variance | 0.917451 | 0.804315 | 0.966396 | 1.572683 | 0.235702 | 3 |

The CI uses the pre-registered Fisher-z variance convention above. k=3 corpora is still few; the interval and point estimate should be treated as corpus-level evidence with high fragility, not as 27 independent confirmations.

### Shard-key tax ordering transfer

| corpus | predicted tax order (low→high) | measured tax order (low→high) | exact match | Kendall tau | semantic measured lowest |
| --- | --- | --- | --- | --- | --- |
| react | semantic < lexical < directory | semantic < lexical < directory | True | 1.000000 | True |
| django | lexical < directory < semantic | lexical < directory < semantic | True | 1.000000 | False |
| kubernetes | directory < semantic < lexical | directory < semantic < lexical | True | 1.000000 | False |

Order exact matches: 3/3. Semantic measured lowest-tax: 1/3.

Mean tax by key (averaged over route_topk):

| corpus | key | mean predicted tax | mean measured tax |
| --- | --- | --- | --- |
| react | directory | 29.726080 | 26.851852 |
| react | semantic | 19.241898 | 10.416667 |
| react | lexical | 28.896605 | 23.495370 |
| django | directory | 25.617284 | 16.666667 |
| django | semantic | 30.092593 | 22.685185 |
| django | lexical | 21.604938 | 11.805556 |
| kubernetes | directory | 9.625772 | 1.157407 |
| kubernetes | semantic | 14.023920 | 4.166667 |
| kubernetes | lexical | 15.625000 | 8.333333 |

## Part B2 — query block-bootstrap

Status: **BLOCKED**; B2 did not run.

Reasons:
- B1's authoritative input, stats.py::PREDICTOR_CELLS, stores only aggregate 9-cell taxes, not per-query rows.
- The original semantic router path in predictor.py::_build_key imports numpy and content_bench.semantic_embeddings/CentroidRouter to rank semantic shards.
- Committed semantic route artifacts are insufficient for this bootstrap: found content-routes-semantic.json; they do not cover all multi-target react/django/kubernetes query routes.
- Using frozen semantic shard maps with a BM25-over-shard router would change the router and would not reproduce the frozen 27-cell claim.

HS3 is therefore **NA** rather than PASS/FAIL.

## Mechanical hypothesis outcomes

| hypothesis | threshold | measured | outcome |
| --- | --- | --- | --- |
| HS1 | meta rho >= 0.80 | 0.917451 | PASS |
| HS2 | order match >=2/3 AND semantic lowest >=2/3 | order=3/3; semantic_lowest=1/3 | FAIL |
| HS3 | bootstrap median rho >=0.80 on >=2/3 | B2 blocked | NA |

## Reproduce

```bash
python3 kb_bench/certification_robustness.py --self-test
python3 kb_bench/certification_robustness.py
python3 kb_bench/stats.py --self-test
python3 kb_bench/bench.py --self-test
git diff --exit-code -- kb_bench/stats.py kb_bench/predictor.py
```

REPORT-DIGEST sha256=41bae37c60f98affa1ed303b042fe4677fa0b1eab014aeca230c0760273fd964

CSV artifact: `data/certification-robustness.csv`.

## Threats / limits

- k=3 corpora is few; the corpus-level CI and HS1 point estimate can move materially with one new corpus.
- The Part-A construction is synthetic. It proves insufficiency by example for these statistics, not a general theorem over all possible predictors.
- B1 uses frozen aggregate cells only; route_topk cells are nested and not iid.
- B2 is blocked because per-query routed rows/routes for the original semantic router are not frozen in stdlib-readable artifacts for all corpora.
- The Fisher-z n_eff=9 convention may overstate precision under route_topk dependence; it is reported explicitly rather than tuned.

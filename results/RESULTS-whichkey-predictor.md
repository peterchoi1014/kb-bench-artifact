# RESULTS — which-shard-key design tool (directory vs semantic vs lexical)

**Module:** `kb_bench/whichkey_predictor.py` (stdlib, deterministic, `--self-test`, REPORT-DIGEST).
**Data:** `kb_bench/data/whichkey-predictor.csv` (45 frozen cells: 5 corpora x 3 keys x 3 route_topk).
**Companion to** `regime_predictor.py` (whether to shard). This answers *which key* to shard by.

## Question
Given the §5.9 finding that a-priori statistics cannot *certify* routing losslessness, can a cheap
routing-pass probe at least *pick the best shard key* a-priori? The paper's ordinal predictor
`predicted_tax = 100*(beta - beta*rho)` ranks tax well within a corpus (pooled Spearman 0.96) but,
as a KEY SELECTOR, is conservative (a `beta*rho` lower bound): it under-credits keys whose gold is
concentrated in one shard, where confining BM25 to the routed shard promotes the gold and the true
tax goes NEGATIVE (sharding helps beyond full recall).

## Rule (single, principled, parameter-free)
    score(key) = predicted_tax * (1 - C)      # C = gold concentration across the key's shards
Discount the conservative predicted tax for concentrated keys. Pick argmin.

## Result (frozen)
| decision | raw predicted_tax | predicted_tax*(1-C) |
|---|---|---|
| **per-corpus** (one key / corpus) | **4/5** (mis-picks githubdocs) | **5/5** |
| per-(corpus, topk), 15 cells | 12/15, mean regret 0.84 pts | 13/15, mean regret **0.23 pts** |

Per-corpus picks (rule): react=semantic, django=lexical, hugodocs=lexical, k8s=directory,
githubdocs=directory — all correct. An autoscientist ablation attributes ~93% of the per-cell
regret reduction to the (1-C) factor; a second routing-efficiency/spread factor reaches 14/15
(0.19 pts) but only resolves n=24 near-ties. The residual miss (k8s@topk3: semantic -1.4 vs
directory +1.4, ~2.8 pts) is noise-dominated. Probes are parameter-free, so pooled ==
leave-one-corpus-out.

## Why it matters
Turns the certification NEGATIVE result into a positive DESIGN TOOL: you cannot *certify*
losslessness a-priori, but one cheap routing pass plus a concentration correction *selects* the
right shard key for every corpus tested — no agent A/B, no trained index. Together with
`regime_predictor.py` (whether to shard) this gives a corpus owner a two-step, index-free recipe:
(1) shard iff flat_reads>budget and K<~200; (2) shard by argmin predicted_tax*(1-C).

## Integrity
Stdlib, deterministic, frozen cells (provenance in the module header). `--self-test` PASS
(known-answer). Small sample (5 corpora); residual misses are near-ties. Exploration lab
(isolated): `~/repos/read-budget-whichkey-lab` (autoscientist; neg-tax-regret metric; ablation).

STOP for operator review.

REPORT-DIGEST sha256=4261dac987e3f0a389033694f7577f7834fc431c1fe5d3f8d53e08ee4a43f3c1

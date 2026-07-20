# RESULTS — which-shard-key design tool, WIDENED to k=9 corpora

**Module:** `kb_bench/whichkey_predictor_widened.py` (stdlib, deterministic, `--self-test`, digest).
**Frozen k=5 selector UNCHANGED:** `kb_bench/whichkey_predictor.py` (per-corpus 5/5, digest 4261dac9…).
**New cells:** `data/{flink-java,goeth-go,thredds-java,juju-go}-cells.csv` (built by
`whichkey_corpus.py`; bge-small content shards frozen to `data/<tag>-content-shards-*.json`).

## Question
Does the which-key selector — pick argmin `predicted_tax*(1-C)` — generalize beyond the 5 corpora
it was derived on? We add four balanced external-gold CodeSearchNet corpora (flink Java, goeth Go,
thredds Java, juju Go) and re-evaluate per-corpus shard-key selection over 9 corpora.

## Result
| selector | per-corpus (k=9) | per-(corpus,topk) 27 cells |
|---|---|---|
| ordinal predictor (raw predicted_tax) | **8/9** | 21/27, regret 0.58 pts |
| + concentration correction *(1-C)    | **9/9** | 22/27, regret 0.24 pts |

Per-corpus picks: react=semantic, django=lexical, hugodocs=lexical, k8s=directory, githubdocs=
directory, flink=directory, goeth=directory, thredds=directory, juju=directory — all oracle-best.

## Honest scope of the concentration correction
The four new CSN corpora are **single-target** (one relevant file per query), so C ≡ 1.0 and the
`*(1-C)` factor is **inert** there: raw `predicted_tax` alone strictly selects the oracle-best key
(directory) on all four. The correction is decisive only on the **multi-target** miss (githubdocs:
raw picks lexical, corrected picks directory = oracle), consistent with its mechanism (it discounts
the conservative lower bound for concentrated keys, an effect that only varies when C<1). So we
report: the ordinal predictor selects correctly on 8/9; the correction — where it engages
(multi-target gold) — recovers the 9th.

Interpretation: directory is (correctly) selected on directory-organised CODE corpora because code
is already partitioned by package/directory; the non-directory winners (react=semantic,
django/hugodocs=lexical) are the documentation / multi-target corpora where key choice is non-trivial
and the correction earns its keep.

## Integrity
Stdlib, deterministic, frozen cells + shard maps (sha256 in map headers), `--self-test` PASS,
REPORT-DIGEST. External CSN gold (no single-author threat). Exploration lab: `~/repos/read-budget-
whichkey-lab`. STOP for operator review. No verdict drawn.

REPORT-DIGEST sha256=b14139e015633718e763d830f701380cef91dd0eed1045f06507be610e6ac81c

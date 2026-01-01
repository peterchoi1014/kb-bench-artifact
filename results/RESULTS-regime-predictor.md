# RESULTS — read-budget regime predictor (WHEN does agent sharding help?)

**Module:** `kb_bench/regime_predictor.py` (stdlib, deterministic, `--self-test`, REPORT-DIGEST).
**Data:** `kb_bench/data/regime-predictor.csv` (11 frozen cells, 5 public corpora).

## Question
The agent-as-router advantage of directory-sharding a manifest is regime-dependent (react +0.75,
django@R5 +0.71, k8s +0.37; but qiskit-terra -0.13, union K=680 -> 0, django once the budget
clears the flat manifest). Fair reviewer objection: *when does it help?* We answer predictively,
from features known BEFORE running any agent, embedding, or trained index.

## Rule (cheap, index-free)
    score = [flat_reads > budget] * 1/(1 + K/50)
    binary design rule:  SHARD iff (flat_reads > budget) AND (K < ~200)
  * `flat_reads = ceil(flat_manifest_bytes / 20KB)` — monolithic can't afford the flat manifest
    when this exceeds the read budget, so a sharded router (1 read to route) wins.
  * `K` = number of directory shards — per-query routing collapses as K grows (union K=680 -> 0).
Both inputs are FREE a-priori (no agent trajectory, no embeddings, no index).

## Result
Leave-one-corpus-out (LOCO) across react / django / k8s / qiskit / union: **0.909 (10/11)**.
The binary rule alone also scores 0.909. Spearman(score, measured advantage) = 0.73.
Single miss = **django@R10** (flat=18>10 predicts help; monolithic already recovers because
django gold sits in the first manifest pages). Manifest byte-size can't see gold *position* ->
irreducible a-priori confound; confirmed by an autoscientist sweep of ~13 forms (budget/position
-aware variants do NOT beat 0.909). We claim an ordinal / design-rule result, not a calibrated law.

## Why it matters (turns a caveat into a contribution)
1. **Design tool** — a corpus owner computes two free numbers (manifest byte-size, shard count)
   and decides a-priori whether read-budget sharding will help their agent; no index build, no
   agent A/B.
2. **Regime boundary, predictively** — the CodeSearchNet "monolithic wins on a tiny corpus"
   result is now *predicted*, not a surprise (qiskit flat_reads=2 < budget -> rule says don't shard).
3. **No-trained-index angle** — the rule uses only byte-size and shard count, exactly the regime
   (huge / private / fast-changing corpora) where an embedding index is prohibitive and a
   read-budget-aware manifest is the pragmatic navigation substrate.

## Integrity
Stdlib, deterministic, frozen cells (provenance in the module header: gpt-4.1 the internal endpoint traces +
pinned-commit manifest stats). `--self-test` PASS (known-answer). REPORT-DIGEST below.
Exploration lab (isolated): `~/repos/read-budget-regime-lab` (autoscientist, LOCO-as-metric).

STOP for operator review.

REPORT-DIGEST sha256=0e7cd38f9ff80312cd0786cc908858639c0738089ea70aea369f5b6d1d9ef9d9

# PRE-REGISTRATION — regime rule: K-scaled size floor (flat_reads > sqrt(K)), out-of-sample test

**Frozen BEFORE any new agent score is read.** The k=10 widening
(`regime_predictor_widened10.py`) showed the constant size floor (`flat_reads > 4`) FAILS at k=10
(LOCO 0.742), refuted by goeth (flat=5, K=31) where directory-sharding HURTS. A post-hoc constant
`flat>5` recovers 0.87 but is tuned-to-metric. This pre-registration tests a MECHANISTICALLY
motivated alternative on THREE genuinely NEW corpora, out-of-sample.

## Mechanism (why the floor should scale with K)
Directory-sharding trades a manifest-read SAVING against a ROUTING cost. Monolithic pays
`flat_reads` to read the flat manifest; sharded pays a router read plus the risk of routing to the
WRONG shard. The routing task gets harder as the number of shards K grows (more ways to mis-route),
so the manifest saving must clear a floor that GROWS with K, not a constant. The simplest such form
is `flat_reads > sqrt(K)` (saving must exceed a routing-difficulty term ~sqrt(K)). This was
suggested by the goeth (flat=5, K=31: sqrt=5.6, sharding hurt) vs thredds (flat=6, K=19: sqrt=4.4,
sharding helped) contrast at k=10 — but that is IN-SAMPLE; here we test it on unseen corpora.

## Rules under test (all a-priori, index-free; K<200 gate on all)
    R_const4  :  SHARD iff flat_reads > 4       AND K < 200   (pre-registered k=8 form)
    R_const5  :  SHARD iff flat_reads > 5       AND K < 200   (post-hoc tuned form)
    R_sqrtK   :  SHARD iff flat_reads > sqrt(K) AND K < 200   (mechanistic, under test)
HELP label = measured advantage (dir_success - mono_success) >= +0.10 (pre-registered).
`mono`/`dir` = gpt-4.1_2025-04-14 (the internal endpoint, temp 0) monolithic vs sharded:directory, UNCHANGED
agent-trace harness; n=50 (deterministic prefix); R in {5,10,20,40}.

## The three NEW corpora (a-priori features measured BEFORE scoring) — chosen to DISCRIMINATE
All external CodeSearchNet gold (developer docstrings; no single-author threat), balanced directory
shards (largest shard 19-31% of files), frozen + content-hashed:

| corpus | lang | n_files | K | flat_reads | sqrt(K) | gold hash (16) |
|---|---|---:|---:|---:|---:|---|
| cdk-java | Java | 679 | 9 | 5 | 3.00 | e0bb4033684942e5 |
| moby-go | Go | 624 | 27 | 5 | 5.20 | 17c2fbd56339af27 |
| influx-go | Go | 499 | 32 | 5 | 5.66 | 807ea2525c8f0dc7 |

Gold: `gold/codesearchnet_{cdk-java,moby-go,influx-go}.json`, pinned parquet `code_search_net
{java,go}/train @ 7e3332b8…`. Corpora under gitignored `.cache/codesearchnet/`.

## Per-corpus RULE PREDICTIONS (the rules DISAGREE — this is the point)

| corpus (flat, K, sqrtK) | R_const4 | R_const5 | R_sqrtK |
|---|:--:|:--:|:--:|
| cdk-java (5, 9, 3.0)    | SHARD | no    | **SHARD** |
| moby-go (5, 27, 5.2)   | SHARD | no    | **no**    |
| influx-go (5, 32, 5.7) | SHARD | no    | **no**    |

Adjudication (aggregate over budgets; a corpus HELPS iff its directory advantage >= +0.10):
  * If **cdk HELPS** and **moby+influx HURT** -> R_sqrtK is right; R_const4 wrong on moby/influx;
    R_const5 wrong on cdk. This is the outcome the mechanism predicts.
  * If **all three HELP** -> R_const4 (constant, shard-more) is right; the K-scaled floor is wrong.
  * If **all three HURT** -> R_const5 (constant, shard-less) is right; the K-scaled floor is wrong
    on cdk.
cdk (low K) tests the "shard when routing is cheap" side; moby/influx (mid/high K) test the
"don't shard when routing is costly" side. Each corpus adjudicates the K-scaling directly.

## Hypotheses (fixed thresholds; mechanical PASS/FAIL)
- **H-SK1 (out-of-sample discrimination):** on the 3 NEW corpora, R_sqrtK's per-corpus shard/no-
  shard prediction is correct on >= 2 of 3 (>= the better of the two constants), AND strictly beats
  at least one constant. PASS iff both hold.
- **H-SK2 (mechanism direction):** cdk-java (low K) shows directory advantage strictly greater than
  moby-go and influx-go (high K) — i.e. lowering K raises the sharding benefit at fixed flat_reads.
- **H-SK3 (pooled):** re-scoring the full k=13 set (10 prior + 3 new) LOCO, R_sqrtK >= R_const4 AND
  R_sqrtK >= 0.83. (Reported descriptively; the primary claim is the out-of-sample H-SK1/H-SK2.)

## Integrity
Pre-registered; gold frozen + content-hashed + committed BEFORE scoring; core + prior modules
byte-identical (NEW module + gold + traces only); gpt-4.1 temp 0; deterministic + `--self-test`;
committed on main, NO PR; STOP for operator review; persona pronounces the verdict. No verdict is
drawn in this memo. The choice of corpora was made from a-priori features (to make the rules
disagree) and frozen here before any advantage was read.

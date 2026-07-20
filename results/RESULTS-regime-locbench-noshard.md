# RESULTS — whether-to-shard NO-SHARD side, third benchmark (LocBench): CONFIRMED

**Pre-registration:** `results/PREREG-regime-locbench-noshard.md` (locked before scoring).
**Module:** `kb_bench/regime_predictor_locbench.py` (`--self-test` PASS; REPORT-DIGEST
`1dda798b83571145a9bd65161f4d236ebc0532b8f029db4f85a49502f43534ef`).
**Data:** `kb_bench/data/regime-predictor-k17.csv`. **Gold:** `kb_bench/gold/locbench_{dask,sqlglot}.json`
(frozen + content-hashed + committed before scoring, commit `b17e083`). **Model:** gpt-4.1 temp 0.

## Why this test

The whether-to-shard rule's NO-SHARD side was under-covered: every SWE-bench and CodeSearchNet corpus
is a large repository the rule tells to shard, so "don't shard" rested on a single out-of-sample corpus
(cdk-java). LocBench (Loc-Bench_V1, the LocAgent benchmark) — a third, independently curated issue→file
localization set — supplies two BALANCED, small-flat-manifest corpora the rule predicts NOT to shard.

## Corpora (a-priori features)

| corpus | lang | K | flat_reads | max-shard share | n | rule verdict |
|---|---|---|---:|---:|---:|---|
| dask    | Python | 46 | 4 | 0.29 | 20 | NO-SHARD |
| sqlglot | Python | 29 | 1 | 0.34 | 14 | NO-SHARD |

Both are balanced (a real sharding option) but tiny-flat-manifest (4 and 1 reads) — nothing for
sharding to save. (ytdlp and flet were rejected as degenerate: one shard > 50% of files.)

## Measured (gpt-4.1, directory − monolithic `success_at_budget`)

| corpus | R=5 | R=10 | R=20 | R=40 | mean adv | HELP? | rule |
|---|---:|---:|---:|---:|---:|:--:|---|
| dask    | +0.00 | +0.00 | +0.00 | +0.05 | **+0.013** | no | NO-SHARD ✓ |
| sqlglot | −0.14 | −0.07 | −0.14 | −0.14 | **−0.125** | no | NO-SHARD ✓ |

Monolithic already succeeds with 1–3 reads (the flat manifest is 1–4 reads), so sharding has nothing
to save: on dask it is neutral, on sqlglot the router overhead over a 1-read manifest actively hurts.

## Pre-registered hypotheses

| id | statement | outcome |
|----|-----------|---------|
| **H-NS1** | both dask AND sqlglot do NOT help (mean adv < +0.10) | **PASS** (+0.013, −0.125) |
| **H-NS2** | LOCO(flat>5 ∧ K<200) ≥ 0.85 over all 17 corpora | **PASS** (0.9322) |
| **H-NS3** | (descriptive) advantage magnitudes | dask ≈ 0 (nothing to save); sqlglot negative (overhead) |

## Pooled rule

| corpus set | LOCO(flat>5 ∧ K<200) |
|---|---|
| k=15 (CodeSearchNet + hand-authored + SWE-bench) | 0.9216 |
| **k=17 (+ LocBench NO-SHARD corpora)** | **0.9322** |

## Interpretation (no verdict — persona pronounces)

The whether-to-shard rule now correctly withholds sharding on **three** corpora (cdk-java, dask,
sqlglot) drawn from **three** benchmarks, directly answering the "the NO-SHARD side rests on one
corpus" concern. The rule holds across three gold sources (CodeSearchNet docstrings, SWE-bench/LocBench
issues) and both decision sides, at LOCO 0.9322 over 17 corpora. Integrity: unchanged core harness;
frozen k5/k8/k10/k13/k15 modules + digests intact; gold frozen + committed before scoring; deterministic
module with self-test + digest. STOP for operator review.

## Second-model robustness (gpt-4o, descriptive)

To check the NO-SHARD predictions are not a single-model artifact, we re-ran both corpora under a
second model (gpt-4o, temperature 0, UNCHANGED harness). The predictions hold:

| corpus | gpt-4.1 mean adv | gpt-4o mean adv | rule NO-SHARD correct? |
|---|---:|---:|:--:|
| dask    | +0.013 | **−0.138** | yes (both models) |
| sqlglot | −0.125 | **+0.089** | yes (both models; +0.089 < +0.10 threshold) |

Both stay below the +0.10 help threshold under gpt-4o, so sharding is correctly withheld on both
corpora under two models. Descriptive robustness (no pre-registered threshold); traces frozen at
`results/agent-trace-locbench-{dask,sqlglot}-gpt4o-{traces.jsonl,summary.json}` (digests
`173691f4…` dask, `44d68200…` sqlglot).

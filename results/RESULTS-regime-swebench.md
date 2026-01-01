# RESULTS — whether-to-shard rule on a SECOND, human-verified benchmark (SWE-bench Verified)

**Pre-registration:** `results/PREREG-regime-swebench.md` (locked 2026-07-10, before scoring).
**Module:** `kb_bench/regime_predictor_swebench.py` (`--self-test` PASS; REPORT-DIGEST
`c5ab699542be8cdfe80101bb015f980fd6d6513d404c89c7e240bc8a33d58967`).
**Data:** `kb_bench/data/regime-predictor-k15.csv`. **Gold:** `kb_bench/gold/swebench_{sympy,astropy}.json`
(frozen + committed before scoring, commit `bbcf306`). **Model:** gpt-4.1 (the internal endpoint `gpt-4.1_2025-04-14`,
temperature 0), UNCHANGED harness.

## Why this test

The 13-corpus out-of-sample validation of `SHARD iff flat_reads > 5 AND K < 200` (LOCO 0.907) uses,
for its external gold, a SINGLE benchmark: 9 of 13 corpora are CodeSearchNet (developer docstring →
documented file). This memo tests the SAME index-free rule on a **second, independent, human-verified
benchmark with a completely different query distribution** — SWE-bench Verified (500 human-validated
GitHub issue → fix-patch instances): QUERY = the maintainer's issue text (capped 2000 chars); GOLD =
the single `.py` file the human-verified patch modifies. Corpus = the real repo cloned at a pinned
`base_commit`. Nothing in the gold is authored by us.

Both SWE-bench corpora sit in the rule's SHARD region; SWE-bench has no small (flat ≤ 5) repo, so this
second source tests the **SHARD side** only (the NO-SHARD side is covered out-of-sample at k=13 by
cdk-java). This is stated up front in the pre-registration.

## Corpora (a-priori, index-free features)

| corpus  | lang   | K  | flat_reads | max-shard share | n  | rule verdict |
|---------|--------|----|-----------:|----------------:|---:|--------------|
| sympy   | Python | 52 | 14         | 0.12            | 50 | SHARD        |
| astropy | Python | 31 | 10         | 0.15            | 19 | SHARD        |

## Measured (gpt-4.1, directory − monolithic `success_at_budget`, per budget)

| corpus  | R=5   | R=10  | R=20  | R=40  | mean adv | HELP (≥0.10)? |
|---------|------:|------:|------:|------:|---------:|:-------------:|
| sympy   | +0.400 | +0.300 | +0.140 | +0.240 | **+0.270** | yes |
| astropy | +0.632 | +0.368 | +0.368 | +0.316 | **+0.421** | yes |

Directory sharding helps on BOTH corpora, at EVERY budget, with margins **larger** than the typical
docstring corpus — sharding matters more when the query is a long, noisy issue report over a big repo.

**Query-level paired bootstrap** (resample queries, 10k replicates, seed 12345; per-query advantage =
mean over budgets of dir−mono success): sympy +0.270, 95% CI **[+0.175, +0.370]**; astropy +0.421,
95% CI **[+0.237, +0.605]**. Both intervals are strictly above the +0.10 HELP threshold — even at
astropy's n=19. Reproduced by `kb_bench/swebench_bootstrap.py --self-test` (REPORT-DIGEST
`ad27f09d…`), which reads the frozen traces.

## Pre-registered hypotheses

| id | statement | outcome |
|----|-----------|---------|
| **H-SB1** | both sympy AND astropy HELP (mean directory adv ≥ 0.10) | **PASS** (+0.270, +0.421) |
| **H-SB2** | LOCO(flat>5 ∧ K<200) ≥ 0.85 over all 15 corpora | **PASS** (0.9216) |
| **H-SB3** | (descriptive) advantage band vs docstring corpora | advantages are at the HIGH end of the band |

## Pooled rule

| corpus set | LOCO(flat>5 ∧ K<200) |
|---|---|
| k=13 (CodeSearchNet + hand-authored, gpt-4.1) | 0.907 |
| **k=15 (+ SWE-bench Verified second source)** | **0.9216** |

Adding the second, human-verified source does not weaken the rule — LOCO rises to 0.922. All 8 new
cells are predicted SHARD and all HELP, so the second source is 100% correct under the rule.

## Interpretation (no verdict — persona pronounces)

The whether-to-shard rule now holds across TWO independent gold sources: (a) developer docstrings
(CodeSearchNet, 9 corpora) and (b) human-verified issue→file localization (SWE-bench Verified, 2
corpora), spanning short docstring queries and long natural-language issue reports. The rule's SHARD
predictions are confirmed on the second source with LARGER advantages than the first. This directly
answers the "does the result depend on one benchmark / one query distribution?" concern: it does not.

Scope, stated plainly: SWE-bench cannot test the NO-SHARD side (no small corpus); that side rests on
the k=13 out-of-sample corpora (cdk-java neutral at flat=5). Integrity invariants: unchanged core
harness; frozen k5/k8/k10/k13 modules + digests intact; gold frozen + committed before scoring;
deterministic module with self-test + digest. STOP for operator review.

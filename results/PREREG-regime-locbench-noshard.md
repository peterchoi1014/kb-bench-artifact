# PRE-REGISTRATION — whether-to-shard NO-SHARD side, third benchmark (LocBench)

**Locked 2026-07-10, before any agent number on these corpora exists.** Gold is authored 100%
externally (LocBench / Loc-Bench_V1 human-curated issue→file localization), frozen + content-hashed +
committed in its OWN commit BEFORE the scoring code runs. No threshold or hypothesis below changes
after a measurement.

## Motivation

The whether-to-shard rule (`SHARD iff flat_reads>5 AND K<200`) is validated out-of-sample, but its
**NO-SHARD side is under-covered**: every SWE-bench and CodeSearchNet corpus is a large repository the
rule tells to shard, so the "don't shard" half rests on a single out-of-sample corpus (cdk-java). A
reviewer rightly asks for more evidence that the rule correctly withholds sharding when it should.

LocBench (Loc-Bench_V1, the LocAgent benchmark; Hugging Face `czlll/Loc-Bench_V1`, revision
`c44cf3b7…`) is a third, independently curated issue→file localization benchmark spanning many Python
projects. Two of its repositories are **balanced but small-flat-manifest** corpora that the rule
predicts should NOT be sharded — exactly the missing test:

| corpus | K (dir) | flat_reads | max-shard share | n (single-file gold) | rule verdict |
|---|---|---|---|---|---|
| dask    | 46 | 4 | 0.29 | 20 | **NO-SHARD** (flat≤5) |
| sqlglot | 29 | 1 | 0.34 | 14 | **NO-SHARD** (flat≤5) |

Both have genuine, balanced directory structure (sharding is a real option, max shard < 50% of files),
but a tiny flat manifest (4 and 1 reads) — so there is nothing for sharding to save, and the rule
predicts NO-SHARD. (ytdlp and flet were rejected: one directory shard holds >50% of files — degenerate,
not a valid sharding test.)

- **Query:** the issue text (`problem_statement`), cleaned + 2000-char cap (as in `swebench_corpus`).
- **Gold:** the single `.py` file the fix patch modifies, present in the pinned clone.
- **Corpora:** cloned at the newest instance's `base_commit` per repo; gold-in-corpus filter applied.

## Fixed measurement protocol (declared)

- gpt-4.1 (the internal endpoint `gpt-4.1_2025-04-14`, temperature 0), FROZEN v2 prompt, UNCHANGED `agent_llm_regime.py`.
- conditions `monolithic` vs `sharded:directory`, budgets R ∈ {5,10,20,40}.
- metric `success_at_budget`; corpus HELP verdict = mean directory−monolithic advantage over budgets ≥ 0.10.

## Pre-registered hypotheses (report each PASS/FAIL; persona pronounces)

- **H-NS1 (NO-SHARD confirmed):** on BOTH dask AND sqlglot the rule's NO-SHARD prediction is correct,
  i.e. sharding does NOT help (mean directory advantage < +0.10). PASS iff both do NOT help.
- **H-NS2 (pooled rule survives on the NO-SHARD side):** adding the 2 corpora to the 15-corpus set,
  leave-one-corpus-out accuracy of `flat>5 ∧ K<200` stays ≥ 0.85 over all 17 corpora.
- **H-NS3 (descriptive):** report the directory advantage magnitudes; a NO-SHARD corpus may show a
  small negative advantage (routing overhead with nothing to save).

## Integrity invariants

- Gold frozen + content-hashed + committed in its OWN commit before scoring.
- Public corpora only. Unchanged core harness (`agent_llm_regime.py`, `agent_bench.py`,
  `codebase_bench.py` byte-identical); a NEW analysis module imports the UNCHANGED cells and adds the
  2 measured corpora. Frozen k5/k8/k10/k13/k15 modules + digests unchanged.
- Deterministic; `--self-test` (known-answer incl. the H-NS outcomes); REPORT-DIGEST.
- Verdict is the persona operator's to pronounce. An honest outcome either way is reportable. STOP.

Memo: `results/RESULTS-regime-locbench-noshard.md`.

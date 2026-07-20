# PRE-REGISTRATION — whether-to-shard rule on a SECOND independent, human-verified benchmark

**Locked 2026-07-10, before any agent number on these corpora exists.** Gold is authored 100%
externally (SWE-bench Verified human-validated issue→file localization); it is frozen + content-
hashed + committed in its OWN commit BEFORE the scoring code runs (blindness proof). No threshold,
prediction, or hypothesis below is changed after seeing a measurement.

## Motivation

The whether-to-shard rule (`SHARD iff flat_reads > 5 AND K < 200`) is validated out-of-sample on 13
corpora, but **9 of the 13 external-gold corpora come from a single benchmark, CodeSearchNet**
(developer docstrings → documented file). A reviewer can reasonably ask whether the result is
specific to that one gold *source* and its short, docstring-style query distribution. This
pre-registration tests the rule on a **second, independent, human-verified benchmark with a
completely different query distribution**:

- **Source:** SWE-bench **Verified** (500 human-validated instances; Hugging Face
  `princeton-nlp/SWE-bench_Verified`, dataset revision `c104f840cc67f8b6eec6f759ebc8b2693d585d4a`).
- **Query:** the GitHub **issue text** (`problem_statement`) — natural-language bug/feature reports,
  hundreds–thousands of characters, authored by real users/maintainers (NOT by us, NOT docstrings).
- **Gold:** the **single `.py` file** that the human-verified fix patch modifies (instances whose
  verified patch touches exactly one `.py` file). The mapping issue→file is part of the
  human-validated SWE-bench artifact; nothing in the gold is authored by us.
- **Corpus:** the real repository, `git` cloned at a single pinned `base_commit` (the newest instance's,
  per repo); we keep only instances whose gold file exists in that frozen tree.

This is a genuinely different gold *source* (human-verified issue→patch, not docstring→file) and a
genuinely different *query distribution* (long issue prose, not one-line docstrings), so it is an
independent second test of the SAME index-free rule.

## Corpora (a-priori features, computed BEFORE scoring — index-free)

| corpus | lang | K (dir shards) | flat_reads | max-shard share | n queries | rule verdict |
|---|---|---|---|---|---|---|
| sympy    | Python | 52 | 14 | 0.12 | 50 (cap; 66 available) | **SHARD** (flat>5 ∧ K<200) |
| astropy  | Python | 31 | 10 | 0.15 | 19                       | **SHARD** (flat>5 ∧ K<200) |

Both corpora are well-balanced directory shards (max shard < 50% of files → non-degenerate, a valid
directory-sharding test). Both fall in the rule's SHARD region. **Note (scope, declared up front):**
every SWE-bench Verified repo large enough for single-file localization is a large mature project, so
this second benchmark can only exercise the **SHARD** side of the rule (there is no small-corpus /
`flat≤5` instance in SWE-bench). It therefore tests whether the rule's SHARD *predictions* hold on an
independent human-verified source, not the NO-SHARD side (already covered out-of-sample by cdk-java
at k=13).

## Fixed measurement protocol (declared)

- **Query text:** the cleaned `problem_statement`, truncated to a fixed **2000-character** cap
  (declared here, before any run, to bound prompt size uniformly). No other edit.
- **Agent:** gpt-4.1 (the internal endpoint `gpt-4.1_2025-04-14`, temperature 0), the FROZEN v2 prompt + descriptive
  NL manifest, the UNCHANGED `agent_llm_regime.py` harness.
- **Conditions:** `monolithic` vs `sharded:directory`, budgets R ∈ {5, 10, 20, 40}, per corpus.
- **Metric:** `success_at_budget` = fraction of queries whose gold file the agent OPENs within budget.
- **Corpus HELP verdict:** mean directory-minus-monolithic advantage over the 4 budgets ≥ 0.10 (the
  same `HELP = 0.10` threshold used by the k=13 module).

## Pre-registered hypotheses (report each PASS/FAIL; no combined verdict; persona pronounces)

- **H-SB1 (second-source confirmation):** on BOTH sympy AND astropy, the rule's SHARD prediction is
  correct, i.e. mean directory advantage ≥ 0.10 (the corpus HELPs). PASS iff both HELP.
- **H-SB2 (pooled rule survives a second source):** adding the 2 SWE-bench corpora to the 13-corpus
  set, the leave-one-corpus-out accuracy of `flat>5 ∧ K<200` stays ≥ 0.85 over all 15 corpora.
  PASS iff LOCO(flat>5) ≥ 0.85 at k=15.
- **H-SB3 (query-distribution robustness, descriptive):** report whether the agent's directory
  advantage on long issue-text queries is in the same band as the docstring/where-is corpora
  (report; not gated — a different query distribution may shift the magnitude).

## Integrity invariants

- Gold frozen + content-hashed + committed in its OWN commit before the scoring code runs.
- Public corpora only (no private/vault data).
- Unchanged core harness (`agent_llm_regime.py`, `agent_bench.py`, `codebase_bench.py` byte-identical);
  a NEW analysis module (`regime_predictor_swebench.py`) imports the UNCHANGED k=13 cells and adds the
  2 measured SWE-bench corpora. Frozen k5/k8/k10/k13 modules + digests unchanged.
- Deterministic; `--self-test` (known-answer, incl. the H-SB outcomes); REPORT-DIGEST sha256.
- Verdict is the persona operator's to pronounce, not the implementer's. STOP for review.

Memo: `results/RESULTS-regime-swebench.md`.

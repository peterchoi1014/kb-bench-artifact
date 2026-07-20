# PRE-REGISTRATION — which-key concentration correction, OUT-OF-SAMPLE on multi-target corpora

**Locked 2026-07-10, before any which-key cell on these corpora is measured.** Gold is authored 100%
externally (SWE-bench issue→fix-patch file sets), frozen + content-hashed + committed in its OWN commit
BEFORE the cell-building code runs. No hypothesis or threshold below changes after seeing a number.

## Motivation

The which-key selector picks a shard key by `score(key) = predicted_tax · (1 − C)`, where `C` is the
gold concentration. The novel part is the `(1 − C)` correction; on the existing 9 corpora it is
**inert on the single-target corpora (C=1)** and was **decisive on exactly one** multi-target corpus
(kubernetes). A reviewer therefore rightly notes the correction is validated on ~1 corpus. This
pre-registration tests the correction OUT-OF-SAMPLE on **three new, strongly multi-target corpora**,
with **externally authored** gold, where `C ≪ 1` so the correction is highly active.

- **Source:** the FULL SWE-bench test set (Hugging Face `princeton-nlp/SWE-bench`), using instances
  whose developer fix patch modifies **2–5 `.py` files** (a genuine multi-file localization query).
  The patch→file mapping is the real developer fix; nothing in the gold is authored by us. (We use the
  full set, not Verified-only, purely to reach adequate multi-target sample sizes; the "Verified"
  label concerns issue solvability, not the correctness of the patch→file localization we rely on.)
- **Query:** the issue text (`problem_statement`), cleaned + truncated to 2000 chars (as in
  `swebench_corpus.py`).
- **Gold:** the SET of `.py` files the patch modifies, restricted to files present in the pinned clone.
- **Corpora (cloned at the pins already frozen for the whether-to-shard test):**

| corpus | K (dir) | n (multi-file gold) | mean directory-C |
|---|---|---|---|
| sympy      | 52 | ~57 | ~0.54 |
| matplotlib | 90 | ~38 | ~0.49 |
| sklearn    | 56 | ~19 | ~0.48 |

All three have `C ≪ 1` (strongly multi-target), so the `(1 − C)` correction is far more active here than
on any existing which-key corpus (existing C ∈ [0.74, 0.84]). None is in the existing which-key set.

## Fixed protocol (declared)

- **Cells:** built by the UNCHANGED `whichkey_corpus.py` (directory / lexical / semantic partitions;
  bge-small semantic shards frozen to disk with a sha256; routing-pass `tax = 100·(β − βρ)`). No agent,
  no model call beyond the frozen embedding step.
- **oracle key:** the key with the lowest MEASURED routing tax (aggregated over the route-topk grid,
  as in the frozen `whichkey_predictor`).
- **selector:** `argmin_key predicted_tax·(1−C)`, ties broken by raw `predicted_tax` (as in the paper).

## Pre-registered hypotheses (report each PASS/FAIL; no combined verdict; persona pronounces)

- **H-WK1 (correction selects OOS):** on the three new corpora, `score = predicted_tax·(1−C)` picks the
  oracle key on **≥ 2 of 3**. PASS iff ≥ 2/3.
- **H-WK2 (correction ≥ raw, OOS):** the corrected selector matches the oracle on at least as many of
  the three corpora as the raw `predicted_tax` selector, AND strictly more on at least one (i.e. the
  correction is not merely inert here). PASS iff `corrected ≥ raw` over the 3 AND `corrected > raw` on
  ≥ 1 corpus. (If the correction never flips a pick, it is honestly reported as inert even at C≪1.)
- **H-WK3 (pooled, descriptive):** report pooled correct-key rate over the combined 9 + 3 = 12 corpora
  for the corrected vs raw selector. Not gated.

## Integrity invariants

- Gold frozen + content-hashed + committed in its OWN commit before any cell is built.
- Public corpora only. Unchanged which-key core (`whichkey_predictor.py`, `content_bench.py`,
  `predictor.py` byte-identical); the cell builder `whichkey_corpus.py` and a NEW scoring module import
  the UNCHANGED core. Frozen k=5/k=9 which-key modules + digests unchanged.
- Deterministic (frozen bge shard maps + sha256); scoring module ships `--self-test` + REPORT-DIGEST.
- Verdict is the persona operator's to pronounce. STOP for review. An honest NEGATIVE outcome
  (correction does not generalize) is a valid, reportable result and must not be suppressed.

Memo: `results/RESULTS-whichkey-swebench-oos.md`.

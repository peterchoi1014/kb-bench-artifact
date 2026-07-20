# RESULTS — which-key (1−C) correction, OUT-OF-SAMPLE: REFUTED

**Pre-registration:** `results/PREREG-whichkey-swebench-oos.md` (locked before scoring).
**Module:** `kb_bench/whichkey_swebench_oos.py` (`--self-test` PASS; REPORT-DIGEST
`b37f79546b0f23b73cf02a3faef31ff95212d65082201bc50f75d2aefba8140c`).
**Cells:** `kb_bench/data/whichkey-swebench-{sympy,matplotlib,sklearn}-cells.csv` (built by the
UNCHANGED `whichkey_corpus.py`, GPU bge-small semantic shards frozen). **Gold:**
`kb_bench/gold/whichkey_swebench_{sympy,matplotlib,sklearn}.json` (frozen + content-hashed +
committed before scoring, commit `a06b71e`).

## Why this test

The which-key selector picks a shard key by `score = predicted_tax·(1−C)`. On the frozen 9 corpora the
`(1−C)` correction is inert on the single-target corpora and was decisive on exactly **one** multi-target
corpus (kubernetes), so its generalization was untested. We pre-registered a test on **three new,
strongly multi-target corpora** with **external** gold — full SWE-bench 2–5-`.py`-file developer-fix
patches (query = issue, gold = the file set) — where directory concentration is much lower than any
existing corpus, so the correction is highly active.

## Measured (routing-pass tax, points; oracle = lowest measured tax)

| corpus | n | oracle key | routing-probe pick (raw) | corrected pick | tax-regret |
|---|---|---|---|---|---|
| sympy      | 64 | directory | directory | directory | +0.00 |
| sklearn    | 21 | semantic  | directory | directory | +0.26 (near-tie) |
| matplotlib | 35 | semantic  | directory | directory | +2.06 |

## Outcome — the correction is REFUTED out-of-sample

- **Inert:** the corrected pick equals the raw routing-probe pick on **all three** corpora — the
  correction never changes a pick, so it cannot rescue the two semantic-oracle cases.
- **Exact-key match 1/3:** only sympy (where directory is the oracle) is correct; on sklearn and
  matplotlib the oracle is semantic but both the probe and the correction pick directory.
- **Mechanism:** developer fixes touch multiple files that usually sit in the *same* directory, so
  directory concentration `C` stays high (0.84–0.90) even though the gold is multi-file. The `(1−C)`
  correction discounts high-`C` keys, so it discounts directory *most* — reinforcing directory exactly
  when semantic is the oracle. The correction is miscalibrated for this kind of gold.

| pre-registered hypothesis | outcome |
|---|---|
| **H-WK1** corrected picks oracle ≥ 2/3 | **FAIL** (1/3) |
| **H-WK2** corrected ≥ raw AND strictly > raw on ≥ 1 | **FAIL** (equal; 0 flips) |
| **H-WK3** pooled 12-corpus key-match (descriptive) | raw 9/12, corrected 10/12; OOS both 1/3 |

Tax-regret stays small on 2/3 (0.00, +0.26) but is a genuine +2.06-pt miss on matplotlib.

## Interpretation (no verdict — persona pronounces)

The which-key routing-probe selector is useful *in-sample* (8/9), but its novel `(1−C)` concentration
correction — the genuinely new part of the design tool — **does not generalize** to externally-authored
multi-target gold: on three fresh corpora it is inert (0 flips) and matches the oracle key on only 1/3,
with a characterized miscalibration (high directory concentration in developer-fix gold). This is the
which-key analogue of the refuted √K floor for whether-to-shard: a pre-registered honest negative that
tells us the correction is an unvalidated heuristic, not a second design law. The paper is updated to
report which-key as a routing-probe selector whose concentration correction failed an out-of-sample
test, rather than as a validated second contribution.

Integrity: unchanged which-key core (`whichkey_predictor.py`, `content_bench.py`, `predictor.py`
byte-identical); frozen k=5 / k=9 modules + digests unchanged; gold frozen + committed before scoring;
deterministic module with self-test + digest. STOP for operator review.

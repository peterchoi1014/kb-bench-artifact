# RESULTS — read-budget regime predictor, WIDENED to k=10 corpora

**Module:** `kb_bench/regime_predictor_widened10.py` (stdlib, deterministic, `--self-test`, digest).
**Pre-registration:** `results/PREREG-regime-widening-k10.md` (gold frozen + amended to n=50 before
scoring). **Frozen k=5/k=8 modules UNCHANGED.**

## Question
Does the budget-independent rule (`SHARD iff flat_reads>~4 AND K<200`, LOCO ≈0.87 at k=8) survive
two DISCRIMINATING corpora — flink (Java, K=22, flat=9) and goeth (go-ethereum, Go, K=31, flat=5)?

## Result — the widening partly REFUTES the strong rule (pre-registered, honest)
| hypothesis | outcome |
|---|---|
| H-W10a budget-indep(flat>4) LOCO ≥ 0.83 | **FAIL** (0.742) |
| H-W10b flink AND goeth help at R=40 | **FAIL** (flink yes +0.14, goeth **no** −0.14) |
| H-W10c budget-indep LOCO > budget-dep | **PASS** (0.710 > 0.581) |

- **flink** confirms budget-independence: sharding helps at R=10/20/40 though flat=9 < budget
  (mono does not recover) — budget-dependent rule wrong, budget-independent right.
- **goeth** is a **counterexample**: sharding HURTS at every budget (mono ~0.60 > dir ~0.50).
  flat=5 is a tiny manifest read cheaply monolithically; K=31 routing cost exceeds the saving —
  the qiskit (flat=2) mechanism at flat=5. The pre-registered flat>4 floor mis-fires here.

| rule | LOCO (10 corpora / 31 cells) |
|---|---|
| budget-dependent (flat>budget ∧ K<200) | 0.613 |
| budget-independent flat>4 (pre-registered) | **0.742** |
| budget-independent flat>5 (in-band, post-hoc) | 0.871 |

(LOCO under the k=8 rounding convention for the juju@R5 knife-edge adv≈+0.10; strict-float gives
0.581 / 0.710 / 0.839 — same qualitative conclusion.)

## Honest interpretation (no verdict)
The rule's **size floor** is its sensitive parameter. The clean k=8 story (flat>4, 0.87) does not
survive goeth; the shard/don't-shard boundary sits around **flat_reads ≈ 5–6**, and corpora right
at it (goeth 5, thredds 6) are where the rule is uncertain. We report flat>4 as the pre-registered
primary (0.710) and flat>5 (0.839, within the pre-declared 2–5 robustness band) as a sensitivity to
validate on FUTURE corpora — an index-free heuristic with a fuzzy floor, **not** a calibrated law.
django@{10,20,40} remains the gold-position confound. Operator decides; no verdict drawn.

## Integrity
Pre-registered; gold frozen + content-hashed + committed before scoring (n=50 amendment recorded
before any advantage read); core + prior modules byte-identical (NEW module only); gpt-4.1 temp 0;
deterministic + `--self-test`; committed on main, NO PR. STOP for operator review.

REPORT-DIGEST sha256=0acc3c0410e7bb39fa11d04334c0a95c0ce0e8a45265d43a8f05f3f3d5fa1902

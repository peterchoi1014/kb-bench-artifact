# RESULTS — regime rule: out-of-sample test of a K-scaled floor (validates flat>5)

**Module:** `kb_bench/regime_predictor_sqrtk.py` (stdlib, deterministic, `--self-test`, digest).
**Pre-registration:** `results/PREREG-regime-sqrtk.md` (gold frozen + hypotheses fixed before scoring).
**Frozen k=5/k=8/k=10 modules UNCHANGED.**

## Question
The k=10 widening left the regime rule's size floor fuzzy (`flat>4` failed 0.742; post-hoc `flat>5`
recovered 0.87). Is the floor K-SCALED (mechanistic `flat_reads > sqrt(K)`, motivated by routing
cost growing with the number of shards) or CONSTANT? We test out-of-sample on 3 fresh, discriminating
corpora (cdk-java K=9, moby-go K=27, influx-go K=32; all flat=5, so the rules disagree).

## Result — sqrt(K) REFUTED out-of-sample; flat>5 VALIDATED
Measured mean directory advantage: cdk-java **+0.035** (no help), moby-go **-0.390** (hurts),
influx-go **-0.085**. The linchpin cdk-java (low K) did NOT benefit at flat=5 — refuting sqrt(K)'s
prediction that cheap low-K routing makes flat=5 worthwhile. All three flat=5 corpora failed to
benefit regardless of K: the floor is ~CONSTANT, not K-scaled.

| pre-registered hypothesis | outcome |
|---|---|
| H-SK1 sqrtK correct ≥2/3 AND ≥ better constant | **FAIL** (sqrtK 2/3 vs const5 3/3) |
| H-SK2 cdk advantage > moby AND influx (K-direction) | **PASS** (+0.035 > −0.39, −0.085) |
| H-SK3 pooled sqrtK LOCO ≥ const4 AND ≥ 0.83 | **FAIL** (0.814 < 0.83) |

| rule | LOCO (13 corpora / 43 cells) | new corpora (cdk/moby/influx) |
|---|---|---|
| flat>4 (pre-reg k=8) | 0.535 | 0/3 |
| **flat>5 (out-of-sample validated)** | **0.907** | **3/3** |
| flat>6 | 0.814 | 3/3 |
| flat>sqrt(K) (mechanistic) | 0.814 | 2/3 |

## Net (no verdict)
The read-budget regime rule is **`SHARD iff flat_reads > 5 AND K < 200`** — an index-free
constant-floor heuristic, now **validated out-of-sample** (3/3 frozen fresh corpora; LOCO 0.907 over
13 corpora). This is a stronger, non-circular claim than the k=10 fuzzy floor: `flat>5` was post-hoc
at k=10, but the frozen out-of-sample test promotes it to validated, while the fancier K-scaled form
was tested and refuted. The mechanism direction survives weakly (H-SK2: higher K makes sharding hurt
MORE below the floor) but does not lift low-K corpora over the floor. django@{10,20,40} remains the
sole gold-position confound. Operator decides; no verdict drawn.

## Integrity
Pre-registered; gold frozen + content-hashed before scoring; corpora chosen from a-priori features
to make the rules disagree, frozen before any advantage read; core + prior modules byte-identical
(NEW module + gold + traces only); gpt-4.1 temp 0; deterministic + `--self-test`; on main, NO PR.
STOP for operator review.

REPORT-DIGEST sha256=cdffb0be4f9637b92a3724e026f6139135ab4697fb5b13738bc84462535f76c3

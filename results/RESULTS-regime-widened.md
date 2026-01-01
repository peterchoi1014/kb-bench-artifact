# RESULTS — read-budget regime predictor, WIDENED to k=8 corpora

**Module:** `kb_bench/regime_predictor_widened.py` (stdlib, deterministic, `--self-test`, REPORT-DIGEST).
**Pre-registration:** `results/PREREG-regime-widening.md` (frozen before scoring).
**Frozen predictor (k=5) UNCHANGED:** `kb_bench/regime_predictor.py`, digest `0e7cd38f…`, LOCO 0.909.
**REPORT-DIGEST:** `sha256=68ec709c9246fb66ec56024503b0272c9c6e6722349200f3cb1a0f55130e0b13`.

## Question
Does the cheap, index-free k=5 design rule — *SHARD iff flat_reads > budget AND K < 200* (LOCO
0.909 over react/django/k8s/qiskit/union) — generalize to more corpora? The n=5/11-cell result was
the fragile part of the archival claim. We add **three structurally distinct** corpora and re-verify
leave-one-corpus-out (LOCO).

## Method (pre-registered, blind/frozen gold before scoring)
Three new corpora × R∈{5,10,20,40}, gpt-4.1_2025-04-14 (the internal endpoint gcr/shared, temp 0), monolithic vs
sharded:directory, via the UNCHANGED agent-trace harness (`agent_bench.py` byte-identical; NEW
adapters only: `agent_llm_regime.py`, `csn_corpus.py`). A-priori features measured before scoring.

| corpus | lang / genre | gold provenance | n_files | K | flat_reads | n | mono | dir |
|---|---|---|---:|---:|---:|---:|---:|---:|
| github-docs | docs (Markdown) | hand, blind, frozen `6bbac12` | 3660 | 38 | 18 | 24 | 0.125 | 0.958 |
| thredds | Java | **external** CSN java/test (hash `6da60622…`) | 913 | 19 | 6 | 99 | 0.051 | 0.15–0.17 |
| juju | Go | **external** CSN go/train (hash `03da8b13…`) | 1711 | 40 | 16 | 100 | 0.10–0.11 | 0.21–0.24 |

Trace provenance: `results/agent-trace-{githubdocs,thredds-java,juju-go}-gpt-4.1_2025-04-14-*`.

## Result — the pre-registered predictions FAILED; the budget term does NOT generalize

The pre-registered rule predicted that directory-sharding stops helping once the budget clears the
flat manifest (`flat_reads ≤ budget`), as django did. It does **not**: on all three new corpora the
**monolithic agent does not recover as the read budget grows** — github-docs mono = 0.125 even at
R=40 (flat=18 ≪ 40), thredds/juju show a roughly constant directory advantage across R. All 12 new
cells are HELP; the budget rule mispredicts every high-budget one (7 cells).

Dropping the budget term recovers generalization. Two cheap, index-free rules over 8 corpora / 23 cells:

| rule | form | LOCO (23) | binary-rule acc | note |
|---|---|---:|---:|---|
| budget-dependent (published k=5 form) | flat_reads > **budget** ∧ K<200 | **0.783** | 0.652 | down from 0.909 |
| budget-dependent (exploration-lab form) | flat_reads>budget − K/500 | 0.565 | — | lab baseline algebra |
| **budget-independent (widened)** | flat_reads > **~4** ∧ K<200 | **0.870 / 0.826** | 0.870 | see knife-edge |

The budget-independent LOCO is **robust** to the size floor (flat>2..5), the K-gate (200..300), and
the routing-tractability weight (all → 0.826 under the lab harness). The **0.870 vs 0.826** gap is a
single knife-edge cell: **juju@R5 has advantage exactly +0.10** (mono 0.11, dir 0.21) — HELP under
rounding (0.870), no-HELP under strict float compare (0.826). Either way it is a large, robust gain.

### Full 23-cell table (lab = measured HELP label; ruleB/ruleS = budget / size rule)
```
corpus         R  flat    K   mono    dir     adv lab ruleB ruleS
react        5-40  55   46  0.036  ~0.74  +~0.71  1    1     1
django         5    18   24  0.250  0.958  +0.708  1    1     1
django    10/20/40  18   24  0.92-0.96 0.958 ~0.0  0  1/0/0   1   <- gold-position confound
k8s           10   150   73  0.133  0.500  +0.367  1    1     1
qiskit        10     2   20  0.670  0.540  -0.130  0    0     0
union         10    41  680  0.010  0.010  +0.000  0    0     0
github-docs 5-40   18   38  0.125  0.958  +0.833  1  1/1/0/0 1
thredds      5-40    6   19  0.051  ~0.16  +~0.11  1  1/0/0/0 1
juju         5-40   16   40  0.10   ~0.22  +~0.12  1  1/1/0/0 1
```

## Sole systematic error = django@{10,20,40} (irreducible a-priori confound)
Under the budget-independent rule, **every** held-out corpus scores 4/4 or 1/1 **except django**
(1/4): django’s monolithic agent recovers at R≥10 because its gold files sit in the first flat-
manifest pages. github-docs (flat=18, K=38) and juju (flat=16, K=40) sit at nearly identical
a-priori features but DO benefit — so no a-priori (byte-size, shard-count) feature can separate
django@{10,20,40} from them. This is the **same** gold-position confound that was the single miss at
k=5, now the dominant residual. It requires a retrieval probe to see; byte-size cannot.

## Pre-registered hypotheses (mechanical outcomes)
- **H-W1** (LOCO ≥ 0.85 with new cells): **FAIL for the published budget rule** (0.783). The revised
  budget-independent rule **passes** (0.870) / is borderline (0.826).
- **H-W2** (per-corpus LOCO ≥ 0.75): **FAIL** — django 1/4 = 0.25 under both rules.
- **H-W3** (advantage larger below flat_reads than above): **FAIL** — advantage is ~flat in budget
  (monolithic does not recover); this is the core refutation of the budget mechanism.

## Interpretation (honest; no verdict)
The k=5 budget-dependence was **corpus-specific** (a property of django’s gold position), not a
general law. Across 8 structurally diverse corpora (JS / Python / Go / Java / docs; hand + external
gold) the robust cheap design rule is **budget-independent**: *shard iff the flat manifest is
non-trivial (more than a few pages of files) AND the shard count is tractable (K < ~200)*, LOCO ≈
0.83–0.87. This is arguably a **cleaner** systems statement (a corpus owner decides from manifest
size + shard count alone, with no budget knob), but it is a **post-hoc** rule revision validated by
LOCO — to be confirmed on future corpora, not a pre-registered result. django’s gold-position
confound remains the honest ceiling on any a-priori rule.

## Integrity
Pre-registered; gold frozen + content-hashed and committed BEFORE scoring; core harness
(`agent_bench`/`codebase_bench`/`bench`/`stats`/`external_codesearchnet`/`regime_predictor`)
byte-identical; NEW modules only, each `--self-test` PASS; gpt-4.1 temp 0; deterministic +
REPORT-DIGEST; exploration ledger isolated in `~/repos/read-budget-regime-lab` (campaign `widened`,
node n2). Committed on branch `feat/regime-widen-k8`, NO PR. **STOP for operator review; the persona
pronounces the verdict.**

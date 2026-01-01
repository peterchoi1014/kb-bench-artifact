# RESULTS — Joint spread + routing decomposition on multi-target code gold

> Generated 2026-06-17 from `kb_bench/predictor.py --joint` over a NEW, blind, frozen
> multi-target React gold set + the FROZEN content-shard maps. Deterministic (byte-identical
> re-runs; sha256 of the report body `ad1cee64c307033b…`).
> Companion to `RESULTS-routing-precondition.md`, `RESULTS-codebase-generalization.md`,
> `RESULTS-content-sharding.md`.
>
> **Follow-up (run 2):** the `spread_ceiling = 1.000` confound flagged below is addressed in
> **`RESULTS-spread-binding.md`**, which shrinks `route_topk` below the gold fan-out (grid
> `{1,2,3}`) to force the spread term to bind — no new gold authored.
>
> **Reproduce:**
> ```bash
> git clone https://github.com/facebook/react.git kb_bench/.cache/repos/react
> git -C kb_bench/.cache/repos/react checkout ad78e251e2f64638a326c038fe130b5ed00a2726
> ~/.venvs/kb-bench/bin/python kb_bench/predictor.py --joint      # all 3 keys (semantic needs the venv)
> python3 kb_bench/predictor.py --joint --keys directory,lexical  # stdlib-only subset
> python3 kb_bench/bench.py --self-test                           # core still torch-free: PASS
> ```

## Why this memo exists — the C-degeneracy gap

`RESULTS-routing-precondition.md` decomposed the read-budget routing precondition into **two**
separately-measurable failure modes:

- **Spread loss** — relevant docs span shards → predicted by relevance concentration `C(P,W)`
  (retrieval-free; binds for *multi-target* queries).
- **Routing loss** — the query can't name its shard → query↔shard alignment / routing recall
  (binds for *single-target* queries; a semantic shard key supplies it).

But the two modes were only ever validated on **different corpora in isolation**: spread loss on
the multi-target wiki, routing loss on the **single-target** code gold. On code, every query had
`|R(q)| = 1`, so `C ≡ 1.000` was **degenerate** — concentration could not vary, and the spread term
was untestable on code. That memo's own threats section names the fix: *"adding corpora with
multi-target code queries (to make concentration non-degenerate on code) is the next step."*

This memo runs that step. It introduces **24 multi-target React queries** (each `|R| ∈ [2,6]`,
each spanning **≥ 2 directory shards**) so `C` varies on code, then asks whether the two modes
**jointly** predict the measured routing tax on **one** corpus under **three** frozen shard keys.

## Integrity protocol (blind / frozen / unchanged harness)

- **Blind authoring.** The 24 queries (`kb_bench/gold/codebase_multitarget_queries.json`, class
  `concept-multi`) were authored by **reading React source only** at the frozen commit
  `ad78e251`. No retriever, router, or scorer was run, and **no recall/tax number was observed**,
  before the gold was written. Every relevant file genuinely co-answers its query (a developer
  needs all of them); each relevant set spans ≥ 2 directory shards under
  `codebase_bench.shard_key(containers={"packages"})` so concentration is non-degenerate.
- **Freeze-before-score.** The gold was committed **alone** (commit `20596b5`, *"test: add
  multi-target react gold (blind, frozen)"*) **before** any scoring/predictor code was written.
  The git history is the blindness proof.
- **Frozen partitions, reused unchanged.** The semantic and lexical shard keys reuse
  `data/content-shards-{semantic,lexical}.json` (`file_to_shard`, K=46) **verbatim** — never
  reclustered. Routers are content-only (blind-safe): directory + lexical use the BM25-over-shard
  router; semantic uses a centroid router whose centroids are the **means of the frozen shards'
  file embeddings**. Both routers reproduce the previously-frozen routes on the original 28 queries
  **exactly (28/28)**, confirming faithful reuse with no reclustering.
- **Unchanged core.** All scoring is `bench.py`'s untouched BM25 + `recall_at_k` + `reads_for`.
  `bench.py --self-test` still **PASSES**. The directory key reproduces the canonical
  `codebase_bench.py` harness exactly (beta 0.351, confined recall 0.128, tax 22.2 pts).

## Pre-registration (verbatim — fixed before any scoring)

**Predictor (parameter-free; nothing is fit or tuned):** per query `q` under a key,

```
beta(q)  = recall_full(q)                                  # sharding-independent R@k
rho(q)   = |relevant files whose shard ∈ routed top-3| / |relevant files|   # routing coverage
r_hat(q) = beta(q) * rho(q)                                # PREDICTED routed recall
```

Aggregated per key:

```
predicted_routed_recall = mean_q r_hat(q)
measured_routed_recall  = mean_q recall_routed(q)          # measured by the harness
predicted_tax = (mean beta − mean(beta*rho)) * 100
measured_tax  = (mean beta − measured_routed_recall) * 100
residual = measured_routed_recall − predicted_routed_recall    # expect small, POSITIVE
spread_ceiling     = mean_q( |relevant in its OWN gold shards, oracle-capped at top-3| / |R| )
routing_efficiency = E[rho] / E[spread_ceiling]
```

`beta*rho` is kept **as-is**: it is a conservative **lower bound** (confining BM25 to the routed
shards only removes competitors, never demotes an in-shard relevant doc), so the signed residual is
the rank-promotion slack. We do **not** "correct" beta within routed shards (that would be circular).

**Pre-registered decision rule — GO ("predictive theory earned") iff ALL THREE:**

- **(a)** `mean over the 3 keys of |predicted_routed_recall − measured_routed_recall| ≤ 0.05`
- **(b)** `predicted_tax preserves the key ORDER of measured_tax` (Spearman ρ = 1 over the 3 keys;
  expect semantic < lexical ≈ directory)
- **(c)** `mean C over the new gold < 0.9` (genuinely non-degenerate; report pooled and per-key)

Otherwise **REFUTE → negative result.**

## Results — per-key table

24 multi-target queries, k=10, route_topk=3, budget=20 480 B, K=46 shards per key. `beta` (mean
recall_full) is sharding-independent and identical across keys (integrity-asserted).

| key | K | n | mean C | beta | predicted RR | measured RR | residual | predicted tax | measured tax | spread_ceiling | routing_eff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| directory | 46 | 24 | 0.811 | 0.351 | 0.083 | 0.128 | **+0.046** | 26.8 | 22.2 | 1.000 | 0.236 |
| semantic  | 46 | 24 | 0.847 | 0.351 | 0.192 | 0.299 | **+0.107** | 15.9 |  5.2 | 1.000 | 0.524 |
| lexical   | 46 | 24 | 0.834 | 0.351 | 0.088 | 0.153 | **+0.065** | 26.3 | 19.8 | 1.000 | 0.257 |

Notes:
- **All residuals are positive** (+0.046 / +0.107 / +0.065), the pre-registered direction:
  `beta*rho` under-predicts measured routed recall (rank-promotion slack). The slack is largest for
  the semantic key (+0.107).
- **spread_ceiling = 1.000 for every key**: because each query's gold spans ≤ 3 shards by design, an
  oracle capped at top-3 always covers all relevant files. Hence `routing_efficiency = E[rho]`, and
  the *entire* measured loss here is **routing** loss, not spread loss — spread is non-degenerate in
  `C` (it varies 0.81–0.85) but does not itself cap routed recall at this gold's shard-fan-out.

## Pre-registered decision rule — applied (mechanical)

```
(a) mean_k |predicted_routed_recall − measured_routed_recall| = 0.0724  ≤ 0.05   -> False
    per-key abs err: directory=0.0457, semantic=0.1068, lexical=0.0648
(b) predicted_tax preserves measured_tax key-order (Spearman rho = 1): rho=1.0000 -> True
    predicted_tax: directory=26.8, semantic=15.9, lexical=26.3
    measured_tax:  directory=22.2, semantic= 5.2, lexical=19.8
(c) mean C over new gold < 0.9: pooled=0.8306 -> True
    per-key C: directory=0.811, semantic=0.847, lexical=0.834
```

| criterion | result |
|---|:--:|
| (a) point-calibration of routed recall (≤ 0.05) | **False** |
| (b) tax key-order preserved (Spearman ρ = 1) | **True** |
| (c) concentration non-degenerate (mean C < 0.9) | **True** |

### MECHANICAL OUTCOME: **REFUTE (negative result)**

GO requires all three; criterion **(a) fails** (0.0724 > 0.05), so the rule returns REFUTE. The
`beta*rho` lower bound is a correct **ordinal** predictor — it preserves the key ranking exactly
(b: semantic < lexical < directory, matching measured) and the C-degeneracy gap is closed
(c: C ≈ 0.83, no longer ≡ 1.0) — but it is **not a calibrated point predictor** of routed recall:
the conservative lower bound systematically under-predicts by more than 5 points once averaged,
driven by the semantic key's +0.107 rank-promotion slack.

> This is the mechanical output of the pre-registered rule. It is **not** a final research verdict;
> see "Handover" below.

## Honest threats / scope

- **Single-bound predictor, by design.** `beta*rho` is a deliberate lower bound, so a *positive*
  residual is expected; criterion (a) tests whether that slack stays within 5 points. It does not
  on average (semantic blows it). A two-sided or slack-corrected estimator would be a *different*
  (post-hoc) predictor and is **not** what was pre-registered — we did not swap it in to pass.
- **Spread term is untested at this fan-out.** Because every query's gold spans ≤ 3 shards,
  `spread_ceiling = 1.0` and the oracle never drops a relevant file; all measured loss is routing
  loss. `C` varies (0.81–0.85) but does not bind here. Testing the spread term would require gold
  whose relevant set spans **> 3** shards (forcing oracle-capped spread loss) — not constructible
  under the current directory-shard granularity without much larger relevant sets.
- **Small n, one repo.** 24 queries, single commit of facebook/react, single author. The key-order
  result (b) is over only 3 points with a near-tie (directory 22.2 ≈ lexical 19.8 measured; 26.8 ≈
  26.3 predicted) — Spearman ρ = 1 is real but fragile to that tie.
- **Routing coverage uses the routed top-3.** `rho` and `recall_routed` both depend on the content
  router; the semantic router's advantage (E[rho]=0.524 vs 0.236/0.257) drives both the lower
  measured tax and the larger residual. The predictor and the measurement share the routing pass, so
  (a)'s failure is about *calibration*, not about routing being mis-measured.
- **Determinism / blindness.** Re-runs are byte-identical; gold was frozen in git (`20596b5`)
  before any scoring code (`feat:` commit) existed. No query was edited after any score was seen.

## Appendix — per-query breakdown (beta, and per-key rho / routed recall)

```
qid    n   beta | dir rho rRtd | sem rho rRtd | lex rho rRtd
mt-01  3   0.00 | 0.00 0.00   | 1.00 0.33   | 0.00 0.00
mt-02  3   0.00 | 0.00 0.00   | 0.33 0.00   | 0.33 0.00
mt-03  3   0.67 | 1.00 0.67   | 1.00 0.67   | 0.67 0.67
mt-04  4   0.25 | 0.50 0.25   | 0.75 0.50   | 0.00 0.00
mt-05  2   0.00 | 0.50 0.00   | 0.00 0.00   | 0.50 0.50
mt-06  3   0.33 | 0.67 0.33   | 0.33 0.00   | 0.00 0.00
mt-07  3   0.00 | 0.33 0.33   | 1.00 0.00   | 0.33 0.00
mt-08  2   0.00 | 0.00 0.00   | 0.50 0.00   | 0.50 0.50
mt-09  2   0.50 | 0.00 0.00   | 1.00 0.50   | 0.00 0.00
mt-10  3   0.00 | 0.00 0.00   | 1.00 0.67   | 0.33 0.33
mt-11  3   0.33 | 0.00 0.00   | 0.00 0.00   | 0.33 0.00
mt-12  2   0.50 | 1.00 0.50   | 0.00 0.00   | 0.00 0.00
mt-13  2   0.50 | 0.00 0.00   | 0.50 0.00   | 1.00 0.50
mt-14  2   0.50 | 0.00 0.00   | 0.50 0.50   | 0.00 0.00
mt-15  3   1.00 | 0.00 0.00   | 0.33 0.33   | 0.33 0.33
mt-16  2   0.00 | 0.00 0.00   | 0.50 0.50   | 0.00 0.00
mt-17  3   0.33 | 0.67 0.00   | 0.00 0.00   | 0.00 0.00
mt-18  3   0.67 | 0.00 0.00   | 0.33 0.33   | 0.33 0.33
mt-19  2   0.00 | 0.00 0.00   | 0.00 0.00   | 0.50 0.00
mt-20  3   0.33 | 0.00 0.00   | 1.00 0.33   | 0.00 0.00
mt-21  2   1.00 | 0.00 0.00   | 1.00 1.00   | 0.50 0.50
mt-22  2   0.50 | 0.50 0.50   | 0.50 0.50   | 0.00 0.00
mt-23  2   1.00 | 0.00 0.00   | 0.50 0.50   | 0.00 0.00
mt-24  2   0.00 | 0.50 0.50   | 0.50 0.50   | 0.50 0.00
```

## Handover

Per protocol, this memo reports the **numbers** and the **mechanical outcome** of the
pre-registered rule (**REFUTE**). It deliberately does **not** pronounce an authoritative research
verdict — the experiment is handed back for operator (persona) review of whether the failed
calibration criterion (a), the satisfied order criterion (b), and the now-non-degenerate
concentration (c) together warrant refining the pre-registration, gathering more gold, or recording
the negative result as-is. Do not re-tune the predictor against these scores.

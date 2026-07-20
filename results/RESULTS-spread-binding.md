# RESULTS — route_topk spread-binding sweep (run 2)

> Generated 2026-06-17 from `kb_bench/predictor.py --spread-sweep` over the FROZEN, blind,
> multi-target React gold (24 queries) + the 28 single-target gold as a control + the FROZEN
> content-shard maps, all reused UNCHANGED. Deterministic (byte-identical re-runs; sha256 of the
> report body `a78134908333a3d3…`, the `REPORT-DIGEST` line the program prints over every key
> number).
> Direct successor to **`RESULTS-joint-decomposition.md`** (run 1); companion to
> `RESULTS-routing-precondition.md`, `RESULTS-codebase-generalization.md`,
> `RESULTS-content-sharding.md`.
>
> **Reproduce:**
> ```bash
> git clone https://github.com/facebook/react.git kb_bench/.cache/repos/react
> git -C kb_bench/.cache/repos/react checkout ad78e251e2f64638a326c038fe130b5ed00a2726
> ~/.venvs/kb-bench/bin/python kb_bench/predictor.py --spread-sweep      # all 3 keys (semantic needs the venv)
> python3 kb_bench/predictor.py --spread-sweep --keys directory,lexical  # stdlib-only subset
> python3 kb_bench/bench.py --self-test                                  # core still torch-free: PASS
> python3 kb_bench/content_bench.py --self-test                          # PASS
> ```

## Why this memo exists — the run-1 `spread_ceiling ≡ 1` confound

Run 1 (`RESULTS-joint-decomposition.md`) introduced 24 blind multi-target React queries
(`|R| ∈ [2,6]`) and asked whether a pre-registered predictor predicts the routing tax under three
frozen shard keys (directory / semantic / lexical). It found point-calibration of `beta*rho`
**REFUTED**, but uncovered a **confound**: `spread_ceiling = 1.000` on *every* key, because each
query's gold spans **≤ 3 shards** and the routing budget was fixed at `route_topk = 3`, so an
oracle router always covered all of a query's gold shards. The **spread** failure mode therefore
**never bound** — the entire run was *routing-dominated*, and the spread term (the retrieval-free
relevance-concentration ceiling) was untestable. Run 1's own threats section names the fix:
*"Testing the spread term would require gold whose relevant set spans > 3 shards (forcing
oracle-capped spread loss)."*

Run 2 does that **without authoring any new gold** (zero new rigging surface): instead of widening
the gold's shard fan-out, it **shrinks the routing budget** `route_topk` **below** the gold fan-out,
over a **pre-declared grid `{1, 2, 3}`**, forcing spread to bind. At `route_topk = 1` an oracle can
keep at most one of a multi-target query's several gold shards, so the spread ceiling drops below 1
and the spread term becomes measurable. `route_topk = 3` recovers run 1 exactly (a built-in
consistency check; see below). `route_topk` here is a **proxy for a tighter per-query read budget**
(fewer shards an agent can afford to open).

## Integrity protocol (blind / frozen / unchanged harness)

- **No new gold; nothing re-authored.** Reuses `kb_bench/gold/codebase_multitarget_queries.json`
  (24 multi-target, frozen at commit `20596b5`) and `kb_bench/gold/codebase_queries.json`
  (28 single-target control) **verbatim**. No query was authored, edited, or re-authored.
- **Frozen partitions, reused unchanged.** Semantic + lexical keys read
  `data/content-shards-{semantic,lexical}.json` (`file_to_shard`, K = 46) **verbatim** — never
  reclustered. Directory key via `codebase_bench.shard_key(containers={"packages"})`.
- **Router parity gate (run before any spread number).** The semantic **centroid** router
  (centroids = L2-normalised means of each frozen shard's file embeddings) and the lexical
  BM25-over-shard router each reproduce their **frozen routes** on the original 28 single-target
  queries **exactly (28/28)** — asserted in code (`_assert_router_parity`); any drift is a hard
  `SystemExit`. This proves faithful reuse with no reclustering.
- **Unchanged core.** All scoring is `bench.py`'s untouched BM25 + `recall_at_k` (k = 10,
  budget = `DEFAULT_READ_BUDGET` = 20 480 B). `beta` (recall_full) is asserted **identical across
  every (key, topk) cell** (sharding- and `route_topk`-independent). `bench.py --self-test` and
  `content_bench.py --self-test` both **PASS**; the existing `predictor.py --joint` output is
  **byte-identical** (its report body still hashes to `ad1cee64c307033b…`).
- **`route_topk` is a swept independent variable, not a tuned knob.** The grid `{1,2,3}` is
  pre-declared and hard-coded; no criterion or threshold was changed after seeing any number.

## Pre-registration (verbatim — fixed before any scoring)

**Swept independent variable:** `route_topk ∈ {1, 2, 3}` (pre-declared grid). Three frozen shard
keys × three `route_topk` = **9 multi-target cells**.

**Predictors (parameter-free; nothing fit or tuned), per query `q` at `(key, topk)`:**

```
beta(q)            = recall_full(q)                          # full-corpus BM25 R@k; route_topk-INDEPENDENT
routed_shards      = router.rank(q)[:topk]
recall_routed(q)   = BM25 confined to routed_shards, R@k     # MEASURED
rho(q)             = |relevant whose shard ∈ routed_shards| / |R|
r_hat(q)           = beta(q) * rho(q)                        # PREDICTED routed recall
spread_ceiling(q)  = greedy-oracle coverage: the topk gold-shards holding the MOST of q's
                     relevant files; coverage = (relevant in those topk shards)/|R|
                     [a-priori, retrieval-free: gold shard distribution + topk ONLY]
oracle_shards      = those greedy-oracle topk gold-shards (ties broken by shard label)
meas_oracle(q)     = BM25 confined to oracle_shards, R@k     # MEASURED, routing-loss-free
```

Aggregated per `(key, topk)` cell over the 24 multi-target gold:

```
predicted_routed_recall = mean r_hat ;  measured_routed_recall = mean recall_routed
predicted_tax  = (mean beta − mean(beta*rho)) * 100 ;  measured_tax = (mean beta − measured_routed_recall) * 100
mean spread_ceiling ;  predicted_oracle_recall = mean(beta*spread_ceiling) ;  measured_oracle_recall = mean meas_oracle
residual = measured_routed_recall − predicted_routed_recall            # DESCRIPTIVE ONLY (not a criterion in run 2)
routing_efficiency = mean(rho) / mean(spread_ceiling)
```

**Pre-registered decision rule (mechanical) — over the 9 multi-target cells. GO ("joint ordinal
predictivity earned") iff ALL THREE:**

- **(1) spread-binding gate** — `mean spread_ceiling at topk=1 on the multi-target gold (pooled
  over keys) < 0.8` **AND** `mean spread_ceiling at every topk on the single-target control
  == 1.000` (within `1e-9`). [Proves spread now binds on multi-target and is a no-op on
  single-target, i.e. the effect is *spread*, not an artifact.]
- **(2)** `Spearman(predicted_tax, measured_tax) ≥ 0.9` over the 9 cells.
- **(3)** `Spearman(predicted_oracle_recall = beta*spread_ceiling, measured_oracle_recall) ≥ 0.9`
  over the 9 cells.

Otherwise **REFUTE → negative result.** Spearman uses average ranks for ties (stdlib). The
calibration **residual is reported descriptively** and is **not** a pass/fail criterion in run 2.

## Results — 9-cell multi-target table

24 multi-target queries, k = 10, budget = 20 480 B, K = 46 shards per key. `beta` (mean
recall_full) is sharding- and `route_topk`-independent and identical across every cell
(integrity-asserted). `C` = mean relevance concentration; `ceil` = mean `spread_ceiling`;
`predOR/measOR` = predicted (`beta*spread_ceiling`) / measured oracle recall; `predRR/measRR` =
predicted (`beta*rho`) / measured routed recall; `resid` = `measRR − predRR` (descriptive);
`predTax/measTax` in points; `rEff` = `E[rho]/E[spread_ceiling]`.

| key | topk | C | beta | ceil | predOR | measOR | predRR | measRR | resid | predTax | measTax | rEff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| directory | 1 | 0.811 | 0.351 | 0.535 | 0.196 | 0.330 | 0.034 | 0.045 | **+0.011** | 31.7 | 30.6 | 0.169 |
| directory | 2 | 0.811 | 0.351 | 0.958 | 0.346 | 0.552 | 0.043 | 0.073 | **+0.030** | 30.7 | 27.8 | 0.138 |
| directory | 3 | 0.811 | 0.351 | 1.000 | 0.351 | 0.524 | 0.083 | 0.128 | **+0.046** | 26.8 | 22.2 | 0.236 |
| semantic | 1 | 0.847 | 0.351 | 0.622 | 0.222 | 0.490 | 0.115 | 0.184 | **+0.069** | 23.5 | 16.7 | 0.408 |
| semantic | 2 | 0.847 | 0.351 | 0.917 | 0.314 | 0.625 | 0.168 | 0.257 | **+0.089** | 18.3 | 9.4 | 0.504 |
| semantic | 3 | 0.847 | 0.351 | 1.000 | 0.351 | 0.653 | 0.192 | 0.299 | **+0.107** | 15.9 | 5.2 | 0.524 |
| lexical | 1 | 0.834 | 0.351 | 0.604 | 0.200 | 0.479 | 0.034 | 0.090 | **+0.057** | 31.7 | 26.0 | 0.149 |
| lexical | 2 | 0.834 | 0.351 | 0.920 | 0.311 | 0.580 | 0.064 | 0.104 | **+0.041** | 28.7 | 24.7 | 0.166 |
| lexical | 3 | 0.834 | 0.351 | 1.000 | 0.351 | 0.625 | 0.088 | 0.153 | **+0.065** | 26.3 | 19.8 | 0.257 |

Notes:
- **Spread now binds.** `spread_ceiling` falls from 1.000 (topk=3) to ~0.54–0.62 (topk=1): at a
  routing budget of one shard, an oracle must drop relevant files for queries whose gold fans out
  over 2–6 shards. The run-1 confound is gone for topk ∈ {1,2}.
- **The `topk = 3` row reproduces run 1 *exactly*** for all three keys (directory predRR=0.083 /
  measRR=0.128 / predTax=26.8 / measTax=22.2; semantic 0.192 / 0.299 / 15.9 / 5.2; lexical 0.088 /
  0.153 / 26.3 / 19.8). Run 2 is a strict superset of run 1; the shared cell is byte-identical.
- **All residuals are positive** (`beta*rho` is a deliberate lower bound), as in run 1.

## Single-target control — mean `spread_ceiling` per (key × topk)

28 single-target queries (`|R| = 1`). Because a one-file relevant set is always concentrated in a
single shard, the greedy oracle covers it at every `route_topk` — so `spread_ceiling ≡ 1.000`. This
is the control that proves the multi-target effect above is **spread**, not an artifact of the
metric.

| key | topk=1 | topk=2 | topk=3 |
|---|---:|---:|---:|
| directory | 1.000 | 1.000 | 1.000 |
| semantic | 1.000 | 1.000 | 1.000 |
| lexical | 1.000 | 1.000 | 1.000 |

(max `|spread_ceiling − 1.0|` over all control cells = `0.0e+00`.)

## Pre-registered decision rule — applied (mechanical)

```
(1) SPREAD-BINDING gate:
      mean spread_ceiling at topk=1 (multi-target, pooled over keys) = 0.5868  < 0.8   -> True
        per-key topk=1: directory=0.535, semantic=0.622, lexical=0.604
      single-target control spread_ceiling == 1.000 at every topk (max |dev| = 0.0e+00 <= 1e-9) -> True
      => criterion (1) = True
(2) Spearman(predicted_tax, measured_tax) over 9 cells       = 0.9500  >= 0.9   -> True
(3) Spearman(beta*spread_ceiling, measured_oracle_recall)    = 0.7575  >= 0.9   -> False
    over 9 cells
```

| criterion | result |
|---|:--:|
| (1) spread-binding gate (topk=1 multi < 0.8 AND control ≡ 1.000) | **True** |
| (2) Spearman(predicted_tax, measured_tax) ≥ 0.9 | **True** |
| (3) Spearman(beta·spread_ceiling, measured_oracle_recall) ≥ 0.9 | **False** |

### MECHANICAL OUTCOME: **REFUTE (negative result)**

GO requires all three; criterion **(3) fails** (Spearman 0.7575 < 0.9), so the rule returns REFUTE.
The reading the rule yields: with the spread term now genuinely binding (gate (1) passes, the run-1
confound closed), the **routing-tax** ordering is predicted well across the 9 cells (Spearman 0.95,
criterion (2)), but the **retrieval-free spread predictor** `beta*spread_ceiling` does **not**
ordinally track measured oracle recall tightly enough across the 9 cells (Spearman 0.76). The
ceiling is a-priori and routing-loss-free by construction, so where it diverges, the divergence is
BM25 rank behaviour inside the oracle gold-shards — not routing.

> This is the mechanical output of the pre-registered rule. It is **not** a final research verdict;
> see "Handover" below.

## Honest threats / scope

- **Small n = 9 cells.** The two Spearman statistics are each over only 9 points (3 keys × 3
  `route_topk`), and the cells are **not independent** (they share gold, partitions, and `beta`;
  consecutive `route_topk` are nested). A single rank swap moves Spearman materially —
  criterion (2)'s 0.95 and criterion (3)'s 0.76 are both fragile to that.
- **Ties.** `route_topk` boundary ties in gold-shard counts are broken by shard label
  (deterministic) for `oracle_shards`; the `spread_ceiling` *coverage* itself is tie-break
  independent (it sums counts), but `measured_oracle_recall` can depend on which tied shard is
  chosen. Spearman uses average-rank tie handling.
- **Single repo / single author.** 24 multi-target queries over one commit of facebook/react,
  authored by one person. No claim of cross-repo or cross-author generality.
- **`route_topk` is a proxy.** Shrinking the routing budget stands in for a tighter per-query read
  budget; it forces spread to bind without re-authoring gold, but it is not the same lever as a
  literal byte budget. The mapping from "shards an agent opens" to "bytes read" is held implicit.
- **Lower-bound predictor, by design.** `beta*rho` confines BM25 to routed shards (removes
  competitors, never demotes an in-shard relevant doc), so the positive residual is expected; in
  run 2 the residual is **descriptive only** and not part of the rule.
- **Determinism / blindness.** Re-runs are byte-identical (`REPORT-DIGEST` sha256
  `a78134908333a3d3…`); gold was frozen in git (`20596b5`) before any scoring code existed; no
  query was edited after any score was seen; the router parity gate (28/28) proves no reclustering.

## Handover

Per protocol, this memo reports the **numbers** and the **mechanical outcome** of the pre-registered
rule (**REFUTE**, on criterion (3)). It deliberately does **not** pronounce an authoritative
research verdict. What is now established mechanically: the run-1 `spread_ceiling ≡ 1` confound is
**closed** (gate (1) passes — spread binds on multi-target, is a no-op on the single-target
control), the **routing-tax ordering** is predicted across the `route_topk` grid (criterion (2),
Spearman 0.95), but the **retrieval-free spread predictor** `beta*spread_ceiling` is **not** a
sufficient ordinal predictor of measured oracle recall at this n (criterion (3), Spearman 0.76).
Handed back for operator (persona) review of whether to record the negative result as-is, widen the
cell count (more keys / a finer `route_topk` grid / a second repo), or refine the spread predictor —
without re-tuning anything against these scores.

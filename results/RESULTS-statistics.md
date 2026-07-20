# RESULTS — statistical rigor: bootstrap CIs + paired significance (roadmap #3)

> Generated 2026-06-19 from `kb_bench/stats.py`. A **pure-stdlib** (no numpy/scipy) statistics
> layer that attaches the standard uncertainty machinery — percentile bootstrap CIs, Wilson score
> intervals, exact McNemar, Wilcoxon signed-rank, and Spearman bootstrap-CI + permutation-p — to the
> paper's marquee claims (§5.10 agent-trace, §5.9 ordinal predictor, §5.6 codebase read-reduction),
> computed from the **FROZEN** per-query / per-cell artifacts. **No model is run and no existing
> module is modified.** Deterministic: every resampling/permutation routine takes an explicit seed
> and a fresh `random.Random(seed)`; re-runs are byte-identical and the program prints a
> `REPORT-DIGEST` over every reported number — here **`98602df922bf8c87…`**.
>
> This memo reports **numbers only — CIs and p-values with their n. It draws NO verdict** and makes
> no claim about which design "wins." The operator + author fold these CIs/p into the §5.9/§5.10
> tables and the §8 threats-to-validity discussion. **STOP for operator review.**
>
> **Reproduce:**
> ```bash
> python3 kb_bench/stats.py --self-test                          # known-answer checks; PASS, torch-free
> python3 kb_bench/stats.py --csv kb_bench/data/statistics.csv   # full report -> REPORT-DIGEST 98602df9…
> python3 kb_bench/stats.py                                      # same, without writing the CSV
> # Integrity / regression (all unchanged, byte-identical):
> python3 kb_bench/bench.py --self-test                          # PASS
> python3 kb_bench/content_bench.py --self-test                  # PASS
> python3 kb_bench/agent_bench.py --self-test                    # PASS
> python3 kb_bench/qpp.py --self-test                            # PASS
> python3 kb_bench/resource_selection.py --self-test             # PASS
> ```

## Pre-declared methods (FIXED before any number was read; verbatim from the plan)

These choices were declared **before** any statistic was computed; no method was swapped or tuned
against the resulting numbers.

* **10 000-resample percentile bootstrap** (`N_BOOT = 10000`), fixed `random.Random(seed=0)`. CIs
  are the [α/2, 1−α/2] empirical percentiles of the bootstrap statistic (linear interpolation
  between order statistics). The **percentile** method is reported (not BCa) — the simplest
  defensible interval; no second-order terms.
* **Wilson score interval** for binomial proportions (well-behaved at k=0 and k=n, unlike Wald).
* **Exact (binomial) McNemar** for paired binary outcomes: the b+c discordant pairs split 50/50
  under H₀, so the smaller arm ~ Binomial(b+c, 0.5) and the two-sided p is twice the lower tail
  (clipped to 1). No chi-square approximation.
* **Wilcoxon signed-rank** — **normal approximation**, continuity-corrected `(|W⁺−μ| − 0.5)/σ` with
  the standard tie correction subtracted from the variance and zero differences dropped. This is
  the textbook large-sample test; for small n (≲ 10–20 nonzero diffs) it is **approximate** — use
  the exact signed-rank distribution if an exact small-n p is required. (Self-test validates the
  approximation against exact enumeration to within 0.03 on three cases.)
* **Spearman** rank correlation (average-rank ties; identical formula to `predictor.py`/`qpp.py`) +
  **bootstrap 95% CI** (resampling paired points) + **10 000-shuffle permutation p** (shuffle one
  side, two-sided on |ρ|, reported as the `(count+1)/(n_perm+1)` estimator so p is never 0).
* **Two-sided** tests throughout; significance level **α = 0.05** (95% CIs).

---

## Target 1 — Agent-trace §5.10 (marquee): Wilson CIs + exact McNemar

Per-query binary success = the agent ANSWERed the gold file within the read budget. Read from the
FROZEN traces `results/agent-trace-llm-v3-traces.jsonl` (react, 28 q) and
`results/agent-trace-llm-v4-django-traces.jsonl` (django, 24 q). Primary budget **R=10**; **R=5**
reported as a secondary note.

### 1a. Wilson 95% CIs on each success rate (R=10)

| corpus / condition | k / n | rate | Wilson 95% CI |
|---|---|---|---|
| react / monolithic | 1 / 28 | 0.0357 | [0.0063, 0.1771] |
| react / sharded:directory | 22 / 28 | 0.7857 | [0.6046, 0.8979] |
| react / sharded:semantic | 2 / 28 | 0.0714 | [0.0198, 0.2265] |
| react / overall (3 cond.) | 25 / 84 | 0.2976 | [0.2104, 0.4025] |
| django / monolithic | 22 / 24 | 0.9167 | [0.7415, 0.9768] |
| django / sharded:directory | 23 / 24 | 0.9583 | [0.7976, 0.9926] |
| django / sharded:semantic | 4 / 24 | 0.1667 | [0.0668, 0.3585] |
| django / overall (3 cond.) | 49 / 72 | 0.6806 | [0.5661, 0.7767] |
| pooled / monolithic | 23 / 52 | 0.4423 | [0.3160, 0.5766] |
| pooled / sharded:directory | 45 / 52 | 0.8654 | [0.7473, 0.9332] |
| pooled / sharded:semantic | 6 / 52 | 0.1154 | [0.0540, 0.2297] |
| **agent overall (both corpora × 3 cond.)** | 74 / 156 | 0.4744 | [0.3976, 0.5524] |

### 1b. Wilson 95% CIs at R=5 (secondary note)

| corpus / condition | k / n | rate | Wilson 95% CI |
|---|---|---|---|
| react / monolithic | 1 / 28 | 0.0357 | [0.0063, 0.1771] |
| react / sharded:directory | 20 / 28 | 0.7143 | [0.5294, 0.8475] |
| react / sharded:semantic | 3 / 28 | 0.1071 | [0.0371, 0.2720] |
| django / monolithic | 6 / 24 | 0.2500 | [0.1200, 0.4490] |
| django / sharded:directory | 23 / 24 | 0.9583 | [0.7976, 0.9926] |
| django / sharded:semantic | 4 / 24 | 0.1667 | [0.0668, 0.3585] |

### 1c. Exact McNemar p — paired on the SAME queries (R=10)

`b` / `c` are the discordant counts (first-listed condition wins / second wins). The complementary
paired-bootstrap success-rate difference (and its bootstrap p) is shown where applicable.

| contrast | n pairs | b / c | McNemar exact p | success-rate diff [95% CI], boot p |
|---|---|---|---|---|
| react: directory vs monolithic | 28 | 21 / 0 | **9.537e-07** | +0.7500 [0.5714, 0.8929], p≈0 |
| django: directory vs monolithic | 24 | 2 / 1 | **1.0** | +0.0417 [−0.0833, 0.1667], p=0.787 |
| pooled: directory vs monolithic | 52 (24 discordant) | 23 / 1 | **2.98e-06** | — |
| react: agent-dir vs BM25-router-dir | 28 | 20 / 0 | **1.907e-06** | agent 22/28 vs bm25 2/28 |
| django: agent-dir vs BM25-router-dir | 24 | 16 / 1 | **2.747e-04** | agent 23/24 vs bm25 8/24 |
| pooled: agent-dir vs BM25-router-dir | 52 (37 discordant) | 36 / 1 | **5.53e-10** | — |

The BM25-router per-query success is the **deterministic** baseline recomputed from the unchanged
`agent_bench.py` (descriptive manifest, `route_topk=3`); the react run reproduces the FROZEN
baseline harness digest `d935e1ab3a311ac6…` from `RESULTS-agent-trace-llm-v3-internal-endpoint.md`, and django
reproduces `kb_bench/data/agent-trace-baseline-descriptive-django.csv` (8/24). It is embedded as a
frozen constant (the `.cache` repos/embeddings it derives from are gitignored and cannot be
committed). Each McNemar contrast is paired on the **same** query ids.

---

## Target 2 — Ordinal predictor §5.9: Spearman + bootstrap CI + permutation p

The per-(shard-key × route_topk) `(predicted_tax, measured_tax)` cells (9 per corpus: directory /
semantic / lexical × route_topk ∈ {1,2,3}), embedded at **full precision** from the FROZEN predictor
outputs. The point Spearman reproduces each published memo **exactly**
(`RESULTS-spread-binding.md`, `RESULTS-second-repo-generalization.md`,
`RESULTS-third-corpus-generalization.md`).

| scope | n cells | Spearman ρ | bootstrap 95% CI | permutation p |
|---|---|---|---|---|
| react | 9 | 0.9500 | [0.6147, 1.0000] | 0.0004 |
| django | 9 | 0.9328 | [0.5826, 1.0000] | 0.0009 |
| kubernetes | 9 | 0.8358 | [0.3270, 0.9941] | 0.0085 |
| pooled-18 (react+django) | 18 | 0.9308 | [0.7563, 0.9911] | ≤1e-4 (perm floor) |
| pooled-27 (react+django+k8s) | 27 | 0.9616 | [0.8902, 0.9847] | ≤1e-4 (perm floor) |

> **⚠ NON-INDEPENDENCE CAVEAT (honest flag).** The 9 cells per corpus are the **same queries**
> scored at `route_topk ∈ {1,2,3}` (nested), so the cells are **NOT i.i.d.** The bootstrap CI and
> permutation p treat the cells as exchangeable, which **over-states independence**: they are
> **DIRECTIONAL** evidence of a monotone predicted→measured relationship, **not** a clean i.i.d.
> interval. The pooled-18/-27 rows additionally pool across corpora of different size/recall, so the
> same caveat applies a fortiori. The point ρ vs the pre-registered 0.9 bar remains the gating
> statistic; these intervals are descriptive context for §8.

---

## Target 3 — Codebase read-reduction / recall §5.6 (react): bootstrap CIs

From the FROZEN per-query CSV `kb_bench/data/codebase-read-cost.csv` (28 queries). The read-reduction
% is a **ratio-of-means** `(1 − mean(reads_method)/mean(reads_monolithic))·100`, bootstrapped by
resampling the per-query tuples; recall is the per-query mean, resampled likewise.

| metric | n | point | bootstrap 95% CI |
|---|---|---|---|
| oracle read-reduction % | 28 | 89.7436 | [87.6492, 91.7443] |
| BM25-routed read-reduction % | 28 | 45.2381 | [33.8253, 56.9739] |
| Recall@10 (full corpus) | 28 | 0.3929 | [0.2143, 0.5714] |
| Recall@10 (BM25-routed) | 28 | 0.1071 | [0.0000, 0.2500] |
| reads saved / query (mono − oracle) | 28 | 52.50 | [52.3214, 52.6786], boot p≈0 |

---

## Target 4 — Small-n items: DIRECTIONAL only (deliberately NOT over-tested)

These are reported with their n and an "underpowered" note; **no CI or significance test is
emphasized** — they are directional context only.

* **Within-wiki concentration vs read-reduction.** Pearson r = **0.9877** over **n = 5** query-class
  points (`RESULTS-routing-precondition.md`, Exp 2). **n=5 → UNDERPOWERED; directional only.**
* **Oracle-confined purity→demotion rates** `D_key` (single-digit event counts; **UNDERPOWERED;
  directional**):

  | corpus | key | events / opps | rate |
  |---|---|---|---|
  | react | directory | 7 / 39 | 0.1795 |
  | react | semantic | 5 / 32 | 0.1562 |
  | react | lexical | 4 / 38 | 0.1053 |
  | django | directory | 5 / 56 | 0.0893 |
  | django | semantic | 6 / 50 | 0.1200 |
  | django | lexical | 3 / 59 | 0.0508 |
  | kubernetes | directory | 6 / 49 | 0.1224 |
  | kubernetes | semantic | 5 / 55 | 0.0909 |
  | kubernetes | lexical | 3 / 55 | 0.0545 |

---

## Target 5 — Vault §5.1/§5.3 (private): operator recipe (NOT recomputed here)

The vault is **not in this repo**, so these numbers **cannot** be recomputed here. `stats.py` ships a
documented `--stats-from-csv` entry point so the **operator** runs the *same* bootstrap/Wilcoxon
machinery on the vault's per-query recall outputs (reformulated-BM25 vs dense vs HyDE, **n = 21**).

```bash
python3 kb_bench/stats.py --stats-from-csv <per-query.csv> \
    --id-col qid --value-cols reformulated_bm25,dense,hyde
```

where `<per-query.csv>` has **one row per query** and **one numeric column per method** (per-query
recall@k). The entry point reports, deterministically (same 10k bootstrap, α=0.05, seed=0):

* for **each method** — a bootstrap 95% CI on the mean recall;
* for **each method pair** — a paired-bootstrap mean-difference CI + bootstrap p **and** a Wilcoxon
  signed-rank p on the per-query differences (add `--binary` for an exact McNemar treating
  recall ≥ 0.5 as success).

It prints numbers + a `REPORT-DIGEST` and draws **no verdict**. (Numbers are **not** reported here —
only the recipe — because the input is private.)

---

## Self-test, determinism, and unchanged-modules confirmation

* `python3 kb_bench/stats.py --self-test` → **PASS**. Known-answer checks: `wilson_ci(8,10)` =
  (0.49016247, 0.94331785); McNemar (4,0)=0.125, (8,2)=0.109375, (9,3) matches the binomial tail;
  Spearman ±1 / tie=0.94868… / zero-var=nan; probit(0.975)=1.959963985; bootstrap & paired-bootstrap
  & Spearman boot/perm reproducible across identical-seed calls; Wilcoxon normal-approx within 0.03
  of exact enumeration (3 cases) and drops zeros (W⁺=15, n=5); the frozen predictor cells reproduce
  the memo Spearmans exactly (react .95 / django .9328 / k8s .8358 / pooled-27 .9616); digest stable;
  and **no numpy/scipy/torch imported** on the stdlib path.
* **Determinism:** `REPORT-DIGEST sha256=98602df922bf8c87a5bb63b26cc7d9b50bae50831cb75a1e41fcb7dadf1420c5`
  — byte-identical across repeated runs.
* **No existing module modified.** `git diff` on tracked files is empty; only three NEW files are
  added (`kb_bench/stats.py`, `kb_bench/data/statistics.csv`, this memo). The existing self-tests
  still **PASS**: `bench`, `content_bench`, `agent_bench`, `qpp`, `resource_selection`. (`predictor.py`
  and `codebase_bench.py` have no `--self-test` flag — unchanged; their results are reproduced by
  `stats.py`'s frozen constants and the self-test's exact-Spearman check.)

## Deviations

* **stats.py is pure-stdlib** (imports only argparse, csv, hashlib, json, math, random, sys,
  pathlib). The full-precision predictor cells and the deterministic BM25-router per-query success
  are embedded as **frozen constants** because their sources (the gitignored `.cache` repos /
  embeddings) cannot be committed; each constant cites the memo it reproduces and, for the
  BM25-router, the byte-identical harness digest. No other deviations.
* **Wilcoxon uses the normal approximation** (declared above), not the exact signed-rank
  distribution; it is the textbook large-sample test and is flagged as approximate for small n.
* **Pooled-18 Spearman = 0.9308** matches `RESULTS-second-repo-generalization.md` (line 119) exactly.

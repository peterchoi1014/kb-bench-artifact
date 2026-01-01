# RESULTS — cross-model robustness of the whether-to-shard rule (second agent: gpt-5)

**Harness:** `kb_bench/agent_llm_parallel.py --backend reasoning` — gpt-5 reasoning backend
(`max_completion_tokens`, no `temperature`; served `gpt-5-2025-08-07` via the internal endpoint), reusing the FROZEN
v2 manifest prompt, gold, budgets, and scorer UNCHANGED. A pure backend swap on the k17 harness.
**Data:** `kb_bench/data/regime-predictor-k17-gpt5.csv` (59 frozen cells, 17 corpora) +
`results/agent-trace-regime-gpt-5_2025-08-07-*-summary.json` (per-corpus, incl. `django-3x`).
Baseline for comparison: `kb_bench/data/regime-predictor-k17.csv` (gpt-4.1).

## Question
The whether-to-shard rule (`SHARD iff flat_reads>5 AND K<200`) is validated against the measured
help/hurt outcome under one agent (gpt-4.1, temperature 0). Fair reviewer objection: *is the decision
agent-specific?* We re-run the identical harness under a second, frontier reasoning agent (gpt-5)
across all 17 corpora, with per-corpus query sets matched to the gpt-4.1 baseline via `--limit`.

## Result
**The rule's corpus-level decision holds on 16/17 corpora** (cell-level 53/59 = 0.898; gpt-4.1 on the
same 59 cells is 55/59 = 0.932). Every corpus with a clear signal agrees: the strong-shard
repositories (react, kubernetes, juju, thredds) and every no-shard corpus.

**Sole exception: django.** Its gpt-4.1 directory advantage was fragile — carried entirely by R=5
(+0.71) and ≈0 at R∈{10,20,40} (the three cells already listed as gpt-4.1 misses). Under gpt-5 the
monolithic manifest is read near-perfectly (R=10 monolithic success 1.00 vs gpt-4.1's 0.917), so those
three cells fall from ≈0 to ≈-0.33 and the corpus mean tips below the +0.10 help threshold (mean adv
+0.187 → -0.208). **Confirmed by 3× repeated runs** (`django-3x` summary: R10/20/40 adv
-0.333/-0.333/-0.319, directory success stable ≈0.64 across reps) — a real model effect, not a
reps=1 artifact.

**Bidirectional, marginal cell flips (4/59):** cdk-java R5/R10 (→ +0.10, exactly at threshold),
sympy R40 (+0.24 → +0.02), and flink R5 — where gpt-5 REPAIRS a gpt-4.1 miss (+0.06 → +0.20, now
matching the rule). None changes a corpus-level decision except django.

## Why it matters
The whether-to-shard *decision* transfers across a gpt-4.1 → gpt-5 capability jump on 16/17 corpora,
turning the single-model validation into a cross-model one. The rule's *structural* prediction
(where sharding CAN help) is unchanged; what shifts is the *realized* advantage on a single boundary
corpus (django), in the expected direction — a stronger agent needs less scaffolding to navigate a
mid-sized repository. Reported as a consistency check of the decision across agents, not a claim that
realized advantages are model-invariant.

## Reproduce
Per corpus (containers/skip/budgets as in the k17 matrix; `--limit` = the corpus's gpt-4.1 `n`):

    ~/.venvs/kb-bench/bin/python kb_bench/agent_llm_parallel.py --backend reasoning \
      --repo <repo> --gold <gold> --containers <containers> [--skip-dirs <extra>] \
      --modes monolithic,sharded:directory --budgets <5,10,20,40 | 10> --reps 1 --workers 8 \
      --limit <k17_n> \
      --summary results/agent-trace-regime-gpt-5_2025-08-07-<corpus>-summary.json

django is additionally run at `--reps 3` (`django-3x` summary). Decision-match: for each
(corpus,budget) cell, adv = dir − mono, label = [adv ≥ 0.10], rule = [flat_reads > 5 AND K < 200];
LOCO = mean(rule == label) over the 59 cells (identical to how `regime_predictor_locbench.py` scores
gpt-4.1). Corpus-level help = [mean-over-budgets adv ≥ 0.10]. The five CSN corpora with gpt-4.1
`n = 50` (cdk/flink/goeth/moby/influx) are `--limit 50`; all others match naturally.

## Integrity
Identical frozen prompt/gold/scorer; only the model backend changes. gpt-5 is non-deterministic
(temperature not sent), so the single corpus-level flip (django) is verified at 3× pooling. Per-corpus
summaries and the aggregate CSV are frozen to disk. The numbers in `paper/edbt` §Whether-to-Shard
("Cross-model robustness (second agent)") trace to this memo and its frozen data.

STOP for operator review.

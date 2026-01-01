# RESULTS — stronger dense retriever (is the head-to-head win a straw man?)

**Status:** frozen artifacts + mechanical memo only. No final scientific verdict is drawn here.

## Pre-registration (frozen before any bge-large number was read)

**Goal.** Reviewer #7: the dense-RAG head-to-head (`RESULTS-dense-rag-headtohead.md`) uses a
single 33M `bge-small-en-v1.5` retriever. Does "sharded navigation beats dense-RAG" survive a
**10×-larger** retriever? We re-run the identical recall@B measurement with
`BAAI/bge-large-en-v1.5` (335M) over the SAME blind gold and SAME budgets, under two
representations:
- **summary-only** — identical to the bge-small pipeline (isolates *encoder strength*).
- **path+summary** — also give dense the path words the agent reads (fairest to dense).

Dense-RAG success is capped by the retriever's recall@B (the agent cannot answer a file the
retriever never surfaced; established in the head-to-head), so recall@B is the dense ceiling.

**Hypothesis (fixed threshold).** **H-DS1:** the sharded agent's frozen success@B exceeds
bge-large's recall@B in ≥ 7/8 (corpus × B) cells, and in ALL tight-budget cells (B ≤ 5).

**Frozen / unchanged inputs.** UNCHANGED `bench.DenseRetriever`,
`dense_rag_agent.{load_queries, dense_docs}`; blind gold `codebase_queries{,_django}.json`;
budgets {2,3,5,10}; repos re-cloned at the pinned commits (react
`ad78e251…`, django `879e5d58…` tag 4.2) — corpus rebuild reproduces the frozen file counts
(react 6582 indexed / K=46; django 2877 / K=24). Comparators are frozen: sharded agent
success@B and bge-small recall@B from `RESULTS-dense-rag-headtohead.md`. New module
`kb_bench/dense_strong.py` imports only unchanged core; rankings frozen to
`results/dense-strong-{corpus}-rankings.json`.

---

## Results (mechanical)

recall@B (dense ceiling); **sharded** = frozen sharded-agent success@B (gpt-4.1, ~2 reads).

| corpus | B | sharded succ | bge-small R@B | bge-large R@B (summary) | bge-large R@B (path+summary) | sharded wins |
|---|---:|---:|---:|---:|---:|:--:|
| react  | 2  | 0.643 | 0.143 | 0.214 | 0.571 | **YES** |
| react  | 3  | 0.607 | 0.286 | 0.321 | 0.571 | **YES** |
| react  | 5  | 0.714 | 0.357 | 0.393 | 0.643 | **YES** |
| react  | 10 | 0.786 | 0.429 | 0.536 | 0.821 | no |
| django | 2  | 0.875 | 0.375 | 0.417 | 0.750 | **YES** |
| django | 3  | 0.917 | 0.417 | 0.458 | 0.833 | **YES** |
| django | 5  | 0.958 | 0.458 | 0.542 | 0.875 | **YES** |
| django | 10 | 0.958 | 0.625 | 0.583 | 0.917 | **YES** |

### Mechanical PASS/FAIL
- **H-DS1 PASS:** sharded > strongest bge-large recall@B in **7/8** cells, and in **all 6**
  tight-budget cells (B ≤ 5).
- **Lone exception:** react B=10, where bge-large **path+summary** recall@10 = 0.821 exceeds
  sharded success@10 = 0.786 — but at **10 reads to the sharded agent's ~2**.

### Three findings (mechanical, honest)
1. **Encoder size is not the mechanism.** With the SAME summary representation, bge-large
   barely moves recall over bge-small (react 0.21–0.54 vs 0.14–0.43; django 0.42–0.58 vs
   0.38–0.63) and loses **all 8** cells to sharded. The summary representation, not the 33M
   encoder, is dense-RAG's bottleneck.
2. **The path signal is what helps dense — the same signal the agent exploits.** Giving dense
   the path words (path+summary) lifts recall sharply (react 0.57–0.82; django 0.75–0.92),
   confirming §4's claim that navigable *names* carry the routing signal.
3. **Even so, sharded dominates at tight/matched budgets.** Sharded wins all B ≤ 5 cells and
   reaches the gold in ~2 reads; a strong retriever with the path signal only reaches parity
   at the LOOSEST budget on ONE corpus (react B=10), spending 5× the reads.

**REPORT-DIGEST (recall cells) sha256=** see `results/dense-strong-{react,django}-rankings.json`.

## Paired significance vs.\ bge-large(path+summary) (reviewer follow-up)

Paired exact McNemar of sharded-agent success vs.\ bge-large(path+summary) recall@$B$
($b$ = sharded wins, $c$ = dense wins; via unchanged `stats.mcnemar_exact`):

| corpus | B | n | sharded | dense(p+s) | b | c | McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|
| react | 2 | 28 | 0.643 | 0.571 | 6 | 4 | 0.754 |
| react | 3 | 28 | 0.607 | 0.571 | 6 | 5 | 1.000 |
| react | 5 | 28 | 0.714 | 0.643 | 6 | 4 | 0.754 |
| react | 10 | 28 | 0.786 | 0.821 | 3 | 4 | 1.000 |
| django | 2 | 24 | 0.875 | 0.750 | 5 | 2 | 0.453 |
| django | 3 | 24 | 0.917 | 0.833 | 4 | 2 | 0.688 |
| django | 5 | 24 | 0.958 | 0.875 | 3 | 1 | 0.625 |
| django | 10 | 24 | 0.958 | 0.917 | 2 | 1 | 1.000 |

**Honest reading.** Against the WEAK bge-small the sharded win is significant
(`RESULTS-dense-rag-headtohead.md`: p=0.002/0.021 at B=10). Against the STRONG,
path-aware bge-large the per-cell recall differences are **not** significant at any budget
(all p $\ge$ 0.45; $n=24\text{--}28$). The point estimates still favor sharded in 7/8 cells,
but the \emph{durable, structural} advantage over a strong retriever is \emph{read-efficiency}
(the agent answers in $\sim$2 reads vs.\ the retriever's $B$), not a statistically separable
recall gap.

## Reproduce
```bash
# clone repos at the pinned commits into .cache/repos/{react,django} (see gold commit fields)
~/.venvs/finetune/bin/python kb_bench/dense_strong.py --corpus django
~/.venvs/finetune/bin/python kb_bench/dense_strong.py --corpus react
~/.venvs/finetune/bin/python kb_bench/dense_strong.py --report
~/.venvs/finetune/bin/python kb_bench/dense_strong.py --paired   # McNemar vs bge-large(p+s)
git --no-pager diff --exit-code -- kb_bench/bench.py kb_bench/dense_rag_agent.py  # unchanged core
```

STOP for operator review.

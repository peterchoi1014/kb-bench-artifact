# RESULTS — channel view of routing: Fano's inequality made numeric

**Status:** frozen artifacts + mechanical memo only. No final scientific verdict is drawn here.

## Pre-registration (frozen before any number was read)

**Goal.** Reviewer #6 asked us to *estimate* the query→shard mutual information the paper's
Fano framing invokes, rather than assert it qualitatively. Estimating the K×K joint
`I(Ŝ;S*)` from n=24–28 queries is badly undersampled, so we instead use **Fano's converse**:
a router achieving top-1 shard error `P_e` certifies a **lower bound** on the available
query→shard mutual information,

```
I(Q;S*) >= I(Ŝ;S*) = H(S*) - H(S*|Ŝ) >= H(S*) - [ H_b(P_e) + P_e·log2(K-1) ]
```

needing only the gold-shard prior entropy `H(S*)` and the scalar top-1 error `P_e`.

**Hypotheses (fixed thresholds).**
- **H-MI1:** a capable agent certifies a strictly positive `I(Q;S*)` lower bound on both
  corpora (agent's Fano floor > 0 bits).
- **H-MI2:** the agent's certified bound strictly exceeds a lexical BM25 router's on react
  (agent floor > BM25 floor).
- **H-MI3:** the agent's top-1 shard choice is non-random — permutation p < 0.01 that a
  gold-shard-label shuffle matches the agent's observed route@1.

**Frozen / reproducible inputs.**
- `H(S*)`: gold-shard prior from `kb_bench/gold/codebase_queries.json` (react, n=28) and
  `codebase_queries_django.json` (django single-target, n=24) via the **unchanged**
  `codebase_bench.shard_key` (containers react `{packages}`, django `{django}`).
- Agent top-1 route: `shard_key(answer) == shard_key(gold)` on the directory-sharded
  manifest at read budget R=10, from the **frozen** traces
  `results/agent-trace-llm-v3-traces.jsonl` (react) and
  `results/agent-trace-llm-v4-django-traces.jsonl` (django).
- **Frozen cited constants** (BM25 index + full shard set are not committed):
  directory shard count `K` = 46 react (`RESULTS-codebase-generalization.md`) / 24 django
  (`RESULTS-second-repo-generalization.md`); BM25 top-1 route accuracy react `0.071`
  (`RESULTS-codebase-generalization.md` per-class table).
- `H(S*)` uses the **Miller–Madow** small-sample bias correction; permutation test
  B=20000, seed=0.

**Integrity.** New stdlib module `kb_bench/channel_mi.py` imports only the **unchanged**
`shard_key`; no model, no `.cache/`, no network; deterministic (`--self-test` known-answer;
stable REPORT-DIGEST).

---

## Results (mechanical)

| corpus | n | K | distinct gold shards | H(S*) MM (bits) | agent route@1 | agent P_e | **I(Q;S*) ≥** | perm p | BM25 route@1 | BM25 floor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| react  | 28 | 46 | 15 | 2.54 | 0.893 | 0.107 | **1.46 bits** | 5e-05 | 0.071 | −2.93 (vacuous) |
| django | 24 | 24 | 11 | 3.60 | 0.958 | 0.042 | **3.17 bits** | 5e-05 | — | — |

### Mechanical PASS/FAIL
- **H-MI1 PASS:** agent Fano floor > 0 on both (react 1.46, django 3.17 bits).
- **H-MI2 PASS:** react agent 1.46 > BM25 −2.93 bits. The BM25 floor is *vacuous* (≤0): a
  lexical router at route@1 = 0.071 certifies no query→shard information under Fano, while
  the agent certifies ≥ 1.46 bits of the H(S*) = 2.54-bit channel.
- **H-MI3 PASS:** permutation p = 5e-5 (< 0.01) on both — the agent's top-1 shard choice is
  far from random.

**Reading.** The agent recovers **≥ 57%** of react's gold-shard entropy (1.46 / 2.54) and
**≥ 88%** of django's (3.17 / 3.60) as certified query→shard channel capacity, whereas the
lexical router's certified capacity is nil. This makes the paper's Fano framing quantitative:
"the agent out-routes BM25" is, in channel terms, "the agent extracts ≥ 1.46 bits where BM25
extracts a Fano-certifiable zero." (Fano's converse gives a *lower* bound; the true
`I(Q;S*)` is at least this. The BM25 floor being negative means uninformative, not that its
MI is zero.)

**REPORT-DIGEST sha256=6b8ab8e4ea7e5497169ce07773e2ab90d3ab95d99243636fbbe25f2a1b7aeadb**

## Reproduce

```bash
python3 kb_bench/channel_mi.py --self-test      # known-answer checks PASS
python3 kb_bench/channel_mi.py                  # prints table; writes kb_bench/data/channel-mi.csv
# digest must read 6b8ab8e4ea7e5497169ce07773e2ab90d3ab95d99243636fbbe25f2a1b7aeadb
git --no-pager diff --exit-code -- kb_bench/codebase_bench.py   # unchanged core
```

STOP for operator review.

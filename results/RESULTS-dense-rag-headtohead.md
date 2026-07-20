# T2-C Dense-RAG Head-to-Head (PRE-REGISTERED)

**Status:** frozen artifacts + mechanical memo only. No final scientific verdict is drawn here.

## Pre-registration (frozen 2026-06-23T11:19:22-07:00, before dense-RAG scoring)

Goal: test the missing end-to-end baseline T2-C: whether embedding-free sharded-manifest navigation matches or beats dense-RAG retrieval for a frontier agent under a fixed read budget.

Frozen inputs and conditions:
- Corpora: react (`kb_bench/gold/codebase_queries.json`, n=28) and django (`kb_bench/gold/codebase_queries_django.json`, n=24).
- Frontier agent: `gpt-4.1_2025-04-14` via the internal endpoint, temperature 0, frozen v2 prompt sha256 `41196e7c48f10ff4d855d86c84ad646a25c97c9c44d30632867fa95f717b5a0b`.
- Success bit: unchanged harness criterion — grounded `ANSWER` of the gold path within budget.
- Budgets: B in `{2,3,5,10}` reads.
- Sharded-manifest regime: directory-sharded agent. B=5/10 reuse frozen §5.10 traces; B=2/3 were rerun only because those budgets were absent from the frozen sweep.
- Dense-RAG regime: bge-small dense per-file retriever over the same file-summary representation used by `content_bench.semantic_embeddings`; top-B files are read as the budget, then the same frontier agent emits one grounded `ANSWER`.
- Dense index construction is infrastructure and is not counted as reads; top-B file reads are counted as B reads.

Metrics: success@B with Wilson 95% CI; mean reads consumed; dense retriever recall@B ceiling; paired exact McNemar at B=10.

Hypotheses and fixed thresholds:
- **H-C1:** At a tight budget (B <= 3 reads), sharded-manifest success >= dense-RAG success on at least one corpus.
- **H-C2:** At matched success, sharded reaches the gold in <= the reads dense-RAG needs; reported mechanically from the success-vs-reads frontier.

Integrity constraints: `kb_bench/agent_bench.py`, the frozen prompt, and gold are unchanged; dense-RAG lives in `kb_bench/dense_rag_agent.py`; `kb_bench/stats.py` is reused unchanged for Wilson CIs and McNemar.

## Result (mechanical)

### Confound correction (documented, thresholds unchanged)

An initial uncommitted dense scoring pass displayed only the first 80 lines of each 20KB file read. That did not match the pre-registered dense read exposure, so `kb_bench/dense_rag_agent.py` was corrected to expose the full 20KB-truncated read and dense scoring was rerun with the same prompt, gold, budgets, model, and thresholds. The tables below are the corrected frozen artifacts.

### Success-vs-reads frontier

| regime | corpus | B | success@B (Wilson 95% CI) | mean reads | mean reads on successes |
|---|---|---:|---:|---:|---:|
| dense-RAG | django | 2 | 9/24 0.375 [0.212, 0.573] | 2.00 | 2.00 |
| dense-RAG | django | 3 | 10/24 0.417 [0.245, 0.612] | 3.00 | 3.00 |
| dense-RAG | django | 5 | 11/24 0.458 [0.279, 0.649] | 5.00 | 5.00 |
| dense-RAG | django | 10 | 15/24 0.625 [0.427, 0.788] | 10.00 | 10.00 |
| sharded-manifest | django | 2 | 21/24 0.875 [0.690, 0.957] | 1.96 | 2.00 |
| sharded-manifest | django | 3 | 22/24 0.917 [0.742, 0.977] | 2.04 | 2.00 |
| sharded-manifest | django | 5 | 23/24 0.958 [0.798, 0.993] | 2.17 | 2.13 |
| sharded-manifest | django | 10 | 23/24 0.958 [0.798, 0.993] | 2.25 | 2.13 |
| dense-RAG | react | 2 | 4/28 0.143 [0.057, 0.315] | 2.00 | 2.00 |
| dense-RAG | react | 3 | 8/28 0.286 [0.153, 0.471] | 3.00 | 3.00 |
| dense-RAG | react | 5 | 10/28 0.357 [0.207, 0.542] | 5.00 | 5.00 |
| dense-RAG | react | 10 | 12/28 0.429 [0.265, 0.609] | 10.00 | 10.00 |
| sharded-manifest | react | 2 | 18/28 0.643 [0.458, 0.793] | 2.00 | 2.00 |
| sharded-manifest | react | 3 | 17/28 0.607 [0.424, 0.764] | 2.00 | 2.00 |
| sharded-manifest | react | 5 | 20/28 0.714 [0.529, 0.847] | 2.32 | 2.15 |
| sharded-manifest | react | 10 | 22/28 0.786 [0.605, 0.898] | 2.36 | 2.32 |

### Dense retriever recall@B ceiling

| corpus | B | recall@B ceiling (Wilson 95% CI) |
|---|---:|---:|
| react | 2 | 4/28 0.143 [0.057, 0.315] |
| react | 3 | 8/28 0.286 [0.153, 0.471] |
| react | 5 | 10/28 0.357 [0.207, 0.542] |
| react | 10 | 12/28 0.429 [0.265, 0.609] |
| django | 2 | 9/24 0.375 [0.212, 0.573] |
| django | 3 | 10/24 0.417 [0.245, 0.612] |
| django | 5 | 11/24 0.458 [0.279, 0.649] |
| django | 10 | 15/24 0.625 [0.427, 0.788] |

Dense retriever recall is the ceiling: grounded dense success cannot exceed gold-in-top-B. In the corrected run, dense success equals this ceiling in every cell.

### Paired McNemar, sharded vs dense at B=10

`b` = sharded succeeds / dense fails; `c` = dense succeeds / sharded fails.

| corpus | sharded | dense | b | c | exact McNemar p |
|---|---:|---:|---:|---:|---:|
| react | 22/28 | 12/28 | 10 | 0 | 0.00195312 |
| django | 23/24 | 15/24 | 9 | 1 | 0.02148438 |

### Mechanical PASS/FAIL

- **H-C1:** PASS. Tight-budget cells: react B=2 sharded=0.643 dense=0.143; react B=3 sharded=0.607 dense=0.286; django B=2 sharded=0.875 dense=0.375; django B=3 sharded=0.917 dense=0.417.
- **H-C2:** PASS. For every dense frontier point, a sharded point reaches at least the same success with <= mean reads; in both corpora the sharded B=2 point already dominates the dense B=10 success level.

| corpus | dense B | dense success | dense reads | matched sharded B | sharded success | sharded reads | cell |
|---|---:|---:|---:|---:|---:|---:|---|
| react | 2 | 0.143 | 2.00 | 2 | 0.643 | 2.00 | PASS |
| react | 3 | 0.286 | 3.00 | 2 | 0.643 | 2.00 | PASS |
| react | 5 | 0.357 | 5.00 | 2 | 0.643 | 2.00 | PASS |
| react | 10 | 0.429 | 10.00 | 2 | 0.643 | 2.00 | PASS |
| django | 2 | 0.375 | 2.00 | 2 | 0.875 | 1.96 | PASS |
| django | 3 | 0.417 | 3.00 | 2 | 0.875 | 1.96 | PASS |
| django | 5 | 0.458 | 5.00 | 2 | 0.875 | 1.96 | PASS |
| django | 10 | 0.625 | 10.00 | 2 | 0.875 | 1.96 | PASS |

## Run metadata and frozen artifacts

| artifact/run | served model | api requests | digest / sha256 |
|---|---|---:|---|
| dense-RAG react traces | gpt-4.1-2025-04-14 | 113 | trace digest `c8f13d1cfe76f7a6cc239bff63786b8c2827b4dfd7d21d84f30bb5f890b3698f`; file sha `5e58d68926d4207e…` |
| dense-RAG django traces | gpt-4.1-2025-04-14 | 97 | trace digest `7a48b36bf06eba886f7eeade58a0ce0a4d5d9421432a8d710abeed733cd3724a`; file sha `202d98a6a61f6e92…` |
| sharded tight react B=2/3 | gpt-4.1-2025-04-14 | 169 | trace digest `33a3d4bf49867c564d424ccef9f7e741765487749a4be8aba9abed482ab51fc3` |
| sharded tight django B=2/3 | gpt-4.1-2025-04-14 | 145 | trace digest `10c346b68a2eac021169aec1695b1d95f38956071d1bbfa612c6c6d6ec5e9572` |
| dense rankings react | bge-small | infra | sha `a1e297d90a1ae9db…` |
| dense rankings django | bge-small | infra | sha `350a15a5bded1819…` |

**REPORT-DIGEST sha256=`5d89454a2bec30ecaafb970b328af54c8c1619859979a5084adf3721dcd8ae92`**

## Reproduce commands

```bash
# Integrity checks
python3 kb_bench/agent_bench.py --self-test
python3 kb_bench/stats.py --self-test
git --no-pager diff --exit-code -- kb_bench/agent_bench.py
sha256sum results/agent-trace-llm-v2-prompt.txt

# Dense rankings (bge-small, content_bench representation)
~/.venvs/finetune/bin/python kb_bench/dense_rag_agent.py --corpus react --build-rankings
~/.venvs/finetune/bin/python kb_bench/dense_rag_agent.py --corpus django --build-rankings

# Dense-RAG agent scoring via the internal endpoint
~/.venvs/kb-bench/bin/python kb_bench/dense_rag_agent.py --corpus react --score
~/.venvs/kb-bench/bin/python kb_bench/dense_rag_agent.py --corpus django --score

# Sharded B=2/3 only; B=5/10 are reused from frozen v3/v4 traces
~/.venvs/kb-bench/bin/python kb_bench/agent_llm_v3.py --modes sharded:directory --budgets 2,3 --traces results/agent-trace-sharded-tight-react-traces.jsonl --csv kb_bench/data/agent-trace-sharded-tight-react.csv
~/.venvs/kb-bench/bin/python kb_bench/agent_llm_v4.py --modes sharded:directory --budgets 2,3 --traces results/agent-trace-sharded-tight-django-traces.jsonl --csv kb_bench/data/agent-trace-sharded-tight-django.csv
```

## Threats

- Single dense model (`BAAI/bge-small-en-v1.5`) and one file representation (content-bench summaries only).
- Single frontier agent (`gpt-4.1_2025-04-14`) with temperature 0 best-effort determinism; live reruns can drift even though frozen traces have stable digests.
- n is small (react 28, django 24); Wilson intervals are wide.
- Dense index construction, like manifest construction, is treated as infrastructure and not counted as reads; only top-B file reads are counted.
- Dense prompts expose 20KB-truncated file reads, while sharded navigation exposes manifest entries/summaries; this favors dense on evidence per read, but dense is still bounded by top-B retrieval recall.
- B=2/3 sharded traces were newly run because the frozen §5.10 sweep did not include those budgets; B=5/10 reuse frozen v3/v4 traces.

STOP for review. No paper edits were made.

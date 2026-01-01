# RESULTS — agent-trace on kubernetes (T1-B)

## Pre-registration (frozen before scoring)

- Corpus: `kubernetes/kubernetes` tag `v1.29.0`, commit `3f7a50f38688eb332e2a1b013678c6435d539ae6`; `vendor/` skipped; directory containers `{pkg, staging/src/k8s.io}`; 10,744 indexed files; K=72 directory shards.
- Gold: N=30 single-target queries in `kb_bench/gold/codebase_queries_kubernetes.json`, authored blind from the source tree only and frozen alone in commit `2fa042fffc1a` before any k8s scoring/manifest run.
- Harness: unchanged `kb_bench/agent_bench.py`; frozen v2 prompt sha256 prefix `41196e7c48f10ff4`; manifest style `descriptive`; budget R=10; temperature 0 for the internal endpoint models.
- H1: gpt-4.1 directory-sharded success >= 0.60 AND beats BM25-router on same queries by paired exact McNemar p<0.05. PASS iff both conjuncts hold.
- H2: gpt-4.1 k8s directory-sharded success versus react 0.79 / django 0.96 band. PASS iff >= 0.60.
- H3: report mean reads-to-commit for directory-sharded vs monolithic and relate to §5.9(i) oracle read-reduction 80.4%. Descriptive only; no PASS/FAIL threshold was pre-registered.

## Integrity proof

- `~/.venvs/kb-bench/bin/python kb_bench/agent_bench.py --self-test` -> PASS.
- Baseline digest reproduction with unchanged harness: terse `2273b4c1403d79f24d5082e1c3635f38e94a9e280e0e6a8ae2c5946c8c714aec`; descriptive `d935e1ab3a311ac6167f0283be390cc65d72811ee636142f9e3b6ff2ff620cfa`.
- `git diff --exit-code -- kb_bench/agent_bench.py` passed; only `kb_bench/agent_llm_kubernetes.py` was added as a corpus adapter to skip `vendor/` and thread k8s paths through the frozen runner.
- `~/.venvs/kb-bench/bin/python kb_bench/stats.py --self-test` -> PASS; Wilson CIs and McNemar below use `kb_bench/stats.py` unchanged.

## Bracket table (R=10)

| model / policy | directory-sharded success (Wilson 95% CI) | monolithic success (Wilson 95% CI) | mean reads dir | mean reads mono | source |
|---|---:|---:|---:|---:|---|
| Oracle | 28/30 = 0.933 [0.787, 0.982] | 5/30 = 0.167 [0.073, 0.336] | 5.03 | 8.80 | results/agent-trace-kubernetes-baseline-traces.jsonl |
| BM25-router | 5/30 = 0.167 [0.073, 0.336] | 2/30 = 0.067 [0.018, 0.213] | 9.80 | 10.00 | results/agent-trace-kubernetes-baseline-traces.jsonl |
| Llama-3.1-8B floor (prior) | 0/28 = 0.000 [0.000, 0.121] | 0/28 = 0.000 [0.000, 0.121] | 2.96 | 9.36 | prior frozen react v2 floor: kb_bench/data/agent-trace-llm-v2.csv / results/agent-trace-llm-v2-traces.jsonl; not rerun on k8s |
| gpt-4o_2024-11-20 | 14/30 = 0.467 [0.302, 0.639] | 4/30 = 0.133 [0.053, 0.297] | 4.97 | 8.07 | results/agent-trace-kubernetes-gpt-4o_2024-11-20-traces.jsonl |
| gpt-4.1_2025-04-14 | 15/30 = 0.500 [0.332, 0.668] | 4/30 = 0.133 [0.053, 0.297] | 4.70 | 7.30 | results/agent-trace-kubernetes-gpt-4.1_2025-04-14-traces.jsonl |

Note: the 8B floor was not rerun on k8s; per the pre-registration allowance, the table cites the frozen v2 floor (`0/336` overall; R=10 cells shown above) and marks it as prior/non-k8s.

## Paired test for H1

- gpt-4.1 vs BM25-router, directory R=10: agent-only wins b=13, BM25-only wins c=3, exact McNemar p=0.021271.
- gpt-4o vs BM25-router, directory R=10 (reported only as sweep context): b=12, c=3, exact McNemar p=0.035156.

## Mechanical hypothesis outcomes

- H1: gpt-4.1 directory success = 0.500 vs threshold 0.600; McNemar p=0.021271 vs 0.05. First conjunct fails, second conjunct passes -> **FAIL**.
- H2: gpt-4.1 k8s directory success = 0.500; threshold is >=0.600 and react/django band is 0.79/0.96 -> **FAIL**.
- H3: gpt-4.1 mean reads-to-commit directory=4.70, monolithic=7.30 (35.6% fewer reads in directory). Oracle trace means are directory=5.03, monolithic=8.80 (42.8% fewer), versus the prior §5.9(i) oracle read-reduction 80.4%. **N/A: descriptive-only, no PASS/FAIL threshold.**

## Run metadata

| run | trace digest | served_model | api_requests | retries |
|---|---|---|---:|---:|
| baseline Oracle/BM25 | `be2bdb1b43275891ef5d6880dcf4c22faa3b3ea3160438290e64830ba8d04c9d` | n/a | n/a | n/a |
| gpt-4o | `2e8205c8da5e77ae50f6a3835de16fa8297389077914ddb9284a308638cc5ed9` | `gpt-4o-2024-11-20` | 486 | 0 |
| gpt-4.1 | `b72d1d5fc39623a9d244ea984284c59d95c836434196b3ac3c4da21bac146213` | `gpt-4.1-2025-04-14` | 462 | 0 |

## Reproduce commands

```bash
# Integrity
~/.venvs/kb-bench/bin/python kb_bench/agent_bench.py --self-test
~/.venvs/kb-bench/bin/python - <<'PY'
from pathlib import Path
import sys; sys.path.insert(0, "kb_bench"); import agent_bench as ab
repo=Path("kb_bench/.cache/repos/react"); gold=Path("kb_bench/gold/codebase_queries.json"); containers={"packages"}
for style in ("terse","descriptive"):
    print(style, ab.run_driver(repo, gold, list(ab.DEFAULT_MODES), list(ab.DEFAULT_BUDGETS), containers, ab.DEFAULT_ROUTE_TOPK, None, quiet=True, manifest_style=style)["digest"])
PY
~/.venvs/kb-bench/bin/python kb_bench/stats.py --self-test

# Kubernetes bracket
~/.venvs/kb-bench/bin/python kb_bench/agent_llm_kubernetes.py --baseline
~/.venvs/kb-bench/bin/python kb_bench/agent_llm_kubernetes.py --deployment gpt-4o_2024-11-20
~/.venvs/kb-bench/bin/python kb_bench/agent_llm_kubernetes.py --deployment gpt-4.1_2025-04-14
```

## Artifacts

- `kb_bench/gold/codebase_queries_kubernetes.json`
- `kb_bench/agent_llm_kubernetes.py`
- `kb_bench/data/agent-trace-kubernetes-baseline.csv`
- `kb_bench/data/agent-trace-kubernetes-gpt-4o_2024-11-20.csv`
- `kb_bench/data/agent-trace-kubernetes-gpt-4.1_2025-04-14.csv`
- `results/agent-trace-kubernetes-baseline-traces.jsonl`
- `results/agent-trace-kubernetes-baseline-summary.json`
- `results/agent-trace-kubernetes-gpt-4o_2024-11-20-traces.jsonl`
- `results/agent-trace-kubernetes-gpt-4o_2024-11-20-summary.json`
- `results/agent-trace-kubernetes-gpt-4.1_2025-04-14-traces.jsonl`
- `results/agent-trace-kubernetes-gpt-4.1_2025-04-14-summary.json`

## Threats / limitations

- Single-author gold, even though it was blind and frozen before scoring.
- n=30 is above the pre-registered minimum but still small; Wilson intervals are wide.
- One public corpus at one pinned tag; directory granularity reuses the prior k8s setting `{pkg, staging/src/k8s.io}` and is not swept here.
- Temperature 0 is deterministic best-effort for the internal endpoint; no repeated frontier runs were performed.
- The frozen harness scores a grounded `ANSWER <path>` commit within budget; it does not separately require that the final successful path appeared in an `OPEN_FILE` action. The harness was not changed.
- Llama-3.1-8B is a prior frozen floor citation, not a fresh k8s run.
- Same frozen prompt/agent loop acts as the single judge of navigation behavior; no alternate prompt or judge was tried.

# Open reasoning-model recovery check: Kubernetes

**Question.** Does the Kubernetes directory-sharding recovery at `K=72` extend
beyond GPT-5 to an open reasoning-capable deployment?

## Frozen evaluation

- **Model:** TRAPI deployment `DeepSeek-V3.2_1`; server reported
  `deepseek-v3.2`.
- **Backend:** `--backend reasoning` using the same AzureCli-authenticated TRAPI
  endpoint, API version, frozen v2 agent prompt, and reasoning-compatible call
  path as the GPT-5 capability-curve run. The backend sends no temperature and
  sets `max_completion_tokens=4096`.
- **Corpus and gold:** Kubernetes commit `3f7a50f38688`; 30-query frozen gold
  `kb_bench/gold/codebase_queries_kubernetes.json`.
- **Condition:** `sharded:directory`, 72 directory shards, `R=10`, one
  repetition. The harness used its frozen 20 KB page accounting and unchanged
  episode scorer.

## Result

| Model | Condition | Success@R=10 | Successes / n |
|---|---|---:|---:|
| DeepSeek-V3.2 (open reasoning deployment) | Kubernetes, K=72, directory-sharded | 0.5333 | 16 / 30 |

This does **not** clear the pre-specified 0.60 recovery bar. For the frozen
comparison point, GPT-5 reached 0.78 (23/30) in this condition.

## Frozen artifacts

- Traces: `results/agent-trace-open-reasoning-deepseek-v3.2-kubernetes-k72-r10-traces.jsonl`
- Summary: `results/agent-trace-open-reasoning-deepseek-v3.2-kubernetes-k72-r10-summary.json`
- CSV: `data/agent-trace-open-reasoning-deepseek-v3.2-kubernetes-k72-r10.csv`
- Run digest: `40ab8488eaee9d2541c397518a55d1508bfb311ae48b6e5f65a8d6c9f812e1ba`

## Reproduce

```bash
~/.venvs/kb-bench/bin/python kb_bench/agent_llm_parallel.py \
  --backend reasoning \
  --deployment DeepSeek-V3.2_1 \
  --corpus kubernetes \
  --modes sharded:directory \
  --budgets 10 \
  --reps 1 \
  --workers 4 \
  --max-completion-tokens 4096 \
  --traces results/agent-trace-open-reasoning-deepseek-v3.2-kubernetes-k72-r10-traces.jsonl \
  --csv data/agent-trace-open-reasoning-deepseek-v3.2-kubernetes-k72-r10.csv \
  --summary results/agent-trace-open-reasoning-deepseek-v3.2-kubernetes-k72-r10-summary.json
```

**Honest interpretation.** This one open reasoning deployment is available and
operational under the same protocol, but its single 30-query run falls below the
recovery threshold, so it does not independently replicate the GPT-5 recovery
result.

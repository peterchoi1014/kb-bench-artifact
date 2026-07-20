# Experiment — agent-trace v5 capability curve

**Status:** frozen artifacts + mechanical memo only. No final scientific verdict is drawn here.

## Pre-registration (frozen 2026-06-19, before any new v5 number)

Setup: the **UNCHANGED** `kb_bench/agent_bench.py` harness + the **FROZEN v2 prompt** (sha256 `41196e7c…`) + FROZEN public-corpus gold (`react`: `kb_bench/gold/codebase_queries.json`, 28 queries; `django`: `kb_bench/gold/codebase_queries_django.json`, 24 queries; `kubernetes`: `kb_bench/gold/codebase_queries_kubernetes.json`, 30 queries) + FROZEN manifests. Budget `R=10`. Metric: `success@budget` = grounded `ANSWER` of a gold path within budget, using the same success bit as T1-A/T1-B. Directory-sharded is PRIMARY; monolithic is secondary.

Model set:
- OPEN ladder, pure backend swap through existing deterministic runners (`temperature=0`, `--deployment`): `Qwen/Qwen3.5-9B`, `Qwen/Qwen3.5-27B`, `Qwen/Qwen3.5-122B-A10B`, `Qwen/Qwen3.5-397B-A17B-GPTQ-Int4`.
- REASONING ceiling: `gpt-5_2025-08-07`, not a pure swap. It uses a new backend module that reuses the frozen prompt and unchanged harness loop, but changes only the completion call: `max_completion_tokens`, no `temperature`, and a large enough completion budget for non-empty parseable actions. GPT-5 is non-deterministic, so run 3x per corpus/condition and report mean plus min/max range and every run digest.
- Skip Qwen VL/vision variants.

Conditions:
- `react` + `django`: directory + monolithic for every Qwen model and GPT-5.
- `kubernetes`: directory + monolithic for strongest-only `Qwen/Qwen3.5-397B-A17B-GPTQ-Int4` and GPT-5.

Hypotheses:
- **H4 (capability curve):** on react+django, directory success is monotone-nondecreasing across the Qwen ladder AND at least one open model (`Qwen-122B` or `Qwen-397B`) reaches directory success `>=0.60` on BOTH corpora. **PASS iff at least one open model reaches `>=0.60` on both.** Report the full curve regardless.
- **H5 (scale-boundary recoverability):** on kubernetes (K=72), does Qwen-397B OR GPT-5 reach directory success `>=0.60`? **PASS = recoverable iff yes; FAIL = boundary holds iff no.** This does not change T1-B H1/H2, which remain FAIL.

Integrity constraints:
- Run `~/.venvs/kb-bench/bin/python kb_bench/agent_bench.py --self-test`.
- Reproduce baseline digests: terse `2273b4c1…`, descriptive `d935e1ab…`.
- Keep `git diff --exit-code -- kb_bench/agent_bench.py` clean.
- Keep `kb_bench/stats.py` unchanged; Wilson 95% CIs and paired exact McNemar vs BM25-router for any model/corpus directory cell `>=0.60`.
- Pilot first: Qwen-9B on react (pure-swap sanity), then GPT-5 on react directory once. If outputs are empty/truncated due too-small token budget, increase only that measurement budget until actions parse; document the value used and keep thresholds fixed.
- Reuse frozen bracket rows from T1-A/T1-B; do not recompute them.

---

## Measurement notes / confound fixes

- GPT-5 pilot with `max_completion_tokens=4096` returned non-empty parseable actions (`pf=0`, `empty_contents=0`); official GPT-5 rows use `max_completion_tokens=4096`, no `temperature`.
- Qwen default `max_tokens=64` produced a measurement confound: visible reasoning was truncated before an action. Retained pilot artifacts: `results/agent-trace-capability-curve-Qwen_Qwen3.5-9B-react-pure64-pilot-traces.jsonl` and `results/agent-trace-capability-curve-Qwen_Qwen3.5-397B-A17B-GPTQ-Int4-react-pure64-pilot-traces.jsonl` (both `pf=6`, `reads=0`; 397B digest `32b556e7…`); raw excerpt starts `The user is asking ... Let me start with REA`.
- Official Qwen rows therefore use the same frozen prompt/harness/backend, `temperature=0`, and `max_tokens=1024` to allow a parseable action. Thresholds were not changed. This is a documented measurement fix, not a prompt/gold/scorer change.
- Slow hosted-model runs were executed with `kb_bench/agent_llm_parallel.py`, a scheduling adapter that runs independent episodes concurrently but calls the same frozen `run_llm_episode_v2` loop and the same backend call shape. `kb_bench/agent_bench.py` and `kb_bench/stats.py` were not modified.
- the internal endpoint transient handling in `agent_llm_v3.py` / `agent_llm_reasoning.py` was made more robust for upstream `424/503` resets; this changes retry behavior only.

---

## Integrity proof

```bash
~/.venvs/kb-bench/bin/python kb_bench/agent_bench.py --self-test
# PASS; includes [ok] no torch imported

~/.venvs/kb-bench/bin/python - <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, 'kb_bench')
import agent_bench as ab
from codebase_bench import DEFAULT_CONTAINERS
repo=Path('kb_bench/.cache/repos/react')
gold=Path('kb_bench/gold/codebase_queries.json')
for style in ('terse','descriptive'):
    res=ab.run_driver(repo, gold, list(ab.DEFAULT_MODES), list(ab.DEFAULT_BUDGETS),
                      set(DEFAULT_CONTAINERS), ab.DEFAULT_ROUTE_TOPK, None,
                      quiet=True, manifest_style=style)
    print(style, res['digest'])
PY
# terse       2273b4c1403d79f24d5082e1c3635f38e94a9e280e0e6a8ae2c5946c8c714aec
# descriptive d935e1ab3a311ac6167f0283be390cc65d72811ee636142f9e3b6ff2ff620cfa

git diff --exit-code -- kb_bench/agent_bench.py
# clean

git diff --exit-code -- kb_bench/stats.py
# clean

~/.venvs/kb-bench/bin/python kb_bench/stats.py --self-test
# PASS
```

---

## Capability table — react + django, success@R=10

Cell format: `k/n rate [Wilson 95% CI]`. GPT-5 cells pool the three runs; per-run mean/range is below.

| model / policy | react directory | react monolithic | django directory | django monolithic |
|---|---:|---:|---:|---:|
| Oracle | 28/28 1.000 [0.879, 1.000] | 1/28 0.036 [0.006, 0.177] | 24/24 1.000 [0.862, 1.000] | 24/24 1.000 [0.862, 1.000] |
| BM25-router | 2/28 0.071 [0.020, 0.226] | 0/28 0.000 [0.000, 0.121] | 8/24 0.333 [0.180, 0.533] | 15/24 0.625 [0.427, 0.788] |
| Llama-3.1-8B floor | 0/336 0.000 [0.000, 0.011] | 0/336 0.000 [0.000, 0.011] | 0/336 0.000 [0.000, 0.011] | 0/336 0.000 [0.000, 0.011] |
| Qwen/Qwen3.5-9B | 19/28 0.679 [0.493, 0.821] | 2/28 0.071 [0.020, 0.226] | 18/24 0.750 [0.551, 0.880] | 12/24 0.500 [0.314, 0.686] |
| Qwen/Qwen3.5-27B | 26/28 0.929 [0.774, 0.980] | 1/28 0.036 [0.006, 0.177] | 24/24 1.000 [0.862, 1.000] | 4/24 0.167 [0.067, 0.359] |
| Qwen/Qwen3.5-122B-A10B | 24/28 0.857 [0.685, 0.943] | 1/28 0.036 [0.006, 0.177] | 23/24 0.958 [0.798, 0.993] | 5/24 0.208 [0.092, 0.405] |
| Qwen/Qwen3.5-397B-A17B-GPTQ-Int4 | 24/28 0.857 [0.685, 0.943] | 1/28 0.036 [0.006, 0.177] | 23/24 0.958 [0.798, 0.993] | 4/24 0.167 [0.067, 0.359] |
| gpt-4o-mini_2024-07-18 | 7/28 0.250 [0.127, 0.434] | 1/28 0.036 [0.006, 0.177] | 18/24 0.750 [0.551, 0.880] | 8/24 0.333 [0.180, 0.533] |
| gpt-4.1-mini_2025-04-14 | 17/28 0.607 [0.424, 0.764] | 1/28 0.036 [0.006, 0.177] | 21/24 0.875 [0.690, 0.957] | 14/24 0.583 [0.388, 0.755] |
| gpt-4o_2024-11-20 | 22/28 0.786 [0.605, 0.898] | 1/28 0.036 [0.006, 0.177] | 22/24 0.917 [0.742, 0.977] | 20/24 0.833 [0.642, 0.933] |
| gpt-4.1_2025-04-14 | 22/28 0.786 [0.605, 0.898] | 1/28 0.036 [0.006, 0.177] | 23/24 0.958 [0.798, 0.993] | 22/24 0.917 [0.742, 0.977] |
| GPT-5 (`gpt-5_2025-08-07`, 3x pooled) | 72/84 0.857 [0.767, 0.916] | 3/84 0.036 [0.012, 0.100] | 46/72 0.639 [0.524, 0.740] | 65/72 0.903 [0.813, 0.952] |

Prior bracket rows are reused from `RESULTS-agent-trace-multimodel.md`; they were not rerun.

---

## Kubernetes scale-boundary table, success@R=10

| model / policy | k8s directory | k8s monolithic | source |
|---|---:|---:|---|
| Oracle | 28/30 0.933 [0.787, 0.982] | 5/30 0.167 [0.073, 0.336] | T1-B frozen |
| BM25-router | 5/30 0.167 [0.073, 0.336] | 2/30 0.067 [0.018, 0.213] | T1-B frozen |
| Llama-3.1-8B floor (prior) | 0/28 0.000 [0.000, 0.121] | 0/28 0.000 [0.000, 0.121] | prior floor, not rerun on k8s |
| gpt-4o_2024-11-20 | 14/30 0.467 [0.302, 0.639] | 4/30 0.133 [0.053, 0.297] | T1-B frozen |
| gpt-4.1_2025-04-14 | 15/30 0.500 [0.332, 0.668] | 4/30 0.133 [0.053, 0.297] | T1-B frozen |
| Qwen/Qwen3.5-397B-A17B-GPTQ-Int4 | 13/30 0.433 [0.274, 0.608] | 3/30 0.100 [0.035, 0.256] | new |
| GPT-5 (`gpt-5_2025-08-07`, 3x pooled) | 70/90 0.778 [0.682, 0.851] | 15/90 0.167 [0.104, 0.257] | new |

---

## GPT-5 non-deterministic 3-run detail

| corpus | condition | run rates | mean | min..max | per-condition digests |
|---|---|---:|---:|---:|---|
| react | directory | 25/28, 23/28, 24/28 | 0.857 | 0.821..0.893 | `34a663633c7e`, `801b9d1a963f`, `7ead6427a1e0` |
| react | monolithic | 1/28, 1/28, 1/28 | 0.036 | 0.036..0.036 | `44ade3c28903`, `cc5a073d94fa`, `76117eab0ebc` |
| django | directory | 15/24, 16/24, 15/24 | 0.639 | 0.625..0.667 | `bd538fe71ea3`, `b78d33a604fc`, `cb18d8450eb4` |
| django | monolithic | 22/24, 22/24, 21/24 | 0.903 | 0.875..0.917 | `1251642783a2`, `13e051c49758`, `0bd35fed4ccc` |
| kubernetes | directory | 23/30, 25/30, 22/30 | 0.778 | 0.733..0.833 | `98d4f97e87f3`, `378a8220c4ea`, `b7beae3298a1` |
| kubernetes | monolithic | 5/30, 5/30, 5/30 | 0.167 | 0.167..0.167 | `391ece9215ec`, `3ba26d45271e`, `ab6e11e748bd` |

Full-run GPT-5 digests (both modes per corpus): react `fd4a761b281a`, `57715274353b`, `3d1af407446b`; django `9c7803dbad76`, `e1df43760bc6`, `361246f68282`; kubernetes `98fe292b0080`, `568927108c77`, `9a33d009ad08`.

---

## Paired exact McNemar vs BM25-router (directory, R=10)

Reported for directory cells with success `>=0.60`. For GPT-5, BM25 labels are replicated across the three non-deterministic runs.

| model | corpus | agent dir | BM25 dir | b | c | exact McNemar p |
|---|---|---:|---:|---:|---:|---:|
| Qwen-9B | react | 19/28 | 2/28 | 17 | 0 | 0.00001526 |
| Qwen-9B | django | 18/24 | 8/24 | 12 | 2 | 0.01293945 |
| Qwen-27B | react | 26/28 | 2/28 | 24 | 0 | 0.00000012 |
| Qwen-27B | django | 24/24 | 8/24 | 16 | 0 | 0.00003052 |
| Qwen-122B | react | 24/28 | 2/28 | 22 | 0 | 0.00000048 |
| Qwen-122B | django | 23/24 | 8/24 | 15 | 0 | 0.00006104 |
| Qwen-397B | react | 24/28 | 2/28 | 22 | 0 | 0.00000048 |
| Qwen-397B | django | 23/24 | 8/24 | 15 | 0 | 0.00006104 |
| GPT-5 | react | 72/84 | 2/28 ×3 | 66 | 0 | <0.00000001 |
| GPT-5 | django | 46/72 | 8/24 ×3 | 24 | 2 | 0.00001049 |
| GPT-5 | kubernetes | 70/90 | 5/30 ×3 | 57 | 2 | <0.00000001 |

---

## Mechanical PASS/FAIL

### H4 — capability curve / open model threshold

- Qwen directory curve, react: `9B 0.679 → 27B 0.929 → 122B 0.857 → 397B 0.857`.
- Qwen directory curve, django: `9B 0.750 → 27B 1.000 → 122B 0.958 → 397B 0.958`.
- Monotone-nondecreasing descriptive check: **FAIL** (both corpora dip after 27B).
- Pre-registered H4 PASS rule: **PASS**, because at least one open model at 122B/397B reaches directory `>=0.60` on both corpora. In fact Qwen-122B and Qwen-397B both do: react `24/28 = 0.857`; django `23/24 = 0.958`.

### H5 — k8s scale-boundary recoverability

**PASS = recoverable.** Qwen-397B does not reach threshold (`13/30 = 0.433 < 0.600`), but GPT-5 does (`70/90 pooled = 0.778`; per-run directory rates `0.767`, `0.833`, `0.733`, all `>=0.600`). T1-B H1/H2 remain FAIL; this is a separate forward test.

---

## Run metadata

| run | served_model | api_requests | retries | empty | digest(s) |
|---|---|---:|---:|---:|---|
| Qwen-9B react | `Qwen/Qwen3.5-9B` | 419 | 0 | 0 | `a57e8f9d2962…` |
| Qwen-9B django | `Qwen/Qwen3.5-9B` | 331 | 0 | 0 | `5365887f4914…` |
| Qwen-27B react | `Qwen/Qwen3.5-27B` | 455 | 2 | 0 | `101611568057…` |
| Qwen-27B django | `Qwen/Qwen3.5-27B` | 335 | 0 | 0 | `c3625fb222eb…` |
| Qwen-122B react | `Qwen/Qwen3.5-122B-A10B` | 404 | 0 | 0 | `40a54a7c33e3…` |
| Qwen-122B django | `Qwen/Qwen3.5-122B-A10B` | 325 | 0 | 0 | `684d45bb7b3e…` |
| Qwen-397B react | `Qwen/Qwen3.5-397B-A17B-GPTQ-Int4` | 419 | 0 | 0 | `aad419690b28…` |
| Qwen-397B django | `Qwen/Qwen3.5-397B-A17B-GPTQ-Int4` | 320 | 0 | 0 | `6a3fa225e13b…` |
| Qwen-397B kubernetes | `Qwen/Qwen3.5-397B-A17B-GPTQ-Int4` | 582 | 0 | 0 | `06fa0ce3f9a8…` |
| GPT-5 react | `gpt-5-2025-08-07` | 1123 | 0 | 0 | `fd4a761b281a…`, `57715274353b…`, `3d1af407446b…` |
| GPT-5 django | `gpt-5-2025-08-07` | 839 | 0 | 0 | `9c7803dbad76…`, `e1df43760bc6…`, `361246f68282…` |
| GPT-5 kubernetes | `gpt-5-2025-08-07` | 1242 | 0 | 1 | `98fe292b0080…`, `568927108c77…`, `9a33d009ad08…` |

---

## Reproduce commands

```bash
# Integrity
~/.venvs/kb-bench/bin/python kb_bench/agent_bench.py --self-test
~/.venvs/kb-bench/bin/python kb_bench/stats.py --self-test

# Qwen official rows (replace DEPLOYMENT/CORPUS; max_tokens=1024 confound fix)
~/.venvs/kb-bench/bin/python kb_bench/agent_llm_parallel.py \
  --backend standard --corpus react \
  --deployment 'Qwen/Qwen3.5-122B-A10B' --max-tokens 1024 \
  --modes monolithic,sharded:directory --budgets 10 --workers 8 \
  --traces results/agent-trace-capability-curve-Qwen_Qwen3.5-122B-A10B-react-traces.jsonl \
  --csv kb_bench/data/agent-trace-capability-curve-Qwen_Qwen3.5-122B-A10B-react.csv \
  --summary results/agent-trace-capability-curve-Qwen_Qwen3.5-122B-A10B-react-summary.json

# Qwen-397B kubernetes used the existing k8s adapter
~/.venvs/kb-bench/bin/python kb_bench/agent_llm_kubernetes.py \
  --deployment 'Qwen/Qwen3.5-397B-A17B-GPTQ-Int4' --max-tokens 1024 \
  --modes monolithic,sharded:directory --budgets 10 \
  --traces results/agent-trace-capability-curve-Qwen_Qwen3.5-397B-A17B-GPTQ-Int4-kubernetes-traces.jsonl \
  --csv kb_bench/data/agent-trace-capability-curve-Qwen_Qwen3.5-397B-A17B-GPTQ-Int4-kubernetes.csv \
  --summary results/agent-trace-capability-curve-Qwen_Qwen3.5-397B-A17B-GPTQ-Int4-kubernetes-summary.json

# GPT-5 official rows (replace CORPUS)
~/.venvs/kb-bench/bin/python kb_bench/agent_llm_parallel.py \
  --backend reasoning --corpus kubernetes \
  --deployment gpt-5_2025-08-07 --max-completion-tokens 4096 \
  --modes monolithic,sharded:directory --budgets 10 --reps 3 --workers 8 \
  --traces results/agent-trace-capability-curve-gpt-5_2025-08-07-kubernetes-traces.jsonl \
  --csv kb_bench/data/agent-trace-capability-curve-gpt-5_2025-08-07-kubernetes.csv \
  --summary results/agent-trace-capability-curve-gpt-5_2025-08-07-kubernetes-summary.json
```

---

## Threats / limitations

1. Qwen official rows are not the strict default-64-token pure swap; they use a documented `max_tokens=1024` measurement fix after the pilot showed truncation before actions.
2. Parallel scheduling changes request concurrency and adds one probe per worker, but each episode still uses the frozen prompt, unchanged harness loop, same scorer, and same backend parameters.
3. GPT-5 is non-deterministic; the memo reports 3 runs and pooled Wilson CIs, but those are repeated hosted-model draws rather than deterministic replicates.
4. GPT-5 McNemar tests replicate BM25 labels across the three runs; this preserves pairing by query/run but does not make the three model draws independent gold sets.
5. the internal endpoint hosted backends had transient `424/503` resets during pilots; retry behavior was hardened without changing scoring. API request counts include probes and retries where applicable.
6. n is small (react 28, django 24, k8s 30); Wilson intervals are wide.
7. k8s is one pinned public corpus and one directory granularity; no shard-size sweep was run.
8. No prompt, gold, manifest, `agent_bench.py`, or `stats.py` tuning was performed after scores.

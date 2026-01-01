# Experiment T1-A — Multi-model frontier agent-trace capability sweep

**Status:** frozen artifacts + mechanical memo only. No final scientific verdict is drawn here.

## Pre-registration (frozen 2026-06-19, before any new T1-A number)

Setup: the **UNCHANGED agent-trace harness** + the **FROZEN v2 prompt** (sha256 `41196e7c…`, reused verbatim) + the **FROZEN blind single-target gold** (`react`: the 28-query set used by frozen v3; `django`: `kb_bench/gold/codebase_queries_django.json`, 24 queries) + the **FROZEN monolithic & directory-sharded manifests**. The ONLY variable is model deployment (`--deployment` pure swap). Temperature 0.

Metric: `success@budget` = the frozen harness success bit: the agent answers the gold file path within read budget and the path is grounded in the revealed listing. Reported for directory-sharded manifest (PRIMARY) and monolithic (secondary), per corpus. Primary budget: `R=10`, matching the frozen v3/v4 agent-trace bracket.

Bracket: non-LLM baselines reuse frozen numbers from `RESULTS-agent-trace-llm-v3-internal-endpoint.md` and `RESULTS-agent-trace-llm-v4-django.md`; do NOT recompute for tuning. Include Oracle, BM25-router, the frozen `gpt-4.1_2025-04-14` ceiling, and the frozen Llama-3.1-8B floor (`0/336`).

New models to run (the internal endpoint deployments, all confirmed reachable 2026-06-19):
- `gpt-4o_2024-11-20`
- `gpt-4.1-mini_2025-04-14`
- `gpt-4o-mini_2024-07-18`

Hypotheses:
- **H1 (model-general):** ≥1 NON-gpt-4.1 frontier model (`gpt-4o` OR `gpt-4.1-mini`) reaches directory-sharded success ≥0.60 on BOTH react AND django. **PASS iff true.**
- **H2 (capability gradient):** directory-sharded success is non-decreasing by tier `{8B floor=0.0 → mini-tier → 4o/4.1}`. **PASS iff frontier-tier (`gpt-4o`/`gpt-4.1`) > mid-tier (`gpt-4.1-mini`/`gpt-4o-mini`) > floor on react.** Report the full gradient regardless.
- **H3 (out-routes BM25 across models):** every model achieving ≥0.60 also beats the BM25-router on the SAME queries (paired McNemar). **PASS iff all such models have McNemar p<0.05.**

n: react 28, django 24, per model.

Integrity constraints:
- Do **not** edit prompt, gold, manifests, or `kb_bench/agent_bench.py`.
- `python3 kb_bench/agent_bench.py --self-test` must PASS (`[ok] no torch imported`).
- Baseline digests must reproduce: terse `2273b4c1…`, descriptive `d935e1ab…`.
- If a genuine measurement confound is fixed, keep the thresholds above and document the fix verbatim.

---

## Integrity proof

No prompt, gold, manifest, or `kb_bench/agent_bench.py` edits were made. `kb_bench/agent_llm_v4.py` already had a `--deployment` passthrough, so no thin runner patch was needed.

```bash
python3 kb_bench/agent_bench.py --self-test
# PASS; includes [ok] no torch imported

python3 - <<'PY'
import sys
from pathlib import Path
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

sha256sum results/agent-trace-llm-v2-prompt.txt kb_bench/agent_bench.py
# 41196e7c48f10ff4d855d86c84ad646a25c97c9c44d30632867fa95f717b5a0b  results/agent-trace-llm-v2-prompt.txt
# d9f727ea15658b5007168eabc687b12d00bc7fd9b589b629bd2b7bf7431dbb09  kb_bench/agent_bench.py
```

---

## Bracket table — success@R=10 (cell = k/n rate, Wilson 95% CI)

| model / policy | react directory | react monolithic | django directory | django monolithic |
|---|---:|---:|---:|---:|
| Oracle | 28/28 1.000 [0.879, 1.000] | 1/28 0.036 [0.006, 0.177] | 24/24 1.000 [0.862, 1.000] | 24/24 1.000 [0.862, 1.000] |
| BM25-router | 2/28 0.071 [0.020, 0.226] | 0/28 0.000 [0.000, 0.121] | 8/24 0.333 [0.180, 0.533] | 15/24 0.625 [0.427, 0.788] |
| Llama-3.1-8B floor | 0/336 0.000 [0.000, 0.011] | 0/336 0.000 [0.000, 0.011] | 0/336 0.000 [0.000, 0.011] | 0/336 0.000 [0.000, 0.011] |
| gpt-4.1_2025-04-14 (frozen) | 22/28 0.786 [0.605, 0.898] | 1/28 0.036 [0.006, 0.177] | 23/24 0.958 [0.798, 0.993] | 22/24 0.917 [0.742, 0.977] |
| gpt-4o_2024-11-20 | 22/28 0.786 [0.605, 0.898] | 1/28 0.036 [0.006, 0.177] | 22/24 0.917 [0.742, 0.977] | 20/24 0.833 [0.642, 0.933] |
| gpt-4.1-mini_2025-04-14 | 17/28 0.607 [0.424, 0.764] | 1/28 0.036 [0.006, 0.177] | 21/24 0.875 [0.690, 0.957] | 14/24 0.583 [0.388, 0.755] |
| gpt-4o-mini_2024-07-18 | 7/28 0.250 [0.127, 0.434] | 1/28 0.036 [0.006, 0.177] | 18/24 0.750 [0.551, 0.880] | 8/24 0.333 [0.180, 0.533] |

Llama-3.1-8B is the frozen aggregate floor (`0/336`) from the prior react v2 run, reused as pre-registered; it was not rerun per corpus here.

---

## Paired McNemar vs BM25-router (directory, R=10)

BM25-router successes: react `2/28`; django `8/24`. `b` = agent succeeds / BM25 fails; `c` = BM25 succeeds / agent fails.

| model | corpus | agent dir | BM25 dir | b | c | exact McNemar p | H3 eligible? |
|---|---|---:|---:|---:|---:|---:|---|
| gpt-4.1_2025-04-14 | react | 22/28 | 2/28 | 20 | 0 | 0.00000191 | yes |
| gpt-4.1_2025-04-14 | django | 23/24 | 8/24 | 16 | 1 | 0.00027466 | yes |
| gpt-4o_2024-11-20 | react | 22/28 | 2/28 | 20 | 0 | 0.00000191 | yes |
| gpt-4o_2024-11-20 | django | 22/24 | 8/24 | 15 | 1 | 0.00051880 | yes |
| gpt-4.1-mini_2025-04-14 | react | 17/28 | 2/28 | 15 | 0 | 0.00006104 | yes |
| gpt-4.1-mini_2025-04-14 | django | 21/24 | 8/24 | 14 | 1 | 0.00097656 | yes |
| gpt-4o-mini_2024-07-18 | react | 7/28 | 2/28 | 5 | 0 | 0.06250000 | no (<0.60) |
| gpt-4o-mini_2024-07-18 | django | 18/24 | 8/24 | 12 | 2 | 0.01293945 | yes |

---

## Mechanical PASS/FAIL

### H1 — model-general

**PASS.** At least one non-gpt-4.1 frontier model reached directory success ≥0.60 on both corpora.

- `gpt-4o_2024-11-20`: react `22/28 = 0.786`; django `22/24 = 0.917`.
- `gpt-4.1-mini_2025-04-14`: react `17/28 = 0.607`; django `21/24 = 0.875`.

### H2 — capability gradient on react directory

**PASS** under the pre-registered tier grouping.

| tier / model | react directory success |
|---|---:|
| floor: Llama-3.1-8B | 0/336 = 0.000 |
| mid: gpt-4o-mini_2024-07-18 | 7/28 = 0.250 |
| mid: gpt-4.1-mini_2025-04-14 | 17/28 = 0.607 |
| mid tier pooled | 24/56 = 0.429 [0.308, 0.559] |
| frontier: gpt-4o_2024-11-20 | 22/28 = 0.786 |
| frontier: gpt-4.1_2025-04-14 | 22/28 = 0.786 |
| frontier tier pooled | 44/56 = 0.786 [0.662, 0.873] |

Mechanical comparison: frontier-tier pooled `0.786` > mid-tier pooled `0.429` > floor `0.000`. The stricter individual ordering also holds: both frontier models exceed both mid-tier models, and both mid-tier models exceed the floor.

### H3 — out-routes BM25 across models

**PASS.** Every directory cell with success ≥0.60 has paired McNemar p<0.05 against BM25-router on the same queries. Eligible cells are all rows in the McNemar table except `gpt-4o-mini`/react; all eligible p-values are <0.05.

---

## Run metadata

The official gpt-4o react run was executed first as the pilot (full 28 react queries, R=10, monolithic+directory) and retained unchanged after the deployment swap worked end-to-end.

| run | served_model | trace digest (`agent_bench._digest`) | episode model_calls | api_requests incl. probe/retries |
|---|---|---|---:|---:|
| gpt-4.1 react (frozen v3 full run) | gpt-4.1-2025-04-14 | `328a35f5153ec5fad029c043f88f3a2a4053a91aa2fa2517bca6a5388f094f07` | 2063 | 2064 (0 retries) |
| gpt-4.1 django (frozen v4 full run) | gpt-4.1-2025-04-14 | `becb6ada119e60b043d83a5a8adbaf5692f6fe5ac8c943546ea7473b366305e7` | 2154 | 2155 (0 retries) |
| gpt-4o react | gpt-4o-2024-11-20 | `ab10bc2f007f02df7e803f0cda89a11424bf410b21e76b9982aa2def190365dc` | 372 | 373 (0 retries observed) |
| gpt-4o django | gpt-4o-2024-11-20 | `4c2790ce8fc0c05262d907b383734c6072a3421bd8435a33c779c80a52089480` | 322 | 323 (0 retries observed) |
| gpt-4.1-mini react | gpt-4.1-mini-2025-04-14 | `35c7c7b6a4a7d9c4b6e66751d6039e99cb1b99ab293f03271cf422a10c830f99` | 448 | 449 (0 retries observed) |
| gpt-4.1-mini django | gpt-4.1-mini-2025-04-14 | `556929f7baf73a41d7fc5f9bc283464f4fe12af7e4a79d91fabfff3be0a4dd11` | 358 | ≥359 (retry counter stdout not persisted after CLI truncation) |
| gpt-4o-mini react | gpt-4o-mini-2024-07-18 | `58767d4a3f5863d6e0596f7387f5a3ba3d1611c445bf041a081c0502df877b84` | 463 | ≥464 (retry counter stdout not persisted after CLI truncation) |
| gpt-4o-mini django | gpt-4o-mini-2024-07-18 | `20d13ebabb3414b482907ee6211cfcb52916d3920d14af914791120547781a5a` | 352 | ≥353 (retry counter stdout not persisted after CLI truncation) |

New trace digests are over the R=10 monolithic+directory episodes in the new JSONL artifacts. Frozen gpt-4.1 digests are the already-published full v3/v4 digests.

---

## Reproduce commands

```bash
# Harness integrity
python3 kb_bench/agent_bench.py --self-test
python3 - <<'PY'
import sys
from pathlib import Path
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

# Pilot / official gpt-4o react run
~/.venvs/kb-bench/bin/python kb_bench/agent_llm_v3.py \
  --deployment gpt-4o_2024-11-20 \
  --modes monolithic,sharded:directory \
  --budgets 10 \
  --traces results/agent-trace-multimodel-gpt-4o_2024-11-20-react-traces.jsonl \
  --csv results/agent-trace-multimodel-gpt-4o_2024-11-20-react.csv

# Remaining sweep: swap only --deployment and corpus runner (v3 react, v4 django)
~/.venvs/kb-bench/bin/python kb_bench/agent_llm_v4.py --deployment gpt-4o_2024-11-20 \
  --modes monolithic,sharded:directory --budgets 10 \
  --traces results/agent-trace-multimodel-gpt-4o_2024-11-20-django-traces.jsonl \
  --csv results/agent-trace-multimodel-gpt-4o_2024-11-20-django.csv
~/.venvs/kb-bench/bin/python kb_bench/agent_llm_v3.py --deployment gpt-4.1-mini_2025-04-14 \
  --modes monolithic,sharded:directory --budgets 10 \
  --traces results/agent-trace-multimodel-gpt-4.1-mini_2025-04-14-react-traces.jsonl \
  --csv results/agent-trace-multimodel-gpt-4.1-mini_2025-04-14-react.csv
~/.venvs/kb-bench/bin/python kb_bench/agent_llm_v4.py --deployment gpt-4.1-mini_2025-04-14 \
  --modes monolithic,sharded:directory --budgets 10 \
  --traces results/agent-trace-multimodel-gpt-4.1-mini_2025-04-14-django-traces.jsonl \
  --csv results/agent-trace-multimodel-gpt-4.1-mini_2025-04-14-django.csv
~/.venvs/kb-bench/bin/python kb_bench/agent_llm_v3.py --deployment gpt-4o-mini_2024-07-18 \
  --modes monolithic,sharded:directory --budgets 10 \
  --traces results/agent-trace-multimodel-gpt-4o-mini_2024-07-18-react-traces.jsonl \
  --csv results/agent-trace-multimodel-gpt-4o-mini_2024-07-18-react.csv
~/.venvs/kb-bench/bin/python kb_bench/agent_llm_v4.py --deployment gpt-4o-mini_2024-07-18 \
  --modes monolithic,sharded:directory --budgets 10 \
  --traces results/agent-trace-multimodel-gpt-4o-mini_2024-07-18-django-traces.jsonl \
  --csv results/agent-trace-multimodel-gpt-4o-mini_2024-07-18-django.csv

# Stats: import kb_bench/stats.py unchanged (wilson_ci, mcnemar_exact, BM25 constants)
python3 - <<'PY'
# See memo generation notes: compute Wilson CIs and McNemar from frozen JSONL traces using
# stats.wilson_ci and stats.mcnemar_exact; no edits to kb_bench/stats.py.
PY
```

---

## Threats / confounds

1. Hosted the internal endpoint models at `temperature=0` are deterministic best-effort, not a mathematical guarantee; no repeated stability sweep was added for T1-A.
2. The official JSONL trace schema persists logical `model_calls`, served model, and decisions, but not backend retry counters. The first three new run summaries reported 0 retries; later final stdout was truncated by the CLI capture, so api_requests are reported as lower bounds (`model_calls + probe`) if hidden retries occurred.
3. The Llama-3.1-8B floor is the frozen aggregate `0/336` from the prior react v2 run; it was not rerun on django.
4. Frozen gpt-4.1 rows come from full v3/v4 runs (all modes/budgets); this memo compares their R=10 monolithic/directory subset to the new R=10-only sweeps.
5. n is small (react 28, django 24); Wilson intervals are wide, especially near the 0.60 H1 threshold.
6. Django monolithic is much easier than react monolithic under R=10, so monolithic secondary results are not directly comparable across corpora.
7. No prompt/gold/manifest/harness tuning was performed after seeing scores; no measurement confound fix was applied.

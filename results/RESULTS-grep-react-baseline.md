# Experiment — ripgrep + ReAct baseline at R=10

**Status:** frozen run. This memo compares a tool-using lexical baseline with the existing
directory manifest-router agent on the same frozen gold and read accounting.

## Protocol

- Corpora/gold: React (28) `kb_bench/gold/codebase_queries.json`; Django (24)
  `kb_bench/gold/codebase_queries_django.json`. No gold or scorer changes were made.
- Agent: `gpt-4.1_2025-04-14` through TRAPI, Azure CLI authentication, endpoint
  `<internal-inference-endpoint>`, scope `<internal-scope>`, API version
  `2025-01-01-preview`, temperature `0`.
- Baseline loop: `Thought → GREP <pattern> | OPEN_FILE <path> → observation → ANSWER <path>`.
  `GREP` scans repository-relative paths plus file contents with `rg`, returns matching paths only,
  truncates at one 20 KB page, and costs one read. `OPEN_FILE` returns the first 20 KB source page
  and costs one read. `ANSWER` costs zero. Both `GREP` and `OPEN_FILE` ground returned paths.
- Budget: exactly `R=10`. The frozen `Environment._do_answer` scorer is reused unchanged:
  success requires a grounded gold path and total reads ≤10.
- Comparator: frozen `gpt-4.1` descriptive directory-manifest traces: React
  `results/agent-trace-llm-v3-traces.jsonl`; Django
  `results/agent-trace-llm-v4-django-traces.jsonl`. The comparison selects
  `mode=sharded:directory`, `budget=10`, paired by query id.

## Results

| corpus | success@10 | mean reads on successes | exact paired McNemar p vs manifest router |
|---|---:|---:|---:|
| react | 22/28 = 0.786 | 2.41 | 1.000000 (grep-only=5; router-only=5) |
| django | 24/24 = 1.000 | 1.75 | 1.000000 (grep-only=1; router-only=0) |

The manifest router matches grep+ReAct on React (both 22/28) and loses narrowly on Django
(23/24 vs 24/24), while using fewer reads on successful answers (about 2.3 React / 2.1 Django
in the frozen manifest traces versus 2.41 / 1.75 here); neither success difference is significant
under paired exact McNemar.

## Frozen artifacts and hand checks

- React trace: `results/agent-trace-grep-react-traces.jsonl`
- Django trace: `results/agent-trace-grep-django-traces.jsonl`
- `cb-01`: `GREP work loop` returned 21 paths for 1 read; opening
  `packages/react-reconciler/src/ReactFiberWorkLoop.js` used the second read, then yielded a grounded
  successful answer.
- `cb-07`: the agent did waste repeated tool calls but remained within R=10: it answered the grounded
  `ReactFiberCompleteWork.js` at 8 reads. This confirms traces preserve actual rather than idealized
  tool behavior.
- `dj-01`: `GREP resolver` returned 34 paths (one charged page); source-open then grounded
  `django/urls/resolvers.py` in 2 reads.
- `dj-21`: `GREP make_password` then opened and correctly answered
  `django/contrib/auth/hashers.py` in 2 reads; this is the manifest router's one Django miss.

## Reproduce

```bash
~/.venvs/kb-bench/bin/python kb_bench/agent_grep_react.py --self-test

~/.venvs/kb-bench/bin/python kb_bench/agent_grep_react.py \
  --corpus react --traces results/agent-trace-grep-react-traces.jsonl

~/.venvs/kb-bench/bin/python kb_bench/agent_grep_react.py \
  --corpus django --traces results/agent-trace-grep-django-traces.jsonl
```

The runner prints success, mean reads-to-success, discordant-pair counts, and exact McNemar p after
each run. No blocker occurred.

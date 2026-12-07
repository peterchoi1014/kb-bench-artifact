# Grounding-rule sensitivity and read-budget use - EDBT paper 132 revision

Computed 2026-12-06 from retained traces. No model call. This recount is post hoc: it is
outside the frozen protocol `results/PREREG-edbt-revision-2026-12.md`, whose scorer is
unchanged. It was added after an author-side review of the revision.

## What is counted

The harness credits an `ANSWER` only if its path is in the environment's discovered set: a
paid read revealed it, or the file was opened (`kb_bench/agent_bench.py`, `_do_answer`). An
answer that names a file before that is recorded as `miss (ungrounded)` and ends the
episode, even when the file is a gold file.

- `scored`: the harness outcome, as reported in the paper.
- `credited`: `scored`, or an ungrounded answer that names a gold file.

`credited` is a sensitivity bound. It also rewards an answer the agent gave without
checking it against the corpus. In the 17-corpus gpt-4.1 traces, 97 of the 400 non-empty
ungrounded flat-manifest answers name a gold file (2 more ungrounded answers are empty). It is not a rerun under a policy that rejects such
answers and keeps searching, and it identifies no cause: in the prospective code runs the
query text contains the answered path in 77 of the 199 ungrounded gold answers, and 97
other ungrounded answers name a wrong file.

## Reproduce

From the repository root, with Python 3.12 or later:

```bash
python3.12 -m kb_bench.revision_report.grounding_sensitivity > /tmp/report.json
cmp /tmp/report.json results/edbt-revision-grounding-sensitivity/report.json
```

The script refuses to run if its `scored` advantages differ from
`kb_bench/regime_bootstrap.py`.

## Results

Original 17 corpora (gpt-4.1, directory sharding minus flat manifest, mean over budgets):

| | scored | credited |
|---|---:|---:|
| Corpora with advantage of +0.10 or more | 9 of 17 | 7 of 17 |
| Size condition (`flat_reads > 5`) matches the help label | 16 of 17 | 14 of 17 |
| Historical rule (size condition and `K < 200`) matches the help label | 17 of 17 | 15 of 17 |
| Held-out corpora matched (either predictor) | 7 of 7 | 6 of 7 |
| Rule's arm equals the better arm (ties count) | 15 of 17 | 16 of 17 |
| Mean success: always flat / rule / better arm | 0.37 / 0.55 / 0.55 | 0.42 / 0.56 / 0.57 |
| django advantage | +0.188 | 0.000 |
| sympy advantage | +0.270 | +0.030 |
| astropy advantage | +0.421 | +0.171 |
| kubernetes advantage | +0.367 | +0.333 |
| sqlglot advantage | -0.125 | 0.000 |

The other twelve corpora change by at most 0.03.

Prospective study, native directories minus flat manifest (paired difference, 95% interval):

| Cell | scored | credited |
|---|---|---|
| SymPy, R=5 | +0.34 [+0.22, +0.48] | +0.10 [-0.02, +0.22] |
| SymPy, R=10 | +0.32 [+0.20, +0.46] | +0.12 [0.00, +0.24] |
| Astropy, R=5 | +0.63 [+0.42, +0.84] | +0.05 [-0.16, +0.26] |
| Astropy, R=10 | +0.58 [+0.37, +0.79] | +0.05 [-0.11, +0.26] |

- Path-contiguous partitions minus flat, credited: negative in all 32 cells (-0.47 to
  -0.04); 15 intervals lie below zero (6 SymPy, 9 Astropy).
- Fixed rule agrees with the +0.10 criterion in 13 of 36 boundary cells scored and 22 of 36
  credited.
- Historical display at R=10: flat and native tie when credited (SymPy 30/50 and 30/50;
  Astropy 15/19 and 15/19).
- NFCorpus: no ungrounded answer names a relevant document; every number is unchanged.
- Gold-holding shard read (R=10, complete display, `relevant_shard_read` in the run events):
  on path-contiguous partitions 256 failures precede any paid read of a gold-holding shard
  and 5 follow one on SymPy (78 and 0 on Astropy); on native directories 7 and 12 on SymPy,
  0 and 3 on Astropy. The flag records a paid read of a shard that holds a gold path; it
  does not show that the gold entry was reached.
- Query-cue split (exploratory, unadjusted; `query_cues` and `by_query_cue` in the report):
  18 of the 69 code queries contain a gold path (12) or its dotted module path (6 more).
  Of the 199 ungrounded gold answers, 77 come from queries with the path and 34 from
  queries with the module path. Native minus flat on queries with neither cue: SymPy
  (n=40) scored +0.325 at both budgets, credited +0.150 [+0.025, +0.275] at R=5 and +0.175
  [+0.050, +0.325] at R=10; Astropy (n=11) scored +0.545 and +0.455, credited 0.000 at both
  budgets ([-0.364, +0.364] and [-0.273, +0.273]). On queries with a cue: SymPy (n=10)
  credited -0.100 [-0.300, 0.000]; Astropy (n=8) credited +0.125 [0.000, +0.375]. The
  intervals are pointwise and unadjusted, the strata are small and were chosen after the
  outcomes were seen, and the 199 episodes come from 47 distinct queries. The split shows
  which queries carry a literal cue; it does not show that the agent used it.
- gpt-5 (`gpt5_capability_traces`): the 17-corpus gpt-5 runs retain summaries only and
  cannot be recounted. The capability-curve traces (R=10, three runs per query) can:
  flat versus directory success is 3/84 versus 72/84 scored and 37/84 versus 72/84 credited
  on React, 65/72 versus 46/72 scored and 72/72 versus 72/72 credited on Django, and 15/90
  versus 70/90 scored and 64/90 versus 77/90 credited on Kubernetes.

Read-budget use:

- Original traces, flat arm: 19 of 2,742 episodes use the whole read budget; 1,770 end with
  a wrong answer. Sharded arm: 3 of 2,742 use the whole budget.
- Prospective flat cells: 2 of 450 SymPy episodes and 0 of 171 Astropy episodes use the whole
  budget. NFCorpus flat: 38 of 323.

`report.json` holds every cell, contrast and per-corpus figure.

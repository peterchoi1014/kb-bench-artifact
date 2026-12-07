# Prospective revision runs - EDBT paper 132

Status on 2026-12-05. Every run here was made under freeze commit
`8530b8a49f4afde8c481d14f99ed19c5565d13e3`, which contains the protocol
`results/PREREG-edbt-revision-2026-12.md`, the runner, the analysis, the prompts and the
gold. The runner refuses to start unless the working bytes of those files equal the commit.

## Runs

| Folder | Corpus | Policy | Suites | Episodes | Model requests |
|---|---|---|---|---:|---:|
| `sympy-trapi` | SymPy, 50 queries | GPT-4.1 agent | boundary, controls, descriptions, visibility | 2,450 of 2,450 | 14,928 (2,960 retries) |
| `astropy-trapi` | Astropy, 19 queries | GPT-4.1 agent | boundary, controls, descriptions, visibility | 931 of 931 | 5,183 (914 retries) |
| `sympy-lexical` | SymPy | lexical router | boundary, controls, descriptions | 2,150 of 2,150 | none |
| `sympy-oracle` | SymPy | oracle router | boundary, controls, descriptions | 2,150 of 2,150 | none |
| `astropy-lexical` | Astropy | lexical router | boundary, controls, descriptions | 817 of 817 | none |
| `astropy-oracle` | Astropy | oracle router | boundary, controls, descriptions | 817 of 817 | none |
| `nfcorpus-lexical` | BEIR NFCorpus, 323 queries | lexical router | unstructured | 1,292 of 1,292 | none |
| `nfcorpus-oracle` | BEIR NFCorpus | oracle router | unstructured | 1,292 of 1,292 | none |
| `nfcorpus-trapi-2` | BEIR NFCorpus | GPT-4.1 agent | unstructured | 1,292 of 1,292 | 14,875 (2,257 retries) |
| `stopped/nfcorpus-trapi` | BEIR NFCorpus | GPT-4.1 agent | unstructured | 184 of 1,292, interrupted | 1,904 (684 retries) |

The served model on every agent run is `gpt-4.1-2025-04-14`. Source pins are in each
receipt (`source_pin`): SymPy `a36caf5c74fe...`, Astropy `b16c7d12ccbc...`, and the
NFCorpus `corpus.jsonl` hash.

The NFCorpus agent run is `nfcorpus-trapi-2`. Its first attempt is kept under
`stopped/`: the operator interrupted it after 184 episodes, all in the flat-manifest cell,
because retries from rate limiting projected its request use to its ceiling of 15,816. The
runner cannot resume, so the attempt was stopped and started again in a new directory. A
stopped run has no analysis: the analysis refuses a partial query grid. Its episodes are
not used in any reported number.

## Files

- `events.jsonl`: the run's event log, copied byte for byte. It records every world, every
  episode start, every model prompt hash and reply, and every outcome with its trace.
- `receipt.json`: the run receipt with four machine-specific fields normalized (`source`,
  `gold`, `machine`, and the model endpoint and scope under `trapi`). Every field the
  analysis reads is unchanged.
- `analysis.json`: the output of `kb_bench.revision_analysis` on the packaged copy. The
  packaging script (`artifact/package_revision_runs.py`) compares its per-cell and paired
  results with the analysis of the original run directory and refuses a copy that differs.
- `ORIGINAL-SHA256.txt`: SHA-256 of each original `receipt.json` and `events.jsonl`.

## Reproduce the reported numbers

From the repository root, with Python 3.12 or later:

```bash
python3.12 -m kb_bench.revision_analysis results/edbt-revision-runs/sympy-trapi
python3.12 kb_bench/revision_report/control_table.py \
  --run SymPy=results/edbt-revision-runs/sympy-trapi/analysis.json \
  --run Astropy=results/edbt-revision-runs/astropy-trapi/analysis.json \
  --out /tmp/revision-controls.tex
python3.12 kb_bench/revision_report/boundary_figure.py \
  --run SymPy=results/edbt-revision-runs/sympy-trapi/analysis.json \
  --run Astropy=results/edbt-revision-runs/astropy-trapi/analysis.json \
  --out /tmp/revision-boundary.pdf
```

The first command recomputes a run's cells and paired contrasts from its events. The second
writes the paper's control table; the third draws the boundary figure and needs matplotlib.
Running an agent suite again needs the pinned corpora, the model deployment and a request
budget, and gives a new measurement.

## Reading limits

- Intervals are query-paired 95% bootstrap intervals with a fixed seed, pointwise and
  unadjusted. Contrasts that share a reference cell are dependent.
- Lexical and oracle runs separate access overhead from routing errors. They do not test
  the agent decision rule.
- Preparation timings in the world events come from one machine with uncontrolled OS cache.
- The study covers two code corpora, one document collection and one model for the agent
  suites.

## Model requests

The author approved 45,000 requests for the whole matrix. Used: one availability probe,
5,183 (Astropy), 14,928 (SymPy), 1,904 (stopped NFCorpus attempt) and 14,875 (NFCorpus),
36,891 in total.

# Independent file labeling — EDBT paper 132

**Operator only.** This kit supports the revision response to M3 and R1 O3/RR3.
One independent human provides agreement-to-author evidence against the frozen
single-author benchmark. Human–human inter-annotator agreement (IAA) requires a
second independently collected submission. No human labels are included here.

**Model-judge submissions.** For this revision the author chose a model judge in
place of a human labeler. Score such submissions with
`agreement.py --annotator-kind model-judge` and replay them with
`sensitivity.py --labels-kind model-judge`; reports then carry `model_judge_*`
keys. Report them as model-judge agreement with the frozen author labels. They
are separate from human agreement evidence, which this kit still collects the
same way if a human labels later.

## 1. Generate and distribute the blind handoff

From the repository root:

```bash
# Regenerate the versioned blank CSVs.
python3 -B kb_bench/human_eval/make_worksheet.py

# Standalone handoff; the destination must be a new directory.
python3 -B kb_bench/human_eval/make_worksheet.py --handoff-dir /path/to/blank-handoff
```

Give each labeler only the generated directory: ten blank CSVs,
`LABELER-INSTRUCTIONS.md`, and `SOURCES.md` (repository trees at exact commits).
Keep the benchmark checkout, this README, gold, query metadata, results, and
other submissions private. Each labeler gets the same blank materials and works
independently. The single- and multi-target worksheets are separate so a labeler
knows whether to select one file or a set; the multi-target sheet gives no
per-query target counts. Corpus and query coverage:

| Corpus (CLI ID) | Single | Multi | Source commit |
|---|---:|---:|---|
| React (`react`) | 28 | 24 | `ad78e251e2f64638a326c038fe130b5ed00a2726` |
| Django (`django`) | 24 | 24 | `879e5d587b84e6fc961829611999431778eb9f6a` |
| Kubernetes (`kubernetes`) | 30 | 24 | `3f7a50f38688eb332e2a1b013678c6435d539ae6` |
| GitHub Docs (`githubdocs`) | 24 | 24 | `6bbac12f692331057f64881bba6232c15e1e1fe8` |
| HugoDocs (`hugodocs`) | 24 | 24 | `edc02f64025ced707dd49b9d33567bb8acb1045b` |
| **Total** | **130** | **120** | **250 queries** |

## 2. Archive raw submissions and score

Keep the returned CSVs unchanged in private storage, with labeler IDs and dates
recorded separately. Resolve format errors by asking the labeler to correct their
submission before seeing any comparison; retain the original. Never fill gaps.
Run per corpus and worksheet type:

```bash
# One independent labeler; single-target is the default.
python3 -B kb_bench/human_eval/agreement.py --corpus react --labeled labelerA-react.csv

# Multi-target with optional second independent submission; JSON for private analysis.
python3 -B kb_bench/human_eval/agreement.py --corpus react --query-set multi \
    --labeled labelerA-react-multi.csv --labeled2 labelerB-react-multi.csv --json
```

The scorer reads both inputs before emitting a report. A worksheet must include
every expected ID exactly once, with a complete answer. A legacy single-target
CSV with `id,answer_file_path` and optional extra columns still works. If it has
a `query` column, its text must match the study's original prompt. Paths are
case-sensitive; the parser checks format and cardinality. The operator should
verify that submitted paths exist as files in the pinned source tree; no network
access or source checkout is required by the scorer.

A multi-target response may contain one file if that is the labeler's independent
judgment. `NO_RELEVANT_FILE` records an explicit empty relevant set for either
worksheet type; blank responses remain incomplete. Never force a labeler to
match the original author's target count.

- **Exact-set agreement** is the fraction of queries whose selections are
  identical (same file for single-target), with a 95% Wilson interval.
  Multi-target order is immaterial.
- **Jaccard overlap** is `|left ∩ right| / |left ∪ right|`, reported per query and
  averaged equally over queries. Each disagreement identifies the query and both
  file sets. JSON includes both sets for all queries and lists disagreement IDs.
  Two explicit empty selections have Jaccard agreement 1.
- **Agreement to frozen author** also reports micro precision and recall:
  total shared `(query, path)` pairs divided by total human pairs and total
  author pairs, respectively. Counts accompany the rates.
  If a human selects no files across the whole worksheet, precision is defined
  as 0 and the zero selection count remains explicit.
- **Human–human IAA** is a direct, symmetric comparison of the two human file
  sets, with exact-set agreement and overlap. Two different selections can both
  disagree with the author. A binary agreement score based on author correctness
  would miss that difference; the scorer does not compute one.

Report counts and metrics by corpus and query type from the unadjudicated
files. Name the comparison explicitly and keep any model-judge results separate.
If only one independent human submits, report agreement to the frozen author.
Synthetic fixtures are for tool verification only and carry no empirical evidence.

## 3. Record adjudication separately

After freezing raw submissions and saving the initial comparisons, copy
`ADJUDICATION-TEMPLATE.csv` to private storage. For each reviewed disagreement,
record the corpus, worksheet type, query ID, comparison, decision (including
unresolved cases), any adjudicated paths, rationale, adjudicator, and date.
Preserve the raw submissions, original reports, and frozen gold. Any follow-on
analysis using adjudicated labels should be identified separately.

## Self-tests

```bash
python3 -B kb_bench/human_eval/make_worksheet.py --self-test
python3 -B kb_bench/human_eval/agreement.py --self-test
```

## 4. Replay single-answer localization with alternate file labels

Run once per corpus, archived trace and label submission. Keep the unmodified
human submission and any adjudication log separately. To use adjudicated labels,
prepare a complete worksheet-shaped CSV of the final decisions and use
`--labels-kind adjudicated`. The disagreement-only adjudication template is
insufficient. Use `--labels-kind human` for the raw human submission and
`--labels-kind fixture` for synthetic data; fixtures carry no empirical evidence.

```bash
python3 -B -m kb_bench.human_eval.sensitivity --self-test

python3 -B -m kb_bench.human_eval.sensitivity \
    --corpus django --labeled /private/labelerA-django.csv --labels-kind human \
    --labels-commit 879e5d587b84e6fc961829611999431778eb9f6a \
    --trace /private/archived-traces.jsonl --trace-receipt /private/trace-receipt.json
```

- **Labels:** UTF-8 CSV with `id,query,answer_file_path` and optional other
  columns. Include every single-target worksheet query exactly once, with its
  exact ID and text. A cell can hold one path, a semicolon-separated set of
  repository-relative paths, or `NO_RELEVANT_FILE` for an explicit empty set.
  Blank cells fail validation. `--labels-commit` is the actual snapshot used to
  collect these labels; it must equal the worksheet's full pin.
- **Trace:** the historical LLM agent episode JSONL shape used by
  `agent_llm_v2.py` and its v3/v4 callers. It includes `model`, `revision`,
  `manifest_style`, `mode`, `policy` (`llm`), `budget`, `qid`, `query`, `gold`,
  `success`, `reads`, `answer`, `n_steps` and `trace` (action, cost, cumulative
  reads, environment note). An archived repeat may also include `run_index`.
  The terminal environment note distinguishes a grounded wrong answer from an
  ungrounded guess. A matching path alone is insufficient. Every declared group
  must have the complete QID roster. Summary CSVs, event streams and logs with
  missing terminal evidence are unsupported.
- **Trace receipt:** supply a separate JSON object, backed by verified run
  records. Fields: `trace_sha256` (SHA-256 of exact JSONL bytes), `source_repo`
  (e.g. `django/django`), `source_commit` (the archived checkout's full pin),
  `source_evidence` (where that checkout identity was recorded), and `groups`
  (array of objects with `model`, `revision`, `manifest_style`, `mode`, `budget`,
  and `run_index` when present). Enumerate the expected groups from the run
  record, including repeats. Do not derive the roster from a possibly partial
  JSONL. Many historical rows record a model revision and gold paths but no
  source commit. A gold pin, repo path, or matching query text alone cannot
  identify the checkout. If the run record cannot establish the trace source
  pin, skip that archive. The CLI checks that the attested source pin matches
  the worksheet and any source fields in the rows; it cannot re-verify the
  old checkout. It rejects source or hash mismatches.
- **Candidate coverage (optional):** if a run record establishes the original
  candidate index, add `candidate_index_sha256` to the receipt and supply
  `--candidate-index /private/original-index.json`. The index JSON must contain
  a `file_to_shard` path-to-shard mapping. The report lists any labels outside
  that index; those labels remain in the file sets and scoring. Without an
  attested index, candidate coverage is `unknown`. A current checkout or an
  equal file count alone cannot identify the original index.

The CLI writes JSON to stdout only after validation. It reports original and
alternate success counts and rates, both directions of paired flips by QID,
and a fixed-seed, query-paired 95% bootstrap interval for alternate minus
original success per model/revision/mode/read budget and archival repeat. The
interval describes query variation within each group. It has no family-wise
adjustment and does not measure variation across labelers. The report includes
SHA-256 hashes of the label CSV, trace, receipt, a canonical gold projection,
and the index if supplied. Keep the report private alongside the raw inputs.

This is bounded single-answer localization sensitivity. It does not measure
full relevance recall, reanalyze the which-key routing tax, or estimate
human–human IAA. No model is run and no gold, trace or label file is changed.
Human integration remains pending until the labels and trace provenance arrive.

# Model-judge relabeling of the custom gold — EDBT paper 132 revision

Collected and scored 2026-12-04. This is model agreement with the single author's
labels. One human annotator later relabeled the multi-target queries
(`../edbt-revision-human-annotator/`, with its provenance limits); there is no second human
and no adjudication, so the reviewers' request for inter-annotator agreement (M3; R1 O3/RR3)
is met only in part.

## Design

- Annotator: the `ultrabrain` agent configuration, `github-copilot/gpt-6-astra`
  at maximum reasoning. The evaluated agent in the paper is GPT-4.1.
- Scope: 250 queries on React, Django, Kubernetes, GitHub Docs, and HugoDocs
  (130 single-target, 120 multi-target), the blank worksheets in
  `kb_bench/human_eval/worksheets/`.
- One judge instance per worksheet. Each received the blank worksheet,
  `LABELER-INSTRUCTIONS.md`, and the pinned source snapshot, and was told to read
  nothing else. `judge-prompt-example.txt` is the React single-target prompt; the
  other nine differ only in corpus, worksheet, and row count.
- Blindness was set by instruction and checked from the session logs
  (`independence-audit.json`); there was no technical barrier.
- Raw worksheets were validated and hashed before any comparison
  (`intake-report.json`, `submissions.sha256`, `PRE-SCORING-HASHES.txt`). The
  hashes of the protocol, scorer, and gold files in that record must equal the
  bytes in the freeze commit. Machine-specific path prefixes in these records, the
  receipts, and the prompt example were rewritten to repository-relative paths or
  `<scratch>/`; no other content changed. The replay reports here were regenerated
  from the rewritten receipts and have the same per-group results and the same
  label and trace hashes as the first run.

## Results (unadjudicated)

| Corpus | Single: identical file | Multi: identical set | Multi: mean Jaccard | Multi: precision / recall vs author |
|---|---:|---:|---:|---:|
| React | 27/28 | 7/24 | 0.656 | 0.609 / 0.918 |
| Django | 24/24 | 7/24 | 0.717 | 0.789 / 0.845 |
| Kubernetes | 30/30 | 3/24 | 0.426 | 0.482 / 0.586 |
| GitHub Docs | 23/24 | 12/24 | 0.774 | 0.861 / 0.839 |
| HugoDocs | 23/24 | 8/24 | 0.716 | 0.882 / 0.750 |
| **Pooled** | **127/130** (97.7%, Wilson 95% CI 93.4–99.2) | **37/120** (30.8%, CI 23.3–39.6) | **0.658** | **0.725 / 0.790** |

`SUMMARY.json` holds these numbers; `agreement/` holds the per-worksheet reports
with both file sets for every query.

How the 120 multi-target sets differ (judge relative to author):

| Corpus | Identical | Judge strict superset | Judge strict subset | Partial overlap | Disjoint | Mean files: judge / author |
|---|---:|---:|---:|---:|---:|---:|
| React | 7 | 12 | 1 | 4 | 0 | 3.83 / 2.54 |
| Django | 7 | 6 | 6 | 5 | 0 | 3.17 / 2.96 |
| Kubernetes | 3 | 1 | 4 | 16 | 0 | 3.54 / 2.92 |
| GitHub Docs | 12 | 1 | 2 | 9 | 0 | 4.79 / 4.92 |
| HugoDocs | 8 | 2 | 9 | 4 | 1 | 2.83 / 3.33 |
| **Pooled** | **37** | **22** | **22** | **38** | **1** | |

The two label sets share at least one file on 119 of 120 queries. The custom
multi-target sets feed the which-key analyses (`kb_bench/predictor.py`,
`fourth_corpus_hugodocs.py`, `fifth_corpus_githubdocs.py`).

Which-key rescoring (added 2026-12-06, exploratory, outside the frozen protocol):
`whichkey-rescore/` recomputes the which-key development table with the judge's
multi-target sets on the five custom corpora, using the frozen shard maps and the
unchanged scoring code. The original labels reproduce the paper's table first. With
the judge's sets, the raw probe pick and the corrected pick each equal the oracle
key on 7 of 9 development corpora (8 of 9 and 9 of 9 with the author's labels).

| Corpus | Raw pick | Corrected pick | Oracle key | Regret, raw / corrected (points) |
|---|---|---|---|---|
| React | semantic | semantic | semantic | 0 / 0 |
| Django | lexical | directory (was lexical) | lexical | 0 / 0.14 |
| Kubernetes | directory | directory | semantic (was directory) | 0.47 / 0.47 |
| GitHub Docs | lexical | directory | directory | 5.07 / 0 |
| HugoDocs | lexical | lexical | lexical | 0 / 0 |

The other four development corpora use external single-target gold and are
unchanged. On Kubernetes the three keys' measured taxes lie within 1.2 points under
the judge's sets. `whichkey-rescore/NOTES.md` gives every value;
`whichkey-judge-rescore.json` is a packaged copy (see its `packaging` field).

Check it from the repository or archive root:

```bash
python3 -B results/edbt-revision-model-judge/whichkey-rescore/verify.py
```

It recomputes every cell, pick, regret and count from the saved per-query
measurements and checks the author gold, the judge worksheets and the frozen shard
maps shipped here against the report (prints `PACKAGED_VERIFIED`, then
`PACKAGED_VERIFIED_JUDGE2` for the second judge's report in `judge-2/` and
`PACKAGED_VERIFIED_HUMAN` for the human annotator's report). It does not
regenerate the rankings: `prepare_judge.py`, `run_stage.py`, `measure.py` and
`assemble.py` need the pinned corpus snapshots, the embedding model at the revision
recorded in the report, and the source run's workspace files, which are not shipped.
It also checks the four carried-forward corpora's 36 cells against
`kb_bench/data/whichkey-widened.csv` and the original-label counts (8/9 and 9/9). The report's `verification` block records the original run on the
source machine: `measurement_passed` is true, and `passed` is false because
unrelated files were added to the source repository during that run (`NOTES.md`).

Replay: `sensitivity/` re-scores 1,080 archived agent episodes (40 groups) on
React, Django, and Kubernetes with the judge's single-target labels. No episode
changes outcome. GitHub Docs and HugoDocs have no replay: the GitHub Docs run
record omits its checkout commit and no HugoDocs agent trace is archived
(`receipts/PROVENANCE.md`). The replay covers single-target localization only;
the which-key rescoring above covers the multi-target sets. The oracle read-cost
illustrations that use multi-target sets were not recomputed.

## Second model judge

`judge-2/` holds a second model annotator's relabeling of the five multi-target
worksheets (GPT-6.2 Astra, the same model family as the judge above; restrictions by
instruction only, transcripts not audited). It is identical to the author on 32 of 120
sets (mean Jaccard 0.643) and to the first judge on 84 of 120 (0.900). With its sets
the which-key development counts are 8 of 9 (raw) and 9 of 9 (corrected), against 7 of
9 each with the first judge's sets: the counts depend on the label set on two corpora
whose keys are near-ties (Django, Kubernetes). `judge-2/README.md` gives the tables,
the provenance and its limits.

## Human annotator

`../edbt-revision-human-annotator/` holds one person's relabeling of the same five
worksheets. The author reports a colleague outside the project working by hand for 1 to
2.5 hours; the submission carried no record of the session. The sets are identical to
the author's on 50 of 120 queries (mean Jaccard 0.732) and overlap the two judges' at
0.818 and 0.783. With them the which-key development counts are 8 of 9 and 9 of 9.

## Reproduce

From the repository root, per corpus and query set:

```bash
python3 -B kb_bench/human_eval/agreement.py --corpus react --query-set multi \
    --labeled results/edbt-revision-model-judge/submissions/react-multitarget-queries.csv \
    --annotator-kind model-judge --json

python3 -B -m kb_bench.human_eval.sensitivity --corpus react \
    --labeled results/edbt-revision-model-judge/submissions/react-queries.csv \
    --labels-kind model-judge --labels-commit ad78e251e2f64638a326c038fe130b5ed00a2726 \
    --trace results/agent-trace-llm-v3-traces.jsonl \
    --trace-receipt results/edbt-revision-model-judge/receipts/agent-trace-llm-v3-receipt.json
```

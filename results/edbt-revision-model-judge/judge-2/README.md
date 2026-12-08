# Second model judge: multi-target worksheets (EDBT paper 132 revision)

Labeled 2026-12-07, scored 2026-12-08. A second model annotator relabeled the five
multi-target worksheets (120 queries on React, Django, Kubernetes, GitHub Docs, and
HugoDocs). This is model agreement. No independent human relabeled these queries, so
the reviewers' request for independent human agreement (M3; R1 O3/RR3) stays open.

## Provenance

- Annotator: GPT-6.2 Astra (`github-copilot/gpt-6.2-astra`) at maximum reasoning, five
  workers, one per worksheet, each in its own context. The first judge was
  `github-copilot/gpt-6-astra`. The two judges are the same model family, so their
  agreement with each other is not an independent check of either.
- The labels arrived as a package prepared outside this repository. `provenance/`
  holds that package's own description (`PACKAGE-README.md`, `manifest.json`), the
  brief every worker received (`labeler-brief.md`), and every worker's closing report
  (`worker-reports.md`), unchanged.
- The workers were told to use only the instructions, their own worksheet, and their
  own pinned source tree, and to avoid answer keys, benchmark output, earlier
  labeling, and the web. These limits were instructions. No sandbox enforced them and
  the transcripts were not audited; the first judge's session logs were audited
  (`../independence-audit.json`). The labeling took place after the revision artifact,
  which contains the author's labels and the first judge's worksheets, had been
  published.
- The blank worksheets are byte-identical to the ones the first judge received
  (`kb_bench/human_eval/worksheets/*-multitarget-queries.csv`).
- Intake before any comparison: `intake-report.json` (header, ids and query text
  unchanged, no blank answer, every path present in the pinned snapshot),
  `submissions.sha256`, and `PRE-SCORING-HASHES.txt` (recorded
  2026-12-08T01:18:14Z).

## Results (unadjudicated)

Identical file sets and mean Jaccard overlap, 24 queries per corpus:

| Corpus | Judge 2 vs author | Judge 1 vs author | Judge 2 vs judge 1 |
|---|---:|---:|---:|
| React | 5/24, 0.607 | 7/24, 0.656 | 15/24, 0.889 |
| Django | 6/24, 0.702 | 7/24, 0.717 | 17/24, 0.903 |
| Kubernetes | 3/24, 0.449 | 3/24, 0.426 | 16/24, 0.895 |
| GitHub Docs | 12/24, 0.780 | 12/24, 0.774 | 16/24, 0.879 |
| HugoDocs | 6/24, 0.674 | 8/24, 0.716 | 20/24, 0.931 |
| **Pooled** | **32/120** (26.7%, Wilson 95% CI 19.6-35.2), **0.643** | **37/120** (30.8%, CI 23.3-39.6), **0.658** | **84/120** (70.0%, CI 61.3-77.5), **0.900** |

Judge 2 selected 424 paths and the author 400; 310 are shared (precision 0.731, recall
0.775 against the author). The two judges share 403 of their 424 and 436 paths.

Per query, over the 120 queries: all three sets identical on 29; both judges identical
and the author different on 55; judge 2 identical to the author only on 3; judge 1
identical to the author only on 8; all three different on 25. All three share at least
one file on 119.

Which-key development table, recomputed with each label set (same scoring code,
pinned snapshots, frozen shard maps and embedding cache; only the multi-target sets of
the five custom corpora change; the other four corpora are carried forward):

| Labels | Raw pick equals oracle | Corrected pick equals oracle |
|---|---:|---:|
| Author | 8/9 | 9/9 |
| Judge 1 | 7/9 | 7/9 |
| Judge 2 | 8/9 | 9/9 |

| Corpus | Judge 2 raw pick | Corrected pick | Oracle key | Regret, raw / corrected (points) |
|---|---|---|---|---|
| React | semantic | semantic | semantic | 0 / 0 |
| Django | directory (author run: lexical) | directory (lexical) | directory (lexical) | 0 / 0 |
| Kubernetes | directory | directory | directory | 0 / 0 |
| GitHub Docs | lexical | directory | directory | 4.93 / 0 |
| HugoDocs | lexical | lexical | lexical | 0 / 0 |

Judge 2 reaches the author's counts with a different Django key: under its sets the
directory key has the lowest predicted and the lowest measured tax, where the author's
and judge 1's sets make lexical the oracle key. On Kubernetes the three keys' measured
taxes lie within 1.8 points under judge 2's sets (within 1.2 under judge 1's, whose
oracle key is semantic). One Kubernetes query names a path outside the loaded corpus
(`mt-k8s-01`); it stays in the recall denominator, as for judge 1.

What this supports: the development counts depend on the label set on two corpora whose
keys are near-ties (Django, Kubernetes). What it does not support: a claim about which
label set is right, or about human agreement. The disagreement between the judges and
the author is unadjudicated.

## Files

- `submissions/`: the five completed worksheets as received.
- `agreement/`: one report per corpus from `kb_bench/human_eval/agreement.py`, with
  judge 2 as the first submission and judge 1 as the second (`model_judge_a_vs_author`,
  `model_judge_b_vs_author`, `model_judge_pair_agreement`, both file sets per query).
- `SUMMARY.json`: the pooled numbers above.
- `whichkey-judge2-rescore.json`: the which-key runs in the format of
  `../whichkey-rescore/whichkey-judge-rescore.json` (see its `packaging` field). The
  measurement script was byte-identical to `../whichkey-rescore/measure.py`; the gold
  preparation differed from `../whichkey-rescore/prepare_judge.py` only in the
  worksheet folder it read and the label-source string it wrote. The original-label
  runs are the first rescoring's runs, unchanged.

## Check and reproduce

From the repository or archive root:

```bash
python3 -B results/edbt-revision-model-judge/whichkey-rescore/verify.py

python3 -B kb_bench/human_eval/agreement.py --corpus react --query-set multi \
    --labeled results/edbt-revision-model-judge/judge-2/submissions/react-multitarget-queries.csv \
    --labeled2 results/edbt-revision-model-judge/submissions/react-multitarget-queries.csv \
    --annotator-kind model-judge --json
```

The verifier prints `PACKAGED_VERIFIED_JUDGE2` after recomputing every cell, pick,
regret and count of this report from its per-query measurements and checking the
author gold, these worksheets and the frozen maps against it. Regenerating the
rankings needs the pinned corpus snapshots and the embedding model, which are not
shipped.

# Human annotator: multi-target worksheets (EDBT paper 132 revision)

Received and scored 2026-12-08. One person relabeled the five multi-target worksheets
(120 queries on React, Django, Kubernetes, GitHub Docs, and HugoDocs). This is agreement
of one annotator with the author's labels. There is no second human annotator and no
adjudication, so it is not an inter-annotator agreement study (M3; R1 O3/RR3).

## Provenance and its limits

What the author reports about the labeling:

- The annotator is a colleague of the author who is not on the project, and stays
  anonymous.
- They worked by hand, with no model help.
- They spent between 1 and 2.5 hours on the 120 queries (about 30 to 75 seconds per
  query).
- They had the kit (the five blank worksheets, `LABELER-INSTRUCTIONS.md`, and the links
  to the pinned snapshots) and nothing else from this work.

What the submission itself shows:

- It arrived as a zip holding the five completed worksheets and no other file. It
  carries no statement of who filled them in, no log, and no timing record.
- The kit was generated on 2026-12-07 at 15:18 PST. The five worksheets were last saved
  on 2026-12-07 between 17:57 and 17:58 PST.
- The revision artifact that contains the author's labels and the first model judge's
  worksheets had been public since 2026-12-07 12:37 PST. The instructions tell the
  labeler to avoid answer keys and benchmark output; nothing enforced that, and no
  session was audited.

Nothing in this folder verifies the reported provenance. Read the results with that
limit. The blank worksheets are byte-identical to the ones both model judges received
(`kb_bench/human_eval/worksheets/*-multitarget-queries.csv`).

Intake before any comparison: `intake-report.json` (header, ids and query text
unchanged, no blank answer, every one of the 427 paths present in its pinned snapshot),
`submissions.sha256`, and `PRE-SCORING-HASHES.txt` (recorded 2026-12-08T02:15:38Z).

## Results (unadjudicated)

Identical file sets and mean Jaccard overlap, 24 queries per corpus:

| Corpus | Annotator vs author | Annotator vs judge 1 | Annotator vs judge 2 |
|---|---:|---:|---:|
| React | 16/24, 0.850 | 8/24, 0.749 | 8/24, 0.712 |
| Django | 8/24, 0.734 | 15/24, 0.897 | 13/24, 0.864 |
| Kubernetes | 3/24, 0.481 | 8/24, 0.728 | 8/24, 0.725 |
| GitHub Docs | 13/24, 0.835 | 15/24, 0.889 | 10/24, 0.822 |
| HugoDocs | 10/24, 0.760 | 13/24, 0.829 | 12/24, 0.791 |
| **Pooled** | **50/120** (41.7%, Wilson 95% CI 33.2-50.6), **0.732** | **59/120** (49.2%, CI 40.4-58.0), **0.818** | **51/120** (42.5%, CI 34.0-51.4), **0.783** |

The annotator selected 427 paths and the author 400; 334 are shared (precision 0.782,
recall 0.835 against the author). For comparison, the two model judges are identical
to the author on 37 and 32 of 120 sets (Jaccard 0.658 and 0.643).

Per query, over the 120 queries: the annotator's set is identical to the author's and
both judges' on 24; to the author's only on 17; to the author's and one judge's on 9;
to both judges' and not the author's on 21; to one judge's only on 11; to none on 38.

Which-key development table, recomputed with each label set (same scoring code, pinned
snapshots, frozen shard maps and embedding cache; only the multi-target sets of the
five custom corpora change; the other four corpora are carried forward):

| Labels | Raw pick equals oracle | Corrected pick equals oracle |
|---|---:|---:|
| Author | 8/9 | 9/9 |
| Model judge 1 | 7/9 | 7/9 |
| Model judge 2 | 8/9 | 9/9 |
| Human annotator | 8/9 | 9/9 |

| Corpus | Raw pick | Corrected pick | Oracle key | Regret, raw / corrected (points) |
|---|---|---|---|---|
| React | semantic | semantic | semantic | 0 / 0 |
| Django | directory (author run: lexical) | directory (lexical) | directory (lexical) | 0 / 0 |
| Kubernetes | directory | directory | directory | 0 / 0 |
| GitHub Docs | lexical | directory | directory | 4.54 / 0 |
| HugoDocs | lexical | lexical | lexical | 0 / 0 |

As under the second model judge, Django's lowest-tax key is directory with these sets
and lexical with the author's. On Kubernetes the measured taxes are 1.81, 5.93 and 8.15
points for directory, semantic and lexical, a spread close to the author run's.

What this supports: one more label set under which the development counts are 8/9 and
9/9, and a measure of how far a person's file sets differ from the author's on these
queries. What it does not support: human-human agreement, a claim about which label
set is right, or any statement that depends on the reported provenance being checked.

## Files

- `submissions/`: the five completed worksheets as received.
- `agreement/`: one report per corpus from `kb_bench/human_eval/agreement.py` in its
  default (human) mode: `human_a_vs_author`, with both file sets per query.
  `human_human_iaa` is null because there is one annotator.
- `compare_with_judges.py`: compares these worksheets with the author gold and with
  both model judges' worksheets, using the scorer's own parsing and set comparison.
  It prints the `agreement` block of `SUMMARY.json`.
- `SUMMARY.json`: the provenance as stated above, the pooled and per-corpus numbers,
  and the which-key counts.
- `whichkey-human-rescore.json`: the which-key runs in the format of
  `../edbt-revision-model-judge/whichkey-rescore/whichkey-judge-rescore.json` (see its
  `packaging` and `method` fields; the key `judge_run` is that format's name for the
  alternate-label run).

## Check and reproduce

From the repository or archive root:

```bash
python3 -B results/edbt-revision-model-judge/whichkey-rescore/verify.py
python3 -B results/edbt-revision-human-annotator/compare_with_judges.py

python3 -B kb_bench/human_eval/agreement.py --corpus react --query-set multi \
    --labeled results/edbt-revision-human-annotator/submissions/react-multitarget-queries.csv --json
```

The verifier prints `PACKAGED_VERIFIED_HUMAN` after recomputing every cell, pick,
regret and count of this folder's which-key report from its per-query measurements and
checking the author gold, these worksheets and the frozen maps against it. Regenerating
the rankings needs the pinned corpus snapshots and the embedding model, which are not
shipped.

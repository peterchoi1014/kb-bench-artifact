# Completed multitarget worksheets: model labeler (ultrabrain)

Return package for the kit `handoff-20261207-multitarget` (paper132, multitarget
file selection). Labeled on 2026-12-07 between 16:08 and 16:20 PST. All 120 rows
are filled.

## Contents

| File | What it is |
|---|---|
| `react-multitarget-queries.csv` | Completed worksheet, 24 rows |
| `django-multitarget-queries.csv` | Completed worksheet, 24 rows |
| `kubernetes-multitarget-queries.csv` | Completed worksheet, 24 rows |
| `githubdocs-multitarget-queries.csv` | Completed worksheet, 24 rows |
| `hugodocs-multitarget-queries.csv` | Completed worksheet, 24 rows |
| `manifest.json` | Machine-readable checksums, counts, and flagged row ids |
| `labeler-brief.md` | The brief each worker received, with the per-worksheet differences |
| `worker-reports.md` | Each worker's closing report, verbatim |
| `README.md` | This file |

## Labeler

- **Type:** model annotator. The kit's instructions ask labelers to avoid
  automated answer suggestions, so count these labels as one model annotator
  when computing agreement or describing the labeling in the paper.
- **Model:** GPT-6.2 Astra (`github-copilot/gpt-6.2-astra`), maximum reasoning
  setting, reached through the `ultrabrain` task category.
- **Setup:** five workers, one per worksheet, run in parallel. Each worker had
  its own context and no channel to the others.
- **Allowed inputs:** `LABELER-INSTRUCTIONS.md`, the worker's own worksheet, and
  the worker's own pinned source tree.
- **Ruled out in the brief:** web search, web fetch, hosted documentation sites,
  answer keys, benchmark output, earlier labeling, sibling directories, and the
  other files in this output folder.
- **Limit on that claim:** the restrictions were given as instructions. No
  sandbox enforced them, and the worker transcripts were not audited for
  compliance.
- **Coordinator:** a separate agent fetched the snapshots, briefed the workers,
  and ran the format checks below. It did not open any file outside this kit
  folder and did not change any label.

## Source snapshots

Each tree was fetched by commit sha with a depth-1 git fetch, and `HEAD` was
compared with `SOURCES.md` before and after labeling. All five trees were clean
(`git status` empty) after labeling.

| Worksheet | Repository | Commit |
|---|---|---|
| react | `facebook/react` | `ad78e251e2f64638a326c038fe130b5ed00a2726` |
| django | `django/django` | `879e5d587b84e6fc961829611999431778eb9f6a` |
| kubernetes | `kubernetes/kubernetes` | `3f7a50f38688eb332e2a1b013678c6435d539ae6` |
| githubdocs | `github/docs` | `6bbac12f692331057f64881bba6232c15e1e1fe8` |
| hugodocs | `gohugoio/hugoDocs` | `edc02f64025ced707dd49b9d33567bb8acb1045b` |

The GitHub Docs working copy left the top-level `assets/` image folder off disk
(sparse checkout). Its `content/` (3,697 files) and `data/` (3,769 files)
folders were fully present, and the git tree listing covered all 13,010 paths.

## Results

| Worksheet | Rows | Path selections | Distinct files | Files per row | Rows with notes | `NO_RELEVANT_FILE` |
|---|---|---|---|---|---|---|
| react | 24 | 87 | 66 | 1-7 | 5 | 0 |
| django | 24 | 75 | 66 | 2-5 | 4 | 0 |
| kubernetes | 24 | 88 | 85 | 1-6 | 4 | 0 |
| githubdocs | 24 | 109 | 109 | 2-6 | 8 | 0 |
| hugodocs | 24 | 65 | 63 | 1-4 | 7 | 0 |
| **Total** | **120** | **424** | | | **28** | **0** |

## Checks run on the final files

Passed for all five worksheets:

- Header is `id,query,answer_file_path,notes`, unchanged.
- Ids, query text, row order, and the four-column layout match the kit input.
- No `answer_file_path` cell is blank.
- Every one of the 424 paths appears verbatim in `git ls-tree -r --name-only HEAD`
  for its snapshot (exact spelling and case).
- No path has a leading slash, URL, backslash, fragment, or line number, and no
  row repeats a path.
- GitHub Docs paths are all under `content/`. HugoDocs paths are all under
  `content/en/`.
- Files are UTF-8 with LF line endings, no BOM, and a final newline.
- The kit inputs are unchanged; their sha256 values are in `manifest.json`.

Outside the scope of these checks: whether each selected set is the right
answer. That judgment belongs to the workers and is the part to review.

## Rows flagged in `notes`

The `notes` cell holds the worker's reasoning for each of these rows.
`worker-reports.md` adds file and line references.

- **react:** mt-03, mt-09, mt-15, mt-16, mt-20
- **django:** mt-dj-01, mt-dj-02, mt-dj-13, mt-dj-17
- **kubernetes:** mt-k8s-12, mt-k8s-18, mt-k8s-19, mt-k8s-24
- **githubdocs:** gdm-02, gdm-03, gdm-05, gdm-06, gdm-07, gdm-16, gdm-21, gdm-23
- **hugodocs:** mt-hd-01, mt-hd-02, mt-hd-04, mt-hd-06, mt-hd-18, mt-hd-23, mt-hd-24

Rows to look at first:

- **mt-hd-24:** partial coverage. The worker found no Cloudflare Pages
  deployment guide in the snapshot. The answer covers GitHub Pages and Netlify.
  The Cloudflare guide in the snapshot deploys a Worker and was left out.
- **mt-k8s-18, mt-k8s-19:** the query names no request verb or object kind. The
  worker traced CREATE and Pod creation as the concrete case, so the selected
  set is tied to that reading.
- **mt-09, mt-20:** the query names no runtime. The worker chose the Node entry
  point to stand for the Node, browser, and edge variants.
- **mt-16:** the selected reconciler files trace a cache path that the default
  client build disables behind a feature flag.
- **gdm-07, gdm-21:** the query leaves the scope open (organization or
  enterprise; repository or personal secrets). The worker chose one scope and
  named the file it left out.

## Deviations from the kit

- The completed worksheets were written to this new folder. The files in
  `handoff-20261207-multitarget` were left as delivered.
- The brief added guidance beyond `LABELER-INSTRUCTIONS.md`: read candidate
  files before selecting them, leave `notes` empty when the judgment is clear,
  name the left-out file in a near-tie, and check every path against
  `git ls-tree`. The full text is in `labeler-brief.md`.
- The React, Django, and Kubernetes briefs asked the worker to trace the
  described behavior through the code. The GitHub Docs and HugoDocs briefs asked
  the worker to confirm the documentation content and to select English sources.

## Ingest notes

- `answer_file_path` holds paths joined with `"; "`. Split on `;` and trim.
- No row uses `NO_RELEVANT_FILE`, and no row is blank.
- `notes` is empty for 92 of the 120 rows.
- `githubdocs-multitarget-queries.csv` and `hugodocs-multitarget-queries.csv`
  contain curly quotes in `notes`, so read them as UTF-8. The other three files
  are plain ASCII.
- Several `notes` cells contain commas and are quoted. Use a CSV parser.

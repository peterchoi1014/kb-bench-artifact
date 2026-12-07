# File selection instructions

For each query, choose the source file or set of source files that best answers
it. The worksheets cover React, Django, Kubernetes, GitHub Docs, and HugoDocs.
`SOURCES.md` links to the repository trees at the exact snapshots to use.

1. Open a worksheet in a spreadsheet or CSV editor. Read the query and browse
   the matching source tree at the listed commit. Ordinary source browsing and
   file/text search within the snapshot are fine. For GitHub Docs and HugoDocs,
   select the English documentation source files.
2. In single-target worksheets (filenames without `-multitarget-`), put the one best file in
   `answer_file_path`. If several seem plausible, choose the most direct answer.
3. In `*-multitarget-queries.csv` worksheets, select the files
   that together answer the query. There is no prescribed number of files.
   One file is a valid judgment if it suffices. Include files that provide distinct parts of
   the answer; leave out incidental references and redundant alternatives.
   Put the paths in the same `answer_file_path` cell, separated by semicolons.
   Order does not matter.
4. Use paths relative to the repository root, with the exact spelling and case
   shown in the tree. Format examples: `some/dir/file.ext` for one path and
   `some/dir/first.ext; other/dir/second.ext` for a set. Use forward slashes.
   Leave off leading slashes, URLs, line numbers, and fragments.
5. If no file in the pinned snapshot answers a query, enter `NO_RELEVANT_FILE`
   and explain that judgment in `notes`. This is a completed judgment, distinct
   from an unanswered blank.
6. Fill every row. Use `notes` to flag uncertainty, near-ties, or ambiguity.
   If you cannot complete a worksheet, tell the coordinator which rows remain
   and why. Leave the IDs, queries, and header unchanged.

Work independently. Use the query and pinned source tree only. Avoid existing
answer keys, benchmark results, automated answer suggestions, and discussions
with the benchmark authors or anyone else labeling these queries.

Save and return the completed worksheets as UTF-8 CSVs with the same columns.

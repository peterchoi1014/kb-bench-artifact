# Labeler brief

Each of the five workers received the brief below as its whole prompt. The five
prompts were identical except for the fields in angle brackets, which are listed
in the table after the template.

In the prompts, `<KIT>` was the absolute path of the kit folder (the parent of
`handoff-20261207-multitarget`), and `<SNAP>` was `/tmp/opencode/paper132-snapshots`,
a local scratch folder holding one checkout per repository.

## Template

```text
Goal: complete one file-selection worksheet as an independent labeler. The worksheet is part of a ground-truth study for a code and documentation retrieval benchmark.

Read first (this is the governing spec; follow it exactly): <KIT>/handoff-20261207-multitarget/LABELER-INSTRUCTIONS.md

Worksheet to complete: <KIT>/handoff-20261207-multitarget/<name>-multitarget-queries.csv (24 queries; it is a multitarget worksheet, so rule 3 of the instructions applies).

Source tree: <SNAP>/<name> is a checkout of <repository> at commit <sha>. Confirm that `git -C <SNAP>/<name> rev-parse HEAD` prints that sha before you start. Treat the tree as read-only.<tree note>

Write the completed worksheet to: <KIT>/labels-ultrabrain-20261207/<name>-multitarget-queries.csv

What done looks like:
- Every one of the 24 rows has a judgment in answer_file_path: one or more repo-relative paths separated by "; ", or NO_RELEVANT_FILE with the reason in notes.
- <evidence rule>
- The set for a row holds the files that supply distinct parts of the answer. Leave out incidental references and redundant alternatives. There is no target count; one file is right when one file suffices.
<english rule>- Every path appears verbatim in `git -C <SNAP>/<name> ls-tree -r --name-only HEAD` (exact case, forward slashes, no leading slash). Check this mechanically for all rows before you finish.
- notes records uncertainty, near-ties (name the file you left out and why), or ambiguity in the query. Leave notes empty when the judgment is clear.
- The header, ids, query text, row order and column count are identical to the input. Write the CSV with a real CSV writer (Python csv module, LF line endings, UTF-8, no BOM) so quoted fields stay intact.

Independence rules (these outrank speed):
- Use only the query text and this source tree. Do not use web search, web fetch, hosted documentation sites, or any answer key, benchmark output or earlier labeling.
- Under /home/<user>/obsidian read only the two files named above. Do not list or read sibling directories, and do not read any other file in the output directory.
- Do not edit the kit files or the source tree. Do not commit anything.

Final message: confirm that 24/24 rows are written and that the path check passed; list the row ids you flagged as uncertain with one line each; list any row you could not complete and why.
```

## Per-worksheet fields

| `<name>` | `<repository>` | `<sha>` |
|---|---|---|
| react | facebook/react | `ad78e251e2f64638a326c038fe130b5ed00a2726` |
| django | django/django | `879e5d587b84e6fc961829611999431778eb9f6a` |
| kubernetes | kubernetes/kubernetes | `3f7a50f38688eb332e2a1b013678c6435d539ae6` |
| githubdocs | github/docs | `6bbac12f692331057f64881bba6232c15e1e1fe8` |
| hugodocs | gohugoio/hugoDocs | `edc02f64025ced707dd49b9d33567bb8acb1045b` |

**`<evidence rule>`**

- react, django, kubernetes: "Each judgment comes from opening and reading the
  candidate files in the snapshot and tracing the behavior the query describes
  through the code. A filename match alone is not a judgment."
- githubdocs, hugodocs: "Each judgment comes from opening and reading the
  candidate files in the snapshot and confirming that they contain the
  documentation the query asks about. A filename match alone is not a judgment."

**`<english rule>`**

- githubdocs: "- Select the English documentation source files, as the
  instructions require for GitHub Docs."
- hugodocs: "- Select the English documentation source files, as the
  instructions require for HugoDocs."
- react, django, kubernetes: no such line.

**`<tree note>`**

- kubernetes: " Give each path as the regular file listed by `git ls-tree`; a
  path that reaches a file through a symlinked directory does not appear in that
  listing."
- githubdocs: " The top-level assets/ directory (images) is left out of the
  working copy by a sparse checkout; every other file is on disk, and
  `git ls-tree` still lists the full tree."
- react, django, hugodocs: no note.

# Labeler instructions — read-budget code-gold second-labeling

Thank you for helping validate a research benchmark. Your job: for each query, name the **one
file** in the codebase that best answers it. This is a blind task — please do **not** look at any
answer key, retriever output, or discuss with the original author while labeling.

## What you get
- One worksheet CSV: either `react-queries.csv` (28 queries) or `django-queries.csv` (24 queries).
- The codebase to browse (see "Where to look" below).

## What to do
1. Open the worksheet in any spreadsheet editor (Excel, Google Sheets, LibreOffice).
2. For each row, read the `query`. Decide which **single file** in the codebase best answers it —
   the file you would open first to satisfy that query, judged by topic and intent.
3. Put that file's **repository-relative path** in the `answer_file_path` column. Examples:
   - react: `packages/react-reconciler/src/ReactFiberWorkLoop.js`
   - django: `django/db/models/query.py`
   (Use the path exactly as it appears in the repo — forward slashes, no leading `/`, no URL.)
4. If a query feels genuinely ambiguous or you picked among near-ties, jot a short note in the
   `notes` column (optional but helpful for adjudication).
5. Fill **every** row. If you truly cannot decide, put your best single guess and flag it in `notes`.
6. Save the file keeping the **same columns**. Name it with your initials, e.g.
   `react-queries-<yourinitials>.csv`.

## Where to look (browse at the pinned commit)
Browse the source read-only. Do not run retrieval tools; judge by reading the tree + files.
- **react** — `facebook/react` at commit `ad78e251e2f64638a326c038fe130b5ed00a2726`
  GitHub: https://github.com/facebook/react/tree/ad78e251e2f64638a326c038fe130b5ed00a2726
- **django** — `django/django` at commit `879e5d587b84e6fc961829611999431778eb9f6a` (tag 4.2)
  GitHub: https://github.com/django/django/tree/879e5d587b84e6fc961829611999431778eb9f6a

Tip: GitHub's `t` file-finder (press `t` on the repo page) lets you search paths by keyword.

## Rules
- **One** file path per query (the single best answer).
- Judge by **topic/intent**, not by guessing what a tool would return.
- Do **not** consult the benchmark's gold answers or the original author's labels.
- Independent work only — if a second labeler is also doing this, don't compare notes until both
  are done.

That's it. Return your saved CSV to the experimenter.

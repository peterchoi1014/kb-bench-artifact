# Human second-labeler package (inter-annotator agreement on the code gold)

The read-budget paper's code gold (`kb_bench/gold/codebase_queries{,_django}.json`) is
**single-author**. An independent *LLM* judge already agrees at Cohen's κ = 0.98
(`results/RESULTS-external-gold.md`); the one open validity threat is a **human** second
labeler. This package lets a human (or two) independently label the queries so we can report
human agreement alongside the LLM-judge κ.

**This step requires a human.** An AI labeler is just a second model — which the paper
already has. Hand this folder to a person (ideally *not* the original gold author).

## Contents (all reproducible, committed)
- `make_worksheet.py` — regenerates the **blind** worksheets from the committed gold.
- `worksheets/react-queries.csv` (28 queries), `worksheets/django-queries.csv` (24) — blind.
- `agreement.py` — stdlib scorer: author agreement + two-labeler Cohen's κ; `--self-test`.

## Protocol

### 1. Label (the human step)
Give the labeler a worksheet and the corpus source (browse GitHub, or a local clone at the
pinned commit — react `ad78e251…`, django `879e5d58…` tag 4.2). For each row they fill
`answer_file_path` with the **one** repo-relative path that best answers the `query`, judging
by topic/intent, **without** looking at the gold or any retriever output. Note ambiguity in
`notes`. Save with the same columns. Repeat with a second independent labeler for a true IAA.

### 2. Score (the experimenter step)
```bash
# author agreement (one labeler vs the committed gold)
python3 kb_bench/human_eval/agreement.py --corpus react --labeled labelerA-react.csv

# inter-annotator agreement (two independent labelers)
python3 kb_bench/human_eval/agreement.py --corpus react \
        --labeled labelerA-react.csv --labeled2 labelerB-react.csv
```
Reports **exact-match / same-file agreement** and **Cohen's κ** (binary pick-in-gold judgment,
chance-corrected — same construction as the LLM-judge κ), plus a per-query disagreement list
to adjudicate.

### 3. Report
Fold the human agreement into the paper's gold-robustness discussion (§ Limitations) next to
the LLM-judge κ = 0.98.

## Caveat — read before quoting κ
With single-target code gold, a competent labeler hits the gold on nearly every query, so the
"agree" prevalence is extreme. Under high prevalence **Cohen's κ is known to collapse toward 0
even at ~95% raw agreement** (the "kappa paradox"): a marginal near 1.0 drives chance agreement
`p_e → p_o`. Therefore report **raw exact-match / same-file agreement as the primary number**
and treat κ as a secondary, prevalence-sensitive statistic. (This caveat applies equally to the
existing LLM-judge κ = 0.98, which sits at very high prevalence.) With ≥ 2 labelers, also report
the **3-way** rate at which author + both humans coincide.

## Regenerate the blind worksheets
```bash
python3 kb_bench/human_eval/make_worksheet.py            # rewrites worksheets/ from gold
python3 kb_bench/human_eval/make_worksheet.py --self-test
python3 kb_bench/human_eval/agreement.py    --self-test
```

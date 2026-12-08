# Read-Budget-Aware Retrieval — reproducibility artifact

A standard-library core and a set of deterministic analysis modules for **read-budget-aware
retrieval**: selective search under a per-read truncation budget, the regime an LLM agent faces when
it navigates a corpus by issuing reads of bounded (~20 KB) context windows.

The historical EDBT paper and workshop preview share the benchmark and retained outputs.
The **paper 132 revision artifact** (release `v1.3-edbt-revision`) adds prospective study tooling
and results. It leaves the original results and the `v1.0-artifact` release unchanged.

| Tier | What it establishes | Inputs |
|---|---|---|
| 1 — Implementation checks | Known-answer properties of the harness and analysis code | Bundled fixtures; offline |
| 2 — Frozen-output reanalysis | Values recoverable from retained traces, rankings, summaries, or frozen test data | Bundled historical inputs; offline |
| 3 — Fresh measurements | New retrieval or agent outcomes under a specified configuration | Pinned external corpora and, for model lanes, the original model and environment or an explicitly documented replacement |

---

## 0. What you need

- **Core:** Python ≥ 3.10 for the original stdlib checks and the sequential-open policy test.
  Use Python ≥ 3.12 for the whole revision artifact, including the revision runner.
- **Optional:** see `requirements.txt` for figure, embedding, public-corpus preparation, and model
  client dependencies. The header in that file describes the original artifact; the scope in
  this guide applies to the revision artifact.

```bash
python3 --version
```

---

## 1. Offline implementation checks (Tier 1)

The driver tries `--self-test` for each top-level module in `kb_bench/`. `PASS` means a check
returned successfully, `SKIP` denotes modules without a supported self-test, and `VENV` denotes
missing optional dependencies. A `FAIL` makes the driver exit nonzero. The labeling tools have
their own nested entry points.

```bash
PYTHON=python3.12 bash run_selftests.sh
python3.12 -B kb_bench/dense_seqopen.py --self-test
python3.12 -B -m kb_bench.revision_run --self-test
python3.12 -B kb_bench/human_eval/make_worksheet.py --self-test
python3.12 -B kb_bench/human_eval/agreement.py --self-test
```

The sequential-open fixture exercises first-hit ranks, budget truncation (including a miss), mean
reads and the agent read-edge. It uses invented data and does not reproduce the paper's scores.
Some frozen-data analyses also expose their checks via `--self-test`. Key historical digests:

| Module | Historical calculation its self-test reproduces | `REPORT-DIGEST` |
|---|---|---|
| `regime_predictor_locbench.py` | historical whether-to-shard rule, 17 corpora / 3 benchmarks / both sides, LOCO 0.93 | `1dda798b83571145a9bd65161f4d236ebc0532b8f029db4f85a49502f43534ef` |
| `regime_predictor_swebench.py` | whether-to-shard on SWE-bench Verified (k=15 cells) | `c5ab699542be8cdfe80101bb015f980fd6d6513d404c89c7e240bc8a33d58967` |
| `whichkey_swebench_oos.py` | which-key concentration correction **refuted out-of-sample** | `b37f79546b0f23b73cf02a3faef31ff95212d65082201bc50f75d2aefba8140c` |
| `swebench_bootstrap.py` | SWE-bench bootstrap CIs | `ad27f09d011fd5f9a58d922f8f315eec36261847d17623067f343ce98ffba631` |
| `query_bootstrap.py` | query-level block-bootstrap of the ordinal ranker | `bf0ea06b1f83d55112b7410b0b8e623767b53aa81ebe2a663fd487b883d3dfe6` |

---

## 2. Historical frozen-output reanalysis (Tier 2)

### Historical whether-to-shard rule

Rule: **`shard iff flat_reads > 5 AND K < 200`** (flat_reads = ⌈manifest_bytes / 20 KB⌉, K = shard
count). Under the original bounded-display harness it matches the +0.10 help label on 17/17 public
corpora (10 used in its derivation, 7 held out; three external benchmarks plus four custom query
sets) and on 55/59 budget cells; leave-one-corpus-out accuracy 0.93. The size condition alone matches
16/17. One pre-registered alternative (a √K size floor) was refuted.

Status after the revision: the `K < 200` guard failed the prospective test
(`results/edbt-revision-runs/`, paper section "Prospective boundary and control study"), and no
replacement bound is offered. A post-hoc recount that also credits gold files the agent named before
a listing showed them gives 15/17 and 7 help corpora (`results/edbt-revision-grounding-sensitivity/`).
The self-tests below reproduce the historical calculation; they do not validate a general design rule.

```bash
python3 kb_bench/regime_predictor_locbench.py --self-test   # historical: 17 corpora, LOCO 0.93
python3 kb_bench/regime_predictor_swebench.py  --self-test   # SWE-bench Verified side
python3 kb_bench/regime_predictor_sqrtk.py     --self-test   # the refuted √K floor (honest negative)
```
Memos: `results/RESULTS-regime-*.md`, `results/PREREG-regime-*.md`.

### Which-key (routing probe over candidate partitions)

On nine development corpora the raw routing probe picks the lowest-measured-tax key on 8/9, and a
concentration `(1 − C)` correction on 9/9. Both match only 1/3 on three fresh multi-target corpora,
where the correction changes no pick. With one model judge's multi-target labels both development
counts are 7/9; with a second model judge's and with one human annotator's they are 8/9 and 9/9
(`results/edbt-revision-model-judge/whichkey-rescore/` and `judge-2/`,
`results/edbt-revision-human-annotator/`). The probe needs candidate
partitions, labeled queries, a full-corpus BM25 ranking, and embeddings for the semantic candidate.

```bash
python3 kb_bench/whichkey_predictor.py    --self-test   # in-sample selector
python3 kb_bench/whichkey_swebench_oos.py --self-test   # the OOS refutation
python3 -B results/edbt-revision-model-judge/whichkey-rescore/verify.py   # judge-label rescoring, from saved measurements
```
Memos: `results/RESULTS-whichkey-*.md`, `results/PREREG-whichkey-*.md`.

### Blind-win (two marginal comparisons)

This self-test reproduces a historical 13-corpus calculation: the whether-to-shard rule matches the
oracle shard/no-shard choice on 12/13 corpora, and the which-key selector matches the oracle key on
9/9 development corpora (in-sample). The paper's 17-corpus comparison is 15/17 as scored and 16/17
counting ungrounded gold answers (`results/edbt-revision-grounding-sensitivity/report.json`,
`totals.*.oracle_choice`).

```bash
python3 kb_bench/blind_win.py --self-test
```
Memo: `results/RESULTS-blind-win.md` (and the per-corpus memos it aggregates).

### No-free-certification (proven by construction)

Losslessness cannot be certified a priori from partition statistics alone; a calibrated and a
retrieval-free predictor are both refuted on multi-target gold.

```bash
python3 kb_bench/certification_robustness.py --self-test
```
Memo: `results/RESULTS-certification-and-robustness.md`.

### Agent realization + cost reduction at scale

A capable LLM agent routes over the manifest zero-shot, out-routing a lexical router 3–11×. On a
10.7k-file repository the agent used 35.6% fewer reads per episode (4.70 against 7.30, with success
on 15/30 against 4/30 queries). Separately, a deterministic perfect-routing calculation cuts
end-to-end reads-per-query by up to 80% at preserved recall. The two figures use different bases. The agent runs themselves are **frozen** — the committed trace CSVs under
`kb_bench/data/agent-trace-*.csv` and `results/*-traces.jsonl` let you re-score without a live API.

```bash
python3 kb_bench/public_frontier.py --self-test   # read–recall frontier (react, django)
python3 kb_bench/stats.py           --self-test   # bootstrap CI, Wilson, McNemar, Wilcoxon, Spearman
```
Memos: `results/RESULTS-read-budget.md`, `results/RESULTS-agent-trace-*.md`,
`results/RESULTS-statistics.md`, `results/RESULTS-*-generalization.md`.

### Dense sequential-open read costs

The bge-small top-10 paths in `results/dense-rag-*-rankings.json`, frozen gold, and the tight and
wide sharded traces allow offline reanalysis of those columns. `python3 kb_bench/dense_strong.py
--report` reads the frozen bge-large recall aggregates. The bge-large JSON files do not contain
the per-query rankings or first-gold ranks needed for its sequential-open cost column. Full table
reproduction requires the pinned React and Django checkouts, original gold and traces, the
`BAAI/bge-large-en-v1.5` model revision recorded in `results/dense-strong-*-rankings.json`, and
the matching embedding configuration. The live `dense_seqopen.py` command can rebuild document
embeddings if the cache is absent and encodes the queries. See `results/RESULTS-dense-seqopen.md`
for the historical table.

---

## 3. Fresh measurements and external inputs (Tier 3)

Fresh runs rebuild inputs or collect new observations. Dependency and data needs vary:

- **Figures / semantic shard key / dense-RAG lanes** need the venv in `requirements.txt`
  (`torch` CPU wheel + `sentence-transformers` + `matplotlib`).
- **Re-cloning corpora** (to rebuild directory manifests) needs the public repos at their pinned
  commits — e.g. `git clone https://github.com/facebook/react && git checkout ad78e251...` into
  `kb_bench/.cache/repos/`. See the per-corpus memos for exact pins.
- **Re-running the agents** needs an OpenAI-compatible chat endpoint; the paper used a hosted
  gpt-4.1 / gpt-4o / gpt-5 deployment. Offline trace analysis does not need access to those
  deployments. A new endpoint or model produces a separate measurement.

### Paper 132 revision status

`results/PREREG-edbt-revision-2026-12.md` has its final text and is frozen by the first commit
that contains it. The artifact includes its source,
configuration and analysis tools, and the normalized NFCorpus test input; that input is
query/qrel metadata and does not include the document corpus. The prospective runs made
under the freeze commit are in `results/edbt-revision-runs/` with their receipts, event logs
and analysis reports; its README lists which runs are complete.
`results/edbt-revision-whichkey-timing/` holds an exploratory CPU timing of the which-key
preparation steps (outside the frozen protocol), with its scripts and notes; machine paths in
it are rewritten to `<scratch>`, `<repo>` and `<home>`. The labeling kit
under `kb_bench/human_eval/` contains ten blank worksheets covering 250 queries across five
custom corpora. A model judge completed them; `results/edbt-revision-model-judge/` holds its raw
worksheets, agreement reports, replay reports, and the commands that reproduce them. A second
model judge relabeled the five multi-target worksheets (`judge-2/` in that folder). One human
annotator relabeled the same five worksheets (`results/edbt-revision-human-annotator/`); its
README states the provenance as the author reports it and what the submission does not record.
No second human relabeling or adjudication was collected. Synthetic tool tests are implementation evidence only.

The revision runner requires a frozen protocol and clean committed study inputs for real
execution. Use the source checkout with the pinned corpora and documented model inputs for
that step. This artifact does not carry the source repository's Git history. Reanalyze the packaged
runs offline with:

```bash
python3.12 -m kb_bench.revision_analysis results/edbt-revision-runs/sympy-trapi
```

---

## 4. Integrity protocol

For the historical analyses, the memos describe which inputs were frozen and which steps were
blind to the relevance key. The historical record includes three pre-registered refutations
(a budget term, a √K floor, and the which-key concentration correction). For the revision,
freeze the protocol and implementation before scoring. Preserve query-level traces and record
input, prompt, and model identities. Keep any future human submissions private.

## 5. What is *not* in this artifact (and why)

- **A private markdown vault and its derived gold** are excluded — they contain personal notes.
  Anonymized historical metrics are retained. The schema to run the harness on your own vault is
  `kb_bench/gold/queries.example.json`.
- **Cloned corpora, model caches, credentials, manuscript and internal planning files** are
  excluded. Fresh measurements need the pinned inputs described above.

## 6. Build and verify a revision artifact

From the source checkout:

```bash
bash artifact/make_artifact.sh --edbt-revision
```

The archive in `dist/` is named `read-budget-retrieval-artifact-v1.3-edbt-rc-<base>-<payload>.tar.gz`.
The builder starts from a Git commit and overlays only the named revision worktree paths.
`SOURCE-IDENTITY.txt` records the full base commit and builder hash;
`SOURCE-OVERLAYS.sha256` records the exact pre-scrub overlay bytes; when the worktree is clean these
files equal the base commit's. `REPRODUCE.md` becomes
the bundled `README.md`. `MANIFEST.sha256` covers every other file in the final, anonymized
payload. Verify it from the extracted archive root with `sha256sum -c MANIFEST.sha256`.
These receipts identify the built snapshot; they do not certify a protocol freeze. Release
`v1.3-edbt-revision` is one such build; it supersedes `v1.2-edbt-revision` by adding the
human annotator's worksheets (`v1.2` added the second model judge to `v1.1`).

## 7. Layout

```
kb_bench/           benchmark package: stdlib core (bench.py), design-rule + stats modules,
                    frozen agent-trace CSVs (data/), public frozen gold (gold/), example corpus
results/            one RESULTS-*.md memo per experiment + PREREG-*.md + frozen *-traces.jsonl
data/               per-query route/read-cost CSVs used by the deterministic modules
run_selftests.sh    top-level offline check driver
requirements.txt    optional dependencies for figures, data preparation, and model lanes
```

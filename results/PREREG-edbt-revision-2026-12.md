# Prospective protocol: EDBT paper 132 revision

Status: FINAL TEXT, 2026-12-04. The freeze takes effect at the first commit that
contains this file; that commit is the `--freeze-commit` for every run.

This protocol must be frozen before retrieval outcomes are observed. Corpus
metadata, source availability, query coverage, synthetic fixture tests, and
implementation checks may be inspected while preparing it. Any subsequent change
to the study design must be dated and distinguished from the frozen analysis.
No new empirical outcome has been observed when this draft is written.

The source corpus pins and historical gold are unchanged. Existing publication
results are development context, so new conditions on these same corpora are
prospective condition tests, not new independent held-out corpora.

An early metadata-only planner serialized startup loading durations. Those
operational values were not inspected or used as experimental evidence. The
planner now omits measurement timings. E5 uses only receipts from runs made
after the protocol freeze; no retrieval or model outcome was observed in preparation.

## Questions and claims

- E0: Does the historical prompt hide already-paid metadata, and how does removing
  that restriction affect the paired agent comparisons?
- E1: Does the original fixed `flat_reads > 5 and K < 200` prediction track
  sharding benefit through intermediate shard counts?
- E2: How do partition organization, imbalance, and manifest order affect that
  comparison when queries, gold, documents, and the agent are held fixed?
- E3: How does the information in shard descriptions affect routing and read cost
  under the same partition?
- E4: What limits appear on an unstructured document-retrieval corpus with opaque
  identifiers?
- E5: What preparation costs are required by the listing-only decision, manifest
  construction, and optional labeled-query routing probe?

The original threshold is tested without refitting. If it fails, report its
failure and restrict the recommendation to observed conditions. A threshold
suggested after these results is exploratory and receives no validation claim.
Lexical and oracle measurements cannot validate an LLM-agent decision threshold.

## Corpora and provenance

| Corpus | Source pin | Gold | Metadata observed before scoring |
|---|---|---|---|
| SymPy | `a36caf5c74fe654cedc488e8a8a05fad388f8406` | `kb_bench/gold/swebench_sympy.json` | 1,534 files; 52 native shards; all 50 queries present |
| Astropy | `b16c7d12ccbc7b2d20364b89fb44285bcbfede54` | `kb_bench/gold/swebench_astropy.json` | 1,040 files; 31 native shards; all 19 queries present |
| BEIR NFCorpus | Archive MD5 `a89dba18a62ef92f7d323ec890a0d38d` | All published test queries; positive qrel grades | 3,633 documents; all 323 test queries present |

Gold SHA-256:

- SymPy: `a7a4cc60c59a0fdff50dbb10903468b73f9463357a5a18ef26e2a54a342e9bfd`
- Astropy: `fce69f1c1c7460de0895969430f5545fd2e20bb8131d5716742234cce76b0bdb`

SymPy and Astropy gold comes from SWE-bench-derived issue-to-file tasks.
Use all listed queries. A missing gold path is an error, not a reason to silently
drop an item after scoring.

NFCorpus source: <https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/>.
The publisher's original archive download timed out before any scoring. Use the
documented BEIR distribution instead, without treating it as the original full
collection: <https://huggingface.co/datasets/BeIR/nfcorpus>.
The downloaded archive matches the BEIR-published MD5 above.
Its relevance judgments are link-derived and are not human annotations.
The normalized test input is `kb_bench/revision_inputs/nfcorpus-beir-test.json`,
SHA-256 `88fb75b6c32af46aae4aeff663ba215112a14c0b9321e633272be0532cee5a30`.
The exposed-corpus digest is
`bc47f22af7775817716944659d33d0be4b486abe9ab85d7bd7ba9d2cc0aacff6`.
The input file records raw corpus/query/qrel digests and every published grade.
All test queries are included; a grade greater than zero defines relevance.

## Common measurement contract

- Reuse `ManifestWorld`, `Environment`, the episode scorer, and the historical
  system prompt for code localization. The primary user-observation renderer
  exposes all already-paid metadata; E0 also runs the historical renderer.
- Preserve historical default rendering and scorer behavior. The revision adds
  explicit file-order/description inputs to the world constructor and an
  opt-in complete-observation mode; record these source changes.
- Default read page: 20,480 bytes. Read budgets R=5 and R=10.
- Gold, query IDs, prompts, model IDs, generation settings, byte accounting and
  baseline definitions stay fixed within each paired comparison.
- Build partitions and descriptions from documents only. No gold, query text,
  retrieval outcome, or annotator judgment enters those builders.
- Every condition preserves each document exactly once. Synthetic shard IDs are
  opaque and fixed-width.
- Copy corpus objects before building a world: construction must not mutate
  another condition's files or labels.
- Keep the monolithic file order independent of the sharded partition and K.
  Order is by path except in the separately identified order-control experiment.
- Count the actual UTF-8 bytes of router descriptions and charge their page
  reads. The lexical reference router sees only metadata available to the agent.
- Record every episode, including failures and exhausted budgets. Report success
  and reads jointly; do not make a faster failed arm appear superior.
- A service failure stops/resumes the run and remains an infrastructure failure.
  It is never silently converted to retrieval failure or removed from the record.

## E0: Visibility control

Code inspection found three additional limits in the historical user prompt:
80 router rows, 400 discovered file entries, and a 30,000-character discovered
listing. Individual summaries are also capped at 160 characters. The first
three limits can omit metadata after its read cost has already been paid.
Synthetic real-episode tests demonstrate that the complete-observation renderer
permits scripted access beyond each cap while the historical renderer does not.
These are instrument checks, not observations about model performance.

At R=10 compare historical and complete observation rendering on monolithic,
native, and contiguous K in `{100,200,500,680}` conditions, on both code corpora.
Each pair uses the same world, query, gold, system prompt, model and read budget.
Report changes in success and reads. These are prospective paired controls on
the revision worlds, not a reconstruction of every historical run.

Use complete observation rendering in E1-E4. The original size-rule results
remain labeled as observations under the bounded-display interface. Do not
attribute historical failure intrinsically to K or manifest size before this
confound is measured. A context-length failure is a recorded infrastructure
limit and must not trigger silent truncation or model substitution.

## E1: Intermediate shard counts

Compare monolithic, native directory partitions, and balanced path-contiguous
partitions at K in `{73,100,150,200,250,350,500,680}`. These controlled partitions
retain path-local grouping but are not native directory cuts. Report that
distinction and do not infer generalization to every natural directory layout.

Use the current basename descriptors and their actual byte lengths. The primary
agent is the original GPT-4.1 deployment, subject to availability verification.
Changing an unavailable model requires an explicit protocol amendment before
scores are observed. This registered matrix uses that one model; the historical
GPT-5 comparison remains separate and interface-qualified. Any new secondary-model
study requires a separately frozen amendment.

Primary reported quantities: paired difference in agent success, mean reads over
all attempts, success-conditioned reads with their denominator, router pages,
flat pages, and realized shard-size distribution. Retain the original +0.10
help criterion and also show continuous effects with uncertainty.
Report these effects separately at R=5 and R=10. A two-budget aggregate, if shown,
is secondary and is not the historical four-budget corpus-level validation.

Completion does not require the threshold to succeed. Every registered condition
must appear in the report, including null and negative comparisons.

## E2: Controlled factor study

At K=200 compare path-contiguous, seeded shuffled, and seeded skewed partitions.
Use seeds `{17,29,43}` for randomized controls, fixed before scoring.
The skewed condition targets 80% of files in 20% of shards when feasible; record
the achieved distribution.

For flat-manifest order, compare fixed path order with seeded permutations while
keeping native shard membership, router order, and shard-entry order unchanged.
Compare each monolithic order condition against the same fixed native-sharded
reference. This isolates flat-order sensitivity; it is not a shard-order study.

For size, use N in `{256,512,1024,full}` with K=100, at R=10. Retain every gold
target, then fill each cohort with non-gold documents selected by a seed-fixed
SHA/path ordering (seed 17), without looking at outcomes. Report cohort hashes.
Gold is used only to preserve target coverage in the cohort; partition and
description builders never receive gold. Each size has matched monolithic and
sharded conditions on the same cohort.

Use oracle and manifest-matched lexical routing to separate access overhead from
routing errors. Run the same preselected realized-agent control cells under the
primary agent after the call budget is approved. Select cells before viewing the
deterministic outcomes.

Query-type analysis is stratified and observational unless paired query variants
are independently authored and frozen. Synthetic variants are clustered within
their source corpus and never counted as independent corpora.

## E3: Description ablation

At native and K=200 partitions compare:

1. Current representative basenames.
2. Shard names/counts without added description.
3. Query-independent top terms from member summaries.

Keep membership, document summaries, query set, model and read budget fixed.
Run both an actual-length comparison and a common 96-byte maximum for added
descriptions. The no-description arm intentionally carries less information.
Record description lengths so truncation and information differences are visible.

Report routing coverage, success/recall, reads, router size and construction time.
A description change must change the router used by the lexical baseline too;
the baseline must not retain an undisclosed full-shard content index.

## E4: Unstructured retrieval

Use BEIR NFCorpus's published document IDs, never fabricated informative paths.
Descriptions may use document content without accessing query relevance labels.
Keep fitting/calibration queries separate from the published evaluation split.
No new human authoring is used to turn difficult questions into easier ones.

Compare monolithic with a seeded shuffled K=100 partition (seed 17), using current
ID-based, names-only, and content-term descriptions at their actual lengths,
R=10. Use all 323 test queries and all 3,633 documents. The query-independent
document summary is the title followed by the text, whitespace-normalized and
truncated to 360 characters, matching the existing summary-length convention.

The bounded experiment asks the agent to identify one judged relevant document.
Report any-relevant-document success under the existing single-answer scorer;
do not call it full relevance recall. It does not evaluate answer generation or
cross-document synthesis. The neutral system prompt is the literal
`SYSTEM_PROMPT` in `revision_nfcorpus.py`; freeze and hash it with the other inputs.
Never use the historical code-only system prompt for this collection.

## E5: Preparation costs

Record source loading/summarization, partition-and-order preparation, description
construction, combined manifest/index construction, policy setup, and episode
execution separately. The existing world constructor builds the manifests and
lexical indexes together; report that combined timing without attributing it to
one component. Use the same machine and declare that OS cache state is uncontrolled.
Record file count, input bytes, output bytes, elapsed time and any optional
dependency/model requirements. These timings do not estimate paid model cost.
The combined world-construction time includes lexical reference indexes used by
the benchmark; it is not presented as an unavoidable deployment cost of the agent.

Do not call embedding-based candidate construction index-free. Do not call a
labeled-query probe query-free. Any unmeasured semantic preparation cost remains
explicitly unmeasured instead of receiving an extrapolated number.

## Analysis and release

Use query-paired bootstrap intervals with fixed analysis seeds. For multiple
variants or budgets, resample original query units together; report per-corpus
results rather than treating all cells as independent observations. Describe
family-wise multiplicity and exploratory comparisons; do not select a winning
condition after looking at its score.

Human-label sensitivity re-scores preserved traces separately against the
original gold and the independently adjudicated labels. Never overwrite the
original frozen gold. Publish raw disagreements before adjudication where
licensing permits.

Design change, 2026-12-04, made before any label was collected: by author
decision the independent annotator for the 250-query file-selection study is a
model judge, and no human labeler takes part. The judge is the `ultrabrain` agent
configuration (`github-copilot/gpt-6-astra`, maximum reasoning; fallback
`github-copilot/gpt-6-sol`), a different model from the GPT-4.1 system under
evaluation. Each of the ten worksheets goes to a separate judge instance that
receives only the blank worksheet, the labeler instructions, and the pinned
source snapshot. Blindness to the author labels is set by instruction and audited
from each instance's transcript; there is no technical barrier. Raw submissions
are hashed before any comparison. Scoring uses `agreement.py --annotator-kind
model-judge` and `sensitivity.py --labels-kind model-judge`. Results are reported
as agreement between a model judge and the frozen author labels. They are no
substitute for human agreement evidence, and the reviewers' request for
independent human labels stays open.

The judge-label comparisons are deterministic and need no model call, so they may
run before the freeze commit exists. In that case the SHA-256 of this file, the
scorer modules, the frozen gold files, the raw submissions, and the trace receipts
is recorded before the first comparison, and the freeze commit must contain the
same bytes for this file, the scorer modules, and the gold files.

Every result must include configuration, source/gold/prompt digests, model identity
when applicable, query counts, complete traces, and a deterministic analysis
command. Freeze the implementation and this protocol before the first empirical
run. A budget estimate and explicit approval are required before paid model calls.


# Which-key preparation timing

Exploratory wall-clock measurement of exported commit
`8530b8a49f4afde8c481d14f99ed19c5565d13e3`. No timings are taken from the
repository's frozen result tables. All execution and writes are under this directory.

## Code mapping and inputs

- Source loading and summaries: `codebase_bench.load_repo` (line 154), which calls
  `summarize` (line 83), reads eligible files, stats their sizes, and assigns their
  initial directory labels. These operations are timed together. Inputs are the
  pinned directory tree, `INCLUDE_EXTS`, `SKIP_DIRS`, and corpus containers.
- Directory partition: `content_bench.build_directory_assignment` (line 311) calls
  `codebase_bench.shard_key` (line 129). Input: loaded file paths and containers.
  Initial directory labels are also constructed during source loading; this
  separately timed builder is the repository's explicit assignment operation.
- Lexical partition: `content_bench.build_lexical_assignment` (line 315), including
  `_tfidf_vectors`, `lexical_clusters` (line 152), and `top_terms`. Input: file
  summaries and K. TF-IDF, 25 iterations, k-means++ seed 0, and human labels are
  timed together without assigning guessed shares to the individual operations.
- Embeddings: `content_bench.semantic_embeddings` (line 210) creates summary-only
  `bench.Doc` objects and a `bench.DenseRetriever` (line 419).
  `DenseRetriever.__init__` constructs `SentenceTransformer(model_name)`;
  `_load_or_build` (line 493) encodes passages in batches of 64, normalizes them,
  converts them to float32 and writes an NPZ cache. Model: `BAAI/bge-small-en-v1.5`.
  No explicit model revision is passed. `_resolve_model_revision` (line 405)
  records the lexicographically last local snapshot directory, or `unknown`.
  All three exported frozen semantic maps record revision
  `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`; this is provenance of the old maps,
  not a locally loaded model revision.
  Passage text is a leading newline plus summary, capped at 2,200 characters.
  The code documents an expected dimension of 384; that is not a measured dimension.
- Semantic partition: `content_bench.build_semantic_assignment` (line 330) calls
  `semantic_clusters` (line 242), using normalized summary embeddings, K, 25
  iterations, k-means++ seed 0, then builds labels and `CentroidRouter`.
  `freeze_shards` (line 352) writes assignments and a digest. Freeze I/O is outside
  partition timings.
- Router preparation for directory/lexical: `_manifest_for` (line 567) builds
  `CodeManifest`; `codebase_bench.shard_router` (line 235) builds BM25 over shard
  basenames and summaries. Timed separately from partition construction.
- Labeled-query routing/tax: `predictor._score_key_sweep` (line 487), with the
  unchanged `_aggregate_sweep_cell` (line 533). Inputs: files, path map, router,
  labeled query texts/relevant file paths, gold k, and top-k grid (1, 2, 3).
  The sweep includes full-corpus BM25 construction, full ranking, shard routing,
  gold coverage, confined recall, and oracle recall. These are timed together.
  The selector uses `predicted_tax * (1-C)` from `whichkey_predictor.py`.
  Semantic routing uses `CentroidRouter.rank` (line 294), which embeds each query.
- Concentration: `predictor.concentration` (line 48), input per-query gold shard
  counts and K. Timed separately, including constructing counts directly from
  labels and gold. It computes C, one-shard oracle ceiling, and normalized MI.
  Semantic concentration can use the exported frozen semantic map without a model;
  this is explicitly marked as a frozen-map measurement.
- `predictor._build_key` reuses exported frozen lexical/semantic maps in `--joint`
  and the sweeps. `_build_and_freeze_content_shards` builds fresh maps for Django
  and Kubernetes; `whichkey_corpus.build_cells` similarly constructs fresh keys.
  This measurement times fresh content builders at K equal to the actual directory
  shard count, and records comparisons against the exported frozen maps separately.

Corpus inputs (read only):

| Corpus | Snapshot directory | Containers | Gold in exported `src/kb_bench/gold/` |
|---|---|---|---|
| React | `../model-judge-20261204/sources/react` | `packages` | `codebase_multitarget_queries.json` |
| Django | `../model-judge-20261204/sources/django` | `django` | `codebase_multitarget_queries_django.json` |
| Kubernetes | `../model-judge-20261204/sources/kubernetes` | `pkg`, `staging/src/k8s.io` | `codebase_multitarget_queries_kubernetes.json` |

Kubernetes additionally excludes `vendor`, matching `predictor._k8s_skip_dirs`.
Snapshots have `.git`, but the measured loaders only need directory trees.

## Initial measurement: execution and exclusions

Export command: `git -C <repo> archive HEAD | tar -x -C <outdir>/src`.
Interpreter: `<home>/.venvs/kb-bench/bin/python`. No packages installed.
`TMPDIR`, `TMP`, `TEMP`, `XDG_CACHE_HOME`, and bytecode policy keep incidental writes
inside the output directory. `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.

Local `~/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5` does not exist.
A second read-only search of the Hugging Face cache found no bge-small paths.
The prescribed model is unavailable offline; no substitute is used. CPU and GPU
model loading, file-summary embedding, semantic clustering, semantic router
preparation, and semantic routing cannot be measured. Their times and measured
embedding dimensions will be null, never zero or inferred.

Device inventory reports four RTX A6000 GPUs, differing from the stated two GPUs.
No GPU measurement is possible without the prescribed cached model.
Available measured steps execute on CPU with one Python execution thread.
Actual Torch and system thread settings will be recorded in JSON.

There are three repetitions per corpus, serialized in one interpreter process.
The exported embedding cache is checked absent and removed between repetitions
if created. Model absence means no cold embedding run actually occurs.
OS page cache is uncontrolled; input integrity hashing and earlier inspections
warm it. No page-cache flush, CPU pinning, frequency control, or competing-load
control is applied. Timings exclude interpreter startup, module import, input
integrity hashing, and freeze I/O. No full three-key preparation total can be
reported from these partial measurements.

## Initial measurements and semantic follow-up

Three repetitions completed for every available step. Each corpus has 24 labeled
queries, with all relevant paths present. File counts are React 6,582, Django 2,877,
and Kubernetes 10,744. Snapshot commits equal their gold commits, recorded in JSON.
Torch is `2.12.0+cpu`, with 64 intra-operation and 128 inter-operation threads;
the timed available functions execute as single-threaded Python on an
AMD EPYC 7742. The CPU-only Torch build independently prevents a GPU embedding run.

The updated 10-row table reports medians in seconds. `D/L/S` means
directory/lexical/semantic; concentration's S retains the original frozen-map
measurement. Semantic CPU values come from the new fresh-process cohort.
Earlier directory/lexical measurements are unchanged. GPU values remain unmeasured.

| Preparation step | React | Django | Kubernetes |
|---|---:|---:|---:|
| Load sources and construct summaries | 2.129510 | 1.179388 | 6.586257 |
| Directory partition | 0.004800 | 0.001937 | 0.013281 |
| Lexical partition, including TF-IDF and clustering | 8.928643 | 2.347029 | 31.170256 |
| Embedding model load, CPU / GPU | 0.237645 / unmeasured | 0.235974 / unmeasured | 0.232369 / unmeasured |
| Embed all summaries, CPU / GPU | 21.010264 / unmeasured | 10.488647 / unmeasured | 62.193541 / unmeasured |
| Semantic clustering and assignment | 0.221625 | 0.077234 | 0.434277 |
| Build routers, D/L/S | 0.041001 / 0.034633 / 0.018826 | 0.015352 / 0.014465 / 0.005528 | 0.075317 / 0.074834 / 0.041402 |
| Labeled-query routing/tax probe, directory | 0.511120 | 0.150901 | 0.751531 |
| Labeled-query routing/tax probe, L/S | 0.569421 / 1.152957 | 0.149898 / 0.556739 | 0.674350 / 1.310616 |
| Concentration with nominal K, D/L/S | 0.000406 / 0.000067 / 0.000084 | 0.000136 / 0.000066 / 0.000075 | 0.000708 / 0.000071 / 0.000100 |

The initial lexical concentration timing used the number of nonempty shards.
The repository's frozen-map predictor uses nominal K. Three follow-up concentration
timings per corpus use nominal K and replace the summary's lexical concentration
entry. Original measurements are retained under `concentration_lexical_observed_K`.
This correction changes no partition or routing result. The follow-up also records
the exact concentration values and applies them to the stored cells.

## Initial directory/lexical sanity check

The exported `codebase_bench.py` and `content_bench.py --strategy lexical` CLIs were
run on React with explicit `--repo`, multi-target `--gold`, `--containers packages`,
and output CSV paths here. Both exited 0. `sanity.json` contains the complete
commands and output; `sanity-directory.log` and `sanity-lexical.log` retain logs.

Directory K=46 matches every repetition. The lexical CLI reports nominal K=46
but its map contains 45 nonempty shards; the timed map also contains 45.
The literal nominal-versus-observed K comparison is a mismatch, retained as
`available_keys_pass: false`. The path-to-shard map and full freeze digest match
all three repetitions. The CLI's printed digest prefix matches the full file hash:
`6876d781eb0cf1e6ae06ec8be3fc8bdd64c287f8e266fa13de820d93956c0f21`.

Fresh lexical path-to-shard maps match the original exported frozen maps exactly
on all three corpora and all repetitions. Nominal/nonempty lexical K is 46/45
for React, 24/19 for Django, and 72/72 for Kubernetes. No K was tuned to eliminate
empty clusters. Directory K is 46, 24, and 72 respectively.
Semantic frozen metadata K is 46, 24, and 72; fresh semantic K is unmeasured.
The full three-key sanity check and chosen-key comparison are unavailable because
semantic preparation could not run. These sanity CLIs do not print a chosen key.

## Initial limits and checks (historical)

- Unmeasured on both requested devices: model loading and summary embedding.
  Unmeasured downstream: semantic clustering, fresh semantic assignment, semantic
  router construction, and semantic routing/tax probe. No measured dimension,
  complete selector result, or full preparation total is reported.
- Model unavailable offline; no download, package installation, substitution, paid
  API call, or web browsing occurred. The installed Torch build is CPU-only.
  Four GPUs were detected; none was used.
- Semantic concentration uses old frozen labels, not a freshly built semantic
  partition. Nominal K differs from nonempty K for two lexical candidates.
- Three serialized repetitions share one process. OS caches are uncontrolled and
  prewarmed by integrity hashing; CPU affinity, frequency, and external load are
  uncontrolled. Lexical concentration follow-up runs occurred after the main runs.
  Microsecond-scale concentration timings include Python/call overhead and should
  not be treated as stable microbenchmarks.
- Loading includes initial directory labels; lexical assignment combines TF-IDF,
  clustering, and labels; routing combines full BM25 build, retrieval, coverage,
  confined recall, and oracle recall. Imports, startup, freeze I/O, and integrity
  checks are excluded. Model/embedding cache coldness is checked, but no actual
  cold embedding computation occurred.
- All five measurement scripts passed Python syntax compilation. Basedpyright
  analyzed five files with 0 errors and 87 warnings, exiting 1. Warnings remain
  for JSON/untyped repository interfaces and deliberate private-function calls;
  none was suppressed. `diagnostics.json` contains every diagnostic.
- Every median is checked against the three raw recorded values. Unmeasured steps
  are null; measured times are finite and nonnegative.

## Input integrity

Both status commands use `GIT_OPTIONAL_LOCKS=0` to avoid optional index updates:
`git -C <repo> status --short`.
SHA-256 manifests include every regular input file, symlink target, directory,
untracked file, cache entry, and Git metadata. They exclude access-time metadata.
The full manifests are `integrity-before.json` and `integrity-after.json`.

Before:

```text
 M REPRODUCE.md
 M artifact/make_artifact.sh
 M paper/edbt/REVISION-COVERAGE.md
 M paper/edbt/main.tex
 M paper/edbt/response-draft.tex
?? .omo/
?? artifact/package_revision_runs.py
?? kb_bench/revision_report/
?? paper/edbt/figures/revision-boundary.pdf
?? paper/edbt/tables/revision-controls.tex
?? plans/2026-08-12-extract-cost-axis-pager.md
?? results/edbt-revision-runs/
?? resume.md
```

After:

```text
 M REPRODUCE.md
 M artifact/make_artifact.sh
 M paper/edbt/REVISION-COVERAGE.md
 M paper/edbt/main.tex
 M paper/edbt/response-draft.tex
?? .omo/
?? artifact/package_revision_runs.py
?? kb_bench/revision_report/
?? paper/edbt/figures/revision-boundary.pdf
?? paper/edbt/tables/revision-controls.tex
?? plans/2026-08-12-extract-cost-axis-pager.md
?? results/edbt-revision-runs/
?? resume.md
```

Both outputs are identical. The complete byte manifests match: 2,529 repository
entries, 7,912 React entries, 9,934 Django entries, and 30,422 Kubernetes entries.
No input path was added, removed, or changed. `integrity.py after` exited 0.
`finalize.py` exited 0 after recomputing every median from raw repetitions and
requiring all measured times finite/nonnegative and all unavailable steps null.
The final JSON embeds both status outputs, integrity outcome, CLI sanity receipt,
script hashes, commands, raw repetitions, medians, and diagnostic summary.

Executed scripts, in order: `integrity.py before`, `timing.py`, `concentration.py`,
`sanity.py`, `integrity.py after`, `finalize.py`, using the prescribed interpreter
and the output-only/offline environment described above. Diagnostics and syntax
compilation ran after the timed repetitions. The original repository's existing
worktree changes were preserved; execution used only exported HEAD.

## Semantic follow-up protocol

At the user's follow-up request, `huggingface_hub.snapshot_download` downloaded
`BAAI/bge-small-en-v1.5` at revision
`5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`. All three original frozen maps agree
on that revision. `HF_HOME` is this output directory's `hf-home`, and
`HF_HUB_CACHE` is `hf-home/hub`; `HF_XET_CACHE` is `hf-home/xet`.
Only the download command unsets offline variables. Downloaded regular files
total 401,230,512 bytes, with 401,293,312 allocated regular-file bytes at download
completion (directory allocation is excluded).
`model-download.json` records the location, revision, sizes, and download time.
The shared `~/.cache/huggingface` is not used for model loading.

Each semantic repetition starts a fresh process of the prescribed interpreter.
`HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` are restored. CPU computation uses
`OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8`, and `OPENBLAS_NUM_THREADS=8`, with
`TOKENIZERS_PARALLELISM=false`. The thread policy was fixed before timing.
Actual Torch threads and process IDs are recorded per repetition.

`semantic_timing.py` monkeypatches runtime entry points; exported repository source
files are unchanged. Its model factory pins the revision, CPU device, private
cache directory, and `local_files_only=True`. It times the real constructor and
each actual `encode` call. Each child removes the exported embedding cache before
starting and checks the exact NPZ file absent inside `DenseRetriever._load_or_build`.
The file-summary encode call uses the unchanged summary passages, normalization,
and batch size of 64. Cache hashing/write time is excluded from the pure encode
measurement and separately recorded with the embedding pipeline's inclusive total.

Clustering/assignment times the unchanged `build_semantic_assignment`, including
its human labels, centroid matrix, and temporary router. The nested pure
`semantic_clusters` time is also recorded; these two measurements overlap and
must not be added. The actual probe router is built separately by
`predictor._build_key` from the freshly frozen map, reusing just-computed
embeddings. This step includes map loading, labels, final-assignment centroid
means, and `CentroidRouter` construction. It does not reload the model.

The semantic probe times `_score_key_sweep` for the labeled query set and top-k
grid (1, 2, 3). It embeds every scored query once, in addition to full BM25
construction/ranking, coverage, confined recall, and oracle recall. Per-call
query-encoding durations are retained. Source loading, imports, process startup,
freeze writes, and integrity checks are outside these semantic timings.

The original JSON fields remain unchanged; new measurements are added under
`semantic_followup`. `whichkey-timing-before-semantic.json` preserves the exact
previous results. Follow-up integrity uses separate
`integrity-semantic-before.json` and `integrity-semantic-after.json` receipts,
including repository/snapshot byte hashes and shared Hugging Face cache metadata.

## Semantic follow-up outcome and remaining limitations

All nine fresh processes completed successfully. Every repetition computed all
file-summary embeddings from an absent NPZ cache, with measured dimension 384
and float32 output. Each process made one all-summary encode call and 24 query
encode calls. Actual Torch threads were 8 intra-operation and 128 inter-operation.

Every fresh semantic partition matches its original exported frozen map exactly,
in all three repetitions:

| Corpus | Nominal and nonempty K | Identical file assignments | Canonical map digest |
|---|---:|---:|---|
| React | 46 | 6,582 / 6,582 (100%) | `90e6f283495d29ef718a22492eca4c4e3cc62871555acd5a29cfdf96b2128e8d` |
| Django | 24 | 2,877 / 2,877 (100%) | `e3e2618f9586188e2471aafe8b038c1212d0db387f537bb24e1c03c11dda6890` |
| Kubernetes | 72 | 10,744 / 10,744 (100%) | `a0aed0f8be802b3fbd8f66964305f7e164147518677cd75f970a5a58752f5726` |

No parameter, K, or assignment was tuned to obtain these matches. Raw timings,
encode-call durations, cache checks, process IDs, map comparisons, and medians
are recorded under `semantic_followup` in the results JSON.

- GPU measurements remain unavailable because Torch is CPU-only; this follow-up
  measured CPU as requested. No package installation, model substitution, or
  paid API call occurred. Only the prescribed model download used the network.
- OS page/model caches, CPU frequency, affinity, and external load remain
  uncontrolled. Three repetitions provide exploratory timings. Earlier lexical
  timings share one process; these semantic repetitions each use a fresh process
  with the stated thread policy.
- Model loading excludes imports/process startup. Pure summary encoding excludes
  NPZ hashing/writes. Inclusive embedding-compute/cache-write and pipeline times
  are also recorded in JSON. These inclusive and nested measurements must not
  be added together.
- The clustering/assignment builder includes its temporary router; its nested
  pure-clustering median is 0.200747 s (React), 0.065129 s (Django), and
  0.373800 s (Kubernetes). The separate actual probe-router timing uses final
  assignment centroid means and reuses computed embeddings.
- The routing/tax probe includes one embedding per query, full BM25 build/ranking,
  gold coverage, confined recall, and oracle recall. Source loading, freeze writes,
  imports/startup, and integrity checks are excluded. No complete preparation
  total is inferred by summing medians across these cohorts.
- Original concentration measurements and lexical nominal/nonempty K distinctions
  remain unchanged. Semantic concentration in the summary is the earlier
  frozen-map timing.
- Shared-cache isolation is checked through metadata (mode, size, modification
  time, change time, and symlink targets), not a full hash of shared model bytes.
  Repository/snapshot integrity uses full file-content hashes.

Follow-up `git status --short` before and after produced exactly the Before and
After output blocks in the Input integrity section above. Both full outputs are
also embedded under `semantic_followup.input_integrity`. The follow-up byte
manifests match for all repository and snapshot entries; no path changed.
Shared Hugging Face cache metadata also matches. `semantic_integrity.py after`
exited 0. The separate full receipts are `integrity-semantic-before.json` and
`integrity-semantic-after.json`.

All four semantic scripts passed syntax compilation. Final Basedpyright diagnostics
reported 0 errors and 132 warnings, exiting 1; warnings for JSON/untyped interfaces
and private-function instrumentation were retained without suppression in
`diagnostics-semantic-final.json`. `merge_semantic.py` exited 0 after validating
nine distinct processes, absent embedding-cache files, actual encode calls,
three-run medians, input integrity, and equality of every earlier JSON field.

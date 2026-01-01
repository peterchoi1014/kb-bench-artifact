# RESULTS — 3rd-corpus (kubernetes, Go) generalization at scale (experiment 4)

> Generated 2026-06-17 from `kb_bench/predictor.py --generalize3`. Two **separate**, independently
> pre-registered claims are tested and reported **mechanically** (numbers + PASS/FAIL per
> criterion); there is deliberately **NO combined verdict** and **no post-hoc predictor swap / no
> tuning against scores**. Deterministic (byte-identical re-runs; the program prints a
> `REPORT-DIGEST` line over every key number — here `0aff4df2d9a98314…`).
> Direct successor to **`RESULTS-second-repo-generalization.md`** (experiment 3, django), which
> replicated the 9-cell ordinal predictor on a 2nd repo. Experiment 4 adds a **3rd corpus that is
> larger and in a different language** (kubernetes/kubernetes, Go) to (G1) confirm the systems
> I/O-reduction holds at scale and (G2) widen the ordinal predictor's generalization.
>
> **Reproduce:**
> ```bash
> # React (run-1/run-2 repo) + django (2nd repo), pinned
> git clone https://github.com/facebook/react.git kb_bench/.cache/repos/react
> git -C kb_bench/.cache/repos/react checkout ad78e251e2f64638a326c038fe130b5ed00a2726
> git clone https://github.com/django/django.git kb_bench/.cache/repos/django
> git -C kb_bench/.cache/repos/django checkout 879e5d587b84e6fc961829611999431778eb9f6a   # tag 4.2
> # Kubernetes (3rd repo), shallow clone pinned to the v1.29.0 tag
> git clone --depth 1 --branch v1.29.0 https://github.com/kubernetes/kubernetes.git \
>     kb_bench/.cache/repos/kubernetes      # -> commit 3f7a50f38688eb332e2a1b013678c6435d539ae6
> # Run experiment 4 (semantic key needs the venv with torch + bge-small; first run embeds ~10744 files)
> ~/.venvs/kb-bench/bin/python kb_bench/predictor.py --generalize3
> # G1 read-budget reproduced standalone (torch-free, byte-identical G1 numbers):
> python3 kb_bench/codebase_bench.py --repo kb_bench/.cache/repos/kubernetes \
>     --gold kb_bench/gold/codebase_multitarget_queries_kubernetes.json \
>     --containers "pkg,staging/src/k8s.io" --skip-extra-dirs vendor
> # Integrity / regression (all byte-identical to experiments 1–3)
> ~/.venvs/kb-bench/bin/python kb_bench/predictor.py --generalize      # exp-3 react+django, byte-identical
> ~/.venvs/kb-bench/bin/python kb_bench/predictor.py --spread-sweep    # React run-2, byte-identical
> ~/.venvs/kb-bench/bin/python kb_bench/predictor.py --joint           # React run-1, byte-identical
> python3 kb_bench/bench.py --self-test                                # PASS
> python3 kb_bench/content_bench.py --self-test                        # PASS
> ```

## Why this memo exists

Experiments 1–3 established, on **two** repos (facebook/react JS monorepo, django/django Python
framework), that the parameter-free `β·ρ` predictor (β = full-corpus recall, ρ = routing coverage)
**ordinally** predicts the read-budget routing tax across 9 cells (3 shard keys ×
`route_topk ∈ {1,2,3}`): Spearman 0.95 (react) and 0.933 (django; pooled 0.931). Both repos are
small (≤ 6.6 k files) and web-stack. That leaves two open questions a systems lead cares about:

1. **Does the read-budget I/O-reduction hold at LARGER scale?** The directory-sharded
   monolithic-vs-router read-budget win was only shown on ≤ 6.6 k-file repos. **Experiment 4
   (G1)** re-measures it on kubernetes/kubernetes — **10 744 indexed files, K = 72 directory
   shards**, ~1.6× react's file count and structurally different (flat package directories under
   `pkg/`, `staging/src/k8s.io/<module>/…`, `cmd/`, `plugin/`; no monorepo `packages/` container).

2. **Does the ordinal predictor generalize to a 3rd, larger, different-language corpus?**
   Two web-stack repos cannot tell a language-/ecosystem-robust law from a two-repo coincidence.
   **Experiment 4 (G2)** re-runs the identical 9-cell design on Go.

`G1` and `G2` are **separate claims**. Each is reported PASS/FAIL on its own; neither gates the
other. Note the labels differ from experiment 3: exp-4 **G1 = systems read-budget** (was the
codebase-bench metric), exp-4 **G2 = the 9-cell ordinal Spearman** (which was exp-3's "G1").

## Pre-registration (verbatim — FIXED before any scoring)

> - **G1 (systems I/O-reduction at scale).** On the 3rd corpus, report the directory-sharded read-budget numbers (monolithic flat manifest vs router→dir-shard, oracle and BM25-routed), full-corpus Recall@10, and the read-budget frontier. **G1 PASS iff oracle-routing mean read-reduction ≥ 50%.**
> - **G2 (ordinal predictor generalizes to a 3rd corpus).** Run 3 shard keys × route_topk∈{1,2,3} = 9 cells (identical design to experiment 3). **G2 PASS iff Spearman(predicted_tax, measured_tax) ≥ 0.9 over the 9 cells.**
> - **Secondary, REPORT-ONLY (not gating):** pooled 27-cell (react+django+go) Spearman(predicted_tax, measured_tax); and purity/demotion (P_key, D_key) on the Go corpus as a 3rd data point for the demoted confinement-competition mechanism (reuse the exp-3 metric definitions).
> - G1 and G2 are SEPARATE claims; report each PASS/FAIL mechanically; NO combined verdict; NO tuning against scores.

## Integrity protocol (blind / frozen / unchanged harness)

- **Blind gold, committed before any scoring code.** `kb_bench/gold/codebase_multitarget_queries_kubernetes.json`
  (24 multi-target Go queries, `|R| ∈ [2,6]`, each genuinely cross-cutting and each spanning ≥ 2
  directory shards) was authored by reading kubernetes source **only**, at the pinned commit, then
  **committed alone** (`fb34142`, *"test: add blind multi-target kubernetes gold (frozen)"*)
  **before** the experiment-4 scoring code existed. Git history is the blindness proof. Distribution:
  `|R|` = {2:3, 3:20, 4:1}; directory-shard span = {2 shards:21, 3 shards:3}; the gold collectively
  touches **23 distinct directory shards** across `pkg/`, `staging/src/k8s.io/*`, `cmd/`, `plugin/`.
- **Pinned corpus.** kubernetes shallow-cloned at tag **`v1.29.0`** (annotated tag object
  `3e3347e1cc3965cea360d84a25a6091fd452c3fd`) → commit
  **`3f7a50f38688eb332e2a1b013678c6435d539ae6`**. **10 744 files indexed** (10 450 `.go`, 287 `.md`,
  7 `.py`). `.cache` is gitignored (corpus + embeddings not committed).
- **`vendor/` skipped for this corpus only.** k8s `vendor/` is generated copies of other modules,
  not source, so `vendor` is added to the skip set **for this run only** via a new per-run
  `skip_dirs` parameter — the default-`None` path leaves react/django file sets unchanged (django
  has 68 legitimately-indexed files with a `vendor/` path segment, e.g.
  `django/contrib/admin/static/admin/js/vendor/…`, which a global skip would have dropped).
- **`K` chosen a-priori from the directory layout.** k8s' top level is shallow (everything under
  `staging/src` is one `src` directory), so a one-level-deep container rule is degenerate
  (`staging/src` alone = 56.3 % of files). The directory shard key therefore uses a **multi-segment
  container** `containers = {"pkg", "staging/src/k8s.io"}`, sharding at `pkg/<x>` and
  `staging/src/k8s.io/<module>`. This yields **K = 72 directory shards** (target band 30–80; max
  shard `staging/src/k8s.io/client-go` = 18.4 % < 60 %; only 3 singletons → non-degenerate). The
  content keys (semantic, lexical) use **the same K = 72** (a-priori, exactly as content_bench's
  K-matches-K rule). The generalized `shard_key` is **byte-identical** to the original single-segment
  rule on react (6582 files) and django (2877 files) — 0 mismatches.
- **Fresh Go content shards, content-only & frozen.** Semantic = deterministic numpy cosine k-means
  (`KMEANS_SEED=0`, 25 iters) over bge-small file-summary embeddings; lexical = stdlib TF-IDF k-means
  (seed 0). Both reuse content_bench's **unchanged** builders, are blind to the gold, and are frozen
  to `data/kubernetes-content-shards-{semantic,lexical}.json` (semantic sha `fcf36a8026edaf82…`,
  lexical sha `d1c8dd679992d2bc…`; byte-identical on rebuild). Routers: directory + lexical =
  BM25-over-shard; semantic = centroid router (centroids = L2-normalised shard-embedding means) —
  exactly as experiments 2–3.
- **Unchanged core; experiments 1–3 byte-identical.** All scoring is `bench.py`'s untouched BM25 +
  `recall_at_k` (k = 10). `β` (recall_full) is asserted identical across every (key, topk) k8s cell.
  `predictor.py --generalize` (`4a1385e45d24a600…`), `--spread-sweep` (`a78134908333a3d3…`),
  `--joint` (`ad1cee64c307033b…`) and `--vault` (`7eb776263b485cb3…`) remain **byte-identical** (the
  new parametrisation defaults preserve all prior paths). `bench.py --self-test` and
  `content_bench.py --self-test` both **PASS**.

---

## G1 — kubernetes directory-sharded read-budget (systems I/O-reduction at scale)

Repo kubernetes @ `3f7a50f38688`, 24 blind multi-target queries, k = 10, budget = 20480 B/read,
**K = 72** directory shards. Router (shard list) = 1 read; flat manifest = 102 reads; per-dir-shard
reads min/median/max = 1/1/21.

```
regime                          mean manifest   mean total     R@10
monolithic (flat listing)             102.00       110.92    0.194
sharded — oracle routing               12.79        21.71    0.194
sharded — BM25 routing (top3)          18.04        26.96    0.181
```

- **read reduction (oracle routing): 80.4 %**   (BM25 top-3 routing): 75.7 %
- full-corpus **Recall@10 = 0.194** (sharding-independent)
- routing recall: top-1 = 0.583, top-3 = 0.667

### Read-budget frontier (recall is budget-invariant)

```
 budget(B)   mono.tot   oracle.tot   reduction    R@10
      4096     546.00        92.33       83 %     0.194
      8192     274.33        48.17       82 %     0.194
     16384     138.12        26.25       81 %     0.194
     20480     110.92        21.71       80 %     0.194   <- default
     32768      70.50        15.12       79 %     0.194
     65536      36.29         9.75       73 %     0.194
```

**G1 criterion:** oracle-routing mean read-reduction = **80.4 % ≥ 50 % → PASS.** The reduction is
73–83 % across the whole budget frontier; at scale (10 744 files, K = 72) the flat manifest costs
102 reads/query while oracle dir-routing reads 1 router + the gold's own shards (~12.8 reads), a
~5–6× I/O reduction at the same recall. (The G1 numbers are reproduced byte-identically by the
torch-free standalone `codebase_bench.py` command in the reproduce block.)

> Note: full-corpus Recall@10 = 0.194 is low — k8s is a hard retrieval target for plain BM25 (many
> short, similarly-named generated/boilerplate Go files), and these are deliberately *cross-cutting*
> multi-target queries (|R| up to 4 spanning ≥ 2 shards). G1 is a **read-budget / I/O** claim at
> fixed recall, not a recall claim; the recall is reported, not gated.

---

## G2 — kubernetes 9-cell ordinal predictor

Repo kubernetes @ `3f7a50f38688`, 24 blind multi-target queries, k = 10, `route_topk` grid {1,2,3}.
Columns: `C` = relevance concentration, `beta` = recall_full, `ceil` = a-priori spread ceiling,
`predOR/measOR` = predicted/measured oracle recall, `predRR/measRR` = predicted/measured routed
recall, `resid` = measRR − predRR, `predTax/measTax` = (beta − predRR/measRR)·100, `rEff` = routing
efficiency. Format identical to experiments 2–3.

```
key        topk      C   beta   ceil  predOR  measOR  predRR  measRR   resid predTax measTax   rEff
---------------------------------------------------------------------------------------------------
directory     1  0.837  0.194  0.608   0.123   0.347   0.076   0.174  +0.098    11.9     2.1  0.486
directory     2  0.837  0.194  0.958   0.190   0.306   0.100   0.194  +0.094     9.4     0.0  0.402
directory     3  0.837  0.194  1.000   0.194   0.333   0.119   0.181  +0.062     7.6     1.4  0.476
semantic      1  0.807  0.194  0.510   0.109   0.333   0.038   0.076  +0.038    15.6    11.8  0.204
semantic      2  0.807  0.194  0.847   0.176   0.476   0.052   0.174  +0.122    14.2     2.1  0.336
semantic      3  0.807  0.194  1.000   0.194   0.476   0.072   0.208  +0.136    12.2    -1.4  0.358
lexical       1  0.808  0.194  0.514   0.100   0.306   0.038   0.111  +0.073    15.6     8.3  0.297
lexical       2  0.808  0.194  0.837   0.161   0.455   0.038   0.111  +0.073    15.6     8.3  0.232
lexical       3  0.808  0.194  1.000   0.194   0.497   0.038   0.111  +0.073    15.6     8.3  0.222
```

**G2 criterion:** `Spearman(predicted_tax, measured_tax)` over the 9 k8s cells
= **0.8358 < 0.9 → FAIL.**

The ordinal relationship is in the right direction (semantic/lexical predicted taxes > directory's,
and the directory cells carry the smallest measured tax), but it falls short of the 0.9 bar. Two
structural features of the k8s cells degrade the rank correlation (reported, not tuned):
the **lexical** router returns the same recall_routed (0.111) at every `route_topk`, giving three
tied `measTax = 8.3` and three tied `predTax = 15.6`; and the **directory** measured tax is
non-monotone in `route_topk` (2.1 → 0.0 → 1.4) against a monotone-decreasing predicted tax. At
n = 9 with single-digit per-cell event counts, those ties + one inversion are enough to pull
Spearman from the ≥ 0.9 seen on react (0.95) and django (0.933) down to 0.836.

---

## Secondary signals (report-only — NOT gating)

### Pooled 27-cell Spearman

Pooled react + django + go **27-cell** `Spearman(predicted_tax, measured_tax)` = **0.9616**.
Across all three repos the predictor stays strongly ordinal; the k8s-only 9-cell falls below 0.9
while the pooled relationship (which has more dynamic range and fewer ties) remains high. (Pooled is
report-only and explicitly does **not** rescue the per-corpus G2.)

### Kubernetes purity `P_key` / demotion `D_key` (3rd data point for the demoted mechanism)

Reusing the experiment-3 definitions. `P_key` = mean over shards (≥ 2 files) of the mean cosine of
member files' bge-small summary embeddings to the L2-normalised shard centroid (the **same**
embeddings for all three keys). `D_key` = oracle-confined demotion rate = (#demotion events) /
(#opportunities), pooled over the 24 multi-target queries (`events/opportunities` in parentheses).

```
metric        directory     semantic      lexical
-------------------------------------------------
P_key            0.8602       0.9026       0.8860
D_key            0.1224       0.0909       0.0545     (directory 6/49, semantic 5/55, lexical 3/55)
```

On the Go corpus the exp-3 purity ordering **`P_semantic (0.9026) > P_directory (0.8602)`** holds
(as it did on both react and django), and the demotion ordering
**`D_directory (0.122) > D_semantic (0.091)`** also holds here. This is a 3rd data point for the
*confinement-competition* mechanism that experiment 3 reported as **demoted** (its demotion leg did
not generalize react→django). It is **report-only and low-power** (single-digit event counts: a
one-event swing moves any `D_key` by ~2 pts), so it neither confirms nor refutes the mechanism; it is
logged for the operator's running tally.

---

## Mechanical pre-registered outcomes (separate claims; NO combined verdict)

| Claim | Criterion | Number | PASS/FAIL |
|---|---|---|---|
| **G1** | oracle-routing mean read-reduction ≥ 50 % (k8s, K = 72, 10 744 files) | **80.4 %** | **PASS** |
| **G2** | Spearman(predTax, measTax) over 9 k8s cells ≥ 0.9 | **0.8358** | **FAIL** |

Secondary (report-only): pooled react+django+go 27-cell Spearman = **0.9616**; k8s purity
`P_sem 0.9026 > P_dir 0.8602`; k8s demotion `D_dir 0.122 > D_sem 0.091 > D_lex 0.055` (low-power).

`REPORT-DIGEST sha256=0aff4df2d9a98314fc1f8e6ecba4b3550db2f6e34750deb648e08b0bf9e4581a`

This memo presents numbers + each pre-registered criterion's mechanical PASS/FAIL and **STOPS for
operator review**. No final research verdict is pronounced here.

---

## Honest threats to validity

- **Single author, single 3rd corpus.** The 24 k8s multi-target queries were authored by one person
  reading source; "genuinely cross-cutting, every file co-answers" is a judgement call. Generalization
  is now across three repos, but each language is represented once.
- **k8s shard-granularity is a chosen knob.** `containers = {"pkg", "staging/src/k8s.io"}` was picked
  *a-priori* to land K in the 30–80 band and avoid the degenerate one-level `staging/src` (56.3 % in
  one shard), but it is a layout-dependent choice. A shallower or deeper container rule would change
  K, the directory partition, the per-shard read distribution, and plausibly both the G1 reduction
  and the G2 directory cells. K = 72 is a property of k8s' top-level layout under this rule, not a
  tuned-against-scores value (the gold was frozen before any K-dependent number was seen).
- **`route_topk` is a proxy** for a tighter per-query read budget (how many shards an agent can
  afford to open), not a literal byte budget. The 9-cell ordinal claim is about this proxy.
- **G2's FAIL is partly a tie/inversion artefact at n = 9.** The lexical router's flat
  recall-vs-topk and the directory key's one non-monotone cell create ties and a single inversion
  that, at nine points with single-digit event counts, drag Spearman below 0.9. This means the
  per-corpus 9-cell test is **low-resolution**, not that the predictor is directionally wrong here
  (it is not — the pooled 27-cell is 0.962). Read the k8s G2 FAIL as "the ≥ 0.9 bar is not met on
  this corpus's 9 cells", nothing stronger.
- **Recall is low on k8s (R@10 = 0.194).** Plain BM25 over terse, near-duplicate Go filenames is a
  weak retriever for cross-cutting queries; G1 is a read-budget claim at *fixed* recall, but the low
  absolute recall means the routing-tax differences the 9-cell test must rank are themselves small
  (single-digit points), which compounds the n = 9 resolution problem above.
- **Purity metric favours the semantic partition by construction.** `P_key` uses bge-small *summary*
  embeddings — the same embeddings the semantic shards were built from — so `P_semantic` is expected
  to lead; this is the inherent, pre-registered asymmetry from experiment 3, carried over unchanged.
- **Embeddings need the venv/torch + a one-time ~10 744-file embed.** The semantic key is not
  torch-free; only the directory/lexical/self-test paths are. Determinism is preserved by caching
  embeddings under `.cache` and freezing the content maps (byte-identical re-runs verified).

## Spec deviations

- **Deepened the `staging` container to a multi-segment prefix.** The spec suggested sharding "one
  level deeper under the big ones, e.g. containers={pkg,staging,cmd,test,plugin,third_party}". A
  one-level rule is degenerate for k8s because `staging/src/<everything>` collapses to a single
  `staging/src` shard (56.3 % of files). The directory key was therefore generalized to accept
  **multi-segment containers** and run with `containers = {"pkg", "staging/src/k8s.io"}`, sharding at
  `staging/src/k8s.io/<module>`. Result: **K = 72** (in the 30–80 target band, max shard 18.4 %), a
  non-degenerate fan-out. The generalized `shard_key` is **byte-identical** to the original on react
  and django (0 mismatches over 9 459 files), so no prior result changes.
- **`vendor/` skipped for this corpus only** via a new per-run `skip_dirs` parameter (default `None`
  → unchanged behaviour), because k8s `vendor/` is generated copies and a *global* skip would have
  dropped 68 legitimately-indexed django files with a `vendor/` path segment.
- **kubernetes was used (no fallback).** The spec's `golang/go` fallback was not needed — the clone
  succeeded, embedding all 10 744 file summaries was feasible, and the sharding is non-degenerate.
- No other deviations. The harness core is unchanged, experiments 1–3 outputs are byte-identical,
  both self-tests PASS, and the k8s run is deterministic (byte-identical re-runs; identical content
  shard shas).

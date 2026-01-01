# RESULTS — 2nd-repo (django) generalization + confinement-competition (experiment 3)

> Generated 2026-06-17 from `kb_bench/predictor.py --generalize`. Two **separate**, independently
> pre-registered claims are tested and reported **mechanically** (numbers + PASS/FAIL per
> criterion); there is deliberately **NO combined verdict** and **no post-hoc predictor swap**.
> Deterministic (byte-identical re-runs; the program prints a `REPORT-DIGEST` line over every key
> number — here `4a1385e45d24a600…`).
> Direct successor to **`RESULTS-spread-binding.md`** (run 2) and **`RESULTS-joint-decomposition.md`**
> (run 1), which established the predictor and the mechanism on a single repo (facebook/react).
>
> **Reproduce:**
> ```bash
> # React (run-1/run-2 repo), pinned
> git clone https://github.com/facebook/react.git kb_bench/.cache/repos/react
> git -C kb_bench/.cache/repos/react checkout ad78e251e2f64638a326c038fe130b5ed00a2726
> # Django (2nd repo), pinned to the 4.2 LTS tag
> git clone https://github.com/django/django.git kb_bench/.cache/repos/django
> git -C kb_bench/.cache/repos/django checkout 879e5d587b84e6fc961829611999431778eb9f6a   # tag 4.2
> # Run experiment 3 (semantic key needs the venv with torch + bge-small)
> ~/.venvs/kb-bench/bin/python kb_bench/predictor.py --generalize
> # Integrity / regression
> ~/.venvs/kb-bench/bin/python kb_bench/predictor.py --spread-sweep    # React run-2, byte-identical
> ~/.venvs/kb-bench/bin/python kb_bench/predictor.py --joint           # React run-1, byte-identical
> python3 kb_bench/bench.py --self-test                                # PASS
> python3 kb_bench/content_bench.py --self-test                        # PASS
> ```

## Why this memo exists

Runs 1–2 left **two** weaknesses:

1. **The ordinal predictor was n = 9 on a SINGLE repo.** Run 2 showed that the parameter-free
   `β·ρ` predictor (β = full-corpus recall, ρ = routing coverage) **ordinally** predicts the
   read-budget "routing tax" across 9 cells (3 shard keys × `route_topk ∈ {1,2,3}`) on
   facebook/react, Spearman 0.95. A single repo cannot tell ordinal lawfulness from a one-repo
   coincidence. **Experiment 3 (GOAL 1) re-runs the identical 9-cell design on a structurally
   different repo — django/django (a Python framework, not a JS monorepo).**

2. **The unifying mechanism — CONFINEMENT-COMPETITION — was only seen in passing.** Runs 1–2
   argued that confining BM25 to shards changes the *competitor set*: adding a shard injects
   competitor docs (scored with full-corpus IDF) that can DEMOTE relevant docs out of the read
   budget, and that this is **key-dependent** (impure directory shards inject more competition than
   pure semantic shards). That was inferred from a non-monotonicity dip, never measured directly.
   **Experiment 3 (GOAL 2) measures it directly** via two retrieval-free / routing-free statistics:
   **shard purity** `P_key` and **oracle-confined demotion rate** `D_key`.

`G1` and `G2` are **separate claims**. Each is reported PASS/FAIL on its own; neither gates the
other.

## Pre-registration (verbatim — FIXED before any scoring)

> GOAL 1 (generalize the ordinal predictor): on a 2nd repo, run 3 shard keys × route_topk∈{1,2,3} = 9 cells.
>   G1 PASS iff Spearman(predicted_tax, measured_tax) ≥ 0.9 over the 9 cells. (Secondary, report-only: pooled react+django 18-cell Spearman.)
> GOAL 2 (confinement-competition, measured directly):
>   - Shard purity P_key = mean over shards (with ≥2 files) of [mean cosine-to-centroid of member files' bge-small summary embeddings], computed from the SAME embeddings for ALL three keys (including directory — measures how topically coherent each directory is).
>   - Demotion (oracle-confined, to isolate competition from routing): greedy-oracle confinement routes to the gold's OWN shards, top-t by relevant-file count. For each query, each relevant file f, each t→t+1 where f's shard ∈ oracle-top-t (so f is covered at both t and t+1): a DEMOTION EVENT = f ∈ top-k under oracle-confine(t) but f ∉ top-k under oracle-confine(t+1). D_key = (#demotion events)/(#opportunities), pooled over the multi-target gold.
>   - G2a PASS iff P_semantic > P_directory (report lexical too).
>   - G2b PASS iff D_directory > D_semantic on BOTH react AND django.
>   - Secondary (report-only): Spearman(P_key, D_key) < 0 over 3 keys × 2 repos = 6 points; and replicate the run-2 non-monotonicity signature (directory measured_oracle_recall non-monotone in route_topk; semantic monotone) on django.
> G1 and G2 are SEPARATE claims — report each PASS/FAIL honestly; NO combined verdict; NO post-hoc predictor swap; NO tuning against scores.

## Integrity protocol (blind / frozen / unchanged harness)

- **Blind gold, committed before any scoring code.** `kb_bench/gold/codebase_multitarget_queries_django.json`
  (24 multi-target Python queries, `|R| ∈ [2,6]`, each spanning ≥ 2 directory shards) was authored
  by reading django source **only**, at the pinned commit, then **committed alone** (`3574408`,
  *"test: add blind multi-target django gold (frozen)"*) **before** the experiment-3 scoring code
  existed. Git history is the blindness proof.
- **Pinned corpus.** django pinned to tag **`4.2`** (LTS) → annotated tag object
  `cc55e4bd68fe1a18f4ecce1bf1becab15bb2775b` → commit
  **`879e5d587b84e6fc961829611999431778eb9f6a`**. 2877 files indexed. `.cache` is gitignored (corpus
  not committed). React pinned at `ad78e251e2f64638a326c038fe130b5ed00a2726` (run-1/run-2 corpus).
- **`K` chosen a-priori.** The django directory shard key uses `containers={"django"}`, so files
  shard at `django/<subpackage>` (e.g. `django/db`, `django/forms`, `django/template`) — mirroring
  React's `packages` container rule. The harness computes **K = 24 directory shards** for django;
  the content keys (semantic, lexical) use **the same K = 24** (a-priori, exactly as
  content_bench's K = 46-matches-46 on React). Non-degenerate (≥ 8).
- **Fresh django content shards, content-only & frozen.** Semantic = deterministic numpy cosine
  k-means (`KMEANS_SEED=0`, 25 iters) over bge-small file-summary embeddings; lexical = stdlib
  TF-IDF k-means (seed 0). Both reuse content_bench's **unchanged** builders, are blind to the gold,
  and are frozen to `data/django-content-shards-{semantic,lexical}.json`
  (semantic sha `8af34b00a1d75646…`, lexical sha `79510200f0cbf871…`; byte-identical on rebuild).
  Routers: directory + lexical = BM25-over-shard; semantic = centroid router (centroids =
  L2-normalised shard-embedding means) — exactly as run 2.
- **Unchanged core; React byte-identical.** All scoring is `bench.py`'s untouched BM25 +
  `recall_at_k` (k = 10). `β` (recall_full) is asserted identical across every (key, topk) django
  cell. `predictor.py --joint` (`ad1cee64c307033b…`) and `--spread-sweep`
  (`a78134908333a3d3…`) remain **byte-identical** (the new parametrisation defaults preserve the
  React paths). `bench.py --self-test` and `content_bench.py --self-test` both **PASS**.

---

## GOAL 1 — django 9-cell table

Repo django @ `879e5d587b84`, 24 blind multi-target queries, k = 10, `route_topk` grid {1,2,3}.
Columns: `C` = relevance concentration, `beta` = recall_full, `ceil` = a-priori spread ceiling,
`predOR/measOR` = predicted/measured oracle recall, `predRR/measRR` = predicted/measured routed
recall, `resid` = measRR − predRR, `predTax/measTax` = (beta − predRR/measRR)·100, `rEff` = routing
efficiency. Format identical to run 2.

```
key        topk      C   beta   ceil  predOR  measOR  predRR  measRR   resid predTax measTax   rEff
---------------------------------------------------------------------------------------------------
directory     1  0.744  0.431  0.535   0.231   0.431   0.125   0.250  +0.125    30.6    18.1  0.532
directory     2  0.744  0.431  0.875   0.375   0.611   0.171   0.236  +0.065    25.9    19.4  0.437
directory     3  0.744  0.431  1.000   0.431   0.681   0.227   0.306  +0.079    20.4    12.5  0.528
semantic      1  0.773  0.431  0.583   0.255   0.444   0.083   0.139  +0.056    34.7    29.2  0.286
semantic      2  0.773  0.431  0.861   0.384   0.583   0.125   0.181  +0.056    30.6    25.0  0.371
semantic      3  0.773  0.431  1.000   0.431   0.625   0.181   0.292  +0.111    25.0    13.9  0.444
lexical       1  0.726  0.431  0.493   0.227   0.354   0.139   0.257  +0.118    29.2    17.4  0.606
lexical       2  0.726  0.431  0.833   0.370   0.514   0.213   0.306  +0.093    21.8    12.5  0.533
lexical       3  0.726  0.431  1.000   0.431   0.611   0.292   0.375  +0.083    13.9     5.6  0.639
```

**G1 criterion:** `Spearman(predicted_tax, measured_tax)` over the 9 django cells
= **0.9328** ≥ 0.9 → **PASS**.

**Secondary (report-only):** pooled React + django **18-cell** `Spearman(predTax, measTax)`
= **0.9308**.

---

## GOAL 2 — confinement-competition (purity + demotion), both repos

### Shard purity `P_key`
`P_key` = mean over shards (≥ 2 files) of the mean cosine of member files' bge-small summary
embeddings to the L2-normalised shard centroid. **The SAME embeddings are used for all three keys**
of a repo (only the partition labels change), so this isolates how topically coherent each key's
shards are — including the directory key (how topically coherent each `django/<subpackage>` is).

```
repo       directory    semantic     lexical
--------------------------------------------
react         0.8383      0.8942      0.8813
django        0.8536      0.9025      0.8750
```

**G2a criterion:** `P_semantic > P_directory` → react (0.8942 > 0.8383) = True,
django (0.9025 > 0.8536) = True → **PASS**.
(Mechanically requires the ordering on BOTH repos; it holds on both — see *Spec deviations*.)

### Oracle-confined demotion rate `D_key`
Greedy-oracle confinement routes **only** to the gold's own shards (top-t by relevant-file count),
isolating *competition* from *routing*. A DEMOTION EVENT = a relevant file f, already covered at
oracle level t, falls out of the top-k read budget at level t+1 (i.e. injecting the (t+1)-th shard's
full-corpus-scored competitors pushes f out). `D_key` = (#events)/(#opportunities), pooled over the
24 multi-target queries. `(events/opportunities)` shown in parentheses.

```
repo       directory          semantic           lexical
--------------------------------------------------------
react      0.1795 (7/39)      0.1562 (5/32)      0.1053 (4/38)
django     0.0893 (5/56)      0.1200 (6/50)      0.0508 (3/59)
```

**G2b criterion:** `D_directory > D_semantic` on BOTH repos → react (0.1795 > 0.1562) = True,
django (0.0893 > 0.1200) = **False** → **FAIL**.

### Secondary signals (report-only)
- `Spearman(P_key, D_key)` over the 6 points (3 keys × 2 repos) = **+0.0286** (pre-registered
  expectation was < 0 — *not* supported; essentially no monotone purity→demotion relationship at
  n = 6).
- Run-2 non-monotonicity signature (`measured_oracle_recall` vs `route_topk`):

  ```
  react   directory  OR=[0.330, 0.552, 0.524]  -> NON-MONOTONE   (replicates run 2)
  react   semantic   OR=[0.490, 0.625, 0.653]  -> monotone       (replicates run 2)
  react   lexical    OR=[0.479, 0.580, 0.625]  -> monotone
  django  directory  OR=[0.431, 0.611, 0.681]  -> monotone       (does NOT replicate)
  django  semantic   OR=[0.444, 0.583, 0.625]  -> monotone
  django  lexical    OR=[0.354, 0.514, 0.611]  -> monotone
  ```
  The React directory non-monotone dip reproduces exactly; on django **no** key is non-monotone, so
  the signature does **not** replicate.

---

## Mechanical pre-registered outcomes (separate claims; NO combined verdict)

| Claim | Criterion | Number | PASS/FAIL |
|---|---|---|---|
| **G1** | Spearman(predTax, measTax) over 9 django cells ≥ 0.9 | 0.9328 | **PASS** |
| **G2a** | P_semantic > P_directory (both repos) | react T, django T | **PASS** |
| **G2b** | D_directory > D_semantic on BOTH react AND django | react T, django **F** | **FAIL** |

Secondary (report-only): pooled 18-cell Spearman = 0.9308; Spearman(P,D) over 6 pts = +0.0286
(expected < 0, not supported); run-2 non-monotonicity signature does not replicate on django.

`REPORT-DIGEST sha256=4a1385e45d24a6003118eacb8cc72794bba2e9c846f22833ba43ece71613e6ef`

This memo presents numbers + each pre-registered criterion's mechanical PASS/FAIL and **STOPS for
operator review**. No final research verdict is pronounced here.

---

## Honest threats to validity

- **n is still small for G2.** Purity is n = 6 points (3 keys × 2 repos) for the secondary
  Spearman; demotion pools only 32–59 opportunities per (repo, key), so single-digit event counts
  drive `D_key` (e.g. django directory 5/56 vs semantic 6/50 — a one-event swing flips the
  ordering). G2b's django FAIL and the near-zero Spearman(P,D) should be read as *low-power*, not
  decisive refutations.
- **Two repos, one author.** Both the React and django multi-target golds were authored by a single
  person; "genuinely cross-cutting" is a judgement call. Generalization is across two repos only.
- **django-specific shard granularity.** Under `containers={"django"}`, files shard one level deep
  at `django/<subpackage>`, so e.g. all of `django/contrib/auth/*` collapses into ONE shard
  `django/contrib`. This forced the gold to cross django subpackages (not stay within one) and makes
  K = 24 a property of django's top-level layout, not a tuned choice. A different container rule
  (deeper nesting) would change K, the directory partition, and plausibly `D_directory`.
- **`route_topk` is a proxy** for a tighter per-query read budget (how many shards an agent can
  afford to open), not a literal byte budget. The 9-cell ordinal claim is about this proxy.
- **Purity metric choice.** `P_key` uses mean cosine-to-centroid of bge-small *summary* embeddings.
  A different embedding model, a different summary, or a medoid/min-cosine purity could reorder the
  keys. The directory key's purity is computed with the semantic key's embeddings by construction
  (the pre-registration's "SAME embeddings for ALL three keys"); this measures topical coherence
  *as seen by bge-small*, which favours the semantic partition that was built from those same
  embeddings — an inherent, pre-registered asymmetry.
- **Confinement-competition is only partially supported.** Purity orders as predicted (G2a PASS),
  but the *direct* demotion-rate prediction (G2b) holds on React and fails on django, and the
  cross-repo purity↔demotion correlation is ~0. The mechanism's *demotion* leg does not generalize
  in this measurement.

## Spec deviations

- **G2a "both repos" reading.** The pre-registration says *"G2a PASS iff P_semantic > P_directory"*
  without naming a repo, while purity is computed on both repos. To mirror G2b's explicit "on BOTH
  react AND django" and avoid cherry-picking a repo, G2a is scored as PASS **iff the ordering holds
  on both repos**. It does (react and django both True), so the reading does not affect the outcome;
  per-repo booleans are printed so an operator can apply any stricter/looser reading.
- No other deviations. The harness core is unchanged, React outputs are byte-identical, both
  self-tests PASS, and the django run is deterministic (byte-identical re-runs).

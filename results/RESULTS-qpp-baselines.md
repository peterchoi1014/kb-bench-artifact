# RESULTS — pre-retrieval QPP predictor baselines (roadmap #2b)

> Generated 2026-06-18 from `python3 kb_bench/qpp.py`. Stdlib-only, deterministic (byte-identical
> re-runs; the program prints a `REPORT-DIGEST` line over every computed number — here
> `5b4933742d709680…`). This is a **baseline-measurement + positioning** memo: no model / LLM is
> invoked, no shard construction or gold is changed, and **no final research verdict is drawn here**
> — the numbers and the declared positioning are presented for **operator review**.
>
> Companion to `RESULTS-resource-selection-baselines.md` (the #2a query-time-router sibling),
> `RESULTS-routing-precondition.md` and `RESULTS-second-repo-generalization.md` (the lane's
> design-time ordinal routing-tax predictor across shard *keys*), and the directory-sharded
> read-budget harness (`RESULTS-codebase-generalization.md`).
>
> **Reproduce:**
> ```bash
> # corpora, pinned (same as the rest of the harness)
> git clone https://github.com/facebook/react.git  kb_bench/.cache/repos/react
> git -C kb_bench/.cache/repos/react  checkout ad78e251e2f64638a326c038fe130b5ed00a2726
> git clone https://github.com/django/django.git    kb_bench/.cache/repos/django
> git -C kb_bench/.cache/repos/django checkout 879e5d587b84e6fc961829611999431778eb9f6a   # tag 4.2
> # the experiment (stdlib only; no venv / torch / numpy needed)
> python3 kb_bench/qpp.py --self-test                          # PASS
> python3 kb_bench/qpp.py --csv kb_bench/data/qpp.csv
> # integrity / regression of the UNCHANGED harness it reuses
> python3 kb_bench/bench.py          --self-test                              # PASS
> python3 kb_bench/codebase_bench.py --repo kb_bench/.cache/repos/react  --gold kb_bench/gold/codebase_queries.json
> python3 kb_bench/codebase_bench.py --repo kb_bench/.cache/repos/django --gold kb_bench/gold/codebase_queries_django.json --containers django
> ```

## Why this memo exists — the "relabeling attack"

A reviewer can claim the paper's **design-time ordinal tax-predictor** (which ranks shard *keys* by
routing tax — `RESULTS-routing-precondition.md`, `RESULTS-second-repo-generalization.md`) is **"just
Query Performance Prediction (QPP) with a new name."** This memo defends against that the honest way:
it drops the canonical **pre-retrieval** QPP predictors into the *same frozen harness* and the *same
per-file-summary corpus*, and shows two empirical facts that establish a **kind mismatch**:

* **(a)** the QPP scores **are** real *per-query difficulty* predictors — they correlate (weakly, as
  expected) with each query's full-corpus BM25 recall@10; **and**
* **(b)** they are **key-agnostic** — one score per query, computed from corpus+query statistics
  **only**, and therefore **byte-identical** across the directory / semantic / lexical shard keys. The
  partition never enters the formula, so QPP has **zero degrees of freedom** to order shard keys by
  routing tax the way the lane's ordinal predictor does.

The predictors (all standard, pre-retrieval — they need **no** retrieval run, only corpus statistics
+ the query):

* **AvgIDF / MaxIDF** — average / maximum inverse document frequency over query terms (He & Ounis,
  *Inferring Query Performance using Pre-retrieval Predictors*, SPIRE 2004; the SCS family,
  Cronen-Townsend, Zhou & Croft, SIGIR 2002).
* **SumSCQ / MaxSCQ** — collection-query similarity `SCQ(t) = (1 + log cf(t))·idf(t)` (Zhao, Scholer &
  Tao, *Effective Pre-retrieval Query Performance Prediction…*, ECIR 2008).
* **σ_idf (SigmaIDF)** — standard deviation of idf over query terms, the term-specificity *spread*
  (Scholer, Williams & Turpin, *Query Association Surrogates…*, 2004).

## Predictors (exact formulas) and the declared choices

For a corpus of `N` docs, a term `t` with document frequency `df(t)` (= #docs whose token stream
contains `t`) and collection frequency `cf(t)` (= total occurrences of `t` across the corpus):

```
idf(t)   = log(N / df(t))                       # natural log; df(t) >= 1 for seen terms
SCQ(t)   = (1 + log(cf(t))) * idf(t)            # natural log; cf(t) >= 1 for seen terms

AvgIDF(q)   = mean over seen query terms of idf(t)
MaxIDF(q)   = max  over seen query terms of idf(t)
SumSCQ(q)   = sum  over seen query terms of SCQ(t)
MaxSCQ(q)   = max  over seen query terms of SCQ(t)
SigmaIDF(q) = population standard deviation (ddof=0) of {idf(t)} over seen query terms
```

**Declared choices (declared in the source before any number was read):**

* **Corpus.** Statistics are computed over the **same** per-file-summary corpus the manifest exposes:
  `docs = codebase_bench.to_docs(load_repo(...))`, indexed by the **unchanged** `bench.BM25`. We derive
  `(N, df, cf)` directly from that BM25 index (`CorpusStats.from_bm25`), so QPP's idf is consistent
  with the *exact* index whose recall@10 it predicts in measure (a).
* **Field weighting.** `bench.Doc.field_tokens()` repeats title tokens ×3 and alias tokens ×2 (body
  ×1), so the indexed stream is field-weighted. `df(t)` is set-membership and is therefore **invariant**
  to this weighting — **AvgIDF / MaxIDF / SigmaIDF are unaffected** (they depend on `df` only). Only
  `cf(t)` — hence **SumSCQ / MaxSCQ** — is field-weighted; we declare `cf(t)` as the field-weighted
  collection frequency (the value the index actually holds). A raw (unweighted) `cf` is a defensible
  alternative; declared, not silently chosen.
* **Query terms.** Scored over the **unique** query terms (`set(tokenize(q))`) — the standard
  set-of-terms reading; declared.
* **Unseen terms.** A query term with `df(t)=0` (absent from the corpus vocabulary) is **skipped**:
  `idf=log(N/df)` is undefined at `df=0` and the SCS/AvgIDF family is defined over collection terms. The
  sentinel alternative (`df=0.5 → idf=log(N/0.5)`) is **noted but not used**. If *every* query term is
  unseen, all five QPP scores are `0.0`.
* **Log base.** Natural log throughout (declared); it only rescales every score, leaving all rank
  correlations unchanged.

---

## (a) QPP predicts per-query difficulty — Spearman(QPP, recall@10)

Per query we compute the **full-corpus** BM25 recall@10 — `BM25(to_docs(files)).rank(q)` then
`recall_at_k` vs the frozen single-target gold (the *unchanged* harness ranker) — and report the
Spearman rank correlation between each QPP score and that recall over the corpus's queries. Both gold
sets are single-target (`|R(q)|=1`), so recall@10 ∈ {0, 1}; **0 gold paths are missing** from either
corpus. This section is **descriptive** — the numbers are reported, with **no pass/fail bar**.

### react — facebook/react @ `ad78e251e2f6` (6 582 files · 28 queries · mean recall@10 = 0.393)

| predictor | Spearman(QPP, recall@10) |
|---|---:|
| AvgIDF | **+0.312** |
| MaxIDF | −0.381 |
| SumSCQ | −0.068 |
| MaxSCQ | −0.213 |
| SigmaIDF | −0.195 |

### django — django/django @ `879e5d587b84` (tag 4.2; 2 877 files · 24 queries · mean recall@10 = 0.917)

| predictor | Spearman(QPP, recall@10) |
|---|---:|
| AvgIDF | **+0.348** |
| MaxIDF | *nan* (undefined — see below) |
| SumSCQ | −0.218 |
| MaxSCQ | −0.109 |
| SigmaIDF | −0.370 |

**Reading the tables (numbers only).** The signals are **real but weak and mixed-sign**, exactly as the
pre-retrieval QPP literature would lead one to expect on a small, single-target code gold. **AvgIDF is a
positive difficulty predictor on both corpora** (+0.31 react / +0.35 django): more specific queries (higher
average term-IDF) retrieve better — among django queries, mean AvgIDF is 5.37 for the recall=1 set vs 4.88
for the recall=0 set. The *max*-family predictors (MaxIDF, MaxSCQ) and the spread (σ_idf) trend the other
way and are weaker. **MaxIDF is undefined (`nan`) on django because it *saturates*: every one of the 24
django queries contains at least one hapax term (`df=1`), so its rarest-term idf equals `log(N)=7.9645`
for all queries — zero variance ⇒ Spearman undefined.** (On react MaxIDF takes only 3 distinct values over
28 queries — near-saturated, hence its weak/noisy −0.381.) We report `nan` honestly rather than coercing it
to 0. **Bottom line for (a): the QPP scores carry genuine — if weak — per-query difficulty signal**, which
is the point: they *are* difficulty predictors. They are *not* the lane's object — see (b).

---

## (b) QPP is key-agnostic → it cannot order shard keys

A QPP score is computed from **corpus + query statistics only**; the formula contains **no partition
term**. To show this numerically we re-tag every file's `shard` under each of the three shard keys the
lane distinguishes and recompute the **per-query QPP vector** under each:

* **directory** — the unchanged `codebase_bench.shard_key` (containers: react `{"packages"}`, django
  `{"django"}`);
* **semantic** / **lexical** — the **frozen** `file_to_shard` maps the lane already built
  (`data/content-shards-{semantic,lexical}.json` for react, `data/django-content-shards-{…}.json` for
  django; read as stdlib JSON, **no model run** — both cover 100 % of their corpus, K = 46 react / 24
  django).

| corpus | per-query QPP vector digest (directory / semantic / lexical) | partitions genuinely distinct? | **QPP identical across keys?** |
|---|---|:--:|:--:|
| react | `a86f5d430de2045e…` / `a86f5d430de2045e…` / `a86f5d430de2045e…` | yes (3 distinct partition digests) | **YES** |
| django | `359372c582d9b5a0…` / `359372c582d9b5a0…` / `359372c582d9b5a0…` | yes (3 distinct partition digests) | **YES** |

The three partitions are *genuinely different* (three distinct partition SHA-256s — these are the very
keys the lane scores differently), yet the QPP vector is **byte-identical** across all three. This is not
a coincidence of the data: it is **structural** — `qpp_scores(query, corpus_stats)` has no partition
argument, so it *cannot* vary with the shard key. QPP therefore has **zero degrees of freedom** to
distinguish shard keys.

### Contrast — the lane's ordinal predictor *is* key-dependent (cited, not recomputed)

The lane's design-time predictor produces a **different routing tax per shard key** — i.e. it *orders the
keys*:

| corpus | directory | semantic | lexical | source |
|---|---:|---:|---:|---|
| react — routing tax (pts) | 28.6 | **10.7** | 28.6 | `RESULTS-routing-precondition.md` (Exp 1, K=46, nq=28) |
| react — route@3 | 0.143 | **0.429** | 0.250 | *ibid.* |
| django — measured tax (pts, route_topk=3) | 12.5 | 13.9 | **5.6** | `RESULTS-second-repo-generalization.md` |

The lane's predictor reads the **partition** (it scores `directory ≠ semantic ≠ lexical`); QPP reads only
the corpus + query (it returns one identical score for all three). **A function that distinguishes the
three keys and a function that is provably constant across them are different objects.** The relabeling
attack ("the ordinal predictor is just QPP") fails on the kind mismatch, not on a score.

---

## Declared positioning (declared in the source before any number was read)

QPP predicts **query difficulty** — a per-query, **key-agnostic** quantity ("will *this query* retrieve
well?"). The lane's contribution predicts the **per-partition / per-shard-key routing-tax ordering** — a
design-time, query-set-level, **key-dependent** quantity ("will *this shard key* preserve recall?"). They
are different objects on different inputs:

| | input | output | varies with the shard key? |
|---|---|---|:--:|
| **pre-retrieval QPP** (this memo) | corpus stats + **one query** | a per-query difficulty score | **no** (proven constant — §b) |
| **lane's ordinal predictor** | a **partition** + the query *set* (no per-query score) | an ordering **over shard keys** by routing tax | **yes** (it *is* the output) |

So the paper's contribution is **orthogonal** to QPP, and this experiment **supports** that: the QPP
scores correlate (weakly) with per-query recall — they *are* genuine difficulty predictors — yet are
**provably constant across shard keys**, so they **cannot** reproduce the cross-key tax ordering
(directory / semantic / lexical) that the lane's predictor produces. "Ordinal predictor = QPP" fails on a
**kind mismatch** (per-query difficulty ≠ design-time, query-free, per-key tax ordering).

## Honest threats / caveats

* **Small n; weak predictors expected.** n = 28 (react) / 24 (django), single-target gold, so recall@10 is
  a 0/1 outcome and Spearman is computed over few, mostly-tied points. The (a) correlations are weak and
  mixed-sign **by design** — pre-retrieval QPP is a famously noisy, weak family; we **claim only that the
  signal is non-zero** (they *are* difficulty predictors), never a strong or ranked one. No statistical
  significance is asserted, and no QPP-vs-QPP ordering is claimed.
* **`nan` is real, not an error.** MaxIDF is undefined on django because it *saturates* at `log(N)` (every
  query has a hapax term). This is a property of the gold (specific symbol-naming queries), reported
  honestly; it does not affect the key-agnosticism result, which holds for **all five** predictors.
* **Field-weighted `cf`.** `SumSCQ/MaxSCQ` use the field-weighted collection frequency the BM25 index
  holds (title ×3, alias ×2, body ×1). idf-only predictors (AvgIDF/MaxIDF/σ_idf) are **unaffected** (df is
  weighting-invariant). A raw-`cf` SCQ is a defensible alternative; declared, not silently chosen, and it
  would not change the §b key-agnosticism conclusion (still no partition term).
* **Summary-only text.** QPP sees the per-file *summaries* (`codebase_bench.summarize`: leading
  description + top-level symbol names) — the same text the manifest exposes — not full file bodies.
  Full-body statistics could shift absolute idf/SCQ values; they would **not** make QPP key-dependent
  (the kind argument is structural).
* **Single corpus family.** Two corpora (react, django), both single-target code gold from the same harness
  family. Generalization to other domains / multi-target gold is untested here; it is also irrelevant to
  the key-agnosticism argument, which is a property of the *formula*, not the corpus.
* **Lane taxes are CITED, not recomputed**, from `RESULTS-routing-precondition.md` (react) and
  `RESULTS-second-repo-generalization.md` (django). They are shown only to exhibit the contrast (the lane's
  predictor distinguishes keys; QPP does not), never as a like-for-like cell against a QPP number.

## Artifacts

* Code: `kb_bench/qpp.py` (stdlib, deterministic, `--self-test`).
* CSV: `kb_bench/data/qpp.csv` (per corpus × predictor: `spearman_recall`, `qpp_key_agnostic`, `computed`).
* Determinism digest: `REPORT-DIGEST sha256=5b4933742d709680c1eeb3c1353c6cc500de5ee694b5cbffde34f8d8671e8c1f`.
* Self-test digest (bundled synthetic corpus): `sha256=fcc29b563abb07c4…`, `PASS` (determinism +
  known-answer idf/SCQ + key-agnosticism + Spearman known-answers + torch-free).

## Status — STOP for operator review

The numbers and the declared positioning are presented above. **No final research verdict is drawn in this
memo** (e.g. "the relabeling attack is fully defeated") — that is an operator call. Open items the operator
may want before any verdict: (a) whether to add a multi-target / second-domain gold so recall@10 is
non-binary and the (a) correlations are better powered; (b) whether to include a raw-`cf` SCQ variant
alongside the field-weighted one; (c) whether the positioning paragraph and the "different objects" table
are the wording to lift into the paper's related-work / threats section.

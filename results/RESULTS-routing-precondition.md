# RESULTS — A predictive theory of the routing precondition (two failure modes)

> **Status (updated 2026-06-19, paper v3.8): the "predictive theory" framing in this memo's title
> is SUPERSEDED — read this as the honest *starting point* of the routing-precondition arc, not its
> final claim.** The naive single-number predictor tested here is refuted (see the conclusion below),
> and the subsequent multi-target experiments — `RESULTS-joint-decomposition.md`,
> `RESULTS-spread-binding.md`, `RESULTS-second-repo-generalization.md`,
> `RESULTS-third-corpus-generalization.md` — establish that *a-priori certifiability of losslessness
> from partition statistics is impossible* (the confinement-competition effect). What survives is a
> routing-pass **ordinal** predictor of the routing tax (pooled Spearman **0.96** over 27 cells,
> generalizing across react / django / kubernetes). The body below is preserved verbatim as the
> historical record.

> Generated 2026-06-17 from `predictor.py` (stdlib, deterministic) over the
> frozen gold sets + shard maps. Reproduce: `python3 kb_bench/predictor.py --vault ~/obsidian/the vault`.
> Companion to `RESULTS-read-budget.md`, `RESULTS-codebase-generalization.md`, `RESULTS-content-sharding.md`.

## Why this memo exists

Read-budget sharding (router → shard → doc) sometimes preserves recall and sometimes does not
(the "routing tax", §5.6/§5.7 of the paper). We had this as an *empirical* observation. This
memo asks: **is there a measurable property that predicts it?** — and, in finding one predictor
*insufficient*, decomposes the precondition into two distinct, separately-measurable failure modes.

This is also the honesty pass forced by the prior-art review (`PRIORART-selective-search-memo.md`):
the *architecture* (router→shard→doc) and the *read-reduction magnitude* are **selective search**
(Kulkarni & Callan, TOIS 2015; Mohammad et al., SIGIR 2018; Hendriksen et al., ECIR 2025) and are
**ceded**. What that literature lacks — and what this memo contributes — is a **partition-level,
a-priori predictive characterization** of *when* selective-search-style routing is lossless.

## The predictor under test

Relevance concentration — the entropy analog of a shard-level cluster hypothesis (van Rijsbergen
1979; Voorhees 1985). For query `q`, relevant set `R(q)`, partition `P={S_1..S_K}`:

```
p_i(q) = |R(q) ∩ S_i| / |R(q)|            H(q) = -Σ p_i log p_i
C(q)   = 1 - H(q)/log K  ∈ [0,1]          C(P,W) = mean_q C(q)
```

C=1 ⇒ a query's relevant docs all sit in one shard; C=0 ⇒ uniformly spread. Computable from gold
sets + shard maps **without running retrieval**.

---

## Experiment 1 — does concentration predict the cross-corpus routing tax? **NO (informative failure)**

| setting | K | nq | C_macro | oracle@1-shard | router route@3 | **measured tax (pts)** |
|---|---:|---:|---:|---:|---:|---:|
| wiki-type | 7 | 52 | 0.929 | 0.926 | 1.000 | **0.0** |
| code-dir | 46 | 28 | **1.000** | 1.000 | 0.143 | **28.6** |
| code-semantic | 46 | 28 | **1.000** | 1.000 | 0.429 | **10.7** |
| code-lexical | 46 | 28 | **1.000** | 1.000 | 0.250 | **28.6** |

**The three code settings have identical C_macro = 1.000 yet wildly different taxes (28.6 / 10.7 /
28.6).** Reason: the codebase gold is **single-target** (|R(q)|=1), so the relevant set is *trivially*
concentrated regardless of shard key. **Relevance concentration is necessary but not sufficient.**

What *does* track the tax is the **router's query→shard alignment** (route@3: semantic 0.429 >
lexical 0.250 > directory 0.143). The discriminating variable is not whether relevant docs cluster,
but whether the **query can name its cluster** — query↔shard *feature* mutual information `I(Q;S*)`.
A **semantic** shard key supplies that alignment; a lexical (TF-IDF) or directory key does not.
This is *not* retrieval-free — it needs a (cheap) routing probe.

---

## Experiment 2 — does concentration predict the within-wiki multi-shard reading cost? **YES**

Held inside one corpus + one partition (wiki page-type), broken out by query class, against the
per-class manifest read-reduction measured independently in `RESULTS-read-budget.md`:

| wiki class | nq | C_macro | measured read-reduction |
|---|---:|---:|---:|
| exact | 10 | 1.000 | 77% |
| provenance | 6 | 1.000 | 84% |
| semantic | 21 | 1.000 | 74% |
| multihop | 9 | **0.736** | 31% |
| sensemaking | 6 | **0.780** | 35% |

**Pearson r(C_macro, read-reduction%) = +0.988.** Single-target classes (C≈1) get 74–84% reduction;
multihop/sensemaking (relevant docs genuinely span several type-shards, C<0.8) get only 31–35% —
because the read protocol must legitimately pull several shards (+`graph.md`). **Concentration
predicts the *multi-shard reading cost*** (how many shards you must open because the answer is spread),
which is a *different* quantity from the routing tax (can you pick the right shard at all).

---

## The contribution: two failure modes, one lens

Read-budget sharding loses recall/efficiency through **two distinct, separately-measurable** channels:

| failure mode | what fails | predictor | retrieval-free? | binds when | validated |
|---|---|---|---|---|---|
| **Spread loss** | relevant docs span shards → must read many | relevance concentration `C(P,W)` | **yes** | multi-target queries | within-wiki, r=+0.988 (Exp 2) |
| **Routing loss** | query can't identify its shard | query↔shard MI `I(Q;S*)` (≈ routing recall) | no (cheap probe) | single-target queries | across code keys (Exp 1) |

**Unified by a rate–distortion lens** (novel; Shannon 1959; Tishby et al. 1999 — no IR/selective-search
precedent): treat **reads = rate, 1−recall = distortion**, and the partition's `I(Q;S*)` as the
**channel capacity** bounding achievable routing recall. Spread loss raises the *rate* needed (more
shards to read); routing loss lowers the *capacity* (you can't address the right shard). A *semantic*
shard key raises capacity where a directory/lexical key cannot — which is *why* §5.7's semantic re-key
cut the tax 28.6→10.7 pts.

## Honest scope / threats

- **Not a clean single-number law.** The naive "C predicts the tax" hypothesis is **refuted** (Exp 1);
  the contribution is the *decomposition* + the rate–distortion framing, with each term validated in
  the regime where it binds. We do not overclaim a universal scalar predictor.
- **Routing loss needs a probe.** `I(Q;S*)` is not computable purely from the partition; it depends on
  query features and requires a cheap routing pass. The "a-priori, retrieval-free" property holds only
  for the **spread** term.
- **Small n** (wiki classes n=6–21; code n=28, single repo). Exp 2's r=0.988 is over 5 class-points —
  directional-strong, not definitive. Widening + balancing gold (≥2 labelers) and adding corpora with
  *multi-target* code queries (to make concentration non-degenerate on code) is the next step.
- **Prior art ceded:** architecture & read-reduction magnitude = selective search (cite Kulkarni &
  Callan 2015; Mohammad 2018; Hendriksen 2025; Kim & Callan 2016). Novel: the two-mode decomposition,
  the a-priori spread predictor, the rate–distortion capacity lens, and the LLM-agent specialization
  (per-read 20 KB truncation cost; NL manifest read zero-shot; in-loop query reformulation).

## Reproduce

```bash
python3 kb_bench/predictor.py --vault ~/obsidian/the vault    # stdlib, deterministic
python3 kb_bench/bench.py --self-test                            # core still torch-free: PASS
```

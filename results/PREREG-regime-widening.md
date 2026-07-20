# PRE-REGISTRATION — read-budget regime predictor widening to k≥8 corpora

**Frozen BEFORE any new agent score is read.** This extends the locked regime predictor
(`kb_bench/regime_predictor.py`, LOCO 0.909 over 5 corpora / 11 cells,
digest `0e7cd38f…`) to **three structurally distinct new corpora**, to test whether the
cheap, index-free design rule generalizes across new languages, a new genre, and a new
gold-authorship provenance. Core harness (`agent_bench.py`, `codebase_bench.py`, `bench.py`,
`stats.py`, `external_codesearchnet.py`, `regime_predictor.py`) is **byte-identical**; only
NEW modules were added (`agent_llm_regime.py`, `csn_corpus.py`).

## The rule under test (fixed; from the locked predictor)
    SHARD iff  flat_reads > budget  AND  K < ~200
    flat_reads = ceil(flat_manifest_bytes / 20 KB)   (a-priori, index-free)
    K          = # directory shards                  (a-priori, index-free)
    HELP label = measured advantage (dir_success − mono_success) ≥ +0.10   (pre-registered)
`mono`/`dir` = gpt-4.1_2025-04-14 (the internal endpoint gcr/shared, temperature 0) monolithic vs
sharded:directory agent success on FROZEN gold, via the UNCHANGED agent-trace harness.

## Corpora (a-priori features measured deterministically BEFORE scoring)

| corpus | lang / genre | gold provenance | n_files | K | flat_reads | router | n_queries |
|---|---|---|---:|---:|---:|---:|---:|
| github-docs | docs (Markdown) | hand-authored, blind, frozen `6bbac12` (48 → 24 single-target) | 3660 | 38 | 18 | 1 | 24 |
| thredds | Java | **external** CodeSearchNet java/test docstrings | 913 | 19 | 6 | 1 | 99 |
| juju | Go | **external** CodeSearchNet go/train docstrings | 1711 | 40 | 16 | 1 | 100 |

- github-docs gold: `gold/codebase_queries_githubdocs.json` (pre-existing, frozen prior session).
- thredds gold: `gold/codesearchnet_thredds-java.json`, content hash
  `6da60622cd8b08a0ecc0e3ead8761a042386e2b78cbc63faeb610a9f53973293`,
  pinned parquet `code_search_net java/test @ 7e3332b8…`.
- juju gold: `gold/codesearchnet_juju-go.json`, content hash
  `03da8b1332132aac9565c2b50f5c33932d9d03fb40dac3cd54bc66d11831538b`,
  pinned parquet `code_search_net go/train @ 7e3332b8…`.
- Materialized corpora live under the gitignored `.cache/codesearchnet/` (reproducible from the
  pinned parquet); nothing in the CSN gold is authored by us (developer docstrings → their file).

## Budgets (pre-declared, NOT tuned per corpus)
Evaluate the SAME frontier react/django used: **R ∈ {5, 10, 20, 40}**, chosen a-priori to bracket
each corpus's flat_reads threshold with clear cells on each side.

## Pre-registered per-cell RULE PREDICTIONS (K<200 for all three ⇒ predict SHARD iff flat_reads>R)

| corpus (flat_reads) | R=5 | R=10 | R=20 | R=40 |
|---|:--:|:--:|:--:|:--:|
| github-docs (18) | SHARD | SHARD | no | no |
| thredds (6) | SHARD | no | no | no |
| juju (16) | SHARD | SHARD | no | no |

Three DISTINCT threshold crossings (java at 5→10; github-docs & juju at 10→20) on three
languages/genres and two gold provenances.

## Hypotheses (fixed thresholds)
- **H-W1 (generalization):** with the 10 new cells added (21 cells / 8 corpora), leave-one-
  corpus-out (LOCO) accuracy of the locked predictor form stays **≥ 0.85**.
- **H-W2 (per-corpus):** each new corpus's held-out LOCO ≥ 0.75 (the rule predicts each new
  corpus's cells from a threshold fit on the others).
- **H-W3 (threshold direction):** on each corpus with a crossing, directory advantage is larger
  at budgets below flat_reads than above (mono recovers once the budget clears the flat manifest).

## Integrity
Pre-registered; gold frozen + content-hashed and committed BEFORE scoring; core harness byte-
identical (NEW modules only); gpt-4.1 temp 0; deterministic + `--self-test` per new module; results
committed on a branch, NO PR; STOP for operator review; persona pronounces the verdict. No verdict
is drawn in this memo.

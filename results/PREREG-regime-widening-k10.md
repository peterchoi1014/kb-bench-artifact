# PRE-REGISTRATION — read-budget regime predictor widening to k=10 corpora

**Frozen BEFORE any new agent score is read.** Extends the k=8 widened predictor
(`kb_bench/regime_predictor_widened.py`, budget-independent rule, LOCO ≈0.83–0.87 over 8 corpora /
23 cells) to **two further external-gold corpora**, testing whether the budget-INDEPENDENT rule
that emerged at k=8 continues to generalize — and, critically, whether these two DISCRIMINATING
corpora confirm budget-independence over the original budget-dependent form.

Core harness (`agent_bench.py`, `codebase_bench.py`, `bench.py`, `stats.py`,
`external_codesearchnet.py`, `csn_corpus.py`, `agent_llm_regime.py`, `regime_predictor.py`,
`regime_predictor_widened.py`) is **byte-identical**; only NEW gold + trace files are added, and a
NEW module `regime_predictor_widened10.py` (the k=8 module is left unchanged).

## The two rules under test (fixed; from the prior modules)
    BUDGET-DEPENDENT (original k=5 form):     SHARD iff flat_reads > budget   AND K < 200
    BUDGET-INDEPENDENT (k=8 widened form):    SHARD iff flat_reads > ~4       AND K < 200
    flat_reads = ceil(flat_manifest_bytes / 20 KB)  (a-priori, index-free)
    K          = # directory shards                 (a-priori, index-free)
    HELP label = measured advantage (dir_success - mono_success) >= +0.10  (pre-registered)
`mono`/`dir` = gpt-4.1_2025-04-14 (the internal endpoint gcr/shared, temperature 0) monolithic vs
sharded:directory agent success on FROZEN external gold, via the UNCHANGED agent-trace harness.

## New corpora (a-priori features measured deterministically BEFORE scoring)

| corpus | lang / genre | gold provenance | n_files | K | flat_reads | maxshare | n_queries |
|---|---|---|---:|---:|---:|---:|---:|
| flink | Java (stream processing) | **external** CodeSearchNet java/train docstrings | 1067 | 22 | 9 | 0.30 | 100 |
| goeth | Go (blockchain, go-ethereum) | **external** CodeSearchNet go/train docstrings | 554 | 31 | 5 | 0.18 | 100 |

- flink gold: `gold/codesearchnet_flink-java.json`, content hash
  `5e2356c3769f3c78187b2147f72463d1b1b6bc405cffc62cdb656d225bf50f04`,
  pinned parquet `code_search_net java/train @ 7e3332b8…`.
- goeth gold: `gold/codesearchnet_goeth-go.json`, content hash
  `de097a87aa022420ba6d7516e67e55b1810f0fb5f1d4627cc13e421e2df876d0`,
  pinned parquet `code_search_net go/train @ 7e3332b8…`.
- Both directory shards are BALANCED (largest shard 18–30% of files) — a genuine directory
  partition, not the degenerate single-shard structure that disqualifies many CSN repos.
- Materialized under gitignored `.cache/codesearchnet/`; gold authored by upstream developers
  (docstrings), so NO single-author-gold threat.

## Budgets (pre-declared, NOT tuned per corpus)
Same frontier as all prior corpora: **R ∈ {5, 10, 20, 40}**.

## AMENDMENT (2026-07-09, before any advantage number was read)
To bound compute, the two new corpora are scored on the **first n=50** gold queries (deterministic
prefix by query id, `--limit 50`), NOT all 100. This is a pure power reduction, decided and
recorded BEFORE reading any measured advantage; n=50 is comparable to (indeed larger than) the
existing corpora's n=24–30 (react 28, django 24, k8s 30). No queries are cherry-picked — the
prefix is deterministic. All other pre-registered predictions and hypotheses below are unchanged.

## Per-cell RULE PREDICTIONS (the two corpora are DISCRIMINATING — the rules disagree)

| corpus (flat_reads, K) | rule | R=5 | R=10 | R=20 | R=40 |
|---|---|:--:|:--:|:--:|:--:|
| flink (9, 22)  | budget-dependent    | SHARD | no    | no    | no    |
| flink (9, 22)  | budget-INDEPENDENT  | SHARD | SHARD | SHARD | SHARD |
| goeth (5, 31)  | budget-dependent    | no    | no    | no    | no    |
| goeth (5, 31)  | budget-INDEPENDENT  | SHARD | SHARD | SHARD | SHARD |

So on **6 of the 8 new cells** the two rules DISAGREE. If the measured agent advantage is HELP
(>= +0.10) at the high budgets — i.e. monolithic does NOT recover as R grows — the budget-
INDEPENDENT rule is confirmed and the budget-dependent rule is refuted on these corpora, exactly
as happened at k=8.

## Hypotheses (fixed thresholds; mechanical PASS/FAIL)
- **H-W10a (generalization):** with the 8 new cells added (31 cells / 10 corpora), leave-one-
  corpus-out (LOCO) accuracy of the BUDGET-INDEPENDENT rule stays **>= 0.83**.
- **H-W10b (budget-independence confirmed):** on flink and goeth, directory advantage is HELP
  (>= +0.10) at R=40 (monolithic does NOT recover at the largest budget). PASS iff both hold.
- **H-W10c (rule separation):** over all 10 corpora / 31 cells, the budget-INDEPENDENT rule's LOCO
  strictly exceeds the budget-DEPENDENT rule's LOCO (the k=8 ordering is preserved or widened).

## Integrity
Pre-registered; gold frozen + content-hashed + committed BEFORE scoring; core + prior widened
modules byte-identical (NEW module `regime_predictor_widened10.py` only); gpt-4.1 temp 0;
deterministic + `--self-test`; committed on `main`, NO PR; STOP for operator review; the persona
pronounces the verdict. No verdict is drawn in this memo.

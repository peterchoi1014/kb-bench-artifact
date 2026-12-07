# Sequential-open dense retrieval (EDBT reviewer t3fP)

**Question.** Does the sharded agent's apparent read advantage over dense RAG remain when a
dense retriever opens its ranked files sequentially and stops at the first gold file, rather
than always consuming all `B` retrieved files?

## Protocol

- Gold and scoring are unchanged. For every query, sequential-open reads are
  `min(first_gold_rank, B)`.
- `bge-small` uses its frozen top-10 rankings. A query without a gold file in that list is
  assigned rank 11, which is exactly equivalent for every evaluated `B <= 10`.
- `bge-large(p+s)` recomputes the full deterministic score order from the cached
  `BAAI/bge-large-en-v1.5` path+summary document embeddings, sorting ties by path as in
  `dense_strong.py`; `--show-ranks` prints each query's first-gold rank.
- Sharded means are the actual per-episode `reads` values, filtered to
  `mode == "sharded:directory"`: tight traces for B=2,3 and wide traces for B=5,10.
- The edge is `min(bge-small, bge-large(p+s)) / sharded`; values above 1 favor the agent.

## Exact results

| corpus | B | sharded mean reads | bge-small seq-open mean reads | bge-large(p+s) seq-open mean reads | agent read-edge |
|---|---:|---:|---:|---:|---:|
| react | 2 | 2.0000 | 1.9286 | 1.5714 | 0.7857x |
| react | 3 | 2.0000 | 2.7857 | 2.0000 | 1.0000x |
| react | 5 | 2.3214 | 4.1429 | 2.7857 | 1.2000x |
| react | 10 | 2.3571 | 7.1429 | 4.0714 | 1.7273x |
| django | 2 | 1.9583 | 1.6667 | 1.5000 | 0.7660x |
| django | 3 | 2.0417 | 2.2917 | 1.7500 | 0.8571x |
| django | 5 | 2.1667 | 3.4167 | 2.0417 | 0.9423x |
| django | 10 | 2.2500 | 5.5833 | 2.5417 | 1.1296x |

## Required cross-check

The independently supplied B=5/10 cells match exactly to the reported precision:

| corpus | B | sharded | bge-small | bge-large(p+s) | supplied check |
|---|---:|---:|---:|---:|---|
| react | 5 | 2.3214 | 4.1429 | 2.7857 | 2.32 / 4.14 / 2.64–3.29 |
| react | 10 | 2.3571 | 7.1429 | 4.0714 | 2.36 / 7.14 / 3.71–5.07 |
| django | 5 | 2.1667 | 3.4167 | 2.0417 | 2.17 / 3.42 / 1.79–2.58 |
| django | 10 | 2.2500 | 5.5833 | 2.5417 | 2.25 / 5.58 / 2.25–3.21 |

## Reproduce

```bash
~/.venvs/kb-bench/bin/python kb_bench/dense_seqopen.py
~/.venvs/kb-bench/bin/python kb_bench/dense_seqopen.py --show-ranks
~/.venvs/kb-bench/bin/python kb_bench/dense_seqopen.py --self-test
```

The first command uses only frozen files plus the existing local embedding cache at
`kb_bench/.cache/emb-dense-strong`; it makes no API calls and does not re-embed documents.

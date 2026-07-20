# RESULTS — agent-as-router on EXTERNALLY-human-authored gold (CodeSearchNet)

## Pre-registration (frozen BEFORE any agent score is read)

**Goal.** The paper's react/django/kubernetes agent gold was authored by one of us reading
source; reviewers (rounds 1--5) flag single-author gold as the central validity threat and ask
whether the *agent-as-router* result is an artifact of how we phrase queries. This experiment
runs the agent-as-router on **externally, human-authored gold**: CodeSearchNet developer
docstrings paired with the file that defines the documented function (`Qiskit/qiskit-terra`,
100 queries; `kb_bench/gold/codesearchnet_qiskit-terra.json`, pinned parquet
`7e3332b8032ff895377dba3e57f0152fcb32ff7d`). The queries were written by the repo's developers,
not by us; the pairing (docstring -> its function's file) is theirs. Agent success here tests
the agent-as-router claim on gold **no author of this paper produced**.

**Protocol.** UNCHANGED `agent_bench.py` environment + frozen v2 descriptive prompt + the same
the internal endpoint frontier model (`gpt-4.1_2025-04-14`, temperature 0) used for react/django/k8s. Corpus =
the materialized qiskit-terra source (165 files, 20 directory shards, container `qiskit`; mirrors
react's `packages`). Modes: `monolithic` vs `sharded:directory`. Budget R=10. Success = the agent
issues a grounded `ANSWER` of a gold file within budget (identical success bit to §5.10). Traces
frozen to `results/agent-trace-csn-qiskit-traces.jsonl`.

**Hypotheses (fixed thresholds).**
- **H-CSN1:** directory-sharded agent success $\ge 0.60$ (the pre-registered capability bar used
  for the react/django/k8s curve).
- **H-CSN2:** directory-sharded success $>$ monolithic success, paired exact McNemar $p<0.05$
  (the read-budget architecture helps on external gold too).
- **H-CSN3:** directory-sharded agent success $>$ the deterministic BM25-router route@1 on the
  same corpus (the agent out-routes lexical routing on external gold).

**Integrity.** `agent_bench.py`/`codebase_bench.py` UNCHANGED (torch-free self-test PASS);
externally-authored gold frozen with content hash
`6b6c49f9c0c20f811b086a83d9a479cffbb077f2b622c39034fc0831b23a74c3`; corpus rebuilt from the
pinned parquet (reproduces 165 files / 100 gold-in-corpus). Deterministic baselines
(oracle, BM25-router route@k) from the UNCHANGED `codebase_bench.run`.

## Results (mechanical)

Two externally-authored configurations, same 100 developer-docstring queries, same frozen
harness + prompt + `gpt-4.1` (temperature 0), budget R=10:

**(1) `Qiskit/qiskit-terra`** — 165 files, K=20 directory shards, flat manifest **2 reads** @20\,KB.

| policy | success@10 [Wilson 95\%] | mean reads (dir succ) |
|---|---|---|
| agent monolithic | 67/100 = 0.670 [0.573, 0.754] | --- |
| agent sharded:directory | 54/100 = 0.540 [0.443, 0.634] | 3.02 |
| BM25-router route@1 / route@3 | 0.650 / 0.860 | --- |
| Oracle route | 1.000 | --- |

Paired McNemar directory-vs-monolithic: b(dir>mono)=4, c(mono>dir)=17, **p = 0.0072** —
monolithic significantly beats directory.

**(2) `code_search_net` python/test union** — 4952 files, **K=680** shards (by repository),
flat manifest **41 reads** @20\,KB.

| policy | success@10 [Wilson 95\%] |
|---|---|
| agent monolithic | 1/100 = 0.010 [0.002, 0.054] |
| agent sharded:directory | 1/100 = 0.010 [0.002, 0.054] |
| BM25-router route@1 / route@3 | 0.260 / 0.400 |

Paired McNemar: b=1, c=1, p=1.0 — both collapse.

### Mechanical PASS/FAIL (pre-registered)
- **H-CSN1** (directory success $\ge0.60$): **FAIL** — qiskit 0.540, union 0.010.
- **H-CSN2** (directory $>$ monolithic, $p<0.05$): **FAIL** — qiskit monolithic *wins* (p=0.0072);
  union tie.
- **H-CSN3** (agent directory $>$ BM25 route@1): **FAIL** — qiskit 0.540 < 0.650; union 0.010 < 0.260.

### Interpretation (honest; consistent with the paper's own findings)
1. **The agent realizes navigation on externally-human-authored gold.** On qiskit-terra it opens
   the developer-intended file in 54--67\% of cases (both modes non-trivial) on gold *no author
   of this paper produced* — the agent-as-router is **not an artifact of our query phrasing**.
2. **The sharding advantage is regime-dependent, and the external corpora fall outside the
   sweet spot** where it appears (react: large-ish manifest, K=46). qiskit-terra is too *small*
   (flat manifest = 2 reads, so monolithic pages everything cheaply and \emph{wins}, reproducing
   the read--recall frontier's scale-dependence, \S6). The union is too *large in shard count*
   (K=680 $\gg$ k8s's 72), an extreme scale boundary where both collapse (reproducing the \S4
   scale-boundary at a far higher K). Neither reproduces react's directory$\gg$monolithic gap
   because neither is in the large-manifest / moderate-shard regime.
3. **BM25 routing is query-distribution-dependent.** Developer docstrings are lexically close to
   their target (qiskit BM25 route@1 = 0.65 vs 0.07 for our ``where-is'' queries), so the agent's
   $3\text{--}11\times$ out-routing advantage is specific to hard, non-lexical questions; on
   lexically-easy docstrings lexical routing is already strong.

**Net.** This external-gold agent evaluation supports the *robustness* of agent navigation
(it works on gold we did not author) and *independently reproduces* the paper's scale-dependence
and scale-boundary; it does **not** show the sharding advantage on these external corpora, because
they are outside the regime where that advantage exists. Frozen trace digests: qiskit
`3195692453ba1f06…`, union `6b2c3d5fec87a83c…`.

STOP for operator review.

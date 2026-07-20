# Read-Budget-Aware Retrieval — reproducibility artifact

A dependency-free benchmark and a set of deterministic analysis modules for **read-budget-aware
retrieval**: selective search under a per-read truncation budget, the regime an LLM agent faces when
it navigates a corpus by issuing reads of bounded (~20 KB) context windows.

This artifact accompanies two papers built from the **same instrument and the same frozen data**:

| Paper | Framing | Reproduced by this artifact |
|---|---|---|
| Archival (data-organization / systems track) | *whether-to-shard* and *which-key* as a-priori, index-free design rules | Tiers 1–2 below |
| Workshop preview (agent-as-router) | a capable LLM agent realizes the manifest-router zero-shot | Tiers 1–3 below |

Every headline number traces to a committed `results/RESULTS-*.md` memo **and** to a deterministic
`--self-test` (see the provenance map). No result requires network access, a GPU, or a live LLM API.

**Author:** Peter Choi (Microsoft) — <peterchoi@microsoft.com>

**Citing this artifact.** Cite the accompanying paper; for the artifact itself, cite the tagged
release you verified against (e.g. `v1.0-pvldb-vol20`) rather than a moving `main`, so the exact
bytes behind a claim stay pinned.

**License:** MIT (see `LICENSE`).

---

## 0. What you need

- **Core (Tier 1 & 2):** Python ≥ 3.10, **no third-party packages**. This reproduces every
  design-rule and statistics claim from committed, frozen data.
- **Optional (Tier 3 figures / embedding lanes):** a small venv — see `requirements.txt`.

```bash
python3 --version            # 3.10+; 3.12 tested
```

---

## 1. One-command verification (Tier 1)

Runs `--self-test` on every module that has one. Each self-test recomputes its result from frozen
inputs and prints a `REPORT-DIGEST sha256=...` line; a mismatch fails loud.

```bash
bash run_selftests.sh
```

Expected: **all self-test modules PASS** with pure stdlib (modules without a `--self-test` flag are
reported `SKIP`; `plot_figures.py` is reported `VENV` — it needs matplotlib, Tier 3). Key digests
you should see (frozen; these are the reviewer's ground truth):

| Module | Claim it certifies | `REPORT-DIGEST` |
|---|---|---|
| `regime_predictor_locbench.py` | whether-to-shard rule, 17 corpora / 3 benchmarks / both sides, LOCO 0.93 | `1dda798b83571145a9bd65161f4d236ebc0532b8f029db4f85a49502f43534ef` |
| `regime_predictor_swebench.py` | whether-to-shard on SWE-bench Verified (k=15 cells) | `c5ab699542be8cdfe80101bb015f980fd6d6513d404c89c7e240bc8a33d58967` |
| `whichkey_swebench_oos.py` | which-key concentration correction **refuted out-of-sample** | `b37f79546b0f23b73cf02a3faef31ff95212d65082201bc50f75d2aefba8140c` |
| `swebench_bootstrap.py` | SWE-bench bootstrap CIs | `ad27f09d011fd5f9a58d922f8f315eec36261847d17623067f343ce98ffba631` |
| `query_bootstrap.py` | query-level block-bootstrap of the ordinal ranker | `bf0ea06b1f83d55112b7410b0b8e623767b53aa81ebe2a663fd487b883d3dfe6` |

`run_selftests.sh` exits non-zero if any module with a `--self-test` fails.

---

## 2. Claim → reproducer map

### Whether-to-shard (a-priori, index-free) — the central rule

Rule: **`shard iff flat_reads > 5 AND K < 200`** (flat_reads = ⌈manifest_bytes / 20 KB⌉, K = shard
count). Validated out-of-sample across 17 public corpora / three independently-curated benchmarks
(CodeSearchNet, SWE-bench Verified, LocBench) / both decision sides; leave-one-corpus-out accuracy
0.93; one pre-registered mechanistic alternative (a √K size floor) refuted.

```bash
python3 kb_bench/regime_predictor_locbench.py --self-test   # headline: 17 corpora, LOCO 0.93
python3 kb_bench/regime_predictor_swebench.py  --self-test   # SWE-bench Verified side
python3 kb_bench/regime_predictor_sqrtk.py     --self-test   # the refuted √K floor (honest negative)
```
Memos: `results/RESULTS-regime-*.md`, `results/PREREG-regime-*.md`.

### Which-key (single cheap routing probe)

The routing-probe selector picks a competitive shard key on 9/9 in-sample corpora. A concentration
`(1 − C)` correction on top **helps in-sample but is refuted out-of-sample** (inert, 1/3 on three
fresh multi-target corpora) — reported as an honest negative, not a claim.

```bash
python3 kb_bench/whichkey_predictor.py    --self-test   # in-sample selector
python3 kb_bench/whichkey_swebench_oos.py --self-test   # the OOS refutation
```
Memos: `results/RESULTS-whichkey-*.md`, `results/PREREG-whichkey-*.md`.

### Blind-win (two marginal comparisons)

Applied blind, the whether-to-shard rule matches the oracle shard/no-shard choice on 12/13 corpora;
the which-key selector matches the oracle key on 9/9.

```bash
python3 kb_bench/blind_win.py --self-test
```
Memo: `results/RESULTS-blind-win.md` (and the per-corpus memos it aggregates).

### No-free-certification (proven by construction)

Losslessness cannot be certified a priori from partition statistics alone; a calibrated and a
retrieval-free predictor are both refuted on multi-target gold.

```bash
python3 kb_bench/certification_robustness.py --self-test
```
Memo: `results/RESULTS-certification-and-robustness.md`.

### Agent realization + cost reduction at scale (Tier 2)

A capable LLM agent realizes the manifest router zero-shot, out-routing a lexical router 3–11× and
cutting oracle (perfect-routing) end-to-end reads-per-query by up to 80% at preserved recall on a
10.7k-file repository. The agent runs themselves are **frozen** — the committed trace CSVs under
`kb_bench/data/agent-trace-*.csv` and `results/*-traces.jsonl` let you re-score without a live API.

```bash
python3 kb_bench/public_frontier.py --self-test   # read–recall frontier (react, django)
python3 kb_bench/stats.py           --self-test   # bootstrap CI, Wilson, McNemar, Wilcoxon, Spearman
```
Memos: `results/RESULTS-read-budget.md`, `results/RESULTS-agent-trace-*.md`,
`results/RESULTS-statistics.md`, `results/RESULTS-*-generalization.md`.

---

## 3. Tier 3 — optional live/GPU reproduction (not required to verify any claim)

The claims above are fully certified by Tiers 1–2 from frozen data. Tier 3 re-derives inputs from
scratch and needs external resources:

- **Figures / semantic shard key / dense-RAG lanes** need the venv in `requirements.txt`
  (`torch` CPU wheel + `sentence-transformers` + `matplotlib`).
- **Re-cloning corpora** (to rebuild directory manifests) needs the public repos at their pinned
  commits — e.g. `git clone https://github.com/facebook/react && git checkout ad78e251...` into
  `kb_bench/.cache/repos/`. See the per-corpus memos for exact pins.
- **Re-running the agents** needs an OpenAI-compatible chat endpoint; the paper used a hosted
  gpt-4.1 / gpt-4o / gpt-5 deployment. The endpoint is internal and unnecessary for verification —
  reviewers use the frozen traces above.

---

## 4. Integrity protocol

Every LLM-in-the-loop step (query reformulation, HyDE generation, eval-query authoring, agent runs)
is performed **blind to the gold relevance key**, **frozen to disk with a content hash**, and scored
by an **unchanged** harness. Pre-registrations (`results/PREREG-*.md`) are committed before scoring;
three pre-registered refutations are reported honestly (a budget term, a √K floor, and the which-key
concentration correction). No tuning against scores.

## 5. What is *not* in this artifact (and why)

- **A private markdown vault and its derived gold** are excluded — they contain personal notes.
  Public users bring their own vault; the schema is `kb_bench/gold/queries.example.json`. All 17
  *public*-corpus results reproduce without it.
- **Cloned corpora and cached embeddings** (`kb_bench/.cache/`) are excluded for size; Tier 3
  regenerates them from public sources.

## 6. Layout

```
kb_bench/           benchmark package: stdlib core (bench.py), design-rule + stats modules,
                    frozen agent-trace CSVs (data/), public frozen gold (gold/), example corpus
results/            one RESULTS-*.md memo per experiment + PREREG-*.md + frozen *-traces.jsonl
data/               per-query route/read-cost CSVs used by the deterministic modules
run_selftests.sh    one-command Tier-1 verifier
requirements.txt    optional Tier-3 venv
```

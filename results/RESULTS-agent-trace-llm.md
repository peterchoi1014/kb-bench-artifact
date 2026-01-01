# Experiment 5 — Agent-trace eval with a LOCAL instruct model (Llama-3.1-8B-Instruct)

**Status: numbers + mechanical per-claim PASS/FAIL only. NO final research verdict — STOPPED for operator (persona) review.**

This memo reports a single pre-registered, deterministic (greedy) run of a real instruct model
driving the existing torch-free agent-trace harness (`kb_bench/agent_bench.py`). The model, the
generation config, the prompt template, the conditions, the metrics, and the three hypotheses were
all fixed **before** any score was seen and were **not** revised afterward. The harness
(Environment / Oracle / BM25 router / scorer / digest) was imported **unchanged**; all scoring,
success, reads, and the trace digest are the harness's, not this module's.

---

## Model, revision, generation config

| | |
|---|---|
| Backend loaded | **meta-llama/Llama-3.1-8B-Instruct** (primary; fallback Qwen2.5-7B-Instruct not needed) |
| HF revision (commit) | `0e9e39f249a16976918f6564b8830bc894c89659` |
| dtype / attention | `bfloat16` / `attn_implementation="sdpa"` (flash-attn does not build on this box) |
| Device | `cuda:0` (1× RTX A6000, 48 GB) |
| Decoding | **greedy** — `do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None` |
| `max_new_tokens` | 64 (the agent emits one short action line) |
| Prompt | tokenizer chat template; frozen system prompt + harness `render_prompt` + earned discovered-file listing |
| Determinism | `seed=0`, `torch.manual_seed/cuda.manual_seed_all`, `torch.use_deterministic_algorithms(True, warn_only=True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8` |
| Corpus | facebook/react @ pinned commit `ad78e251e2f64638a326c038fe130b5ed00a2726` (6582 files indexed) |
| Gold | `kb_bench/gold/codebase_queries.json` — 28 single-target blind queries |
| Self-test | `python3 kb_bench/agent_bench.py --self-test` → **PASS, torch-free** (`[ok] no torch imported`) |
| Baseline digest reproduces | `2273b4c1403d79f24d5082e1c3635f38e94a9e280e0e6a8ae2c5946c8c714aec` ✓ |
| **LLM trace digest (this run)** | **`41b82998a77c84edc074a0b7429333c7c9d87326cb6533681003a743696accec`** |

---

## Pre-registration (verbatim, FIXED before the run)

> **Backend:** Llama-3.1-8B-Instruct, bfloat16, sdpa, on cuda:0, **greedy decoding (`do_sample=False`)**
> → deterministic single run. `max_new_tokens` small (~64; the agent emits one short action). Use the
> tokenizer chat template. Set seeds + `torch.use_deterministic_algorithms(True)` where feasible;
> accept minor cuBLAS nondeterminism and report a trace digest.
>
> **complete(prompt)->text callable** wrapping the model; inject it into the existing `LLMPolicy`
> (use its `render_prompt`/`parse_action`). The agent prompt must instruct the model to output
> exactly one action in a parseable form the existing `parse_action` accepts (e.g. `READ_SHARD <name>`
> / `OPEN_FILE <path>` / `ANSWER <path>`); author this prompt template ONCE, BEFORE running, and do
> NOT revise it based on scores. On a parse failure, count the step as a wasted no-op (do not silently
> retry more than once) and log it.
>
> **Corpus/gold:** react @ pinned commit ad78e251e2f64638a326c038fe130b5ed00a2726, the 28 single-target
> blind gold (kb_bench/gold/codebase_queries.json); success = the agent ANSWERs the gold file path within budget.
>
> **Conditions:** {monolithic, sharded:directory, sharded:semantic} × budget R ∈ {5,10,20,40}.
>
> **Metrics:** success@budget, mean reads-to-success (successes only), mean reads consumed,
> action-parse-failure rate. Always show the deterministic Oracle (1.000) and BM25Router (0.071) bracket alongside.
>
> **Pre-registered claims (report each PASS/FAIL mechanically; NO combined verdict):**
> - H1 (sharding helps the agent): LLM success@R=10 on sharded:semantic − on monolithic ≥ **+0.20**.
> - H2 (LLM routes the NL manifest better than lexical BM25): LLM success@R=10 on sharded:semantic **> 0.071**.
> - H3 (semantic key helps a real agent): LLM success@R=10 sharded:semantic ≥ sharded:directory.

---

## Results — success@budget (Oracle / BM25 / LLM bracket)

n = 28 queries per cell. Oracle and BM25-router are the frozen deterministic baselines
(`kb_bench/data/agent-trace-baseline.csv`); LLM is this run (`kb_bench/data/agent-trace-llm.csv`).

| condition | R | Oracle | BM25-router | **LLM (Llama-3.1-8B)** |
|---|---:|---:|---:|---:|
| monolithic        |  5 | 0.036 | 0.000 | **0.000** |
| monolithic        | 10 | 0.036 | 0.000 | **0.000** |
| monolithic        | 20 | 0.036 | 0.000 | **0.000** |
| monolithic        | 40 | 0.036 | 0.000 | **0.000** |
| sharded:directory |  5 | 1.000 | 0.071 | **0.000** |
| sharded:directory | 10 | 1.000 | 0.071 | **0.000** |
| sharded:directory | 20 | 1.000 | 0.071 | **0.036** (1/28) |
| sharded:directory | 40 | 1.000 | 0.071 | **0.000** |
| sharded:semantic  |  5 | 1.000 | 0.036 | **0.000** |
| sharded:semantic  | 10 | 1.000 | 0.071 | **0.000** |
| sharded:semantic  | 20 | 1.000 | 0.071 | **0.000** |
| sharded:semantic  | 40 | 1.000 | 0.071 | **0.000** |

The LLM agent answered correctly in **exactly 1 of 336 episodes** (sharded:directory, R=20, query cb-23).

### Mean reads consumed (Oracle / BM25 / LLM)

| condition | R | Oracle | BM25-router | LLM |
|---|---:|---:|---:|---:|
| monolithic        |  5 |  4.89 |  5.00 |  3.46 |
| monolithic        | 10 |  9.71 | 10.00 |  6.54 |
| monolithic        | 20 | 19.36 | 20.00 | 11.64 |
| monolithic        | 40 | 38.64 | 40.00 | 25.04 |
| sharded:directory |  5 |  3.04 |  5.00 |  3.14 |
| sharded:directory | 10 |  3.04 |  8.71 |  4.14 |
| sharded:directory | 20 |  3.04 | 14.79 |  8.14 |
| sharded:directory | 40 |  3.04 | 26.93 | 11.64 |
| sharded:semantic  |  5 |  3.39 |  5.00 |  5.00 |
| sharded:semantic  | 10 |  3.39 |  6.36 |  9.96 |
| sharded:semantic  | 20 |  3.39 |  6.43 | 13.89 |
| sharded:semantic  | 40 |  3.39 |  6.43 | 13.57 |

Mean reads-to-success (successes only) is defined only where a success exists: the single LLM success
(directory R=20) used **2 reads**. All other LLM cells have no successes, so reads-to-success is undefined.

---

## Pre-registered hypotheses — mechanical PASS/FAIL (all evaluated @ R=10)

LLM success@R=10: **monolithic = 0.000, sharded:directory = 0.000, sharded:semantic = 0.000.**

| Claim | Definition | Computation | Result |
|---|---|---|---|
| **H1** sharding helps the agent | semantic − monolithic ≥ +0.20 | 0.000 − 0.000 = **+0.000** (< 0.20) | **FAIL** |
| **H2** LLM beats lexical BM25 | semantic > 0.071 | 0.000 **>** 0.071 is false | **FAIL** |
| **H3** semantic ≥ directory | semantic ≥ directory | 0.000 ≥ 0.000 is true | **PASS** (trivially, both 0) |

> **No combined verdict is drawn.** H3 passes only because both terms are zero; it carries no
> positive signal. These are mechanical comparisons against fixed thresholds, presented for operator review.

---

## Action-parse-failure rate

**0.000** — **0 parse failures across all 4,736 model calls** (336 episodes). The single retry path
(`RETRY_SUFFIX`) was never exercised and there were 0 wasted no-op steps from unparseable replies.

This is an important and honest framing: **the failure mode is NOT malformed output.** Llama-3.1-8B
reliably emits exactly one well-formed action line that `parse_action` accepts. The agent fails by
**over-reading and never committing** — it keeps issuing `READ_ROUTER` / `READ_SHARD` until the read
budget is exhausted (or the no-progress guard fires) instead of issuing `ANSWER`.

---

## Example traces (one success, two failures)

### ✅ Success — sharded:directory, R=20, cb-23 (2 reads)
Query: *"which file defines the named scheduler priority levels like ImmediatePriority and NormalPriority"*
Gold: `packages/scheduler/src/SchedulerPriorities.js`

```
READ_ROUTER                                  cost=1 reads=1  router page 1/1: 46 shards visible
READ_SHARD packages/scheduler                cost=1 reads=2  shard page 1/1: 29 files visible
ANSWER packages/scheduler/src/SchedulerPriorities.js   cost=0 reads=2  -> SUCCESS
```
The model routed on the meaningful directory shard key `packages/scheduler`, that shard fit on **one
page (29 files)**, the gold path was visible, and the model committed immediately. This is the only
episode in which all of those conditions held at once.

### ✗ Failure — monolithic, R=10, cb-01 (budget exhausted, never committed)
Query: *"where is the fiber work loop that drives reconciliation implemented"*
Gold: `packages/react-reconciler/src/ReactFiberWorkLoop.js`

```
READ_ROUTER  reads=1  flat manifest page 1/55: 203 files visible
READ_ROUTER  reads=2  flat manifest page 2/55: 321 files visible
READ_ROUTER  reads=3  ... 423 files
...                    (paged the flat manifest sequentially)
READ_ROUTER  reads=10 flat manifest page 10/55: 1216 files visible
(budget exhausted; no ANSWER ever issued)   answer=∅
```
With no router to route on, the monolithic agent just pages the flat listing and never decides.

### ✗ Failure — sharded:semantic, R=10, cb-01 (routed into the catch-all shard)
Same query/gold as above. Gold actually lives in semantic shard `sem-30`.

```
READ_ROUTER          reads=1  router page 1/1: 46 shards visible   (keys are opaque: sem-00..sem-45)
READ_SHARD sem-21    reads=2  shard sem-21 page 1/8: 117 files
READ_SHARD sem-21    reads=3  ... page 2/8
...                           (paged the entire 903-file catch-all shard sem-21)
READ_SHARD sem-21    reads=9  shard sem-21 page 8/8: 903 files
READ_SHARD sem-44    reads=10 shard sem-44 page 1/5
(budget exhausted)   answer=∅
```
The opaque `sem-NN` keys give the model **no routing signal**, so it dove into `sem-21` (a 903-file
catch-all) and burned the whole budget paging it — never reaching `sem-30`.

---

## Threats to validity (honest, pre-committed where noted)

1. **Routing-information asymmetry between the LLM and the BM25 baseline (structural).** The router
   table the LLM reads contains only `| shard_key | file_count |`. **Directory** shard keys are
   meaningful paths (`packages/scheduler`, `packages/react-reconciler`) and are navigable; **semantic**
   shard keys are opaque (`sem-00`..`sem-45`) and carry no signal — the model routes blind. By
   contrast the BM25 `shard_router` (`codebase_bench.py`) indexes each shard's full
   `basename + summary` text **for free** at routing time. So the lexical baseline sees inside the
   shards while the LLM sees only a name and a count. H2/H3 are therefore stacked against the LLM for
   a **harness-design** reason, not necessarily a model-capability reason. This was identified before
   the run and is the single most important caveat.

2. **Over-reading / non-commitment is the dominant failure (model behavior).** Under a faithful,
   neutral instruction Llama-3.1-8B almost never issues `ANSWER`; it keeps reading. It committed only
   in the one case where the routed shard fit on a single short page (29 files). On realistic
   ~100–900-file shard pages it defaults to reading more. Absolute success is therefore near-zero in
   **every** condition, which is what makes H1's effect size collapse to 0.

3. **Monolithic flat-layout ordering caveat (from the harness memo).** As documented in
   `RESULTS-agent-trace-harness.md`, even the Oracle scores only 0.036 in monolithic mode because the
   flat manifest's page order can push the gold file past the budget horizon; the monolithic baseline
   is intrinsically weak and a poor "floor" for an LLM comparison. H1 subtracts against this weak
   floor.

4. **Single model, single seed, greedy, n = 28.** One 8B model, one deterministic decode, 28 queries
   per cell. No sampling spread, no larger model, no confidence intervals. The 1/336 success rate is
   too sparse to support any quantitative claim about *which* condition is better.

5. **Prompt-construction deviations (see below).** The discovered-file listing and the no-progress
   nudge are augmentations beyond a bare `render_prompt`. They were frozen before the run and are
   neutral across modes, but they are deviations from "inject `complete` into `LLMPolicy` and run it
   as-is" and could in principle interact with results.

---

## Deviations from the literal instructions (all frozen before the run; none tuned against scores)

- **Custom episode runner instead of `LLMPolicy.act` / `run_episode`.** `LLMPolicy`'s
  `render_prompt`/`parse_action` are reused **verbatim as components**, but the episode loop is a
  custom one in `agent_llm.py`. This was required to implement the pre-registered parse-failure
  accounting (count as wasted no-op; ≤1 retry) and a no-progress termination guard, which the stock
  driver does not provide.
- **Discovered-file listing appended to the prompt.** `LLMPolicy.render_prompt` emits only the
  *count* of discovered files, not their paths. Without paths the agent cannot legally name an
  `OPEN_FILE`/`ANSWER` target and the eval is vacuous. We append the exact entries the environment
  already exposes in `obs.discovered` (files the agent already paid reads to reveal) — bounded by
  `LIST_CAP=400` / `LIST_CHAR_BUDGET=30000`. We did **not** surface shard summaries at the router
  (that would break read-budget semantics and hand the LLM the BM25 advantage).
- **No-progress nudge (`NUDGE_TEXT`).** Injected only when the previous action returned no new
  information (re-read of an exhausted shard/router, unknown shard, bad path). Greedy decoding on an
  unchanged observation reproduces the identical action forever; the nudge breaks that loop. It offers
  **both** "read a different shard" and "ANSWER the best match" — it does not push toward answering.
- **No ANSWER-emphasizing final ask.** During pre-run calibration we found that an instruction
  emphasizing `ANSWER` made the model commit (and succeed) far more often. That would be tuning the
  prompt against success, which the pre-registration forbids, so it was deliberately **excluded**. The
  near-zero scores are a direct consequence of keeping the prompt neutral.

---

## Determinism note

Greedy single run is the official result. The harness `_digest` over all 336 LLM `EpisodeResult`s is
`41b82998a77c84edc074a0b7429333c7c9d87326cb6533681003a743696accec`, and it **recomputes byte-identically
from the frozen JSONL** (`results/agent-trace-llm-traces.jsonl`). Per the pre-registration we accept
minor residual cuBLAS nondeterminism (`use_deterministic_algorithms(..., warn_only=True)`); the digest
above is the recorded reference for this run.

## Artifacts

- `kb_bench/agent_llm.py` — torch/transformers backend + LLM runner/driver (the only new source file;
  **no torch import is added to `agent_bench.py`**).
- `results/agent-trace-llm-traces.jsonl` — all 336 episode traces (frozen).
- `kb_bench/data/agent-trace-llm.csv` — per-(condition × R) aggregates incl. `parse_failure_rate`.
- `results/agent-trace-baseline.csv` — frozen Oracle/BM25 bracket (unchanged).

## Reproduce

```bash
# deterministic, ~1.6 h on one idle RTX A6000; model is HF-cached (no download)
~/.venvs/finetune/bin/python kb_bench/agent_llm.py
# -> writes results/agent-trace-llm-traces.jsonl + kb_bench/data/agent-trace-llm.csv
#    and prints LLM trace digest 41b82998...

# harness integrity (system python3, torch-free):
python3 kb_bench/agent_bench.py --self-test     # PASS, [ok] no torch imported
python3 kb_bench/agent_bench.py                 # baseline digest 2273b4c1...
```

---

**Operator review required.** The numbers, the per-claim PASS/FAIL, and the threats are presented
above without a synthesized conclusion, per instruction. STOP.

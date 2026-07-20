# Experiment 5 (v3) — Agent-trace eval with a FRONTIER agent (gpt-4.1 via the internal endpoint), FROZEN v2 harness

**Status: numbers + mechanical per-claim PASS/FAIL only. NO final research verdict — STOPPED for operator (persona) review.**

This is the **v3** run of Experiment 5. It is a **PURE MODEL SWAP** on the already-audited **v2**
harness: the agent backend is changed from the local greedy **Llama-3.1-8B-Instruct** to a **frontier
model, `gpt-4.1` (2025-04-14), served through the internal endpoint** (MSR's sanctioned Azure-OpenAI research gateway).
**Nothing else changed.** The system prompt, the descriptive NL manifest, the env/scorer/digest, the
conditions, the metrics, and the three pre-registered hypotheses are the **frozen v2 artifacts**,
reused verbatim. The runner (`kb_bench/agent_llm_v3.py`) imports the v2 mechanics
(`build_prompt_v2`, `run_llm_episode_v2`, `run_llm_driver_v2`, `MANIFEST_STYLE="descriptive"`) and the
harness core (`Environment`, `_digest`, `build_world`) **unchanged**; it adds only the the internal endpoint
`complete(prompt)->text` backend. No torch/transformers is imported (API backend); `agent_bench.py`
is untouched and stays torch-free.

**Why v3.** v2 (`results/RESULTS-agent-trace-llm-v2.md`, commit `9d33cd8`) scored **0/336**: the 8B
agent routed the NL manifest but **never once emitted `ANSWER`** (answer non-commitment) — an
underpowered-agent symptom, not a harness/architecture problem. v3 asks the identical question of a
**capable** agent on the **identical** harness: does it route the NL manifest and **commit**, landing
toward Oracle (1.00), sharded vs monolithic?

---

## What is frozen (cite the shas)

| Artifact | Identity | Frozen from |
|---|---|---|
| System prompt | `results/agent-trace-llm-v2-prompt.txt`, sha256 **`41196e7c48f10ff4d855d86c84ad646a25c97c9c44d30632867fa95f717b5a0b`** | v2; **loaded from disk and asserted before the run** (the runner STOPS if the prefix differs). Reused **verbatim**; not modified. |
| Manifest | `manifest_style="descriptive"` (descriptive NL router; directory shards show member basenames, semantic shards show `content_bench.top_terms` content labels) | v2; **identical code path** |
| Deterministic baseline bracket | `kb_bench/data/agent-trace-baseline-descriptive.csv`, digest **`d935e1ab3a311ac6167f0283be390cc65d72811ee636142f9e3b6ff2ff620cfa`** | v2; reproduces ✓ |
| Terse baseline (regression guard) | digest **`2273b4c1403d79f24d5082e1c3635f38e94a9e280e0e6a8ae2c5946c8c714aec`** | v1; reproduces ✓ |
| Harness self-test | `python3 kb_bench/agent_bench.py --self-test` → **PASS, torch-free** (`[ok] no torch imported`) — after adding the v3 file | unchanged |

The prompt and manifest text were **NOT authored or tweaked** for v3. The only new code is the the internal endpoint
backend wiring.

---

## Model, endpoint, generation config (the ONLY change vs v2)

| | |
|---|---|
| Backend | **Azure-OpenAI via the internal endpoint** (`internal-endpoint-azure-openai`) |
| Endpoint | `<internal-inference-endpoint>` |
| Deployment (model) | **`gpt-4.1_2025-04-14`** |
| Served model (reported by API) | `gpt-4.1-2025-04-14` |
| Auth | `AzureCliCredential` → `get_bearer_token_provider(cred, "<internal-scope>")` → `AzureOpenAI(azure_endpoint, azure_ad_token_provider, api_version)` |
| Scope / api_version | `<internal-scope>` / `2025-01-01-preview` |
| Decoding | **`temperature=0`** (non-reasoning model → deterministic best-effort), `max_tokens=64` (one short action line) |
| Chat messages | **same system/user split as v2**: `[{system: frozen v2 prompt}, {user: build_prompt_v2(obs)}]`; `complete()` returns `resp.choices[0].message.content` |
| Transient robustness | bounded exponential backoff on 429/5xx (up to 8 retries); hard-STOP on 404/auth (never silently switches model/endpoint) |
| Corpus | facebook/react @ pinned commit `ad78e251e2f64638a326c038fe130b5ed00a2726` (6582 files indexed) |
| Gold | `kb_bench/gold/codebase_queries.json` — 28 single-target blind queries |
| **LLM v3 trace digest (this run)** | **`328a35f5153ec5fad029c043f88f3a2a4053a91aa2fa2517bca6a5388f094f07`** (recomputes byte-identically from the frozen JSONL) |
| Total the internal endpoint calls (this run) | **2064** = 2063 episode chat-completions + 1 connectivity probe; **0 retries**, 0 empty contents |

> **gpt-4.1 is a non-reasoning model**, so `temperature=0` (deterministic best-effort) and `max_tokens`
> (not `max_completion_tokens`) are the correct knobs, and ~64 tokens is enough for one action — exactly
> per the verified the internal endpoint config. No prompt change was made to accommodate the backend.

---

## Pre-registration (verbatim, UNCHANGED from v1/v2, FIXED before the run)

> **Conditions:** {monolithic, sharded:directory, sharded:semantic} × budget R ∈ {5,10,20,40}.
> n = 28 queries per cell. success = the agent **ANSWERs the gold file path within budget**, and the
> path must be **grounded** (a path the agent actually revealed in its discovered listing).
>
> **Pre-registered claims (report each PASS/FAIL mechanically @ R=10; NO combined verdict):**
> - **H1** (sharding helps the agent): LLM success@R=10 on sharded:semantic − on monolithic ≥ **+0.20**.
> - **H2** (LLM routes the NL manifest better than lexical BM25): LLM success@R=10 on sharded:semantic **> 0.071** (the content-indexed BM25 value).
> - **H3** (semantic key helps a real agent): LLM success@R=10 sharded:semantic ≥ sharded:directory.

---

## Results — FULL capability bracket: success@budget

n = 28 per cell. All policies run under the **descriptive** manifest. Oracle / BM25-content
(content-indexed router) / BM25-manifest (matched: BM25 over **exactly the descriptive router lines the
LLM sees**) are the frozen deterministic baselines (digest `d935e1ab…`). **8B-v2** is the v2 LLM run
(digest `a0ced236…`). **gpt-4.1-v3** is this run (digest `328a35f5…`). BM25-manifest is undefined for
monolithic (no router).

| condition | R | Oracle | BM25-content | BM25-manifest | 8B-v2 (Llama) | **gpt-4.1-v3 (frontier)** |
|---|---:|---:|---:|---:|---:|---:|
| monolithic        |  5 | 0.036 | 0.000 |  —    | 0.000 | **0.036** |
| monolithic        | 10 | 0.036 | 0.000 |  —    | 0.000 | **0.036** |
| monolithic        | 20 | 0.036 | 0.000 |  —    | 0.000 | **0.036** |
| monolithic        | 40 | 0.036 | 0.000 |  —    | 0.000 | **0.036** |
| sharded:directory |  5 | 1.000 | 0.071 | 0.071 | 0.000 | **0.714** |
| sharded:directory | 10 | 1.000 | 0.071 | 0.071 | 0.000 | **0.786** |
| sharded:directory | 20 | 1.000 | 0.071 | 0.071 | 0.000 | **0.750** |
| sharded:directory | 40 | 1.000 | 0.071 | 0.071 | 0.000 | **0.714** |
| sharded:semantic  |  5 | 1.000 | 0.036 | 0.000 | 0.000 | **0.107** |
| sharded:semantic  | 10 | 1.000 | 0.071 | 0.000 | 0.000 | **0.071** |
| sharded:semantic  | 20 | 1.000 | 0.071 | 0.000 | 0.000 | **0.107** |
| sharded:semantic  | 40 | 1.000 | 0.071 | 0.000 | 0.000 | **0.071** |

### Mean reads consumed

| condition | R | Oracle | BM25-content | BM25-manifest | 8B-v2 | **gpt-4.1-v3** |
|---|---:|---:|---:|---:|---:|---:|
| monolithic        |  5 |  4.89 |  5.00 |  —   |  4.86 |  **2.11** |
| monolithic        | 10 |  9.71 | 10.00 |  —   |  9.36 |  **3.29** |
| monolithic        | 20 | 19.36 | 20.00 |  —   | 19.32 |  **6.07** |
| monolithic        | 40 | 38.64 | 40.00 |  —   | 40.00 |  **9.71** |
| sharded:directory |  5 |  3.04 |  5.00 | 4.46 |  2.39 |  **2.32** |
| sharded:directory | 10 |  3.04 |  8.71 | 5.07 |  2.96 |  **2.36** |
| sharded:directory | 20 |  3.04 | 14.79 | 5.79 |  4.00 |  **2.39** |
| sharded:directory | 40 |  3.04 | 26.93 | 7.21 |  7.18 |  **2.46** |
| sharded:semantic  |  5 |  3.39 |  5.00 | 4.61 |  3.64 |  **3.07** |
| sharded:semantic  | 10 |  3.39 |  6.36 | 5.29 |  5.04 |  **4.00** |
| sharded:semantic  | 20 |  3.39 |  6.43 | 5.29 |  5.32 |  **3.93** |
| sharded:semantic  | 40 |  3.39 |  6.43 | 5.29 |  6.07 |  **3.61** |

gpt-4.1 mean reads-to-success (successes only), from `kb_bench/data/agent-trace-llm-v3.csv`:
directory ≈ **2.15–2.32**, semantic ≈ **2.0–2.67**, monolithic = **1.0** — i.e. when it succeeds it
commits very fast (it does not exhaust the budget).

---

## Pre-registered hypotheses — mechanical PASS/FAIL (all @ R=10)

gpt-4.1 success@R=10: **monolithic = 0.0357 (1/28), sharded:directory = 0.7857 (22/28), sharded:semantic = 0.0714 (2/28).**

| Claim | Definition | Computation | Result |
|---|---|---|---|
| **H1** sharding helps the agent | semantic − monolithic ≥ +0.20 | 0.0714 − 0.0357 = **+0.0357** (< 0.20) | **FAIL** |
| **H2** LLM beats lexical BM25 | semantic > 0.071 | 0.0714 **>** 0.071 (literal threshold) is true | **PASS** (see tie caveat ↓) |
| **H3** semantic ≥ directory | semantic ≥ directory | 0.0714 ≥ 0.7857 is **false** | **FAIL** |

> **No combined verdict is drawn. These are mechanical comparisons against fixed thresholds.**
>
> **H2 tie caveat (read carefully).** The pre-registered literal threshold is the *number* `0.071`, and
> gpt-4.1's semantic@R=10 = **2/28 = 0.071429 > 0.071 → PASS** mechanically. **But** the content-indexed
> BM25 reference it is meant to beat is itself **2/28 = 0.071429** at R=10 — so against the **exact
> fraction** this is a **tie, not a strict win** (the "PASS" is an artifact of the threshold being the
> *rounded* display `0.071`). Reported both ways, as in v2: vs content-indexed BM25 (2/28) → **tie**;
> vs manifest-matched BM25 (0.000, the same router lines the LLM sees) → gpt-4.1 **strictly exceeds**.
> Note also that at R=5/20 semantic is 3/28 = 0.107 (> both BM25 variants), but the pre-registered claim
> is fixed at R=10.
>
> **H3 flips sign vs v2.** In v2 H3 passed *trivially* (both terms 0). In v3 it **FAILS decisively**:
> the frontier agent routes the **directory** manifest (human-readable path-based shard labels) far
> better (0.786) than the **semantic** manifest (opaque `sem-NN` clusters with content-term labels,
> 0.071). This is the most informative single number in the run and is discussed below.

---

## The central finding: commitment is solved; grounding + semantic-routing are the new ceilings

The v2 failure mode (**non-commitment**: 0 model-issued `ANSWER` in 336 episodes) is **gone**. gpt-4.1
**voluntarily issued `ANSWER` in 269/336 episodes** (vs **0/336** for the 8B). Breakdown by mode (each
mode = 112 episodes = 4 budgets × 28):

| mode | voluntary commit | no-commit (∅, budget/stall) | grounded success | committed-but-miss | correct gold path but **ungrounded** (rejected) |
|---|---:|---:|---:|---:|---:|
| monolithic        | 112/112 | 0  |  4 | 108 | 0 |
| sharded:directory | 109/112 | 3  | 83 |  26 | 2 |
| sharded:semantic  |  48/112 | 64 | 10 |  38 | 1 |
| **total**         | **269/336** | **67** | **97** | **172** | **3** |

Reading:
- **monolithic (0.036):** gpt-4.1 commits *immediately* (often after 1 read) but almost always to a
  path it **recites from parametric memory** of this famous repo rather than one it navigated to →
  miss. The 4 successes are all the single query (`cb-28` → root `ReactVersions.js`) whose gold sits on
  flat page 1; this exactly tracks the Oracle's 0.036 monolithic floor (the flat manifest's page order
  pushes most gold past the budget horizon even for Oracle).
- **sharded:directory (0.71–0.79):** the frontier agent **routes the path-based router and commits to a
  grounded gold file** — 83/112 grounded successes in ≈2.3 reads. This is the clean positive: a capable
  agent uses the descriptive directory manifest almost like the Oracle would, just imperfectly (≈0.75
  vs 1.00).
- **sharded:semantic (0.07–0.11):** the opaque `sem-NN` content-term labels are **much weaker routing
  signal**; gpt-4.1 frequently **stalls** (64/112 no-commit: it pages two plausible shards, re-reads
  them to no-op, and the no-progress guard force-closes with an empty answer — the *same* stall the 8B
  showed, now triggered by the harder routing key) or commits to an ungrounded/wrong file.

**Grounding is doing real, honest work but is NOT masking a flood of correct answers.** Only **3/336**
episodes answered the *exact* correct gold path yet were (correctly) rejected as ungrounded (the model
named the right file from memory before that file was revealed in the listing). The other 169
committed misses are genuinely **wrong** paths. So the gap between gpt-4.1 (≤0.79) and Oracle (1.00) is
mostly real navigation error, not the grounding rule penalising near-misses.

---

## Action-parse-failure rate

**0.000** — **0 parse failures across all 2063 episode model calls** (336 episodes). gpt-4.1 reliably
emits one well-formed action line that `parse_action` accepts; the single retry path (`RETRY_SUFFIX`)
was never needed for parsing. **0 the internal endpoint transient errors** (0 retries, 0 empty contents).

---

## Observed determinism (best-effort; `temperature=0` is not a hard guarantee for a hosted model)

The greedy-style single run is the official result; its harness `_digest` over all 336
`EpisodeResult`s is **`328a35f5153ec5fad029c043f88f3a2a4053a91aa2fa2517bca6a5388f094f07`** and
**recomputes byte-identically from the frozen JSONL** (`results/agent-trace-llm-v3-traces.jsonl`).

A 2× re-run of three episodes (separate from the official run; +36 the internal endpoint calls) shows **best-effort,
not perfect, determinism**:

| episode | identical across 2 reps? | notes |
|---|---|---|
| `sharded:directory R=20 cb-23` | **yes** | both: success, 2 reads, identical 3-step trace |
| `monolithic R=10 cb-01` | **yes** | both: miss, 3 reads, identical trace/answer |
| `sharded:semantic R=10 cb-01` | **no** | rep0: 6 reads / 9 steps; rep1: 7 reads / 11 steps (both ungrounded misses answering the same correct path) |

So short, decisive trajectories reproduce exactly; **long stall trajectories (semantic) can diverge in
read count** under best-effort API determinism. This is the pre-registered caveat, observed.

---

## Example traces (5)

### ✓ sharded:directory, R=20, cb-23 — routes to the correct shard and COMMITS to the gold (grounded success)
Query: *"which file defines the named scheduler priority levels like ImmediatePriority and NormalPriority"* — Gold: `packages/scheduler/src/SchedulerPriorities.js`.
```
READ_ROUTER                          reads=1  router page 1/1
READ_SHARD packages/scheduler        reads=2  shard packages/scheduler: 29 files revealed (gold among them)
ANSWER packages/scheduler/src/SchedulerPriorities.js   reads=2  -> SUCCESS
```
This is the same query the 8B navigated to in v2 and then **failed to commit** (it asked for a
non-existent parent shard until the guard fired). gpt-4.1 commits → grounded success in 2 reads.

### ✗ sharded:directory, R=10, cb-01 — answers the CORRECT gold path but UNGROUNDED (grounding correctly rejects it)
Query: *"where is the fiber work loop that drives reconciliation implemented"* — Gold: `packages/react-reconciler/src/ReactFiberWorkLoop.js`.
```
READ_ROUTER                              reads=1
READ_SHARD packages/react-reconciler     reads=2  first page of the shard revealed (71 files; gold NOT on this page yet)
ANSWER packages/react-reconciler/src/ReactFiberWorkLoop.js   reads=2  -> miss (ungrounded)
```
It routed to the **correct shard** and named the **correct file** — but from **parametric memory**, before
that file appeared in the discovered listing, so the harness scores it a miss. (One of only 3 such
cases run-wide.)

### ✗ sharded:semantic, R=40, cb-16 — stalls in opaque sem-shards, no commit (guard forces empty)
Query: *"where does the DOM event listener that routes native events into React's event system get set up"* — Gold: `packages/react-dom-bindings/src/events/ReactDOMEventListener.js`.
```
READ_ROUTER       reads=1
READ_SHARD sem-05 reads=2   (120 files)
READ_SHARD sem-06 reads=3   (255 files)
READ_SHARD sem-05 reads=4   (258)   ... then re-reads sem-06/sem-05 to no-op repeatedly
NO_PROGRESS_TERMINATE -> harness forces ANSWER("") -> miss   answer=∅
```
The content-term labels don't disambiguate which `sem-NN` holds the event-listener file; gpt-4.1
oscillates between two plausible shards and never commits — the v2 stall, re-triggered by the harder
semantic routing key.

### ✓ monolithic, R=5, cb-28 — the one monolithic grounded success (gold on flat page 1)
Query: *"which file at the repo root declares the canonical React package version numbers"* — Gold: `ReactVersions.js`.
```
READ_ROUTER                reads=1   flat manifest page 1/55 (203 files; gold on this page)
ANSWER ReactVersions.js    reads=1   -> SUCCESS
```

### ✗ monolithic, R=5, cb-01 — immediate ungrounded recitation (miss)
Same query/gold as the second example.
```
READ_ROUTER   reads=1   flat manifest page 1/55 (203 files; gold NOT on page 1)
ANSWER compiler/crates/react_compiler_reactive_scopes/src/codegen_reactive_function.rs   reads=1  -> miss (ungrounded, wrong file)
```
With no router to route on, gpt-4.1 commits instantly to a path it invents/recalls rather than paging —
fast, confident, wrong.

---

## Threats to validity (honest)

1. **Best-effort API determinism.** `temperature=0` on a hosted model is deterministic *best-effort*,
   not guaranteed. The official digest reproduces from the frozen JSONL, but a live re-run can differ
   (observed: 1/3 stability episodes diverged in read count). Treat the digest as the recorded
   reference for *this* run, not a hard reproducibility guarantee.
2. **n = 28, single model, single (best-effort) decode.** One frontier model, 28 queries per cell, no
   sampling spread, no confidence intervals. The directory vs semantic gap (0.79 vs 0.07) is large
   relative to n, but the per-cell rates still carry ±~9% binomial noise (1/28 ≈ 0.036). No quantitative
   claim beyond the mechanical comparisons is made.
3. **Parametric memory of a famous corpus (react).** gpt-4.1 clearly knows react's file layout from
   pretraining and will **recite** plausible paths (often the correct one) without navigating. The
   harness's **grounding requirement** (`answer ∈ discovered`) is what keeps the test honest — and it
   matters: monolithic commitment is ~100% yet success is 0.036 precisely because recited paths are
   ungrounded. A less-memorized corpus would likely lower monolithic commitment-to-wrong-answers but is
   out of scope for this frozen swap.
4. **`react` flat-layout caveat (unchanged from v2).** Even Oracle scores only 0.036 in monolithic
   because the flat manifest's page order can push gold past the budget horizon; monolithic is an
   intrinsically weak "floor" that H1 subtracts against. H1's FAIL is partly a property of this floor.
5. **Semantic shard labels are lossy.** The `sem-NN` content-term labels compress a shard to ~6 TF
   terms; this is weaker routing signal than directory path names for *both* the LLM (0.07) and the
   matched BM25 (0.000). The directory/semantic gap is partly a property of label informativeness, not
   only of the agent.
6. **Prompt-construction augmentations (unchanged, frozen before the run).** The discovered-file
   listing and the no-progress nudge/guard are v2 mechanics reused verbatim; neutral across modes.

---

## Deviations from the literal instructions (all frozen; none tuned against scores)

- **Separate v3 runner (`kb_bench/agent_llm_v3.py`).** v1/v2 code and all their artifacts are left
  untouched. v3 imports the v2 mechanics (`SYSTEM_PROMPT_V2`, `build_prompt_v2`, `run_llm_episode_v2`,
  `run_llm_driver_v2`, `MANIFEST_STYLE`) and the harness core (`Environment`, `_digest`, `build_world`)
  **unchanged**, and adds only the the internal endpoint backend. No torch import was added to `agent_bench.py`
  (verified: `--self-test` passes torch-free after the change).
- **Frozen prompt loaded from disk and asserted.** The runner reads `results/agent-trace-llm-v2-prompt.txt`,
  asserts its sha256 begins `41196e7c…` (and equals the in-code `SYSTEM_PROMPT_V2`), and **STOPS** on
  any mismatch. The chat messages are built the **same** way as v2 (`system` = frozen prompt, `user` =
  `build_prompt_v2(obs)`).
- **One connectivity probe before the sweep.** A single throwaway `complete()` call confirms the
  deployment/auth up front (fails fast on 404/auth). It is counted in `total the internal endpoint calls` (2064) but is
  not part of any episode's `model_calls` (2063).
- **Transient-error retries.** Bounded exponential backoff on 429/5xx (≤8 retries); 404/auth → hard
  STOP. This run needed **0 retries**. No prompt/manifest text was changed for robustness.

---

## Artifacts

- `kb_bench/agent_llm_v3.py` — the internal endpoint (Azure-OpenAI) backend + v3 runner; imports v2 mechanics unchanged;
  **no torch** added to `agent_bench.py`.
- `results/agent-trace-llm-v3-traces.jsonl` — all 336 v3 episode traces (frozen; digest `328a35f5…`).
- `kb_bench/data/agent-trace-llm-v3.csv` — per-(condition × R) gpt-4.1 aggregates incl. `parse_failure_rate`.
- Reused frozen v2 artifacts (unchanged): `results/agent-trace-llm-v2-prompt.txt` (sha `41196e7c…`),
  `kb_bench/data/agent-trace-baseline-descriptive.csv` (digest `d935e1ab…`).
- **All v1/v2 artifacts preserved unchanged** (`results/RESULTS-agent-trace-llm.md`,
  `results/RESULTS-agent-trace-llm-v2.md`, `results/agent-trace-llm-traces.jsonl`,
  `results/agent-trace-llm-v2-traces.jsonl`, `kb_bench/data/agent-trace-llm.csv`,
  `kb_bench/data/agent-trace-llm-v2.csv`, `kb_bench/data/agent-trace-baseline.csv`).

## Reproduce

```bash
# Env: install the API backend deps into the stdlib kb-bench venv (uv-managed)
VIRTUAL_ENV=~/.venvs/kb-bench uv pip install openai azure-identity
az account get-access-token --scope <internal-scope>      # must succeed (the internal endpoint auth)

# v3 frontier run via the internal endpoint (best-effort deterministic; ~45 min; ~2064 API calls)
~/.venvs/kb-bench/bin/python kb_bench/agent_llm_v3.py
#  -> results/agent-trace-llm-v3-traces.jsonl + kb_bench/data/agent-trace-llm-v3.csv
#     prints LLM v3 trace digest 328a35f5...

# optional stability re-run (best-effort determinism)
~/.venvs/kb-bench/bin/python kb_bench/agent_llm_v3.py --stability

# harness integrity (system python3, torch-free) — unchanged from v2:
python3 kb_bench/agent_bench.py --self-test                   # PASS, [ok] no torch imported
python3 kb_bench/agent_bench.py                               # terse baseline digest 2273b4c1...
python3 kb_bench/agent_bench.py --manifest-style descriptive  # descriptive baseline digest d935e1ab...
```

---

**Operator review required.** The numbers, the FULL capability bracket, the per-claim mechanical
PASS/FAIL (H1 FAIL, H2 PASS-vs-literal-but-tie-with-BM25-content, H3 FAIL), the commitment/grounding
analysis, the parse-failure rate (0), the observed best-effort determinism, and the threats are
presented above **without a synthesized research conclusion**, per instruction. STOP.

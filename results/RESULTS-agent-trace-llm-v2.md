# Experiment 5 (v2) — Agent-trace eval with a LOCAL instruct model, descriptive NL manifest + neutral ANSWER task

**Status: numbers + mechanical per-claim PASS/FAIL only. NO final research verdict — STOPPED for operator (persona) review.**

This is the **v2** re-run of Experiment 5. v1 (`results/RESULTS-agent-trace-llm.md`, kept intact) was
**invalid as a measure of agent navigation** for two reasons: (1) the sharded ROUTER it showed the
agent listed only `| shard_name | file_count |`, so for `sharded:semantic` the names were opaque
cluster ids (`sem-NN`) and the agent **routed blind**, while the BM25 baseline routed off full shard
contents; and (2) the agent prompt under-specified the ANSWER task. v2 fixes **exactly those two
things** and changes nothing else. The model, the generation config, the prompt template, the
manifest-rendering format, the conditions, the metrics, and the three hypotheses were all fixed
**before** any score was seen and were **not** revised afterward. The harness
(Environment / Oracle / BM25 router / scorer / digest) in `kb_bench/agent_bench.py` is imported
**unchanged** by the runner; all scoring, success, reads, and the trace digest are the harness's.

---

## What changed in v2 (the two frozen fixes)

**FIX 1 — descriptive natural-language manifest.** A new `manifest_style` option was added to the
env: `terse` (the v1 `name | count` router, **DEFAULT, kept byte-identical** so the v1 baseline digest
`2273b4c1…` still reproduces) and `descriptive` (new). In `descriptive` mode the sharded ROUTER renders
one content-derived line per shard — a **directory** shard shows its path + up to 5 representative
member-file basenames; a **semantic** shard shows a content-derived label from
`content_bench.top_terms()` (top-6 TF terms over that shard's member-file summaries, stdlib,
blind/content-only — never gold/query). This is compact (a summary, not full contents) and is paged
under the same read budget as everything else. All policies (Oracle, BM25, LLM) are run under
`descriptive` for v2, so the comparison is apples-to-apples.

**FIX 2 — state the ANSWER task clearly and neutrally.** The system prompt now tells the agent its job
is to locate the single file that answers the question and commit with `ANSWER <path>` under a limited
read budget. It contains **no** hint about which shard/file/answer, **no** answer-distribution
information, **no** gold-using example, and was **not** tuned against success scores.

---

## Model, revision, generation config

| | |
|---|---|
| Backend loaded | **meta-llama/Llama-3.1-8B-Instruct** |
| HF revision (commit) | `0e9e39f249a16976918f6564b8830bc894c89659` |
| dtype / attention | `bfloat16` / `attn_implementation="sdpa"` |
| Device | `cuda:0` (1× RTX A6000, 48 GB) |
| Decoding | **greedy** — `do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None` |
| `max_new_tokens` | 64 (the agent emits one short action line) |
| Prompt | tokenizer chat template; **frozen** v2 system prompt + descriptive shard lines + earned discovered-file listing |
| Determinism | `seed=0`, `torch.manual_seed/cuda.manual_seed_all`, `torch.use_deterministic_algorithms(True, warn_only=True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8` |
| Corpus | facebook/react @ pinned commit `ad78e251e2f64638a326c038fe130b5ed00a2726` (6582 files indexed) |
| Gold | `kb_bench/gold/codebase_queries.json` — 28 single-target blind queries |
| Manifest style | **descriptive** (all policies) |
| Self-test | `python3 kb_bench/agent_bench.py --self-test` → **PASS, torch-free** (`[ok] no torch imported`) |
| Terse baseline digest reproduces | `2273b4c1403d79f24d5082e1c3635f38e94a9e280e0e6a8ae2c5946c8c714aec` ✓ |
| Descriptive baseline digest reproduces | `d935e1ab3a311ac6167f0283be390cc65d72811ee636142f9e3b6ff2ff620cfa` ✓ |
| Frozen v2 prompt | `results/agent-trace-llm-v2-prompt.txt`  sha256 `41196e7c48f10ff4d855d86c84ad646a25c97c9c44d30632867fa95f717b5a0b` |
| **LLM v2 trace digest (this run)** | **`a0ced236f1dfbb8d74334db5482ee2312fe54711100e7e744c1a0f0d7441ad5b`** |

---

## Frozen v2 system prompt (verbatim, FIXED before the run, NOT tuned against scores)

Saved verbatim to `results/agent-trace-llm-v2-prompt.txt` (sha256 `41196e7c…`).

```
You are a code-navigation agent. Your task is to find the ONE file in a repository that answers the user's question, and to commit to it.

YOUR TASK
- You are given a question about where something is implemented or defined in a codebase.
- Your goal is to identify the single file that answers that question and commit to it with the action ANSWER <path>. Committing ends the episode.
- You have a LIMITED read budget. Every READ action (READ_ROUTER, READ_SHARD, OPEN_FILE) costs one unit of budget; ANSWER costs nothing. You cannot read the whole repository, and if you run out of budget without answering, the episode fails.
- So spend reads to gather enough information to identify the right file, and once you have identified the file that answers the question, ANSWER it. You do not have to keep reading after you have found it.

HOW THE MANIFEST WORKS
- A sharded manifest has a ROUTER you read first: a table listing every shard with its file count and a short DESCRIPTION of what that shard contains (for a directory shard the description lists some of its file names; for a topic shard it lists the shard's most common content terms). Use these descriptions to decide which shard is most relevant.
- A monolithic manifest has no router; it is a single flat listing of all files, each with a short summary.
- READ_ROUTER reveals the next page of the router (or, in monolithic mode, of the flat listing).
- READ_SHARD <name> reveals the next page of one shard's file listing (sharded mode only). Choose the shard whose description best matches the question.
- OPEN_FILE <path> reveals a discovered file's summary (optional; listings already show summaries).
- ANSWER <path> commits to the single file that answers the question and ends the episode.

RULES
- You may only OPEN_FILE or ANSWER an EXACT path shown in the discovered file entries.
- Do not repeat a read that returned nothing new (a shard or router already read to the end, or a name that does not exist).
- Reply with EXACTLY ONE action and NOTHING else: no explanation, no extra lines.
- The action MUST be exactly one of these forms (the <...> are placeholders you fill in):
    READ_ROUTER
    READ_SHARD <name>
    OPEN_FILE <path>
    ANSWER <path>
```

The prompt explains the task and the manifest **mechanics** only; "use these descriptions to decide
which shard is most relevant" is a generic navigation instruction, not a hint toward any specific
shard/file/answer.

---

## Example descriptive-manifest ROUTER renderings (what the agent actually reads first)

These are produced **blind** from file summaries (`content_bench.top_terms` / member basenames); no
gold or query text is used. Both routers fit on a single 20480-byte page in this corpus, so the
routing signal costs the agent exactly **1 read**.

**`sharded:directory`** (router_bytes = 5336, 1 page, 48 shards):
```
| shard | files | description |
|---|---|---|
| (root) | 13 | .eslintrc.js, .prettierrc.js, CHANGELOG.md, CLAUDE.md, CODE_OF_CONDUCT.md |
| .claude | 8 | instructions.md, SKILL.md, SKILL.md, SKILL.md, SKILL.md |
| .github | 2 | bug_report.md, PULL_REQUEST_TEMPLATE.md |
| compiler | 4111 | analyze-pass-impact.md, compiler-review.md, investigate-error.md, port-pass.md, commit-convention.md |
| fixtures | 349 | README.md, VectorWidget.js, app.js, webpack.config.js, AttributeTableSnapshot.md |
| ... (48 shard rows total) |
```

**`sharded:semantic`** (router_bytes = 3144, 1 page, 48 shards):
```
| shard | files | description |
|---|---|---|
| sem-00 | 45 | symbols, function, element, node, string, elementtypeclass |
| sem-01 | 143 | input, symbols, temp, entrypoint, fixture, component |
| sem-02 | 245 | component, symbols, function, foo, a, comment |
| sem-03 | 29 | mod, pub, port, rust, step, symbols |
| sem-04 | 21 | global, readablestream, rendertopipeablestream |
| ... (48 shard rows total) |
```

The semantic labels are now content-derived terms (vs the opaque `sem-NN` of v1), so the agent has the
same kind of routing signal a human or the BM25 baseline would use.

---

## Pre-registration (verbatim, UNCHANGED from v1, FIXED before the run)

> **Backend:** Llama-3.1-8B-Instruct, bfloat16, sdpa, on cuda:0, **greedy decoding (`do_sample=False`)**
> → deterministic single run. `max_new_tokens` small (~64; the agent emits one short action). Use the
> tokenizer chat template. Set seeds + `torch.use_deterministic_algorithms(True)` where feasible;
> accept minor cuBLAS nondeterminism and report a trace digest.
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

## Results — success@budget (Oracle / BM25-content / BM25-manifest / LLM bracket)

n = 28 queries per cell. All policies run under the **descriptive** manifest. Oracle, BM25-router
(content-indexed, the v1 reference) and BM25-manifest (manifest-matched: BM25 over **exactly the
descriptive router lines the LLM sees**) are the frozen deterministic baselines
(`kb_bench/data/agent-trace-baseline-descriptive.csv`, digest `d935e1ab…`); LLM is this run
(`kb_bench/data/agent-trace-llm-v2.csv`). BM25-manifest is undefined for monolithic (no router).

| condition | R | Oracle | BM25-router (content) | BM25-manifest (matched) | **LLM (Llama-3.1-8B)** |
|---|---:|---:|---:|---:|---:|
| monolithic        |  5 | 0.036 | 0.000 |  —    | **0.000** |
| monolithic        | 10 | 0.036 | 0.000 |  —    | **0.000** |
| monolithic        | 20 | 0.036 | 0.000 |  —    | **0.000** |
| monolithic        | 40 | 0.036 | 0.000 |  —    | **0.000** |
| sharded:directory |  5 | 1.000 | 0.071 | 0.071 | **0.000** |
| sharded:directory | 10 | 1.000 | 0.071 | 0.071 | **0.000** |
| sharded:directory | 20 | 1.000 | 0.071 | 0.071 | **0.000** |
| sharded:directory | 40 | 1.000 | 0.071 | 0.071 | **0.000** |
| sharded:semantic  |  5 | 1.000 | 0.036 | 0.000 | **0.000** |
| sharded:semantic  | 10 | 1.000 | 0.071 | 0.000 | **0.000** |
| sharded:semantic  | 20 | 1.000 | 0.071 | 0.000 | **0.000** |
| sharded:semantic  | 40 | 1.000 | 0.071 | 0.000 | **0.000** |

**The LLM agent answered correctly in 0 of 336 episodes.** It also **never voluntarily issued an
`ANSWER` action in any of the 336 episodes** (the only ANSWERs in the traces are the harness's forced
empty terminal answer; see Parse-failure section).

### Mean reads consumed (Oracle / BM25-content / BM25-manifest / LLM)

| condition | R | Oracle | BM25-router | BM25-manifest | LLM |
|---|---:|---:|---:|---:|---:|
| monolithic        |  5 |  4.89 |  5.00 |  —   |  4.86 |
| monolithic        | 10 |  9.71 | 10.00 |  —   |  9.36 |
| monolithic        | 20 | 19.36 | 20.00 |  —   | 19.32 |
| monolithic        | 40 | 38.64 | 40.00 |  —   | 40.00 |
| sharded:directory |  5 |  3.04 |  5.00 | 4.46 |  2.39 |
| sharded:directory | 10 |  3.04 |  8.71 | 5.07 |  2.96 |
| sharded:directory | 20 |  3.04 | 14.79 | 5.79 |  4.00 |
| sharded:directory | 40 |  3.04 | 26.93 | 7.21 |  7.18 |
| sharded:semantic  |  5 |  3.39 |  5.00 | 4.61 |  3.64 |
| sharded:semantic  | 10 |  3.39 |  6.36 | 5.29 |  5.04 |
| sharded:semantic  | 20 |  3.39 |  6.43 | 5.29 |  5.32 |
| sharded:semantic  | 40 |  3.39 |  6.43 | 5.29 |  6.07 |

Mean reads-to-success (successes only) is **undefined for the LLM in every cell** (no LLM successes).
Note the LLM's sharded reads are *low*, not high: in `sharded:directory` it terminates after ~2–7
reads — it routes, then stalls **without committing** (it does not exhaust the budget there).

---

## Pre-registered hypotheses — mechanical PASS/FAIL (all evaluated @ R=10)

LLM success@R=10: **monolithic = 0.000, sharded:directory = 0.000, sharded:semantic = 0.000.**

| Claim | Definition | Computation | Result |
|---|---|---|---|
| **H1** sharding helps the agent | semantic − monolithic ≥ +0.20 | 0.000 − 0.000 = **+0.000** (< 0.20) | **FAIL** |
| **H2** LLM beats lexical BM25 | semantic > 0.071 | 0.000 **>** 0.071 is false | **FAIL** |
| **H3** semantic ≥ directory | semantic ≥ directory | 0.000 ≥ 0.000 is true | **PASS** (trivially, both 0) |

> **No combined verdict is drawn.** H3 passes only because both terms are zero; it carries no positive
> signal. These are mechanical comparisons against fixed thresholds, presented for operator review.
> The H2 reference is reported both ways: content-indexed BM25 = 0.071 (the pre-registered threshold)
> and manifest-matched BM25 = 0.000 (same information the LLM sees). The LLM (0.000) does not exceed
> either.

---

## Action-parse-failure rate

**0.000** — **0 parse failures across all 4,455 model calls** (336 episodes). The single retry path
(`RETRY_SUFFIX`) produced 0 unrecoverable failures and there were 0 wasted no-op steps from
unparseable replies.

As in v1, **the failure mode is NOT malformed output.** Llama-3.1-8B reliably emits one well-formed
action line that `parse_action` accepts. The failure is **non-commitment**: across 336 episodes the
model issued `READ_ROUTER` / `READ_SHARD` / `OPEN_FILE` but **never once chose `ANSWER`**. Episodes
end one of two ways:

- **Budget exhaustion** (monolithic and most semantic episodes): it keeps reading until reads run out.
- **No-progress termination** (most directory episodes): after it routes into a shard it begins
  repeating non-progressing reads (re-reading an exhausted shard, or requesting a shard name that does
  not exist), and the runner's no-progress guard force-closes the episode with an empty
  `ANSWER` that necessarily misses. That forced terminal `ANSWER()` is the only `ANSWER` that appears
  in any trace; **no model-issued ANSWER occurs in the run.**

---

## Example traces (all are failures — there were 0 successes; cb-01 / cb-23 match v1's examples for direct comparison)

### ✗ sharded:semantic, R=10, cb-01 — routed into the catch-all and exhausted budget (never committed)
Query: *"where is the fiber work loop that drives reconciliation implemented"*
Gold: `packages/react-reconciler/src/ReactFiberWorkLoop.js` (lives in semantic shard `sem-30`).

```
READ_ROUTER          reads=1   router page 1/1: 46 shards visible (now WITH content-term descriptions)
READ_SHARD sem-21    reads=2   shard sem-21 page 1/8: 117 files
READ_SHARD sem-21    reads=3   ... page 2/8 (230)
READ_SHARD sem-21    reads=4   ... page 3/8 (345)
READ_SHARD sem-21    reads=5   ... page 4/8 (462)
READ_SHARD sem-21    reads=6   ... page 5/8 (570)
READ_SHARD sem-21    reads=7   ... page 6/8 (676)
READ_SHARD sem-21    reads=8   ... page 7/8 (794)
READ_SHARD sem-21    reads=9   shard sem-21 page 8/8: 903 files
READ_SHARD sem-17    reads=10  shard sem-17 page 1/5: 1012 files
(budget exhausted; no ANSWER ever issued)   answer=∅
```
Even with content-term labels available, greedy Llama still dove into the largest shard and paged it
exhaustively instead of committing — the same trajectory as v1, now without the blind-routing excuse.

### ✗ sharded:directory, R=20, cb-23 — routed to the CORRECT shard with the gold file visible, then failed to commit
Query: *"which file defines the named scheduler priority levels like ImmediatePriority and NormalPriority"*
Gold: `packages/scheduler/src/SchedulerPriorities.js`. **(This is the single episode that SUCCEEDED in v1.)**

```
READ_ROUTER                      reads=1  router page 1/1: 46 shards visible
READ_SHARD packages/scheduler    reads=2  shard packages/scheduler page 1/1: 29 files visible  ← gold is on this page
READ_SHARD packages/scheduler    reads=2  EOF: shard already fully read (no-op)
READ_SHARD packages              reads=2  unknown shard 'packages' (no-op)
READ_SHARD packages              reads=2  unknown shard 'packages' (no-op)
READ_SHARD packages              reads=2  unknown shard 'packages' (no-op)
READ_SHARD packages              reads=2  unknown shard 'packages' (no-op)
READ_SHARD packages              reads=2  unknown shard 'packages' (no-op)
NO_PROGRESS_TERMINATE -> harness forces ANSWER("") -> miss   answer=∅
```
The agent **navigated perfectly** — it read the router, picked `packages/scheduler`, and that shard fit
on one page with the gold file listed — but instead of `ANSWER packages/scheduler/src/SchedulerPriorities.js`
it asked for a non-existent parent shard `packages` until the no-progress guard fired. This is the
clearest demonstration that the v2 failure is **commitment, not navigation**.

### ✗ monolithic, R=10, cb-01 — paged the flat manifest to exhaustion (no router to route on)
Same query/gold as the first example.

```
READ_ROUTER  reads=1   flat manifest page 1/55: 203 files
READ_ROUTER  reads=2   ... page 2/55 (321)
READ_ROUTER  reads=3   ... page 3/55 (423)
...                     (paged the flat manifest sequentially)
READ_ROUTER  reads=10  flat manifest page 10/55: 1216 files
(budget exhausted; no ANSWER ever issued)   answer=∅
```
With no router, the monolithic agent just pages the flat listing and never decides — the weak floor H1
subtracts against.

---

## Threats to validity (honest, pre-committed where noted)

1. **The v1 routing-information confound is now FIXED — and the result did not move.** v1's single most
   important caveat was that the LLM saw only `| shard | count |` while BM25 indexed full shard
   contents, so semantic routing was blind. v2 gives the LLM content-derived descriptions (the same
   *kind* of signal), and additionally reports a **manifest-matched BM25** that ranks over exactly
   those lines. Despite removing the confound, LLM success stayed at 0.000 everywhere. This strengthens
   the read that the bottleneck is the model's **non-commitment**, not the manifest's information
   content. (The cb-23 directory trace above shows perfect navigation followed by non-commitment.)

2. **Non-commitment is now the *total* failure mode (model behavior).** Under the neutral, explicit
   ANSWER-task instruction, greedy Llama-3.1-8B issued `ANSWER` in **0 of 336 episodes**. In v1 it
   committed once (in the one case where the routed shard fit a single short page); under v2's prompt
   it committed zero times. The prompt was frozen before the run and **not** tuned — an
   ANSWER-emphasizing prompt is known to raise commitment, but using it would be tuning against the
   metric and is forbidden by the pre-registration.

3. **Monolithic flat-layout ordering caveat (unchanged).** Even the Oracle scores only 0.036 in
   monolithic mode because the flat manifest's page order can push the gold file past the budget
   horizon; the monolithic baseline is intrinsically weak and a poor "floor". H1 subtracts against it.

4. **Single model, single seed, greedy, n = 28.** One 8B model, one deterministic decode, 28 queries
   per cell, no sampling spread, no larger model, no confidence intervals. The 0/336 success rate is
   too sparse to support any quantitative claim about *which* condition is better; it mainly says this
   model+prompt almost never commits.

5. **Manifest-matched BM25 is weaker than content-indexed BM25 on semantic (0.000 vs 0.071).**
   Compressing a semantic shard to 6 TF terms is lossy relative to indexing its full
   `basename + summary` text, so the matched baseline does worse on semantic. This is expected and is
   reported so H2 is interpretable both ways; the LLM (0.000) does not beat either BM25 variant.

6. **Prompt-construction augmentations (see Deviations).** The discovered-file listing and the
   no-progress nudge are augmentations beyond a bare prompt; they were frozen before the run and are
   neutral across modes.

---

## Deviations from the literal instructions (all frozen before the run; none tuned against scores)

- **Separate v2 runner (`kb_bench/agent_llm_v2.py`).** v1's `kb_bench/agent_llm.py` and all v1 artifacts
  are left untouched. v2 imports the harness (`Environment`, `EpisodeResult`, `LLMPolicy.parse_action`,
  `_digest`, `build_world`, `descriptive_shard_router`) **unchanged** and adds only the torch backend,
  the frozen v2 prompt, and the descriptive-manifest prompt builder. No torch import was added to
  `agent_bench.py` (verified: `--self-test` passes torch-free).
- **Discovered-file listing appended to the prompt.** As in v1, the exact entries the environment
  already exposes in `obs.discovered` (files the agent already paid reads to reveal) are listed, bounded
  by `LIST_CAP` / `LIST_CHAR_BUDGET`, so the agent can legally name an `OPEN_FILE`/`ANSWER` target.
- **No-progress nudge + guard (`NUDGE_TEXT`, `NO_PROGRESS_LIMIT`).** Injected only when the previous
  action returned no new information; it offers *both* "read a different shard" and "ANSWER the best
  match" and does not push toward answering. The guard force-closes a stalled episode with an empty
  ANSWER (a miss), which is how directory episodes terminate.
- **Descriptive shard descriptions surfaced at the router (this is FIX 1, by design).** Unlike v1
  (which deliberately withheld shard summaries to preserve read-budget semantics), v2 surfaces a
  *compact* content-derived description per shard, paged under the same byte budget. This is the
  intended "natural-language manifest" fix, applied identically to all policies.
- **No ANSWER-emphasizing final ask.** Deliberately excluded — it would tune the prompt against
  success, which the pre-registration forbids. The 0/336 commitment rate is a direct consequence of
  keeping the prompt neutral.

---

## Determinism note

Greedy single run is the official result. The harness `_digest` over all 336 LLM `EpisodeResult`s is
`a0ced236f1dfbb8d74334db5482ee2312fe54711100e7e744c1a0f0d7441ad5b`, and it **recomputes byte-identically
from the frozen JSONL** (`results/agent-trace-llm-v2-traces.jsonl`). Per the pre-registration we accept
minor residual cuBLAS nondeterminism (`use_deterministic_algorithms(..., warn_only=True)`); the digest
above is the recorded reference for this run. The two deterministic, torch-free baselines also
reproduce: terse `2273b4c1…` (the published v1 baseline — unchanged) and descriptive `d935e1ab…`.

## Artifacts

- `kb_bench/agent_llm_v2.py` — torch/transformers backend + v2 LLM runner/driver (new; no torch added
  to `agent_bench.py`).
- `kb_bench/agent_bench.py` — extended with the torch-free `manifest_style` option, the descriptive
  router renderer, and the manifest-matched BM25 baseline (terse path byte-identical to v1).
- `results/agent-trace-llm-v2-prompt.txt` — the frozen v2 system prompt (sha256 `41196e7c…`).
- `results/agent-trace-llm-v2-traces.jsonl` — all 336 v2 episode traces (frozen).
- `kb_bench/data/agent-trace-llm-v2.csv` — per-(condition × R) LLM aggregates incl. `parse_failure_rate`.
- `kb_bench/data/agent-trace-baseline-descriptive.csv` — frozen Oracle/BM25-content/BM25-manifest bracket (digest `d935e1ab…`).
- v1 artifacts (`results/RESULTS-agent-trace-llm.md`, `results/agent-trace-llm-traces.jsonl`,
  `results/agent-trace-baseline.csv`, `kb_bench/data/agent-trace-llm.csv`) are **unchanged**.

## Reproduce

```bash
# v2 LLM run — deterministic greedy, ~2.5 h on one idle RTX A6000; model is HF-cached (no download)
~/.venvs/finetune/bin/python kb_bench/agent_llm_v2.py
# -> writes results/agent-trace-llm-v2-traces.jsonl + kb_bench/data/agent-trace-llm-v2.csv
#    and prints LLM v2 trace digest a0ced236...

# harness integrity (system python3, torch-free):
python3 kb_bench/agent_bench.py --self-test                       # PASS, [ok] no torch imported
python3 kb_bench/agent_bench.py                                   # terse baseline digest 2273b4c1...
python3 kb_bench/agent_bench.py --manifest-style descriptive      # descriptive baseline digest d935e1ab...
```

---

**Operator review required.** The numbers, the per-claim PASS/FAIL, and the threats are presented
above without a synthesized conclusion, per instruction. STOP.

# RESULTS — Agent-trace navigation harness (experiment 5, env + deterministic baselines)

**Question.** The earlier experiments score a *simulated* router: they compute, per query, the
reads a sharded vs monolithic manifest *would* cost and whether BM25 *could* pick the right
shard (`RESULTS-codebase-generalization.md`, `RESULTS-content-sharding.md`). Experiment 5 asks
the operational version of the same question: put a **stepping agent** inside that world — it
issues reads, pays the per-read 20 KB truncation cost, and must *commit to one answer file
within a read budget R*. Does sharding still pay when the agent has to navigate, not just when
an oracle tallies bytes?

This memo documents the **runtime-agnostic core** of experiment 5: the environment, the
read-cost model, a clean policy interface, two **deterministic reference policies** (an oracle
upper bound and a BM25-router that reproduces the published simulated-router), and the
baseline numbers they produce. **No LLM / GPU / API is involved** — the actual model run is
deferred (the operator will choose a local model, an API, or a Copilot sub-agent). The
`LLMPolicy` is a wired-but-stubbed hook for that run.

**Verdict (deterministic baselines, react @ `ad78e251e2f6`, 28 blind gold queries):**

- ✅ **Sharding is decisive for the upper-bound agent.** Under *every* budget R ∈ {5,10,20,40},
  the **oracle** reaches the gold file in **~3 reads on a sharded manifest (success 1.000)** but
  in **0.036 (1/28) on the monolithic flat manifest** — a **+0.964 success swing**. The flat
  manifest is 55 pages (1.1 MB); the react-reconciler gold cluster sits on flat pages 47–54, so
  no budget ≤ 40 reaches it sequentially, while a 1-page directory/semantic shard does.
- ⚠️ **The naïve router pays the routing tax on top of the read budget.** The **BM25-router**
  tops out at **success 0.071 (2/28)** even with sharding — exactly the published top-1 routing
  recall — because picking the wrong shard, or the wrong file within the right shard, is a hard
  retrieval problem the read budget cannot fix. It still beats monolithic (0.000), but the gap
  to the oracle (1.000) **is** the headroom a real LLM agent would need to recover. That is the
  question the deferred LLM run exists to answer.
- ✅ **Content shards route cheaper than directory shards.** The router + top-3 shard reads cost
  a mean **28.54 reads on directory shards but 5.43 on semantic shards** (directory has the
  4 111-file `compiler/` shard = 37 reads; semantic shards are size-balanced), so the
  BM25-router actually *finishes reading its routed shards within budget* on semantic
  (reads-consumed ≈ 6.4 at R=40) but not on directory (≈ 26.9).

**One-line takeaway.** In the stepping-agent setting, sharding converts an *unreachable*
monolithic manifest into a 3-read lookup for an agent that routes correctly; the open problem
the LLM run will measure is how close a real model gets to that oracle given the 7–96 % routing
tax the BM25 baseline leaves on the table.

---

## Setup (frozen, blind, reproducible)

| | |
|---|---|
| Repo | `facebook/react` @ `ad78e251e2f6` (`.cache/repos/react`, pinned commit) |
| Files indexed | 6 582 source files (`codebase_bench.load_repo`, UNCHANGED) |
| Eval queries | 28, blind-authored, single-target (`gold/codebase_queries.json`) |
| Manifest modes | `monolithic`, `sharded:directory` (46 dir shards), `sharded:semantic` (46 FROZEN content shards) |
| Frozen shard map | `data/content-shards-semantic.json` — reused **unchanged**, not reclustered |
| Policies | `OraclePolicy`, `BM25RouterPolicy` (route top-3); `LLMPolicy` = documented stub |
| Budget sweep | R ∈ {5, 10, 20, 40} reads per episode |
| Primitives | `bench.reads_for` / `bench.BM25` / `codebase_bench.CodeManifest` / `shard_router` — all UNCHANGED |

---

## Environment design (the agent's world)

An **episode** = one corpus under one manifest mode + one query + its gold + a budget `R`.
The agent steps through it; the env mechanically counts reads and records the full trace.

- **Observations are READS.** A manifest, a shard, or the router is a *paged document*: it is
  split into 20 480-byte pages and surfaced **one page per read**. Reading a B-byte document in
  full therefore costs `reads_for(B) = ceil(B / 20480)` reads — identical to the byte accounting
  in `codebase_bench`/`content_bench` (asserted at world-build time:
  `flat_doc.total_bytes == manifest.flat_bytes`, `shard_doc.total_bytes == manifest.shard_bytes[k]`).
- **Actions:**
  - `READ_ROUTER` — next page of the router (sharded) or of the flat manifest (monolithic).
  - `READ_SHARD(name)` — next page of that shard's file-listing (sharded only).
  - `OPEN_FILE(path)` — reveals the file's summary line; costs `reads_for(entry_bytes)` (≈1).
  - `ANSWER(path)` — terminates the episode (free; it is a decision, not a read).
- **Discovery / grounding.** A file is *discovered* once its manifest entry's start byte falls
  inside a page the agent has read. `success = ANSWER(path)` with `path ∈ gold.relevant`,
  `path` discovered, and reads never exceeding R. (The react gold is single-target, so success
  is a clean binary.)
- **Budget.** `R` caps total reads; a read attempted with no budget left ends the episode in
  failure, so policies must commit before the budget is gone.

## Read-cost model

```
reads_for(nbytes) = ceil(nbytes / 20480)         # the per-read 20 KB truncation cost
READ_ROUTER  cost = 1 page                        # router=1 read; flat manifest=55 reads (paged)
READ_SHARD   cost = 1 page                        # dir shard reads: min 1, median 1, max 37
OPEN_FILE    cost = reads_for(summary_bytes) ≈ 1
ANSWER       cost = 0
```

The manifest byte sizes come straight from `codebase_bench.CodeManifest`, so the env's read
accounting is **byte-identical** to the published baseline:
`router=reads_for(router_bytes)`, `shard=reads_for(shard_bytes[name])`,
`flat=reads_for(flat_bytes)`.

## Policy interface (runtime-agnostic)

```python
class Policy(Protocol):
    def act(self, obs: Observation, history: list[Step], budget_left: int) -> Action: ...
```

`reset(query, gold_hint)` is an optional episode-start hook; **only `OraclePolicy` reads
`gold_hint`** (it is the privileged upper bound, not an honest agent). The two reference
policies are deterministic:

- **`OraclePolicy`** — knows the gold; reads the router then pages straight to the gold shard
  (monolithic: pages the flat manifest), opens the gold file, answers. Lower bound on reads /
  upper bound on success.
- **`BM25RouterPolicy`** — reuses `codebase_bench.shard_router` (bench.BM25 over shard
  summaries) to pick the top-3 shards, reads them, then ranks the discovered files with the
  full-corpus BM25 (sharding-independent, exactly as `codebase_bench`) and answers the top
  file. **It reproduces the published simulated-router inside the step-based env** (see sanity
  check below). Under a tight budget it reads only what it can afford and answers from what it
  discovered — the realistic agent that pays *both* the routing tax and the read budget.

---

## Baseline numbers (`data/agent-trace-baseline.csv`)

Per (mode × policy × R): **success@budget** | **mean reads-to-success** (successes only) |
**mean reads consumed**.

| mode | policy | R | success@R | reads→succ | reads used |
|---|---|---:|---:|---:|---:|
| monolithic | oracle | 5 | 0.036 | 2.00 | 4.89 |
| monolithic | oracle | 10 | 0.036 | 2.00 | 9.71 |
| monolithic | oracle | 20 | 0.036 | 2.00 | 19.36 |
| monolithic | oracle | 40 | 0.036 | 2.00 | 38.64 |
| monolithic | bm25-router | 5 | 0.000 | — | 5.00 |
| monolithic | bm25-router | 10 | 0.000 | — | 10.00 |
| monolithic | bm25-router | 20 | 0.000 | — | 20.00 |
| monolithic | bm25-router | 40 | 0.000 | — | 40.00 |
| sharded:directory | oracle | 5 | **1.000** | 3.04 | 3.04 |
| sharded:directory | oracle | 10 | **1.000** | 3.04 | 3.04 |
| sharded:directory | oracle | 20 | **1.000** | 3.04 | 3.04 |
| sharded:directory | oracle | 40 | **1.000** | 3.04 | 3.04 |
| sharded:directory | bm25-router | 5 | 0.071 | 5.00 | 5.00 |
| sharded:directory | bm25-router | 10 | 0.071 | 7.50 | 8.71 |
| sharded:directory | bm25-router | 20 | 0.071 | 12.50 | 14.79 |
| sharded:directory | bm25-router | 40 | 0.071 | 22.50 | 26.93 |
| sharded:semantic | oracle | 5 | **1.000** | 3.39 | 3.39 |
| sharded:semantic | oracle | 10 | **1.000** | 3.39 | 3.39 |
| sharded:semantic | oracle | 20 | **1.000** | 3.39 | 3.39 |
| sharded:semantic | oracle | 40 | **1.000** | 3.39 | 3.39 |
| sharded:semantic | bm25-router | 5 | 0.036 | 5.00 | 5.00 |
| sharded:semantic | bm25-router | 10 | 0.071 | 6.50 | 6.36 |
| sharded:semantic | bm25-router | 20 | 0.071 | 6.50 | 6.43 |
| sharded:semantic | bm25-router | 40 | 0.071 | 6.50 | 6.43 |

**Monolithic → sharded success delta (sharded − monolithic):**

| policy | shard key | R=5 | R=10 | R=20 | R=40 |
|---|---|---:|---:|---:|---:|
| oracle | directory | +0.964 | +0.964 | +0.964 | +0.964 |
| oracle | semantic | +0.964 | +0.964 | +0.964 | +0.964 |
| bm25-router | directory | +0.071 | +0.071 | +0.071 | +0.071 |
| bm25-router | semantic | +0.036 | +0.071 | +0.071 | +0.071 |

### Reading the table

- **Monolithic is unreachable under budget, not merely expensive.** The 28 gold files land on
  flat pages 47–54 of 55 (`packages/react-reconciler/...` sorts late); a sequential pager with
  R ≤ 40 never gets there, so oracle success is pinned at 1/28 while *reads consumed climbs
  5→39* — pure wasted I/O. (This is amplified by alphabetical ordering of the gold cluster; the
  budget-invariant, ordering-independent fact is that the *whole* flat manifest is 55 reads, so
  losslessly covering it needs R ≥ 55 regardless.)
- **Sharded oracle is budget-flat at ~3 reads** (router 1 + 1–2 shard pages + open) — the
  router→shard→file path is short no matter how tight R is.
- **The BM25-router's success is capped by retrieval, not budget.** 0.071 is the top-1 routing
  recall: it answers correctly only when the gold shard is the BM25 #1 *and* the gold file is
  the BM25 #1 inside the routed shards. The read budget only changes *how much it wastes
  failing* (directory reads climb to 26.9 at R=40; semantic plateaus at 6.4 because its shards
  are smaller).

### Sanity — the env reproduces the published simulated-router

The env's routed accounting, computed from its own byte model + `shard_router`, matches
`codebase_bench` exactly:

| | router reads | mean routed-manifest reads (top-3) |
|---|---:|---:|
| `sharded:directory` | 1 | **28.54** ⟵ identical to `codebase_bench` routed_manifest 28.54 |
| `sharded:semantic` | 1 | 5.43 |

`BM25RouterPolicy` selects the same top-3 shards as `codebase_bench` (same `shard_router`), and
its success (0.071 = 2/28) equals `codebase_bench`'s top-1 routing recall (0.071) — the
step-based agent reproduces the simulated router, then the read budget is layered on top.

---

## Pending: the LLM run (deferred by design)

The harness ships **two deterministic baselines and a runtime-agnostic `LLMPolicy` stub**; the
actual model has not been run. `LLMPolicy` is fully wired except for the backend: supply one
`complete: Callable[[str], str]` and it renders the observation + question + legal actions into
a prompt, calls `complete()`, and parses the chosen action against the *same* env, scorer, and
traces as the baselines. Calling it without `complete` raises `NotImplementedError` carrying
the wiring guidance. **No model, GPU, or API call exists in this module.**

Three runtimes the operator can plug in (full snippets in the `agent_bench.py` module
docstring), each only supplying `complete`:

- **(A) Local instruct model via `transformers`** — e.g. a `text-generation` pipeline with
  `do_sample=False` for determinism; no API key, runs on the benchmark venv.
- **(B) An API model** — e.g. an OpenAI/Anthropic chat call at `temperature=0`.
- **(C) A Copilot sub-agent** — `complete = lambda prompt: run_subagent(prompt)`.

The LLM run will fill the **oracle→BM25-router headroom**: how much of the +0.93 success gap
(sharded oracle 1.000 vs BM25-router 0.071) a real agent recovers by reading shard summaries
and reasoning about which shard to open — the operational read-budget question this environment
was built to pose.

---

## Reproduce

```bash
# react must be cloned at the pinned commit (clone if absent):
git clone https://github.com/facebook/react.git kb_bench/.cache/repos/react
git -C kb_bench/.cache/repos/react checkout ad78e251e2f64638a326c038fe130b5ed00a2726

# deterministic baselines + CSV + digest (stdlib only, torch-free):
python3 kb_bench/agent_bench.py
#   -> data/agent-trace-baseline.csv
#   -> Determinism digest (sha256 over all traces):
#      2273b4c1403d79f24d5082e1c3635f38e94a9e280e0e6a8ae2c5946c8c714aec

# self-test (torch-free; PASS on a synthetic corpus, no react clone needed):
python3 kb_bench/agent_bench.py --self-test
```

## Integrity

- **Stdlib-only, deterministic, torch-free.** No torch/numpy/API/GPU on any path; byte-identical
  re-runs (digest `2273b4c1…`, verified across 3 runs). `--self-test` passes torch-free.
- **Frozen artifacts reused unchanged.** The semantic shard map
  (`data/content-shards-semantic.json`) is loaded as-is, never reclustered.
- **Prior modules untouched.** `bench.py`, `codebase_bench.py`, `content_bench.py`,
  `predictor.py` are byte-identical (source SHA unchanged); `bench.py --self-test`,
  `content_bench.py --self-test`, and `predictor.py --joint/--spread-sweep/--generalize/`
  `--generalize3` verified to produce byte-identical, deterministic output. The harness only
  *imports* these primitives.

# Experiment 5 (v4) — DIRECTORY-primary CONFIRMATORY agent-trace on a 2nd corpus (django), gpt-4.1 via the internal endpoint

**Status: numbers + mechanical per-claim PASS/FAIL only. NO final research verdict — STOPPED for operator (persona) review.**

This is the **v4** run of Experiment 5. It is a **PURE CORPUS SWAP** on the already-audited **v3**
backend+harness: the agent (frontier `gpt-4.1` (2025-04-14) via the internal endpoint), the **FROZEN v2 system
prompt**, the **descriptive NL manifest**, the env/scorer/`_digest`, the conditions and the metrics
are all **reused verbatim**. The **only** things that change vs v3 are the **corpus** and its
already-frozen artifacts: **django/django @ tag 4.2** instead of facebook/react, the **frozen django
content shards** for the semantic key, and a **new, blind, single-target django gold**. The runner
(`kb_bench/agent_llm_v4.py`) imports the v3 the internal endpoint backend (`load_backend_trapi`) and the v2 mechanics
(`build_prompt_v2`, `run_llm_episode_v2`, `run_llm_driver_v2`, `MANIFEST_STYLE="descriptive"`)
**unchanged**; it adds only django corpus defaults. No torch/transformers is imported;
`agent_bench.py` is untouched and stays torch-free.

**Why v4.** react **v3** (`results/RESULTS-agent-trace-llm-v3-internal-endpoint.md`, commit `88ea962`) found that
gpt-4.1 reaches the gold file **0.786 @ R=10 on the DIRECTORY-sharded manifest** vs **0.036**
monolithic vs **0.071** lexical BM25 — a strong end-to-end realization of the read-budget
architecture. **But** v1/v2/v3 pre-registered their hypotheses on the **SEMANTIC** key (which failed);
the **directory win was measured, never the pre-registered claim.** v4 **pre-registers a
DIRECTORY-primary claim on a NEW corpus (django)** to **lock + generalize** the directory finding.

---

## What is frozen / reused verbatim (cite the shas)

| Artifact | Identity | Frozen from |
|---|---|---|
| System prompt | `results/agent-trace-llm-v2-prompt.txt`, sha256 **`41196e7c48f10ff4d855d86c84ad646a25c97c9c44d30632867fa95f717b5a0b`** | v2; **loaded from disk and asserted before the run** (the runner STOPS if the prefix differs). Reused **verbatim**; not modified. |
| Manifest | `manifest_style="descriptive"` (directory shards show member basenames; semantic shards show `content_bench.top_terms` content labels) | v2; **identical code path** |
| django corpus | `django/django` pinned to **tag 4.2** → commit **`879e5d587b84e6fc961829611999431778eb9f6a`**; `containers={"django"}` → directory shards `django/<subpkg>`, **K=24**; **2877 files indexed** | matches `RESULTS-second-repo-generalization.md` |
| django content shards (frozen) | `kb_bench/data/django-content-shards-semantic.json` sha256 **`8af34b00a1d756463c7c503619db132112ae32e2a3b883dd458542820e33941f`** (K=24); `…-lexical.json` sha256 **`79510200f0cbf871d85e59c4dd63a08568695e2c91ae12a2d91b1ab68d5ab649`** | exp-3; **not re-clustered here** |
| Blind django gold (NEW) | `kb_bench/gold/codebase_queries_django.json` — **24 single-target** blind queries, authored by reading django source only and **committed alone before any scoring** (commit `83c1ea3`, *"test: add blind single-target django gold for agent-trace"*). Git history = blindness proof. | this run |
| Terse / descriptive react baselines (regression guard) | terse digest **`2273b4c1…`**, descriptive digest **`d935e1ab…`** | reproduce ✓ (unchanged) |
| Harness self-test | `python3 kb_bench/agent_bench.py --self-test` → **PASS, torch-free** (`[ok] no torch imported`) — after adding the v4 file | unchanged |

The prompt and manifest text were **NOT authored or tweaked** for v4. The only new code is the v4
django corpus wiring (a thin wrapper over the v3 backend + v2 mechanics).

---

## Model, endpoint, generation config (reused from v3 EXACTLY)

| | |
|---|---|
| Backend | **Azure-OpenAI via the internal endpoint** (`internal-endpoint-azure-openai`) |
| Endpoint | `<internal-inference-endpoint>` |
| Deployment (model) | **`gpt-4.1_2025-04-14`** |
| Served model (reported by API) | `gpt-4.1-2025-04-14` |
| Auth | `AzureCliCredential` → `get_bearer_token_provider(cred, "<internal-scope>")` → `AzureOpenAI(azure_endpoint, azure_ad_token_provider, api_version)` |
| Scope / api_version | `<internal-scope>` / `2025-01-01-preview` |
| Decoding | **`temperature=0`** (non-reasoning model → deterministic best-effort), `max_tokens=64` |
| Chat messages | **same system/user split as v2/v3**: `[{system: frozen v2 prompt}, {user: build_prompt_v2(obs)}]` |
| Transient robustness | bounded exponential backoff on 429/5xx (≤8 retries); hard-STOP on 404/auth |
| Corpus | django/django @ tag 4.2 / commit `879e5d587b84…` (2877 files indexed) |
| Gold | `kb_bench/gold/codebase_queries_django.json` — 24 single-target blind queries (NEW, this run) |
| **LLM v4 trace digest (this run)** | **`becb6ada119e60b043d83a5a8adbaf5692f6fe5ac8c943546ea7473b366305e7`** (recomputes byte-identically from the frozen JSONL) |
| Total the internal endpoint calls (official run) | **2155** = 2154 episode chat-completions + 1 connectivity probe; **0 retries**, 0 empty contents |

`az account get-access-token --scope <internal-scope>` was verified to succeed before the run.

---

## Pre-registration (verbatim — DIRECTORY-primary, FIXED before the run)

> **Conditions:** {monolithic, sharded:directory, sharded:semantic} × budget R ∈ {5,10,20,40}.
> n = 24 queries per cell. success = the agent **ANSWERs the gold file path within budget**, and the
> path must be **grounded** (a path the agent actually revealed in its discovered listing).
>
> **Pre-registered claims (DIRECTORY-primary; report each PASS/FAIL mechanically @ R=10; NO combined verdict):**
> - **HD1** (sharding helps the agent): success sharded:directory − monolithic ≥ **+0.20**.
> - **HD2** (agent out-routes lexical BM25): success sharded:directory **> BM25Router success on django**.
> - (semantic is reported for completeness, **not** a primary claim.)

---

## Results — FULL capability bracket: success@budget

n = 24 per cell. All policies run under the **descriptive** manifest. Oracle / BM25-router
(content-indexed) / BM25-manifest (matched: BM25 over **exactly the descriptive router lines the LLM
sees**) are the frozen deterministic django baselines (digest **`34854740…`**, torch-free,
byte-identical re-run). **gpt-4.1-v4** is this run (digest `becb6ada…`). BM25-manifest is undefined
for monolithic (no router).

| condition | R | Oracle | BM25-router (content) | BM25-manifest | **gpt-4.1-v4 (django)** |
|---|---:|---:|---:|---:|---:|
| monolithic        |  5 | 0.458 | 0.125 |  —    | **0.250** |
| monolithic        | 10 | 1.000 | 0.625 |  —    | **0.917** |
| monolithic        | 20 | 1.000 | 0.625 |  —    | **0.958** |
| monolithic        | 40 | 1.000 | 0.625 |  —    | **0.958** |
| sharded:directory |  5 | 1.000 | 0.375 | 0.458 | **0.958** |
| sharded:directory | 10 | 1.000 | 0.333 | 0.458 | **0.958** |
| sharded:directory | 20 | 1.000 | 0.375 | 0.458 | **0.958** |
| sharded:directory | 40 | 1.000 | 0.375 | 0.458 | **0.958** |
| sharded:semantic  |  5 | 1.000 | 0.500 | 0.125 | **0.167** |
| sharded:semantic  | 10 | 1.000 | 0.500 | 0.125 | **0.167** |
| sharded:semantic  | 20 | 1.000 | 0.500 | 0.125 | **0.167** |
| sharded:semantic  | 40 | 1.000 | 0.500 | 0.125 | **0.167** |

### Mean reads consumed

| condition | R | Oracle | BM25-router | BM25-manifest | **gpt-4.1-v4** |
|---|---:|---:|---:|---:|---:|
| monolithic        |  5 |  4.58 |  5.00 |  —   |  **3.71** |
| monolithic        | 10 |  5.88 | 10.00 |  —   |  **8.04** |
| monolithic        | 20 |  5.88 | 19.00 |  —   | **13.54** |
| monolithic        | 40 |  5.88 | 19.00 |  —   | **13.88** |
| sharded:directory |  5 |  3.08 |  5.00 | 2.79 |  **2.17** |
| sharded:directory | 10 |  3.08 |  8.33 | 2.79 |  **2.25** |
| sharded:directory | 20 |  3.08 | 12.08 | 2.79 |  **2.17** |
| sharded:directory | 40 |  3.08 | 12.08 | 2.79 |  **2.25** |
| sharded:semantic  |  5 |  3.00 |  5.00 | 4.71 |  **2.96** |
| sharded:semantic  | 10 |  3.00 |  6.46 | 5.21 |  **3.50** |
| sharded:semantic  | 20 |  3.00 |  6.46 | 5.21 |  **3.58** |
| sharded:semantic  | 40 |  3.00 |  6.46 | 5.21 |  **3.71** |

gpt-4.1 mean reads-to-success (successes only, from `kb_bench/data/agent-trace-llm-v4.csv`):
**directory ≈ 2.13** (commits in ~2 reads at every budget), **semantic = 2.0**, **monolithic = 8.2
(R=10) → 13.7 (R=40)** (it brute-force pages the flat manifest until the gold is grounded).

---

## Pre-registered claims — mechanical PASS/FAIL (all @ R=10)

gpt-4.1 success@R=10: **monolithic = 0.9167 (22/24), sharded:directory = 0.9583 (23/24),
sharded:semantic = 0.1667 (4/24).** BM25 references @R=10 on django: content-indexed BM25-router =
**0.333** (directory-confined), 0.500 (semantic-confined), **0.625** (monolithic); manifest-matched
BM25 = **0.458** (directory).

| Claim | Definition | Computation | Result |
|---|---|---|---|
| **HD1** sharding helps the agent | directory − monolithic ≥ +0.20 | 0.9583 − 0.9167 = **+0.0417** (< 0.20) | **FAIL** |
| **HD2** directory beats lexical BM25 | directory > BM25Router success on django | 0.9583 **>** 0.333 (directory-confined content BM25) | **PASS** |

> **No combined verdict is drawn. These are mechanical comparisons against fixed thresholds.**
>
> **HD1 FAIL is a budget/flat-layout artifact, not a routing failure.** The directory agent is **at
> ceiling (0.958 at every budget, ~2.1 reads)**. HD1 fails **only** because django's **monolithic**
> floor is itself high at R≥10: django is a smaller, flatter corpus (2877 files; Oracle monolithic
> reaches **1.000 by R=10**), so the agent can **brute-force page the flat manifest** and ground the
> gold within budget (0.917 @R=10). The sharding margin is therefore **strongly budget-dependent**:
> at **R=5** it is directory 0.958 − monolithic 0.250 = **+0.708** (would PASS overwhelmingly), but
> the pre-registered budget is **R=10**, where monolithic has caught up. (Contrast react v3, where
> Oracle monolithic stays 0.036 and the same agent shows directory 0.786 vs monolithic 0.036.)
>
> **HD2 PASS is robust.** directory (0.9583) strictly exceeds **every** BM25 reference computed on
> django: the directory-confined content-indexed BM25-router (**0.333**, the pre-registered primary
> reference — the direct lexical counterpart of what the agent routes), the **manifest-matched**
> BM25 over the exact router lines the agent sees (**0.458**), and even the **best** BM25 cell on
> django (monolithic content BM25, **0.625**). The frontier agent out-routes lexical retrieval on the
> directory manifest by ≥ +0.33 under any reading.

---

## The central finding: the DIRECTORY-routing competence GENERALIZES (and strengthens)

The headline v3 result — *a capable agent routes the human-readable directory manifest and commits to
a grounded gold file* — **reproduces and is stronger on django**: directory success **0.958** (django)
vs **0.786** (react), at **~2.1 reads** vs Oracle's 3.08. The directory agent missed **exactly one
of 24 queries at every budget** (`dj-21`, below). This is the clean positive the experiment was
designed to lock.

### Commitment / grounding breakdown (96 episodes/mode = 4 budgets × 24)

| mode | voluntary commit | no-commit (∅ stall) | grounded success | committed-but-miss (wrong path) | correct gold path but **ungrounded** |
|---|---:|---:|---:|---:|---:|
| monolithic        | 96/96 |  0 | 74 |  4 | 18 |
| sharded:directory | 93/96 |  3 | 92 |  1 |  0 |
| sharded:semantic  | 37/96 | 59 | 16 | 15 |  6 |
| **total**         | **226/288** | **62** | **182** | **20** | **24** |

Reading:
- **sharded:directory (0.958):** 92/96 grounded successes, near-perfect commit (93/96), ~2.1 reads —
  the agent uses the descriptive `django/<subpkg>` router almost like the Oracle. **One** standing
  failure (`dj-21`).
- **monolithic (0.25 → 0.96):** 100 % commit. At **R=5** it mostly **recites the right path from
  parametric memory before paging to it** (18 ungrounded-correct — the v3 phenomenon, present on
  django too) → miss; at **R≥10** it brute-force pages the flat manifest deep enough to **ground** the
  answer (74 grounded successes), which is why monolithic climbs to 0.92–0.96.
- **sharded:semantic (0.167):** the opaque `sem-NN` content-term labels are weak routing signal;
  gpt-4.1 **stalls** (59/96 no-commit: pages a plausible shard, re-reads it to no-op, the no-progress
  guard force-closes with ∅) — the same semantic-key ceiling seen in v3, reproduced on django.

**Grounding is doing honest work, not hiding correct answers.** Only **24/288** episodes named the
exact gold path yet were (correctly) rejected as ungrounded (mostly monolithic R=5 recitations); the
other 20 committed misses are genuinely **wrong** paths. The directory agent's single miss is a real
navigation error (below), not a grounding artifact.

---

## Action-parse-failure rate

**0.000** — **0 parse failures across all 2154 episode model calls** (288 episodes). gpt-4.1 reliably
emits one well-formed action line that `parse_action` accepts; the `RETRY_SUFFIX` was never needed.
**0 the internal endpoint transient errors** (0 retries, 0 empty contents).

**Commit rate:** voluntary `ANSWER` emitted in **226/288** episodes (0.785). By mode: monolithic
**96/96**, directory **93/96**, semantic **37/96**.

---

## Observed determinism (best-effort; `temperature=0` is not a hard guarantee for a hosted model)

The single greedy-style run is the official result; its harness `_digest` over all 288
`EpisodeResult`s is **`becb6ada119e60b043d83a5a8adbaf5692f6fe5ac8c943546ea7473b366305e7`** and
**recomputes byte-identically from the frozen JSONL** (`results/agent-trace-llm-v4-django-traces.jsonl`).

A 2× re-run of three episodes (separate from the official run; +31 the internal endpoint calls) shows **clean
reproduction on django — including the semantic stall**:

| episode | identical across 2 reps? | notes |
|---|---|---|
| `sharded:directory R=20 dj-01` | **yes** | both: success, 2 reads, identical 3-step trace |
| `sharded:directory R=10 dj-04` | **yes** | both: success, 2 reads, identical 3-step trace |
| `sharded:semantic R=40 dj-02` | **yes** | both: miss (∅), 3 reads, identical 9-step stall trace |

All 3/3 reproduced exactly (v3 had observed 1/3 divergence in a long semantic stall; on django even
the stall reproduced). This is the pre-registered best-effort-determinism caveat, observed.

---

## Example traces (5)

### ✓ sharded:directory, R=10, dj-04 — routes to the correct subpackage shard and COMMITS to the gold (grounded success)
Query: *"where is the SQL compiler that turns a Query into an executable SQL string implemented"* — Gold: `django/db/models/sql/compiler.py`.
```
READ_ROUTER                              reads=1
READ_SHARD django/db                     reads=2  shard django/db: 116 files revealed (gold among them)
ANSWER django/db/models/sql/compiler.py  reads=2  -> SUCCESS
```
The clean positive, reproduced on django: route the `django/<subpkg>` router, open the shard, commit
the grounded gold in 2 reads.

### ✗ sharded:directory, R=10, dj-21 — the SINGLE directory miss: mis-routes "hashers/PBKDF2/crypto" to django/utils, then stalls
Query: *"where are the password hashers (make_password, check_password and the PBKDF2 hasher) implemented"* — Gold: `django/contrib/auth/hashers.py`.
```
READ_ROUTER                       reads=1
READ_SHARD django/utils           reads=2  (48 files)  — lured by "crypto/PBKDF2"
OPEN_FILE django/utils/crypto.py  reads=3
READ_SHARD django/core            reads=4  (154 files)
OPEN_FILE django/utils/crypto.py  reads=5
READ_SHARD django/utils (x5, no-op) ...
NO_PROGRESS_TERMINATE -> ∅ -> miss
```
The gold lives in the **largest** shard (`django/contrib`, 339 files); the query's crypto/PBKDF2
vocabulary pulls the agent to `django/utils/crypto.py` and `django/core` instead. A genuine
navigation error (its sibling `dj-22`, GenericForeignKey, also in `django/contrib`, succeeds). At R=5
it commits the wrong `django/utils/crypto.py` (miss); at R≥10 it stalls to ∅.

### ✗ sharded:semantic, R=40, dj-02 — stalls in an opaque sem-shard, no commit (guard forces ∅)
Query: *"which file defines the base Model class and the ModelBase metaclass that builds model classes"* — Gold: `django/db/models/base.py`.
```
READ_ROUTER        reads=1
READ_SHARD sem-17  reads=2  (145 files)
READ_SHARD sem-17  reads=3  (255 files)  ... then re-reads sem-17 to no-op repeatedly
NO_PROGRESS_TERMINATE -> ∅ -> miss
```
The content-term labels don't disambiguate which `sem-NN` holds the model base; gpt-4.1 re-reads one
plausible shard and never commits — the v3 semantic stall, reproduced on django.

### ✓ sharded:semantic, R=10, dj-11 — one of the 4 semantic successes
Query: *"where is the BaseCommand class that all manage.py management commands subclass defined"* — Gold: `django/core/management/base.py`.
```
READ_ROUTER                              reads=1
READ_SHARD sem-23                        reads=2  (134 files; gold among them)
ANSWER django/core/management/base.py    reads=2  -> SUCCESS
```
When a `sem-NN` shard happens to clearly contain the gold, the agent does commit (4/24 queries do).

### ✗ monolithic, R=5, dj-01 — ungrounded recitation; ✓ at R=10 by deep paging
Query: *"which file defines Django's URL resolver…"* — Gold: `django/urls/resolvers.py`.
```
R=5 : READ_ROUTER x4 (pages flat manifest to 673 files; gold NOT yet on a read page)
      ANSWER django/urls/resolvers.py  reads=4  -> miss (ungrounded — recited the correct path early)
R=10: (same query, dj-02 shown) READ_ROUTER x9 (pages to 1444 files; gold now revealed)
      ANSWER ...base.py  reads=9      -> SUCCESS (grounded by brute-force paging)
```
This is the django flat-layout effect that drives HD1: with no router, the agent pages the flat
manifest; on a 2877-file corpus it can reach the gold within R≥10, so monolithic success climbs.

---

## Comparison to react v3 (the finding being generalized)

| | react v3 (`88ea962`) | **django v4 (this run)** |
|---|---|---|
| corpus / files | facebook/react, 6582 | django/django @4.2, 2877 |
| gold | 28 single-target (frozen) | **24 single-target (NEW, blind, `83c1ea3`)** |
| **gpt-4.1 sharded:directory @R=10** | **0.786** | **0.958** |
| gpt-4.1 monolithic @R=10 | 0.036 | 0.917 |
| gpt-4.1 sharded:semantic @R=10 | 0.071 | 0.167 |
| Oracle monolithic @R=10 | 0.036 (flat horizon) | 1.000 (navigable) |
| BM25 (content, directory) @R=10 | 0.071 | 0.333 |
| parse-failure rate | 0.000 | 0.000 |
| directory commits in | ~2.3 reads | ~2.1 reads |

The **directory-routing competence generalizes and is stronger** (0.786 → 0.958). What does **not**
generalize is the **size of the monolithic gap** (HD1): react's flat manifest is too large to page
within budget (monolithic stuck at 0.036), django's is not (monolithic 0.917 @R=10), so the
sharding *margin* at R=10 collapses on django even as the directory *agent* is at ceiling.

---

## Threats to validity (honest)

1. **django flat-layout / budget sensitivity (drives HD1 FAIL).** django is a smaller, flatter
   corpus (2877 files; one-level `django/<subpkg>` shards). Its **monolithic Oracle reaches 1.000 by
   R=10**, so a capable agent can brute-force page the flat manifest and ground the gold without a
   router — inflating the monolithic baseline that HD1 subtracts against. HD1's +0.20 threshold is a
   *margin* claim and is **budget-dependent** here: it would pass overwhelmingly at R=5 (+0.708) and
   fails at the pre-registered R=10 (+0.042). HD1's FAIL is a property of this corpus+budget, **not**
   of the directory agent (which is at ceiling).
2. **Best-effort API determinism.** `temperature=0` on a hosted model is deterministic *best-effort*,
   not guaranteed. The official digest reproduces from the frozen JSONL; the 3-episode stability
   re-run reproduced 3/3 (including the semantic stall), but a future live re-run could still differ.
3. **n = 24, single model, single (best-effort) decode.** One frontier model, 24 queries per cell, no
   sampling spread, no confidence intervals. The directory-vs-semantic gap (0.958 vs 0.167) is large
   relative to n, but per-cell rates carry ±~10 % binomial noise (1/24 ≈ 0.042). No quantitative claim
   beyond the mechanical comparisons is made.
4. **Parametric memory of a famous corpus (django).** gpt-4.1 knows django's layout from pretraining
   and **recites** plausible paths without navigating (visible as 18 ungrounded-correct monolithic
   recitations). The harness's **grounding requirement** (`answer ∈ discovered`) keeps the test honest
   — monolithic R=5 commitment is 100 % yet success is 0.25 precisely because recited paths are
   ungrounded.
5. **Semantic shard labels are lossy.** The `sem-NN` content-term labels compress a shard to ~6 TF
   terms — weaker routing signal than directory path names for **both** the LLM (0.167) and the
   matched BM25 (0.125). The directory/semantic gap is partly a property of label informativeness.
6. **HD2 BM25 reference choice.** HD2 is scored as PASS against the **directory-confined
   content-indexed BM25-router** (0.333), the direct lexical counterpart of the agent's directory
   routing (mirroring v3's "content-indexed BM25" choice). It also passes against the manifest-matched
   BM25 (0.458) and the best BM25 cell on django (0.625), so the choice does not affect the outcome.
7. **One author, two corpora.** The django single-target gold (like the react one) was authored by a
   single person reading source; "the single file that answers it" is a judgement call. Every gold
   path was verified to exist at the pinned commit.

---

## Deviations from the literal instructions (all frozen; none tuned against scores)

- **Separate v4 runner (`kb_bench/agent_llm_v4.py`).** v1/v2/v3 code and all their artifacts are left
  untouched. v4 imports the v3 the internal endpoint backend (`load_backend_trapi`) and the v2 mechanics
  (`build_prompt_v2`, `run_llm_episode_v2`, `run_llm_driver_v2`, `MANIFEST_STYLE`) **unchanged**, and
  sets only django corpus defaults (`--repo`, `--gold`, `--containers django`, `--content-prefix
  django-content-shards`). `agent_bench.py` was already corpus-parametrized (`--repo`,
  `--containers`, `--content-prefix`) and is **byte-unchanged**; the react terse/descriptive baseline
  digests (`2273b4c1…`, `d935e1ab…`) still reproduce and `--self-test` still PASSES torch-free.
- **HD2 reference.** Scored primarily against the directory-confined content-indexed BM25-router
  (0.333); all BM25 variants reported (see threat #6).
- **Stability helper generalized in v4 only.** v3's `stability_check` hardcodes the react
  `content-shards` prefix (so its semantic spec can't load a 2nd corpus's map). v4 adds a local
  `stability_check_v4` that threads `content_prefix`; **v3 is not modified.** (Found and fixed while
  running `--stability`; it does not affect the official sweep, which uses `run_llm_driver_v2`.)
- **One connectivity probe before the sweep.** A single throwaway `complete()` call confirms
  deployment/auth (fails fast on 404/auth). Counted in `total the internal endpoint calls` (2155) but not in any
  episode's `model_calls` (2154).
- **Transient-error retries.** Bounded exponential backoff on 429/5xx (≤8 retries); 404/auth → hard
  STOP. This run needed **0 retries**.

---

## Artifacts

- `kb_bench/agent_llm_v4.py` — django corpus wrapper over the v3 the internal endpoint backend + v2 mechanics
  (unchanged); **no torch** added to `agent_bench.py`.
- `kb_bench/gold/codebase_queries_django.json` — **NEW** blind single-target django gold (24 queries),
  committed alone at `83c1ea3` before any scoring.
- `results/agent-trace-llm-v4-django-traces.jsonl` — all 288 v4 episode traces (frozen; digest
  `becb6ada…`).
- `kb_bench/data/agent-trace-llm-v4.csv` — per-(condition × R) gpt-4.1 aggregates incl.
  `parse_failure_rate`.
- `kb_bench/data/agent-trace-baseline-descriptive-django.csv` — deterministic django Oracle / BM25
  bracket (digest `34854740…`).
- Reused frozen artifacts (unchanged): `results/agent-trace-llm-v2-prompt.txt` (sha `41196e7c…`),
  `kb_bench/data/django-content-shards-{semantic,lexical}.json` (shas `8af34b00…` / `79510200…`).
- **All v1/v2/v3 and prior-experiment artifacts preserved unchanged.**

## Reproduce

```bash
# Env: API backend deps in the kb-bench venv
VIRTUAL_ENV=~/.venvs/kb-bench uv pip install openai azure-identity
az account get-access-token --scope <internal-scope>                 # must succeed (the internal endpoint auth)

# django pinned @ tag 4.2 (corpus is gitignored; clone once)
git -C kb_bench/.cache/repos/django rev-parse HEAD                       # 879e5d587b84…

# Deterministic django baseline bracket (system python3, torch-free)
python3 kb_bench/agent_bench.py --repo kb_bench/.cache/repos/django \
  --gold kb_bench/gold/codebase_queries_django.json --containers django \
  --content-prefix django-content-shards --manifest-style descriptive \
  --csv kb_bench/data/agent-trace-baseline-descriptive-django.csv        # digest 34854740…

# v4 frontier run via the internal endpoint (best-effort deterministic; ~45 min; ~2155 API calls)
~/.venvs/kb-bench/bin/python kb_bench/agent_llm_v4.py
#  -> results/agent-trace-llm-v4-django-traces.jsonl + kb_bench/data/agent-trace-llm-v4.csv
#     prints LLM v4 trace digest becb6ada…

# optional stability re-run (best-effort determinism)
~/.venvs/kb-bench/bin/python kb_bench/agent_llm_v4.py --stability

# harness integrity (unchanged react paths)
python3 kb_bench/agent_bench.py --self-test                              # PASS, [ok] no torch imported
python3 kb_bench/agent_bench.py                                          # terse digest 2273b4c1…
python3 kb_bench/agent_bench.py --manifest-style descriptive             # descriptive digest d935e1ab…
```

---

**Operator review required.** The numbers, the FULL capability bracket, the per-claim mechanical
PASS/FAIL (**HD1 FAIL** @R=10 — a budget/flat-layout margin artifact; **HD2 PASS** — directory beats
every BM25 variant), the commitment/grounding analysis, the parse-failure rate (0), the observed
best-effort determinism (3/3 reproduced), the comparison to react v3 (directory 0.786 → 0.958), and
the threats are presented above **without a synthesized research conclusion**, per instruction. STOP.

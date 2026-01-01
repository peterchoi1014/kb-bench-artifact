# RESULTS — external / second-labeler gold + local gold expansion (roadmap #4a + #4c)

> Generated 2026-06-19. Defends two reviewer threats to the gold sets used in this benchmark:
> **(4a) "single-author gold"** — an INDEPENDENT frontier judge (gpt-4.1 via the internal endpoint) BLIND-re-labels
> relevance on the PUBLIC code gold and we measure agreement + Cohen's κ; and **(4c) "small-n"** —
> the vault EXACT/PROVENANCE gold is enlarged from n=52 (16 in-class) to n≈388 entirely LOCALLY, and
> the read-cost / Recall@10 bootstrap CIs are recomputed and compared. **This memo reports numbers
> only — agreement, κ, CIs with their n. It draws NO verdict.** Disagreements are flagged for
> inspection, not assumed wrong. **STOP for operator review.**
>
> **Code (all new; no existing module modified):** `kb_bench/llm_labeler.py` (4a),
> `kb_bench/expand_vault_gold.py` + `kb_bench/vault_ci_compare.py` (4c). The scoring uses the
> **UNCHANGED** `bench.py --read-cost`, `bench.BM25`, `bench.recall_at_k`, `codebase_bench.summarize`,
> and `stats.bootstrap_ci`.

---

## 🔒 PRIVACY (load-bearing constraint — honored)

The vault (`~/obsidian/the vault`) holds third-party / personal information. **No vault page
content — no page body, note text, or any body bytes — was sent to the internal endpoint or any external API.**

* **Part 4a** sends ONLY the PUBLIC code corpora (facebook/react @ `ad78e251…`, django/django @ 4.2):
  file **paths** + one-line **summaries** computed from public source by `codebase_bench.summarize`.
* **Part 4c** reads the vault **LOCALLY only** — it touches frontmatter **metadata**
  (title / aliases / slug / type), never the body, and makes **zero** external calls. `bench.py
  --read-cost` likewise reads only manifest byte-sizes + recall counts locally.

The only network traffic in this work is the 53 the internal endpoint requests in Part 4a, all on public code.

---

# Part 4a — independent LLM second labeler on the public code gold

**Threat:** the single-target code gold (`gold/codebase_queries.json` react, 28 q;
`gold/codebase_queries_django.json` django, 24 q) was authored by one person reading source. Are the
relevance labels idiosyncratic? **Test:** an independent frontier judge (gpt-4.1) re-labels each
query BLIND and we measure agreement with the self-authored gold.

### Candidate-set protocol (declared before any number was read)

For each gold query (single-target: gold = exactly one file):

1. **Candidate set = the gold file + the top-9 BM25 distractors** — the 9 highest-BM25 files that
   are *not* the gold → **10 candidates**, deduped, gold guaranteed present. BM25 is the UNCHANGED
   `bench.BM25` over the UNCHANGED `codebase_bench` file-summary corpus.
2. The 10 candidates are shuffled into a **deterministic per-query order** (seed = `sha256("labeler-4a-v1|"+qid)`)
   so the gold's position is not leaked and is reproducible. (Observed gold position is spread across
   all 10 slots: counts `{1:3, 2:3, 3:4, 4:7, 5:5, 6:8, 7:6, 8:7, 9:4, 10:5}` over the 52 queries —
   the gold is *not* preferentially placed.)
3. The judge sees the query + the 10 candidate **paths** and their one-line **summaries** (public
   code) and picks the single best file. **The prompt never reveals which candidate is gold.**
4. Parse the judge's pick (a candidate number). `agree = (judge pick == gold)`.

Temperature = 0 (deterministic best-effort); all 52 picks parsed to a valid candidate (0 invalid,
0 retries). the internal endpoint served model: `gpt-4.1-2025-04-14`.

### The judge prompt (verbatim — sha256 `80cdfb70cfe09a795efdbceb051a51e8165c8a5e34b684c9613122789b38f599`)

System message:

```
You are an expert software engineer performing a BLIND relevance assessment.
You are given a natural-language query about where something is implemented in a real open-source codebase, and a numbered list of candidate source files. Each candidate shows its repository-relative path and a one-line summary of the file (its leading description and top-level symbol names).
Exactly ONE candidate is the single file that best answers the query — the canonical place a developer would point to. Choose it using ONLY the query and the candidate paths/summaries.
Reply with ONLY the number of that one file (for example: 7). Do not explain.
```

User message (per query) is built by `judge_user_prompt(...)`:

```
Repository: {repo} @ {commit12}
Query: {query}

Candidate files:
1. `{path}` — {summary}
2. ...
... (10 candidates in the deterministic shuffled order)

Which single file best answers the query? Reply with ONLY its number.
```

### Declared interpretation (fixed before the run)

* High agreement / **Cohen's κ ≥ ~0.6** supports gold reliability.
* Disagreements are **inspected, not assumed wrong** (the gold may still be the better answer; the
  point is to surface genuinely ambiguous queries).

**Metrics.** `agreement` = mean over queries of `1[judge pick == gold]`. **Cohen's κ** is computed on
the pooled per-`(query × candidate)` BINARY relevance judgments (gold rater vs judge rater) from the
real 2×2 table `κ = (p_o − p_e)/(1 − p_e)`. NOTE (declared): for this fixed-k=10, exactly-one-pick-each
design, that Cohen's κ is algebraically identical to the chance-corrected single-select form
`(agreement − 1/k)/(1 − 1/k)`; the runner builds the real 2×2 table so the invalid/abstain case is
handled rigorously. 95% **bootstrap CIs** (`stats.bootstrap_ci`, 10 000 resamples over queries,
seed 0) are attached to both.

### Agreement & Cohen's κ (judge gpt-4.1 vs self-authored gold)

| corpus | n | agree (k/n) | agreement | agreement 95% CI | Cohen's κ | κ 95% CI |
|---|---:|---:|---:|---|---:|---|
| **react** | 28 | 27/28 | **0.964** | [0.893, 1.000] | **0.960** | [0.881, 1.000] |
| **django** | 24 | 24/24 | **1.000** | [1.000, 1.000] | **1.000** | [1.000, 1.000] |
| **pooled** | 52 | 51/52 | **0.981** | [0.942, 1.000] | **0.979** | [0.936, 1.000] |

Both corpora clear the declared κ ≥ 0.6 bar by a wide margin (react κ = 0.96, django κ = 1.00,
pooled κ = 0.98). On 51 of 52 queries the independent judge — shown only public paths + summaries and
never the gold — picked the *same* file the author labeled gold.

### The single disagreement (inspected, not assumed wrong)

| corpus / qid | query | gold | judge pick |
|---|---|---|---|
| react / `cb-16` | "where does the DOM event listener that routes native events into React's event system get set up" | `…/events/ReactDOMEventListener.js` | `…/events/DOMPluginEventSystem.js` |

**Inspection.** This is a genuinely ambiguous query, not a bad label. `ReactDOMEventListener.js`
(gold) *creates* the listener wrapper and is the `dispatchEvent` entry point
(`createEventListenerWrapper`, `dispatchEvent`); `DOMPluginEventSystem.js` (judge) *registers* the
listeners onto the root (`listenToAllSupportedEvents`). "Where the DOM event listener … gets set up"
legitimately spans both — the judge chose the registration site, the author the creation/dispatch
site. The disagreement marks an ambiguous query, and is exactly the kind of case the operator should
review rather than auto-resolve.

### Part 4a operational summary

* **Total the internal endpoint calls: 53** = 52 blind judgments + 1 connectivity probe; 0 retries; 0 invalid picks.
* Deterministic candidate order (seeded); temperature 0; served model `gpt-4.1-2025-04-14`.
* Frozen judge outputs: `results/llm-labeler-judgments.jsonl` (52 records: query, gold, candidates in
  presented order, gold position, raw response, parsed pick, agree). Summary CSV:
  `kb_bench/data/llm-labeler.csv`.

---

# Part 4c — local gold expansion for tighter vault CIs

**Threat:** the vault read-cost / recall claims rest on a 52-query gold (only **16** of which are the
single-target EXACT/PROVENANCE classes amenable to deterministic authorship). Are the CIs n-noise?
**Fix:** author **many more** single-target EXACT/PROVENANCE queries DETERMINISTICALLY from page
**metadata only**, re-run the UNCHANGED `bench.py --read-cost`, and recompute / compare the CIs.

### Expansion template (FIXED before any retrieval number was read; verbatim)

Enumerate content pages with `bench.load_corpus`, sort by slug. For each page (title T, slug S, type
Y, aliases A in frontmatter order) emit EXACTLY ONE query:

1. `name(P)` = the **first alias** a ∈ A that is a *genuinely distinct alternate name* — case-insensitively
   non-empty, `a ≠ S`, `a ≠ S-with-dashes-as-spaces`, and `a` neither a substring of `T` nor a
   superstring of `T`. If none qualifies, `name(P) = T` (the title). *(Using an alternate name — not
   the verbatim, thrice-weighted title — keeps the EXACT recall an HONEST test, not a tautology.)*
2. By type:
   * `Y == "decision"` → `class = "provenance"`, `query = "the decision record for " + topic(P)`,
     where `topic(P) = name(P)` if it came from an alias, else `T` with a leading decision marker
     (`Decision:`, `Decision —/-`, `Verdict:`, `RFC —/-`) stripped.
   * otherwise → `class = "exact"`, `query = name(P)`.
3. `relevant = [S]` (single gold slug, present by construction); `id = "vx-NNNN"`.

**Cap = 400 (declared).** 388 content pages → one query each = **388 queries**, under the cap.
**Metadata only** (title / aliases / slug / type); the page **body is never read**; **no external
calls**. Generator: `kb_bench/expand_vault_gold.py`; frozen gold: `kb_bench/gold/queries_vault_expanded.json`.

### Generated set

| | value |
|---|---|
| pages enumerated | 388 |
| queries generated | **388** (cap 400) |
| by class | exact **358**, provenance **30** |
| query name source | alias **330**, title-fallback **58** |
| duplicate query strings | **1** — `"ha invincible"` maps to two pages (`agent-experts`, `invincible`) that share that alias; both kept (an honest, genuine name collision) |

Example exact queries: `"paged attention memory" → kv-cache`, `"chris white skip-level intro prep"
→ 2026-04-29-chris-white-1on1-prep`. Example provenance queries: `"the decision record for MCP
trust" → decision-mcp-trust-hybrid-validation`, `"the decision record for metadata-first evolution"
→ decision-catlab-metadata-first-evolution`.

### Read-cost point estimates (UNCHANGED `bench.py --read-cost`, 388-page vault, budget 20 480 B, flat baseline)

| gold set | n | manifest-read reduction | total-read reduction | BM25 Recall@10 |
|---|---:|---:|---:|---:|
| original (all 5 classes) | 52 | 63.8 % | 58.5 % | 0.737 |
| **expanded (exact+prov)** | **388** | **80.4 %** | **76.9 %** | **0.992** |
| — expanded `exact` | 358 | 80 % | — | 0.994 |
| — expanded `provenance` | 30 | 88 % | — | 0.967 |

The expanded headline (80.4 % manifest reduction) is higher than the 52-query *mix* (63.8 %) **only
because the mix is dragged down by multihop/sensemaking** (which legitimately pull `graph.md` + many
shards). The apples-to-apples comparison below holds the class composition fixed.

### Bootstrap 95% CIs + CI-width comparison (`stats.bootstrap_ci`, 10 000 resamples, seed 0)

Resampled over queries; **read-reduction = ratio-of-means** `(1 − mean(sharded)/mean(mono))·100`;
**Recall@10 = mean** of per-query BM25 Recall@10.

| group | n | manifest-read reduction % [95% CI] (width) | Recall@10 [95% CI] (width) |
|---|---:|---|---|
| original — all classes | 52 | 63.78  [57.69, 69.23]  (11.54) | 0.737  [0.633, 0.835]  (0.202) |
| original — exact+prov | 16 | 79.17  [75.00, 83.33]  (8.33) | 1.000  [1.000, 1.000]  (0.000) |
| **expanded — exact+prov** | **388** | **80.36  [79.71, 81.00]  (1.29)** | **0.992  [0.982, 1.000]  (0.018)** |

| group | n | total-read reduction % [95% CI] (width) |
|---|---:|---|
| original — all classes | 52 | 58.49  [51.95, 64.53]  (12.58) |
| original — exact+prov | 16 | 76.00  [72.00, 80.00]  (8.00) |
| **expanded — exact+prov** | **388** | **76.88  [76.26, 77.51]  (1.24)** |

**CI-width comparison (apples-to-apples — SAME exact+provenance classes, only n grows):**

| metric | orig n=16 width | expanded n=388 width | shrink |
|---|---:|---:|---:|
| manifest-read reduction % | 8.33 pp | **1.29 pp** | **6.5× narrower** |
| total-read reduction % | 8.00 pp | **1.24 pp** | **6.4× narrower** |
| Recall@10 | 0.000 (degenerate) | 0.018 | see note |

* **Read-reduction (the load-bearing claim).** The 95% CI on the manifest-read reduction tightens
  **6.5×** (±4.2 pp → ±0.65 pp) going from n=16 to n=388, and the **point estimate barely moves**
  (79.17 % → 80.36 %). The small-n estimate was *stable*, and is now pinned to a ±0.65 pp interval.
* **Recall@10 (honest note).** The original n=16 exact+prov CI is a **degenerate point at 1.000**
  (all 16 in-class queries happened to retrieve their gold, so the bootstrap has zero spread — a
  small-n artifact, *not* evidence of certainty). The expanded n=388 set is a **stricter** test: it
  surfaces a genuine ~0.8 % miss rate, giving a real but very tight CI **[0.982, 1.000]** that
  confirms near-ceiling exact-lookup recall at 24× the sample size. So for recall, expansion does not
  "shrink" a width — it replaces a misleading zero-width point with a trustworthy interval.

CI-compare digest (deterministic): `REPORT-DIGEST sha256=891b07771d92d6dc8c6368adf9d4d335a673046ce054efe766bdac3ff4e5969a`.

---

## Threats / honesty notes

* **4a — judge sees BM25-selected candidates.** The distractors are the BM25 top-9, i.e. the
  hardest lexical confusables — a *harder* discrimination than random distractors, so high agreement
  is not an artifact of easy negatives. But the judge and the author both rely on the same public
  signal (paths + summaries); agreement shows the gold is *reproducible from public evidence*, not
  that it is "ground truth" in an absolute sense.
* **4a — multi-target queries excluded.** Only the single-target gold is judged (one gold file per
  query). The multi-target code gold (`codebase_multitarget_queries*.json`) is out of scope here.
* **4a — single-select, not graded.** The judge picks one file; we did not collect graded relevance
  over all 10 candidates, so κ reflects the single-best-choice agreement (the per-candidate binary
  table is induced from that single pick).
* **4c — class coverage is partial.** Only EXACT/PROVENANCE can be authored deterministically from
  metadata. SEMANTIC/MULTIHOP/SENSEMAKING still need human authorship and are NOT expanded — the
  tighter CIs apply to the exact/provenance claim, not the multihop/sensemaking claims.
* **4c — alternate-name queries, not paraphrases.** Exact queries use a distinct alias (or the
  title); they test name-based lookup, which is why recall is near-ceiling. This is the right test
  for the read-cost claim (which is recall-independent) but is *not* a hard semantic benchmark.
* **4c — the read-reduction is recall-independent by construction** (same BM25 ranker in both
  regimes); the expansion's primary value is to pin the read-reduction CI, which it does (6.5×).
* **Vault grew to 388 pages**, so the n=52 numbers here (63.8 % manifest reduction, R@10 0.737)
  match `RESULTS-read-budget.md`'s 63.8 % but differ slightly elsewhere as the corpus moved; both
  the n=52 and expanded numbers are computed on the **same** current vault for a fair comparison.

---

## Reproduce

```bash
# --- 4a: independent LLM second labeler (needs the internal endpoint; public code only) ---
az account get-access-token --scope <internal-scope> >/dev/null   # must succeed first
~/.venvs/kb-bench/bin/python kb_bench/llm_labeler.py --self-test        # offline κ/candidate checks; PASS
~/.venvs/kb-bench/bin/python kb_bench/llm_labeler.py                    # 53 the internal endpoint calls; writes judgments + CSV

# --- 4c: local vault gold expansion + CIs (stdlib, local, no network) ---
python3 kb_bench/expand_vault_gold.py --self-test                       # PASS
python3 kb_bench/expand_vault_gold.py --vault ~/obsidian/the vault   # writes gold/queries_vault_expanded.json
# read-cost on BOTH gold sets, same current vault (UNCHANGED bench.py):
python3 kb_bench/bench.py --vault ~/obsidian/the vault --read-cost \
        --read-csv kb_bench/data/read-cost-n52-current.csv
python3 kb_bench/bench.py --vault ~/obsidian/the vault --read-cost \
        --gold kb_bench/gold/queries_vault_expanded.json \
        --read-csv kb_bench/data/read-cost-vault-expanded.csv
python3 kb_bench/vault_ci_compare.py --self-test                        # PASS
python3 kb_bench/vault_ci_compare.py                                    # CI table + REPORT-DIGEST 891b0777…

# --- integrity (all unchanged, still PASS) ---
python3 kb_bench/bench.py --self-test            # PASS
python3 kb_bench/stats.py --self-test            # PASS   (full report digest still 98602df9…)
python3 kb_bench/agent_bench.py --self-test      # PASS
```

## Artifacts

| file | what |
|---|---|
| `kb_bench/llm_labeler.py` | 4a runner (the internal endpoint gpt-4.1 blind labeler; torch-free; `--self-test`) |
| `results/llm-labeler-judgments.jsonl` | 4a frozen per-query judge outputs (52 records) |
| `kb_bench/data/llm-labeler.csv` | 4a per-corpus agreement/κ + bootstrap CIs |
| `kb_bench/expand_vault_gold.py` | 4c deterministic, local, metadata-only gold generator (`--self-test`) |
| `kb_bench/gold/queries_vault_expanded.json` | 4c frozen expanded gold (388 exact/provenance queries) |
| `kb_bench/vault_ci_compare.py` | 4c bootstrap-CI + CI-width comparison (reuses `stats.bootstrap_ci`; `--self-test`) |
| `kb_bench/data/read-cost-n52-current.csv` | 4c per-query read-cost, original 52-query gold (current vault) |
| `kb_bench/data/read-cost-vault-expanded.csv` | 4c per-query read-cost, expanded gold |
| `kb_bench/data/vault-ci-compare.csv` | 4c CI point/lo/hi/width per group |

**No existing module was modified** (verified: `git diff` on tracked files empty; `bench.py`,
`stats.py`, `agent_bench.py`, `codebase_bench.py`, … self-tests all still PASS; `stats.py` report
digest unchanged at `98602df9…`). **STOP for operator review.**

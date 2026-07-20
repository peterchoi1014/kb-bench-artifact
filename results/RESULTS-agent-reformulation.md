# Benchmark results — agent-side query reformulation (the "agent is the semantic layer" test)

> Generated 2026-06-16 from `tools/kb-bench` against the live 368-page the vault vault, gold
> set `gold/queries.json` (52 queries, 21 semantic). Companion to `RESULTS-tier2.md` and
> `RESULTS-semantic-gap.md`. Reproduce:
> ```
> python kb_bench/bench.py --vault <vault> --gold kb_bench/gold/queries.json            # baseline (verbatim)
> python kb_bench/bench.py --vault <vault> --gold kb_bench/gold/queries.reformulated.json # reformulated
> ```

## TL;DR — **the semantic gap is mostly an artifact of NOT reformulating; the agent closes it for free**

`RESULTS-semantic-gap.md` left one open question it explicitly declined to measure: it feeds
paraphrases to the lexical index **verbatim**, deliberately bypassing the agent's reformulation
step, and admitted *"the measured gap is closer to a worst case than a typical case."* This round
measures the typical case.

Putting an **LLM query-reformulation step in front of the same BM25 index** — the agent rewrites
the user's paraphrase into the vault's own vocabulary (titles/aliases it can see in the index
shards) before searching — lifts **semantic Recall@10 from 0.667 → 0.952 (+0.286)**, closing
**~86% of the gap to perfect**. Exact and provenance stay at **1.000**. No embeddings, no new
index, no infra: the semantic layer lives in the agent's query, not in a dense retrieval tier.

This converts the central an operational KB toolkit-native claim from **asserted to measured**.

## What was tested

| | |
|---|---|
| **Baseline** | the 21 semantic gold queries fed to BM25 **verbatim** (as a user phrases them, avoiding vault title words) |
| **Reformulated** | each of the 21 rewritten into vault vocabulary by an LLM that could see the vault's page titles/aliases, then fed to the **same** BM25 |
| **Held constant** | corpus, index, BM25 params, gold relevance labels, `k=10`, and the other 31 queries (exact/provenance/multihop/sensemaking) — all unchanged |

## Aggregate (BM25, 52 queries)

| | Recall@10 | MRR | nDCG@10 | exact@1 |
|---|---|---|---|---|
| baseline (verbatim) | 0.737 | 0.717 | 0.683 | 0.615 |
| **reformulated** | **0.853** | **0.858** | **0.819** | **0.788** |

## Per-class Recall@10 — the lift is isolated to the semantic class

| Class (n) | baseline | reformulated | Δ |
|---|---|---|---|
| **semantic (21)** | **0.667** | **0.952** | **+0.286** |
| exact (10) | 1.000 | 1.000 | — |
| provenance (6) | 1.000 | 1.000 | — |
| multihop (9) | 0.615 | 0.615 | — |
| sensemaking (6) | 0.467 | 0.467 | — |

The four control classes are **byte-identical** across both runs — only the semantic queries were
altered — so the +0.286 is unambiguously attributable to reformulation, not noise or corpus drift.

## Method — kept honest to avoid rigging

The risk in "the agent reformulates and recall goes up" is that the reformulator peeks at the
answer. The protocol structurally prevents it:

1. **Blind input.** The reformulator was given the 21 paraphrase texts **with the gold `relevant`
   key stripped**. It had no answer to copy.
2. **Faithful vocabulary.** It was given the vault's complete list of page titles + aliases — and
   *only* that. This is exactly what the production agent sees when it reads the router/type shards
   (`wiki/_index/*.md`); it is not extra information. The agent's job is to map the user's wording
   onto the vocabulary it can see, which is the mechanism under test.
3. **Auditable.** Each reformulation records the `matched_concept` it keyed on (table below), so a
   skeptic can check whether any reformulation cheated toward a slug rather than reasoning from the
   question's meaning.
4. **Deterministic scoring.** Reformulations were frozen into
   `gold/queries.reformulated.json` and scored by the unchanged harness.

## Per-query audit (all 21 semantic queries)

| id | verbatim paraphrase | reformulated (vault vocab) | gold page(s) | base | reform |
|---|---|---|---|---|---|
| sem-01 | why does my AI code reviewer stay silent when it should be flagging problems | `reviewer-bot zero findings false negative under-engagement calibration` | `reviewer-bot-zero-findings-failure-modes` | 1.00 | 1.00 |
| sem-02 | spending less money on model calls across many agents | `LLM cost optimization token cost reduction multi-agent` | `cost-optimization-stack` | 0.00 | 1.00 |
| sem-03 | keeping reasoning context around after it falls out of the window | `progressive thought encoding adaptive memory reasoning context window` | `progressive-thought-encoding` | 1.00 | 1.00 |
| sem-04 | make every step of a pipeline replayable after a crash | `durable execution crash-recoverable workflows checkpointed replay` | `durable-execution` | 1.00 | 1.00 |
| sem-05 | preventing cross-site scripting when putting user text into HTML attributes | `escAttr HTML attribute XSS attribute escaping` | `escattr-html-attribute-escaping` | 1.00 | 1.00 |
| sem-06 | picking a different model for each call instead of one fixed per agent | `dynamic model routing per-call model selection` | `dynamic-model-routing` | 1.00 | 1.00 |
| sem-07 | should we use SOMA as the backend that powers vault search | `SOMA KB read-only lens vault search verdict` | `decision-soma-kb-read-only-lens` | 0.00 | 1.00 |
| sem-08 | letting an agent earn more freedom as it proves itself reliable | `graduated autonomy agent trust levels Pass@k promotion` | `graduated-autonomy` | 0.00 | 1.00 |
| sem-09 | a checkout only fetched one commit and broke the git history I needed | `shallow clone trap fetch-depth 1 git history` | `ci-shallow-clone-trap` | 1.00 | 1.00 |
| sem-10 | reuse saved work from a previous search instead of recomputing it | `retrieval cache query-result cache RAG cache` | `retrieval-caching`, `prompt-caching` | 0.50 | 0.50 |
| sem-11 | tools for watching what an LLM does in production and scoring its outputs | `Arize Phoenix LLM observability evaluation scoring` | `arize-phoenix` | 0.00 | 1.00 |
| sem-12 | the AI safety company that built the Claude family of models | `Anthropic Claude models AI safety company` | `anthropic` | 1.00 | 1.00 |
| sem-13 | letting two autonomous agents discover and call each other's capabilities | `A2A agent-to-agent protocol discover capabilities` | `a2a-protocol` | 0.00 | 1.00 |
| sem-14 | write a throwaway script by hand instead of building a polished CLI for a one-off migration | `scrap the script one-shot migration discipline` | `scrap-the-script-discipline` | 1.00 | 1.00 |
| sem-15 | recovering from a bad model answer by asking again with a changed prompt | `REASK pattern structured retry changed prompt` | `reask-pattern` | 0.00 | 1.00 |
| sem-16 | group related edits into one change when they depend on shared state | `bundle when state shared don't split PRs` | `bundle-when-state-is-shared` | 1.00 | 1.00 |
| sem-17 | the standard that lets an agent invoke external tools | `MCP Model Context Protocol external tools` | `mcp-protocol` | 1.00 | 1.00 |
| sem-18 | facts that are only true during a certain time window in a knowledge store | `temporal knowledge graph temporal facts time window` | `temporal-knowledge-graph` | 1.00 | 1.00 |
| sem-19 | when a build job points the finger at the wrong root cause | `CI failure misattribution wrong root cause` | `ci-failure-misattribution-risk` | 1.00 | 1.00 |
| sem-20 | an agent that watches its own performance and gets better over time | `self-improving agents GVU loop self-improvement` | `self-improving-agents` | 1.00 | 1.00 |
| sem-21 | stop a scheduled job from creating the same artifact twice | `terminal state gate recurring automation artifact dedup` | `marker-first-dedup-for-workflows`, `label-keyed-dedup-blind-spot` | 0.50 | 0.50 |

**Six hard flips** (0.00 → 1.00): sem-02, -07, -08, -11, -13, -15 — total misses turned into top-1
hits. These are precisely the paraphrases whose answer page uses an entity name or coined term the
user's wording never contains (`cost-optimization-stack`, `arize-phoenix`, `a2a-protocol`,
`graduated-autonomy`, `reask-pattern`, the SOMA decision page).

## Residual misses (the honest ceiling — not 1.0)

Two queries stay at 0.50 in **both** runs, and reformulation does **not** rescue them:

- **sem-10** — gold = {`retrieval-caching`, `prompt-caching`}. The reformulation finds
  `retrieval-caching` (rank 1) but never surfaces `prompt-caching`: the two co-relevant pages occupy
  genuinely different vocabulary, and the question ("reuse saved work from a previous search") leans
  retrieval-side. Reformulation cannot bridge co-relevant pages that don't share terms.
- **sem-21** — gold = {`marker-first-dedup-for-workflows`, `label-keyed-dedup-blind-spot`}. The
  reformulation surfaces `marker-first-dedup-for-workflows` (rank 8) but not the second page. It also
  ranks `terminal-state-gate-for-recurring-automation` at #1 — a page that is *topically correct* but
  **not in the gold set**. That is a gold-label completeness gap, not a reformulation success, and is
  **not** credited here.

Takeaway: the failure mode that survives is **multi-relevant queries with vocabulary-divergent
co-answers** — which is a recall-completeness problem, not a paraphrase problem. That is the residual
a Tier-3 embedding lane (or better gold labeling) would target, and it is small.

## What this means for the paper

- **The contrarian claim is now evidenced.** *"On a personal KB, the semantic-retrieval tier belongs
  in the agent's query reformulation, not in a dense index."* Measured: 0.667 → 0.952 at zero infra,
  with exact/provenance held at 1.000. This is the underline sentence the an operational KB toolkit-native thesis
  was missing.
- **It is an upper-bound-leaning estimate, stated as such.** A capable model reformulated against the
  full title list; a weaker or faster production agent recovers less. The true operating point sits
  between 0.667 (never reformulate) and 0.952 (always reformulate well) — but much closer to the
  latter, because the production agent *always* reformulates. The 0.667 verbatim number is the worst
  case, not the typical one.
- **External validity is unchanged.** n=21 semantic queries, single self-authored vault and labels.
  This measures the **effect of the mechanism**, not generalization. The publishability bar from
  `RESULTS-tier2.md` still stands: a real graph baseline (HippoRAG/LightRAG) and a second independent
  corpus are what move this from "true on my vault" to "citable."

## Decision

- **Ship (evidence, not product):** `gold/queries.reformulated.json` + this memo, as the reproducible
  record that the agent-reformulation mechanism closes the semantic gap.
- **No code change to `kb-query`:** the skill already instructs the agent to reformulate paraphrases
  into vault vocabulary before concluding "not found" (the Option A′ nudge from
  `RESULTS-semantic-gap.md`). This memo confirms that instruction is doing real work, not hand-waving.
- **Tier 3 (embeddings) stays deferred:** the residual is two vocabulary-divergent multi-answer
  queries, not a broad paraphrase failure. Build the dense lane only if a wider semantic gold set
  shows the residual is larger than it looks here.
- **Go signal for the paper:** the central claim is measured and positive — proceed to the
  publishability-bar work (real graph baseline + second corpus) rather than abandoning the thesis.

## Honest caveats

- The reformulator is a strong general model; production agents vary. Re-running with a smaller model
  would bracket the mechanism's sensitivity to agent quality — a worthwhile follow-up before any paper.
- Reformulations were authored once and frozen; they were not tuned against the scores. But they were
  produced by an LLM that, like the production agent, could see the vault's vocabulary — so this
  measures "a competent agent reformulating," which is the intended quantity.
- 21 semantic queries is a starter set (per `RESULTS-semantic-gap.md`); the +0.286 is large enough to
  be directionally safe, but the precise recovered number would firm up on a 60–100-query semantic set.

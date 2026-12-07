#!/usr/bin/env python3
"""agent_llm_v3.py — v3 FRONTIER backend (Azure-OpenAI via TRAPI) + runner for the agent-trace
harness (exp 5). This is a PURE MODEL SWAP on the already-audited v2 harness.

v2 (`agent_llm_v2.py`, commit 9d33cd8) ran GREEDY meta-llama/Llama-3.1-8B-Instruct on the FIXED
descriptive-manifest harness and scored 0/336 — the failure was answer NON-COMMITMENT (the agent
routes the NL manifest correctly but never emits ANSWER), an underpowered-agent symptom, not a
harness/architecture problem. v3 asks the identical question of a CAPABLE FRONTIER agent on the
IDENTICAL harness: does it route the NL manifest and commit, landing toward Oracle (1.00),
sharded vs monolithic?

What v3 changes vs v2: **only the backend.** Everything else is imported from `agent_llm_v2`
UNCHANGED and reused verbatim:
  - the FROZEN v2 system prompt (loaded from `results/agent-trace-llm-v2-prompt.txt`; its sha256 is
    asserted == 41196e7c… before the run — if it differs, the run STOPS),
  - the descriptive-manifest prompt builder `build_prompt_v2`,
  - the descriptive-manifest env (`MANIFEST_STYLE="descriptive"`, `build_world`, `Environment`),
  - the `run_llm_episode_v2` / `run_llm_driver_v2` run loop (same parse-failure accounting,
    same RETRY_SUFFIX, same NUDGE_TEXT, same NO_PROGRESS_LIMIT guard),
  - the harness `_digest`, scorer, and CSV aggregation.

No torch/transformers is imported (this is an API backend). `agent_bench.py` is untouched and stays
torch-free; `python3 kb_bench/agent_bench.py --self-test` must still PASS and the terse + descriptive
baseline digests must still reproduce.

Pre-registered claims (UNCHANGED from v1/v2; report each PASS/FAIL @ R=10; NO combined verdict):
  H1 sharding helps : LLM success sharded:semantic − monolithic ≥ +0.20
  H2 LLM > lexical  : LLM success sharded:semantic > 0.071   (the content-indexed BM25 value)
  H3 semantic ≥ dir : LLM success sharded:semantic ≥ sharded:directory

VERIFIED TRAPI config (confirmed working live; NOT to be switched without saying so):
  endpoint    : <internal-inference-endpoint>
  deployment  : gpt-4.1_2025-04-14         (served model: gpt-4.1-2025-04-14)
  scope       : <internal-scope>
  api_version : 2025-01-01-preview
  auth        : AzureCliCredential -> get_bearer_token_provider(..., scope) -> AzureOpenAI(...)
  gen-config  : temperature=0, max_tokens=64 (non-reasoning model; deterministic best-effort)

Usage:
  ~/.venvs/kb-bench/bin/python kb_bench/agent_llm_v3.py            # full pre-registered v3 sweep
  ~/.venvs/kb-bench/bin/python kb_bench/agent_llm_v3.py --smoke    # one episode, print trace
  ~/.venvs/kb-bench/bin/python kb_bench/agent_llm_v3.py --stability # re-run a few episodes x2, report drift
  ~/.venvs/kb-bench/bin/python kb_bench/agent_llm_v3.py --limit 2 --budgets 5  # quick pilot
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletionMessageParam

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Import the UNCHANGED v2 mechanics we reuse verbatim. agent_llm_v2 imports torch ONLY inside
# load_backend_v2 (which v3 never calls), so importing it here is torch-free.
import agent_bench as ab  # noqa: E402
from agent_bench import (  # noqa: E402
    build_world, DATA_DIR, _load_gold,
)
from agent_llm import Backend, MAX_NEW_TOKENS  # noqa: E402
from agent_llm_v2 import (  # noqa: E402
    SYSTEM_PROMPT_V2, MANIFEST_STYLE, PROMPT_PATH,
    build_prompt_v2, run_llm_episode_v2, run_llm_driver_v2,
)
from codebase_bench import DEFAULT_CONTAINERS, load_repo  # noqa: E402
from bench import DEFAULT_READ_BUDGET  # noqa: E402

# --------------------------------------------------------------------------------------
# VERIFIED TRAPI config — FROZEN defaults (confirmed working live before this run).
# --------------------------------------------------------------------------------------
TRAPI_ENDPOINT = "<internal-inference-endpoint>"
TRAPI_DEPLOYMENT = "gpt-4.1_2025-04-14"
TRAPI_SCOPE = "<internal-scope>"
TRAPI_API_VERSION = "2025-01-01-preview"

# The sha256 prefix of the FROZEN v2 prompt this run MUST reuse verbatim. If the on-disk prompt
# differs, the run STOPS (we never author or tweak prompt/manifest text in v3).
FROZEN_PROMPT_SHA_PREFIX = "41196e7c"

# Transient-error retry policy (do NOT change the prompt; just survive 429/5xx blips).
MAX_API_RETRIES = 20
BACKOFF_CAP_S = 60.0


# ======================================================================================
# Frozen-prompt load + integrity assertion (REUSE the v2 prompt verbatim; STOP if it drifted).
# ======================================================================================

def load_frozen_prompt(path: Path = PROMPT_PATH,
                       sha_prefix: str = FROZEN_PROMPT_SHA_PREFIX) -> str:
    """Load the FROZEN v2 system prompt from disk and assert its sha256 matches the expected
    prefix. Returns the verbatim text. Raises SystemExit (STOP) on any mismatch — v3 must NOT
    author or tweak any prompt text."""
    if not path.exists():
        raise SystemExit(f"frozen v2 prompt not found at {path} — STOP (cannot reuse it).")
    text = path.read_text()
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if not h.startswith(sha_prefix):
        raise SystemExit(
            f"frozen prompt sha256 {h[:16]}… does NOT start with expected {sha_prefix}… — "
            "the prompt drifted; STOP (do not run with a changed prompt).")
    # Defensive: the disk copy must equal the in-code SYSTEM_PROMPT_V2 so the chat messages are
    # built EXACTLY as v2 builds them. (freeze_prompt() wrote SYSTEM_PROMPT_V2 to this path.)
    if text != SYSTEM_PROMPT_V2:
        raise SystemExit(
            "frozen prompt on disk differs from SYSTEM_PROMPT_V2 in code — STOP (ambiguous prompt).")
    print(f"  Frozen v2 prompt OK: {path}  sha256={h[:16]}…  (reused verbatim; not modified)")
    return text


# ======================================================================================
# Backend: a complete(prompt) -> text callable wrapping the FRONTIER model via TRAPI.
# Builds chat messages the SAME way agent_llm_v2 does: [system=frozen prompt, user=prompt].
# ======================================================================================

def load_backend_trapi(endpoint: str = TRAPI_ENDPOINT, deployment: str = TRAPI_DEPLOYMENT,
                       scope: str = TRAPI_SCOPE, api_version: str = TRAPI_API_VERSION,
                       max_tokens: int = MAX_NEW_TOKENS, *,
                       request_stats: dict[str, int | str | None] | None = None,
                       sdk_max_retries: int | None = None,
                       sdk_timeout: float | None = None,
                       system_prompt: str | None = None) -> Backend:
    """Return a Backend whose `complete(prompt)` calls the TRAPI Azure-OpenAI deployment under the
    FROZEN v2 system prompt, deterministic best-effort (temperature=0). Robust to transient
    429/5xx with bounded exponential backoff. Hard-STOPS on 404 (deployment missing) or auth
    failure — never silently switches model/endpoint."""
    import random as _random
    from azure.identity import AzureCliCredential, get_bearer_token_provider
    from openai import DEFAULT_MAX_RETRIES, NOT_GIVEN, AzureOpenAI, DefaultHttpxClient
    from openai import (
        APIConnectionError, APITimeoutError, InternalServerError,
        RateLimitError, APIStatusError, NotFoundError,
        AuthenticationError, PermissionDeniedError,
    )

    # A caller that owns this map can inspect failures even if the probe never returns.
    stats = {} if request_stats is None else request_stats
    stats.update(api_requests=0, retries=0, empty_contents=0, served_model=None)
    api_requests = retries = empty_contents = 0
    prompt_text = load_frozen_prompt() if system_prompt is None else system_prompt

    token_provider = get_bearer_token_provider(AzureCliCredential(), scope)
    client = AzureOpenAI(
        azure_endpoint=endpoint,
        azure_ad_token_provider=token_provider,
        api_version=api_version,
        max_retries=DEFAULT_MAX_RETRIES if sdk_max_retries is None else sdk_max_retries,
        timeout=NOT_GIVEN if sdk_timeout is None else sdk_timeout,
        http_client=DefaultHttpxClient(follow_redirects=False) if sdk_max_retries == 0 else None,
    )

    gen_config = {
        "temperature": 0, "max_tokens": max_tokens, "top_p": None,
        "endpoint": endpoint, "deployment": deployment, "api_version": api_version,
        "scope": scope, "backend": "trapi-azure-openai",
    }

    transient = (RateLimitError, InternalServerError, APITimeoutError, APIConnectionError)

    def complete(prompt: str) -> str:
        nonlocal api_requests, retries, empty_contents
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": prompt_text},
            {"role": "user", "content": prompt},
        ]
        last_err: Optional[Exception] = None
        for attempt in range(MAX_API_RETRIES + 1):
            try:
                api_requests += 1
                stats["api_requests"] = api_requests
                resp = client.chat.completions.create(
                    model=deployment,
                    messages=messages,
                    temperature=0,
                    max_tokens=max_tokens,
                )
                if stats["served_model"] is None:
                    stats["served_model"] = getattr(resp, "model", None)
                content = resp.choices[0].message.content
                if content is None:
                    empty_contents += 1
                    stats["empty_contents"] = empty_contents
                    return ""
                return content
            except (NotFoundError,) as e:
                raise SystemExit(
                    f"TRAPI deployment '{deployment}' at {endpoint} returned 404 — STOP. "
                    f"(do NOT switch model/endpoint without saying so) [{e}]")
            except (AuthenticationError, PermissionDeniedError) as e:
                raise SystemExit(
                    f"TRAPI auth failed for scope '{scope}' — STOP "
                    f"(run `az account get-access-token --scope {scope}` first) [{e}]")
            except transient as e:
                last_err = e
                retries += 1
                stats["retries"] = retries
                if attempt >= MAX_API_RETRIES:
                    break
                backoff = min(BACKOFF_CAP_S, 2.0 ** attempt) + _random.uniform(0, 0.5)
                time.sleep(backoff)
            except APIStatusError as e:
                # Retry on 424/429/5xx that weren't caught by the typed classes above; raise otherwise.
                code = getattr(e, "status_code", None)
                if code is not None and (code in (424, 429) or 500 <= code < 600):
                    last_err = e
                    retries += 1
                    stats["retries"] = retries
                    if attempt >= MAX_API_RETRIES:
                        break
                    backoff = (1.0 + _random.uniform(0, 0.5)
                               if code in (424, 503)
                               else min(BACKOFF_CAP_S, 2.0 ** attempt) + _random.uniform(0, 0.5))
                    time.sleep(backoff)
                else:
                    raise SystemExit(f"TRAPI non-retryable API error (status={code}) — STOP [{e}]")
        raise SystemExit(
            f"TRAPI transient errors exhausted {MAX_API_RETRIES} retries — STOP [{last_err}]")

    # Probe once so the served-model revision is known up front and any 404/auth fails FAST.
    _probe = complete("PROBE: reply with the single action READ_ROUTER and nothing else.")
    revision = (stats["served_model"] or f"{endpoint}@{api_version}")
    # The probe is a throwaway connectivity check — it is NOT part of an episode and is not counted
    # in episode model_calls (it IS counted in stats['api_requests'], reported separately).
    print(f"  TRAPI backend ready: deployment={deployment}  served_model={stats['served_model']} "
          f"endpoint={endpoint}  api_version={api_version}")
    print(f"  Probe reply: {_probe!r}")

    backend = Backend(model_id=deployment, revision=str(revision),
                      complete=complete, gen_config=gen_config)
    setattr(backend, "stats", stats)
    return backend


# ======================================================================================
# Stability check — re-run a small fixed set of episodes twice and report action-sequence drift
# (best-effort API determinism; temperature=0 is deterministic best-effort, not guaranteed).
# ======================================================================================

def stability_check(repo: Path, gold: Path, backend: Backend, containers: set,
                    specs: list, reps: int = 2) -> None:
    files = load_repo(repo, containers)
    gold_obj, queries = _load_gold(gold)
    by_id = {q["id"]: q for q in queries}
    worlds: dict = {}
    print(f"\n=== STABILITY re-run ({reps}x) on {len(specs)} episode(s) — best-effort determinism ===")
    for (mode, R, qid) in specs:
        if qid not in by_id:
            print(f"  [skip] qid {qid} not in gold"); continue
        q = by_id[qid]
        gold_set = set(q["relevant"])
        if mode not in worlds:
            worlds[mode] = build_world(mode, files, containers, DEFAULT_READ_BUDGET,
                                       content_prefix="content-shards", manifest_style=MANIFEST_STYLE)
        seqs = []
        for r in range(reps):
            ep = run_llm_episode_v2(worlds[mode], backend.complete, q["query"], gold_set, R, qid)
            seq = [(d.get("kind"), d.get("arg")) for d in ep.decisions
                   if d.get("kind") not in ("PARSE_FAILURE", "NO_PROGRESS_TERMINATE")]
            seqs.append((ep.result.success, ep.result.answer, ep.result.reads, tuple(seq)))
        identical = all(s[3] == seqs[0][3] and s[0] == seqs[0][0] and s[1] == seqs[0][1]
                        for s in seqs)
        print(f"  [{mode} R={R} {qid}] identical_across_reps={identical}")
        for i, (succ, ans, reads, seq) in enumerate(seqs):
            print(f"     rep{i}: success={int(succ)} reads={reads} answer={ans or '∅'} "
                  f"steps={len(seq)}")


# ======================================================================================
# CLI
# ======================================================================================

def main(argv: list) -> int:
    ap = argparse.ArgumentParser(
        description="v3 FRONTIER backend (Azure-OpenAI via TRAPI) + runner for the agent-trace "
                    "read-budget harness (descriptive manifest; pure model swap on v2).")
    ap.add_argument("--repo", default=str(HERE / ".cache/repos/react"))
    ap.add_argument("--gold", default=str(HERE / "gold/codebase_queries.json"))
    ap.add_argument("--modes", default=",".join(ab.DEFAULT_MODES))
    ap.add_argument("--budgets", default=",".join(str(b) for b in ab.DEFAULT_BUDGETS))
    ap.add_argument("--containers", default=",".join(sorted(DEFAULT_CONTAINERS)))
    ap.add_argument("--content-prefix", default="content-shards")
    ap.add_argument("--endpoint", default=TRAPI_ENDPOINT)
    ap.add_argument("--deployment", default=TRAPI_DEPLOYMENT)
    ap.add_argument("--scope", default=TRAPI_SCOPE)
    ap.add_argument("--api-version", default=TRAPI_API_VERSION)
    ap.add_argument("--max-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--traces", default=str(HERE.parent / "results/agent-trace-llm-v3-traces.jsonl"))
    ap.add_argument("--csv", default=str(DATA_DIR / "agent-trace-llm-v3.csv"))
    ap.add_argument("--limit", type=int, default=None, help="cap #queries (pilot)")
    ap.add_argument("--query-ids", default=None, help="comma-list of query ids to run (pilot)")
    ap.add_argument("--smoke", action="store_true", help="run ONE episode, print trace, exit")
    ap.add_argument("--stability", action="store_true",
                    help="re-run a few episodes x2 and report action-sequence drift, then exit")
    args = ap.parse_args(argv)

    containers = {c.strip() for c in args.containers.split(",") if c.strip()}
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    budgets = [int(b) for b in args.budgets.split(",") if b.strip()]
    repo = Path(args.repo).expanduser().resolve()
    gold = Path(args.gold).expanduser().resolve()
    if not repo.exists():
        raise SystemExit(f"repo not found at {repo}; clone react at the pinned commit first — STOP.")
    query_ids = ({s.strip() for s in args.query_ids.split(",") if s.strip()}
                 if args.query_ids else None)

    backend = load_backend_trapi(endpoint=args.endpoint, deployment=args.deployment,
                                 scope=args.scope, api_version=args.api_version,
                                 max_tokens=args.max_tokens)

    if args.smoke:
        files = load_repo(repo, containers)
        gold_obj, queries = _load_gold(gold)
        by_path = {cf.path: cf for cf in files}
        queries = [q for q in queries if any(p in by_path for p in q["relevant"])]
        q = queries[0]
        world = build_world("sharded:semantic", files, containers, DEFAULT_READ_BUDGET,
                            content_prefix=args.content_prefix, manifest_style=MANIFEST_STYLE)
        ep = run_llm_episode_v2(world, backend.complete, q["query"], set(q["relevant"]), 10, q["id"])
        print(f"\nSMOKE: {q['id']} gold={q['relevant']} success={ep.result.success} "
              f"reads={ep.result.reads} answer={ep.result.answer}")
        for d in ep.decisions:
            print("   ", d)
        print(f"\nTRAPI stats: {getattr(backend, 'stats', {})}")
        return 0

    if args.stability:
        specs = [
            ("sharded:directory", 20, "cb-23"),
            ("sharded:semantic", 10, "cb-01"),
            ("monolithic", 10, "cb-01"),
        ]
        stability_check(repo, gold, backend, containers, specs, reps=2)
        print(f"\nTRAPI stats: {getattr(backend, 'stats', {})}")
        return 0

    summary = run_llm_driver_v2(repo, gold, modes, budgets, containers, backend,
                                Path(args.traces).resolve(), Path(args.csv).resolve(),
                                content_prefix=args.content_prefix, limit=args.limit,
                                query_ids=query_ids)
    st = getattr(backend, "stats", {})
    print(f"\nTRAPI request stats: total_api_requests={st.get('api_requests')} "
          f"retries={st.get('retries')} empty_contents={st.get('empty_contents')} "
          f"served_model={st.get('served_model')}")
    print(f"Episode model_calls (logical, from runner): "
          f"{sum(r['model_calls'] for r in summary['rows'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

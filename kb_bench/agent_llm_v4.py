#!/usr/bin/env python3
"""agent_llm_v4.py — v4 DIRECTORY-primary CONFIRMATORY run on a SECOND corpus (django).

This is a PURE CORPUS SWAP on the already-audited v3 backend+harness. v3 (`agent_llm_v3.py`,
commit 88ea962) ran frontier `gpt-4.1` via the internal endpoint on the FROZEN v2 descriptive-manifest harness over
facebook/react and found the agent reaches the gold file **0.786 @ R=10 on the DIRECTORY-sharded
manifest** vs 0.036 monolithic vs 0.071 lexical BM25 — a strong end-to-end realization of the
read-budget architecture. BUT v1/v2/v3's pre-registered hypotheses bet on the SEMANTIC key (which
failed); the directory win was *measured* but not the *pre-registered* claim. v4 PRE-REGISTERS the
DIRECTORY-primary claim on a NEW corpus (django/django @ tag 4.2) to LOCK + GENERALIZE it.

What v4 changes vs v3: **only the corpus (and its frozen content shards + a new blind gold).**
Everything that touches the model or the agent's view of the world is imported from v3 / v2 and
reused VERBATIM:
  - the the internal endpoint Azure-OpenAI backend (`agent_llm_v3.load_backend_trapi`), unchanged;
  - the FROZEN v2 system prompt (loaded from `results/agent-trace-llm-v2-prompt.txt`; its sha256 is
    asserted == 41196e7c… before the run — if it differs, the run STOPS);
  - the descriptive-manifest prompt builder `build_prompt_v2`, the env, the run loop
    (`run_llm_episode_v2` / `run_llm_driver_v2`), the `_digest`, scorer and CSV aggregation.

No prompt or manifest TEXT is authored or tweaked for v4. No torch/transformers is imported (API
backend); `agent_bench.py` is untouched and stays torch-free; `python3 kb_bench/agent_bench.py
--self-test` must still PASS and the terse + descriptive baseline digests must still reproduce.

Corpus parametrization (the ONLY change vs v3 defaults):
  --repo            kb_bench/.cache/repos/django   (pinned tag 4.2, commit 879e5d587b84…)
  --containers      django                          (directory shards = django/<subpkg>, K=24)
  --content-prefix  django-content-shards           (FROZEN semantic/lexical shard maps for django)
  --gold            kb_bench/gold/codebase_queries_django.json  (NEW blind single-target django gold)

Pre-registered claims (DIRECTORY-primary; report each PASS/FAIL @ R=10; NO combined verdict):
  HD1 sharding helps the agent : success sharded:directory − monolithic ≥ +0.20
  HD2 agent out-routes lexical : success sharded:directory > BM25Router success on django
  (semantic reported for completeness, NOT a primary claim.)

VERIFIED the internal endpoint config (reused from v3 EXACTLY; NOT switched without saying so):
  endpoint    : <internal-inference-endpoint>
  deployment  : gpt-4.1_2025-04-14         (served model: gpt-4.1-2025-04-14)
  scope       : <internal-scope>
  api_version : 2025-01-01-preview
  auth        : AzureCliCredential -> get_bearer_token_provider(..., scope) -> AzureOpenAI(...)
  gen-config  : temperature=0, max_tokens=64 (non-reasoning model; deterministic best-effort)

Usage:
  ~/.venvs/kb-bench/bin/python kb_bench/agent_llm_v4.py            # full pre-registered v4 sweep (django)
  ~/.venvs/kb-bench/bin/python kb_bench/agent_llm_v4.py --smoke    # one episode, print trace
  ~/.venvs/kb-bench/bin/python kb_bench/agent_llm_v4.py --stability # re-run a few episodes x2, report drift
  ~/.venvs/kb-bench/bin/python kb_bench/agent_llm_v4.py --limit 2 --budgets 5  # quick pilot
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Import the UNCHANGED v3 the internal endpoint backend + helpers (which themselves reuse the FROZEN v2 prompt and
# the v2 mechanics verbatim). agent_llm_v3 is torch-free; importing it here stays torch-free.
import agent_bench as ab  # noqa: E402
from agent_bench import build_world, DATA_DIR, _load_gold  # noqa: E402
from agent_llm import MAX_NEW_TOKENS, Backend  # noqa: E402
from agent_llm_v2 import MANIFEST_STYLE, run_llm_episode_v2, run_llm_driver_v2  # noqa: E402
from agent_llm_v3 import (  # noqa: E402
    TRAPI_ENDPOINT, TRAPI_DEPLOYMENT, TRAPI_SCOPE, TRAPI_API_VERSION,
    load_backend_trapi,
)
from codebase_bench import load_repo  # noqa: E402
from bench import DEFAULT_READ_BUDGET  # noqa: E402


def stability_check_v4(repo: Path, gold: Path, backend: Backend, containers: set, specs: list,
                       content_prefix: str = "content-shards", reps: int = 2) -> None:
    """Best-effort-determinism re-run, generalized for django. Identical to
    `agent_llm_v3.stability_check` EXCEPT it threads `content_prefix` into `build_world` (v3's
    helper hardcodes the react `content-shards` map, which is wrong for a 2nd corpus's semantic
    key). The run loop / digest comparison are unchanged."""
    files = load_repo(repo, containers)
    _gold_obj, queries = _load_gold(gold)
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
                                       content_prefix=content_prefix, manifest_style=MANIFEST_STYLE)
        seqs = []
        for _r in range(reps):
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

# --------------------------------------------------------------------------------------
# v4 corpus defaults — django/django @ tag 4.2 (the ONLY change vs v3 defaults).
# --------------------------------------------------------------------------------------
V4_REPO = str(HERE / ".cache/repos/django")
V4_GOLD = str(HERE / "gold/codebase_queries_django.json")
V4_CONTAINERS = "django"
V4_CONTENT_PREFIX = "django-content-shards"
V4_TRACES = str(HERE.parent / "results/agent-trace-llm-v4-django-traces.jsonl")
V4_CSV = str(DATA_DIR / "agent-trace-llm-v4.csv")


def main(argv: list) -> int:
    ap = argparse.ArgumentParser(
        description="v4 DIRECTORY-primary confirmatory run — frontier gpt-4.1 via the internal endpoint on the FROZEN "
                    "v2 descriptive-manifest harness, SECOND corpus (django). Pure corpus swap on v3.")
    ap.add_argument("--repo", default=V4_REPO)
    ap.add_argument("--gold", default=V4_GOLD)
    ap.add_argument("--modes", default=",".join(ab.DEFAULT_MODES))
    ap.add_argument("--budgets", default=",".join(str(b) for b in ab.DEFAULT_BUDGETS))
    ap.add_argument("--containers", default=V4_CONTAINERS)
    ap.add_argument("--content-prefix", default=V4_CONTENT_PREFIX)
    ap.add_argument("--endpoint", default=TRAPI_ENDPOINT)
    ap.add_argument("--deployment", default=TRAPI_DEPLOYMENT)
    ap.add_argument("--scope", default=TRAPI_SCOPE)
    ap.add_argument("--api-version", default=TRAPI_API_VERSION)
    ap.add_argument("--max-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--traces", default=V4_TRACES)
    ap.add_argument("--csv", default=V4_CSV)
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
        raise SystemExit(f"repo not found at {repo}; clone django at the pinned commit (tag 4.2) "
                         "first — STOP.")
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
        world = build_world("sharded:directory", files, containers, DEFAULT_READ_BUDGET,
                            content_prefix=args.content_prefix, manifest_style=MANIFEST_STYLE)
        ep = run_llm_episode_v2(world, backend.complete, q["query"], set(q["relevant"]), 10, q["id"])
        print(f"\nSMOKE: {q['id']} gold={q['relevant']} success={ep.result.success} "
              f"reads={ep.result.reads} answer={ep.result.answer}")
        for d in ep.decisions:
            print("   ", d)
        print(f"\nTRAPI stats: {getattr(backend, 'stats', {})}")
        return 0

    if args.stability:
        # django ids (single-target) — short decisive directory commits + a semantic stall.
        specs = [
            ("sharded:directory", 20, "dj-01"),
            ("sharded:directory", 10, "dj-04"),
            ("sharded:semantic", 40, "dj-02"),
        ]
        stability_check_v4(repo, gold, backend, containers, specs,
                           content_prefix=args.content_prefix, reps=2)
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

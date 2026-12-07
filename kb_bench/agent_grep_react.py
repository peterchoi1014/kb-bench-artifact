#!/usr/bin/env python3
"""Run the gpt-4.1 ripgrep+ReAct baseline under the frozen R=10 evaluation protocol."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import agent_bench as ab  # noqa: E402
from agent_llm_v3 import TRAPI_API_VERSION, TRAPI_DEPLOYMENT, TRAPI_ENDPOINT, TRAPI_SCOPE  # noqa: E402
from codebase_bench import DEFAULT_CONTAINERS, SKIP_DIRS, load_repo  # noqa: E402
from grep_react_env import REACT_SYSTEM_PROMPT, run_grep_episode, self_test  # noqa: E402
from stats import mcnemar_exact  # noqa: E402


CORPORA = {
    "react": (HERE / ".cache/repos/react", HERE / "gold/codebase_queries.json", set(DEFAULT_CONTAINERS),
              "results/agent-trace-llm-v3-traces.jsonl"),
    "django": (HERE / ".cache/repos/django", HERE / "gold/codebase_queries_django.json", {"django"},
               "results/agent-trace-llm-v4-django-traces.jsonl"),
}


def load_trapi_complete() -> tuple[Callable[[str], str], str]:
    """Create the sanctioned temperature-zero gpt-4.1 TRAPI completion callable."""
    from azure.identity import AzureCliCredential, get_bearer_token_provider
    from openai import AzureOpenAI

    token_provider = get_bearer_token_provider(AzureCliCredential(), TRAPI_SCOPE)
    client = AzureOpenAI(azure_endpoint=TRAPI_ENDPOINT, azure_ad_token_provider=token_provider,
                         api_version=TRAPI_API_VERSION)

    def complete(prompt: str) -> str:
        response = client.chat.completions.create(
            model=TRAPI_DEPLOYMENT,
            messages=[{"role": "system", "content": REACT_SYSTEM_PROMPT},
                      {"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=512,
        )
        return response.choices[0].message.content or ""

    probe = complete("Question: probe\nAction: GREP probe")
    return complete, str(getattr(probe, "model", TRAPI_DEPLOYMENT))


def load_router_outcomes(path: Path, qids: set[str]) -> dict[str, bool]:
    """Select the frozen directory/R=10 result for each gold query."""
    outcomes: dict[str, bool] = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if (record["mode"], record["budget"], record["qid"]) == ("sharded:directory", 10, record["qid"]):
            if record["qid"] in qids:
                outcomes[record["qid"]] = bool(record["success"])
    if set(outcomes) != qids:
        raise SystemExit(f"frozen router trace does not cover exactly the gold query ids: {path}")
    return outcomes


def compare(records: list[dict[str, object]], router: dict[str, bool]) -> dict[str, float | int]:
    """Compute success, successful-read mean, and exact paired McNemar counts."""
    successes = [record for record in records if record["success"]]
    b = sum(bool(record["success"]) and not router[str(record["qid"])] for record in records)
    c = sum(not bool(record["success"]) and router[str(record["qid"])] for record in records)
    return {
        "n": len(records), "n_success": len(successes),
        "success_at_10": len(successes) / len(records),
        "mean_reads_to_success": (sum(int(record["reads"]) for record in successes) / len(successes)
                                  if successes else 0.0),
        "grep_only_successes": b, "router_only_successes": c, "mcnemar_p": mcnemar_exact(b, c),
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", choices=sorted(CORPORA))
    parser.add_argument("--traces", default=None)
    parser.add_argument("--router-traces", default=None)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.corpus:
        parser.error("--corpus is required")
    repo, gold_path, containers, frozen_router = CORPORA[args.corpus]
    traces_path = Path(args.traces or f"results/agent-trace-grep-{args.corpus}-traces.jsonl")
    router_path = Path(args.router_traces or frozen_router)
    files = load_repo(repo, containers, SKIP_DIRS)
    gold = json.loads(gold_path.read_text())
    queries = [query for query in gold["queries"] if any(path in {f.path for f in files} for path in query["relevant"])]
    router = load_router_outcomes(router_path, {query["id"] for query in queries})
    world = ab.build_world("sharded:directory", files, containers, 20480, manifest_style="descriptive")
    complete, served_model = load_trapi_complete()
    records: list[dict[str, object]] = []
    started = time.time()
    for index, query in enumerate(queries, start=1):
        episode = run_grep_episode(world, repo, complete, query["query"], set(query["relevant"]), 10, query["id"])
        result = episode.result
        records.append({
            "model": TRAPI_DEPLOYMENT, "served_model": served_model, "mode": "grep-react", "policy": "grep-react",
            "budget": 10, "qid": query["id"], "query": query["query"], "gold": sorted(query["relevant"]),
            "success": result.success, "reads": result.reads, "answer": result.answer, "n_steps": result.n_steps,
            "parse_failures": episode.parse_failures, "model_calls": episode.model_calls,
            "trace": [list(step) for step in result.trace], "decisions": episode.decisions,
        })
        print(f"[{index}/{len(queries)}] {query['id']} success={int(result.success)} reads={result.reads} "
              f"answer={result.answer or '∅'} ({time.time() - started:.0f}s)", flush=True)
    traces_path.parent.mkdir(parents=True, exist_ok=True)
    traces_path.write_text("".join(json.dumps(record) + "\n" for record in records))
    summary = compare(records, router)
    print(json.dumps(summary, sort_keys=True))
    print(f"Traces frozen: {traces_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

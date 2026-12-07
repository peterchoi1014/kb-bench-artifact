#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Plan: python3 -m kb_bench.revision_run --plan --repo DIR --gold FILE
Check: python3 -m kb_bench.revision_run --self-test
Run only after approval: replace --plan with --freeze-commit SHA --output NEW_DIR.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Final, TextIO, override

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kb_bench.agent_bench import BM25RouterPolicy, ManifestWorld, OraclePolicy, run_episode
from kb_bench.agent_llm_v2 import run_llm_episode_v2
from kb_bench.agent_llm_v3 import load_backend_trapi
from kb_bench import revision_nfcorpus
from kb_bench.revision_data import CorpusInputError, Json, Query, load_code_corpus, make_corpus
from kb_bench.revision_matrix import (DOCUMENT_METRIC, PROMPT, REQUEST_RESERVE, SDK_TIMEOUT, SERVED_MODEL,
                                      SUITES, Arguments, Cell, Prepared, StudyError, build_matrix, cohorts,
                                      digest, freeze, frozen_source, inventory, prompt_provenance, trapi_config)
from kb_bench.revision_world import PreparationTimes, build_world

ROOT: Final = Path(__file__).resolve().parents[1]
ROUTE_TOPK: Final = 3


class BudgetExhausted(StudyError):
    """The remaining approved capacity cannot cover the next complete call."""


@dataclass(frozen=True, slots=True)
class RequestBudget:
    ceiling: int
    stats: dict[str, int | str | None]

    @property
    def used(self) -> int:
        used = self.stats.get("api_requests", 0)
        if type(used) is not int or not 0 <= used <= self.ceiling:
            raise StudyError("invalid backend request counter")
        return used

    def reserve(self) -> None:
        """Before the synchronous probe or completion, hold capacity for all wrapper retries."""
        if self.used + REQUEST_RESERVE > self.ceiling:
            raise BudgetExhausted(f"{self.used}/{self.ceiling} requests used; need {REQUEST_RESERVE} free")

    def snapshot(self) -> dict[str, Json]:
        return {key: value for key, value in self.stats.items()}


class StableOracle(OraclePolicy):
    @override
    def reset(self, query: str, gold_hint: set[str] | None = None) -> None:
        """Choose the lexicographically first gold path; the scorer still receives all gold."""
        target = min(gold_hint) if gold_hint else None
        self.gold: set[str] = {target} if target is not None else set()
        self.gold_shard: str | None = self.world.labels.get(target) if target is not None else None


def emit(handle: TextIO, row: Mapping[str, Json]) -> None:
    _ = handle.write(json.dumps(dict(row), ensure_ascii=False, allow_nan=False) + "\n")
    handle.flush()


def receipt(output: Path, payload: Mapping[str, Json]) -> None:
    pending = output / "receipt.tmp"
    _ = pending.write_text(json.dumps(dict(payload), ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    _ = pending.replace(output / "receipt.json")


@dataclass(frozen=True, slots=True)
class Episode:
    cell: Cell
    query: Query
    policy: BM25RouterPolicy | OraclePolicy | None
    complete: Callable[[str], str] | None


def score(episode: Episode, world: ManifestWorld) -> dict[str, Json]:
    cell, query = episode.cell, episode.query
    gold = set(query.relevant)
    if episode.complete is None:
        if episode.policy is None:
            raise StudyError("missing deterministic policy")
        result = run_episode(world, episode.policy, query.text, gold, cell.reads, query.qid)
        diagnostics: dict[str, Json] = {}
    else:
        llm = run_llm_episode_v2(world, episode.complete, query.text, gold, cell.reads,
                                 query.qid, show_all=cell.visibility == "complete")
        result = llm.result
        diagnostics = {"parse_failures": llm.parse_failures, "model_calls": llm.model_calls,
                       "no_op_steps": llm.no_op_steps}
    targets = {f"READ_SHARD({world.labels[path]})" for path in gold}
    rpages = sum(cost for action, cost, _, _ in result.trace if action == "READ_ROUTER")
    mono = cell.world.mode == "monolithic"
    return {**diagnostics, "success": result.success, "reads": result.reads,
            "answer": result.answer, "n_steps": result.n_steps,
            "trace": [[action, cost, reads, note] for action, cost, reads, note in result.trace],
            "router_pages_read": 0 if mono else rpages, "flat_pages_read": rpages if mono else 0,
            "relevant_shard_read": None if mono else any(cost and action in targets
                                                        for action, cost, _, _ in result.trace)}


def run(output: Path, prepared: Prepared, budget: RequestBudget | None) -> None:
    """Write an intent before setup and record incomplete attempts even on interruption."""
    common = prepared.config
    if (common["backend"] == "trapi") != (budget is not None):
        raise StudyError("TrAPI execution requires its own approved request budget")
    output.mkdir()
    receipt(output, {**common, "status": "incomplete"})
    phase = "backend_setup"
    probe_requests: int | None = None
    backend_seconds: float | None = None
    model: dict[str, Json] = {}
    completed = 0
    try:
        start = perf_counter()
        complete: Callable[[str], str] | None = None
        if budget is not None:
            try:
                budget.reserve()
                loaded = load_backend_trapi(request_stats=budget.stats, sdk_max_retries=0, sdk_timeout=SDK_TIMEOUT,
                                            system_prompt=prepared.system_prompt_override)
            finally:
                probe_requests = budget.used
                backend_seconds = perf_counter() - start
            complete = loaded.complete
            model = {"id": loaded.model_id, "served_revision": loaded.revision}
            if loaded.revision != SERVED_MODEL:
                raise StudyError(f"unverified served model: {loaded.revision!r}; expected {SERVED_MODEL}")
        with (output / "events.jsonl").open("x", encoding="utf-8") as events:
            for cell in prepared.matrix.cells:
                phase = "world_setup"
                start = perf_counter()
                preparation_times: PreparationTimes = {}
                world = build_world(prepared.groups[cell.documents], cell.world, preparation_times)
                built = perf_counter()
                mono = cell.world.mode == "monolithic"
                policy = (None if complete is not None else StableOracle(world, mono)
                          if common["backend"] == "oracle" else
                          BM25RouterPolicy(world, mono, route_topk=ROUTE_TOPK, router=world.shard_router))
                emit(events, {"event": "world", "cell_id": cell.cell_id,
                              "world_seconds": built - start, "policy_setup_seconds": perf_counter() - built,
                              "preparation_seconds": {key: value for key, value in preparation_times.items()},
                              "router_bytes": 0 if mono else world.router_bytes, "flat_bytes": world.flat_doc.total_bytes,
                              "router_pages": 0 if mono else world.router_pages, "flat_pages": world.flat_pages(),
                              "shard_bytes": {k: v for k, v in world.manifest.shard_bytes.items()} if not mono else {},
                              "shard_sizes": {k: len(v) for k, v in world.manifest.shard_files.items()} if not mono else {},
                              "description_bytes": {k: len(v.encode()) for k, v in world.shard_descriptors.items()}})
                for query in prepared.corpus.queries:
                    phase = "episode"
                    key: dict[str, Json] = {"cell_id": cell.cell_id, "qid": query.qid,
                                            "visibility": cell.visibility}
                    start = perf_counter()
                    emit(events, {"event": "started", **key})

                    def invoke(prompt: str) -> str:
                        if budget is None or complete is None:
                            raise StudyError("missing guarded backend")
                        budget.reserve()
                        data = prompt.encode()
                        emit(events, {"event": "completion_started", **key, "api_requests_before": budget.used,
                                      "prompt_sha256": digest(data), "prompt_bytes": len(data)})
                        reply = complete(prompt)
                        emit(events, {"event": "completion_returned", **key, "reply": reply,
                                      "api_requests_after": budget.used})
                        return reply

                    try:
                        result = score(Episode(cell, query, policy, invoke if complete is not None else None), world)
                    except BaseException as error:  # noqa: BROAD_EXCEPT_OK — persist the attempted query, then re-raise.
                        emit(events, {"event": "failed", **key, "error_type": type(error).__name__,
                                      "seconds": perf_counter() - start})
                        raise
                    emit(events, {"event": "finished", **key, **result, "seconds": perf_counter() - start})
                    completed += 1
    except BaseException as error:  # noqa: BROAD_EXCEPT_OK — receipt boundary; never convert errors to scores.
        status = "budget_exhausted" if isinstance(error, BudgetExhausted) else (
            "interrupted" if isinstance(error, KeyboardInterrupt) else "failed")
        receipt(output, {**common, "status": status, "phase": phase, "error_type": type(error).__name__,
                         "error_detail": str(error),
                         "backend_stats": budget.snapshot() if budget else {}, "probe_requests": probe_requests,
                         "backend_seconds": backend_seconds, "episodes_completed": completed, "model": model})
        raise
    receipt(output, {**common, "status": "complete", "episodes_completed": completed, "model": model,
                     "backend_stats": budget.snapshot() if budget else {}, "probe_requests": probe_requests,
                     "backend_seconds": backend_seconds})


def prepare(args: Arguments) -> Prepared:
    source = args.nfcorpus or args.repo
    gold = args.gold
    if source is None or gold is None:
        raise StudyError("supply --gold and exactly one of --repo or --nfcorpus")
    nf = args.nfcorpus is not None
    api = args.backend == "trapi"
    suites = tuple(dict.fromkeys(args.suite or (["unstructured"] if nf else
                                 list(SUITES[:4] if api else SUITES[:3]))))
    if ("unstructured" in suites and (not nf or len(suites) != 1)) or (nf and suites != ("unstructured",)):
        raise StudyError("unstructured requires --nfcorpus; code suites require --repo")
    if "visibility" in suites and not api:
        raise StudyError("visibility diagnoses model prompt rendering and requires --backend trapi")
    containers = set(args.containers if args.containers is not None else [source.resolve().name])
    prompt_override, prompt_hashes = prompt_provenance(ROOT, nf)
    hashes: dict[str, str] = {}
    pin: str | None = None
    if not args.plan:
        if args.freeze_commit is None or args.output is None or args.output.exists():
            raise StudyError("real execution requires --freeze-commit and a new --output directory")
        if api and (args.max_api_requests is None or args.max_api_requests < REQUEST_RESERVE):
            raise StudyError(f"TrAPI requires explicit --max-api-requests >= {REQUEST_RESERVE}")
        hashes = freeze(ROOT, args.freeze_commit, gold)
        if not nf and hashes[PROMPT] != prompt_hashes["system_prompt_sha256"]:
            raise StudyError("frozen prompt artifact differs from the v2 system prompt")
        pin = frozen_source(source, gold, nf)
    start = None if args.plan else perf_counter()
    corpus = (make_corpus("nfcorpus-beir", revision_nfcorpus.load_documents(source), gold) if nf else
              load_code_corpus(source.resolve(), gold, containers))
    load_seconds = None if start is None else perf_counter() - start
    matrix = build_matrix(suites)
    groups = cohorts(corpus, matrix)
    return Prepared(corpus, matrix, groups, {
        **inventory(corpus, matrix, groups), "schema": 1, "backend": args.backend, "freeze_commit": args.freeze_commit,
        "source": str(source.resolve()), "source_pin": pin, "gold": str(gold.resolve()),
        "study_sha256": {k: v for k, v in hashes.items()}, **prompt_hashes,
        "containers": [prefix for prefix in sorted(containers)], "source_loading_seconds": load_seconds,
        "success_metric": DOCUMENT_METRIC if nf else "single_answer_success", "suites": [suite for suite in suites],
        "route_topk": ROUTE_TOPK, "oracle_target": "first sorted judged path", "deterministic_max_steps": "8*R+16",
        "max_api_requests": args.max_api_requests, "trapi": trapi_config() if api else None,
        "machine": platform.node(), "python": platform.python_version(), "cache_state": "OS cache uncontrolled",
    }, prompt_override)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    _ = mode.add_argument("--plan", action="store_true")
    _ = mode.add_argument("--self-test", action="store_true")
    source = parser.add_mutually_exclusive_group()
    _ = source.add_argument("--repo", type=Path)
    _ = source.add_argument("--nfcorpus", type=Path)
    _ = parser.add_argument("--gold", type=Path)
    _ = parser.add_argument("--suite", choices=SUITES, action="append")
    _ = parser.add_argument("--backend", choices=("lexical", "oracle", "trapi"), default="lexical")
    _ = parser.add_argument("--containers", action="append", help="native container prefix; repeatable")
    _ = parser.add_argument("--freeze-commit")
    _ = parser.add_argument("--output", type=Path)
    _ = parser.add_argument("--max-api-requests", type=int)
    args = parser.parse_args(namespace=Arguments())
    if args.self_test:
        result = subprocess.run((sys.executable, "-m", "kb_bench.revision_run_checks"), cwd=ROOT, check=False)
        raise SystemExit(result.returncode)
    try:
        prepared = prepare(args)
        if args.plan:
            print(json.dumps(prepared.config, indent=2, allow_nan=False))
            return
        budget = RequestBudget(args.max_api_requests, {}) if args.max_api_requests is not None and args.backend == "trapi" else None
        if args.output is not None:
            run(args.output, prepared, budget)
    except (StudyError, CorpusInputError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

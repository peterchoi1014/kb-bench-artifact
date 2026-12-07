#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Fixture contracts; run revision_run_checks.py --self-test."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kb_bench import revision_run as runner
from kb_bench import agent_llm_v3 as trapi
from kb_bench import revision_nfcorpus
from kb_bench.agent_llm import Backend
from kb_bench.codebase_bench import CodeFile
from kb_bench.revision_analysis import analyze
from kb_bench.revision_data import Corpus, Json, Query, decode_json
from kb_bench.revision_matrix import (PROMPT, REQUEST_RESERVE, SERVED_MODEL, Cell,
                              Contrast, Matrix, Prepared, StudyError, cohorts, inventory)
from kb_bench.revision_matrix_checks import check_cohorts, check_freeze, fixture
from kb_bench.revision_world import Condition, build_world


def prepared(corpus: Corpus, matrix: Matrix, backend: str) -> Prepared:
    groups = cohorts(corpus, matrix)
    return Prepared(corpus, matrix, groups, {**inventory(corpus, matrix, groups),
                                            "schema": 1, "backend": backend})


def read_receipt(path: Path) -> dict[str, Json]:
    row = decode_json((path / "receipt.json").read_text())
    assert isinstance(row, dict)
    return row


def check_request_exhaustion(root: Path) -> None:
    condition = Cell(Condition("monolithic", "native", 0, "names", None))
    study = prepared(fixture(1, (Query("q1", "needle", ("fixture/f0000.py",)),)),
                     Matrix((condition,), ()), "trapi")
    for failure in ("probe", "budget", "interrupt"):
        budget = runner.RequestBudget(REQUEST_RESERVE + 5, {})

        def fake_loader(*, request_stats: dict[str, int | str | None],
                        sdk_max_retries: int, sdk_timeout: float, system_prompt: str | None) -> Backend:
            assert sdk_max_retries == 0 and sdk_timeout > 0 and system_prompt is None
            request_stats.update(api_requests=3, retries=2)
            if failure == "probe":
                raise SystemExit("fixture probe failure")

            def complete(prompt: str) -> str:
                assert "needle" in prompt
                assert request_stats["api_requests"] == 3, "called again despite insufficient retry reserve"
                request_stats.update(api_requests=3 + REQUEST_RESERVE, retries=1 + REQUEST_RESERVE)
                if failure == "interrupt":
                    raise KeyboardInterrupt
                return "READ_ROUTER"

            return Backend("offline", SERVED_MODEL, complete, {})

        output = root / failure
        with patch.object(runner, "load_backend_trapi", side_effect=fake_loader):
            try:
                runner.run(output, study, budget)
            except (SystemExit, runner.BudgetExhausted, KeyboardInterrupt):
                pass
            else:
                raise AssertionError("unsuccessful execution reported success")
        state = read_receipt(output)
        assert state["probe_requests"] == 3 and state["episodes_completed"] == 0
        if failure == "probe":
            assert state["status"] == "failed" and state["phase"] == "backend_setup"
            assert state["backend_stats"] == {"api_requests": 3, "retries": 2}
        else:
            assert state["status"] == ("budget_exhausted" if failure == "budget" else "interrupted")
            assert budget.used == REQUEST_RESERVE + 3
            rows = [decode_json(line) for line in (output / "events.jsonl").read_text().splitlines()]
            last = rows[-1]
            assert isinstance(last, dict) and (last["event"], last["qid"], last["visibility"],
                                               last["error_type"]) == ("failed", "q1", "complete", state["error_type"])


def check_paired_misses_and_alignment(root: Path) -> None:
    corpus = fixture(2, (Query("z", "needle", ("fixture/f0000.py",)),
                         Query("a", "ordinary", ("fixture/f0001.py",))))
    mono = Cell(Condition("monolithic", "native", 0, "names", None))
    # Shard labels do not contain any query tokens: manifest-matched router misses both.
    shard = Cell(Condition("sharded", "native", 0, "names", None))
    design = Matrix((mono, shard), (Contrast("fixture", shard.cell_id, mono.cell_id),))
    output = root / "paired"
    runner.run(output, prepared(corpus, design, "lexical"), None)
    comparisons = analyze(output)["paired"]
    assert isinstance(comparisons, list) and len(comparisons) == 1
    pair = comparisons[0]
    assert isinstance(pair, dict) and pair["reference_only_success"] == 2
    for metric in ("success_diff", "reads_diff"):
        result = pair[metric]
        assert isinstance(result, dict) and (result["point"], result["n"]) == (-1.0, 2)
    trace = output / "events.jsonl"
    lines = trace.read_text().splitlines()
    for variant, message in (
        ([line for line in lines if '"qid": "a"' not in line], "partial or mismatched query grid"),
        ([line.replace('"qid": "a"', '"qid": "wrong"') for line in lines], "unmatched query"),
    ):
        _ = trace.write_text("\n".join(variant) + "\n")
        try:
            _ = analyze(output)
        except StudyError as error:
            assert message in str(error), error
        else:
            raise AssertionError("mismatched queries were analyzed")


def check_neutral_trapi_boundary(root: Path) -> None:
    prompt = revision_nfcorpus.SYSTEM_PROMPT
    files = (CodeFile("MED-X", "first", 10, "docs"), CodeFile("MED-Y", "second", 10, "docs"))
    corpus = Corpus("synthetic-nf", files, (Query("q", "fixture", ("MED-X", "MED-Y")),), "s", "g")
    cell = Cell(Condition("monolithic", "native", 0, "names", None))
    plan = prepared(corpus, Matrix((cell,), ()), "trapi")
    output = root / "neutral"
    replies = [SimpleNamespace(model=SERVED_MODEL, choices=[SimpleNamespace(message=SimpleNamespace(content=text))])
               for text in ("READ_ROUTER", "READ_ROUTER", "ANSWER MED-Y", "READ_ROUTER")]
    create = Mock(side_effect=replies)
    client = Mock(return_value=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    transport = Mock()
    errors = dict.fromkeys(("APIConnectionError", "APITimeoutError", "InternalServerError", "RateLimitError",
                            "APIStatusError", "NotFoundError", "AuthenticationError", "PermissionDeniedError"),
                           RuntimeError)
    sdk = SimpleNamespace(AzureOpenAI=client, DefaultHttpxClient=transport, DEFAULT_MAX_RETRIES=2,
                          NOT_GIVEN=None, **errors)
    azure = SimpleNamespace(AzureCliCredential=Mock(), get_bearer_token_provider=Mock())
    with patch.dict(sys.modules, {"openai": sdk, "azure.identity": azure}), patch.object(
        trapi, "load_frozen_prompt", return_value="historical fixture prompt"
    ):
        runner.run(output, Prepared(corpus, plan.matrix, plan.groups, plan.config, prompt),
                   runner.RequestBudget(100, {}))
        _ = trapi.load_backend_trapi()
        create.side_effect = RuntimeError("offline authentication failure")
        failed_stats: dict[str, int | str | None] = {}
        try:
            _ = trapi.load_backend_trapi(request_stats=failed_stats)
        except SystemExit:
            assert failed_stats["api_requests"] == 1
        else:
            raise AssertionError("failed probe returned a backend")
    assert [call.kwargs["messages"][0]["content"] for call in create.call_args_list] == [
        prompt, prompt, prompt, "historical fixture prompt", "historical fixture prompt",
    ]
    assert [call.kwargs["max_retries"] for call in client.call_args_list] == [0, 2, 2]
    transport.assert_called_once_with(follow_redirects=False)
    assert read_receipt(output)["probe_requests"] == 1
    last = decode_json((output / "events.jsonl").read_text().splitlines()[-1])
    assert isinstance(last, dict) and (last["success"], last["answer"]) == (True, "MED-Y")


def check_visibility() -> None:
    corpus = fixture(90, (Query("q1", "late target", ("fixture/f0089.py",)),))
    native = Cell(Condition("sharded", "native", 0, "names", None))
    world = build_world(corpus.files, native.world)

    def choose(prompt: str) -> str:
        if "- fixture/f0089.py —" in prompt:
            return "ANSWER fixture/f0089.py"
        return "READ_SHARD shard-0089" if "- shard-0089 (1 files)" in prompt else "READ_ROUTER"

    for visibility in ("legacy", "complete"):
        cell = Cell(native.world, visibility=visibility)
        result = runner.score(runner.Episode(cell, corpus.queries[0], None, choose), world)
        assert result["success"] is (visibility == "complete")  # Legacy loses paid row 90.


def check_cli_plan(root: Path) -> None:
    code = root / "code-fixture"
    code.mkdir()
    for i in range(1025):
        _ = (code / f"f{i:04}.py").touch()
    nf = root / "nf-fixture"
    nf.mkdir()
    _ = (nf / "corpus.jsonl").write_text("\n".join(
        json.dumps({"_id": f"MED-{i:04}", "title": "Synthetic", "text": "No external data"})
        for i in range(100)))
    output = root / "must-not-be-created"
    cli = (sys.executable, "-I", "-S", str(runner.ROOT / "kb_bench/revision_run.py"))
    for option, source, target, backend, expected in (
        ("--repo", code, "f0000.py", "lexical", 43), ("--repo", code, "f0000.py", "trapi", 49),
        ("--nfcorpus", nf, "MED-0000", "oracle", 4), ("--nfcorpus", nf, "MED-0000", "trapi", 4),
    ):
        gold = root / "fixture-gold.json"
        _ = gold.write_text(json.dumps({"queries": [{"id": "q1", "query": "fixture", "relevant": [target]}]}))
        args = (option, str(source), "--gold", str(gold), "--backend", backend, "--output", str(output))
        result = subprocess.run((*cli, "--plan", *args), capture_output=True, check=True, text=True, timeout=15)
        plan = decode_json(result.stdout)
        assert isinstance(plan, dict) and plan["episodes_planned"] == expected
        assert plan["system_prompt_source"] == ("kb_bench/revision_nfcorpus.py" if option == "--nfcorpus" else PROMPT)
        assert plan["source_loading_seconds"] is None, "planning must not emit measurement timings"
        assert "episodes_completed" not in plan and not output.exists()
    denied = subprocess.run((*cli, *args), capture_output=True, check=False, text=True, timeout=15)
    assert denied.returncode == 1 and "--freeze-commit" in denied.stderr and not output.exists()


def self_test() -> None:
    with TemporaryDirectory(prefix="revision-run-fixtures-") as directory:
        root = Path(directory).resolve()
        for check in (check_freeze, check_request_exhaustion, check_paired_misses_and_alignment,
                      check_neutral_trapi_boundary, check_cli_plan):
            check(root)
            print(f"PASS {check.__name__}")
    check_visibility()
    print("PASS check_visibility")
    check_cohorts()
    print("PASS check_cohorts")


if __name__ == "__main__":
    match sys.argv[1:]:
        case [] | ["--self-test"]:
            self_test()
        case ["--check", "matrix"]:
            check_cohorts()
            print("PASS revision_matrix: nested cohorts and flat-order contrasts")
        case ["--check", "analysis"]:
            with TemporaryDirectory(prefix="revision-analysis-check-") as directory:
                check_paired_misses_and_alignment(Path(directory))
            print("PASS revision_analysis: paired misses and complete query grids")
        case _:
            raise SystemExit("usage: revision_run_checks.py --self-test")

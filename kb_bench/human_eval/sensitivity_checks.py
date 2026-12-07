"""Contracts for archived agent_bench compact localization evidence."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final, TypeAlias

from kb_bench.human_eval.study import Gold, JsonValue, Query, StudyInputError

JsonRow: TypeAlias = dict[str, JsonValue]
EXHAUSTED: Final = "budget exhausted; no read possible"
ACTION: Final = re.compile(r"(READ_SHARD|OPEN_FILE|ANSWER)(?:\((.*)\))?")
PAGE: Final = r" page ([1-9][0-9]*)/([1-9][0-9]*): ([0-9]+) "


def _unique_json(pairs: list[tuple[str, JsonValue]]) -> JsonRow:
    row: JsonRow = dict(pairs)
    if len(row) != len(pairs):
        raise StudyInputError("duplicate JSON key")
    return row


def _nonfinite(token: str) -> JsonValue:
    raise StudyInputError(f"invalid JSON number: {token}")


def _decoder() -> Callable[[str | bytes], JsonValue]:
    return partial(json.loads, object_pairs_hook=_unique_json, parse_constant=_nonfinite)


_decode: Final = _decoder()


def json_row(text: str | bytes) -> JsonRow:
    return require_row(_decode(text))


def require_row(value: JsonValue) -> JsonRow:
    if not isinstance(value, dict):
        raise StudyInputError("expected a JSON object")
    return value


def integer(value: JsonValue, field: str, *, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise StudyInputError(f"{field} must be an integer >= {minimum}")
    return value


def text_field(row: JsonRow, field: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise StudyInputError(f"missing or invalid {field}")
    return value


def relative_path(path: str) -> bool:
    return (path.isprintable() and path == path.strip() and "\\" not in path and ":" not in path
            and all(part not in {"", ".", ".."} for part in path.split("/")))


@dataclass(frozen=True, slots=True)
class Group:
    model: str
    revision: str
    manifest_style: str
    mode: str
    budget: int
    run_index: int | None

    @classmethod
    def parse(cls, row: JsonRow) -> Group:
        mode = text_field(row, "mode")
        if mode != "monolithic" and not (mode.startswith("sharded:") and mode[8:]):
            raise StudyInputError(f"unsupported localization mode: {mode!r}")
        return cls(text_field(row, "model"), text_field(row, "revision"),
                   text_field(row, "manifest_style"), mode,
                   integer(row.get("budget"), "budget", minimum=1),
                   integer(row["run_index"], "run_index", minimum=1) if "run_index" in row else None)


@dataclass(frozen=True, slots=True)
class Step:
    kind: str
    arg: str | None
    note: str
    cost: int
    reads_after: int

    @classmethod
    def parse(cls, value: JsonValue) -> Step:
        if not isinstance(value, list) or len(value) != 4:
            raise StudyInputError("expected [action, cost, reads_after, note] in compact trace")
        action, cost, reads_after, note = value
        if not isinstance(action, str) or not isinstance(note, str) or not note:
            raise StudyInputError("malformed action or missing evidence note")
        if action == "READ_ROUTER":
            kind, arg = action, None
        elif match := ACTION.fullmatch(action):
            kind, arg = match[1], match[2]
        else:
            raise StudyInputError(f"unsupported compact action: {action!r}")
        return cls(kind, arg, note, integer(cost, "step cost"), integer(reads_after, "reads_after"))

    def discovery(self, *, mono: bool) -> int:
        """Check read-note/cost agreement and return the visible-file count witness."""
        if self.kind == "OPEN_FILE":
            if self.arg and relative_path(self.arg) and self.note.startswith(f"opened {self.arg}: "):
                if self.cost > 0:
                    return 1
            elif self.cost == 0 and self.note == f"no such file '{self.arg}'":
                return 0
        elif self.kind == "READ_SHARD" and mono:
            if self.cost == 0 and self.note == "no shards in monolithic mode":
                return 0
        else:
            if self.kind == "READ_ROUTER":
                prefix = "flat manifest" if mono else "router"
                no_ops = {f"EOF: {prefix} fully read"}
            else:
                prefix = f"shard {self.arg}"
                no_ops = {f"EOF: {prefix} fully read", f"unknown shard '{self.arg}'"}
            router = self.kind == "READ_ROUTER" and not mono
            if self.cost == 0 and self.note in no_ops:
                return 0
            if self.cost == 1 and (page := re.fullmatch(
                    re.escape(prefix) + PAGE + ("shards" if router else "files") + " visible", self.note)):
                if int(page[1]) <= int(page[2]) and (self.kind == "READ_ROUTER" or self.arg):
                    return 0 if router else int(page[3])
        raise StudyInputError(f"malformed {self.kind} read cost or evidence note")


@dataclass(frozen=True, slots=True)
class Replay:
    answer: str
    grounded: bool
    within_budget: bool

    def hits(self, paths: frozenset[str]) -> bool:
        return self.grounded and self.within_budget and self.answer in paths


def replay(row: JsonRow, group: Group, query: Query) -> Replay:
    """Reconstruct eligibility from terminal environment evidence and the full cost ledger."""
    answer, reads, trace = row.get("answer"), row.get("reads"), row.get("trace")
    if not isinstance(answer, str) or (answer and not relative_path(answer)):
        raise StudyInputError("missing or malformed recorded answer")
    total = integer(reads, "reads")
    if not isinstance(trace, list) or not trace or integer(row.get("n_steps"), "n_steps") != len(trace):
        raise StudyInputError("missing or incomplete compact trace (n_steps)")
    used = 0
    could_discover_answer = opened_answer = terminal = grounded = note_success = False
    for raw in trace:
        if terminal:
            raise StudyInputError("steps follow a terminal action")
        step = Step.parse(raw)
        if step.reads_after != used + step.cost:
            raise StudyInputError("step cost and cumulative reads disagree")
        before, used = used, step.reads_after
        if step.kind == "ANSWER":
            terminal = True
            if step.cost or (step.arg or "") != answer:
                raise StudyInputError("terminal action disagrees with answer or free-answer cost")
            prefix = f"ANSWER {step.arg} -> "
            note_success = step.note == prefix + "SUCCESS"
            grounded = note_success or step.note == prefix + "miss"
            if not grounded and step.note != prefix + "miss (ungrounded)":
                raise StudyInputError("terminal ANSWER lacks scorer grounding/outcome evidence")
            if (grounded and (not answer or not could_discover_answer)) or (opened_answer and not grounded):
                raise StudyInputError("terminal grounding contradicts preceding discoveries")
            continue
        if step.note == EXHAUSTED:
            terminal = True
            if step.cost or before < group.budget or answer:
                raise StudyInputError("malformed budget exhaustion terminal")
            continue
        if before >= group.budget:
            raise StudyInputError("read attempted at exhausted budget without terminal evidence")
        if step.discovery(mono=group.mode == "monolithic"):
            opened_answer |= step.kind == "OPEN_FILE" and step.arg == answer
            could_discover_answer |= step.kind != "OPEN_FILE" or opened_answer
    if not terminal or used != total:
        raise StudyInputError("missing terminal action or final reads disagree with ledger")
    evidence = Replay(answer, grounded, used <= group.budget)
    success = row.get("success")
    if not isinstance(success, bool) or success != note_success or success != evidence.hits(query.relevant):
        raise StudyInputError("inconsistent original success, terminal note, or original gold")
    return evidence


def _fixture_episode(spec: JsonRow, query: Query, answer: str, trace: list[JsonValue]) -> JsonRow:
    last = trace[-1]
    assert isinstance(last, list)
    original: list[JsonValue] = [*sorted(query.relevant)]
    return {**spec, "policy": "llm", "qid": query.id, "query": query.prompt,
            "gold": original, "answer": answer, "n_steps": len(trace), "trace": trace,
            "reads": last[2], "success": last[3] == f"ANSWER {answer} -> SUCCESS"}


def self_test(evaluate: Callable[[Gold, Path], str]) -> None:
    """Run isolated fixture scenarios through the same file boundary as the CLI."""
    qids = ("gain", "ungrounded", "too-late", "empty", "outside")
    queries = tuple(Query(q, f"Question {q}?", frozenset({"author.py"})) for q in qids)
    gold = Gold("fixture/source", "0" * 40, queries)
    spec: JsonRow = {"model": "fixture-model", "revision": "fixture-revision",
                     "manifest_style": "descriptive", "mode": "monolithic", "budget": 1}
    page: list[JsonValue] = ["READ_ROUTER", 1, 1, "flat manifest page 1/2: 2 files visible"]
    gain: list[JsonValue] = ["ANSWER(alternate.py)", 0, 1, "ANSWER alternate.py -> miss"]
    episodes = [
        _fixture_episode(spec, queries[0], "alternate.py", [page, gain]),
        _fixture_episode(spec, queries[1], "alternate.py",
                         [["ANSWER(alternate.py)", 0, 0, "ANSWER alternate.py -> miss (ungrounded)"]]),
        _fixture_episode(spec, queries[2], "alternate.py",
                         [["OPEN_FILE(alternate.py)", 2, 2, "opened alternate.py: fixture"],
                          ["ANSWER(alternate.py)", 0, 2, "ANSWER alternate.py -> miss"]]),
        _fixture_episode(spec, queries[3], "author.py",
                         [page, ["ANSWER(author.py)", 0, 1, "ANSWER author.py -> SUCCESS"]]),
        _fixture_episode(spec, queries[4], "", [page, ["READ_ROUTER", 0, 1, EXHAUSTED]]),
    ]
    with TemporaryDirectory(prefix="sensitivity-fixture-") as tmp:
        root = Path(tmp)
        label_file = root / "SYNTHETIC-FIXTURE.csv"
        raw_index = b'{"file_to_shard":{"author.py":"root","alternate.py":"root"}}'
        _ = (root / "index.json").write_bytes(raw_index)
        labels = "id,query,answer_file_path\n" + "".join(
            f"{q.id},{q.prompt},{answer}\n" for q, answer in zip(
                queries, ("alternate.py;not-indexed.py", "alternate.py", "alternate.py",
                          "NO_RELEVANT_FILE", "not-indexed.py"), strict=True))
        _ = label_file.write_text(labels, encoding="utf-8")

        def install(rows: list[JsonRow], groups: list[JsonValue]) -> None:
            data = "".join(json.dumps(row) + "\n" for row in rows).encode()
            _ = (root / "trace.jsonl").write_bytes(data)
            _ = (root / "receipt.json").write_text(json.dumps({
                "trace_sha256": sha256(data).hexdigest(), "candidate_index_sha256": sha256(raw_index).hexdigest(),
                "source_repo": gold.repo, "source_commit": gold.commit,
                "source_evidence": "generated synthetic fixture", "groups": groups,
            }), encoding="utf-8")

        def rejected(diagnostic: str) -> None:
            try:
                _ = evaluate(gold, root)
            except StudyInputError as error:
                if diagnostic not in str(error):
                    raise AssertionError(f"expected {diagnostic!r}; got {error}") from error
            else:
                raise AssertionError(f"accepted invalid fixture: expected {diagnostic!r}")

        install(episodes, [spec])
        report = json_row(evaluate(gold, root))
        groups = report["groups"]
        assert isinstance(groups, list) and len(groups) == 1
        result = require_row(groups[0])
        assert report["labels_kind"] == "fixture" and report["fixture_only"] is True
        assert report["empty_label_qids"] == ["empty"]
        assert report["labels_outside_candidate_index"] == [
            {"qid": "gain", "path": "not-indexed.py"}, {"qid": "outside", "path": "not-indexed.py"},
        ]
        assert (result["n_queries"], result["original_successes"], result["alternate_successes"]) == (5, 1, 1)
        assert result["wrong_to_correct"] == ["gain"] and result["correct_to_wrong"] == ["empty"]
        assert result["delta"] == 0 and result["delta_ci95"] == [-0.6, 0.6]

        invalid: tuple[tuple[list[JsonRow], list[JsonValue], str], ...] = (
            (episodes[:-1], [spec], "missing QIDs outside"),
            (episodes, [spec, {**spec, "budget": 2}], "missing QIDs empty, gain"),
            ([*episodes, episodes[0]], [spec], "duplicate episode"),
            ([{**episodes[0], "success": True}, *episodes[1:]], [spec], "inconsistent original success"),
            ([{**episodes[0], "trace": [page, gain[:3] + ["miss"]]}, *episodes[1:]],
             [spec], "lacks scorer grounding"),
            ([{**episodes[0], "trace": [["READ_ROUTER", True, 1, page[3]], gain]}, *episodes[1:]],
             [spec], "step cost must be an integer"),
        )
        for rows, roster, diagnostic in invalid:
            install(rows, roster)
            rejected(diagnostic)
        install(episodes, [spec])
        _ = label_file.write_text(labels.replace("Question gain?", "Changed?"), encoding="utf-8")
        rejected("original query text changed")
    print("[ok] sensitivity self-test PASS (synthetic fixture only)")

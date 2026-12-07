"""Frozen query sets shared by the private scorer and the blind worksheet exporter."""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeAlias

HERE: Final = Path(__file__).resolve().parent
GOLD: Final = HERE.parent / "gold"
CORPORA: Final = ("react", "django", "kubernetes", "githubdocs", "hugodocs")
JsonValue: TypeAlias = "dict[str, JsonValue] | list[JsonValue] | str | int | float | bool | None"


class StudyInputError(ValueError):
    """A gold file or worksheet violates the study's input contract."""


@dataclass(frozen=True, slots=True)
class Query:
    id: str
    prompt: str
    relevant: frozenset[str]


@dataclass(frozen=True, slots=True)
class Gold:
    repo: str
    commit: str
    queries: tuple[Query, ...]


def _json_decoder() -> Callable[[str], JsonValue]:
    """Standard decoding with no hooks yields built-in JSON values."""
    return json.loads


_decode_json: Final = _json_decoder()


def load_gold(corpus: str, *, multi: bool) -> Gold:
    """Read the selected, committed gold file without changing it."""
    suffix = "" if corpus == "react" else f"_{corpus}"
    kind = "_multitarget" if multi else ""
    path = GOLD / f"codebase{kind}_queries{suffix}.json"
    data = _decode_json(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise StudyInputError(f"{path}: expected a gold object")
    repo, commit, rows = data.get("repo"), data.get("commit"), data.get("queries")
    if not isinstance(repo, str) or not isinstance(commit, str) or not isinstance(rows, list) or not rows:
        raise StudyInputError(f"{path}: expected source pin and nonempty queries")
    queries: list[Query] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise StudyInputError(f"{path}: expected a query object")
        qid, prompt, raw_paths = row.get("id"), row.get("query"), row.get("relevant")
        if not isinstance(qid, str) or not qid or qid != qid.strip() or qid in seen:
            raise StudyInputError(f"{path}: missing, invalid, or duplicate query ID {qid!r}")
        if not isinstance(prompt, str) or not prompt.strip():
            raise StudyInputError(f"{path}: empty or invalid query text for {qid}")
        if not isinstance(raw_paths, list):
            raise StudyInputError(f"{path}: expected author file paths for {qid}")
        relevant = frozenset(value for value in raw_paths if isinstance(value, str) and value.strip())
        if (len(relevant) != len(raw_paths)
                or (len(relevant) < 2 if multi else len(relevant) != 1)):
            raise StudyInputError(f"{path}: invalid author file set for {qid}")
        seen.add(qid)
        queries.append(Query(qid, prompt, relevant))
    return Gold(repo, commit, tuple(queries))

#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Validated corpus inputs for the prospective EDBT revision experiments.

Run: python3 kb_bench/revision_data.py --self-test
The original gold files are read-only inputs. No query is silently dropped.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final, TypeAlias

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kb_bench.codebase_bench import CodeFile, load_repo

Json: TypeAlias = (
    str | int | float | bool | None | list["Json"] | dict[str, "Json"]
)


def _json_decoder() -> Callable[[str], Json]:
    """Expose the built-in decoder's JSON-only output contract."""
    return json.loads


decode_json: Final = _json_decoder()


@dataclass(frozen=True, slots=True)
class CorpusInputError(Exception):
    """An input violates the frozen corpus/query contract."""

    reason: str

@dataclass(frozen=True, slots=True)
class Query:
    qid: str
    text: str
    relevant: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Corpus:
    name: str
    files: tuple[CodeFile, ...]
    queries: tuple[Query, ...]
    source_digest: str
    gold_digest: str


def load_queries(path: Path) -> tuple[Query, ...]:
    """Parse frozen gold, preserving every query and all of its targets."""
    raw = decode_json(path.read_text(encoding="utf-8"))
    match raw:
        case {"queries": list() as rows}:
            pass
        case _:
            raise CorpusInputError(f"{path}: expected an object with queries")
    queries: list[Query] = []
    seen: set[str] = set()
    for row in rows:
        match row:
            case {"id": str() as qid, "query": str() as text,
                  "relevant": list() as targets}:
                pass
            case _:
                raise CorpusInputError(f"{path}: malformed query record")
        if not qid or qid in seen or not text.strip():
            raise CorpusInputError(f"{path}: empty or duplicate query ID {qid!r}")
        relevant: list[str] = []
        for target in targets:
            match target:
                case str() as target_path:
                    if not target_path or target_path in relevant:
                        raise CorpusInputError(f"{qid}: empty or repeated target")
                    relevant.append(target_path)
                case _:
                    raise CorpusInputError(f"{qid}: target must be a path string")
        if not relevant:
            raise CorpusInputError(f"{qid}: empty relevant set")
        queries.append(Query(qid, text, tuple(relevant)))
        seen.add(qid)
    if not queries:
        raise CorpusInputError(f"{path}: no queries")
    return tuple(queries)


def make_corpus(
    name: str, files: tuple[CodeFile, ...], gold_path: Path
) -> Corpus:
    """Require complete target coverage and hash the exact exposed corpus."""
    if not files:
        raise CorpusInputError(f"{name}: no documents")
    paths = {file.path for file in files}
    if len(paths) != len(files):
        raise CorpusInputError(f"{name}: duplicate document paths")
    queries = load_queries(gold_path)
    missing = {
        query.qid: sorted(set(query.relevant) - paths)
        for query in queries
        if not set(query.relevant).issubset(paths)
    }
    if missing:
        raise CorpusInputError(f"{name}: gold targets absent from corpus: {missing}")
    material = [
        (file.path, file.summary, file.size_bytes, file.shard)
        for file in sorted(files, key=lambda item: item.path)
    ]
    source_digest = hashlib.sha256(
        json.dumps(material, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    return Corpus(
        name, files, queries, source_digest,
        hashlib.sha256(gold_path.read_bytes()).hexdigest(),
    )


def load_code_corpus(
    repo: Path, gold_path: Path, containers: set[str]
) -> Corpus:
    """Use the original corpus loader with stricter all-target coverage."""
    return make_corpus(
        repo.name, tuple(load_repo(repo, containers)), gold_path
    )


def self_test() -> None:
    """Guard multi-target preservation, coverage, and unique query identity."""
    with TemporaryDirectory(prefix="revision-data-test-") as directory:
        gold = Path(directory) / "fixture.json"
        fixture = {
            "queries": [
                {"id": "q1", "query": "both files", "relevant": ["a.py", "b.py"]},
                {"id": "q2", "query": "second file", "relevant": ["b.py"]},
            ]
        }
        _ = gold.write_text(json.dumps(fixture), encoding="utf-8")
        files = (
            CodeFile("a.py", "first", 12, "one"),
            CodeFile("b.py", "second", 17, "two"),
        )
        corpus = make_corpus("fixture", files, gold)
        assert corpus.queries == (
            Query("q1", "both files", ("a.py", "b.py")),
            Query("q2", "second file", ("b.py",)),
        )
        assert corpus.gold_digest == hashlib.sha256(gold.read_bytes()).hexdigest()
        try:
            _ = make_corpus("fixture", files[:1], gold)
        except CorpusInputError as error:
            assert "b.py" in error.reason and "q1" in error.reason
        else:
            raise AssertionError("partial gold coverage was silently accepted")
        fixture["queries"][1]["id"] = "q1"
        _ = gold.write_text(json.dumps(fixture), encoding="utf-8")
        try:
            _ = load_queries(gold)
        except CorpusInputError as error:
            assert "duplicate" in error.reason
        else:
            raise AssertionError("duplicate query IDs were accepted")
        changed = (
            CodeFile("a.py", "changed summary", 12, "one"),
            files[1],
        )
        fixture["queries"][1]["id"] = "q2"
        _ = gold.write_text(json.dumps(fixture), encoding="utf-8")
        assert make_corpus("fixture", changed, gold).source_digest != corpus.source_digest
    print("PASS revision_data: complete gold, unique IDs, multi-target preservation")


if __name__ == "__main__":
    if sys.argv[1:] != ["--self-test"]:
        raise SystemExit("usage: revision_data.py --self-test")
    self_test()

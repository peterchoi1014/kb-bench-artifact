#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Freeze and cohort contracts; run revision_matrix_checks.py --self-test."""

from __future__ import annotations

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kb_bench.codebase_bench import CodeFile
from kb_bench.revision_data import Corpus, Query
from kb_bench.revision_matrix import PROTOCOL, STUDY_FILES, StudyError, build_matrix, cohorts, digest, freeze


def fixture(size: int, queries: tuple[Query, ...]) -> Corpus:
    files = tuple(
        CodeFile(f"fixture/f{i:04}.py", "needle" if i == 0 else "ordinary", 10, f"shard-{i:04}")
        for i in range(size)
    )
    return Corpus("synthetic", files, queries, "synthetic-source", "synthetic-gold")


def check_freeze(root: Path) -> None:
    gold = root / "gold.json"
    blobs = dict.fromkeys((*STUDY_FILES, gold.name), b"frozen fixture bytes")
    for path, data in blobs.items():
        file = root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        _ = file.write_bytes(data)
    sha = "a" * 40

    def fake_git(worktree: Path, *args: str) -> bytes:
        assert worktree == root
        match args:
            case ("rev-parse", "--verify", ref) if ref == f"{sha}^{{commit}}":
                return sha.encode() + b"\n"
            case ("cat-file", "blob", ref) if ref.startswith(sha + ":"):
                name = ref.split(":", 1)[1]
                if name in blobs:
                    return blobs[name]
                raise StudyError("missing committed blob")
            case ("diff", "--cached", "--quiet", *_):
                return b""
            case _:
                raise AssertionError(args)

    with patch("kb_bench.revision_matrix.git", side_effect=fake_git):
        assert freeze(root, sha, gold)[gold.name] == digest(b"frozen fixture bytes")
        study = "kb_bench/revision_analysis.py"
        _ = (root / study).write_bytes(b"edited")
        try:
            _ = freeze(root, sha, gold)
        except StudyError as error:
            assert study in str(error) and "working bytes differ" in str(error)
        else:
            raise AssertionError("dirty study code accepted")
        _ = (root / study).write_bytes(blobs.pop(study))
        try:
            _ = freeze(root, sha, gold)
        except StudyError as error:
            assert "missing committed blob" in str(error)
        else:
            raise AssertionError("uncommitted study code accepted")
        blobs[PROTOCOL] = b"Status: DRAFT"
        _ = (root / PROTOCOL).write_bytes(blobs[PROTOCOL])
        try:
            _ = freeze(root, sha, gold)
        except StudyError as error:
            assert "draft status" in str(error)
        else:
            raise AssertionError("committed draft protocol accepted")


def check_cohorts() -> None:
    target = "fixture/f1023.py"
    corpus = fixture(1025, (Query("q1", "late target", (target,)),))
    matrix = build_matrix(("controls",))
    sizes = {limit: {file.path for file in files} for limit, files in cohorts(corpus, matrix).items()}
    assert [len(sizes[n]) for n in (256, 512, 1024, None)] == [256, 512, 1024, 1025]
    assert {target} < sizes[256] < sizes[512] < sizes[1024] < sizes[None]
    by_id = {cell.cell_id: cell for cell in matrix.cells}
    pairs = [p for p in matrix.contrasts if p.suite == "flat-order"]
    assert {by_id[p.treatment].world.seed for p in pairs} == {0, 17, 29, 43}
    assert {by_id[p.treatment].world.mode for p in pairs} == {"monolithic"}
    assert len({p.reference for p in pairs}) == 1
    assert by_id[pairs[0].reference].world.partition == "native"


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--self-test"]):
        raise SystemExit("usage: revision_matrix_checks.py --self-test")
    with TemporaryDirectory(prefix="revision-matrix-check-") as directory:
        check_freeze(Path(directory))
    check_cohorts()
    print("PASS revision_matrix: frozen blobs and nested gold-preserving cohorts")

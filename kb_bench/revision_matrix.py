#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Frozen design and input provenance; run revision_matrix.py --self-test."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Final, Literal

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kb_bench import revision_nfcorpus
from kb_bench.agent_llm import MAX_NEW_TOKENS, NO_PROGRESS_LIMIT
from kb_bench.agent_llm_v2 import SYSTEM_PROMPT_V2
from kb_bench.agent_llm_v3 import (BACKOFF_CAP_S, MAX_API_RETRIES, TRAPI_API_VERSION,
                           TRAPI_DEPLOYMENT, TRAPI_ENDPOINT, TRAPI_SCOPE)
from kb_bench.codebase_bench import CodeFile
from kb_bench.revision_data import Corpus, Json, decode_json
from kb_bench.revision_world import Condition

BackendName = Literal["lexical", "oracle", "trapi"]
SUITES: Final = ("boundary", "controls", "descriptions", "visibility", "unstructured")
SEEDS: Final = (17, 29, 43)
KS: Final = (73, 100, 150, 200, 250, 350, 500, 680)
SIZE_SEED: Final = 17
SIZES: Final = (256, 512, 1024, None)
DOCUMENT_METRIC: Final = "any_judged_relevant_document_success"
SDK_TIMEOUT: Final = 60.0
REQUEST_RESERVE: Final = MAX_API_RETRIES + 1
SERVED_MODEL: Final = "gpt-4.1-2025-04-14"
PROTOCOL: Final = "results/PREREG-edbt-revision-2026-12.md"
PROMPT: Final = "results/agent-trace-llm-v2-prompt.txt"
STUDY_FILES: Final = (
    PROTOCOL, PROMPT,
    *(f"kb_bench/{name}.py" for name in (
        "revision_matrix", "revision_matrix_checks", "revision_run", "revision_analysis", "revision_run_checks",
        "revision_data", "revision_nfcorpus", "revision_world", "stats",
        "agent_bench", "agent_prompt", "agent_llm", "agent_llm_v2", "agent_llm_v3",
        "bench", "codebase_bench", "content_bench",
    )),
)


class StudyError(Exception):
    """Unusable configuration, inputs, or study result."""


class Arguments(argparse.Namespace):
    plan: bool = False
    self_test: bool = False
    repo: Path | None = None
    nfcorpus: Path | None = None
    gold: Path | None = None
    suite: list[str] | None = None
    containers: list[str] | None = None
    backend: BackendName = "lexical"
    freeze_commit: str | None = None
    output: Path | None = None
    max_api_requests: int | None = None


@dataclass(frozen=True, slots=True)
class Cell:
    world: Condition
    reads: int = 10
    visibility: Literal["complete", "legacy"] = "complete"
    documents: int | None = None

    @property
    def cell_id(self) -> str:
        w = self.world
        limit = "natural" if w.description_bytes is None else str(w.description_bytes)
        return (f"n{self.documents or 'full'}.{w.mode}.{w.partition}.k{w.shards}.{w.description}.{limit}."
                f"p{w.page_bytes}.{w.order}.s{w.seed}.r{self.reads}.{self.visibility}")


@dataclass(frozen=True, slots=True)
class Contrast:
    suite: str
    treatment: str
    reference: str


@dataclass(frozen=True, slots=True)
class Matrix:
    cells: tuple[Cell, ...]
    contrasts: tuple[Contrast, ...]


@dataclass(frozen=True, slots=True)
class Prepared:
    corpus: Corpus
    matrix: Matrix
    groups: dict[int | None, tuple[CodeFile, ...]]
    config: dict[str, Json]
    system_prompt_override: str | None = None


def build_matrix(suites: tuple[str, ...]) -> Matrix:
    """Share identical cells across suites; retain each registered contrast."""
    cells: dict[str, Cell] = {}
    contrasts: list[Contrast] = []
    mono = Cell(Condition("monolithic", "native", 0, "current", None))
    native = Cell(Condition("sharded", "native", 0, "current", None))
    contiguous = replace(native, world=replace(native.world, partition="contiguous", shards=200))

    def add(suite: str, treatment: Cell, reference: Cell) -> None:
        for arm in (reference, treatment):
            cells[arm.cell_id] = arm
        contrasts.append(Contrast(suite, treatment.cell_id, reference.cell_id))

    for suite in suites:
        match suite:
            case "boundary":
                for reads in (5, 10):
                    for cell in (native, *(replace(contiguous, world=replace(contiguous.world, shards=k))
                                            for k in KS)):
                        add(suite, replace(cell, reads=reads), replace(mono, reads=reads))
            case "controls":
                add("flat-order", mono, native)
                for seed in SEEDS:
                    for partition in ("shuffled", "skewed"):
                        arm = replace(contiguous, world=replace(contiguous.world,
                                                               partition=partition, seed=seed))
                        add(suite, arm, contiguous)
                    add("flat-order", replace(mono, world=replace(mono.world, order="shuffle", seed=seed)),
                        native)
                k100 = replace(contiguous, world=replace(contiguous.world, shards=100))
                for size in SIZES:
                    add("size", replace(k100, documents=size), replace(mono, documents=size))
            case "descriptions":
                for base in (native, contiguous):
                    names = replace(base, world=replace(base.world, description="names"))
                    for limit in (None, 96):
                        current = replace(base, world=replace(base.world, description_bytes=limit))
                        terms = replace(current, world=replace(current.world, description="terms"))
                        add(suite, names, current)
                        add(suite, terms, current)
                        if limit is not None:
                            add(suite, current, base)
                            add(suite, terms, replace(base, world=replace(base.world, description="terms")))
            case "visibility":
                for cell in (mono, native, *(replace(contiguous, world=replace(contiguous.world, shards=k))
                                             for k in (100, 200, 500, 680))):
                    add(suite, cell, replace(cell, visibility="legacy"))
            case "unstructured":
                shuffled = replace(contiguous, world=replace(contiguous.world, partition="shuffled",
                                                             shards=100, seed=17))
                for desc in ("names", "current", "terms"):
                    add(suite, replace(shuffled, world=replace(shuffled.world, description=desc)), mono)
            case _:
                raise StudyError(f"unknown suite: {suite}")
    return Matrix(tuple(cells.values()), tuple(contrasts))


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def cohorts(corpus: Corpus, matrix: Matrix) -> dict[int | None, tuple[CodeFile, ...]]:
    """Keep all judged targets and choose nested non-gold prefixes by fixed SHA/path rank."""
    targets = {path for query in corpus.queries for path in query.relevant}
    fixed = [file for file in corpus.files if file.path in targets]
    distractors = sorted((file for file in corpus.files if file.path not in targets),
                         key=lambda file: (digest(f"{SIZE_SEED}\0{file.path}".encode()), file.path))
    result: dict[int | None, tuple[CodeFile, ...]] = {}
    for cell in matrix.cells:
        n = len(corpus.files) if cell.documents is None else cell.documents
        if not len(fixed) <= n <= len(corpus.files) or cell.world.shards > n:
            raise StudyError(f"{cell.cell_id}: requested cohort or shard count is infeasible")
        if cell.documents not in result:
            result[cell.documents] = tuple(fixed + distractors[:n - len(fixed)])
    return result


def inventory(corpus: Corpus, matrix: Matrix,
              groups: dict[int | None, tuple[CodeFile, ...]]) -> dict[str, Json]:
    """Produce the metadata-only plan shared by receipts and the pre-freeze CLI."""
    return {
        "corpus": corpus.name, "source_sha256": corpus.source_digest, "gold_sha256": corpus.gold_digest,
        "documents": len(corpus.files), "source_input_bytes": sum(file.size_bytes for file in corpus.files),
        "query_ids": [qid for qid in sorted(q.qid for q in corpus.queries)], "queries": len(corpus.queries),
        "cohorts": [{"documents": len(files), "limit": size, "path_sha256": digest(json.dumps(
            sorted(file.path for file in files), ensure_ascii=False).encode())} for size, files in groups.items()],
        "cohort_seed": SIZE_SEED, "episodes_planned": len(matrix.cells) * len(corpus.queries),
        "cells": [{**asdict(cell), "cell_id": cell.cell_id} for cell in matrix.cells],
        "contrasts": [{"suite": c.suite, "treatment": c.treatment, "reference": c.reference}
                      for c in matrix.contrasts],
    }


def prompt_provenance(root: Path, nf: bool) -> tuple[str | None, dict[str, Json]]:
    source = "kb_bench/revision_nfcorpus.py" if nf else PROMPT
    override = revision_nfcorpus.SYSTEM_PROMPT if nf else None
    renderer = "kb_bench/agent_prompt.py"
    return override, {
        "system_prompt_sha256": digest((SYSTEM_PROMPT_V2 if override is None else override).encode()),
        "system_prompt_source": source, "system_prompt_source_sha256": digest((root / source).read_bytes()),
        "user_prompt_source": renderer, "user_prompt_source_sha256": digest((root / renderer).read_bytes()),
    }


def trapi_config() -> dict[str, Json]:
    return {"deployment": TRAPI_DEPLOYMENT, "expected_served_model": SERVED_MODEL,
            "endpoint": TRAPI_ENDPOINT, "api_version": TRAPI_API_VERSION, "scope": TRAPI_SCOPE,
            "max_tokens": MAX_NEW_TOKENS, "temperature": 0, "sdk_retries": 0, "sdk_redirects": False,
            "sdk_timeout_seconds": SDK_TIMEOUT, "wrapper_retries": MAX_API_RETRIES, "request_reserve": REQUEST_RESERVE,
            "backoff_cap_s": BACKOFF_CAP_S,
            "no_progress_limit": NO_PROGRESS_LIMIT, "max_steps": "6*R+20", "parse_retry": 1}


def git(root: Path, *args: str) -> bytes:
    result = subprocess.run(("git", "-C", str(root), *args), capture_output=True, check=False)
    if result.returncode:
        raise StudyError(f"git {' '.join(args)} failed: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout


def freeze(root: Path, commit: str, gold: Path) -> dict[str, str]:
    """Require the protocol, implementation, prompt and gold as exact committed blobs."""
    if not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", commit):
        raise StudyError("--freeze-commit requires a full lowercase commit SHA")
    if git(root, "rev-parse", "--verify", f"{commit}^{{commit}}").decode().strip() != commit:
        raise StudyError("--freeze-commit must identify a commit")
    if not gold.resolve().is_relative_to(root):
        raise StudyError("gold must be a frozen blob inside the study checkout")
    paths = (*dict.fromkeys((*STUDY_FILES, gold.resolve().relative_to(root).as_posix())),)
    hashes: dict[str, str] = {}
    for path in paths:
        working = root / path
        if not working.is_file() or working.resolve() != working:
            raise StudyError(f"missing or redirected working study file: {path}")
        frozen = git(root, "cat-file", "blob", f"{commit}:{path}")
        if frozen != working.read_bytes():
            raise StudyError(f"working bytes differ from freeze: {path}")
        if path == PROTOCOL and re.search(rb"(?im)^Status:\s*DRAFT\b", frozen):
            raise StudyError("protocol still declares draft status")
        hashes[path] = digest(frozen)
    _ = git(root, "diff", "--cached", "--quiet", commit, "--", *paths)
    return hashes


def frozen_source(source: Path, gold: Path, unstructured: bool) -> str:
    """Verify the loaded external source against the identity declared in frozen gold."""
    raw = decode_json(gold.read_text(encoding="utf-8"))
    if unstructured:
        match raw:
            case {"_source": {"sha256": {"corpus.jsonl": str() as corpus_sha}}} if (
                digest((source / "corpus.jsonl").read_bytes()) == corpus_sha):
                return corpus_sha
            case _:
                raise StudyError("NFCorpus corpus.jsonl does not match frozen gold source hash")
    match raw:
        case {"_source": {"pin_base_commit": str() as commit}}:
            actual = git(source, "rev-parse", "--verify", "HEAD").decode().strip()
            if actual == commit and not git(
                source, "status", "--porcelain", "--untracked-files=all", "--ignored=matching"
            ):
                return commit
            raise StudyError("code corpus must be a clean checkout at the gold's pin_base_commit")
        case _:
            raise StudyError("frozen code gold is missing its source pin")


if __name__ == "__main__":
    if sys.argv[1:] != ["--self-test"]:
        raise SystemExit("usage: revision_matrix.py --self-test")
    result = subprocess.run(
        (sys.executable, "-m", "kb_bench.revision_matrix_checks", "--self-test"),
        cwd=Path(__file__).resolve().parents[1], check=False, timeout=90,
    )
    raise SystemExit(result.returncode)

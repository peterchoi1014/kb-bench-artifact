#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: <home>/.venvs/kb-bench/bin/python timing.py
"""Measure unchanged corpus preparation functions; persist every repetition."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Final, TypeAlias, TypedDict, TypeVar

OUT: Final = Path(__file__).resolve().parent
SOURCE: Final = OUT / "src" / "kb_bench"
SNAPSHOTS: Final = OUT.parent / "model-judge-20261204" / "sources"
sys.path.insert(0, str(SOURCE))
import bench
import codebase_bench as cb
import content_bench as content
import predictor
import torch
from integrity import IntegrityRecord

T = TypeVar("T")
JSONValue: TypeAlias = str | int | float | bool | None | Sequence["JSONValue"] | Mapping[str, "JSONValue"]


class Query(TypedDict):
    id: str
    query: str
    relevant: list[str]

class Gold(TypedDict):
    k: int
    commit: str
    queries: list[Query]

class FrozenMap(TypedDict):
    K: int
    file_to_shard: dict[str, str]
    params: dict[str, JSONValue]


@dataclass(frozen=True, slots=True)
class Step:
    seconds: float | None
    status: str = "measured"
    reason: str | None = None
    device: str = "cpu"


def timed(operation: Callable[[], T]) -> tuple[T, Step]:
    """Measure one synchronous operation without estimating subcomponents."""
    start = time.perf_counter()
    value = operation()
    return value, Step(time.perf_counter() - start)


def digest(labels: dict[str, str]) -> str:
    """Compare canonical path-to-shard maps independent of whitespace."""
    return hashlib.sha256(json.dumps(labels, sort_keys=True).encode()).hexdigest()


def counts_for(labels: dict[str, str], queries: list[Query]) -> list[dict[str, int]]:
    """Construct gold shard counts with the repository's missing-path semantics."""
    counts: list[dict[str, int]] = []
    for query in queries:
        row: dict[str, int] = {}
        for path in query["relevant"]:
            if path in labels:
                shard = labels[path]
                row[shard] = row.get(shard, 0) + 1
        if row:
            counts.append(row)
    return counts


def main() -> None:
    """Run serial repetitions, recording fresh and frozen partition provenance."""
    cache = SOURCE / ".cache"
    model_cache = Path.home() / ".cache/huggingface/hub/models--BAAI--bge-small-en-v1.5"
    if model_cache.exists():
        raise SystemExit("Model cache appeared; revise the harness to measure semantic steps.")
    reason = f"Prescribed local model cache absent: {model_cache}; offline; no substitution."
    before: IntegrityRecord = json.loads((OUT / "integrity-before.json").read_text())
    gpu_command = ["nvidia-smi", "--query-gpu=index,name,uuid,driver_version", "--format=csv,noheader"]
    env: dict[str, JSONValue] = {
        "python": sys.version,
        "interpreter": sys.executable,
        "platform": platform.platform(),
        "torch_version": str(torch.__version__),
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "cpu_model": next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "logical_cpus": os.cpu_count(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "load_average_start": list(os.getloadavg()),
        "gpu_inventory": subprocess.check_output(gpu_command, text=True),
        "thread_environment": {key: os.getenv(key) for key in
            ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "CUDA_VISIBLE_DEVICES")},
        "write_environment": {key: os.getenv(key) for key in
            ("TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME", "PYTHONDONTWRITEBYTECODE",
             "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "GIT_OPTIONAL_LOCKS")},
        "measurement_device": "cpu",
        "python_execution_threads": 1,
        "clock": vars(time.get_clock_info("perf_counter")),
    }
    corpora: dict[str, dict[str, JSONValue]] = {}
    result = {
        "export_commit": before["export_commit"],
        "environment": env,
        "model": {"name": content.EMBED_MODEL, "requested_revision": None,
                  "cached_revision": bench._resolve_model_revision(content.EMBED_MODEL),
                  "cache_exists": False, "semantic_status": "unmeasured", "reason": reason,
                  "measured_embedding_dimension": None, "requested_devices": ["cpu", "cuda:0"]},
        "protocol": {
            "repetitions": 3, "order": "react then django then kubernetes; serial, one process",
            "topk_grid": [1, 2, 3], "K_policy": "fresh content K equals actual directory K",
            "embedding_cache": "exported cache absent before each repetition; no semantic run",
            "os_cache": "uncontrolled and warmed by integrity hashing",
            "excluded": ["interpreter startup", "imports", "integrity", "freeze I/O"],
            "source_load_combined": ["tree enumeration", "file reads", "summary construction",
                                     "file stat", "initial directory label assignment"],
            "routing_probe_combined": ["full BM25 build", "full ranking", "shard routing",
                                       "gold coverage", "confined recall", "oracle recall"],
        },
        "commands": {
            "export": f"git -C <repo> archive HEAD | tar -x -C {OUT}/src",
            "measurement": f"cd {OUT} && <home>/.venvs/kb-bench/bin/python timing.py",
            "input_baseline": f"cd {OUT} && <home>/.venvs/kb-bench/bin/python integrity.py before",
            "gpu_inventory": " ".join(gpu_command),
        },
        "corpora": corpora,
    }
    settings: list[tuple[str, set[str], str, str, set[str] | None]] = [
        ("react", {"packages"}, "codebase_multitarget_queries.json", "content-shards", None),
        ("django", {"django"}, "codebase_multitarget_queries_django.json", "django-content-shards", None),
        ("kubernetes", {"pkg", "staging/src/k8s.io"}, "codebase_multitarget_queries_kubernetes.json",
         "kubernetes-content-shards", predictor._k8s_skip_dirs()),
    ]
    for name, containers, gold_name, prefix, skip in settings:
        gold_path = SOURCE / "gold" / gold_name
        gold: Gold = json.loads(gold_path.read_text())
        queries, k = gold["queries"], int(gold.get("k", 10))
        frozen: dict[str, FrozenMap] = {key: json.loads((SOURCE / "data" / f"{prefix}-{key}.json").read_text())
                  for key in ("lexical", "semantic")}
        repetitions: list[dict[str, JSONValue]] = []
        samples_by_step: dict[str, list[float]] = {}
        step_names: set[str] = set()
        corpus: dict[str, JSONValue] = {
            "snapshot": str(SNAPSHOTS / name), "gold_path": str(gold_path),
            "gold_sha256": hashlib.sha256(gold_path.read_bytes()).hexdigest(),
            "gold_commit": gold.get("commit"),
            "snapshot_commit": subprocess.check_output(
                ["git", "-C", str(SNAPSHOTS / name), "rev-parse", "HEAD"], text=True
            ).strip(),
            "containers": sorted(containers), "skip_dirs": sorted(skip or cb.SKIP_DIRS),
            "labeled_queries": len(queries), "k": k, "repetitions": repetitions, "medians_seconds": {},
            "exported_frozen_K": {key: frozen[key]["K"] for key in frozen},
            "frozen_semantic_revision": frozen["semantic"].get("params", {}).get("revision"),
        }
        for repetition in range(1, 4):
            if cache.exists():
                shutil.rmtree(cache)
            steps: dict[str, Step] = {}
            files, steps["source_load_summary"] = timed(lambda: cb.load_repo(SNAPSHOTS / name, containers, skip))
            by_path = {file.path: file for file in files}
            directory, steps["directory_partition"] = timed(lambda: content.build_directory_assignment(files, containers))
            K = len(set(directory.values()))
            print(f"RUN {name} {repetition} files={len(files)} K={K}", flush=True)
            (lexical, human), steps["lexical_partition"] = timed(lambda: content.build_lexical_assignment(files, K))
            labels_by_key = {"directory": directory, "lexical": lexical}
            freeze_path = OUT / f"fresh-{name}-{repetition}-lexical.json"
            freeze_sha = content.freeze_shards(
                freeze_path, "lexical", lexical, human, K,
                {"clustering": "tfidf-kmeans", "tokens": "bench.tokenize(summary)",
                 "idf": "log((N+1)/(df+1))+1", "iters": content.KMEANS_ITERS,
                 "init": "kmeans++", "seed": content.KMEANS_SEED},
            )
            cells = {}
            concentrations = {}
            for key, labels in labels_by_key.items():
                router, steps[f"router_build_{key}"] = timed(
                    lambda: cb.shard_router(content._manifest_for(files, containers, labels)))
                rows, steps[f"routing_probe_{key}"] = timed(
                    lambda: predictor._score_key_sweep(files, by_path, router, queries, k, (1, 2, 3)))
                concentrations[key], steps[f"concentration_{key}"] = timed(
                    lambda: predictor.concentration(counts_for(labels, queries), len(set(labels.values()))))
                cells[key] = {str(tk): predictor._aggregate_sweep_cell(rows[tk], len(set(labels.values())))
                              for tk in (1, 2, 3)}
            semantic = frozen["semantic"]["file_to_shard"]
            concentrations["semantic_frozen"], steps["concentration_semantic_frozen"] = timed(
                lambda: predictor.concentration(counts_for(semantic, queries), int(frozen["semantic"]["K"])))
            for device in ("cpu", "cuda:0"):
                for step in ("embedding_model_load", "embed_all_summaries"):
                    steps[f"{step}_{device}"] = Step(None, "unmeasured", reason, device)
            for step in ("semantic_clustering", "semantic_partition", "router_build_semantic", "routing_probe_semantic"):
                steps[step] = Step(None, "unmeasured", reason)
            old = frozen["lexical"]["file_to_shard"]
            record: dict[str, JSONValue] = {
                "repetition": repetition, "file_count": len(files),
                "embedding_cache_existed_before": False, "embedding_computed": False,
                "embedding_dimension": None, "K_requested_content": K,
                "K_observed": {"directory": K, "lexical": len(set(lexical.values())), "semantic": None},
                "K_semantic_frozen": frozen["semantic"]["K"],
                "steps": {key: asdict(value) for key, value in steps.items()},
                "concentrations": concentrations, "cells": cells,
                "partition_digests": {key: digest(value) for key, value in labels_by_key.items()},
                "lexical_freeze_sha256": freeze_sha, "lexical_freeze_path": str(freeze_path),
                "frozen_lexical_comparison": {
                    "canonical_digest_matches": digest(lexical) == digest(old),
                    "different_paths": sum(lexical.get(p) != old.get(p) for p in set(lexical) | set(old)),
                    "fresh_K": len(set(lexical.values())), "frozen_K": frozen["lexical"]["K"],
                },
                "missing_gold_paths": sorted({p for q in queries for p in q["relevant"]} - set(by_path)),
                "semantic_frozen_missing_corpus_paths": sorted(set(by_path) - set(semantic)),
            }
            repetitions.append(record)
            for key, value in steps.items():
                step_names.add(key)
                if value.seconds is not None:
                    samples_by_step.setdefault(key, []).append(value.seconds)
            corpora[name] = corpus
            _ = (OUT / "whichkey-timing.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            print(f"REPETITION_DONE {name} {repetition} lexical_seconds={steps['lexical_partition'].seconds}", flush=True)
        corpus["medians_seconds"] = {
            step: statistics.median(samples_by_step[step]) if step in samples_by_step else None
            for step in sorted(step_names)
        }
        corpora[name] = corpus
    env["load_average_end"] = list(os.getloadavg())
    _ = (OUT / "whichkey-timing.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("TIMING_COMPLETE", flush=True)


if __name__ == "__main__":
    main()

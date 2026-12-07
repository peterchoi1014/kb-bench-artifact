#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: use the supplied kb-bench interpreter and environment in commands.json.
"""Run the exported scoring helpers with original or alternate gold; never cluster."""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Final, TypedDict

OUT: Final = Path(__file__).resolve().parent
SRC: Final = OUT / "src"
BENCH: Final = SRC / "kb_bench"
SNAPSHOTS: Final = OUT.parent / "model-judge-20261204/sources"
sys.path.insert(0, str(BENCH))

import codebase_bench as cb
import content_bench as content
import fifth_corpus_githubdocs as github
import fourth_corpus_hugodocs as hugo
import predictor
import sentence_transformers
import torch


class Corpus(TypedDict):
    tag: str
    multi: str
    prefix: str
    containers: list[str]
    single: str | None


class KeyMetrics(TypedDict):
    predicted_tax: float
    measured_tax: float
    C: float
    corrected_score: float


CORPORA: Final[dict[str, Corpus]] = {
    "react": {"tag": "react", "multi": "codebase_multitarget_queries.json",
              "prefix": "content-shards", "containers": ["packages"], "single": None},
    "django": {"tag": "django", "multi": "codebase_multitarget_queries_django.json",
               "prefix": "django-content-shards", "containers": ["django"], "single": None},
    "kubernetes": {"tag": "k8s", "multi": "codebase_multitarget_queries_kubernetes.json",
                   "prefix": "kubernetes-content-shards",
                   "containers": ["pkg", "staging/src/k8s.io"], "single": None},
    "githubdocs": {"tag": "githubdocs", "multi": "codebase_multitarget_queries_githubdocs.json",
                   "prefix": "githubdocs-content-shards", "containers": ["content"],
                   "single": "codebase_queries_githubdocs.json"},
    "hugodocs": {"tag": "hugodocs", "multi": "codebase_multitarget_queries_hugodocs.json",
                 "prefix": "hugodocs-content-shards", "containers": ["content/en"],
                 "single": "codebase_queries_hugodocs.json"},
}
KEYS: Final = ("directory", "semantic", "lexical")
GRID: Final = (1, 2, 3)
REVISION: Final = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
MODEL_CLASS: Final = sentence_transformers.SentenceTransformer


def offline_model(model_name: str) -> sentence_transformers.SentenceTransformer:
    """Resolve the prescribed local revision, as in the earlier timing harness."""
    return MODEL_CLASS(
        model_name, device="cpu", revision=REVISION,
        cache_folder=os.environ["HF_HUB_CACHE"], local_files_only=True, token=False,
    )


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Measure one corpus in one process and preserve every per-query measurement."""
    name, mode = sys.argv[1:3]
    sentence_transformers.SentenceTransformer = offline_model
    cfg = CORPORA[name]
    start = time.perf_counter()
    skip = set(cb.SKIP_DIRS)
    if name == "kubernetes":
        skip = predictor._k8s_skip_dirs()
    if name == "githubdocs":
        skip |= github.EXTRA_SKIP_DIRS
    snapshot = SNAPSHOTS / name
    snapshot_commit = subprocess.check_output(
        ["git", "-C", str(snapshot), "rev-parse", "HEAD"], text=True,
        env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
    ).strip()
    original_path = BENCH / "gold" / cfg["multi"]
    multi_path = original_path if mode == "original" else OUT / "judge-gold" / cfg["multi"]
    multi = json.loads(multi_path.read_text())
    gold = multi
    if cfg["single"]:
        single_path = BENCH / "gold" / cfg["single"]
        gold = github._load_gold(single_path, multi_path)
    files = cb.load_repo(snapshot, set(cfg["containers"]), skip)
    by_path = {cf.path: cf for cf in files}
    manifest = [
        {"path": cf.path, "sha256": sha(snapshot / cf.path), "size_bytes": cf.size_bytes,
         "summary_sha256": hashlib.sha256(cf.summary.encode()).hexdigest()}
        for cf in files
    ]
    missing = {
        q["id"]: sorted(set(q["relevant"]) - set(by_path)) for q in gold["queries"]
        if set(q["relevant"]) - set(by_path)
    }
    empty = [q["id"] for q in gold["queries"] if not q["relevant"]]
    # Preserve the harness's denominator and skip rules. Do not silently drop paths.
    result = {
        "corpus": name, "mode": mode, "tag": cfg["tag"],
        "command": [sys.executable, str(Path(__file__).resolve()), name, mode],
        "pid": os.getpid(), "snapshot": str(snapshot), "snapshot_commit": snapshot_commit,
        "gold_commit": multi["commit"], "commit_matches": snapshot_commit == multi["commit"],
        "gold_path": str(multi_path), "gold_sha256": sha(multi_path),
        "single_gold_path": str(BENCH / "gold" / cfg["single"]) if cfg["single"] else None,
        "single_gold_sha256": sha(BENCH / "gold" / cfg["single"]) if cfg["single"] else None,
        "containers": cfg["containers"], "skip_dirs": sorted(skip),
        "k": gold["k"], "topk_grid": GRID, "file_count": len(files),
        "query_count": len(gold["queries"]), "multi_query_count": len(multi["queries"]),
        "missing_relevant_paths": missing, "empty_label_query_ids": empty,
        "input_manifest": manifest,
        "input_manifest_sha256": hashlib.sha256(
            json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        "environment": {
            "python": sys.version, "platform": platform.platform(),
            "packages": {p: importlib.metadata.version(p) for p in
                         ("torch", "sentence-transformers", "numpy", "transformers", "huggingface-hub")},
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "torch_cuda_available": torch.cuda.is_available(),
            "variables": {k: os.environ.get(k) for k in
                          ("HF_HOME", "HF_HUB_CACHE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
                           "TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME", "HOME",
                           "PYTHONDONTWRITEBYTECODE", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                           "OPENBLAS_NUM_THREADS", "CUDA_VISIBLE_DEVICES")},
        },
        "keys": {},
    }
    print(f"LOADED {name} {mode} files={len(files)} queries={len(gold['queries'])} "
          f"missing={missing} empty={empty}", flush=True)
    retained_path = BENCH / "data/whichkey-predictor.csv"
    with retained_path.open(newline="") as handle:
        retained = [r for r in csv.DictReader(handle) if r["corpus"] == cfg["tag"]]
    key_records = {}
    metrics: dict[str, KeyMetrics] = {}
    for key in KEYS:
        begin = time.perf_counter()
        map_path = BENCH / "data" / f"{cfg['prefix']}-{key}.json"
        frozen = json.loads(map_path.read_text()) if map_path.exists() else None
        builder = predictor._build_key
        if name == "githubdocs":
            builder = github._build_key
        if name == "hugodocs":
            builder = hugo._build_key
        labels, router, count = builder(files, key, set(cfg["containers"]), cfg["prefix"])
        map_matches = frozen is None or labels == frozen["file_to_shard"]
        rows = predictor._score_key_sweep(
            files, by_path, router, gold["queries"], int(gold["k"]), GRID)
        cells = {str(tk): predictor._aggregate_sweep_cell(rows[tk], count) for tk in GRID}
        mean_pred = sum(c["predicted_tax"] for c in cells.values()) / len(GRID)
        mean_meas = sum(c["measured_tax"] for c in cells.values()) / len(GRID)
        concentration = next(iter(cells.values()))["C_macro"]
        comparisons = []
        for ref in (r for r in retained if r["key"] == key):
            actual = cells[ref["topk"]]
            for field, actual_field in (("K", "K"), ("C", "C_macro"),
                                         ("predicted_tax", "predicted_tax"),
                                         ("measured_tax", "measured_tax")):
                text = ref[field]
                decimals = len(text.partition(".")[2])
                value = actual[actual_field]
                comparison = {
                    "topk": int(ref["topk"]), "field": field,
                    "retained_text": text, "actual": value,
                    "delta": value - float(text),
                    "matches_at_retained_precision": round(value, decimals) == float(text),
                }
                comparisons.append(comparison)
        key_records[key] = {
            "K": count, "nonempty_shards": len(set(labels.values())),
            "frozen_map_path": str(map_path) if frozen else None,
            "frozen_map_sha256": sha(map_path) if frozen else None,
            "full_frozen_map_matches": map_matches,
            "missing_frozen_paths": sorted(set(labels) - set(frozen["file_to_shard"])) if frozen else [],
            "extra_frozen_paths": sorted(set(frozen["file_to_shard"]) - set(labels)) if frozen else [],
            "reclustered": False, "cells": cells, "per_query": rows,
            "predicted_tax": mean_pred, "measured_tax": mean_meas, "C": concentration,
            "corrected_score": mean_pred * (1 - concentration),
            "retained_cell_comparison": comparisons, "seconds": time.perf_counter() - begin,
        }
        metrics[key] = {"predicted_tax": mean_pred, "measured_tax": mean_meas,
                        "C": concentration, "corrected_score": mean_pred * (1 - concentration)}
        if key == "semantic":
            dense = getattr(router, "dense")
            result["embedding"] = {
                "model": dense.model_name, "revision": dense.revision,
                "device": str(dense.model.device), "shape": list(dense.emb.shape),
                "dtype": str(dense.emb.dtype), "max_seq_length": dense.max_seq_length,
                "cache_path": str(dense._cache_path(content.EMB_CACHE)),
                "cache_sha256": sha(dense._cache_path(content.EMB_CACHE)),
            }
        print(f"CELL {name} {mode} {key} K={count} pred={mean_pred:.9f} "
              f"meas={mean_meas:.9f} C={concentration:.9f} "
              f"mismatches={sum(not c['matches_at_retained_precision'] for c in comparisons)}",
              flush=True)
    raw = min(KEYS, key=lambda key: (metrics[key]["predicted_tax"], key))
    corrected = min(KEYS, key=lambda key: (
        metrics[key]["corrected_score"], metrics[key]["predicted_tax"], key))
    oracle = min(KEYS, key=lambda key: (metrics[key]["measured_tax"], key))
    selection = {
        "raw": raw, "corrected": corrected, "oracle": oracle,
        "raw_regret": metrics[raw]["measured_tax"] - metrics[oracle]["measured_tax"],
        "corrected_regret": metrics[corrected]["measured_tax"] - metrics[oracle]["measured_tax"],
    }
    seconds = time.perf_counter() - start
    result["keys"] = key_records
    result["selection"] = selection
    result["seconds"] = seconds
    path = OUT / "runs" / f"{name}-{mode}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"MEASUREMENT_DONE {name} {mode} {selection} seconds={seconds:.3f}",
          flush=True)


if __name__ == "__main__":
    main()

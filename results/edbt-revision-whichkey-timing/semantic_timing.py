#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: HF_HOME=<outdir>/hf-home HF_HUB_OFFLINE=1 python semantic_timing.py react 1
"""Time one fresh offline CPU semantic repetition using the exported pipeline."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

OUT = Path(__file__).resolve().parent
SOURCE = OUT / "src/kb_bench"
sys.path.insert(0, str(SOURCE))
import numpy as np
import sentence_transformers
import torch
import bench
import codebase_bench as cb
import content_bench as content
import predictor

MODEL_CLASS = sentence_transformers.SentenceTransformer


def main() -> None:
    """Measure the actual constructors, computation, builders and routing calls."""
    name, repetition = sys.argv[1], int(sys.argv[2])
    original = json.loads((OUT / "whichkey-timing-before-semantic.json").read_text())
    corpus = original["corpora"][name]
    download = json.loads((OUT / "model-download.json").read_text())
    revision = corpus["frozen_semantic_revision"]
    assert download["status"] == "downloaded"
    assert Path(os.environ["HF_HOME"]).resolve() == OUT / "hf-home"
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    cache = SOURCE / ".cache"
    if cache.exists():
        shutil.rmtree(cache)
    assert not content.EMB_CACHE.exists()
    files = cb.load_repo(Path(corpus["snapshot"]), set(corpus["containers"]), set(corpus["skip_dirs"]))
    gold = json.loads(Path(corpus["gold_path"]).read_text())
    by_path = {file.path: file for file in files}
    frozen_path = SOURCE / "data" / {
        "react": "content-shards-semantic.json",
        "django": "django-content-shards-semantic.json",
        "kubernetes": "kubernetes-content-shards-semantic.json",
    }[name]
    frozen = json.loads(frozen_path.read_text())
    assert frozen["params"]["revision"] == revision
    K = int(frozen["K"])
    steps = {}
    encode_calls = []
    cache_checks = []
    phase = "summary"

    def model_factory(model_name: str):
        """Time only model construction and pin loading to the private local cache."""
        start = time.perf_counter()
        model = MODEL_CLASS(
            model_name, device="cpu", revision=revision,
            cache_folder=os.environ["HF_HUB_CACHE"], local_files_only=True, token=False,
        )
        steps["embedding_model_load_cpu"] = time.perf_counter() - start
        original_encode = model.encode

        def encode(*args, **kwargs):
            """Record each real encode call, including per-query routing calls."""
            begin = time.perf_counter()
            value = original_encode(*args, **kwargs)
            seconds = time.perf_counter() - begin
            encode_calls.append({"phase": phase, "input_count": len(args[0]), "seconds": seconds})
            if phase == "summary":
                steps["embed_all_summaries_cpu"] = seconds
            return value

        setattr(model, "encode", encode)
        return model

    original_build = bench.DenseRetriever._load_or_build

    def cold_build(dense, cache_dir):
        """Assert the exact embedding file is absent before repository computation."""
        path = dense._cache_path(cache_dir)
        assert path is not None and not path.exists()
        cache_checks.append({"path": str(path), "existed_before": path.exists()})
        start = time.perf_counter()
        value = original_build(dense, cache_dir)
        steps["embedding_compute_and_cache_write_cpu"] = time.perf_counter() - start
        assert path.exists()
        return value

    setattr(sentence_transformers, "SentenceTransformer", model_factory)
    setattr(bench.DenseRetriever, "_load_or_build", cold_build)
    start = time.perf_counter()
    emb, dense = content.semantic_embeddings(files)
    steps["semantic_embedding_pipeline_total_cpu"] = time.perf_counter() - start
    assert dense.revision == revision
    assert encode_calls[0]["input_count"] == len(files)
    assert len(encode_calls) == 1
    print(f"SEMANTIC_EMBEDDED {name} {repetition} n={len(files)} dim={emb.shape[1]}", flush=True)

    original_clusters = content.semantic_clusters

    def clusters(numpy_module, embeddings, count):
        """Time the unmodified clustering function and its assignment array."""
        start = time.perf_counter()
        value = original_clusters(numpy_module, embeddings, count)
        steps["semantic_clustering_cpu"] = time.perf_counter() - start
        return value

    setattr(content, "semantic_clusters", clusters)
    start = time.perf_counter()
    labels, human, _temporary_router = content.build_semantic_assignment(np, files, emb, dense, K)
    steps["semantic_clustering_assignment_cpu"] = time.perf_counter() - start
    prefix = f"timing-{name}-{repetition}-content-shards"
    fresh_path = SOURCE / "data" / f"{prefix}-semantic.json"
    freeze_sha = content.freeze_shards(
        fresh_path, "semantic", labels, human, K,
        {"clustering": "numpy-kmeans-cosine", "embed_model": content.EMBED_MODEL,
         "revision": revision, "embed_text": "file summary (title='')",
         "iters": content.KMEANS_ITERS, "init": "kmeans++", "seed": content.KMEANS_SEED,
         "router_primary": "centroid", "router_ablation": "bm25-over-shard"},
    )
    # The predictor router uses means of the final frozen assignments. Reuse the
    # just-computed embeddings so its timing excludes another load/cache read.
    setattr(content, "semantic_embeddings", lambda loaded: (emb, dense))
    start = time.perf_counter()
    actual_labels, router, actual_K = predictor._build_key(files, "semantic", set(corpus["containers"]), prefix)
    steps["router_build_semantic_cpu"] = time.perf_counter() - start
    assert actual_labels == labels and actual_K == K
    phase = "query"
    start = time.perf_counter()
    rows = predictor._score_key_sweep(files, by_path, router, gold["queries"], int(gold["k"]), (1, 2, 3))
    steps["routing_probe_semantic_cpu"] = time.perf_counter() - start
    cells = {str(tk): predictor._aggregate_sweep_cell(rows[tk], K) for tk in (1, 2, 3)}
    old_labels = frozen["file_to_shard"]
    matches = sum(labels[path] == old_labels.get(path) for path in labels)
    map_digest = hashlib.sha256(json.dumps(labels, sort_keys=True).encode()).hexdigest()
    old_digest = hashlib.sha256(json.dumps(old_labels, sort_keys=True).encode()).hexdigest()
    record = {
        "corpus": name, "repetition": repetition, "pid": os.getpid(),
        "command": [sys.executable, str(Path(__file__).resolve()), name, str(repetition)],
        "device": str(dense.model.device), "torch_version": str(torch.__version__),
        "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
        "thread_environment": {key: os.getenv(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "load_average": os.getloadavg(), "revision": revision,
        "hf_home": os.environ["HF_HOME"], "hf_hub_cache": os.environ["HF_HUB_CACHE"],
        "offline": os.environ["HF_HUB_OFFLINE"], "file_count": len(files),
        "labeled_queries": len(gold["queries"]), "scored_queries": len(rows[1]),
        "embedding_dimension": int(emb.shape[1]), "embedding_dtype": str(emb.dtype),
        "steps_seconds": steps, "encode_calls": encode_calls, "cache_checks": cache_checks,
        "embedding_cache_files": [str(path) for path in content.EMB_CACHE.glob("*.npz")],
        "fresh_map_path": str(fresh_path), "fresh_freeze_sha256": freeze_sha,
        "sanity": {
            "K_requested": K, "fresh_K_metadata": actual_K, "fresh_nonempty_K": len(set(labels.values())),
            "frozen_K_metadata": frozen["K"], "frozen_nonempty_K": len(set(old_labels.values())),
            "K_metadata_matches": actual_K == frozen["K"],
            "K_nonempty_matches": len(set(labels.values())) == len(set(old_labels.values())),
            "identical_files": matches, "files_compared": len(labels),
            "identical_assignment_fraction": matches / len(labels),
            "map_digest": map_digest, "frozen_map_digest": old_digest,
            "map_digest_matches": map_digest == old_digest,
            "extra_frozen_paths": len(set(old_labels) - set(labels)),
        },
        "cells": cells,
    }
    _ = (OUT / f"semantic-{name}-{repetition}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(f"SEMANTIC_REPETITION_DONE {name} {repetition} steps={json.dumps(steps)} sanity={json.dumps(record['sanity'])}", flush=True)


if __name__ == "__main__":
    main()

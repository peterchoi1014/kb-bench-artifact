#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: <home>/.venvs/kb-bench/bin/python merge_semantic.py
"""Add semantic evidence while requiring every earlier result to remain unchanged."""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypeAlias

JSONValue: TypeAlias = str | int | float | bool | None | Sequence["JSONValue"] | Mapping[str, "JSONValue"]


def main() -> None:
    """Validate fresh-process repetitions, raw timing medians and input integrity."""
    out = Path(__file__).resolve().parent
    original = json.loads((out / "whichkey-timing-before-semantic.json").read_text())
    result = json.loads((out / "whichkey-timing.json").read_text())
    assert all(result[key] == value for key, value in original.items())
    before = json.loads((out / "integrity-semantic-before.json").read_text())
    after = json.loads((out / "integrity-semantic-after.json").read_text())
    assert after["bytes_unchanged"], after["changed_paths"]
    assert after["status_matches"]
    assert after["shared_hf_cache_metadata_matches"]
    corpora: dict[str, dict[str, JSONValue]] = {}
    followup: dict[str, JSONValue] = {
        "model_download": json.loads((out / "model-download.json").read_text()),
        "protocol": {
            "device": "cpu", "fresh_process_per_repetition": True, "repetitions_per_corpus": 3,
            "thread_policy": "OMP/MKL/OpenBLAS=8; TOKENIZERS_PARALLELISM=false; no tuning",
            "cold_embedding_cache": "exported src/kb_bench/.cache removed before each fresh process",
            "offline_during_measurements": True,
            "model_load": "Pinned local SentenceTransformer constructor only; imports excluded",
            "summary_embedding": "Actual model.encode call, all summaries, normalize=True, batch_size=64",
            "clustering_assignment": "Unmodified build_semantic_assignment, including temporary router",
            "pure_clustering": "Nested semantic_clusters timing; not additive with builder timing",
            "semantic_router": "predictor._build_key over fresh frozen labels; reuse computed embeddings; includes map loading and final-assignment centroid means",
            "semantic_probe": "_score_key_sweep with topk=(1,2,3); full BM25 build/ranking, query embedding, coverage, confined/oracle recall",
            "os_cache": "uncontrolled; model files/page cache may be warm",
            "other_controls": "No CPU pinning, frequency control or external load control",
            "excluded": ["process startup", "imports", "source loading", "freeze writes", "integrity checks"],
        },
        "corpora": corpora,
        "commands": {
            "download": ["<home>/.venvs/kb-bench/bin/python", str(out / "download_model.py")],
            "integrity_before": ["<home>/.venvs/kb-bench/bin/python", str(out / "semantic_integrity.py"), "before"],
            "integrity_after": ["<home>/.venvs/kb-bench/bin/python", str(out / "semantic_integrity.py"), "after"],
            "merge": ["<home>/.venvs/kb-bench/bin/python", str(out / "merge_semantic.py")],
            "diagnostics": "basedpyright --project pyright-semantic.json --outputjson",
            "download_offline_variables_unset": ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"],
            "measurement_environment": {
                "HF_HOME": str(out / "hf-home"), "HF_HUB_CACHE": str(out / "hf-home/hub"),
                "HF_XET_CACHE": str(out / "hf-home/xet"), "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8",
                "OPENBLAS_NUM_THREADS": "8", "TOKENIZERS_PARALLELISM": "false",
                "TMPDIR": str(out / "tmp"), "TMP": str(out / "tmp"), "TEMP": str(out / "tmp"),
                "XDG_CACHE_HOME": str(out / "tmp/cache"), "PYTHONDONTWRITEBYTECODE": "1",
                "GIT_OPTIONAL_LOCKS": "0",
            },
        },
        "input_integrity": {
            "git_status_before": before["git_status_short"],
            "git_status_after": after["git_status_short"],
            "bytes_unchanged": after["bytes_unchanged"],
            "status_matches": after["status_matches"],
            "shared_hf_cache_metadata_matches": after["shared_hf_cache_metadata_matches"],
            "changed_paths": after["changed_paths"],
            "manifest_files": [str(out / "integrity-semantic-before.json"), str(out / "integrity-semantic-after.json")],
            "manifest_entries": {name: len(entries) for name, entries in after["roots"].items()},
            "shared_cache_check_limit": "Metadata (mode/size/mtime/ctime/symlink target), not full model-byte hashing",
        },
    }
    pids = []
    for name in ("react", "django", "kubernetes"):
        runs = [json.loads((out / f"semantic-{name}-{rep}.json").read_text()) for rep in (1, 2, 3)]
        for run in runs:
            pids.append(run["pid"])
            assert run["offline"] == "1" and run["device"] == "cpu"
            assert len(run["cache_checks"]) == 1 and not run["cache_checks"][0]["existed_before"]
            assert len(run["embedding_cache_files"]) == 1
            assert len(run["encode_calls"]) == 1 + run["scored_queries"]
            assert run["encode_calls"][0]["input_count"] == run["file_count"]
            assert all(call["input_count"] == 1 for call in run["encode_calls"][1:])
            assert run["revision"] == original["corpora"][name]["frozen_semantic_revision"]
            assert all(value >= 0 and math.isfinite(value) for value in run["steps_seconds"].values())
        medians = {step: statistics.median([run["steps_seconds"][step] for run in runs])
                   for step in runs[0]["steps_seconds"]}
        corpora[name] = {"raw_repetitions": runs, "medians_seconds": medians}
    assert len(set(pids)) == 9
    followup["scripts_sha256"] = {
        name: hashlib.sha256((out / name).read_bytes()).hexdigest()
        for name in ("download_model.py", "semantic_integrity.py", "semantic_timing.py", "merge_semantic.py")
    }
    followup["validation"] = {
        "earlier_result_fields_unchanged": True, "nine_distinct_processes": True,
        "every_cache_file_absent_before_computation": True, "all_medians_from_three_raw_runs": True,
        "syntax_compilation_exit_code": 0,
    }
    followup["diagnostics"] = json.loads((out / "diagnostics-semantic-final.json").read_text())["summary"]
    result["semantic_followup"] = followup
    _ = (out / "whichkey-timing.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("SEMANTIC_MERGE_VALIDATED", flush=True)
    for name, corpus in corpora.items():
        print(name, json.dumps(corpus["medians_seconds"]), flush=True)


if __name__ == "__main__":
    main()

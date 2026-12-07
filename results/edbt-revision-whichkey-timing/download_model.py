#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: HF_HOME=<outdir>/hf-home HF_HUB_CACHE=<outdir>/hf-home/hub python download_model.py
"""Download only the prescribed revision into the authorized private cache."""
from __future__ import annotations

import json
import os
import time
import traceback
from collections.abc import Mapping
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.constants import HF_HUB_CACHE


def main() -> None:
    """Persist the exact revision, location, disk size, and any download error."""
    out = Path(__file__).resolve().parent
    home = out / "hf-home"
    assert Path(os.environ["HF_HOME"]).resolve() == home
    assert Path(HF_HUB_CACHE).resolve() == home / "hub"
    original = json.loads((out / "whichkey-timing-before-semantic.json").read_text())
    revisions = {name: corpus["frozen_semantic_revision"] for name, corpus in original["corpora"].items()}
    snapshots: dict[str, str] = {}
    record: dict[str, str | int | float | bool | Mapping[str, str]] = {
        "model": "BAAI/bge-small-en-v1.5", "revisions_by_corpus": revisions,
        "revisions_agree": len(set(revisions.values())) == 1,
        "hf_home": str(home), "hf_hub_cache": str(home / "hub"), "snapshots": snapshots,
    }
    start = time.perf_counter()
    try:
        for revision in sorted(set(revisions.values())):
            path = snapshot_download(
                "BAAI/bge-small-en-v1.5", revision=revision, cache_dir=home / "hub",
                token=False, local_files_only=False,
            )
            snapshots[revision] = path
        regular = [path for path in home.rglob("*") if path.is_file() and not path.is_symlink()]
        record["download_regular_file_bytes"] = sum(path.stat().st_size for path in regular)
        record["download_allocated_bytes"] = sum(path.stat().st_blocks * 512 for path in regular)
        record["download_seconds"] = time.perf_counter() - start
        record["status"] = "downloaded"
    except Exception as error:  # noqa: BROAD_EXCEPT_OK
        record["status"] = "failed"
        record["error_type"] = type(error).__name__
        record["error_text"] = str(error)
        record["traceback"] = traceback.format_exc()
        _ = (out / "model-download.json").write_text(json.dumps(record, indent=2) + "\n")
        print("MODEL_DOWNLOAD_FAILED", str(error), flush=True)
        raise
    _ = (out / "model-download.json").write_text(json.dumps(record, indent=2) + "\n")
    print("MODEL_DOWNLOAD_COMPLETE", json.dumps(record), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: <home>/.venvs/kb-bench/bin/python semantic_integrity.py before|after
"""Preserve the original receipts and check inputs for the semantic follow-up."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import TypedDict

from integrity import OUT, REPO, SOURCES, manifest

class FollowupIntegrity(TypedDict):
    phase: str
    git_status_short: str
    roots: dict[str, dict[str, str]]
    shared_hf_cache_metadata: dict[str, list[int] | str]
    changed_paths: dict[str, list[str]]
    bytes_unchanged: bool
    status_matches: bool
    shared_hf_cache_metadata_matches: bool


def shared_cache_metadata() -> dict[str, list[int] | str]:  # noqa: DICT_OK
    """Record shared-cache metadata without reading all model weight bytes."""
    root = Path.home() / ".cache/huggingface"
    entries: dict[str, list[int] | str] = {}
    for parent, directories, files in os.walk(root):
        for name in directories + files:
            path = Path(parent) / name
            relative = str(path.relative_to(root))
            stat = path.lstat()
            entries[relative] = (
                os.readlink(path) if path.is_symlink()
                else [stat.st_mode, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
            )
    return entries


def main() -> None:
    """Take a new baseline or compare it without overwriting prior measurements."""
    phase = sys.argv[1]
    roots = {"repository": REPO}
    roots.update({name: SOURCES / name for name in ("react", "django", "kubernetes")})
    environment = dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_PAGER="cat")
    result: FollowupIntegrity = {
        "phase": phase,
        "git_status_short": subprocess.check_output(
            ["git", "-C", str(REPO), "status", "--short"], text=True, env=environment
        ),
        "roots": {name: manifest(root) for name, root in roots.items()},
        "shared_hf_cache_metadata": shared_cache_metadata(),
        "changed_paths": {},
        "bytes_unchanged": False,
        "status_matches": False,
        "shared_hf_cache_metadata_matches": False,
    }
    if phase == "before":
        backup = OUT / "whichkey-timing-before-semantic.json"
        if backup.exists():
            raise SystemExit("Semantic baseline backup already exists; do not overwrite it.")
        _ = backup.write_bytes((OUT / "whichkey-timing.json").read_bytes())
    else:
        before: FollowupIntegrity = json.loads((OUT / "integrity-semantic-before.json").read_text())
        differences = {
            name: [path for path in sorted(set(before["roots"][name]) | set(entries))
                   if before["roots"][name].get(path) != entries.get(path)]
            for name, entries in result["roots"].items()
        }
        result.update({
            "changed_paths": differences,
            "bytes_unchanged": not any(differences.values()),
            "status_matches": result["git_status_short"] == before["git_status_short"],
            "shared_hf_cache_metadata_matches":
                result["shared_hf_cache_metadata"] == before["shared_hf_cache_metadata"],
        })
    _ = (OUT / f"integrity-semantic-{phase}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"SEMANTIC_INTEGRITY_{phase.upper()}", flush=True)
    print(result["git_status_short"], end="")
    if phase == "after":
        print("INPUT_BYTES_UNCHANGED", result["bytes_unchanged"])
        print("STATUS_MATCHES", result["status_matches"])
        print("SHARED_HF_CACHE_METADATA_MATCHES", result["shared_hf_cache_metadata_matches"])
        if not all(result[key] for key in ("bytes_unchanged", "status_matches", "shared_hf_cache_metadata_matches")):
            raise SystemExit(1)


if __name__ == "__main__":
    main()

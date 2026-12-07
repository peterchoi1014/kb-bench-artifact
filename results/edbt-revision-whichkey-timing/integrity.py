#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: <home>/.venvs/kb-bench/bin/python integrity.py before|after
"""Hash every input file, including untracked files and Git metadata."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Final, TypedDict

OUT: Final = Path(__file__).resolve().parent
REPO: Final = Path("<repo>")
SOURCES: Final = OUT.parent / "model-judge-20261204" / "sources"

class IntegrityRecord(TypedDict):
    phase: str
    git_status_short: str
    export_commit: str
    roots: dict[str, dict[str, str]]
    changed_paths: dict[str, list[str]]
    status_matches: bool
    bytes_unchanged: bool


def manifest(root: Path) -> dict[str, str]:  # noqa: DICT_OK
    """Record file contents and symlink targets without following symlinks."""
    entries: dict[str, str] = {}
    for parent, dirs, files in os.walk(root):
        for name in sorted(dirs + files):
            path = Path(parent) / name
            relative = str(path.relative_to(root))
            if path.is_symlink():
                entries[relative] = "symlink:" + os.readlink(path)
            elif path.is_file():
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                entries[relative] = digest.hexdigest()
            elif path.is_dir():
                entries[relative + "/"] = "directory"
    return entries


def main() -> None:
    """Persist the baseline or compare all input bytes against it."""
    phase = sys.argv[1]
    roots = {"repository": REPO}
    roots.update({name: SOURCES / name for name in ("react", "django", "kubernetes")})
    # Disable optional index refreshes and any pager.
    environment = dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_PAGER="cat")
    status = subprocess.check_output(
        ["git", "-C", str(REPO), "status", "--short"], text=True, env=environment
    )
    result: IntegrityRecord = {
        "phase": phase,
        "git_status_short": status,
        "export_commit": subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True, env=environment
        ).strip(),
        "roots": {name: manifest(root) for name, root in roots.items()},
        "changed_paths": {},
        "status_matches": False,
        "bytes_unchanged": False,
    }
    if phase == "after":
        before: IntegrityRecord = json.loads((OUT / "integrity-before.json").read_text())
        differences: dict[str, list[str]] = {}
        for name, entries in result["roots"].items():
            old = before["roots"][name]
            differences[name] = [
                path for path in sorted(set(old) | set(entries))
                if old.get(path) != entries.get(path)
            ]
        result["changed_paths"] = differences
        result["status_matches"] = status == before["git_status_short"]
        result["bytes_unchanged"] = not any(differences.values())
    _ = (OUT / f"integrity-{phase}.json").write_text(json.dumps(result, indent=2) + "\n")
    print("INPUT_INTEGRITY", phase, {name: len(entries) for name, entries in result["roots"].items()})
    print(status, end="")
    if phase == "after":
        print("INPUT_BYTES_UNCHANGED", result["bytes_unchanged"])
        print("STATUS_MATCHES", result["status_matches"])
        if not result["bytes_unchanged"] or not result["status_matches"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()

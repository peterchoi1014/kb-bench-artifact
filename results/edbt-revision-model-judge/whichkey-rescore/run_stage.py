#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: <home>/.venvs/kb-bench/bin/python -B run_stage.py original
"""Run one measurement stage serially with bounded CPU use and private caches."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Final

OUT: Final = Path(__file__).resolve().parent
REPO: Final = Path("<repo>")
NAMES: Final = ("react", "django", "kubernetes", "githubdocs", "hugodocs")


def repository_state() -> None:
    """Record file metadata, including source caches and git files, without updating git."""
    mode = sys.argv[1]
    entries = []
    for path in sorted(REPO.rglob("*")):
        if path.is_file() or path.is_symlink():
            stat = path.lstat()
            entries.append({"path": str(path.relative_to(REPO)), "size": stat.st_size,
                            "mtime_ns": stat.st_mtime_ns, "mode": stat.st_mode,
                            "link": os.readlink(path) if path.is_symlink() else None})
    status = subprocess.check_output(
        ["git", "-C", str(REPO), "status", "--short"],
        env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"}, text=True)
    state = {"files": entries, "status": status, "command": [
        sys.executable, "-B", str(Path(__file__).resolve()), mode],
        "manifest_sha256": hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()}
    (OUT / f"repository-{mode}.json").write_text(json.dumps(state, indent=2) + "\n")
    print(f"REPOSITORY_STATE {mode} files={len(entries)} sha256={state['manifest_sha256']}")
    print(status, end="")


def main() -> None:
    """Capture all invocations, outputs, durations and return codes."""
    mode = sys.argv[1]
    if mode in {"before", "after"}:
        repository_state()
        return
    settings = {"HF_HOME": str(OUT / "hf-home"),
           "HF_HUB_CACHE": str(OUT / "hf-home/hub"), "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
           "TMPDIR": str(OUT / "tmp"), "TMP": str(OUT / "tmp"), "TEMP": str(OUT / "tmp"),
           "XDG_CACHE_HOME": str(OUT / "cache"), "HOME": str(OUT / "home"),
           "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "",
           "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
           "GIT_OPTIONAL_LOCKS": "0"}
    env = {**os.environ, **settings}
    for directory in ("tmp", "home", "cache", "logs"):
        (OUT / directory).mkdir(exist_ok=True)
    runs = []
    for name in NAMES:
        command = [sys.executable, "-B", str(OUT / "measure.py"), name, mode]
        start = time.perf_counter()
        completed = subprocess.run(command, env=env, cwd=OUT, text=True,
                                   capture_output=True, timeout=240, check=False)
        stdout = OUT / "logs" / f"{name}-{mode}.stdout"
        stderr = OUT / "logs" / f"{name}-{mode}.stderr"
        stdout.write_text(completed.stdout)
        stderr.write_text(completed.stderr)
        runs.append({"command": command, "returncode": completed.returncode,
                     "seconds": time.perf_counter() - start, "stdout": str(stdout),
                     "stderr": str(stderr), "stdout_text": completed.stdout,
                     "stderr_text": completed.stderr})
        (OUT / f"commands-{mode}.json").write_text(json.dumps(
            {"env": settings, "runs": runs}, indent=2) + "\n")
        print(completed.stdout, end="", flush=True)
        if completed.returncode:
            print(completed.stderr, end="", flush=True)
        print(f"RUN_EXIT {name} {mode} code={completed.returncode}", flush=True)
    print(f"STAGE_DONE {mode}", flush=True)


if __name__ == "__main__":
    main()

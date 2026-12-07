#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: <home>/.venvs/kb-bench/bin/python sanity.py
"""Run the exported repository CLIs and compare React partitions and digests."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Final

OUT: Final = Path(__file__).resolve().parent
SOURCE: Final = OUT / "src/kb_bench"
REACT: Final = OUT.parent / "model-judge-20261204/sources/react"


def main() -> None:
    """Record independent CLI output and compare it to all measured repetitions."""
    data = json.loads((OUT / "whichkey-timing.json").read_text())
    runs = data["corpora"]["react"]["repetitions"]
    K = runs[0]["K_requested_content"]
    common = ["--repo", str(REACT), "--gold",
              str(SOURCE / "gold/codebase_multitarget_queries.json"), "--containers", "packages"]
    commands = {
        "directory": [sys.executable, str(SOURCE / "codebase_bench.py"), *common,
                      "--csv", str(OUT / "sanity-directory.csv")],
        "lexical": [sys.executable, str(SOURCE / "content_bench.py"), *common,
                    "--strategy", "lexical", "--k-shards", str(K),
                    "--csv", str(OUT / "sanity-lexical.csv")],
    }
    receipts = {}
    for key, command in commands.items():
        run = subprocess.run(command, cwd=OUT / "src", env=dict(os.environ),
                             capture_output=True, text=True, timeout=600, check=False)
        _ = (OUT / f"sanity-{key}.log").write_text(run.stdout + "\nSTDERR:\n" + run.stderr)
        receipts[key] = {"command": command, "exit_code": run.returncode,
                         "stdout": run.stdout, "stderr": run.stderr}
        print(f"SANITY_CLI {key} exit={run.returncode}", flush=True)
    directory_match = re.search(r"Directory shards: (\d+)", receipts["directory"]["stdout"])
    directory_K = int(directory_match.group(1)) if directory_match else None
    lexical_file = SOURCE / "data/content-shards-lexical.json"
    lexical = json.loads(lexical_file.read_text())
    lexical_sha = hashlib.sha256(lexical_file.read_bytes()).hexdigest()
    labels_sha = hashlib.sha256(json.dumps(lexical["file_to_shard"], sort_keys=True).encode()).hexdigest()
    printed_digest = re.search(r"sha256=([0-9a-f]+)", receipts["lexical"]["stdout"])
    check = {
        "corpus": "react", "commands": receipts,
        "directory_cli_K": directory_K,
        "directory_K_matches_all_repetitions": all(rep["K_observed"]["directory"] == directory_K for rep in runs),
        "lexical_cli_K": lexical["K"],
        "lexical_cli_nonempty_K": len(set(lexical["file_to_shard"].values())),
        "lexical_nonempty_K_matches_all_repetitions": all(
            rep["K_observed"]["lexical"] == len(set(lexical["file_to_shard"].values()))
            for rep in runs
        ),
        "lexical_K_matches_all_repetitions": all(rep["K_observed"]["lexical"] == lexical["K"] for rep in runs),
        "lexical_cli_file_sha256": lexical_sha,
        "lexical_freeze_digest_matches_all_repetitions": all(rep["lexical_freeze_sha256"] == lexical_sha for rep in runs),
        "lexical_map_digest_matches_all_repetitions": all(rep["partition_digests"]["lexical"] == labels_sha for rep in runs),
        "printed_digest_matches_file": bool(printed_digest and lexical_sha.startswith(printed_digest.group(1))),
        "semantic": "unmeasured; three-key sanity check incomplete because prescribed model is unavailable offline",
        "chosen_key": "not checked; these CLIs print no chosen key; complete selector unavailable without semantic router",
    }
    check["available_keys_pass"] = (
        all(receipt["exit_code"] == 0 for receipt in receipts.values())
        and check["directory_K_matches_all_repetitions"]
        and check["lexical_K_matches_all_repetitions"]
        and check["lexical_freeze_digest_matches_all_repetitions"]
        and check["lexical_map_digest_matches_all_repetitions"]
        and check["printed_digest_matches_file"]
    )
    _ = (OUT / "sanity.json").write_text(json.dumps(check, indent=2) + "\n")
    print("SANITY_COMPLETE", check["available_keys_pass"], flush=True)


if __name__ == "__main__":
    main()

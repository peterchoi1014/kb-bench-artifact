#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Agent observation rendering with an explicit historical visibility control.

Run: python3 kb_bench/agent_prompt.py --self-test
The default preserves v2 rendering. show_all exposes every already-paid entry.
"""

from __future__ import annotations

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kb_bench.agent_bench import Observation
from kb_bench.agent_llm import LIST_CAP, LIST_CHAR_BUDGET, SUMMARY_CHARS


def build_prompt_v2(obs: Observation, show_all: bool = False) -> str:
    """Render only observed metadata; historical caps are opt-out controls."""
    lines = [
        f"Question: {obs.query}",
        f"Manifest mode: {obs.mode}",
        f"Read budget left: {obs.budget_left} of {obs.budget} (each READ costs 1; ANSWER is free).",
        f"Last result: {obs.text}",
    ]
    if obs.shards_seen:
        lines.append("")
        lines.append("Shards visible from the router (name | #files | description):")
        for name, count in (obs.shards_seen if show_all else obs.shards_seen[:80]):
            desc = obs.shard_descriptors.get(name, "")
            if desc:
                lines.append(f"- {name} ({count} files): {desc}")
            else:
                lines.append(f"- {name} ({count} files)")
    if obs.discovered:
        lines.append("")
        lines.append("Discovered file entries (you may OPEN_FILE or ANSWER any EXACT path below):")
        used = 0
        shown = 0
        for path, summary, _shard in obs.discovered:
            if not show_all and shown >= LIST_CAP:
                break
            text = (summary or "").replace("\n", " ").strip()
            if not show_all and len(text) > SUMMARY_CHARS:
                text = text[:SUMMARY_CHARS] + "…"
            entry = f"- {path} — {text}"
            if not show_all and used + len(entry) > LIST_CHAR_BUDGET:
                break
            lines.append(entry)
            used += len(entry)
            shown += 1
        remaining = len(obs.discovered) - shown
        if remaining > 0:
            lines.append(f"… and {remaining} more discovered file(s) not shown "
                         + "(read more pages to reveal).")
    lines.append("")
    lines.append("Legal actions: " + "; ".join(obs.available))
    lines.append("Reply with exactly one action.")
    return "\n".join(lines)


def self_test() -> None:
    """Prove paid metadata remains actionable beyond each historical cap."""
    from kb_bench.agent_bench import ManifestWorld
    from kb_bench.agent_llm_v2 import run_llm_episode_v2
    from kb_bench.codebase_bench import CodeFile

    for mode, count, summary in (
        ("sharded:directory", 200, "neutral"),
        ("monolithic", 501, "neutral"),
        ("monolithic", 180, "neutral description " * 18),
    ):
        files = [
            CodeFile(f"fixture/file-{index:04}.py", summary, 80, f"s{index:04}")
            for index in range(count)
        ]
        target = files[-1]
        labels = {file.path: file.shard for file in files}
        world = ManifestWorld(mode, files, labels, set(), 20480,
                              manifest_style="descriptive")

        def act(prompt: str) -> str:
            if f"- {target.path} — " in prompt:
                return f"ANSWER {target.path}"
            if f"- {target.shard} (1 files)" in prompt:
                return f"READ_SHARD {target.shard}"
            return "READ_ROUTER"

        legacy = run_llm_episode_v2(
            world, act, "Find the fixture target", {target.path}, 10,
            "fixture-visibility", max_steps=12,
        )
        complete = run_llm_episode_v2(
            world, act, "Find the fixture target", {target.path}, 10,
            "fixture-visibility", max_steps=12, show_all=True,
        )
        assert not legacy.result.success, (mode, count, "legacy cap was not exercised")
        assert complete.result.success and complete.result.answer == target.path, (mode, count)
        assert complete.result.reads <= 10
    print("PASS agent_prompt: paid shards, file count, and character-limit visibility")


if __name__ == "__main__":
    if sys.argv[1:] != ["--self-test"]:
        raise SystemExit("usage: agent_prompt.py --self-test")
    self_test()

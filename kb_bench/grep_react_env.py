"""ReAct environment for the grep/ripgrep retrieval baseline.

The manifest environment remains unchanged. This adapter adds one tool: GREP scans
the corpus paths and file contents with ripgrep, returns at most one 20 KB page of
matching paths, and charges one read. OPEN_FILE likewise returns one 20 KB source
page and charges one read. ANSWER delegates to the frozen harness scorer.
"""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import agent_bench as ab
from bench import DEFAULT_READ_BUDGET


REACT_SYSTEM_PROMPT = """You are a code-navigation agent using ripgrep under a limited read budget.
Find the ONE repository-relative source file that answers the question.

On every turn, reason briefly and then take exactly one tool action. GREP searches BOTH
repository-relative paths and source-file contents using a ripgrep regular expression. It returns
matching paths only, capped to one 20 KB page and costs one read. OPEN_FILE <path> returns the
first 20 KB source page of a path revealed by GREP and costs one read. ANSWER <path> is free and
ends the episode. You may answer only an exact path already returned by GREP or OPEN_FILE.

Use this exact format:
Thought: brief reason
Action: GREP <pattern>
or
Thought: brief reason
Action: OPEN_FILE <exact path>
or
Thought: brief reason
Action: ANSWER <exact path>
"""


@dataclass
class GrepEpisode:
    """One traced ReAct run plus its model-call diagnostics."""

    result: ab.EpisodeResult
    parse_failures: int
    model_calls: int
    decisions: list[dict[str, str | int | bool | None]] = field(default_factory=list)


def parse_react_action(reply: str) -> ab.Action | None:
    """Extract the first GREP, OPEN_FILE, or ANSWER action from a ReAct reply."""
    for raw in reply.splitlines():
        line = raw.strip().strip("`")
        if line.lower().startswith("action:"):
            line = line.split(":", 1)[1].strip()
        parts = line.split(maxsplit=1)
        if not parts:
            continue
        kind = parts[0].upper()
        arg = parts[1].strip() if len(parts) == 2 else ""
        if kind in (ab.GREP, ab.OPEN_FILE, ab.ANSWER):
            return ab.Action(kind, arg.strip("`'\""))
    return None


class GrepEnvironment(ab.Environment):
    """Frozen scorer plus paged ripgrep and source-file observations."""

    def __init__(self, world: ab.ManifestWorld, repo: Path, query: str, gold: set[str], budget: int):
        super().__init__(world, query, gold, budget, monolithic=False)
        self.repo = repo
        self._known_paths = set(world.by_path)

    def reset(self) -> ab.Observation:
        return self.observe(
            text=(f"[grep-react] question: {self.query}\n"
                  f"budget: {self.budget} reads. Use GREP to search paths and contents."),
        )

    def _available(self) -> list:
        actions = ["GREP <pattern>", "ANSWER <path>"]
        if self.discovered:
            actions.append("OPEN_FILE <path>")
        return actions

    def step(self, action: ab.Action) -> tuple[ab.Observation, bool]:
        if action.kind == ab.GREP:
            if self.done:
                return self.observe(text="[episode already terminated]"), True
            if self.budget_left <= 0:
                self.done = True
                self.history.append(ab.Step(action, 0, 0, 0, len(self.discovered), self.reads_used,
                                            "budget exhausted; no read possible"))
                return self.observe(text="[budget exhausted]"), True
            return self._do_grep(action.arg or "")
        return super().step(action)

    def _rg_paths(self, pattern: str) -> tuple[list[str], str | None]:
        """Run ripgrep against contents and paths, restricted to the frozen corpus file set."""
        content = subprocess.run(
            ["rg", "--files-with-matches", "--no-messages", "-e", pattern, "."],
            cwd=self.repo, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        )
        all_paths = "\n".join(sorted(self._known_paths)) + "\n"
        path = subprocess.run(
            ["rg", "--no-messages", "-e", pattern], input=all_paths, cwd=self.repo, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        )
        errors = [message.strip() for message in (content.stderr, path.stderr) if message.strip()]
        if content.returncode == 2 or path.returncode == 2:
            return [], "; ".join(errors) or "ripgrep rejected the pattern"
        matches = {
            candidate.removeprefix("./")
            for candidate in (content.stdout.splitlines() + path.stdout.splitlines())
            if candidate.removeprefix("./") in self._known_paths
        }
        return sorted(matches), None

    def _do_grep(self, pattern: str) -> tuple[ab.Observation, bool]:
        matches, error = self._rg_paths(pattern)
        if error:
            self._record(ab.Action(ab.GREP, pattern), 1, 1, 1, f"GREP error: {error[:160]}")
            return self.observe(text=f"GREP {pattern!r} failed: {error}"), False
        prefix = f"GREP {pattern!r}: {len(matches)} matching path(s).\n"
        truncation_notice = f"\n[truncated: showing paths from {len(matches)} matches]"
        limit = DEFAULT_READ_BUDGET - len(prefix.encode("utf-8")) - len(truncation_notice.encode("utf-8"))
        shown: list[str] = []
        used = 0
        for candidate in matches:
            entry = candidate + "\n"
            size = len(entry.encode("utf-8"))
            if used + size > limit:
                break
            shown.append(candidate)
            used += size
        for candidate in shown:
            self.discovered.setdefault(candidate, self.world.by_path[candidate])
        truncated = len(shown) < len(matches)
        suffix = (f"\n[truncated: showing {len(shown)} of {len(matches)} paths]" if truncated else "")
        note = f"GREP {pattern!r}: {len(shown)}/{len(matches)} paths" + (" (truncated)" if truncated else "")
        self._record(ab.Action(ab.GREP, pattern), 1, 1, 1, note)
        return self.observe(text=prefix + "\n".join(shown) + suffix), False

    def _do_open(self, path: str | None) -> tuple[ab.Observation, bool]:
        candidate = path or ""
        if candidate not in self.discovered:
            self._record(ab.Action(ab.OPEN_FILE, candidate), 0, 0, 0,
                         f"path was not revealed by GREP: {candidate!r}")
            return self.observe(text=f"[OPEN_FILE requires a path revealed by GREP: {candidate!r}]"), False
        data = (self.repo / candidate).read_bytes()[:DEFAULT_READ_BUDGET]
        text = data.decode("utf-8", errors="replace")
        self.opened[candidate] = text
        truncated = (self.repo / candidate).stat().st_size > len(data)
        note = f"opened source page 1/1 {candidate}" + (" (truncated)" if truncated else "")
        self._record(ab.Action(ab.OPEN_FILE, candidate), 1, 1, 1, note)
        trailer = "\n[truncated at 20 KB]" if truncated else ""
        return self.observe(text=f"OPEN_FILE {candidate}\n{text}{trailer}"), False


def build_react_prompt(obs: ab.Observation) -> str:
    """Render the current tool observation without exposing gold or unobserved files."""
    return "\n".join([
        f"Question: {obs.query}",
        f"Read budget: {obs.reads_used} used, {obs.budget_left} left (of {obs.budget}).",
        "", "Observation:", obs.text, "", "Legal actions: " + "; ".join(obs.available),
        "Reply with Thought and exactly one Action.",
    ])


def run_grep_episode(world: ab.ManifestWorld, repo: Path, complete: Callable[[str], str], query: str,
                     gold: set[str], budget: int, qid: str) -> GrepEpisode:
    """Run a bounded ReAct episode using the frozen harness success rule."""
    env = GrepEnvironment(world, repo, query, gold, budget)
    obs = env.reset()
    parse_failures = model_calls = 0
    decisions: list[dict[str, str | int | bool | None]] = []
    while not env.done and len(decisions) < 6 * budget + 20:
        reply = complete(build_react_prompt(obs))
        model_calls += 1
        action = parse_react_action(reply)
        if action is None:
            parse_failures += 1
            decisions.append({"kind": "PARSE_FAILURE", "raw": reply[:300], "reads_after": env.reads_used})
            reply = complete(build_react_prompt(obs) + "\nReturn a valid Action now.")
            model_calls += 1
            action = parse_react_action(reply)
            if action is None:
                env.step(ab.Action(ab.ANSWER, ""))
                break
        before = env.reads_used
        obs, _done = env.step(action)
        decisions.append({"kind": action.kind, "arg": action.arg, "cost": env.reads_used - before,
                          "reads_after": env.reads_used, "raw": reply[:300]})
    if not env.done:
        env.step(ab.Action(ab.ANSWER, ""))
    trace = [(repr(step.action), step.cost, step.reads_after, step.note) for step in env.history]
    result = ab.EpisodeResult("grep-react", "grep-react", budget, qid, env.success, env.reads_used,
                              env.answer or "", len(env.history), trace)
    return GrepEpisode(result, parse_failures, model_calls, decisions)


def self_test() -> int:
    """Prove that grep result pagination costs one read and grounds only shown paths."""
    files = [
        ab.CodeFile("src/target.py", "target", 1, "src"),
        ab.CodeFile("src/other.py", "other", 1, "src"),
    ]
    world = ab.ManifestWorld("sharded:directory", files, {f.path: "src" for f in files}, set(), 20480)
    with tempfile.TemporaryDirectory() as directory:
        repo = Path(directory)
        (repo / "src").mkdir()
        (repo / "src/target.py").write_text("def target(): pass\n")
        (repo / "src/other.py").write_text("pass\n")
        env = GrepEnvironment(world, repo, "target", {"src/target.py"}, 2)
        env.reset()
        env.step(ab.Action(ab.GREP, "target"))
        env.step(ab.Action(ab.ANSWER, "src/target.py"))
        assert env.success and env.reads_used == 1 and env.history[0].cost == 1
        unopened = GrepEnvironment(world, repo, "target", {"src/target.py"}, 2)
        unopened.reset()
        unopened.step(ab.Action(ab.ANSWER, "src/target.py"))
        assert not unopened.success and unopened.history[-1].cost == 0
    with tempfile.TemporaryDirectory() as directory:
        repo = Path(directory)
        files = []
        for index in range(1_500):
            path = f"src/target_{index:04}.py"
            file_path = repo / path
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text("target\n")
            files.append(ab.CodeFile(path, "target", 1, "src"))
        world = ab.ManifestWorld("sharded:directory", files, {f.path: "src" for f in files}, set(), 20480)
        env = GrepEnvironment(world, repo, "target", {"src/target_0000.py"}, 2)
        observation, _ = env.step(ab.Action(ab.GREP, "target"))
        assert env.reads_used == 1 and len(env.discovered) < len(files)
        assert len(observation.text.encode("utf-8")) <= DEFAULT_READ_BUDGET
    print("[ok] GREP returns a grounded one-page result at one read")
    return 0

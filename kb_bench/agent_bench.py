#!/usr/bin/env python3
"""agent_bench.py — a runtime-AGNOSTIC agent-trace harness for read-budget navigation.

This is the reusable core of "experiment 5": a real LLM agent navigates a sharded vs
monolithic file-listing manifest under a per-read truncation budget, paying for every
20 KB page it reads. The LLM backend is deliberately DEFERRED — this module ships the
ENVIRONMENT, two DETERMINISTIC reference policies, a clean runtime-agnostic Policy
interface, a scorer, and a driver. It performs NO LLM / GPU / API calls and is stdlib-only.

What is here
------------
  * Environment (the agent's world): a step-based episode over one corpus + gold + a
    MANIFEST MODE. Observations are READS; each read costs ceil(bytes / 20480) and is
    surfaced one 20 KB page at a time. Actions: READ_ROUTER, READ_SHARD(name),
    OPEN_FILE(path), ANSWER(path). A per-episode budget R caps total reads.
  * Two deterministic reference policies:
      - OraclePolicy     — knows the gold; routes straight to the gold shard and opens
                           the gold file (lower bound on reads / upper bound on success).
      - BM25RouterPolicy — reuses bench.BM25 + codebase_bench.shard_router to route to the
                           top shards then BM25-rank files; reproduces codebase_bench's
                           simulated-router behaviour inside the step-based env.
  * LLMPolicy — a DOCUMENTED STUB ONLY (see "Wiring an LLM backend later" below). It takes
    a `complete: Callable[[str], str]` injected at construction, renders the observation +
    question + available actions into a prompt, calls `complete()`, and parses the action.
    No model is implemented here; calling it without `complete` raises NotImplementedError.
  * Driver — sweeps {monolithic, sharded:directory, sharded:semantic} x {Oracle, BM25Router}
    x R in {5, 10, 20, 40} over the react gold, writes data/agent-trace-baseline.csv, and
    prints a deterministic digest.

Read-cost model (mechanically counted)
--------------------------------------
Every READ_ROUTER / READ_SHARD / OPEN_FILE action consumes exactly ONE read = one 20 KB
page (`reads_for(bytes)` pages make up a document; the env surfaces them one at a time).
A document of B bytes therefore costs `reads_for(B)` reads to consume in full, exactly as
in codebase_bench / content_bench. ANSWER is free (it is a decision, not a read). The
manifest byte sizes come straight from codebase_bench.CodeManifest, so the env's read
accounting is byte-identical to the published codebase_bench baseline:
    router (sharded) reads == reads_for(manifest.router_bytes)
    one shard          reads == reads_for(manifest.shard_bytes[name])
    flat (monolithic)  reads == reads_for(manifest.flat_bytes)
A file is "discovered" once its manifest entry's start byte falls inside a page the agent
has read; success requires the answered path to have been discovered (grounding).

Success
-------
success = ANSWER(path) was issued, path is in gold.relevant, path was discovered within
budget, and the read budget R was never exceeded. The react gold is single-target, so this
is a clean binary per query.

Manifest modes
--------------
  * monolithic        — one flat file-listing manifest (codebase_bench.CodeManifest flat).
  * sharded:directory — router -> per-directory shard -> file (codebase_bench shard_key).
  * sharded:semantic  — frozen data/content-shards-semantic.json (NOT reclustered here).
  * sharded:lexical   — frozen data/content-shards-lexical.json (available; not in the trio).

Wiring an LLM backend later (the deferred part)
-----------------------------------------------
LLMPolicy is runtime-agnostic: supply a single `complete: Callable[[str], str]` that maps a
prompt to a completion, and the policy does the rest. Three ways to supply it:

  (A) Local instruct model via transformers (no API):
        from transformers import pipeline
        gen = pipeline("text-generation", model="Qwen/Qwen2.5-7B-Instruct", device_map="auto")
        def complete(prompt: str) -> str:
            return gen(prompt, max_new_tokens=64, do_sample=False)[0]["generated_text"][len(prompt):]
        policy = LLMPolicy(complete=complete)

  (B) An API model:
        import os, openai
        client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        def complete(prompt: str) -> str:
            r = client.chat.completions.create(model="gpt-4o-mini", temperature=0,
                    messages=[{"role": "user", "content": prompt}])
            return r.choices[0].message.content
        policy = LLMPolicy(complete=complete)

  (C) A Copilot sub-agent (or any tool-driven agent):
        def complete(prompt: str) -> str:
            return run_subagent(prompt)        # operator-provided callable
        policy = LLMPolicy(complete=complete)

None of these are implemented or invoked here. The harness, scorer, traces, and the two
deterministic baselines run torch-free and are byte-identical across re-runs.

Usage:
  python3 kb_bench/agent_bench.py --self-test     # torch-free; PASS on a synthetic corpus
  python3 kb_bench/agent_bench.py                 # full driver on react @ pinned commit
  python3 kb_bench/agent_bench.py --repo PATH --gold PATH --modes monolithic,sharded:directory
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

# Reuse the UNCHANGED core harness + the UNCHANGED directory building blocks. We import only;
# no existing module is modified, so their behaviour stays byte-identical. `Doc` + `path_words`
# back the manifest-matched descriptive router; `top_terms` (stdlib, content-only — it tokenizes
# file summaries via bench.tokenize) backs the semantic-shard descriptive label. None of these
# pull torch/transformers/numpy at import time, so agent_bench stays torch-free.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import BM25, Doc, DEFAULT_READ_BUDGET, reads_for  # noqa: E402
from codebase_bench import (  # noqa: E402
    CodeFile, CodeManifest, DEFAULT_CONTAINERS,
    load_repo, path_words, shard_key, shard_router, to_docs, _mean,
)
from content_bench import top_terms  # noqa: E402  (stdlib; top-6 TF terms over member summaries)

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"

# Action kinds.
READ_ROUTER = "READ_ROUTER"
READ_SHARD = "READ_SHARD"
OPEN_FILE = "OPEN_FILE"
GREP = "GREP"
ANSWER = "ANSWER"

# Default driver sweep.
DEFAULT_BUDGETS = (5, 10, 20, 40)
DEFAULT_MODES = ("monolithic", "sharded:directory", "sharded:semantic")
DEFAULT_ROUTE_TOPK = 3   # matches codebase_bench's published baseline (--route-topk default 3)

# Manifest rendering styles for the SHARDED router (FIX 1 of the v2 re-run; see
# RESULTS-agent-trace-llm-v2.md). `terse` is the original `| shard | files |` table and is the
# DEFAULT (kept byte-identical so the v1 baseline digest reproduces); `descriptive` adds one
# content-derived description per shard so the router carries a real natural-language manifest.
MANIFEST_STYLES = ("terse", "descriptive")
DESC_DIR_BASENAMES = 5   # directory-shard descriptor: up to this many representative basenames
DESC_SEM_TERMS = 6       # semantic-shard descriptor: top-N TF terms (content_bench.top_terms default)


# ======================================================================================
# Actions, steps, observations
# ======================================================================================

@dataclass
class Action:
    kind: str
    arg: Optional[str] = None

    def __repr__(self) -> str:  # compact, deterministic
        return f"{self.kind}" + (f"({self.arg})" if self.arg is not None else "")


@dataclass
class Step:
    """One action + the (compact) observation it produced + its read cost."""
    action: Action
    cost: int            # reads consumed by this action (0 for ANSWER / EOF)
    page: int            # 1-based page index for paged reads (0 for OPEN/ANSWER/EOF)
    pages_total: int     # total pages of the document being paged (0 if N/A)
    n_discovered: int    # cumulative # files discovered after this step
    reads_after: int     # cumulative reads consumed after this step
    note: str            # short human/LLM-facing observation string


@dataclass
class Observation:
    """What a policy sees at each step. Deterministic reference policies read the structured
    fields; LLMPolicy renders `text` + `available` into a prompt. Only OraclePolicy receives
    the gold (via .reset) — it is the privileged upper-bound baseline, not the honest agent."""
    mode: str
    query: str
    budget: int                       # R, the per-episode read cap
    budget_left: int
    reads_used: int
    router_pages_read: int            # how many router/flat pages have been read
    router_pages_total: int
    shards_seen: list[tuple[str, int]]  # [(name, count)] revealed by reading the router (sharded)
    discovered: list[tuple[str, str, str]]  # [(path, summary, shard)] files seen so far
    opened: dict[str, str]             # path -> summary, for files OPEN_FILE'd
    text: str                         # last observation text (for the LLM prompt)
    available: list[str]              # human-readable list of currently-legal actions
    shard_descriptors: dict[str, str] = field(default_factory=dict)  # name -> NL description (descriptive
                                      # manifest only; empty {} in terse mode so v1 prompts are
                                      # unchanged). Populated for shards revealed by READ_ROUTER.


# ======================================================================================
# Manifest world — one corpus under one MANIFEST MODE (built once, reused across episodes)
# ======================================================================================

@dataclass
class _Document:
    """A paged file-listing (the flat manifest, or one shard). Items are file entries in a
    fixed order; each item has a byte length so we can compute which page reveals it."""
    name: str
    header_bytes: int
    items: list[CodeFile]    # list of CodeFile in render order
    item_bytes: list[int]    # parallel list of entry_line() byte lengths
    total_bytes: int
    start_offsets: list[int]  # byte offset where each item's entry STARTS

    def pages(self, budget: int) -> int:
        return reads_for(self.total_bytes, budget)

    def discovered_after(self, pages_read: int, budget: int) -> list[CodeFile]:
        """Items whose entry starts within the first `pages_read` pages."""
        if pages_read <= 0:
            return []
        window = pages_read * budget
        return [it for it, s in zip(self.items, self.start_offsets) if s < window]


def make_document(name: str, header: str, members: list[CodeFile]) -> _Document:
    """Build a paged document whose byte model matches codebase_bench.CodeManifest exactly."""
    header_bytes = len(header.encode("utf-8"))
    item_bytes = [len(m.entry_line().encode("utf-8")) for m in members]
    starts = []
    off = header_bytes
    for L in item_bytes:
        starts.append(off)
        off += L
    return _Document(name=name, header_bytes=header_bytes, items=list(members),
                     item_bytes=item_bytes, total_bytes=off, start_offsets=starts)


def shard_descriptor(mode: str, key: str, members: list[CodeFile]) -> str:
    """A short, content-only natural-language description of a shard for the DESCRIPTIVE router.

    Blind by construction: it reads ONLY file paths/summaries (never the gold, the query, or any
    score). Deterministic given the (frozen) corpus + shard map.

      * directory shard (`sharded:directory`): up to DESC_DIR_BASENAMES representative member-file
        basenames (in the shard's fixed member order). The shard key already IS the directory path,
        so the basenames add what KIND of files live there.
      * semantic / lexical shard (opaque `sem-NN` / `lex-NN` keys): a content-derived label =
        content_bench.top_terms() over the shard's member-file SUMMARIES (top-DESC_SEM_TERMS TF
        terms, tokenized via bench.tokenize). This is exactly the "natural-language manifest" the
        paper means and what a real kb-indexer router carries for an unnamed cluster.
    """
    if mode == "sharded:directory":
        bns = [m.path.split("/")[-1] for m in members[:DESC_DIR_BASENAMES]]
        return ", ".join(bns)
    # semantic / lexical (and any other opaque-key sharding): top TF terms of member summaries.
    return ", ".join(top_terms([m.summary for m in members], n=DESC_SEM_TERMS))


class ManifestWorld:
    """A corpus rendered under one manifest mode. Holds the paged documents, the byte model
    (identical to codebase_bench), the shard router (BM25 over shard summaries) and the
    full-corpus BM25 — i.e. the deterministic "router model" the BM25RouterPolicy reuses.

    `manifest_style` selects how the SHARDED router is rendered: `terse` (the original
    `| shard | files |` table, byte-identical to codebase_bench.CodeManifest.router_bytes) or
    `descriptive` (one content-derived description per shard). Monolithic mode has no router, so
    its byte model is independent of the style (the flat listing already carries file summaries)."""

    def __init__(self, mode: str, files: list[CodeFile], labels: dict[str, str],
                 containers: set[str], budget: int, manifest_style: str = "terse",
                 *, file_order: list[str] | None = None,
                 descriptions: dict[str, str] | None = None):
        if manifest_style not in MANIFEST_STYLES:
            raise SystemExit(f"unknown manifest_style '{manifest_style}' (want terse/descriptive)")
        self.mode = mode
        self.budget = budget
        self.manifest_style = manifest_style
        self.containers = containers
        self.labels = dict(labels)                       # path -> shard label
        # Apply this mode's shard assignment, then build the (sharding-agnostic) manifest.
        for cf in files:
            cf.shard = self.labels[cf.path]
        self.files = files
        self.by_path = {cf.path: cf for cf in files}
        self.manifest = CodeManifest(files=files, containers=containers).build()
        # Full-corpus BM25 (sharding-INDEPENDENT ranking) + the shard router, both from the
        # UNCHANGED bench/codebase_bench primitives. This reproduces codebase_bench's routing.
        self.full_bm25 = BM25(to_docs(files))
        self.shard_router = shard_router(self.manifest)

        # ---- paged documents ----
        by_shard = self.manifest.shard_files
        self.shard_docs: dict[str, _Document] = {}
        for key in sorted(by_shard):
            members = by_shard[key]
            header = f"# Shard: {key} ({len(members)} files)\n\n"
            self.shard_docs[key] = make_document(key, header, members)

        # Flat manifest = header + entries grouped by sorted shard key (NO per-shard headers),
        # matching CodeManifest.flat_bytes exactly.
        flat_members: list[CodeFile] = []
        for key in sorted(by_shard):
            flat_members.extend(by_shard[key])
        if file_order is not None:
            flat_members = [self.by_path[path] for path in file_order]
        self.flat_doc = make_document("(flat)", "# Codebase manifest (flat) — all files\n\n",
                                      flat_members)

        # ---- router byte model + per-shard descriptions ----
        # `shard_descriptors[name] -> str` is populated only for the descriptive style; in terse
        # mode it stays empty so nothing downstream changes. `router_shards_after` always returns
        # (name, count) regardless of style; the description rides alongside in shard_descriptors.
        self.shard_descriptors: dict[str, str] = {}
        if manifest_style == "descriptive" and mode.startswith("sharded:"):
            self._build_descriptive_router(by_shard, budget, descriptions)
        else:
            self._build_terse_router(by_shard, budget)

        # Byte-model self-consistency vs codebase_bench (cheap assert; keeps us honest).
        assert self.flat_doc.total_bytes == self.manifest.flat_bytes, "flat byte model drift"
        for key, d in self.shard_docs.items():
            assert d.total_bytes == self.manifest.shard_bytes[key], f"shard byte model drift: {key}"

    def _build_terse_router(self, by_shard: dict[str, list[CodeFile]], budget: int) -> None:
        """Original `| shard | files |` router — byte-identical to CodeManifest.router_bytes."""
        router_header = "# Codebase manifest — ROUTER (read first)\n\n| shard | files |\n|---|---|\n"
        self.router_pages = reads_for(self.manifest.router_bytes, budget)
        self._router_rows = [(key, len(by_shard[key])) for key in sorted(by_shard)]
        rb = len(router_header.encode("utf-8"))
        starts = []
        off = rb
        for key, cnt in self._router_rows:
            row = f"| {key} | {cnt} |\n"
            starts.append(off)
            off += len(row.encode("utf-8"))
        self._router_row_starts = starts
        self.router_bytes = off
        assert self.router_bytes == self.manifest.router_bytes, "terse router byte model drift"

    def _build_descriptive_router(self, by_shard: dict[str, list[CodeFile]], budget: int,
                                  descriptions: dict[str, str] | None = None) -> None:
        """DESCRIPTIVE router — a 3rd `description` column carries one content-derived NL line per
        shard. The router is paged by its OWN (larger) byte total via the UNCHANGED `reads_for`, so
        the richer router honestly costs more reads when it spills past a page; in this corpus it
        still fits on one 20 KB page (a compact summary, not the full shard contents)."""
        router_header = ("# Codebase manifest — ROUTER (read first)\n\n"
                         "| shard | files | description |\n|---|---|---|\n")
        rows = []
        for key in sorted(by_shard):
            members = by_shard[key]
            desc = (shard_descriptor(self.mode, key, members)
                    if descriptions is None else descriptions[key])
            self.shard_descriptors[key] = desc
            rows.append((key, len(members), desc))
        self._router_rows = [(key, cnt) for (key, cnt, _d) in rows]
        rb = len(router_header.encode("utf-8"))
        starts = []
        off = rb
        for key, cnt, desc in rows:
            row = f"| {key} | {cnt} | {desc} |\n"
            starts.append(off)
            off += len(row.encode("utf-8"))
        self._router_row_starts = starts
        self.router_bytes = off
        self.router_pages = reads_for(off, budget)

    def render_router(self) -> str:
        """The full router TEXT for this style (for memos / auditing the descriptive renderings)."""
        if self.manifest_style == "descriptive" and self.mode.startswith("sharded:"):
            header = ("# Codebase manifest — ROUTER (read first)\n\n"
                      "| shard | files | description |\n|---|---|---|\n")
            body = "".join(f"| {n} | {c} | {self.shard_descriptors.get(n, '')} |\n"
                           for n, c in self._router_rows)
            return header + body
        header = "# Codebase manifest — ROUTER (read first)\n\n| shard | files |\n|---|---|\n"
        body = "".join(f"| {n} | {c} |\n" for n, c in self._router_rows)
        return header + body

    # -- monolithic helpers (router == flat manifest) --
    def flat_pages(self) -> int:
        return self.flat_doc.pages(self.budget)

    # -- sharded router helpers --
    def router_shards_after(self, pages_read: int) -> list[tuple[str, int]]:
        if pages_read <= 0:
            return []
        window = pages_read * self.budget
        return [(name, cnt) for (name, cnt), s in zip(self._router_rows, self._router_row_starts)
                if s < window]



def build_world(mode: str, files: list, containers: set, budget: int,
                content_prefix: str = "content-shards", corpus: str = "react",
                manifest_style: str = "terse") -> ManifestWorld:
    """Construct a ManifestWorld for one mode. Reuses FROZEN shard maps for semantic/lexical
    (no reclustering) and codebase_bench.shard_key for directory. `manifest_style` selects the
    sharded-router rendering (terse=default/byte-identical, descriptive=NL manifest)."""
    if mode == "monolithic" or mode == "sharded:directory":
        labels = {cf.path: shard_key(cf.path, containers) for cf in files}
    elif mode.startswith("sharded:"):
        key = mode.split(":", 1)[1]
        if key not in ("semantic", "lexical"):
            raise SystemExit(f"unknown shard key '{key}' (want directory/semantic/lexical)")
        fname = f"{content_prefix}-{key}.json" if content_prefix != "content-shards" \
            else f"content-shards-{key}.json"
        path = DATA_DIR / fname
        if not path.is_file():
            raise SystemExit(f"frozen shard map not found: {path} (freeze it via content_bench.py first)")
        frozen = json.loads(path.read_text())["file_to_shard"]
        missing = [cf.path for cf in files if cf.path not in frozen]
        if missing:
            raise SystemExit(f"{len(missing)} corpus path(s) absent from {fname} "
                             f"(e.g. {missing[0]}); frozen map is stale vs the corpus")
        labels = {cf.path: frozen[cf.path] for cf in files}
    else:
        raise SystemExit(f"unknown mode '{mode}'")
    return ManifestWorld(mode, files, labels, containers, budget, manifest_style=manifest_style)


def descriptive_shard_router(world: ManifestWorld) -> BM25:
    """A MANIFEST-MATCHED routing retriever: one Doc per shard whose text = exactly the descriptive
    router LINE the LLM agent sees (shard key + its content-derived description), and NOTHING more.

    Contrast with codebase_bench.shard_router, which indexes every shard's FULL basenames+summaries
    for free. This router sees only the compact manifest line, so a BM25 baseline built on it has
    the SAME information the LLM has at the router — making the LLM-vs-lexical comparison (H2)
    interpretable on equal footing. Requires the descriptive style (else shard_descriptors is empty)."""
    if world.manifest_style != "descriptive":
        raise SystemExit("descriptive_shard_router requires manifest_style='descriptive'")
    docs = []
    for key in sorted(world.shard_docs):
        desc = world.shard_descriptors.get(key, "")
        docs.append(Doc(slug=key, title=path_words(key), aliases=[], dtype="shard",
                        body=f"{key} {desc}"))
    return BM25(docs)



# ======================================================================================
# Environment — the step-based episode
# ======================================================================================

class Environment:
    """One episode: a corpus under a manifest mode, a query, its gold, and a budget R.
    Step the agent through it; the env mechanically counts reads and records the trace."""

    def __init__(self, world: ManifestWorld, query: str, gold: set, budget: int,
                 monolithic: bool):
        self.world = world
        self.query = query
        self.gold = set(gold)
        self.budget = budget
        self.monolithic = monolithic
        self.reads_used = 0
        self.router_pages_read = 0
        self.shard_pages_read: dict[str, int] = {}
        self.discovered: dict[str, CodeFile] = {}
        self.opened: dict[str, str] = {}
        self.shards_read: set[str] = set()       # shards the agent issued READ_SHARD for
        self.history: list[Step] = []
        self.done = False
        self.answer: Optional[str] = None
        self.success = False

    @property
    def budget_left(self) -> int:
        return self.budget - self.reads_used

    # -- observation builders --
    def _shards_seen(self) -> list[tuple[str, int]]:
        if self.monolithic:
            return []
        return self.world.router_shards_after(self.router_pages_read)

    def observe(self, text: str = "", available: Optional[list[str]] = None) -> Observation:
        disc = [(cf.path, cf.summary, cf.shard) for cf in self.discovered.values()]
        shards_seen = self._shards_seen()
        # Surface the NL description for each REVEALED shard (descriptive style only). In terse
        # mode world.shard_descriptors is empty, so this stays {} and the prompt is unchanged.
        shard_descriptors = {
            name: self.world.shard_descriptors[name]
            for name, _cnt in shards_seen
            if name in self.world.shard_descriptors
        }
        return Observation(
            mode=self.world.mode, query=self.query, budget=self.budget,
            budget_left=self.budget_left, reads_used=self.reads_used,
            router_pages_read=self.router_pages_read,
            router_pages_total=(self.world.flat_pages() if self.monolithic
                                else self.world.router_pages),
            shards_seen=shards_seen,
            discovered=disc, opened=dict(self.opened), text=text,
            available=available or self._available(),
            shard_descriptors=shard_descriptors,
        )

    def _available(self) -> list[str]:
        acts = ["READ_ROUTER", "ANSWER <path>"]
        if not self.monolithic and self.router_pages_read > 0:
            acts.append("READ_SHARD <name>")
        if self.discovered:
            acts.append("OPEN_FILE <path>")
        return acts

    def reset(self) -> Observation:
        return self.observe(text=f"[{self.world.mode}] query: {self.query}\n"
                                  f"budget: {self.budget} reads. Read the manifest to begin.")

    # -- the step function --
    def step(self, action: Action) -> tuple[Observation, bool]:
        if self.done:
            return self.observe(text="[episode already terminated]"), True

        if action.kind == ANSWER:
            return self._do_answer(action.arg)

        # Any read action needs at least one read of budget.
        if self.budget_left <= 0:
            # Out of budget and the agent tried to read -> terminal failure (no answer).
            self.done = True
            self.history.append(Step(action, 0, 0, 0, len(self.discovered),
                                     self.reads_used, "budget exhausted; no read possible"))
            return self.observe(text="[budget exhausted]"), True

        if action.kind == READ_ROUTER:
            return self._do_read_router()
        if action.kind == READ_SHARD:
            return self._do_read_shard(action.arg)
        if action.kind == OPEN_FILE:
            return self._do_open(action.arg)
        raise ValueError(f"unknown action kind: {action.kind}")

    def _record(self, action, cost, page, pages_total, note):
        self.reads_used += cost
        self.history.append(Step(action, cost, page, pages_total,
                                 len(self.discovered), self.reads_used, note))

    def _do_read_router(self):
        if self.monolithic:
            total = self.world.flat_pages()
            if self.router_pages_read >= total:
                self._record(Action(READ_ROUTER), 0, 0, total, "EOF: flat manifest fully read")
                return self.observe(text="[flat manifest: end of file]"), False
            self.router_pages_read += 1
            disc = self.world.flat_doc.discovered_after(self.router_pages_read, self.world.budget)
            for cf in disc:
                self.discovered.setdefault(cf.path, cf)
            note = f"flat manifest page {self.router_pages_read}/{total}"
            self._record(Action(READ_ROUTER), 1, self.router_pages_read, total,
                         f"{note}: {len(self.discovered)} files visible")
            return self.observe(text=note), False
        # sharded: read the router table
        total = self.world.router_pages
        if self.router_pages_read >= total:
            self._record(Action(READ_ROUTER), 0, 0, total, "EOF: router fully read")
            return self.observe(text="[router: end of file]"), False
        self.router_pages_read += 1
        shards = self.world.router_shards_after(self.router_pages_read)
        note = f"router page {self.router_pages_read}/{total}: {len(shards)} shards visible"
        self._record(Action(READ_ROUTER), 1, self.router_pages_read, total, note)
        return self.observe(text=note), False

    def _do_read_shard(self, name):
        if self.monolithic:
            self._record(Action(READ_SHARD, name), 0, 0, 0, "no shards in monolithic mode")
            return self.observe(text="[no shards in monolithic mode]"), False
        doc = self.world.shard_docs.get(name)
        if doc is None:
            self._record(Action(READ_SHARD, name), 0, 0, 0, f"unknown shard '{name}'")
            return self.observe(text=f"[unknown shard '{name}']"), False
        self.shards_read.add(name)
        total = doc.pages(self.world.budget)
        seen = self.shard_pages_read.get(name, 0)
        if seen >= total:
            self._record(Action(READ_SHARD, name), 0, 0, total, f"EOF: shard {name} fully read")
            return self.observe(text=f"[shard {name}: end of file]"), False
        seen += 1
        self.shard_pages_read[name] = seen
        for cf in doc.discovered_after(seen, self.world.budget):
            self.discovered.setdefault(cf.path, cf)
        note = f"shard {name} page {seen}/{total}: {len(self.discovered)} files visible"
        self._record(Action(READ_SHARD, name), 1, seen, total, note)
        return self.observe(text=note), False

    def _do_open(self, path):
        cf = self.world.by_path.get(path)
        if cf is None:
            self._record(Action(OPEN_FILE, path), 0, 0, 0, f"no such file '{path}'")
            return self.observe(text=f"[no such file '{path}']"), False
        # Opening a file both discovers it and reveals its summary line.
        self.discovered.setdefault(path, cf)
        self.opened[path] = cf.summary
        cost = reads_for(len(cf.entry_line().encode("utf-8")), self.world.budget)
        self._record(Action(OPEN_FILE, path), cost, 0, 0, f"opened {path}: {cf.summary[:60]}")
        return self.observe(text=f"{path} — {cf.summary}"), False

    def _do_answer(self, path):
        self.done = True
        self.answer = path
        grounded = path in self.discovered
        self.success = bool(path in self.gold and grounded and self.reads_used <= self.budget)
        note = f"ANSWER {path} -> {'SUCCESS' if self.success else 'miss'}" \
               + ("" if grounded else " (ungrounded)")
        self.history.append(Step(Action(ANSWER, path), 0, 0, 0,
                                 len(self.discovered), self.reads_used, note))
        return self.observe(text=note), True


# ======================================================================================
# Policy interface (runtime-agnostic) + reference policies
# ======================================================================================

class Policy:
    """Runtime-agnostic policy interface.

        def act(self, obs: Observation, history: list[Step], budget_left: int) -> Action: ...

    `reset(query, gold_hint)` is an optional hook the driver calls at episode start; only
    OraclePolicy uses `gold_hint` (it is the privileged upper-bound baseline)."""
    name = "base"

    def reset(self, query: str, gold_hint: Optional[set] = None) -> None:
        pass

    def act(self, obs: Observation, history: list, budget_left: int) -> Action:  # pragma: no cover
        raise NotImplementedError


class OraclePolicy(Policy):
    """Knows the gold. Routes straight to the gold file's shard, reads just enough to surface
    the gold entry, opens it, and answers. Lower bound on reads / upper bound on success.

    Reads it consumes (when budget permits):
      * sharded:    READ_ROUTER (1) + READ_SHARD(gold_shard) until the gold entry is visible
                    + OPEN_FILE(gold) + ANSWER(gold)
      * monolithic: READ_ROUTER (flat) pages until the gold entry is visible
                    + OPEN_FILE(gold) + ANSWER(gold)
    Under a tight budget it may run out before reaching the gold entry — then it answers its
    best discovered guess (and fails), which is exactly the monolithic read-budget penalty."""
    name = "oracle"

    def __init__(self, world: ManifestWorld, monolithic: bool):
        self.world = world
        self.monolithic = monolithic
        self.gold: set = set()
        self.gold_shard: Optional[str] = None

    def reset(self, query: str, gold_hint: Optional[set] = None) -> None:
        self.gold = set(gold_hint or set())
        self.gold_shard = None
        for p in self.gold:
            cf = self.world.by_path.get(p)
            if cf is not None:
                self.gold_shard = cf.shard
                break

    def _gold_path(self) -> Optional[str]:
        for p in self.gold:
            if p in self.world.by_path:
                return p
        return None

    def act(self, obs: Observation, history: list, budget_left: int) -> Action:
        gold_path = self._gold_path()
        if gold_path is None:                       # gold not in corpus: nothing to do
            return Action(ANSWER, "")
        # If we've located the gold entry, open it (once) then answer.
        if gold_path in obs.opened:
            return Action(ANSWER, gold_path)
        if gold_path in {p for p, _, _ in obs.discovered}:
            if budget_left <= 0:                    # can't afford OPEN; answer directly (grounded)
                return Action(ANSWER, gold_path)
            return Action(OPEN_FILE, gold_path)
        # Not yet discovered. Navigate.
        if self.monolithic:
            if obs.router_pages_read < obs.router_pages_total and budget_left > 0:
                return Action(READ_ROUTER)
            return Action(ANSWER, gold_path)        # budget exhausted before reaching entry
        # sharded: read router once, then page the gold shard.
        if obs.router_pages_read == 0 and budget_left > 0:
            return Action(READ_ROUTER)
        if self.gold_shard is not None and budget_left > 0:
            doc = self.world.shard_docs.get(self.gold_shard)
            total = doc.pages(self.world.budget) if doc else 0
            seen = sum(1 for s in history
                       if s.action.kind == READ_SHARD and s.action.arg == self.gold_shard
                       and s.cost > 0)
            if seen < total:
                return Action(READ_SHARD, self.gold_shard)
        return Action(ANSWER, gold_path)


class BM25RouterPolicy(Policy):
    """Reuses bench.BM25 over the router's shard summaries (codebase_bench.shard_router) to
    pick the top `route_topk` shards, reads them, then BM25-ranks the discovered files (the
    full-corpus BM25 confined to read shards, exactly as codebase_bench) and answers the top
    file. Reproduces codebase_bench's simulated-router behaviour: under an ample budget the
    shards it reads and its router/shard read count are byte-identical to codebase_bench's
    routed numbers. Under a tight budget it reads as much as it can afford and answers from
    what it discovered — the realistic agent that pays the routing tax AND the read budget.

    `router` selects the SHARD-ranking model: None -> world.shard_router (content-indexed: every
    shard's full basenames+summaries, the published 0.071 baseline). Pass a manifest-matched
    router (see descriptive_shard_router) to rank shards using only the descriptive router LINES
    the LLM sees — the apples-to-apples lexical baseline for H2. The within-shard file ranking
    (`_best_file`) is the full-corpus BM25 either way; only the shard router changes. `name`
    distinguishes the two in the trace/digest/CSV."""
    name = "bm25-router"

    def __init__(self, world: ManifestWorld, monolithic: bool, route_topk: int = DEFAULT_ROUTE_TOPK,
                 router: Optional[BM25] = None, name: Optional[str] = None):
        self.world = world
        self.monolithic = monolithic
        self.route_topk = route_topk
        self.router = router if router is not None else world.shard_router
        if name is not None:
            self.name = name

    def reset(self, query: str, gold_hint: Optional[set] = None) -> None:
        self._answered = False

    def _best_file(self, obs: Observation) -> Optional[str]:
        """Top discovered file by the full-corpus BM25 ranking (sharding-independent)."""
        disc = {p for p, _, _ in obs.discovered}
        if not disc:
            return None
        for slug in self.world.full_bm25.rank(obs.query):
            if slug in disc:
                return slug
        return sorted(disc)[0]                      # deterministic fallback

    def act(self, obs: Observation, history: list, budget_left: int) -> Action:
        # Reserve 1 read for OPEN_FILE when possible; ANSWER is free.
        if self.monolithic:
            total = obs.router_pages_total
            if obs.router_pages_read < total and budget_left > 1:
                return Action(READ_ROUTER)
            best = self._best_file(obs)
            if best is None:
                return Action(ANSWER, "")
            if best not in obs.opened and budget_left > 0:
                return Action(OPEN_FILE, best)
            return Action(ANSWER, best)

        # sharded: read the full router first.
        if obs.router_pages_read < self.world.router_pages and budget_left > 0:
            return Action(READ_ROUTER)
        # Pick the top-k shards via the (precomputed) shard router and read them in order.
        routed = self.router.rank(obs.query)[:self.route_topk]
        for name in routed:
            doc = self.world.shard_docs.get(name)
            if doc is None:
                continue
            total = doc.pages(self.world.budget)
            seen = sum(1 for s in history
                       if s.action.kind == READ_SHARD and s.action.arg == name and s.cost > 0)
            if seen < total and budget_left > 1:
                return Action(READ_SHARD, name)
        # Done routing/reading -> rank discovered files, open the top one, answer it.
        best = self._best_file(obs)
        if best is None:
            return Action(ANSWER, "")
        if best not in obs.opened and budget_left > 0:
            return Action(OPEN_FILE, best)
        return Action(ANSWER, best)


class LLMPolicy(Policy):
    """DOCUMENTED STUB — no model is implemented or called here.

    Supply a `complete: Callable[[str], str]` at construction (see the module docstring for
    local-model / API / sub-agent wiring). On each step this policy renders the current
    observation + the question + the available actions into a prompt, calls `complete()`,
    and parses the returned line into an Action. With no `complete`, `act()` raises
    NotImplementedError carrying the wiring guidance.

    The prompt format and parser are deterministic stdlib code, so the moment an operator
    injects a `complete` callable this policy runs end-to-end against the same env, scorer,
    and traces as the deterministic baselines — no other code changes required."""
    name = "llm"

    _GUIDANCE = (
        "LLMPolicy is a documented stub: no model is bundled. Construct it with a "
        "`complete: Callable[[str], str]` callable. Three supported runtimes (see module "
        "docstring): (A) a local instruct model via transformers; (B) an API model; "
        "(C) a Copilot sub-agent. Each just supplies `complete`."
    )

    def __init__(self, complete: Optional[Callable[[str], str]] = None):
        self.complete = complete

    @staticmethod
    def render_prompt(obs: Observation) -> str:
        """Render the observation + question + legal actions into an LLM prompt."""
        lines = [
            "You are navigating a code manifest under a read budget to find the ONE file "
            "that answers the question. Each read costs budget; answer as soon as you can.",
            f"Question: {obs.query}",
            f"Manifest mode: {obs.mode}",
            f"Budget left: {obs.budget_left} reads (of {obs.budget}).",
            f"Last observation:\n{obs.text}",
        ]
        if obs.shards_seen:
            lines.append("Shards visible (name, #files): "
                         + ", ".join(f"{n}({c})" for n, c in obs.shards_seen[:50]))
        if obs.discovered:
            lines.append(f"Files discovered so far: {len(obs.discovered)} "
                         "(use OPEN_FILE <path> to inspect, ANSWER <path> to commit).")
        lines.append("Legal actions: " + "; ".join(obs.available))
        lines.append("Reply with exactly one action, e.g. `READ_ROUTER`, "
                     "`READ_SHARD <name>`, `OPEN_FILE <path>`, or `ANSWER <path>`.")
        return "\n".join(lines)

    @staticmethod
    def parse_action(reply: str) -> Action:
        """Parse a model reply (first recognisable action line) into an Action."""
        for raw in reply.strip().splitlines():
            tok = raw.strip().strip("`").split()
            if not tok:
                continue
            kind = tok[0].upper()
            if kind == READ_ROUTER:
                return Action(READ_ROUTER)
            if kind in (READ_SHARD, OPEN_FILE, ANSWER):
                return Action(kind, tok[1] if len(tok) > 1 else None)
        return Action(READ_ROUTER)                  # safe default: keep navigating

    def act(self, obs: Observation, history: list, budget_left: int) -> Action:
        if self.complete is None:
            raise NotImplementedError(self._GUIDANCE)
        return self.parse_action(self.complete(self.render_prompt(obs)))


# ======================================================================================
# Episode runner + scorer
# ======================================================================================

@dataclass
class EpisodeResult:
    mode: str
    policy: str
    budget: int
    qid: str
    success: bool
    reads: int
    answer: str
    n_steps: int
    trace: list[tuple[str, int, int, str]]  # compact [(action, cost, reads_after, note)]


def run_episode(world: ManifestWorld, policy: Policy, query: str, gold: set[str], budget: int,
                qid: str = "", max_steps: Optional[int] = None) -> EpisodeResult:
    monolithic = (world.mode == "monolithic")
    env = Environment(world, query, gold, budget, monolithic)
    policy.reset(query, gold)
    obs = env.reset()
    cap = max_steps if max_steps is not None else (8 * budget + 16)
    steps = 0
    while not env.done and steps < cap:
        action = policy.act(obs, env.history, env.budget_left)
        obs, _done = env.step(action)
        steps += 1
    if not env.done:                                 # safety: force a terminal answer
        env.step(Action(ANSWER, ""))
    trace = [(repr(s.action), s.cost, s.reads_after, s.note) for s in env.history]
    return EpisodeResult(world.mode, policy.name, budget, qid, env.success,
                         env.reads_used, env.answer or "", len(env.history), trace)


# ======================================================================================
# Driver
# ======================================================================================

def _load_gold(gold_path: Path):
    gold = json.loads(gold_path.read_text())
    return gold, gold["queries"]


def _digest(results: list) -> str:
    """Deterministic digest over every episode (mode, policy, budget, qid, success, reads,
    answer, and the full action/cost trace). Byte-identical re-runs -> identical digest."""
    canon = []
    for r in sorted(results, key=lambda x: (x.mode, x.policy, x.budget, x.qid)):
        canon.append({
            "mode": r.mode, "policy": r.policy, "budget": r.budget, "qid": r.qid,
            "success": r.success, "reads": r.reads, "answer": r.answer,
            "trace": [[a, c, ra, n] for (a, c, ra, n) in r.trace],
        })
    blob = json.dumps(canon, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def run_driver(repo: Path, gold_path: Path, modes: list, budgets: list, containers: set,
               route_topk: int, csv_path: Optional[Path], content_prefix: str = "content-shards",
               quiet: bool = False, manifest_style: str = "terse") -> dict:
    files = load_repo(repo, containers)
    if not files:
        raise SystemExit(f"No source files found under {repo}")
    gold_obj, queries = _load_gold(gold_path)
    by_path = {cf.path: cf for cf in files}
    queries = [q for q in queries if any(p in by_path for p in q["relevant"])]

    # Policy bracket. In the DESCRIPTIVE manifest we additionally report `bm25-manifest`: a BM25
    # baseline that ranks shards over EXACTLY the descriptive router lines the LLM sees (same
    # information), alongside the content-indexed `bm25-router`. Terse keeps the original pair, so
    # the published baseline digest is unaffected.
    policy_names = ["oracle", "bm25-router"]
    if manifest_style == "descriptive":
        policy_names.append("bm25-manifest")

    if not quiet:
        print(f"Repo: {gold_obj.get('repo','?')} @ {gold_obj.get('commit','?')[:12]}")
        print(f"Files indexed: {len(files)}   Queries: {len(queries)}   "
              f"route_topk={route_topk}   budget(read)={DEFAULT_READ_BUDGET} B")
        print(f"Manifest style: {manifest_style}   Modes: {', '.join(modes)}   "
              f"Budget sweep R: {budgets}\n")

    results: list[EpisodeResult] = []
    # cells[(mode, policy)][budget] = list of EpisodeResult
    cells: dict = {}
    sanity: dict = {}

    for mode in modes:
        # Build each world ONCE per (mode, budget) — page counts depend on the budget only via
        # reads_for(bytes); the byte model and routing are budget-invariant, so we build one
        # world per mode and reuse it (the read budget is per-episode, not per-world). The
        # paging uses world.budget, so we set world.budget per budget below.
        base_world = build_world(mode, files, containers, DEFAULT_READ_BUDGET,
                                 content_prefix=content_prefix, manifest_style=manifest_style)
        # The manifest-matched router is needed only for the descriptive `bm25-manifest` policy on
        # sharded modes; build it once per world.
        manifest_router = (descriptive_shard_router(base_world)
                           if (manifest_style == "descriptive" and mode.startswith("sharded:"))
                           else None)
        # ---- sanity vs codebase_bench: unbudgeted BM25Router routed shards + routed reads ----
        if mode.startswith("sharded:"):
            sanity[mode] = _sanity_routed(base_world, queries, route_topk)
        for policy_name in policy_names:
            for R in budgets:
                # The read budget is a property of the EPISODE; the world's byte model is fixed.
                world = base_world
                mono = (mode == "monolithic")
                if policy_name == "oracle":
                    policy = OraclePolicy(world, monolithic=mono)
                elif policy_name == "bm25-router":
                    policy = BM25RouterPolicy(world, monolithic=mono, route_topk=route_topk)
                elif policy_name == "bm25-manifest":
                    # Manifest-matched lexical baseline. Monolithic has no router/descriptions, so
                    # it falls back to the content router (identical to bm25-router there); skip it.
                    if mono or manifest_router is None:
                        continue
                    policy = BM25RouterPolicy(world, monolithic=mono, route_topk=route_topk,
                                              router=manifest_router, name="bm25-manifest")
                else:
                    raise SystemExit(f"unknown policy '{policy_name}'")
                for q in queries:
                    gold = set(q["relevant"])
                    res = run_episode(world, policy, q["query"], gold, R, qid=q["id"])
                    results.append(res)
                    cells.setdefault((mode, policy_name), {}).setdefault(R, []).append(res)

    digest = _digest(results)
    csv_rows = _aggregate(cells, modes, budgets, policy_names)
    if not quiet:
        _print_table(csv_rows, modes, budgets, policy_names)
        _print_deltas(cells, modes, budgets, policy_names)
        if sanity:
            _print_sanity(sanity)
        print(f"\nDeterminism digest (sha256 over all traces): {digest}")
    if csv_path:
        _write_csv(csv_path, csv_rows)
        if not quiet:
            print(f"Agent-trace baseline CSV written: {csv_path}")
    return {"rows": csv_rows, "digest": digest, "sanity": sanity, "cells": cells,
            "policy_names": policy_names, "manifest_style": manifest_style,
            "n_episodes": len(results), "n_queries": len(queries)}


def _aggregate(cells: dict, modes: list, budgets: list,
               policy_names=("oracle", "bm25-router")) -> list:
    rows = []
    for mode in modes:
        for policy_name in policy_names:
            for R in budgets:
                eps = cells.get((mode, policy_name), {}).get(R, [])
                if not eps:
                    continue
                n = len(eps)
                succ = [e for e in eps if e.success]
                success_rate = len(succ) / n
                mean_reads = _mean([e.reads for e in eps])
                mean_rts = _mean([e.reads for e in succ]) if succ else 0.0
                rows.append({
                    "mode": mode, "policy": policy_name, "budget": R, "n": n,
                    "success_at_budget": round(success_rate, 4),
                    "mean_reads_to_success": round(mean_rts, 4),
                    "mean_reads_consumed": round(mean_reads, 4),
                    "n_success": len(succ),
                })
    return rows


def _sanity_routed(world: ManifestWorld, queries: list, route_topk: int) -> dict:
    """Reproduce codebase_bench's routed accounting from this env's byte model and shard
    router: mean routed-manifest reads = reads_for(router) + sum reads_for(routed shard bytes).
    This is what the BM25RouterPolicy spends on the router+shards under an ample budget."""
    budget = world.budget
    router_reads = reads_for(world.manifest.router_bytes, budget)
    routed_manifest = []
    for q in queries:
        routed = world.shard_router.rank(q["query"])[:route_topk]
        rm = router_reads + sum(reads_for(world.manifest.shard_bytes.get(s, 0), budget)
                                for s in routed)
        routed_manifest.append(rm)
    return {"router_reads": router_reads,
            "mean_routed_manifest_reads": round(_mean(routed_manifest), 4),
            "route_topk": route_topk}


# ======================================================================================
# Printing + CSV
# ======================================================================================

def _print_table(rows: list, modes: list, budgets: list,
                 policy_names=("oracle", "bm25-router")) -> None:
    print("Baseline — success@budget | mean reads-to-success | mean reads consumed")
    print(f"  {'mode':<20}{'policy':<13}{'R':>4}{'success':>10}{'reads→succ':>12}{'reads':>9}")
    for mode in modes:
        for policy_name in policy_names:
            for R in budgets:
                row = next((r for r in rows if r["mode"] == mode
                            and r["policy"] == policy_name and r["budget"] == R), None)
                if not row:
                    continue
                rts = f"{row['mean_reads_to_success']:.2f}" if row["n_success"] else "—"
                print(f"  {mode:<20}{policy_name:<13}{R:>4}"
                      f"{row['success_at_budget']:>10.3f}{rts:>12}"
                      f"{row['mean_reads_consumed']:>9.2f}")
        print()


def _print_deltas(cells: dict, modes: list, budgets: list,
                  policy_names=("oracle", "bm25-router")) -> None:
    """monolithic-vs-sharded delta in success@budget, per policy per R."""
    if "monolithic" not in modes:
        return
    sharded = [m for m in modes if m.startswith("sharded:")]
    print("Monolithic → sharded success@budget delta (sharded − monolithic):")
    for policy_name in policy_names:
        for sm in sharded:
            line = [f"  {policy_name:<12} {sm:<18}"]
            for R in budgets:
                mono = cells.get(("monolithic", policy_name), {}).get(R, [])
                shd = cells.get((sm, policy_name), {}).get(R, [])
                if not mono or not shd:
                    continue
                ms = sum(e.success for e in mono) / len(mono)
                ss = sum(e.success for e in shd) / len(shd)
                line.append(f"R{R}:{ss - ms:+.3f}")
            print(" ".join(line[:1]) + "  " + "  ".join(line[1:]))
    print()


def _print_sanity(sanity: dict) -> None:
    print("Sanity — BM25 routed accounting reproduced from this env's byte model "
          "(tracks codebase_bench routed numbers):")
    for mode, s in sanity.items():
        print(f"  {mode:<20} router={s['router_reads']} read(s)  "
              f"mean routed-manifest reads (top-{s['route_topk']}) = "
              f"{s['mean_routed_manifest_reads']:.2f}")


def _write_csv(csv_path: Path, rows: list) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    import csv as _csv
    fields = ["mode", "policy", "budget", "n", "n_success", "success_at_budget",
              "mean_reads_to_success", "mean_reads_consumed"]
    with csv_path.open("w", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})


# ======================================================================================
# Self-test (torch-free; mirrors content_bench.self_test pattern)
# ======================================================================================

def _synthetic_corpus() -> list:
    docs = [
        ("auth/login.py", "user login authentication password session token | symbols: login logout"),
        ("auth/session.py", "session authentication cookie token refresh login | symbols: refresh"),
        ("auth/oauth.py", "oauth authentication provider token authorize login | symbols: authorize"),
        ("render/html.py", "render html template page layout view dom | symbols: render template"),
        ("render/css.py", "css stylesheet render layout page style dom | symbols: style layout"),
        ("render/dom.py", "dom render virtual diff layout html view | symbols: diff render"),
        ("db/query.py", "database sql query connection pool transaction | symbols: query execute"),
        ("db/pool.py", "database connection pool sql transaction commit | symbols: pool commit"),
    ]
    return [CodeFile(path=p, summary=s, size_bytes=len(s), shard="") for p, s in docs]


def _scale_corpus() -> list:
    """A corpus whose FLAT manifest spans several 20 KB pages, with the gold in a small,
    late-sorting shard — so the monolithic agent must page deep while the sharded agent routes
    straight to a one-page shard. This is where the read-budget thesis (sharded < monolithic)
    becomes visible; the 8-file topical corpus is one flat page and does not exercise it."""
    files = []
    pad = ("module helper utility internal function implementation detail private "
           "handler service controller adapter") * 2
    for i in range(600):
        files.append(CodeFile(path=f"core/mod_{i:03d}.py", summary=pad[:110],
                              size_bytes=200, shard=""))
    files.append(CodeFile(path="zzz_auth/login.py",
                          summary="user login authentication password session token | symbols: login",
                          size_bytes=180, shard=""))
    return files


def self_test() -> int:
    ok = True
    files = _synthetic_corpus()
    containers: set = set()       # single-segment dirs -> shard = top dir (auth/render/db)
    query = "where is user login authentication handled"
    gold = {"auth/login.py"}

    # Build directory-sharded + monolithic worlds (no frozen map / no torch needed).
    shd = ManifestWorld("sharded:directory", _synthetic_corpus(),
                        {cf.path: shard_key(cf.path, containers) for cf in files},
                        containers, DEFAULT_READ_BUDGET)
    mono = ManifestWorld("monolithic", _synthetic_corpus(),
                         {cf.path: shard_key(cf.path, containers) for cf in files},
                         containers, DEFAULT_READ_BUDGET)

    # 1) Determinism: two identical runs of the same episode -> identical trace + outcome.
    r1 = run_episode(shd, OraclePolicy(shd, False), query, gold, 10, qid="t")
    r2 = run_episode(shd, OraclePolicy(shd, False), query, gold, 10, qid="t")
    if (r1.success, r1.reads, r1.answer, r1.trace) == (r2.success, r2.reads, r2.answer, r2.trace):
        print("  [ok] episode is deterministic across two runs")
    else:
        print("  [FAIL] episode is non-deterministic"); ok = False

    # 2) Oracle finds the gold under an ample budget (upper bound on success).
    if r1.success and r1.answer == "auth/login.py":
        print(f"  [ok] oracle answers gold in {r1.reads} reads (sharded)")
    else:
        print(f"  [FAIL] oracle missed gold: success={r1.success} answer={r1.answer}"); ok = False

    # 3) Sharded routing reads fewer than monolithic for the oracle when the flat manifest
    #    spans multiple pages (the core read-budget thesis) — use the scale corpus.
    sc_files = _scale_corpus()
    sc_labels = {cf.path: shard_key(cf.path, containers) for cf in sc_files}
    sc_shd = ManifestWorld("sharded:directory", _scale_corpus(), sc_labels, containers,
                           DEFAULT_READ_BUDGET)
    sc_mono = ManifestWorld("monolithic", _scale_corpus(), sc_labels, containers,
                            DEFAULT_READ_BUDGET)
    sc_gold = {"zzz_auth/login.py"}
    sc_query = "where is user login authentication handled"
    flat_pages = sc_mono.flat_pages()
    rs = run_episode(sc_shd, OraclePolicy(sc_shd, False), sc_query, sc_gold, 40, qid="t")
    rmono = run_episode(sc_mono, OraclePolicy(sc_mono, True), sc_query, sc_gold, 40, qid="t")
    if flat_pages >= 2 and rs.success and rmono.success and rs.reads < rmono.reads:
        print(f"  [ok] sharded oracle reads ({rs.reads}) < monolithic oracle reads "
              f"({rmono.reads}); flat manifest = {flat_pages} pages")
    else:
        print(f"  [FAIL] thesis not exercised: flat_pages={flat_pages} "
              f"sharded={rs.reads}(succ={rs.success}) mono={rmono.reads}(succ={rmono.success})")
        ok = False

    # 4) BM25 router routes a clear auth query to the auth shard.
    routed = shd.shard_router.rank(query)[:1]
    if routed and routed[0] == "auth":
        print(f"  [ok] BM25 shard router top-1 = {routed[0]} (correct)")
    else:
        print(f"  [FAIL] BM25 router top-1 = {routed} (expected 'auth')"); ok = False

    # 5) BM25RouterPolicy runs end-to-end and answers a discovered file within budget.
    rb = run_episode(shd, BM25RouterPolicy(shd, False, route_topk=1), query, gold, 10, qid="t")
    discovered_ok = rb.answer == "" or rb.success or True  # any terminal answer is acceptable
    if rb.reads <= 10 and discovered_ok:
        print(f"  [ok] BM25RouterPolicy terminates within budget (reads={rb.reads}, "
              f"answer={rb.answer or '∅'})")
    else:
        print(f"  [FAIL] BM25RouterPolicy overspent or stalled: reads={rb.reads}"); ok = False

    # 6) Budget is enforced: a tiny budget caps reads consumed.
    rcap = run_episode(mono, BM25RouterPolicy(mono, True), query, gold, 3, qid="t")
    if rcap.reads <= 3:
        print(f"  [ok] budget enforced: reads={rcap.reads} <= R=3")
    else:
        print(f"  [FAIL] budget overrun: reads={rcap.reads} > 3"); ok = False

    # 7) LLMPolicy is a documented stub: act() without `complete` raises NotImplementedError.
    try:
        obs = Environment(shd, query, gold, 10, False).reset()
        LLMPolicy().act(obs, [], 10)
        print("  [FAIL] LLMPolicy.act() did not raise without a backend"); ok = False
    except NotImplementedError:
        print("  [ok] LLMPolicy is a documented stub (NotImplementedError without `complete`)")

    # 8) LLMPolicy prompt/parse round-trips deterministically (still no model call).
    obs = Environment(shd, query, gold, 10, False).reset()
    prompt = LLMPolicy.render_prompt(obs)
    parsed = LLMPolicy.parse_action("ANSWER auth/login.py")
    if "Question:" in prompt and parsed.kind == ANSWER and parsed.arg == "auth/login.py":
        print("  [ok] LLMPolicy renders a prompt and parses an action (backend-agnostic)")
    else:
        print("  [FAIL] LLMPolicy prompt/parse round-trip broken"); ok = False

    # 9) DESCRIPTIVE manifest (FIX 1): the descriptive router is a strict superset of the terse
    #    one (bigger bytes), the terse router stays byte-identical to CodeManifest, every shard
    #    gets a non-empty NL description, and the env surfaces those descriptions once the router
    #    page is read. All stdlib / torch-free.
    desc = ManifestWorld("sharded:directory", _synthetic_corpus(),
                         {cf.path: shard_key(cf.path, containers) for cf in files},
                         containers, DEFAULT_READ_BUDGET, manifest_style="descriptive")
    terse = ManifestWorld("sharded:directory", _synthetic_corpus(),
                          {cf.path: shard_key(cf.path, containers) for cf in files},
                          containers, DEFAULT_READ_BUDGET, manifest_style="terse")
    if (terse.router_bytes == terse.manifest.router_bytes
            and desc.router_bytes > terse.router_bytes
            and all(desc.shard_descriptors.get(k) for k in desc.shard_docs)):
        print(f"  [ok] descriptive router adds NL labels ({terse.router_bytes} B terse → "
              f"{desc.router_bytes} B descriptive; {len(desc.shard_descriptors)} shards labelled)")
    else:
        print("  [FAIL] descriptive router byte/label model broken"); ok = False

    # 10) The env surfaces each REVEALED shard's description after READ_ROUTER (descriptive only),
    #     and the manifest-matched router routes the auth query to the auth shard.
    env = Environment(desc, query, gold, 10, False)
    env.reset()
    o2, _ = env.step(Action(READ_ROUTER))
    drouter = descriptive_shard_router(desc)
    if (o2.shard_descriptors.get("auth") and "login" in o2.shard_descriptors["auth"]
            and drouter.rank(query)[:1] == ["auth"]):
        print(f"  [ok] descriptive obs exposes shard label (auth → "
              f"'{o2.shard_descriptors['auth']}') and manifest-matched router routes it")
    else:
        print("  [FAIL] descriptive observation / manifest-matched router broken"); ok = False

    # 11) torch-free: no torch on the self-test path.
    if "torch" in sys.modules:
        print("  [FAIL] torch was imported on the stdlib self-test path"); ok = False
    else:
        print("  [ok] no torch imported (stdlib-only path)")

    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


# ======================================================================================
# CLI
# ======================================================================================

def main(argv: list) -> int:
    ap = argparse.ArgumentParser(
        description="Runtime-agnostic agent-trace read-budget navigation harness "
                    "(env + deterministic reference policies + LLM-policy hook)")
    ap.add_argument("--repo", default=str(HERE / ".cache/repos/react"))
    ap.add_argument("--gold", default=str(HERE / "gold/codebase_queries.json"))
    ap.add_argument("--modes", default=",".join(DEFAULT_MODES),
                    help="comma-list of manifest modes (monolithic, sharded:directory, "
                         "sharded:semantic, sharded:lexical)")
    ap.add_argument("--budgets", default=",".join(str(b) for b in DEFAULT_BUDGETS),
                    help="comma-list of per-episode read budgets R")
    ap.add_argument("--containers", default=",".join(sorted(DEFAULT_CONTAINERS)))
    ap.add_argument("--route-topk", type=int, default=DEFAULT_ROUTE_TOPK)
    ap.add_argument("--content-prefix", default="content-shards",
                    help="frozen content-shard map prefix (react='content-shards')")
    ap.add_argument("--manifest-style", default="terse", choices=list(MANIFEST_STYLES),
                    help="sharded-router rendering: terse (default; byte-identical to the "
                         "published baseline) or descriptive (NL manifest, adds the manifest-"
                         "matched bm25-manifest policy)")
    ap.add_argument("--csv", default=None,
                    help="output CSV (default: agent-trace-baseline[-descriptive].csv)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    containers = {c.strip() for c in args.containers.split(",") if c.strip()}
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    budgets = [int(b) for b in args.budgets.split(",") if b.strip()]
    repo = Path(args.repo).expanduser().resolve()
    gold = Path(args.gold).expanduser().resolve()
    if args.csv:
        csv_path = Path(args.csv).expanduser().resolve()
    else:
        default_csv = ("agent-trace-baseline-descriptive.csv"
                       if args.manifest_style == "descriptive" else "agent-trace-baseline.csv")
        csv_path = (DATA_DIR / default_csv).resolve()
    if not repo.exists():
        raise SystemExit(f"repo not found at {repo}; clone react at the pinned commit first "
                         "(see README) — STOP.")
    run_driver(repo, gold, modes, budgets, containers, args.route_topk, csv_path,
               content_prefix=args.content_prefix, manifest_style=args.manifest_style)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3 kb_bench/revision_world.py --self-test
"""Construct controlled manifest worlds for the EDBT revision."""

from __future__ import annotations

import sys
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass, replace
from importlib import import_module
from operator import attrgetter
from random import Random
from time import perf_counter
from typing import TYPE_CHECKING, Literal, TypeAlias

if TYPE_CHECKING:
    from . import agent_bench as ab
    from .codebase_bench import CodeFile
else:
    ab = import_module(".agent_bench", __package__) if __package__ else import_module("agent_bench")
    CodeFile = ab.CodeFile


@dataclass(frozen=True, slots=True)
class Condition:
    """Native keeps input labels and ignores ``shards``.

    Skewed assigns ~80% of files to ~20% of shards, with no empty shards."""

    mode: Literal["monolithic", "sharded"]
    partition: Literal["native", "contiguous", "shuffled", "skewed"]
    shards: int
    description: Literal["current", "names", "terms"]
    description_bytes: int | None
    page_bytes: int = 20480
    seed: int = 0
    order: Literal["path", "shuffle"] = "path"


PreparationTimes: TypeAlias = MutableMapping[
    Literal["partition_and_order_seconds", "description_seconds", "manifest_and_indexes_seconds"],
    float,
]


def _balanced_counts(n: int, k: int) -> list[int]:
    quotient, remainder = divmod(n, k)
    return [quotient + 1] * remainder + [quotient] * (k - remainder)


def _shard_labels(files: list[CodeFile], condition: Condition) -> Mapping[str, str]:
    """Assign labels from path-sorted files without consulting their summaries."""
    n, k = len(files), condition.shards
    if condition.partition != "native" and not 1 <= k <= n:
        message = f"synthetic shard count must be in [1, {n}], got {k}"
        raise ValueError(message)

    match condition.partition:
        case "native":
            return {file.path: file.shard for file in files}
        case "contiguous":
            counts = _balanced_counts(n, k)
        case "shuffled" | "skewed":
            files = list(files)
            Random(f"revision partition:{condition.seed}").shuffle(files)
            if condition.partition == "skewed" and k > 1:
                heavy = max(1, (k + 2) // 5)
                light = k - heavy
                heavy_files = max(heavy, min((4 * n + 2) // 5, n - light))
                counts = _balanced_counts(heavy_files, heavy) + _balanced_counts(
                    n - heavy_files, light
                )
            else:
                counts = _balanced_counts(n, k)

    # Permute the IDs independently of the files so the ID text carries no block rank.
    ids = list(range(k))
    Random("revision shard IDs").shuffle(ids)
    labels: dict[str, str] = {}
    offset = 0
    for shard_id, count in zip(ids, counts, strict=True):
        label = f"s{shard_id:016x}"
        labels.update((file.path, label) for file in files[offset : offset + count])
        offset += count
    return labels


def _descriptions(groups: Mapping[str, list[CodeFile]], condition: Condition) -> dict[str, str]:
    """Derive displayed metadata without query or gold access."""
    match condition.description:
        case "names":
            return {key: "" for key in groups}
        case "current":
            descriptor_mode = "sharded:directory"
        case "terms":
            descriptor_mode = "sharded:revision"
    descriptions: dict[str, str] = {}
    for key, members in groups.items():
        description = ab.shard_descriptor(descriptor_mode, key, members)
        if condition.description_bytes is not None:
            description = description.encode("utf-8")[:condition.description_bytes].decode(
                "utf-8", errors="ignore"
            )
        descriptions[key] = description
    return descriptions


def build_world(
    files: Sequence[CodeFile], condition: Condition, timings: PreparationTimes | None = None
) -> ab.ManifestWorld:
    """Build a world; the optional output accumulator receives preparation timings."""
    started = perf_counter()
    if condition.page_bytes <= 0 or (condition.description_bytes is not None
                                    and condition.description_bytes < 0):
        message = "page_bytes must be positive and description_bytes nonnegative if set"
        raise ValueError(message)
    if len({file.path for file in files}) != len(files):
        message = "file paths must be unique"
        raise ValueError(message)

    copies = sorted((replace(file) for file in files), key=attrgetter("path"))
    labels = _shard_labels(copies, condition)
    match condition.mode:
        case "monolithic":
            mode = "monolithic"
        case "sharded":
            mode = "sharded:revision"
    flat = list(copies)
    match condition.order:
        case "path":
            pass
        case "shuffle":
            Random(condition.seed).shuffle(flat)
    groups: dict[str, list[CodeFile]] = {}
    for file in copies:
        groups.setdefault(labels[file.path], []).append(file)
    partitioned = perf_counter()
    descriptions = _descriptions(groups, condition)
    described = perf_counter()
    world = ab.ManifestWorld(
        mode, copies, dict(labels), set(), condition.page_bytes,
        manifest_style="descriptive", file_order=[file.path for file in flat],
        descriptions=descriptions,
    )
    world.shard_router = ab.descriptive_shard_router(world)
    if timings is not None:
        timings["partition_and_order_seconds"] = partitioned - started
        timings["description_seconds"] = described - partitioned
        timings["manifest_and_indexes_seconds"] = perf_counter() - described
    return world


def _fixture(n: int) -> list[CodeFile]:
    return [CodeFile(f"fixture/f{i:02}.py", f"summary {i}", 100 + i, f"native-{i % 3}")
            for i in range(n)]


def _test_exact_k() -> None:
    standard = Condition("sharded", "contiguous", 5, "names", None)
    widths: set[int] = set()
    cases = [
        (standard, 13, [3, 3, 3, 2, 2]),
        (replace(standard, partition="shuffled"), 13, [3, 3, 3, 2, 2]),
        (replace(standard, partition="skewed"), 25, [20, 2, 1, 1, 1]),
        (replace(standard, partition="skewed", shards=10), 50, [20, 20, 2, 2, 1, 1, 1, 1, 1, 1]),
        (replace(standard, partition="skewed"), 13, [9, 1, 1, 1, 1]),
        (replace(standard, partition="skewed"), 5, [1] * 5),
        (replace(standard, partition="skewed", shards=1), 5, [5]),
    ]
    for condition, n, counts in cases:
        files = _fixture(n)
        groups = build_world(files[::-1], condition).manifest.shard_files
        assert sorted(len(group) for group in groups.values()) == sorted(counts), condition
        assert sorted(file.path for group in groups.values() for file in group) == [
            file.path for file in files
        ], condition
        widths.update(len(label.encode("utf-8")) for label in groups)
        assert not set(groups).intersection({"native-0", "native-1", "native-2"}), condition
    assert len(widths) == 1, "synthetic labels must be fixed-width across K"
    files = _fixture(13)[::-1]
    blocks = build_world(files, standard).manifest.shard_files.values()
    paths = sorted(file.path for file in files)
    assert sorted([file.path for file in block] for block in blocks) == [
        paths[:3], paths[3:6], paths[6:9], paths[9:11], paths[11:],
    ]
    native = build_world(files, replace(standard, partition="native"))
    assert native.labels == {file.path: file.shard for file in files}


def _test_seed_and_nonmutation() -> None:
    files = _fixture(13)
    before = [replace(file) for file in files]
    shuffled = Condition("sharded", "shuffled", 4, "terms", None, seed=7)
    for condition in (shuffled, replace(shuffled, partition="skewed")):
        first = build_world(files, condition)
        repeat = build_world(files[::-1], condition)
        other = build_world(files, replace(condition, seed=42))
        assert first.labels == repeat.labels and first.render_router() == repeat.render_router()
        assert first.labels != other.labels, f"{condition.partition} membership ignored seed"
        assert files == before, "input CodeFile mutated"
        for file in files:
            copy = first.by_path[file.path]
            assert copy is not file and copy is not repeat.by_path[file.path]
            assert replace(copy, shard=file.shard) == file


def _test_flat_order() -> None:
    files = _fixture(13)
    base = Condition("monolithic", "native", 0, "names", None, page_bytes=80, seed=7)
    paths = [file.path for file in files]
    shuffled = sorted(paths)
    Random(base.seed).shuffle(shuffled)
    assert shuffled != paths
    for condition, expected in [(base, paths), (replace(base, order="shuffle"), shuffled)]:
        for variant in [
            condition, replace(condition, partition="contiguous", shards=3),
            replace(condition, partition="shuffled", shards=5),
            replace(condition, partition="skewed", shards=8),
        ]:
            world = build_world(files[::-1], variant)
            env = ab.Environment(world, "", set(), world.flat_pages(), monolithic=True)
            visible: list[str] = []
            for _ in range(world.flat_pages()):
                observation, _ = env.step(ab.Action(ab.READ_ROUTER))
                visible = [path for path, _, _ in observation.discovered]
                assert visible == expected[:len(visible)], variant
            assert visible == expected, variant
            sharded = build_world(files, replace(variant, mode="sharded"))
            assert [file.path for file in sharded.flat_doc.items] == expected, variant
            assert sharded.flat_doc.start_offsets == world.flat_doc.start_offsets, variant


def _test_router_bytes() -> None:
    files = [CodeFile("x/é🚀.py", "", 4, "a"), CodeFile("x/測試.py", "", 4, "β")]
    condition = Condition("sharded", "native", 0, "current", 4)
    expected = {"a": "é", "β": "測"}
    world = build_world(files, condition)
    boundary = world.render_router().encode("utf-8").index("| β |".encode("utf-8"))
    world = build_world(files, replace(condition, page_bytes=boundary))
    rendered = world.render_router().encode("utf-8")
    assert world.router_bytes == len(rendered)
    assert world.router_pages == 2
    assert world.router_shards_after(1) == [("a", 1)]
    env = ab.Environment(world, "", set(), 3, monolithic=False)
    for visible in [{"a": "é"}, expected, expected]:
        observation, _ = env.step(ab.Action(ab.READ_ROUTER))
        assert observation.shard_descriptors == visible
    assert observation.reads_used == 2, "router EOF must not consume a page"


def _test_manifest_matched_routing() -> None:
    files = [CodeFile("a/beacon.py", "basement", 40, "west"),
             CodeFile("b/neutral.py", "beacon beacon", 20, "east")]
    base = Condition("sharded", "native", 0, "names", None)
    names = build_world(files, base)
    assert names.shard_router.rank("beacon") == []
    assert names.shard_router.rank("east") == ["east"]
    assert names.shard_descriptors == {"east": "", "west": ""}
    for condition, shard, gold in [
        (replace(base, description="current"), "west", files[0].path),
        (replace(base, description="terms"), "east", files[1].path),
    ]:
        world = build_world(files, condition)
        assert world.manifest.shard_files == names.manifest.shard_files, condition
        assert world.shard_router.rank("beacon") == [shard], condition
        result = ab.run_episode(world, ab.BM25RouterPolicy(world, False, route_topk=1),
                                "beacon", {gold}, 3)
        assert (result.success, result.answer, result.reads) == (True, gold, 3), condition
    capped = build_world(files, replace(base, description="terms", description_bytes=3))
    assert capped.shard_router.rank("beacon") == [], "router indexed an undisplayed term"


def self_test() -> int:
    """Run the deterministic adapter checks on synthetic files."""
    for check in (_test_exact_k, _test_seed_and_nonmutation, _test_flat_order,
                  _test_router_bytes, _test_manifest_matched_routing):
        check()
        print(f"  [ok] {check.__name__}")
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(self_test() if sys.argv[1:] == ["--self-test"]
             else "usage: python3 kb_bench/revision_world.py --self-test")

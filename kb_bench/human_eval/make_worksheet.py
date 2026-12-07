#!/usr/bin/env python3
"""Export blind worksheets; use --handoff-dir to include instructions and pinned trees."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kb_bench.human_eval.study import CORPORA, HERE, Gold, Query, StudyInputError, load_gold

OUT: Final = HERE / "worksheets"
COLS: Final = ("id", "query", "answer_file_path", "notes")


class Arguments(argparse.Namespace):
    handoff_dir: Path | None = None
    self_test: bool = False


def write_worksheet(path: Path, gold: Gold) -> None:
    """Write only prompt metadata and blank response fields."""
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(COLS)
        writer.writerows((q.id, q.prompt, "", "") for q in gold.queries)
    print(f"wrote {path}  ({len(gold.queries)} queries, blind)")


def write_all(handoff_dir: Path | None = None) -> None:
    """Regenerate tracked CSVs, or put only labeler-facing files in a new directory."""
    worksheets: dict[str, Gold] = {}
    sources = ["# Source snapshots", "", "Browse the repository trees at these commits.", ""]
    for corpus in CORPORA:
        single = load_gold(corpus, multi=False)
        multi = load_gold(corpus, multi=True)
        if (single.repo, single.commit) != (multi.repo, multi.commit):
            raise StudyInputError(f"{corpus}: single and multi worksheets have different source pins")
        if {q.id for q in single.queries} & {q.id for q in multi.queries}:
            raise StudyInputError(f"{corpus}: duplicate query IDs across worksheets")
        worksheets[f"{corpus}-queries.csv"] = single
        worksheets[f"{corpus}-multitarget-queries.csv"] = multi
        tree_url = f"https://github.com/{single.repo}/tree/{single.commit}"
        sources.append(f"- **{corpus}** — `{single.repo}` at `{single.commit}`: {tree_url}")

    dest = OUT if handoff_dir is None else handoff_dir
    dest.mkdir(exist_ok=handoff_dir is None)
    for name, gold in worksheets.items():
        write_worksheet(dest / name, gold)
    if handoff_dir is not None:
        instructions = "LABELER-INSTRUCTIONS.md"
        _ = (dest / instructions).write_text((HERE / instructions).read_text(encoding="utf-8"), encoding="utf-8")
        _ = (dest / "SOURCES.md").write_text("\n".join(sources) + "\n", encoding="utf-8")


def self_test() -> int:
    for corpus in CORPORA:
        for multi in (False, True):
            assert load_gold(corpus, multi=multi).queries
    gold = Gold("fixture/source", "fixture-commit",
                (Query("fixture-01", 'Explain "this", please.', frozenset({"private/fixture.ext"})),))
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "blind.csv"
        write_worksheet(path, gold)
        with path.open(encoding="utf-8", newline="") as file:
            assert list(csv.reader(file)) == [
                ["id", "query", "answer_file_path", "notes"],
                ["fixture-01", 'Explain "this", please.', "", ""],
            ], "worksheet CSV exposes fields outside the blind format"
    print("[ok] make_worksheet self-test PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--handoff-dir", type=Path, help="new directory for the standalone blind kit")
    _ = parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(namespace=Arguments())
    if args.self_test:
        return self_test()
    try:
        write_all(args.handoff_dir)
    except (OSError, StudyInputError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

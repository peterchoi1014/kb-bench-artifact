#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Prepare the checksummed BEIR NFCorpus test split without retrieval scoring.

Run: python3 kb_bench/revision_nfcorpus.py --self-test
Run: python3 kb_bench/revision_nfcorpus.py --root DIR --gold-output NEW.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kb_bench.codebase_bench import CodeFile
from kb_bench.revision_data import Corpus, CorpusInputError, decode_json, make_corpus

SOURCE: Final = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip"
)
ARCHIVE_MD5: Final = "a89dba18a62ef92f7d323ec890a0d38d"
SUMMARY_CHARS: Final = 360
SYSTEM_PROMPT: Final = """You are locating a relevant document in a collection.
Given a user's query, identify ONE document that addresses it and return its exact
document ID. This is a document-localization task, not an answer-writing task.

The collection has either a flat manifest or a router followed by shard manifests.
Manifest entries contain opaque document IDs and content-derived summaries.
Shard descriptions are computed from document metadata without using the query.
Each READ action costs one unit of the stated read budget. ANSWER costs nothing.

Use only the manifest information revealed in the observations. Read additional
pages when needed. You may OPEN_FILE or ANSWER only an exact document ID already
shown among the discovered entries. Opening exposes the stored summary. Once you
can identify a relevant document, ANSWER its ID; you need not open it first.
Do not repeat a read that returned no new information.

Reply with exactly one action and nothing else:
READ_ROUTER
READ_SHARD <shard name>
OPEN_FILE <document ID>
ANSWER <document ID>
"""


class Arguments(argparse.Namespace):
    root: Path | None = None
    gold_output: Path | None = None
    self_test: bool = False


def load_documents(root: Path) -> tuple[CodeFile, ...]:
    """Keep opaque IDs and derive summaries from document content alone."""
    files: list[CodeFile] = []
    seen: set[str] = set()
    with (root / "corpus.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            match decode_json(line):
                case {"_id": str() as docid, "title": str() as title, "text": str() as text}:
                    if not docid or docid in seen:
                        raise CorpusInputError(f"duplicate or empty NFCorpus ID: {docid}")
                    content = title + "\n" + text
                    summary = " ".join(content.split())[:SUMMARY_CHARS]
                    files.append(CodeFile(docid, summary, len(content.encode("utf-8")), "documents"))
                    seen.add(docid)
                case _:
                    raise CorpusInputError("malformed NFCorpus document row")
    if not files:
        raise CorpusInputError("empty NFCorpus document collection")
    return tuple(files)


def prepare(root: Path, output: Path) -> Corpus:
    """Normalize every test query; positive published grades define relevance."""
    if output.exists():
        raise CorpusInputError(f"refusing to overwrite frozen query file: {output}")
    files = load_documents(root)
    paths = {file.path for file in files}
    prompts: dict[str, str] = {}
    with (root / "queries.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            match decode_json(line):
                case {"_id": str() as qid, "text": str() as text}:
                    if not qid or qid in prompts or not text.strip():
                        raise CorpusInputError(f"invalid or duplicate NFCorpus query: {qid}")
                    prompts[qid] = text
                case _:
                    raise CorpusInputError("malformed NFCorpus query row")
    relevant: dict[str, list[str]] = {}
    grades: dict[str, dict[str, int]] = {}
    with (root / "qrels" / "test.tsv").open(encoding="utf-8", newline="") as handle:
        rows = csv.DictReader(handle, delimiter="\t")
        for row in rows:
            qid, docid, score = row["query-id"], row["corpus-id"], int(row["score"])
            if qid not in prompts or docid not in paths:
                raise CorpusInputError(f"qrel references an absent query/document: {qid}/{docid}")
            query_grades = grades.setdefault(qid, {})
            if docid in query_grades:
                raise CorpusInputError(f"duplicate NFCorpus judgment: {qid}/{docid}")
            query_grades[docid] = score
            _ = relevant.setdefault(qid, [])
            if score > 0:
                relevant[qid].append(docid)
    if not relevant or any(not targets for targets in relevant.values()):
        raise CorpusInputError("each NFCorpus test query must have a positive judgment")
    source_files = ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv")
    payload = {
        "repo": "BEIR/nfcorpus",
        "commit": "archive-md5:" + ARCHIVE_MD5,
        "_protocol": (
            "All published BEIR NFCorpus test queries; relevant iff published score > 0. "
            "Link-derived qrels are external judgments, not human annotations. "
            "Opaque document IDs are preserved. No outcome-based query selection."
        ),
        "_source": {
            "url": SOURCE,
            "archive_md5": ARCHIVE_MD5,
            "summary_characters": SUMMARY_CHARS,
            "sha256": {
                name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                for name in source_files
            },
        },
        "queries": [
            {"id": qid, "query": prompts[qid], "relevant": sorted(relevant[qid]),
             "published_grades": grades[qid]}
            for qid in sorted(relevant)
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    _ = output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return make_corpus("nfcorpus-beir", files, output)


def self_test() -> None:
    """Exercise published-grade interpretation and complete source coverage."""
    with TemporaryDirectory(prefix="nfcorpus-fixture-") as directory:
        root = Path(directory)
        (root / "qrels").mkdir()
        documents = [
            {"_id": "MED-A", "title": "Title A", "text": "Content A"},
            {"_id": "MED-B", "title": "Title B", "text": "Content B"},
        ]
        _ = (root / "corpus.jsonl").write_text(
            "\n".join(json.dumps(row) for row in documents) + "\n", encoding="utf-8"
        )
        _ = (root / "queries.jsonl").write_text(
            '{"_id":"Q1","text":"Which document?"}\n', encoding="utf-8"
        )
        judgments = root / "qrels" / "test.tsv"
        _ = judgments.write_text(
            "query-id\tcorpus-id\tscore\nQ1\tMED-A\t2\nQ1\tMED-B\t0\n", encoding="utf-8"
        )
        corpus = prepare(root, root / "frozen.json")
        assert [file.path for file in corpus.files] == ["MED-A", "MED-B"]
        assert corpus.queries[0].relevant == ("MED-A",)
        assert corpus.files[0].summary == "Title A Content A"
        _ = judgments.write_text(
            "query-id\tcorpus-id\tscore\nQ1\tMISSING\t2\n", encoding="utf-8"
        )
        try:
            _ = prepare(root, root / "invalid.json")
        except CorpusInputError as error:
            assert "absent" in error.reason
        else:
            raise AssertionError("an absent judged document was silently dropped")
        assert not (root / "invalid.json").exists()
    print("PASS revision_nfcorpus: published grades, opaque IDs, complete coverage")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--root", type=Path)
    _ = parser.add_argument("--gold-output", type=Path)
    _ = parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(namespace=Arguments())
    if args.self_test:
        self_test()
        return
    if args.root is None or args.gold_output is None:
        parser.error("--root and --gold-output are required")
    corpus = prepare(args.root, args.gold_output)
    print(json.dumps({
        "corpus": corpus.name, "documents": len(corpus.files), "queries": len(corpus.queries),
        "source_sha256": corpus.source_digest, "gold_sha256": corpus.gold_digest,
        "gold_path": str(args.gold_output),
    }, indent=2))


if __name__ == "__main__":
    main()

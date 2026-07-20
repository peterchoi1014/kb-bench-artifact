#!/usr/bin/env python3
"""locbench_corpus.py — single-file query->file gold from LocBench (third localization benchmark).

Builds the same single-target gold as `swebench_corpus.py` but from LocBench (Loc-Bench_V1, the
LocAgent benchmark), a third, independently curated issue->file localization set. Used to test the
whether-to-shard rule's NO-SHARD side on balanced small-flat-manifest corpora (dask, sqlglot). Reuses
the IDENTICAL query-cleaning + content-hash recipe from `swebench_corpus`. See
`results/PREREG-regime-locbench-noshard.md`.

Usage:
  python3 kb_bench/locbench_corpus.py --self-test
  python3 kb_bench/locbench_corpus.py --repo dask/dask \
      --corpus-dir kb_bench/.cache/repos/dask --gold-out kb_bench/gold/locbench_dask.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from swebench_corpus import _gold_py_file, _clean_issue, _content_hash  # noqa: E402

DATASET = "czlll/Loc-Bench_V1"
PARQUET_FILE = "data/test-00000-of-00001.parquet"


def _load_rows(repo: str):
    try:
        from huggingface_hub import hf_hub_download, HfApi
        import pyarrow.parquet as pq
    except Exception as e:  # pragma: no cover
        raise SystemExit(f"STOP: needs huggingface_hub + pyarrow. Import error: {e!r}")
    sha = HfApi().dataset_info(DATASET).sha
    path = hf_hub_download(DATASET, PARQUET_FILE, repo_type="dataset", revision=sha)
    table = pq.read_table(path, columns=["repo", "instance_id", "base_commit", "patch",
                                         "problem_statement", "created_at"])
    cols = {c: table.column(c).to_pylist() for c in table.column_names}
    rows = []
    for i in range(len(cols["repo"])):
        if cols["repo"][i] != repo:
            continue
        gold = _gold_py_file(cols["patch"][i])
        if not gold:
            continue
        rows.append({"instance_id": cols["instance_id"][i], "base_commit": cols["base_commit"][i],
                     "gold": gold, "problem_statement": cols["problem_statement"][i],
                     "created_at": str(cols["created_at"][i])})
    if not rows:
        raise SystemExit(f"STOP: no single-.py-file instances for {repo!r} in {DATASET}.")
    return rows, sha


def build_gold(repo: str, corpus_dir: Path) -> dict:
    rows, sha = _load_rows(repo)
    pin = max(rows, key=lambda r: (r["created_at"], r["base_commit"]))["base_commit"]
    present = {str(p.relative_to(corpus_dir)).replace("\\", "/")
               for p in corpus_dir.rglob("*.py") if p.is_file()}
    kept = [r for r in rows if r["gold"] in present]
    if not kept:
        raise SystemExit(f"STOP: none of {len(rows)} gold files for {repo!r} in {corpus_dir}.")
    kept.sort(key=lambda r: r["instance_id"])
    queries = []
    for i, r in enumerate(kept, start=1):
        queries.append({"id": f"locbench-{i:03d}", "class": "external-issue",
                        "query": _clean_issue(r["problem_statement"]),
                        "relevant": [r["gold"]], "instance_id": r["instance_id"]})
    return {
        "repo": repo, "commit": f"locbench@{pin}",
        "_class": "external-issue",
        "_protocol": (
            "EXTERNALLY-AUTHORED gold (third benchmark, NO-SHARD-side test). Queries are GitHub issue "
            f"texts from {DATASET} (LocAgent's LocBench); relevant = the single .py file the fix patch "
            "modifies, present in the pinned clone. Nothing authored by us. Frozen + content-hashed; "
            "scored by the UNCHANGED agent harness."),
        "_source": {"dataset": DATASET, "dataset_sha": sha, "parquet_file": PARQUET_FILE,
                    "pin_base_commit": pin},
        "_corpus": {"n_queries": len(queries)},
        "_content_hash": _content_hash(queries),
        "queries": queries,
    }


def _self_test() -> int:
    one = "--- a/x/foo.py\n+++ b/x/foo.py\n"
    assert _gold_py_file(one) == "x/foo.py"
    print("locbench_corpus --self-test PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--repo")
    ap.add_argument("--corpus-dir")
    ap.add_argument("--gold-out")
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    if not (args.repo and args.corpus_dir and args.gold_out):
        raise SystemExit("--repo, --corpus-dir, --gold-out required (or --self-test)")
    gold = build_gold(args.repo, Path(args.corpus_dir))
    out = Path(args.gold_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(gold, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}  ({len(gold['queries'])} queries)  {gold['_content_hash']}")
    print(f"  pin={gold['_source']['pin_base_commit'][:12]} dataset_sha={gold['_source']['dataset_sha'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

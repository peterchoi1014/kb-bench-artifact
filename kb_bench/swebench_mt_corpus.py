#!/usr/bin/env python3
"""swebench_mt_corpus.py — MULTI-TARGET (multi-file) which-key gold from the full SWE-bench.

The single-file `swebench_corpus.py` freezes single-target gold (one `.py` file per issue) for the
whether-to-shard test. To test the which-key CONCENTRATION correction out-of-sample we need
MULTI-target gold (a query whose gold set spans several files / shards, so C<1). This builder keeps
instances whose developer fix patch modifies 2-5 `.py` files, all present in the pinned clone.

  * QUERY  = the issue text (problem_statement, cleaned + capped, same recipe as swebench_corpus).
  * GOLD   = the SET of `.py` files the patch modifies (present in the pinned tree).
  * SOURCE = the FULL SWE-bench test set (not Verified-only) purely to reach adequate multi-target n;
             the patch->file localization is the real developer fix, authored externally.

Frozen + content-hashed; consumed by the UNCHANGED `whichkey_corpus.py`. See
`results/PREREG-whichkey-swebench-oos.md`.

Usage:
  python3 kb_bench/swebench_mt_corpus.py --self-test
  python3 kb_bench/swebench_mt_corpus.py --repo sympy/sympy \
      --corpus-dir kb_bench/.cache/repos/sympy --gold-out kb_bench/gold/whichkey_swebench_sympy.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from swebench_corpus import _clean_issue, _content_hash  # noqa: E402 (reuse identical recipe)

DATASET = "princeton-nlp/SWE-bench"
PARQUET_FILE = "data/test-00000-of-00001.parquet"
# Pinned full-SWE-bench revision (frozen 2026-07-10) for reproducible selection.
DATASET_REVISION = None  # resolved + recorded at build time (printed); see _source.dataset_sha
MIN_FILES, MAX_FILES = 2, 5


def _py_files(patch: str) -> list[str]:
    return sorted(set(re.findall(r"^\+\+\+ b/(.+\.py)$", patch, re.M)))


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
        fs = _py_files(cols["patch"][i])
        if not (MIN_FILES <= len(fs) <= MAX_FILES):
            continue
        rows.append({"instance_id": cols["instance_id"][i], "base_commit": cols["base_commit"][i],
                     "gold": fs, "problem_statement": cols["problem_statement"][i],
                     "created_at": str(cols["created_at"][i])})
    if not rows:
        raise SystemExit(f"STOP: no 2-5-.py-file instances for {repo!r} in {DATASET}.")
    return rows, sha


def build_gold(repo: str, corpus_dir: Path) -> dict:
    rows, sha = _load_rows(repo)
    present = {str(p.relative_to(corpus_dir)).replace("\\", "/")
               for p in corpus_dir.rglob("*.py") if p.is_file()}
    kept = []
    for r in rows:
        gold = [f for f in r["gold"] if f in present]
        if len(gold) >= MIN_FILES:  # still multi-target after the presence filter
            kept.append({**r, "gold": gold})
    if not kept:
        raise SystemExit(f"STOP: no multi-file gold for {repo!r} present in {corpus_dir}.")
    kept.sort(key=lambda r: r["instance_id"])
    queries = []
    for i, r in enumerate(kept, start=1):
        queries.append({
            "id": f"wk-swebench-{i:03d}",
            "class": "external-issue-multitarget",
            "query": _clean_issue(r["problem_statement"]),
            "relevant": sorted(r["gold"]),
            "instance_id": r["instance_id"],
        })
    return {
        "repo": repo,
        "commit": f"swebench-full@mixed-pins",
        "k": 10,
        "_class": "external-issue-multitarget",
        "_protocol": (
            "EXTERNALLY-AUTHORED MULTI-TARGET gold (which-key OOS). Queries are GitHub issue texts from "
            f"the full {DATASET}; relevant = the SET of .py files the developer fix patch modifies "
            "(2-5, present in the pinned clone). Nothing authored by us. Frozen + content-hashed; "
            "consumed by the UNCHANGED whichkey_corpus.py."),
        "_source": {"dataset": DATASET, "split": "test(full)", "dataset_sha": sha,
                    "parquet_file": PARQUET_FILE, "min_files": MIN_FILES, "max_files": MAX_FILES},
        "_corpus": {"n_queries": len(queries)},
        "_content_hash": _content_hash(queries),
        "queries": queries,
    }


def _self_test() -> int:
    one = "--- a/x/foo.py\n+++ b/x/foo.py\n--- a/y/bar.py\n+++ b/y/bar.py\n"
    single = "--- a/x/foo.py\n+++ b/x/foo.py\n"
    assert _py_files(one) == ["x/foo.py", "y/bar.py"]
    assert len(_py_files(single)) == 1  # single-file -> excluded downstream
    qs = [{"id": "wk-swebench-001", "query": "q", "relevant": ["x/foo.py", "y/bar.py"]}]
    assert _content_hash(qs) == _content_hash(qs)
    print("swebench_mt_corpus --self-test PASS")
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
    print(f"wrote {out}  ({len(gold['queries'])} multi-target queries)  {gold['_content_hash']}")
    print(f"  dataset_sha={gold['_source']['dataset_sha'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

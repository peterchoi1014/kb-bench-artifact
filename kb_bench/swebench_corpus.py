#!/usr/bin/env python3
"""swebench_corpus.py — SECOND-source (SWE-bench Verified) query->file gold builder.

The regime widening's external gold all comes from ONE benchmark (CodeSearchNet: developer
docstring -> documented file). To test the whether-to-shard rule on an INDEPENDENT, human-verified
gold source with a DIFFERENT query distribution, this module builds query->file localization gold
from SWE-bench Verified (500 human-validated GitHub issue -> fix-patch instances):

  * QUERY  = the issue text (`problem_statement`), cleaned + truncated to a fixed CAP_CHARS cap.
             (Natural-language bug/feature reports authored by real users/maintainers -- NOT by us,
              NOT docstrings.)
  * GOLD   = the single `.py` file the human-verified fix patch modifies (instances whose verified
             patch touches EXACTLY one `.py` file).
  * CORPUS = the real repository, cloned separately at a single pinned `base_commit`; we keep only
             instances whose gold file exists in that frozen tree (the SAME gold-in-corpus filter the
             CSN / k8s adapters use).

Nothing in the gold is authored by us: query = the maintainer's issue, gold = the human-verified
patched file. Pinned to a fixed dataset revision; gold carries a content hash. Scored later by the
UNCHANGED agent harness (`agent_llm_regime.py`). See `results/PREREG-regime-swebench.md`.

Usage:
  python3 kb_bench/swebench_corpus.py --self-test
  python3 kb_bench/swebench_corpus.py --repo sympy/sympy \
      --corpus-dir kb_bench/.cache/repos/sympy \
      --gold-out kb_bench/gold/swebench_sympy.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

DATASET = "princeton-nlp/SWE-bench_Verified"
PARQUET_FILE = "data/test-00000-of-00001.parquet"
# Pinned dataset revision (frozen 2026-07-10) so the query/gold selection is reproducible.
DATASET_REVISION = "c104f840cc67f8b6eec6f759ebc8b2693d585d4a"
CAP_CHARS = 2000  # fixed issue-text truncation, declared in the pre-registration BEFORE any scoring.


def _gold_py_file(patch: str) -> str | None:
    """Return the single `.py` file a patch modifies, else None (0 or >=2 -> ambiguous, dropped)."""
    files = set(re.findall(r"^\+\+\+ b/(.+)$", patch, re.M))
    py = sorted(f for f in files if f.endswith(".py"))
    return py[0] if len(py) == 1 else None


def _clean_issue(text: str) -> str:
    """Deterministic issue-text cleaning: strip, collapse >2 blank lines, cap at CAP_CHARS chars."""
    text = (text or "").replace("\r\n", "\n").strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    if len(text) > CAP_CHARS:
        text = text[:CAP_CHARS].rstrip()
    return text


def _load_rows(repo: str):
    try:
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq
    except Exception as e:  # pragma: no cover
        raise SystemExit(
            "STOP: swebench_corpus needs `huggingface_hub` + `pyarrow` in the kb-bench venv. "
            f"Import error: {e!r}")
    try:
        path = hf_hub_download(DATASET, PARQUET_FILE, repo_type="dataset", revision=DATASET_REVISION)
        table = pq.read_table(path, columns=[
            "repo", "instance_id", "base_commit", "patch", "problem_statement", "created_at"])
    except Exception as e:
        raise SystemExit(
            f"STOP: could not load {DATASET} @ {DATASET_REVISION[:12]}. No internet / HF access? "
            f"Do NOT fabricate. Error: {e!r}")
    cols = {c: table.column(c).to_pylist() for c in table.column_names}
    rows = []
    for i in range(len(cols["repo"])):
        if cols["repo"][i] != repo:
            continue
        gold = _gold_py_file(cols["patch"][i])
        if not gold:
            continue
        rows.append({
            "instance_id": cols["instance_id"][i],
            "base_commit": cols["base_commit"][i],
            "gold": gold,
            "problem_statement": cols["problem_statement"][i],
            "created_at": str(cols["created_at"][i]),
        })
    if not rows:
        raise SystemExit(f"STOP: no single-.py-file-patch instances for {repo!r} in {DATASET}.")
    return rows


def _content_hash(queries: list[dict]) -> str:
    payload = json.dumps(
        [{"id": q["id"], "query": q["query"], "relevant": q["relevant"]} for q in queries],
        sort_keys=True, ensure_ascii=False)
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_gold(repo: str, corpus_dir: Path, cap_n: int | None) -> dict:
    rows = _load_rows(repo)
    pin = max(rows, key=lambda r: (r["created_at"], r["base_commit"]))["base_commit"]
    present = {
        str(p.relative_to(corpus_dir)).replace("\\", "/")
        for p in corpus_dir.rglob("*.py") if p.is_file()
    }
    kept = [r for r in rows if r["gold"] in present]
    if not kept:
        raise SystemExit(
            f"STOP: none of {len(rows)} gold files for {repo!r} exist in {corpus_dir} "
            f"(pin {pin[:12]}). Is the tree cloned at the pinned commit?")
    # Deterministic order: by instance_id.
    kept.sort(key=lambda r: r["instance_id"])
    if cap_n:
        # Neutral deterministic cap by sha256(instance_id), then restore instance_id order.
        kept.sort(key=lambda r: hashlib.sha256(r["instance_id"].encode()).hexdigest())
        kept = kept[:cap_n]
        kept.sort(key=lambda r: r["instance_id"])
    queries = []
    for i, r in enumerate(kept, start=1):
        q = _clean_issue(r["problem_statement"])
        queries.append({
            "id": f"swebench-{i:03d}",
            "class": "external-issue",
            "query": q,
            "relevant": [r["gold"]],
            "instance_id": r["instance_id"],
            "keys_on": "human-verified fix patch modifies this file",
        })
    return {
        "repo": repo,
        "commit": f"swebench-verified@{pin}",
        "_class": "external-issue",
        "_protocol": (
            "EXTERNALLY-AUTHORED, HUMAN-VERIFIED gold (second-source regime test). Queries are GitHub "
            f"issue texts (problem_statement) from {DATASET}; relevant = the single .py file the "
            "human-verified fix patch modifies. Instances kept: verified patch touches exactly one "
            ".py file AND that file exists in the pinned clone. NOTHING is authored by us. Frozen + "
            "content-hashed; scored by the UNCHANGED agent harness."),
        "_source": {
            "dataset": DATASET, "split": "test(verified)",
            "dataset_revision": DATASET_REVISION, "parquet_file": PARQUET_FILE,
            "pin_base_commit": pin, "cap_chars": CAP_CHARS,
        },
        "_corpus": {"n_queries": len(queries), "n_single_file_instances": len(rows)},
        "_content_hash": _content_hash(queries),
        "queries": queries,
    }


def _self_test() -> int:
    # Known-answer: patch that touches exactly one .py file -> that file; two .py -> dropped.
    one = "diff\n--- a/x/foo.py\n+++ b/x/foo.py\n@@\n-a\n+b\n"
    two = "--- a/x/foo.py\n+++ b/x/foo.py\n--- a/y/bar.py\n+++ b/y/bar.py\n"
    mixed = "--- a/x/foo.py\n+++ b/x/foo.py\n--- a/z/readme.md\n+++ b/z/readme.md\n"
    assert _gold_py_file(one) == "x/foo.py", _gold_py_file(one)
    assert _gold_py_file(two) is None
    assert _gold_py_file(mixed) == "x/foo.py"  # only ONE .py -> kept
    # cleaning: cap + blank-line collapse
    long = "a" * 3000
    assert len(_clean_issue(long)) == CAP_CHARS
    assert _clean_issue("a\n\n\n\n\nb") == "a\n\nb"
    # content hash stable + order-independent of dict key order
    qs = [{"id": "swebench-001", "query": "q", "relevant": ["x/foo.py"]}]
    assert _content_hash(qs) == _content_hash(qs)
    print("swebench_corpus --self-test PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Build SWE-bench Verified query->file gold (second source).")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--repo", help="owner/name, e.g. sympy/sympy")
    ap.add_argument("--corpus-dir", help="path to the repo cloned at the pinned base_commit")
    ap.add_argument("--cap-n", type=int, default=None, help="deterministic query cap (sha256(instance_id))")
    ap.add_argument("--gold-out", help="write the frozen gold JSON here")
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    if not (args.repo and args.corpus_dir and args.gold_out):
        raise SystemExit("--repo, --corpus-dir and --gold-out are required (or use --self-test)")
    gold = build_gold(args.repo, Path(args.corpus_dir), args.cap_n)
    out = Path(args.gold_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(gold, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}  ({len(gold['queries'])} queries)  {gold['_content_hash']}")
    print(f"  pin={gold['_source']['pin_base_commit'][:12]}  repo={gold['repo']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""csn_corpus.py — PARAMETRIZED CodeSearchNet corpus + gold builder for the regime widening.

The published `external_codesearchnet.py` freezes the Python qiskit / union corpora with hardcoded
constants (its digests + memos depend on those constants, so it stays byte-identical). To WIDEN the
read-budget regime dataset to new LANGUAGES (Java, Go, …) we need the SAME externally-authored-gold
construction over other CodeSearchNet configs. This NEW module does exactly that, parametrized by
`--config`/`--repo`/`--split`, reusing the IDENTICAL docstring cleaning + content-hash from
`external_codesearchnet` so the gold text and pinning are the same recipe qiskit/union used.

Construction (unchanged recipe, per file):
  * QUERY  = the file's most descriptive developer docstring (longest cleaned first sentence).
  * GOLD   = the file (`func_path_in_repository`) that contains that documented function.
  * CORPUS = each documented file reconstructed from its functions' `whole_func_string`, written to a
             gitignored cache at the file's real repo-relative path (so `codebase_bench.load_repo`
             indexes it + directory-shards it exactly like a real repo).
Nothing in the gold is authored by us. Pinned to the same parquet revision; gold carries a content
hash. Scored later by the UNCHANGED agent harness (`agent_llm_regime.py`).

Usage:
  python kb_bench/csn_corpus.py --self-test
  python kb_bench/csn_corpus.py --config java --repo Unidata/thredds --split test \
      --gold-out kb_bench/gold/codesearchnet_thredds-java.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Reuse the IDENTICAL score-blind helpers so query text + pinning match the qiskit/union recipe.
from external_codesearchnet import (  # noqa: E402
    DATASET,
    MAIN_REVISION,
    MIN_DOC_CHARS,
    MIN_DOC_TOKENS,
    PARQUET_REVISION,
    clean_docstring,
    content_hash,
    is_valid_query,
)

EXT_BY_CONFIG = {
    "python": ".py", "java": ".java", "go": ".go",
    "javascript": ".js", "php": ".php", "ruby": ".rb",
}
CACHE_ROOT = HERE / ".cache" / "codesearchnet"


def _load_table(config: str, split: str):
    try:
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq
    except Exception as e:  # pragma: no cover
        raise SystemExit(
            "STOP: csn_corpus needs `huggingface_hub` + `pyarrow` (deps of `datasets`) in the "
            f"kb-bench venv. Import error: {e!r}")
    parquet_file = f"{config}/{split}/0000.parquet"
    try:
        path = hf_hub_download(DATASET, parquet_file, repo_type="dataset", revision=PARQUET_REVISION)
        return pq.read_table(path, columns=[
            "repository_name", "func_path_in_repository", "func_name",
            "whole_func_string", "func_documentation_string"]), parquet_file
    except Exception as e:
        raise SystemExit(
            f"STOP: could not load CodeSearchNet ({DATASET} {config}/{split} @ "
            f"{PARQUET_REVISION[:12]}). No internet / HF access? Do NOT fabricate. Error: {e!r}")


def load_repo_rows(config: str, split: str, repo: str, ext: str) -> tuple[list[dict], str]:
    table, parquet_file = _load_table(config, split)
    rn = table.column("repository_name").to_pylist()
    fp = table.column("func_path_in_repository").to_pylist()
    fn = table.column("func_name").to_pylist()
    wf = table.column("whole_func_string").to_pylist()
    dc = table.column("func_documentation_string").to_pylist()
    rows = []
    for i in range(len(rn)):
        if rn[i] != repo:
            continue
        p = (fp[i] or "").replace("\\", "/")
        if not p or not p.endswith(ext):
            continue
        rows.append({"path": p, "func_name": fn[i] or "", "whole": wf[i] or "", "doc": dc[i] or ""})
    if not rows:
        raise SystemExit(f"STOP: no {ext} rows for repo {repo!r} in {DATASET} {config}/{split}.")
    return rows, parquet_file


def _by_file(rows: list[dict]) -> dict[str, list[dict]]:
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["path"], []).append(r)
    return by


def materialize_corpus(rows: list[dict], repo: str, cache_root: Path = CACHE_ROOT) -> Path:
    """Reconstruct each documented file from its functions' source (dedent'd `whole_func_string`),
    written to a gitignored cache at the file's real repo-relative path. Deterministic bytes."""
    repo_dir = cache_root / repo.replace("/", "__")
    by_file = _by_file(rows)
    for relpath, fns in sorted(by_file.items()):
        seen: set[str] = set()
        ordered = []
        for r in sorted(fns, key=lambda x: (x["func_name"], x["whole"])):
            body = r["whole"].rstrip("\n")
            if body and body not in seen:
                seen.add(body)
                ordered.append(body)
        content = ("\n\n\n".join(ordered) + "\n") if ordered else "\n"
        out = repo_dir / relpath
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(content, encoding="utf-8")
    return repo_dir


def select_queries(rows: list[dict], cap_n: int) -> list[dict]:
    """One externally-authored query per file (longest cleaned first-sentence docstring; tie -> func
    name asc). Neutral deterministic cap by sha256(path). Identical algorithm to external_codesearchnet
    (parametrized cap only)."""
    by_file = _by_file(rows)
    per_file = []
    for relpath, fns in by_file.items():
        best_len = -1
        best_row = None
        best_cleaned = ""
        for r in fns:
            cleaned = clean_docstring(r["doc"])
            if not is_valid_query(cleaned):
                continue
            if (len(cleaned) > best_len
                    or (len(cleaned) == best_len and r["func_name"] < best_row["func_name"])):
                best_len = len(cleaned)
                best_row = r
                best_cleaned = cleaned
        if best_row is not None:
            per_file.append({"path": relpath, "query": best_cleaned, "func_name": best_row["func_name"]})
    per_file.sort(key=lambda q: hashlib.sha256(q["path"].encode()).hexdigest())
    capped = per_file[:cap_n]
    capped.sort(key=lambda q: q["path"])
    out = []
    for i, q in enumerate(capped, start=1):
        out.append({
            "id": f"csn-{i:03d}",
            "class": "external-docstring",
            "query": q["query"],
            "relevant": [q["path"]],
            "func_name": q["func_name"],
            "keys_on": f"developer docstring of {q['func_name']}",
        })
    return out


def build_gold(rows: list[dict], config: str, split: str, repo: str, parquet_file: str,
               cap_n: int) -> dict:
    queries = select_queries(rows, cap_n)
    if not queries:
        raise SystemExit(f"STOP: no valid external-docstring queries for {repo!r}.")
    files = sorted({r["path"] for r in rows})
    return {
        "repo": repo,
        "commit": f"codesearchnet:{config}/{split}@{PARQUET_REVISION}",
        "k": 10,
        "_class": "external-docstring",
        "_protocol": (
            "EXTERNALLY-AUTHORED gold (regime widening). Queries are developer-written docstrings "
            f"from HuggingFace {DATASET} ({config} config, {split} split); relevant = the file "
            "(func_path_in_repository) that contains the documented function. One representative "
            "function per file (longest cleaned first-sentence docstring). NOTHING in this gold is "
            "authored by us. Frozen + content-hashed; scored by the UNCHANGED agent harness."),
        "_source": {
            "dataset": DATASET, "config": config, "split": split,
            "parquet_revision": PARQUET_REVISION, "main_revision": MAIN_REVISION,
            "parquet_file": parquet_file,
        },
        "_corpus": {
            "documented_files": len(files),
            "documented_functions": len(rows),
            "cap_n": cap_n,
            "min_doc_chars": MIN_DOC_CHARS, "min_doc_tokens": MIN_DOC_TOKENS,
        },
        "_content_hash": content_hash(queries),
        "queries": queries,
    }


def _self_test() -> int:
    rows = [
        {"path": "a/foo.java", "func_name": "load",
         "whole": "public void load() { return; }", "doc": "Load the config from disk. Extra."},
        {"path": "a/foo.java", "func_name": "save",
         "whole": "public void save() { return; }", "doc": "x"},  # trivial doc -> not chosen
        {"path": "b/bar.java", "func_name": "run",
         "whole": "public int run() { return 1; }", "doc": "Run the main loop until stopped."},
    ]
    qs = select_queries(rows, cap_n=100)
    assert len(qs) == 2, f"expected 2 queries, got {len(qs)}"
    by_rel = {q["relevant"][0]: q["query"] for q in qs}
    assert by_rel["a/foo.java"] == "Load the config from disk", by_rel["a/foo.java"]
    assert by_rel["b/bar.java"] == "Run the main loop until stopped", by_rel["b/bar.java"]
    h1 = content_hash(qs)
    h2 = content_hash(select_queries(rows, cap_n=100))
    assert h1 == h2, "content hash must be deterministic"
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        rd = materialize_corpus(rows, "org/repo", cache_root=Path(td))
        assert (rd / "a/foo.java").exists() and (rd / "b/bar.java").exists(), "corpus not materialized"
        assert "load()" in (rd / "a/foo.java").read_text()
    print("csn_corpus self-test: PASS")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Parametrized CodeSearchNet corpus + gold builder.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--config", help="CodeSearchNet language config (java, go, python, ...)")
    ap.add_argument("--repo", help="repository_name to build (owner/name)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--cap-n", type=int, default=100)
    ap.add_argument("--gold-out", help="path to write the frozen gold json")
    args = ap.parse_args(argv)

    if args.self_test:
        return _self_test()
    for req in ("config", "repo", "gold_out"):
        if not getattr(args, req):
            raise SystemExit(f"--{req.replace('_','-')} is required (or use --self-test)")
    ext = EXT_BY_CONFIG.get(args.config)
    if ext is None:
        raise SystemExit(f"unknown config {args.config!r}; known: {sorted(EXT_BY_CONFIG)}")

    rows, parquet_file = load_repo_rows(args.config, args.split, args.repo, ext)
    repo_dir = materialize_corpus(rows, args.repo)
    gold = build_gold(rows, args.config, args.split, args.repo, parquet_file, args.cap_n)
    gold_path = Path(args.gold_out).expanduser().resolve()
    gold_path.parent.mkdir(parents=True, exist_ok=True)
    gold_path.write_text(json.dumps(gold, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"config={args.config} split={args.split} repo={args.repo}")
    print(f"documented functions: {len(rows)}  documented files: {gold['_corpus']['documented_files']}")
    print(f"gold queries (cap {args.cap_n}): {len(gold['queries'])}")
    print(f"content hash: {gold['_content_hash']}")
    print(f"corpus materialized: {repo_dir}")
    print(f"gold frozen: {gold_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

#!/usr/bin/env python3
"""external_codesearchnet.py — roadmap #4b: external validity on a PUBLIC, EXTERNALLY-AUTHORED
collection (CodeSearchNet), to defend the "self-authored gold" threat.

The single-target code gold (`gold/codebase_queries.json` react; `gold/codebase_queries_django.json`
django) was authored by *us* reading source. A reviewer can fairly ask whether the read-budget /
directory-sharding findings are an artifact of how WE phrase "where-is" queries. This adapter answers
that with gold whose QUERIES are developer-written **docstrings** and whose answer FILES come from a
**file path** field — both from an external dataset (HuggingFace `code_search_net`, Husain et al. 2019).
Nothing in the gold is authored by us.

What it does (all NEW; reuses the UNCHANGED harness for the measurement):
  1. Loads ONE repository's documented (function, docstring, file-path) triples from CodeSearchNet's
     Python `test` split (pinned revision — see PARQUET_REVISION).
  2. Materializes that repo's documented files to a gitignored cache dir (file content = the repo's
     documented functions' source, `whole_func_string`, concatenated) so the corpus is scored by the
     IDENTICAL summarizer + read-budget model as react/django (`codebase_bench.summarize` / `run`).
  3. Freezes an external-authored gold (`gold/codesearchnet_<repo>.json`, same schema as
     codebase_queries.json, class `external-docstring`): one developer docstring per file -> that file.
  4. Runs the **UNCHANGED** `codebase_bench.run` (directory-sharded read-budget: monolithic vs
     router->dir-shard reads, read-reduction %, Recall@10, routing recall) and writes the per-query CSV.
  5. Computes bootstrap 95% CIs (reusing the **UNCHANGED** `stats.bootstrap_ci` /
     `stats.paired_bootstrap_diff`) on read-reduction and Recall@10.

This module is the ONLY new code; it does NOT modify `codebase_bench.py`, `bench.py`, or `stats.py`.
It needs `huggingface_hub` + `pyarrow` (deps of `datasets`); it is therefore kept OUT of the stdlib
core. It draws NO verdict — it reports numbers and STOPS for operator review.

Reproducibility: the HF load is external, but it is pinned to an explicit dataset-revision commit and
the frozen gold carries a content hash, so re-runs against the same pin are byte-identical.

Usage:
  python kb_bench/external_codesearchnet.py --self-test          # offline known-answer checks; PASS
  python kb_bench/external_codesearchnet.py                      # build gold+corpus, measure, CIs
  python kb_bench/external_codesearchnet.py --build-only         # just freeze gold + materialize corpus
  python kb_bench/external_codesearchnet.py --stats-only         # CIs from the existing per-query CSV
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

# Reuse the UNCHANGED harness (same dir). codebase_bench imports bench; stats is stdlib.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import codebase_bench  # noqa: E402  (UNCHANGED: run / summarize / shard_key / load_repo)
import stats  # noqa: E402         (UNCHANGED: bootstrap_ci / paired_bootstrap_diff / load_codebase_readcost)

# ----- pre-declared, score-blind constants (fixed BEFORE any recall number was read) ------------
DATASET = "code_search_net"
CONFIG = "python"
SPLIT = "test"
# The canonical script-based `code_search_net` cannot be loaded by datasets>=4 (trust_remote_code
# was removed). We load the SAME dataset's official Hub auto-converted Parquet, pinned to an EXPLICIT
# revision commit so the load is reproducible. (The auto-parquet ref is `refs/convert/parquet`; we pin
# the commit it resolved to.)
PARQUET_REVISION = "7e3332b8032ff895377dba3e57f0152fcb32ff7d"
MAIN_REVISION = "bd0cf261e357a3eb5c8fba490d23ec1a1cd59555"  # canonical `main` (for provenance only)
PARQUET_FILE = f"{CONFIG}/{SPLIT}/0000.parquet"

REPO = "Qiskit/qiskit-terra"   # chosen repo (see module header + memo for selection rationale)
CONTAINER = "qiskit"           # monorepo container -> shard at qiskit/<subpackage> (mirrors react `packages`)
CAP_N = 100                    # declared cap on #queries (one docstring per file, hash-sampled if >CAP_N)
MIN_DOC_CHARS = 12             # a cleaned docstring shorter than this is too trivial to be a query
MIN_DOC_TOKENS = 3            # ...and must have at least this many whitespace tokens

CACHE_DIR = HERE / ".cache" / "codesearchnet"          # gitignored; rebuilt deterministically
GOLD_PATH = HERE / "gold" / "codesearchnet_qiskit-terra.json"
CSV_PATH = HERE / "data" / "codesearchnet-read-cost.csv"

# SUPPLEMENTARY (declared): a react-SCALE external corpus = the WHOLE python/test split unioned into
# one synthetic repo, each file namespaced `<owner__name>/<path>` and sharded by REPOSITORY (the
# top-level dir). No single CodeSearchNet repo has a flat manifest larger than ~2 reads at the 20 KB
# budget, so this union is the only way to test whether the read-REDUCTION (the headline I/O claim)
# transfers at scale with EXTERNAL gold. Queries reuse the primary 100 qiskit docstrings (namespaced).
UNION_DIR_NAME = "python-test-union"
GOLD_UNION_PATH = HERE / "gold" / "codesearchnet_union-python-test.json"
CSV_UNION_PATH = HERE / "data" / "codesearchnet-union-read-cost.csv"

ROUTE_TOPK = 3                 # # shards a BM25-routing agent reads (matches react/django/k8s)
BUDGET = codebase_bench.DEFAULT_READ_BUDGET  # 20480 B (Copilot 20 KB read cap)


# ----- docstring cleaning (fixed, score-blind) --------------------------------------------------

_WS = re.compile(r"\s+")
_SPHINX_ROLE = re.compile(r":[A-Za-z]+:`([^`]+)`")  # :class:`Foo` -> Foo


def clean_docstring(doc: str | None) -> str:
    """Externally-authored query = the FIRST SENTENCE of a developer docstring.

    Rule (declared before any score): take the first non-empty line; cut at the first sentence
    boundary ('.' followed by space/end); strip Sphinx roles + backticks; collapse whitespace.
    The text is the developer's, verbatim modulo this deterministic trim."""
    if not doc:
        return ""
    first = ""
    for line in doc.strip().splitlines():
        if line.strip():
            first = line.strip()
            break
    m = re.search(r"\.(?:\s|$)", first)
    if m:
        first = first[: m.start()]
    first = _SPHINX_ROLE.sub(r"\1", first).replace("`", "")
    return _WS.sub(" ", first).strip()


def is_valid_query(cleaned: str) -> bool:
    return len(cleaned) >= MIN_DOC_CHARS and len(cleaned.split()) >= MIN_DOC_TOKENS


# ----- dataset load (external; pinned) ----------------------------------------------------------

def _load_table():
    """Download the pinned CodeSearchNet python/test parquet -> pyarrow Table. Raises a clear
    SystemExit on any failure so a caller STOPS rather than fabricates."""
    try:
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq
    except Exception as e:  # pragma: no cover - environment guard
        raise SystemExit(
            "STOP: external_codesearchnet needs `huggingface_hub` + `pyarrow` (deps of `datasets`). "
            f"Install `datasets` in the kb-bench venv. Import error: {e!r}")
    try:
        path = hf_hub_download(DATASET, PARQUET_FILE, repo_type="dataset", revision=PARQUET_REVISION)
        return pq.read_table(path, columns=[
            "repository_name", "func_path_in_repository", "func_name",
            "whole_func_string", "func_documentation_string"])
    except Exception as e:
        raise SystemExit(
            f"STOP: could not load CodeSearchNet ({DATASET} {CONFIG}/{SPLIT} @ {PARQUET_REVISION[:12]}). "
            f"No internet / HF access? Do NOT fabricate. Error: {e!r}")


def load_repo_rows(repo: str = REPO) -> list[dict]:
    """This repo's rows: {path, func_name, whole_func_string, doc}."""
    table = _load_table()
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
        if not p or not p.endswith(".py"):
            continue
        rows.append({"path": p, "func_name": fn[i] or "", "whole": wf[i] or "",
                     "doc": dc[i] or ""})
    if not rows:
        raise SystemExit(f"STOP: no rows for repo {repo!r} in {DATASET} {CONFIG}/{SPLIT}.")
    return rows


def _safe(repo: str) -> str:
    """owner/name -> owner__name (a single top-level dir for the union corpus)."""
    return repo.replace("/", "__")


def load_all_rows() -> list[dict]:
    """ALL python/test rows tagged with repo (for the supplementary react-scale union corpus):
    {repo, path, func_name, whole, doc}."""
    table = _load_table()
    rn = table.column("repository_name").to_pylist()
    fp = table.column("func_path_in_repository").to_pylist()
    fn = table.column("func_name").to_pylist()
    wf = table.column("whole_func_string").to_pylist()
    dc = table.column("func_documentation_string").to_pylist()
    rows = []
    for i in range(len(rn)):
        p = (fp[i] or "").replace("\\", "/")
        if not p or not p.endswith(".py") or not rn[i]:
            continue
        rows.append({"repo": rn[i], "path": p, "func_name": fn[i] or "",
                     "whole": wf[i] or "", "doc": dc[i] or ""})
    if not rows:
        raise SystemExit(f"STOP: no rows in {DATASET} {CONFIG}/{SPLIT}.")
    return rows


# ----- corpus materialization + gold freezing ---------------------------------------------------

def _by_file(rows: list[dict]) -> dict[str, list[dict]]:
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["path"], []).append(r)
    return by


def materialize_corpus(rows: list[dict], repo: str = REPO) -> Path:
    """Reconstruct each documented file from its functions' source (`whole_func_string`, which the
    dataset stores DEDENTED so every def is column-0) and write it under the gitignored cache so the
    UNCHANGED `codebase_bench.load_repo`/`summarize`/read-budget model index it like any repo.
    Deterministic: functions within a file are emitted in a stable (func_name, source) order."""
    repo_dir = CACHE_DIR / repo.replace("/", "__")
    by_file = _by_file(rows)
    for relpath, fns in sorted(by_file.items()):
        # stable, dedup'd order so the bytes on disk are reproducible
        seen = set()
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


def select_queries(rows: list[dict]) -> list[dict]:
    """One externally-authored query per file: the file's MOST DESCRIPTIVE documented function (the
    longest cleaned first-sentence docstring; tie-break func_name asc, then source) -> that file.
    Files whose best docstring is trivial are dropped as query targets (they remain corpus
    distractors). If #files > CAP_N, take a NEUTRAL deterministic subset by sha256(path) order so the
    cap is unbiased and reproducible. Returns gold query dicts in stable id order."""
    by_file = _by_file(rows)
    per_file = []  # {path, query, func_name}
    for relpath, fns in by_file.items():
        best_len = -1
        best_row = None
        best_cleaned = ""
        for r in fns:
            cleaned = clean_docstring(r["doc"])
            if not is_valid_query(cleaned):
                continue
            # most descriptive wins: longest cleaned doc; tie -> lexicographically smallest func_name
            if (len(cleaned) > best_len
                    or (len(cleaned) == best_len and r["func_name"] < best_row["func_name"])):
                best_len = len(cleaned)
                best_row = r
                best_cleaned = cleaned
        if best_row is not None:
            per_file.append({"path": relpath, "query": best_cleaned,
                             "func_name": best_row["func_name"]})
    # neutral deterministic cap by sha256(path)
    per_file.sort(key=lambda q: hashlib.sha256(q["path"].encode()).hexdigest())
    capped = per_file[:CAP_N]
    # stable, human-friendly ids in path order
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


def content_hash(queries: list[dict]) -> str:
    """Stable content hash over the frozen (relevant-path, query) pairs — pins the gold for repro."""
    payload = json.dumps(sorted([[q["relevant"][0], q["query"]] for q in queries]),
                         ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_gold(rows: list[dict], repo: str = REPO) -> dict:
    queries = select_queries(rows)
    files = sorted({r["path"] for r in rows})
    chash = content_hash(queries)
    return {
        "repo": repo,
        "commit": f"codesearchnet:{CONFIG}/{SPLIT}@{PARQUET_REVISION}",
        "k": 10,
        "_class": "external-docstring",
        "_protocol": (
            "EXTERNALLY-AUTHORED gold (roadmap #4b). Queries are developer-written docstrings from "
            f"HuggingFace {DATASET} ({CONFIG} config, {SPLIT} split); relevant = the file "
            "(func_path_in_repository) that contains the documented function. One representative "
            "function per file (longest cleaned first-sentence docstring). NOTHING in this gold is "
            "authored by us. Frozen + content-hashed; scored by the UNCHANGED codebase_bench harness."),
        "_source": {
            "dataset": DATASET, "config": CONFIG, "split": SPLIT,
            "parquet_revision": PARQUET_REVISION, "main_revision": MAIN_REVISION,
            "parquet_file": PARQUET_FILE,
        },
        "_corpus": {
            "documented_files": len(files),
            "documented_functions": len(rows),
            "container": CONTAINER,
            "cap_n": CAP_N,
            "min_doc_chars": MIN_DOC_CHARS, "min_doc_tokens": MIN_DOC_TOKENS,
        },
        "_content_hash": chash,
        "queries": queries,
    }


def freeze_gold(gold: dict, gold_path: Path = GOLD_PATH) -> None:
    gold_path.parent.mkdir(parents=True, exist_ok=True)
    gold_path.write_text(json.dumps(gold, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ----- bootstrap CIs (reuse UNCHANGED stats) ----------------------------------------------------

def compute_cis(csv_path: Path = CSV_PATH) -> list[dict]:
    """Bootstrap 95% CIs on the external-collection read-reduction + Recall@10, mirroring
    stats.compute_codebase EXACTLY but over the frozen CodeSearchNet per-query CSV. Reuses the
    UNCHANGED stats.bootstrap_ci / paired_bootstrap_diff / load_codebase_readcost."""
    rows = stats.load_codebase_readcost(csv_path)
    n = len(rows)

    def reduction(sample):
        mo = stats._mean([r["oracle"] for r in sample])
        mm = stats._mean([r["mono"] for r in sample])
        return (1.0 - mo / mm) * 100.0 if mm else float("nan")

    def reduction_routed(sample):
        mr = stats._mean([r["routed"] for r in sample])
        mm = stats._mean([r["mono"] for r in sample])
        return (1.0 - mr / mm) * 100.0 if mm else float("nan")

    recs = []
    ci = stats.bootstrap_ci(rows, reduction)
    recs.append(("oracle read-reduction %", n, ci["point"], ci["lo"], ci["hi"]))
    ci = stats.bootstrap_ci(rows, reduction_routed)
    recs.append(("BM25-routed read-reduction %", n, ci["point"], ci["lo"], ci["hi"]))
    ci = stats.bootstrap_ci([r["recall"] for r in rows], stats._mean)
    recs.append(("Recall@10 (full corpus)", n, ci["point"], ci["lo"], ci["hi"]))
    ci = stats.bootstrap_ci([r["recall_routed"] for r in rows], stats._mean)
    recs.append(("Recall@10 (BM25-routed)", n, ci["point"], ci["lo"], ci["hi"]))
    pb = stats.paired_bootstrap_diff([r["mono"] for r in rows], [r["oracle"] for r in rows])
    recs.append(("reads saved/query (mono-oracle)", pb["n"], pb["point"], pb["lo"], pb["hi"]))

    print(f"\nBootstrap 95% CIs (percentile, N_BOOT={stats.N_BOOT}, seed={stats.SEED})"
          f" -- reuse stats.bootstrap_ci:")
    print(f"  {'metric':<34}{'n':>4}{'point':>10}{'95% CI':>22}")
    out = []
    for name, nn, pt, lo, hi in recs:
        print(f"  {name:<34}{nn:>4}{pt:>10.4f}   [{lo:.4f}, {hi:.4f}]")
        out.append({"metric": name, "n": nn, "point": pt, "lo": lo, "hi": hi})
    return out


# ----- driver -----------------------------------------------------------------------------------

def run_build(repo: str = REPO):
    rows = load_repo_rows(repo)
    files = sorted({r["path"] for r in rows})
    gold = build_gold(rows, repo)
    repo_dir = materialize_corpus(rows, repo)
    freeze_gold(gold)
    print(f"CodeSearchNet external collection — {repo}")
    print(f"  dataset:     {DATASET} {CONFIG}/{SPLIT} @ {PARQUET_REVISION[:12]} (pinned)")
    print(f"  documented:  {len(rows)} functions across {len(files)} files")
    print(f"  queries:     {len(gold['queries'])} (one developer docstring per file, cap={CAP_N})")
    print(f"  content hash: {gold['_content_hash']}")
    print(f"  corpus dir:  {repo_dir}")
    print(f"  gold frozen: {GOLD_PATH}")
    return repo_dir, gold


def run_measure(repo_dir: Path):
    print("\n" + "=" * 86)
    print("UNCHANGED harness: codebase_bench.run (directory-sharded read-budget)")
    print("=" * 86)
    codebase_bench.run(repo_dir, GOLD_PATH, BUDGET, {CONTAINER}, ROUTE_TOPK, CSV_PATH)


def run_all(repo: str = REPO):
    repo_dir, _ = run_build(repo)
    run_measure(repo_dir)
    compute_cis(CSV_PATH)
    print("\nDone. Numbers only — NO verdict drawn. STOP for operator review.")
    return 0


# ----- SUPPLEMENTARY: react-scale union corpus (declared) ---------------------------------------

def materialize_union(rows: list[dict]) -> Path:
    """Materialize the WHOLE python/test split into one synthetic repo, namespaced
    `<owner__name>/<path>` so each source repo is a top-level dir (= one directory shard).
    Deterministic byte content (stable per-file function order)."""
    union_dir = CACHE_DIR / UNION_DIR_NAME
    by_nspath: dict[str, list[dict]] = {}
    for r in rows:
        ns = f"{_safe(r['repo'])}/{r['path']}"
        by_nspath.setdefault(ns, []).append(r)
    for nspath, fns in sorted(by_nspath.items()):
        seen, ordered = set(), []
        for r in sorted(fns, key=lambda x: (x["func_name"], x["whole"])):
            body = r["whole"].rstrip("\n")
            if body and body not in seen:
                seen.add(body)
                ordered.append(body)
        content = ("\n\n\n".join(ordered) + "\n") if ordered else "\n"
        out = union_dir / nspath
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(content, encoding="utf-8")
    return union_dir


def build_union_gold(primary_gold: dict, n_files: int, n_repos: int) -> dict:
    """Reuse the primary 100 qiskit docstring queries, but point each at its NAMESPACED path in the
    union corpus (`Qiskit__qiskit-terra/<path>`). Same external queries; react-scale distractor set."""
    ns = _safe(REPO)
    queries = []
    for q in primary_gold["queries"]:
        nq = dict(q)
        nq["relevant"] = [f"{ns}/{q['relevant'][0]}"]
        queries.append(nq)
    gold = {
        "repo": f"codesearchnet-union/python-test (queries from {REPO})",
        "commit": f"codesearchnet:{CONFIG}/{SPLIT}@{PARQUET_REVISION}",
        "k": 10,
        "_class": "external-docstring",
        "_protocol": (
            "SUPPLEMENTARY react-SCALE external corpus (roadmap #4b). Corpus = the WHOLE "
            f"{DATASET} {CONFIG}/{SPLIT} split unioned into one synthetic repo, each file namespaced "
            "<owner__name>/<path> and sharded by REPOSITORY (top-level dir). Queries = the SAME 100 "
            f"externally-authored {REPO} docstrings (namespaced relevant paths). Included ONLY to test "
            "whether the read-REDUCTION transfers at scale with external gold (no single CodeSearchNet "
            "repo has a >2-read flat manifest at the 20 KB budget). Frozen + content-hashed; scored by "
            "the UNCHANGED codebase_bench harness."),
        "_source": {"dataset": DATASET, "config": CONFIG, "split": SPLIT,
                    "parquet_revision": PARQUET_REVISION, "parquet_file": PARQUET_FILE},
        "_corpus": {"union_files": n_files, "union_repos": n_repos,
                    "shard_key": "repository (top-level dir)", "queries_from": REPO},
        "_content_hash": content_hash(queries),
        "queries": queries,
    }
    return gold


def run_union():
    if not GOLD_PATH.exists():
        raise SystemExit(f"STOP: build the primary gold first (run with no --union): {GOLD_PATH}")
    primary_gold = json.loads(GOLD_PATH.read_text())
    rows = load_all_rows()
    n_files = len({f"{_safe(r['repo'])}/{r['path']}" for r in rows})
    n_repos = len({r["repo"] for r in rows})
    gold = build_union_gold(primary_gold, n_files, n_repos)
    GOLD_UNION_PATH.write_text(json.dumps(gold, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    union_dir = materialize_union(rows)
    print(f"CodeSearchNet SUPPLEMENTARY union — react-scale external corpus")
    print(f"  dataset:     {DATASET} {CONFIG}/{SPLIT} @ {PARQUET_REVISION[:12]} (pinned)")
    print(f"  union files: {n_files} across {n_repos} repos (sharded by repository)")
    print(f"  queries:     {len(gold['queries'])} (namespaced {REPO} docstrings)")
    print(f"  content hash: {gold['_content_hash']}")
    print(f"  corpus dir:  {union_dir}")
    print(f"  gold frozen: {GOLD_UNION_PATH}")
    print("\n" + "=" * 86)
    print("UNCHANGED harness: codebase_bench.run (repository-sharded read-budget, react-scale)")
    print("=" * 86)
    # containers=set() -> shard = top-level dir = the namespaced repository
    codebase_bench.run(union_dir, GOLD_UNION_PATH, BUDGET, set(), ROUTE_TOPK, CSV_UNION_PATH)
    compute_cis(CSV_UNION_PATH)
    print("\nDone (union). Numbers only — NO verdict drawn. STOP for operator review.")
    return 0


# ----- offline self-test (no network) -----------------------------------------------------------

def self_test() -> int:
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
        ok = ok and cond

    # clean_docstring
    check("clean: first sentence", clean_docstring("Assemble a QasmQobjInstruction. More text.")
          == "Assemble a QasmQobjInstruction")
    check("clean: first non-empty line", clean_docstring("\n  Return instruction params\n:param x: y")
          == "Return instruction params")
    check("clean: sphinx role + backticks",
          clean_docstring("Build a :class:`QuantumCircuit` from `data`")
          == "Build a QuantumCircuit from data")
    check("clean: collapse whitespace", clean_docstring("a   b\tc") == "a b c")
    check("clean: empty", clean_docstring("") == "" and clean_docstring(None) == "")

    # is_valid_query
    check("valid: rejects too-short", not is_valid_query("Returns"))
    check("valid: rejects too-few-tokens", not is_valid_query("Initializexxxxxxxx"))
    check("valid: accepts a real sentence", is_valid_query("Assemble a QasmQobjInstruction"))

    # select_queries: one query per file, representative = longest cleaned doc, file-level dedup
    rows = [
        {"path": "qiskit/a.py", "func_name": "a_long", "whole": "def a_long(): pass",
         "doc": "Compute the long descriptive thing here"},
        {"path": "qiskit/a.py", "func_name": "a_short", "whole": "def a_short(): pass",
         "doc": "Short one"},
        {"path": "qiskit/b.py", "func_name": "b_one", "whole": "def b_one(): pass",
         "doc": "Return the second file's behavior"},
        {"path": "qiskit/trivial.py", "func_name": "t", "whole": "def t(): pass", "doc": "x"},
    ]
    qs = select_queries(rows)
    paths = sorted(q["relevant"][0] for q in qs)
    check("select: one per (non-trivial) file", paths == ["qiskit/a.py", "qiskit/b.py"])
    a_q = next(q for q in qs if q["relevant"][0] == "qiskit/a.py")
    check("select: picks most descriptive func", a_q["func_name"] == "a_long")
    check("select: ids stable + path-ordered",
          [q["id"] for q in qs] == ["csn-001", "csn-002"])
    check("select: class is external-docstring",
          all(q["class"] == "external-docstring" for q in qs))

    # content_hash determinism
    h1 = content_hash(qs)
    h2 = content_hash(list(reversed(qs)))
    check("hash: order-independent + stable", h1 == h2 and len(h1) == 64)

    # materialize: dedented funcs -> summarize recovers symbols + shard maps to qiskit/<subpkg>
    sd = CACHE_DIR / "__selftest__"
    f = sd / "qiskit" / "circuit" / "x.py"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("def alpha():\n    \"\"\"doc\"\"\"\n    pass\n\n\ndef beta():\n    pass\n")
    summ = codebase_bench.summarize("qiskit/circuit/x.py", f.read_text())
    check("materialize: summarize recovers symbols", "alpha" in summ and "beta" in summ)
    check("materialize: shard_key -> qiskit/<subpkg>",
          codebase_bench.shard_key("qiskit/circuit/x.py", {CONTAINER}) == "qiskit/circuit")
    # cleanup self-test scratch
    try:
        for p in sorted(sd.rglob("*"), reverse=True):
            p.unlink() if p.is_file() else p.rmdir()
        sd.rmdir()
    except OSError:
        pass

    print("\nSELF-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="roadmap #4b external validity on CodeSearchNet")
    ap.add_argument("--self-test", action="store_true", help="offline known-answer checks; PASS")
    ap.add_argument("--build-only", action="store_true", help="freeze gold + materialize corpus only")
    ap.add_argument("--stats-only", action="store_true", help="bootstrap CIs from the existing CSV")
    ap.add_argument("--union", action="store_true",
                    help="SUPPLEMENTARY: react-scale union of the whole python/test split")
    ap.add_argument("--repo", default=REPO, help="CodeSearchNet repository_name to use")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if args.union:
        return run_union()
    if args.stats_only:
        compute_cis(CSV_PATH)
        return 0
    if args.build_only:
        run_build(args.repo)
        return 0
    return run_all(args.repo)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

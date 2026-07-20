#!/usr/bin/env python3
"""dense_rag_agent.py — T2-C dense-RAG head-to-head against sharded-manifest navigation.

This module is deliberately separate from agent_bench.py. It reuses the frozen v2 prompt and
unchanged action parser/success criterion, but swaps the navigation substrate for a dense per-file
retriever:

  1. Build/freeze top-10 dense rankings with bge-small over the same file-summary representation that
     content_bench.semantic_embeddings uses (Doc(title='', aliases=[], body=cf.summary)).
  2. For budget B, expose the top-B retrieved files as already-read, grounded file entries.
  3. Ask the same the internal endpoint gpt-4.1 backend, temperature 0, for one ANSWER <path> action.

Dense index construction is infrastructure. The top-B file reads are counted as B reads. Success is
mechanically the unchanged grounded answer bit: answer path is in the gold set, was in the top-B
read set, and reads <= B.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import agent_bench as ab  # noqa: E402
from agent_bench import ANSWER, EpisodeResult, LLMPolicy, _digest, _load_gold  # noqa: E402
from agent_llm import RETRY_SUFFIX, reply_is_parseable  # noqa: E402
from agent_llm_v2 import SYSTEM_PROMPT_V2, PROMPT_PATH  # noqa: E402
from agent_llm_v3 import (  # noqa: E402
    TRAPI_API_VERSION,
    TRAPI_DEPLOYMENT,
    TRAPI_ENDPOINT,
    TRAPI_SCOPE,
    load_backend_trapi,
)
from bench import DEFAULT_READ_BUDGET, Doc  # noqa: E402
from codebase_bench import DEFAULT_CONTAINERS, load_repo  # noqa: E402
from content_bench import EMBED_MODEL, EMB_CACHE  # noqa: E402

BUDGETS_DEFAULT = (2, 3, 5, 10)
DENSE_MAX_B = 10
SUMMARY_CHARS = 240
SNIPPET_CHARS = DEFAULT_READ_BUDGET

CORPUS_DEFAULTS = {
    "react": {
        "repo": HERE / ".cache/repos/react",
        "gold": HERE / "gold/codebase_queries.json",
        "containers": "packages",
    },
    "django": {
        "repo": HERE / ".cache/repos/django",
        "gold": HERE / "gold/codebase_queries_django.json",
        "containers": "django",
    },
}


def _json_dumps(obj) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def assert_frozen_prompt() -> str:
    text = PROMPT_PATH.read_text(encoding="utf-8")
    h = _sha_text(text)
    if not h.startswith("41196e7c"):
        raise SystemExit(f"frozen v2 prompt hash drifted: {h}; STOP")
    if text != SYSTEM_PROMPT_V2:
        raise SystemExit("frozen v2 prompt differs from SYSTEM_PROMPT_V2; STOP")
    return h


def load_queries(repo: Path, gold_path: Path, containers: set[str]):
    files = load_repo(repo, containers)
    if not files:
        raise SystemExit(f"No source files found under {repo}")
    by_path = {cf.path: cf for cf in files}
    gold_obj, queries = _load_gold(gold_path)
    queries = [q for q in queries if any(p in by_path for p in q["relevant"])]
    return files, by_path, gold_obj, queries


def dense_docs(files) -> list[Doc]:
    """Match content_bench.semantic_embeddings exactly: embed only the file summary."""
    return [Doc(slug=cf.path, title="", aliases=[], dtype="", body=cf.summary, size_bytes=cf.size_bytes)
            for cf in files]


def build_rankings(corpus: str, repo: Path, gold_path: Path, containers: set[str], out_path: Path,
                   topk: int = DENSE_MAX_B) -> dict:
    from bench import DenseRetriever

    prompt_sha = assert_frozen_prompt()
    files, by_path, gold_obj, queries = load_queries(repo, gold_path, containers)
    docs = dense_docs(files)
    dense = DenseRetriever(docs, model_name=EMBED_MODEL, cache_dir=EMB_CACHE)
    if dense.slugs != [cf.path for cf in files]:
        raise SystemExit("dense embedding row order != file order; STOP")

    rankings = {}
    recall_counts = {str(B): 0 for B in BUDGETS_DEFAULT}
    for q in queries:
        qv = dense.embed_query(q["query"])
        scores = dense.emb @ qv
        order = sorted(range(len(dense.slugs)), key=lambda i: (-float(scores[i]), dense.slugs[i]))
        top = []
        for rank, i in enumerate(order[:topk], start=1):
            path = dense.slugs[i]
            top.append({
                "rank": rank,
                "path": path,
                "score": round(float(scores[i]), 8),
                "summary": by_path[path].summary,
            })
        gold = set(q["relevant"])
        for B in BUDGETS_DEFAULT:
            if gold & {r["path"] for r in top[:B]}:
                recall_counts[str(B)] += 1
        rankings[q["id"]] = {
            "query": q["query"],
            "gold": list(q["relevant"]),
            "top": top,
        }

    n = len(queries)
    obj = {
        "kind": "dense-rag-rankings",
        "corpus": corpus,
        "repo": gold_obj.get("repo"),
        "commit": gold_obj.get("commit"),
        "n_queries": n,
        "embedding": {
            "model": EMBED_MODEL,
            "revision": dense.revision,
            "cache_dir": str(EMB_CACHE),
            "representation": "content_bench semantic_embeddings: Doc(title='', aliases=[], body=file summary)",
            "query_prefix": "BGE default query prefix from bench.DenseRetriever",
        },
        "prompt_sha256": prompt_sha,
        "topk": topk,
        "budgets": list(BUDGETS_DEFAULT),
        "recall_counts": recall_counts,
        "rankings": rankings,
    }
    text = _json_dumps(obj)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    print(f"Wrote {out_path} sha256={_sha_text(text)}")
    for B in BUDGETS_DEFAULT:
        print(f"  recall@{B}: {recall_counts[str(B)]}/{n} = {recall_counts[str(B)]/n:.4f}")
    return obj


def load_rankings(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if obj.get("kind") != "dense-rag-rankings":
        raise SystemExit(f"not a dense-rag rankings artifact: {path}")
    return obj


def _read_snippet(repo: Path, relpath: str, byte_budget: int = DEFAULT_READ_BUDGET) -> str:
    p = repo / relpath
    try:
        data = p.read_bytes()[:byte_budget]
    except Exception:
        return ""
    text = data.decode("utf-8", errors="replace")
    text = text.replace("\r\n", "\n")
    if len(text) > SNIPPET_CHARS:
        text = text[:SNIPPET_CHARS]
    return text


def build_dense_prompt(query: str, budget: int, entries: list[dict], repo: Path) -> str:
    lines = [
        f"Question: {query}",
        "Manifest mode: dense-rag",
        f"Read budget used: {budget} of {budget}. The dense retriever has already selected and read the top {budget} files; no further reads are available.",
        "Last result: dense retrieval returned these grounded file reads.",
        "",
        "Read file entries (you may ANSWER any EXACT path below):",
    ]
    for e in entries:
        summary = (e.get("summary") or "").replace("\n", " ").strip()
        if len(summary) > SUMMARY_CHARS:
            summary = summary[:SUMMARY_CHARS] + "…"
        lines.append(f"- rank {e['rank']}: {e['path']} — {summary}")
        snippet = _read_snippet(repo, e["path"])
        if snippet:
            lines.append("  20KB-truncated file read:")
            lines.append("  ```")
            lines.append("\n".join("  " + ln for ln in snippet.splitlines()))
            lines.append("  ```")
    lines.extend([
        "",
        "Legal actions: ANSWER <path>",
        "Reply with exactly one action: ANSWER followed by one exact path from the read file entries.",
    ])
    return "\n".join(lines)


def run_dense_episode(complete, repo: Path, qid: str, query: str, gold: set[str], top_entries: list[dict],
                      budget: int, keep_raw: bool = True) -> tuple[EpisodeResult, dict]:
    prompt = build_dense_prompt(query, budget, top_entries, repo)
    reply = complete(prompt)
    model_calls = 1
    parse_failures = 0
    retried = False
    if not reply_is_parseable(reply):
        reply2 = complete(prompt + RETRY_SUFFIX)
        model_calls += 1
        retried = True
        if reply_is_parseable(reply2):
            reply = reply2
        else:
            parse_failures = 1
            reply = "ANSWER"
    action = LLMPolicy.parse_action(reply)
    read_paths = [e["path"] for e in top_entries]
    answer = action.arg if action.kind == ANSWER and action.arg is not None else ""
    grounded = answer in set(read_paths)
    reads_used = len(top_entries)
    success = bool(answer in gold and grounded and reads_used <= budget)
    trace = []
    for i, e in enumerate(top_entries, start=1):
        trace.append((f"DENSE_READ({e['path']})", 1, i,
                      f"dense rank {e['rank']} score={e.get('score')}"))
    note = f"ANSWER {answer} -> {'SUCCESS' if success else 'miss'}" + ("" if grounded else " (ungrounded)")
    trace.append((f"ANSWER({answer})", 0, reads_used, note))
    res = EpisodeResult("dense-rag", "llm", budget, qid, success, reads_used, answer,
                        len(trace), trace)
    decision = {
        "step": 1,
        "kind": action.kind,
        "arg": action.arg,
        "retried": retried,
        "reads_after": reads_used,
        "n_discovered": len(top_entries),
        "raw": reply[:300] if keep_raw else None,
        "parse_failures": parse_failures,
        "model_calls": model_calls,
        "grounded": grounded,
    }
    return res, decision


def aggregate(results: list[EpisodeResult], decisions: dict, n_queries: int) -> list[dict]:
    rows = []
    for B in BUDGETS_DEFAULT:
        eps = [r for r in results if r.budget == B]
        succ = [r for r in eps if r.success]
        model_calls = sum(decisions[(r.qid, B)]["model_calls"] for r in eps)
        parse_failures = sum(decisions[(r.qid, B)]["parse_failures"] for r in eps)
        rows.append({
            "mode": "dense-rag",
            "policy": "llm",
            "budget": B,
            "n": len(eps),
            "n_success": len(succ),
            "success_at_budget": round(len(succ) / len(eps), 4) if eps else 0.0,
            "mean_reads_to_success": round(sum(r.reads for r in succ) / len(succ), 4) if succ else 0.0,
            "mean_reads_consumed": round(sum(r.reads for r in eps) / len(eps), 4) if eps else 0.0,
            "parse_failures": parse_failures,
            "model_calls": model_calls,
            "parse_failure_rate": round(parse_failures / model_calls, 4) if model_calls else 0.0,
        })
    return rows


def score_rankings(corpus: str, repo: Path, gold_path: Path, containers: set[str], rankings_path: Path,
                   traces_path: Path, csv_path: Optional[Path], summary_path: Optional[Path],
                   endpoint: str, deployment: str, scope: str, api_version: str, max_tokens: int) -> dict:
    prompt_sha = assert_frozen_prompt()
    files, by_path, gold_obj, queries = load_queries(repo, gold_path, containers)
    rankings = load_rankings(rankings_path)
    if rankings.get("corpus") != corpus:
        raise SystemExit(f"rankings corpus {rankings.get('corpus')} != requested {corpus}")
    backend = load_backend_trapi(endpoint=endpoint, deployment=deployment, scope=scope,
                                 api_version=api_version, max_tokens=max_tokens)

    results: list[EpisodeResult] = []
    decisions: dict[tuple[str, int], dict] = {}
    rows_jsonl = []
    by_qid = {q["id"]: q for q in queries}
    for qid in sorted(by_qid):
        q = by_qid[qid]
        rrec = rankings["rankings"][qid]
        if rrec["query"] != q["query"]:
            raise SystemExit(f"query text drift for {qid}; STOP")
        for B in BUDGETS_DEFAULT:
            top_entries = rrec["top"][:B]
            res, dec = run_dense_episode(backend.complete, repo, qid, q["query"], set(q["relevant"]),
                                         top_entries, B)
            results.append(res)
            decisions[(qid, B)] = dec
            rows_jsonl.append({
                **asdict(res),
                "mode": res.mode,
                "policy": res.policy,
                "query": q["query"],
                "gold": list(q["relevant"]),
                "ranking": top_entries,
                "decisions": [dec],
                "parse_failures": dec["parse_failures"],
                "model_calls": dec["model_calls"],
                "model": deployment,
                "revision": getattr(backend, "revision", ""),
                "served_model": getattr(backend, "stats", {}).get("served_model"),
                "prompt_sha256": prompt_sha,
                "ranking_artifact": str(rankings_path),
            })
            print(f"{corpus} B={B:2d} {qid}: success={int(res.success)} reads={res.reads} answer={res.answer or '∅'}")

    digest = _digest(results)
    traces_path.parent.mkdir(parents=True, exist_ok=True)
    with traces_path.open("w", encoding="utf-8") as fh:
        for row in rows_jsonl:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    print(f"Wrote traces {traces_path}")
    csv_rows = aggregate(results, decisions, len(queries))
    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()), lineterminator="\n")
            w.writeheader(); w.writerows(csv_rows)
        print(f"Wrote CSV {csv_path}")
    st = getattr(backend, "stats", {})
    summary = {
        "kind": "dense-rag-agent-summary",
        "corpus": corpus,
        "n_queries": len(queries),
        "budgets": list(BUDGETS_DEFAULT),
        "digest": digest,
        "trace_path": str(traces_path),
        "csv_path": str(csv_path) if csv_path else None,
        "ranking_artifact": str(rankings_path),
        "served_model": st.get("served_model"),
        "api_requests": st.get("api_requests"),
        "retries": st.get("retries"),
        "empty_contents": st.get("empty_contents"),
        "deployment": deployment,
        "endpoint": endpoint,
        "api_version": api_version,
        "prompt_sha256": prompt_sha,
        "rows": csv_rows,
    }
    if summary_path is not None:
        text = _json_dumps(summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(text, encoding="utf-8")
        print(f"Wrote summary {summary_path} sha256={_sha_text(text)}")
    print(f"Dense-RAG trace digest: {digest}")
    print(f"the internal endpoint request stats: total_api_requests={st.get('api_requests')} retries={st.get('retries')} empty_contents={st.get('empty_contents')} served_model={st.get('served_model')}")
    return summary


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Dense-RAG agent baseline for T2-C.")
    ap.add_argument("--corpus", choices=sorted(CORPUS_DEFAULTS), default="react")
    ap.add_argument("--repo", default=None)
    ap.add_argument("--gold", default=None)
    ap.add_argument("--containers", default=None)
    ap.add_argument("--rankings", default=None)
    ap.add_argument("--traces", default=None)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--summary", default=None)
    ap.add_argument("--build-rankings", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--endpoint", default=TRAPI_ENDPOINT)
    ap.add_argument("--deployment", default=TRAPI_DEPLOYMENT)
    ap.add_argument("--scope", default=TRAPI_SCOPE)
    ap.add_argument("--api-version", default=TRAPI_API_VERSION)
    ap.add_argument("--max-tokens", type=int, default=64)
    args = ap.parse_args(argv)

    defaults = CORPUS_DEFAULTS[args.corpus]
    repo = Path(args.repo or defaults["repo"]).expanduser().resolve()
    gold = Path(args.gold or defaults["gold"]).expanduser().resolve()
    containers = {c.strip() for c in (args.containers or defaults["containers"]).split(",") if c.strip()}
    rankings = Path(args.rankings or (REPO_ROOT / "results" / f"dense-rag-{args.corpus}-rankings.json")).resolve()
    traces = Path(args.traces or (REPO_ROOT / "results" / f"agent-trace-dense-rag-{args.corpus}-traces.jsonl")).resolve()
    csv_path = Path(args.csv).resolve() if args.csv else HERE / "data" / f"agent-trace-dense-rag-{args.corpus}.csv"
    summary = Path(args.summary).resolve() if args.summary else REPO_ROOT / "results" / f"agent-trace-dense-rag-{args.corpus}-summary.json"

    if not args.build_rankings and not args.score:
        args.build_rankings = True
        args.score = True
    if args.build_rankings:
        build_rankings(args.corpus, repo, gold, containers, rankings)
    if args.score:
        score_rankings(args.corpus, repo, gold, containers, rankings, traces, csv_path, summary,
                       args.endpoint, args.deployment, args.scope, args.api_version, args.max_tokens)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

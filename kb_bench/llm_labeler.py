#!/usr/bin/env python3
"""llm_labeler.py — roadmap #4a: an INDEPENDENT LLM second labeler on the PUBLIC code gold.

Threat defended: "single-author gold". The code gold (`gold/codebase_queries.json` react @
ad78e251…, `gold/codebase_queries_django.json` django @ 4.2) was authored by one person reading
source only. A reviewer may worry the relevance labels are idiosyncratic. This runner asks an
INDEPENDENT frontier judge (gpt-4.1 via the internal endpoint) to re-label relevance BLIND — it never sees the
gold — and measures agreement with the self-authored gold. High agreement / Cohen's κ ≥ ~0.6
supports gold reliability; disagreements are INSPECTED, not assumed wrong.

Protocol (declared BEFORE any number is read)
---------------------------------------------
For each gold query (single-target: gold = exactly one file):
  1. Candidate set = the gold file + the top-9 BM25 distractors (the 9 highest-BM25 files that are
     NOT the gold) → 10 candidates. Deduped; the gold is guaranteed present. BM25 is the UNCHANGED
     `bench.BM25` over the UNCHANGED `codebase_bench` file-summary corpus.
  2. The 10 candidates are shuffled into a deterministic, per-query order (seed = sha256(qid)) so
     the gold's position is not leaked and is reproducible.
  3. The judge (gpt-4.1, temperature=0) is shown the query + the 10 candidate file PATHS and their
     one-line summaries (from `codebase_bench.summarize` — PUBLIC code only) and asked to pick the
     SINGLE file that best answers the query. The prompt NEVER reveals which candidate is gold.
  4. Parse the judge's pick (a candidate number). agree = (judge pick == gold).

Metrics (per corpus + pooled)
-----------------------------
  * agreement = mean over queries of 1[judge pick == gold].
  * Cohen's κ over per-candidate BINARY relevance judgments: treat each (query × candidate) as one
    item; gold marks exactly one candidate relevant, the judge marks (at most) one relevant;
    κ = (p_o − p_e)/(1 − p_e) from the actual 2×2 table. NOTE (declared): for this fixed-k=10,
    exactly-one-pick-each setup, this Cohen's κ is algebraically identical to the chance-corrected
    single-select form (agreement − 1/k)/(1 − 1/k); the runner builds the real 2×2 table so the
    invalid/abstain case is handled rigorously. 95% bootstrap CIs (reuse `stats.bootstrap_ci`,
    resampling over queries) are attached to BOTH agreement and κ.
  * Confusion examples where judge ≠ gold are recorded for inspection.

Privacy: this uses ONLY the PUBLIC code corpora (react/django) with the internal endpoint. NO vault content is
ever sent anywhere. (Part 4c is the LOCAL vault expansion; it makes no external calls.)

the internal endpoint config (same VERIFIED deployment as agent_llm_v3.py):
  endpoint <internal-inference-endpoint>  deployment gpt-4.1_2025-04-14
  scope <internal-scope>  api_version 2025-01-01-preview  AzureCliCredential bearer token,
  temperature=0 (deterministic best-effort).

No torch/transformers is imported (this is an API backend); `bench`/`codebase_bench`/`stats` are
all stdlib at import time, so this runner is torch-free.

Usage:
  ~/.venvs/kb-bench/bin/python kb_bench/llm_labeler.py --self-test         # offline κ/candidate checks
  ~/.venvs/kb-bench/bin/python kb_bench/llm_labeler.py --smoke             # ONE live judgment, print it
  ~/.venvs/kb-bench/bin/python kb_bench/llm_labeler.py                     # full react+django run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# UNCHANGED core harness + corpus adapter + stats (all torch-free at import).
from bench import BM25  # noqa: E402
from codebase_bench import DEFAULT_CONTAINERS, load_repo, to_docs  # noqa: E402
from stats import bootstrap_ci  # noqa: E402

# --------------------------------------------------------------------------------------
# VERIFIED the internal endpoint config — FROZEN defaults (same deployment agent_llm_v3.py uses live).
# --------------------------------------------------------------------------------------
TRAPI_ENDPOINT = "<internal-inference-endpoint>"
TRAPI_DEPLOYMENT = "gpt-4.1_2025-04-14"
TRAPI_SCOPE = "<internal-scope>"
TRAPI_API_VERSION = "2025-01-01-preview"
MAX_TOKENS = 64                # the judge emits one short answer (a candidate number)
N_DISTRACTORS = 9              # gold + 9 distractors = 10 candidates
MAX_API_RETRIES = 8
BACKOFF_CAP_S = 60.0
SHUFFLE_SALT = "labeler-4a-v1"  # fixes the deterministic candidate ordering across runs

# --------------------------------------------------------------------------------------
# The judge prompt — authored for the BLIND relevance task. Frozen verbatim; its sha256 is
# printed at run time and reproduced in results/RESULTS-external-gold.md. It NEVER reveals gold.
# --------------------------------------------------------------------------------------
JUDGE_SYSTEM_PROMPT = (
    "You are an expert software engineer performing a BLIND relevance assessment.\n"
    "You are given a natural-language query about where something is implemented in a real "
    "open-source codebase, and a numbered list of candidate source files. Each candidate shows "
    "its repository-relative path and a one-line summary of the file (its leading description and "
    "top-level symbol names).\n"
    "Exactly ONE candidate is the single file that best answers the query — the canonical place a "
    "developer would point to. Choose it using ONLY the query and the candidate paths/summaries.\n"
    "Reply with ONLY the number of that one file (for example: 7). Do not explain."
)


def judge_user_prompt(repo: str, commit: str, query: str, candidates: list[tuple[str, str]]) -> str:
    """Build the per-query user message. `candidates` is the PRESENTED order: list of (path, summary).
    Numbers are 1-based and are what the judge replies with."""
    lines = [f"Repository: {repo} @ {commit[:12]}", f"Query: {query}", "", "Candidate files:"]
    for i, (path, summary) in enumerate(candidates, start=1):
        s = summary.strip() if summary else "(no summary)"
        lines.append(f"{i}. `{path}` — {s}")
    lines.append("")
    lines.append("Which single file best answers the query? Reply with ONLY its number.")
    return "\n".join(lines)


def prompt_sha() -> str:
    return hashlib.sha256(JUDGE_SYSTEM_PROMPT.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------------
# Candidate construction (deterministic; BLIND — never reveals gold to the model).
# --------------------------------------------------------------------------------------

def _qid_seed(qid: str) -> int:
    return int.from_bytes(hashlib.sha256((SHUFFLE_SALT + "|" + qid).encode("utf-8")).digest()[:8], "big")


def build_candidates(qid: str, query: str, gold: str, bm25: BM25,
                     summaries: dict[str, str], n_distractors: int = N_DISTRACTORS
                     ) -> list[tuple[str, str]]:
    """Candidate set = gold + top-`n_distractors` BM25 distractors (highest-BM25 NON-gold files),
    deduped with the gold guaranteed present, then shuffled into a deterministic per-query order.
    Returns the PRESENTED order: list of (path, summary)."""
    ranked = bm25.rank(query)
    distractors: list[str] = []
    for p in ranked:
        if p == gold:
            continue
        if p in distractors:
            continue
        distractors.append(p)
        if len(distractors) >= n_distractors:
            break
    pool = list(dict.fromkeys(distractors + [gold]))  # dedup, gold last before shuffle
    rng = random.Random(_qid_seed(qid))
    rng.shuffle(pool)
    return [(p, summaries.get(p, "")) for p in pool]


# --------------------------------------------------------------------------------------
# Parse the judge's pick: first integer in [1, n] -> path; else try a path substring; else None.
# --------------------------------------------------------------------------------------

def parse_pick(response: str, candidates: list[tuple[str, str]]) -> Optional[str]:
    if not response:
        return None
    n = len(candidates)
    text = response.strip()
    # 1. The asked-for format: the reply is essentially just a number (maybe with punctuation).
    m = re.fullmatch(r"\W*(\d+)\W*", text)
    if m:
        v = int(m.group(1))
        if 1 <= v <= n:
            return candidates[v - 1][0]
    # 2. The model echoed a path instead of a number — accept iff exactly one candidate matches
    #    (paths contain digits, so this must take priority over a loose integer scan).
    hits = [p for p, _ in candidates if p in response]
    if len(hits) == 1:
        return hits[0]
    # 3. Fallback: first in-range integer anywhere in the prose ("the answer is 3").
    for mm in re.finditer(r"\d+", response):
        v = int(mm.group(0))
        if 1 <= v <= n:
            return candidates[v - 1][0]
    return None


# --------------------------------------------------------------------------------------
# Agreement + Cohen's κ over per-candidate binary relevance judgments.
# Each item = {"candidates": [paths...], "gold": path, "pick": path|None}.
# --------------------------------------------------------------------------------------

def agreement(items: list[dict]) -> float:
    if not items:
        return float("nan")
    return sum(1 for it in items if it["pick"] == it["gold"]) / len(items)


def cohen_kappa(items: list[dict]) -> float:
    """Cohen's κ on the pooled per-(query × candidate) BINARY relevance judgments (gold rater vs
    judge rater). a/d = both agree relevant/not; b/c = the disagreements. κ = (p_o−p_e)/(1−p_e)."""
    a = b = c = d = 0
    for it in items:
        gold, pick = it["gold"], it["pick"]
        for cand in it["candidates"]:
            g = 1 if cand == gold else 0
            j = 1 if cand == pick else 0
            if g and j:
                a += 1
            elif g and not j:
                b += 1
            elif j and not g:
                c += 1
            else:
                d += 1
    n = a + b + c + d
    if n == 0:
        return float("nan")
    p_o = (a + d) / n
    p_g = (a + b) / n          # gold marginal: P(gold says relevant)
    p_j = (a + c) / n          # judge marginal: P(judge says relevant)
    p_e = p_g * p_j + (1 - p_g) * (1 - p_j)
    if p_e >= 1.0:
        return 1.0 if p_o >= 1.0 else float("nan")
    return (p_o - p_e) / (1.0 - p_e)


# --------------------------------------------------------------------------------------
# the internal endpoint backend: complete(system, user) -> text. Mirrors agent_llm_v3.load_backend_trapi.
# --------------------------------------------------------------------------------------

def load_backend(endpoint: str = TRAPI_ENDPOINT, deployment: str = TRAPI_DEPLOYMENT,
                 scope: str = TRAPI_SCOPE, api_version: str = TRAPI_API_VERSION,
                 max_tokens: int = MAX_TOKENS):
    """Return (complete_fn, stats). complete_fn(system, user) -> str. Deterministic best-effort
    (temperature=0). Robust to transient 429/5xx; hard-STOPS on 404 / auth failure."""
    import random as _random
    from azure.identity import AzureCliCredential, get_bearer_token_provider
    from openai import AzureOpenAI
    from openai import (
        APIConnectionError, APITimeoutError, InternalServerError,
        RateLimitError, APIStatusError, NotFoundError,
        AuthenticationError, PermissionDeniedError,
    )

    token_provider = get_bearer_token_provider(AzureCliCredential(), scope)
    client = AzureOpenAI(azure_endpoint=endpoint, azure_ad_token_provider=token_provider,
                         api_version=api_version)
    stats = {"api_requests": 0, "retries": 0, "empty_contents": 0, "served_model": None}
    transient = (RateLimitError, InternalServerError, APITimeoutError, APIConnectionError)

    def complete(system: str, user: str) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        last_err: Optional[Exception] = None
        for attempt in range(MAX_API_RETRIES + 1):
            try:
                stats["api_requests"] += 1
                resp = client.chat.completions.create(
                    model=deployment, messages=messages, temperature=0, max_tokens=max_tokens)
                if stats["served_model"] is None:
                    stats["served_model"] = getattr(resp, "model", None)
                content = resp.choices[0].message.content
                if content is None:
                    stats["empty_contents"] += 1
                    return ""
                return content
            except (NotFoundError,) as e:
                raise SystemExit(
                    f"the internal endpoint deployment '{deployment}' at {endpoint} returned 404 — STOP "
                    f"(do NOT switch model/endpoint without saying so) [{e}]")
            except (AuthenticationError, PermissionDeniedError) as e:
                raise SystemExit(
                    f"the internal endpoint auth failed for scope '{scope}' — STOP "
                    f"(run `az account get-access-token --scope {scope}` first) [{e}]")
            except transient as e:
                last_err = e
                stats["retries"] += 1
                if attempt >= MAX_API_RETRIES:
                    break
                time.sleep(min(BACKOFF_CAP_S, 2.0 ** attempt) + _random.uniform(0, 0.5))
            except APIStatusError as e:
                code = getattr(e, "status_code", None)
                if code is not None and (code == 429 or 500 <= code < 600):
                    last_err = e
                    stats["retries"] += 1
                    if attempt >= MAX_API_RETRIES:
                        break
                    time.sleep(min(BACKOFF_CAP_S, 2.0 ** attempt) + _random.uniform(0, 0.5))
                else:
                    raise SystemExit(f"the internal endpoint non-retryable API error (status={code}) — STOP [{e}]")
        raise SystemExit(f"the internal endpoint transient errors exhausted {MAX_API_RETRIES} retries — STOP [{last_err}]")

    return complete, stats


# --------------------------------------------------------------------------------------
# Per-corpus run
# --------------------------------------------------------------------------------------

def run_corpus(corpus_name: str, repo: Path, gold_path: Path, complete,
               containers: set, limit: Optional[int] = None) -> list[dict]:
    """Judge every gold query of one corpus. Returns a list of per-query judgment records."""
    files = load_repo(repo, containers)
    if not files:
        raise SystemExit(f"No source files under {repo} — clone the pinned commit first. STOP.")
    by_path = {cf.path: cf for cf in files}
    summaries = {cf.path: cf.summary for cf in files}
    bm25 = BM25(to_docs(files))

    gold = json.loads(gold_path.read_text())
    repo_id, commit = gold.get("repo", "?"), gold.get("commit", "?")
    queries = gold["queries"]
    # Single-target gold: exactly one relevant path that must exist in the corpus.
    valid = [q for q in queries if len(q["relevant"]) == 1 and q["relevant"][0] in by_path]
    skipped = [q["id"] for q in queries if q not in valid]
    if skipped:
        print(f"  ⚠ {corpus_name}: {len(skipped)} query/ies skipped (gold missing/not single-target): "
              f"{', '.join(skipped[:6])}")
    if limit:
        valid = valid[:limit]

    records: list[dict] = []
    for q in valid:
        qid, query, gold_path_str = q["id"], q["query"], q["relevant"][0]
        cands = build_candidates(qid, query, gold_path_str, bm25, summaries)
        user = judge_user_prompt(repo_id, commit, query, cands)
        resp = complete(JUDGE_SYSTEM_PROMPT, user)
        pick = parse_pick(resp, cands)
        cand_paths = [p for p, _ in cands]
        rec = {
            "corpus": corpus_name, "repo": repo_id, "commit": commit,
            "qid": qid, "class": q.get("class", ""), "query": query,
            "gold": gold_path_str,
            "candidates": cand_paths,
            "gold_index": cand_paths.index(gold_path_str) + 1,  # 1-based presented position
            "raw_response": resp,
            "pick": pick,
            "pick_valid": pick is not None,
            "agree": bool(pick == gold_path_str),
        }
        records.append(rec)
        mark = "✓" if rec["agree"] else ("·" if pick else "?")
        print(f"  [{qid}] {mark} gold={gold_path_str}  pick={pick}")
    return records


def summarize_corpus(name: str, recs: list[dict]) -> dict:
    items = [{"candidates": r["candidates"], "gold": r["gold"], "pick": r["pick"]} for r in recs]
    n = len(items)
    agr = agreement(items)
    kap = cohen_kappa(items)
    agr_ci = bootstrap_ci(items, lambda s: agreement(s))
    kap_ci = bootstrap_ci(items, lambda s: cohen_kappa(s))
    invalid = sum(1 for r in recs if not r["pick_valid"])
    return {
        "corpus": name, "n": n,
        "agreement": agr, "agreement_lo": agr_ci["lo"], "agreement_hi": agr_ci["hi"],
        "kappa": kap, "kappa_lo": kap_ci["lo"], "kappa_hi": kap_ci["hi"],
        "n_agree": sum(1 for r in recs if r["agree"]),
        "n_disagree": sum(1 for r in recs if not r["agree"]),
        "n_invalid": invalid,
    }


def write_judgments(path: Path, recs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: Path, summaries: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    import csv as _csv
    with path.open("w", newline="") as fh:
        w = _csv.writer(fh, lineterminator="\n")
        w.writerow(["corpus", "n", "agreement", "agreement_lo", "agreement_hi",
                    "kappa", "kappa_lo", "kappa_hi", "n_agree", "n_disagree", "n_invalid"])
        for s in summaries:
            w.writerow([s["corpus"], s["n"], f"{s['agreement']:.4f}", f"{s['agreement_lo']:.4f}",
                        f"{s['agreement_hi']:.4f}", f"{s['kappa']:.4f}", f"{s['kappa_lo']:.4f}",
                        f"{s['kappa_hi']:.4f}", s["n_agree"], s["n_disagree"], s["n_invalid"]])


# --------------------------------------------------------------------------------------
# Offline self-test (no API): candidate construction + κ/agreement known-answer checks.
# --------------------------------------------------------------------------------------

def self_test() -> int:
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
        ok = ok and cond

    # κ identity: for k=10 single-select, κ == (agreement - 1/k)/(1 - 1/k).
    k = 10
    cands = [f"f{i}" for i in range(k)]
    # 8/10 agree, 2/10 pick a distractor.
    items = []
    for i in range(10):
        gold = cands[0]
        pick = gold if i < 8 else cands[1]
        items.append({"candidates": cands, "gold": gold, "pick": pick})
    agr = agreement(items)
    kap = cohen_kappa(items)
    expected = (agr - 1.0 / k) / (1.0 - 1.0 / k)
    check("agreement = 0.8", abs(agr - 0.8) < 1e-12)
    check("Cohen κ == single-select chance-corrected form", abs(kap - expected) < 1e-9)
    check("κ in (0,1) for 0.8 agreement", 0.0 < kap < 1.0)

    # Perfect agreement -> κ = 1; chance agreement (all pick same wrong file) -> κ ≤ 0.
    perfect = [{"candidates": cands, "gold": cands[0], "pick": cands[0]} for _ in range(5)]
    check("κ = 1.0 on perfect agreement", abs(cohen_kappa(perfect) - 1.0) < 1e-9)
    none_items = [{"candidates": cands, "gold": cands[0], "pick": None} for _ in range(5)]
    check("invalid picks -> agreement 0", agreement(none_items) == 0.0)
    check("invalid picks -> κ ≤ 0", cohen_kappa(none_items) <= 1e-9)

    # Candidate construction: gold always present, exactly 10, deterministic order.
    class _StubBM25:
        def rank(self, q):
            return [f"d{i}.py" for i in range(20)]
    summaries = {f"d{i}.py": f"summary {i}" for i in range(20)}
    summaries["gold.py"] = "the gold"
    c1 = build_candidates("cb-01", "q", "gold.py", _StubBM25(), summaries)
    c2 = build_candidates("cb-01", "q", "gold.py", _StubBM25(), summaries)
    paths = [p for p, _ in c1]
    check("10 candidates", len(c1) == 10)
    check("gold present", "gold.py" in paths)
    check("9 distinct distractors", len(set(paths) - {"gold.py"}) == 9)
    check("deterministic shuffle (same seed -> same order)", c1 == c2)
    c3 = build_candidates("cb-02", "q", "gold.py", _StubBM25(), summaries)
    check("different qid -> (generally) different order", [p for p, _ in c3] != paths)

    # parse_pick: integer, path fallback, invalid.
    check("parse number", parse_pick("7", c1) == paths[6])
    check("parse number in prose", parse_pick("The answer is 3.", c1) == paths[2])
    check("parse out-of-range -> None/path-fallback",
          parse_pick("99", c1) is None)
    check("parse path echo", parse_pick(f"`{paths[4]}`", c1) == paths[4])
    check("parse empty -> None", parse_pick("", c1) is None)

    print("\nself-test:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def main(argv: list) -> int:
    ap = argparse.ArgumentParser(description="roadmap #4a — independent LLM second labeler on the "
                                             "public code gold (the internal endpoint gpt-4.1, blind).")
    ap.add_argument("--react-repo", default=str(HERE / ".cache/repos/react"))
    ap.add_argument("--django-repo", default=str(HERE / ".cache/repos/django"))
    ap.add_argument("--react-gold", default=str(HERE / "gold/codebase_queries.json"))
    ap.add_argument("--django-gold", default=str(HERE / "gold/codebase_queries_django.json"))
    ap.add_argument("--containers", default=",".join(sorted(DEFAULT_CONTAINERS)))
    ap.add_argument("--django-containers", default="django")
    ap.add_argument("--judgments", default=str(HERE.parent / "results/llm-labeler-judgments.jsonl"))
    ap.add_argument("--csv", default=str(HERE / "data/llm-labeler.csv"))
    ap.add_argument("--limit", type=int, default=None, help="cap #queries per corpus (pilot)")
    ap.add_argument("--smoke", action="store_true", help="run ONE live judgment, print it, exit")
    ap.add_argument("--self-test", action="store_true", help="offline κ/candidate checks; no API")
    ap.add_argument("--endpoint", default=TRAPI_ENDPOINT)
    ap.add_argument("--deployment", default=TRAPI_DEPLOYMENT)
    ap.add_argument("--scope", default=TRAPI_SCOPE)
    ap.add_argument("--api-version", default=TRAPI_API_VERSION)
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    react_containers = {c.strip() for c in args.containers.split(",") if c.strip()}
    django_containers = {c.strip() for c in args.django_containers.split(",") if c.strip()}
    print(f"Judge prompt sha256={prompt_sha()[:16]}…  (verbatim in results/RESULTS-external-gold.md)")

    complete, stats = load_backend(endpoint=args.endpoint, deployment=args.deployment,
                                   scope=args.scope, api_version=args.api_version)
    probe = complete("Reply with the single token OK and nothing else.", "PROBE")
    print(f"  the internal endpoint backend ready: deployment={args.deployment} served_model={stats['served_model']} "
          f"endpoint={args.endpoint}")
    print(f"  Probe reply: {probe!r}\n")

    if args.smoke:
        files = load_repo(Path(args.react_repo).expanduser().resolve(), react_containers)
        by_path = {cf.path: cf for cf in files}
        summaries = {cf.path: cf.summary for cf in files}
        bm25 = BM25(to_docs(files))
        gold = json.loads(Path(args.react_gold).read_text())
        q = next(x for x in gold["queries"] if x["relevant"][0] in by_path)
        cands = build_candidates(q["id"], q["query"], q["relevant"][0], bm25, summaries)
        user = judge_user_prompt(gold["repo"], gold["commit"], q["query"], cands)
        print("=== USER PROMPT ===\n" + user + "\n===================")
        resp = complete(JUDGE_SYSTEM_PROMPT, user)
        pick = parse_pick(resp, cands)
        print(f"\nSMOKE {q['id']}: gold={q['relevant'][0]}  raw={resp!r}  pick={pick}  "
              f"agree={pick == q['relevant'][0]}")
        print(f"the internal endpoint stats: {stats}")
        return 0

    react = run_corpus("react", Path(args.react_repo).expanduser().resolve(),
                       Path(args.react_gold).expanduser().resolve(), complete,
                       react_containers, limit=args.limit)
    django = run_corpus("django", Path(args.django_repo).expanduser().resolve(),
                        Path(args.django_gold).expanduser().resolve(), complete,
                        django_containers, limit=args.limit)
    all_recs = react + django

    write_judgments(Path(args.judgments).resolve(), all_recs)
    print(f"\nJudge judgments frozen: {args.judgments}  ({len(all_recs)} records)")

    summaries = [
        summarize_corpus("react", react),
        summarize_corpus("django", django),
        summarize_corpus("pooled", all_recs),
    ]
    write_csv(Path(args.csv).resolve(), summaries)
    print(f"Summary CSV: {args.csv}\n")

    print("Agreement & Cohen's κ (judge gpt-4.1 vs self-authored gold), 95% bootstrap CIs:")
    print(f"  {'corpus':<8}{'n':>4}{'agree':>8}{'agree 95% CI':>22}{'kappa':>8}{'kappa 95% CI':>22}")
    for s in summaries:
        print(f"  {s['corpus']:<8}{s['n']:>4}{s['agreement']:>8.3f}"
              f"{('['+format(s['agreement_lo'],'.3f')+', '+format(s['agreement_hi'],'.3f')+']'):>22}"
              f"{s['kappa']:>8.3f}"
              f"{('['+format(s['kappa_lo'],'.3f')+', '+format(s['kappa_hi'],'.3f')+']'):>22}")

    print("\nDisagreements (judge ≠ gold) — for inspection, not assumed wrong:")
    for r in all_recs:
        if not r["agree"]:
            print(f"  [{r['corpus']}/{r['qid']}] q={r['query']!r}")
            print(f"      gold={r['gold']}")
            print(f"      pick={r['pick']}")

    print(f"\nTRAPI request stats: total_api_requests={stats['api_requests']} "
          f"(incl. 1 probe + retries={stats['retries']})  served_model={stats['served_model']}")
    print("PRIVACY: only public react/django code sent to the internal endpoint; NO vault content. STOP for operator review.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

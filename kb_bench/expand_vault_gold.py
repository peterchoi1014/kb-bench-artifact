#!/usr/bin/env python3
"""expand_vault_gold.py — roadmap #4c (LOCAL): enlarge the vault gold beyond n=52 to shrink the
small-n CIs on the vault read-cost / recall claims.

Threat defended: "small-n". The vault claims (§5.1/§5.3 + RESULTS-read-budget.md) rest on a
52-query gold; a reviewer can ask whether the read-reduction % / Recall@10 CIs are just n=52 noise.
This generator AUTHORS MANY MORE single-target EXACT/PROVENANCE queries DETERMINISTICALLY from page
METADATA ONLY (title + aliases + slug + type from frontmatter — NEVER the body), so the same
UNCHANGED `bench.py --read-cost` can be re-run on a few-hundred-query set and the CIs recomputed and
compared to the n=52 set.

╔══════════════════════════════════════════════════════════════════════════════════════════╗
║ PRIVACY: this is 100% LOCAL. It reads only frontmatter METADATA (title/aliases/slug/type)  ║
║ via the UNCHANGED `bench.load_corpus`. It makes NO external calls and sends NO vault        ║
║ content anywhere. (The the internal endpoint labeler — Part 4a — touches ONLY public code, never the vault.)║
╚══════════════════════════════════════════════════════════════════════════════════════════╝

Template (FIXED before any retrieval number was read; declared verbatim here and in the memo)
--------------------------------------------------------------------------------------------
Enumerate content pages with `bench.load_corpus`, sort by slug (deterministic). For each page
(title T, slug S, type Y, aliases A in frontmatter order) emit EXACTLY ONE query:

  1. name(P) = the first alias a ∈ A that is a *genuinely distinct alternate name* — case-insensitively
     non-empty, a ≠ S, a ≠ S-with-dashes-as-spaces, and a is neither a substring of T nor a superstring
     of T. If none qualifies, name(P) = T (the title). (Using an alternate name — not the verbatim,
     thrice-weighted title — keeps the EXACT recall an HONEST test rather than a tautology.)

  2. By type:
       • Y == "decision"  → class = "provenance",  query = 'the decision record for ' + topic(P)
           where topic(P) = name(P) if it came from an alias, else T with a leading decision marker
           ("Decision:", "Decision —/-", "Verdict:", "RFC —/-") stripped.
       • otherwise         → class = "exact",      query = name(P)

  3. relevant = [S]  (the single gold slug, present in the corpus by construction); id = "vx-NNNN".

Cap: ≤ 400 queries (DECLARED). 388 content pages → ≤ 388 queries (one per page), under the cap. If a
vault ever exceeds the cap, generation stops at the first 400 pages (slug order) and says so.

Output: kb_bench/gold/queries_vault_expanded.json  (schema: {k, _comment, _template, queries:[{id,
class, query, relevant:[slug]}]}). Frozen for scoring by the UNCHANGED bench.py --read-cost.

Stdlib-only, deterministic, local-only.

Usage:
  python3 kb_bench/expand_vault_gold.py --self-test
  python3 kb_bench/expand_vault_gold.py --vault ~/obsidian/the vault
  python3 kb_bench/expand_vault_gold.py --vault ~/obsidian/the vault --out kb_bench/gold/queries_vault_expanded.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from bench import Doc, load_corpus  # noqa: E402  (stdlib at import; LOCAL only)

CAP = 400  # declared hard cap on total generated queries
DECISION_MARKERS = ("decision:", "decision —", "decision -", "decision—", "verdict:", "rfc —", "rfc -", "rfc—")


def _slug_words(slug: str) -> str:
    return slug.replace("-", " ").strip().lower()


def _strip_decision_marker(title: str) -> str:
    t = title.strip()
    low = t.lower()
    for mk in DECISION_MARKERS:
        if low.startswith(mk):
            return t[len(mk):].strip(" —-:").strip()
    return t


def pick_name(doc: Doc) -> tuple[str, bool]:
    """Return (name, from_alias). The first genuinely-distinct alias, else the title.
    `from_alias` is True iff an alias was chosen (used to phrase provenance cleanly)."""
    title = (doc.title or doc.slug).strip()
    tl = title.lower()
    sl = doc.slug.strip().lower()
    sw = _slug_words(doc.slug)
    for a in doc.aliases:
        al = (a or "").strip()
        if not al:
            continue
        all_ = al.lower()
        if all_ == sl or all_ == sw:
            continue                 # it's just the slug spelled out
        if all_ in tl or tl in all_:
            continue                 # too close to the (thrice-weighted) title
        return al, True
    return title, False


def make_query(doc: Doc) -> dict | None:
    name, from_alias = pick_name(doc)
    if not name.strip():
        return None
    if doc.dtype == "decision":
        topic = name if from_alias else _strip_decision_marker(doc.title or doc.slug)
        if not topic.strip():
            topic = name
        return {"class": "provenance", "query": f"the decision record for {topic}", "relevant": [doc.slug]}
    return {"class": "exact", "query": name, "relevant": [doc.slug]}


def generate(docs: list[Doc], cap: int = CAP) -> tuple[list[dict], dict]:
    """Deterministic generation. Returns (queries, stats)."""
    ordered = sorted(docs, key=lambda d: d.slug)
    capped = ordered[:cap]
    queries: list[dict] = []
    n_alias = 0
    seen_query: dict[str, str] = {}
    collisions = 0
    for i, d in enumerate(capped, start=1):
        q = make_query(d)
        if q is None:
            continue
        _, from_alias = pick_name(d)
        if from_alias:
            n_alias += 1
        q["id"] = f"vx-{len(queries) + 1:04d}"
        # reorder keys for readability: id, class, query, relevant
        q = {"id": q["id"], "class": q["class"], "query": q["query"], "relevant": q["relevant"]}
        if q["query"] in seen_query:
            collisions += 1
        else:
            seen_query[q["query"]] = d.slug
        queries.append(q)
    from collections import Counter
    by_class = dict(Counter(q["class"] for q in queries))
    stats = {
        "n_pages_total": len(docs),
        "n_pages_considered": len(capped),
        "capped": len(ordered) > cap,
        "n_queries": len(queries),
        "by_class": by_class,
        "n_from_alias": n_alias,
        "n_from_title_fallback": len(queries) - n_alias,
        "duplicate_query_strings": collisions,
    }
    return queries, stats


TEMPLATE_DOC = (
    "DETERMINISTIC, METADATA-ONLY, LOCAL. One single-target query per content page (sorted by slug, "
    "cap<=400). name(P)=first alias that is a genuinely distinct alternate name (case-insensitively "
    "!= slug, not a sub/superstring of the title), else the title. decision-typed pages -> "
    "class=provenance, query='the decision record for '+topic; all other types -> class=exact, "
    "query=name(P). relevant=[slug]. Generated from frontmatter title/aliases/slug/type ONLY — never "
    "the page body; NO external calls; NO vault content sent anywhere. See "
    "kb_bench/expand_vault_gold.py + results/RESULTS-external-gold.md."
)


def build_blob(queries: list[dict], stats: dict, vault: str) -> dict:
    return {
        "_comment": "Roadmap #4c expanded vault gold — defends the 'small-n' threat by enlarging the "
                    "EXACT/PROVENANCE gold for tighter read-cost / Recall@10 CIs. Companion to the "
                    "n=52 gold/queries.json; scored by the UNCHANGED bench.py --read-cost.",
        "_template": TEMPLATE_DOC,
        "_generated_from": "vault frontmatter metadata only (title/aliases/slug/type); LOCAL; no body, no external calls",
        "_cap": CAP,
        "_stats": stats,
        "k": 10,
        "queries": queries,
    }


# --------------------------------------------------------------------------------------
# Offline self-test (no vault required): synthetic Docs exercise every template branch.
# --------------------------------------------------------------------------------------

def self_test() -> int:
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
        ok = ok and cond

    docs = [
        # alias genuinely distinct -> exact via alias
        Doc(slug="kv-cache", title="KV Cache Attention Efficiency", aliases=["paged attention memory"],
            dtype="concept", body="BODY MUST NOT BE USED", size_bytes=100),
        # all aliases are slug-ish or substrings of title -> exact via title fallback
        Doc(slug="cost-optimization-stack", title="Cost Optimization Stack",
            aliases=["cost optimization stack", "cost-optimization-stack"], dtype="concept",
            body="SECRET", size_bytes=100),
        # decision with clean alias -> provenance via alias
        Doc(slug="decision-mcp-trust", title="Decision: MCP Trust — Hybrid Validation",
            aliases=["hybrid agent validation"], dtype="decision", body="x", size_bytes=100),
        # decision whose aliases are all too-close -> provenance via stripped title
        Doc(slug="decision-pr-policy", title="Decision: CatLab PR Review Policy",
            aliases=["catlab pr review policy"], dtype="decision", body="x", size_bytes=100),
    ]
    queries, stats = generate(docs)

    by_id = {q["id"]: q for q in queries}
    q1 = next(q for q in queries if q["relevant"] == ["kv-cache"])
    check("exact via distinct alias", q1["class"] == "exact" and q1["query"] == "paged attention memory")
    q2 = next(q for q in queries if q["relevant"] == ["cost-optimization-stack"])
    check("exact title fallback when aliases are slug/substring",
          q2["class"] == "exact" and q2["query"] == "Cost Optimization Stack")
    q3 = next(q for q in queries if q["relevant"] == ["decision-mcp-trust"])
    check("provenance via alias", q3["class"] == "provenance"
          and q3["query"] == "the decision record for hybrid agent validation")
    q4 = next(q for q in queries if q["relevant"] == ["decision-pr-policy"])
    check("provenance via stripped-title fallback (no 'Decision:' prefix)",
          q4["class"] == "provenance"
          and q4["query"] == "the decision record for CatLab PR Review Policy")

    check("one query per page", len(queries) == len(docs))
    check("ids are vx-0001.. contiguous", [q["id"] for q in queries] == [f"vx-{i:04d}" for i in range(1, len(docs) + 1)])
    check("every gold is single-target", all(len(q["relevant"]) == 1 for q in queries))
    check("class set ⊆ {exact, provenance}", set(q["class"] for q in queries) <= {"exact", "provenance"})
    check("respects cap", len(queries) <= CAP)

    # determinism: regenerate -> identical
    q_again, _ = generate(docs)
    check("deterministic (re-gen identical)", q_again == queries)

    # body is never read (Doc.body present but template only used metadata) — assert no body string leaked
    blob = build_blob(queries, stats, "vault")
    blob_s = json.dumps(blob)
    check("no page body leaked into queries", "SECRET" not in blob_s and "MUST NOT BE USED" not in blob_s)

    print("\nself-test:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv: list) -> int:
    ap = argparse.ArgumentParser(description="roadmap #4c — deterministically expand the vault gold "
                                             "(EXACT/PROVENANCE) from METADATA ONLY (LOCAL).")
    ap.add_argument("--vault", help="vault root (contains wiki/).")
    ap.add_argument("--out", default=str(HERE / "gold/queries_vault_expanded.json"))
    ap.add_argument("--cap", type=int, default=CAP)
    ap.add_argument("--self-test", action="store_true", help="offline template checks; no vault, no network")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    if not args.vault:
        raise SystemExit("--vault is required (or use --self-test). LOCAL metadata read only.")
    vault = Path(args.vault).expanduser().resolve()
    docs = load_corpus(vault)
    if not docs:
        raise SystemExit(f"No wiki pages found under {vault}/wiki/")

    queries, stats = generate(docs, cap=args.cap)
    blob = build_blob(queries, stats, str(vault))

    out = Path(args.out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(blob, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Vault pages: {stats['n_pages_total']}   Generated queries: {stats['n_queries']}  "
          f"(cap={args.cap}{', CAPPED' if stats['capped'] else ''})")
    print(f"  by class: {stats['by_class']}")
    print(f"  query name source: alias={stats['n_from_alias']}  title-fallback={stats['n_from_title_fallback']}")
    print(f"  duplicate query strings: {stats['duplicate_query_strings']}")
    print(f"Frozen expanded gold: {out}")
    print("PRIVACY: generated from frontmatter metadata only; NO body content; NO external calls.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

#!/usr/bin/env python3
"""codebase_bench.py — does the read-budget-aware *directory-sharded manifest* generalize
from the personal wiki to a real codebase?  (OPTIONAL adapter; not part of the stdlib core.)

The vault's Tier 0 architecture is router -> per-TYPE shard -> page. This adapter mirrors it
for code: router -> per-DIRECTORY shard -> file, where each manifest entry is
`path — leading-comment + top-level symbol names`. It reuses bench.py's UNCHANGED BM25 +
recall_at_k + reads_for so the codebase experiment is scored by the same harness as the vault.

What it measures (same shape as `bench.py --read-cost`):
  * read-count: monolithic flat file-listing vs directory-sharded (router + dir shard) + answer file
  * Recall@10: BM25 over the file-summary corpus — can the manifest even find the answer file?
  * routing recall: can an agent pick the right shard from the router? (the codebase-specific
    risk the vault doesn't have — in the vault, query->type routing is ~free; in code,
    query->directory must be *retrieved*.)

Stdlib-only (imports bench.py, which is stdlib for everything it uses here). Deterministic.

Usage:
  python kb_bench/codebase_bench.py \
      --repo kb_bench/.cache/repos/react \
      --gold kb_bench/gold/codebase_queries.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Reuse the UNCHANGED core harness (same dir).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import BM25, Doc, DEFAULT_READ_BUDGET, reads_for, recall_at_k  # noqa: E402

# --------------------------------------------------------------------------------------
# Corpus: one entry per source file = (repo-relative path, summary, on-disk byte size)
# --------------------------------------------------------------------------------------

INCLUDE_EXTS = {
    ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".coffee",
    ".py", ".go", ".rs", ".java", ".c", ".cc", ".cpp", ".h", ".hpp", ".md",
}
SKIP_DIRS = {".git", "node_modules", "build", "dist", ".cache", "coverage",
             "__pycache__", ".next", "out", ".yarn"}
# Monorepo container dirs: a file `packages/<pkg>/...` shards under `packages/<pkg>` so the
# shard fan-out is meaningful (mirrors the vault's per-type fan-out). Configurable.
DEFAULT_CONTAINERS = {"packages"}

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_SYM_RES = [
    r"export\s+(?:default\s+)?(?:async\s+)?function\s+([A-Za-z0-9_$]+)",
    r"export\s+(?:const|let|var|class)\s+([A-Za-z0-9_$]+)",
    r"^(?:export\s+)?class\s+([A-Za-z0-9_$]+)",
    r"^(?:export\s+)?(?:async\s+)?function\s+([A-Za-z0-9_$]+)",
    r"^def\s+([A-Za-z0-9_]+)",
    r"^class\s+([A-Za-z0-9_]+)",
    r"^func\s+(?:\([^)]*\)\s*)?([A-Za-z0-9_]+)",
    r"^type\s+([A-Za-z0-9_]+)\s+struct",
]


@dataclass
class CodeFile:
    path: str          # repo-root-relative
    summary: str
    size_bytes: int
    shard: str

    def entry_line(self) -> str:
        """One manifest entry — what an agent reads to learn this file exists + what it is."""
        return f"- `{self.path}` — {self.summary}\n"


def path_words(path: str) -> str:
    """Tokenize a path into words (split on / _ - . and camelCase) so BM25 sees words, not
    the literal slug. The exact path string is the gold label and is matched separately."""
    return _CAMEL.sub(" ", re.sub(r"[/_.\-]", " ", path))


def summarize(path: str, text: str, max_chars: int = 360) -> str:
    """Leading description (first heading / doc-comment / meaningful line) + top-level symbol
    names. Strips the repo's license header so it doesn't drown out real signal."""
    t = text
    m = re.match(r"\s*/\*.*?\*/", t, re.S)
    if m and "opyright" in m.group(0):
        t = t[m.end():]
    lines = t.splitlines()

    desc = ""
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if path.endswith(".md"):
            desc = s.lstrip("# ").strip() if s.startswith("#") else s
            break
        if s.startswith("//"):
            c = s.lstrip("/ ").strip()
            if len(c) > 8 and not desc:
                desc = c
            continue
        if s.startswith(("import ", "export {", "'use", '"use', "/*", "*", "}", "{", "require(")):
            continue
        desc = s[:120]
        break

    syms: list[str] = []
    for rgx in _SYM_RES:
        for mm in re.finditer(rgx, t, re.M):
            sym = mm.group(1)
            if sym not in syms:
                syms.append(sym)
            if len(syms) >= 14:
                break
        if len(syms) >= 14:
            break

    parts = []
    if desc:
        parts.append(desc)
    if syms:
        parts.append("symbols: " + " ".join(syms[:14]))
    return (" | ".join(parts))[:max_chars]


def shard_key(relpath: str, containers: set[str]) -> str:
    """Map a repo-relative path to its directory shard.

    A *container* is a directory prefix whose immediate children are large enough to each
    deserve their own shard, so a file under it shards one level DEEPER than the prefix.
    Containers may be MULTI-SEGMENT (e.g. "staging/src/k8s.io") to reach a meaningful
    fan-out in a repo whose top level is shallow (k8s: everything under staging/src is one
    "src" dir). The longest matching container prefix wins. For the common single-segment
    case (React {"packages"}, django {"django"}) this is byte-identical to the original
    `parts[0] in containers -> parts[0]/parts[1]` rule (verified over both corpora)."""
    parts = relpath.split("/")
    if len(parts) == 1:
        return "(root)"
    best = None
    for c in containers:
        cp = c.split("/")
        if len(parts) > len(cp) and parts[:len(cp)] == cp:
            if best is None or len(cp) > len(best.split("/")):
                best = c
    if best is not None:
        cp = best.split("/")
        return "/".join(parts[:len(cp) + 1])
    return parts[0]


def load_repo(repo: Path, containers: set[str],
              skip_dirs: set[str] | None = None) -> list[CodeFile]:
    """Index a repo's source files. `skip_dirs` (default: module SKIP_DIRS) lets a caller
    exclude additional trees (e.g. add "vendor" for a Go repo whose vendor/ is generated
    copies, not source) WITHOUT changing the default React/django file sets."""
    skip = SKIP_DIRS if skip_dirs is None else skip_dirs
    files: list[CodeFile] = []
    for p in sorted(repo.rglob("*")):
        if not p.is_file() or p.suffix not in INCLUDE_EXTS:
            continue
        rel = p.relative_to(repo)
        if any(part in skip for part in rel.parts):
            continue
        relpath = str(rel).replace("\\", "/")
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            text = ""
        files.append(CodeFile(
            path=relpath,
            summary=summarize(relpath, text),
            size_bytes=p.stat().st_size,
            shard=shard_key(relpath, containers),
        ))
    return files


# --------------------------------------------------------------------------------------
# Manifest byte model — what an agent actually reads
# --------------------------------------------------------------------------------------


@dataclass
class CodeManifest:
    files: list[CodeFile]
    containers: set[str]
    shard_bytes: dict[str, int] = field(default_factory=dict)
    shard_files: dict[str, list[CodeFile]] = field(default_factory=dict)
    router_bytes: int = 0
    flat_bytes: int = 0

    def build(self) -> "CodeManifest":
        by_shard: dict[str, list[CodeFile]] = {}
        for cf in self.files:
            by_shard.setdefault(cf.shard, []).append(cf)
        self.shard_files = by_shard
        flat_header = "# Codebase manifest (flat) — all files\n\n"
        flat = len(flat_header.encode("utf-8"))
        for key in sorted(by_shard):
            members = by_shard[key]
            header = f"# Shard: {key} ({len(members)} files)\n\n"
            sb = len(header.encode("utf-8")) + sum(len(m.entry_line().encode("utf-8")) for m in members)
            self.shard_bytes[key] = sb
            flat += sum(len(m.entry_line().encode("utf-8")) for m in members)
        self.flat_bytes = flat
        router_header = "# Codebase manifest — ROUTER (read first)\n\n| shard | files |\n|---|---|\n"
        router = len(router_header.encode("utf-8"))
        for key in sorted(by_shard):
            router += len(f"| {key} | {len(by_shard[key])} |\n".encode("utf-8"))
        self.router_bytes = router
        return self


def to_docs(files: list[CodeFile]) -> list[Doc]:
    """Map each file to a bench.Doc so the UNCHANGED BM25 + recall_at_k apply.
    title = path words (x3), aliases = camel-split basename (x2), body = summary (x1)."""
    docs = []
    for cf in files:
        base = cf.path.split("/")[-1]
        base_noext = base.rsplit(".", 1)[0]
        docs.append(Doc(
            slug=cf.path,
            title=path_words(cf.path),
            aliases=[_CAMEL.sub(" ", base_noext)],
            dtype=cf.shard,
            body=cf.summary,
            size_bytes=cf.size_bytes,
        ))
    return docs


def shard_router(manifest: CodeManifest) -> BM25:
    """A routing retriever: one Doc per shard whose text = its files' basenames + summaries.
    Ranks shards for a query so we can measure whether an agent could pick the right shard."""
    docs = []
    for key in sorted(manifest.shard_files):
        members = manifest.shard_files[key]
        body = " ".join(f"{m.path.split('/')[-1]} {m.summary}" for m in members)
        docs.append(Doc(slug=key, title=path_words(key), aliases=[], dtype="shard", body=body))
    return BM25(docs)


# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def run(repo: Path, gold_path: Path, budget: int, containers: set[str],
        route_topk: int, csv_path: Path | None,
        skip_dirs: set[str] | None = None) -> int:
    files = load_repo(repo, containers, skip_dirs)
    if not files:
        raise SystemExit(f"No source files found under {repo}")
    manifest = CodeManifest(files=files, containers=containers).build()
    docs = to_docs(files)
    bm25 = BM25(docs)
    router_bm25 = shard_router(manifest)
    by_path = {cf.path: cf for cf in files}

    gold = json.loads(gold_path.read_text())
    k = int(gold.get("k", 10))
    queries = gold["queries"]
    missing = sorted({r for q in queries for r in q["relevant"]} - set(by_path))
    if missing:
        print(f"⚠  {len(missing)} gold path(s) not in corpus: {', '.join(missing[:6])}\n")

    n_shards = len(manifest.shard_files)
    shard_reads = sorted(reads_for(b, budget) for b in manifest.shard_bytes.values())
    print(f"Repo: {gold.get('repo','?')} @ {gold.get('commit','?')[:12]}")
    print(f"Files indexed: {len(files)}   Directory shards: {n_shards}   Queries: {len(queries)}   k={k}")
    print(f"Read-budget model — budget={budget} B/read\n")
    print(f"  router (shard list){'':<10}{manifest.router_bytes:>9} B -> {reads_for(manifest.router_bytes, budget):>3} read(s)")
    print(f"  flat manifest (all files){'':<4}{manifest.flat_bytes:>9} B -> {reads_for(manifest.flat_bytes, budget):>3} reads")
    med = shard_reads[len(shard_reads)//2] if shard_reads else 0
    print(f"  dir shard reads: min={shard_reads[0]} median={med} max={shard_reads[-1]}\n")

    # ---- per-query accounting ----
    items = []
    csv_rows = []
    for q in queries:
        gold_files = [by_path[p] for p in q["relevant"] if p in by_path]
        if not gold_files:
            continue
        gold_shards = {cf.shard for cf in gold_files}
        page_reads = sum(reads_for(cf.size_bytes, budget) for cf in gold_files)

        mono_manifest = reads_for(manifest.flat_bytes, budget)
        oracle_manifest = reads_for(manifest.router_bytes, budget) + \
            sum(reads_for(manifest.shard_bytes[s], budget) for s in gold_shards)

        # routed: agent reads router, BM25-picks top-r shards, reads those
        routed = router_bm25.rank(q["query"])[:route_topk]
        routed_manifest = reads_for(manifest.router_bytes, budget) + \
            sum(reads_for(manifest.shard_bytes.get(s, 0), budget) for s in routed)
        routing_hit_1 = 1.0 if routed[:1] and routed[0] in gold_shards else 0.0
        routing_hit_r = 1.0 if gold_shards & set(routed) else 0.0

        ranked = bm25.rank(q["query"])
        recall = recall_at_k(ranked, set(q["relevant"]), k)
        # effective recall if you only search WITHIN the routed shards (the sharded-agent path)
        routed_set = set(routed)
        ranked_routed = [s for s in ranked if by_path[s].shard in routed_set]
        recall_routed = recall_at_k(ranked_routed, set(q["relevant"]), k)

        items.append({
            "id": q["id"], "class": q.get("class", ""),
            "mono_total": mono_manifest + page_reads,
            "oracle_total": oracle_manifest + page_reads,
            "routed_total": routed_manifest + page_reads,
            "mono_manifest": mono_manifest,
            "oracle_manifest": oracle_manifest,
            "routed_manifest": routed_manifest,
            "recall": recall, "recall_routed": recall_routed,
            "routing_hit_1": routing_hit_1, "routing_hit_r": routing_hit_r,
        })
        csv_rows.append({
            "qid": q["id"], "class": q.get("class", ""), "n_gold": len(gold_files),
            "gold_shards": "|".join(sorted(gold_shards)),
            "mono_total": mono_manifest + page_reads,
            "oracle_total": oracle_manifest + page_reads,
            "routed_total": routed_manifest + page_reads,
            "recall_at_k": f"{recall:.4f}", "recall_routed": f"{recall_routed:.4f}",
            "routing_hit_top1": int(routing_hit_1), f"routing_hit_top{route_topk}": int(routing_hit_r),
        })

    def agg(key):
        return _mean([it[key] for it in items])

    print("Reads per query (lower is better) — monolithic vs directory-sharded:")
    print(f"  {'regime':<28}{'mean manifest':>14}{'mean total':>12}{'R@'+str(k):>9}{'rel/read':>10}")
    mono_tot, ora_tot, rou_tot = agg("mono_total"), agg("oracle_total"), agg("routed_total")
    rec, rec_routed = agg("recall"), agg("recall_routed")
    print(f"  {'monolithic (flat listing)':<28}{agg('mono_manifest'):>14.2f}{mono_tot:>12.2f}{rec:>9.3f}{rec/mono_tot if mono_tot else 0:>10.3f}")
    print(f"  {'sharded — oracle routing':<28}{agg('oracle_manifest'):>14.2f}{ora_tot:>12.2f}{rec:>9.3f}{rec/ora_tot if ora_tot else 0:>10.3f}")
    print(f"  {'sharded — BM25 routing (top%d)' % route_topk:<28}{agg('routed_manifest'):>14.2f}{rou_tot:>12.2f}{rec_routed:>9.3f}{rec_routed/rou_tot if rou_tot else 0:>10.3f}")

    red_oracle = (mono_tot - ora_tot) / mono_tot if mono_tot else 0.0
    red_routed = (mono_tot - rou_tot) / mono_tot if mono_tot else 0.0
    print(f"\n  read reduction (oracle routing): {red_oracle*100:.1f}%   (BM25 top-{route_topk} routing): {red_routed*100:.1f}%")
    print(f"  file-level Recall@{k} (full corpus, sharding-independent): {rec:.3f}")
    print(f"  routing recall: top-1 = {agg('routing_hit_1'):.3f}   top-{route_topk} = {agg('routing_hit_r'):.3f}")
    print(f"  Recall@{k} if search is CONFINED to the BM25-routed top-{route_topk} shards: {rec_routed:.3f}")
    print(f"  (gap vs full-corpus recall = the directory-sharding 'routing tax': "
          f"{(rec - rec_routed)*100:.1f} pts)\n")

    # ---- per-class ----
    classes = sorted({it["class"] for it in items if it["class"]})
    if classes:
        print(f"Per-class (n | mono.tot | oracle.tot | R@{k} | route@1 | route@{route_topk} | R@{k}|routed):")
        for cls in classes:
            sub = [it for it in items if it["class"] == cls]
            print(f"  {cls:<12} n={len(sub):<3} "
                  f"mono={_mean([s['mono_total'] for s in sub]):>6.1f} "
                  f"oracle={_mean([s['oracle_total'] for s in sub]):>5.1f} "
                  f"R@{k}={_mean([s['recall'] for s in sub]):.3f} "
                  f"r@1={_mean([s['routing_hit_1'] for s in sub]):.3f} "
                  f"r@{route_topk}={_mean([s['routing_hit_r'] for s in sub]):.3f} "
                  f"Rrouted={_mean([s['recall_routed'] for s in sub]):.3f}")
        print()

    # ---- budget sweep ----
    print("Read-budget sweep (recall is budget-invariant):")
    print(f"  {'budget(B)':>10}{'mono.tot':>10}{'oracle.tot':>12}{'reduction':>11}{'R@'+str(k):>8}")
    base = {cf.path: cf for cf in files}
    for b in sorted({4096, 8192, 16384, budget, 32768, 65536}):
        m = reads_for(manifest.flat_bytes, b)
        mt, ot = [], []
        for q in queries:
            gf = [base[p] for p in q["relevant"] if p in base]
            if not gf:
                continue
            pr = sum(reads_for(cf.size_bytes, b) for cf in gf)
            gs = {cf.shard for cf in gf}
            mt.append(m + pr)
            ot.append(reads_for(manifest.router_bytes, b) + sum(reads_for(manifest.shard_bytes[s], b) for s in gs) + pr)
        mm, oo = _mean(mt), _mean(ot)
        tag = "  <- default" if b == budget else ""
        print(f"  {b:>10}{mm:>10.2f}{oo:>12.2f}{((mm-oo)/mm*100 if mm else 0):>10.0f}%{rec:>8.3f}{tag}")
    print()

    if csv_path:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        import csv as _csv
        with csv_path.open("w", newline="") as fh:
            w = _csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()), lineterminator="\n")
            w.writeheader()
            for r in csv_rows:
                w.writerow(r)
        print(f"Codebase read-cost CSV written: {csv_path}")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="codebase generalization of the sharded-manifest read-budget metric")
    here = Path(__file__).resolve().parent
    ap.add_argument("--repo", default=str(here / ".cache/repos/react"), help="path to a cloned repo")
    ap.add_argument("--gold", default=str(here / "gold/codebase_queries.json"))
    ap.add_argument("--read-budget", type=int, default=DEFAULT_READ_BUDGET)
    ap.add_argument("--containers", default=",".join(sorted(DEFAULT_CONTAINERS)),
                    help="comma-list of monorepo container dirs sharded one level deeper")
    ap.add_argument("--route-topk", type=int, default=3, help="# shards a BM25-routing agent reads")
    ap.add_argument("--skip-extra-dirs", default="",
                    help="comma-list of dir names to exclude IN ADDITION to the defaults "
                         "(e.g. 'vendor' for a Go repo whose vendor/ is generated copies)")
    ap.add_argument("--csv", help="optional per-query CSV output path")
    args = ap.parse_args(argv)
    containers = {c.strip() for c in args.containers.split(",") if c.strip()}
    extra_skip = {c.strip() for c in args.skip_extra_dirs.split(",") if c.strip()}
    skip_dirs = (SKIP_DIRS | extra_skip) if extra_skip else None
    return run(Path(args.repo).expanduser().resolve(), Path(args.gold).expanduser().resolve(),
               args.read_budget, containers, args.route_topk,
               Path(args.csv).expanduser().resolve() if args.csv else None,
               skip_dirs)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

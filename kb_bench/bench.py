#!/usr/bin/env python3
"""kb-bench — a tiny, dependency-free retrieval bake-off harness for a markdown vault.

It exists to answer ONE question objectively: does adding a retrieval lane (BM25, graph,
hybrid) actually beat the status quo on THIS vault, before you build it? See
docs/RETRIEVAL_ARCHITECTURE.md — this is the "benchmark decides Tiers 1-3" arbiter.

Design goals (match the repo's constraints):
  * Local-only, stdlib-only. Runs with system python3, no venv, no embeddings.
  * Corpus unit = one wiki page. The markdown files are the source of truth.
  * Pluggable retrievers. BM25 and a naive baseline ship here; FTS5 / PPR plug in later
    behind the same Retriever interface.
  * Metrics: Recall@k, MRR, nDCG@k, exact-lookup-success@1 — computed in plain Python.
  * RRF (k=60) to fuse lanes without score calibration.

Usage:
  python kb_bench/bench.py --self-test                 # run on the bundled example/ corpus
  python kb_bench/bench.py --vault /path/to/vault      # eval gold/queries.json against a real vault
  python kb_bench/bench.py --vault /path/to/vault --query "kv cache compression"   # ad-hoc, no eval
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------------------
# Corpus loading
# --------------------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class Doc:
    slug: str
    title: str
    aliases: list[str]
    dtype: str
    body: str
    links: list[str] = field(default_factory=list)  # outbound wikilink/related targets (slugs)
    size_bytes: int = 0  # on-disk byte size of the source page (for the read-budget model)

    def field_tokens(self, title_w: int = 3, alias_w: int = 2) -> list[str]:
        """Combined token stream with crude column weighting (mirrors FTS5 bm25 weights):
        title tokens repeated title_w times, alias tokens alias_w times, body x1."""
        toks: list[str] = []
        toks += tokenize(self.title) * title_w
        toks += tokenize(" ".join(self.aliases)) * alias_w
        toks += tokenize(self.body)
        return toks


def _parse_frontmatter(raw: str) -> tuple[dict, str]:
    """Minimal YAML-ish frontmatter parse — no external deps. Returns (meta, body)."""
    if not raw.startswith("---"):
        return {}, raw
    end = raw.find("\n---", 3)
    if end == -1:
        return {}, raw
    block = raw[3:end].strip("\n")
    body = raw[end + 4 :]
    meta: dict = {}
    key = None
    for line in block.splitlines():
        if re.match(r"^[A-Za-z0-9_]+:", line):
            key, _, val = line.partition(":")
            key = key.strip()
            val = val.strip()
            if val.startswith("[") and val.endswith("]"):
                meta[key] = [v.strip().strip("\"'") for v in val[1:-1].split(",") if v.strip()]
            elif val:
                meta[key] = val.strip("\"'")
            else:
                meta[key] = []
        elif key and re.match(r"^\s*-\s+", line):  # list item continuation
            item = re.sub(r"^\s*-\s+", "", line).strip().strip("\"'")
            if isinstance(meta.get(key), list):
                meta[key].append(item)
            else:
                meta[key] = [item]
    return meta, body


def load_corpus(vault: Path) -> list[Doc]:
    """Load wiki pages as docs. Skips derived/index artifacts (_index.md, _index/, _*-prefixed)."""
    docs: list[Doc] = []
    wiki = vault / "wiki"
    if not wiki.is_dir():
        # allow pointing --vault directly at a folder of .md files (e.g. the example corpus)
        wiki = vault
    for md in sorted(wiki.rglob("*.md")):
        rel = md.relative_to(wiki)
        if any(part.startswith("_") for part in rel.parts):
            continue  # _index.md, _index/, _review-queue.md, etc. are not content
        raw = md.read_text(encoding="utf-8", errors="replace")
        meta, body = _parse_frontmatter(raw)
        aliases = meta.get("aliases", [])
        if isinstance(aliases, str):
            aliases = [aliases]
        related = meta.get("related", [])
        if isinstance(related, str):
            related = [related]
        # outbound graph edges = related: frontmatter + body [[wikilinks]] (deduped slugs)
        link_slugs = []
        for r in related:
            m = re.search(r"\[\[([^\]|#]+)", str(r))
            link_slugs.append((m.group(1) if m else str(r)).strip())
        link_slugs += [t.split("|")[0].split("#")[0].strip()
                       for t in re.findall(r"\[\[([^\]]+)\]\]", body)]
        seen_l = set()
        links = [s for s in link_slugs if s and s not in seen_l and not seen_l.add(s)]
        docs.append(
            Doc(
                slug=md.stem,
                title=str(meta.get("title", md.stem)),
                aliases=[str(a) for a in aliases],
                dtype=str(meta.get("type", rel.parts[0] if len(rel.parts) > 1 else "")),
                body=body,
                links=links,
                size_bytes=md.stat().st_size,
            )
        )
    return docs


# --------------------------------------------------------------------------------------
# Retrievers — pluggable behind a tiny interface: .rank(query) -> [slug, ...] best-first
# --------------------------------------------------------------------------------------


class Retriever:
    name = "base"

    def rank(self, query: str) -> list[str]:  # pragma: no cover - interface
        raise NotImplementedError


class NaiveTF(Retriever):
    """Status-quo baseline: rank by raw query-term frequency (no IDF). Approximates a grep."""

    name = "naive-tf"

    def __init__(self, docs: list[Doc]):
        self.toks = {
            d.slug: tokenize(d.title + " " + " ".join(d.aliases) + " " + d.body) for d in docs
        }

    def rank(self, query: str) -> list[str]:
        q = set(tokenize(query))
        scored = []
        for slug, toks in self.toks.items():
            scored.append((sum(1 for t in toks if t in q), slug))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [slug for score, slug in scored if score > 0]


class BM25(Retriever):
    """Okapi BM25 with field weighting — the Tier 1 lexical lane, in pure Python."""

    name = "bm25"

    def __init__(self, docs: list[Doc], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.slugs = [d.slug for d in docs]
        doc_toks = {d.slug: d.field_tokens() for d in docs}
        self.doc_len = {s: len(t) for s, t in doc_toks.items()}
        self.avgdl = (sum(self.doc_len.values()) / len(self.doc_len)) if self.doc_len else 0.0
        self.tf = {s: _counter(t) for s, t in doc_toks.items()}
        df: dict[str, int] = {}
        for counts in self.tf.values():
            for term in counts:
                df[term] = df.get(term, 0) + 1
        n = len(self.slugs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def rank(self, query: str) -> list[str]:
        return self.rank_weighted({t: 1.0 for t in tokenize(query)})

    def rank_weighted(self, term_weights: dict) -> list[str]:
        """BM25 with per-term query weights (enables RM3 query expansion)."""
        if not term_weights:
            return []
        scored = []
        for slug in self.slugs:
            counts = self.tf[slug]
            dl = self.doc_len[slug]
            score = 0.0
            for term, w in term_weights.items():
                f = counts.get(term, 0)
                if f == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                score += w * idf * (f * (self.k1 + 1)) / denom
            if score > 0:
                scored.append((score, slug))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [slug for _, slug in scored]


class BM25RM3(Retriever):
    """BM25 + RM3 pseudo-relevance feedback — the embedding-free attack on the vocabulary gap.

    Run BM25, take the top `fb_docs` as pseudo-relevant, harvest their most informative terms
    (collection-IDF-weighted), interpolate them with the original query (weight `lam` on the
    original), and re-rank. Classic IR technique; bridges synonym/paraphrase gaps without any
    embeddings or model. The question this answers: can cheap query expansion close the
    semantic-recall gap before we reach for a Tier 3 embedding pipeline?
    """

    name = "bm25+rm3"

    def __init__(self, docs: list[Doc], fb_docs: int = 10, fb_terms: int = 15, lam: float = 0.6):
        self.bm25 = BM25(docs)
        self.fb_docs, self.fb_terms, self.lam = fb_docs, fb_terms, lam
        self.doc_toks = {d.slug: d.field_tokens() for d in docs}

    def rank(self, query: str) -> list[str]:
        q_terms = tokenize(query)
        if not q_terms:
            return []
        top = self.bm25.rank(query)[: self.fb_docs]
        if not top:
            return self.bm25.rank(query)
        # relevance model: term mass across feedback docs, weighted by IDF (favor discriminative terms)
        rm: dict[str, float] = {}
        for slug in top:
            toks = self.doc_toks.get(slug, [])
            if not toks:
                continue
            counts = _counter(toks)
            n = len(toks)
            for term, c in counts.items():
                if len(term) < 3:
                    continue
                rm[term] = rm.get(term, 0.0) + (c / n) * self.bm25.idf.get(term, 0.0)
        exp = sorted(rm.items(), key=lambda x: -x[1])[: self.fb_terms]
        z = sum(w for _, w in exp) or 1.0
        # interpolate: original query terms get lam, expansion terms share (1-lam)
        weights: dict[str, float] = {}
        for t in q_terms:
            weights[t] = weights.get(t, 0.0) + self.lam / len(q_terms)
        for t, w in exp:
            weights[t] = weights.get(t, 0.0) + (1 - self.lam) * (w / z)
        return self.bm25.rank_weighted(weights)


def _counter(items: list[str]) -> dict[str, int]:
    c: dict[str, int] = {}
    for it in items:
        c[it] = c.get(it, 0) + 1
    return c


class FTS5(Retriever):
    """SQLite FTS5 / BM25 — the Tier 1 lexical lane as actually shipped (tools/kb-search).

    Builds an in-memory FTS5 index over the same corpus so it's measured apples-to-apples
    against the pure-Python BM25 and naive baselines. Mirrors kb-search's column weighting
    (title 10x / headings 5x / body 1x) and `porter unicode61` tokenizer. Skipped gracefully
    if the SQLite build lacks FTS5.
    """

    name = "fts5"

    def __init__(self, docs: list[Doc]):
        import sqlite3
        self.db = sqlite3.connect(":memory:")
        self.db.executescript(
            "CREATE TABLE pages(id INTEGER PRIMARY KEY, slug TEXT, title TEXT, headings TEXT, body TEXT);"
            "CREATE VIRTUAL TABLE fts USING fts5(title, headings, body, content='pages',"
            " content_rowid='id', tokenize='porter unicode61 remove_diacritics 2');"
        )
        for i, d in enumerate(docs, start=1):
            headings = " ".join(re.findall(r"^#{1,6}\s+(.*)$", d.body, re.M))
            title = f"{d.title} {' '.join(d.aliases)}".strip()
            self.db.execute("INSERT INTO pages(id, slug, title, headings, body) VALUES (?,?,?,?,?)",
                            (i, d.slug, title, headings, d.body))
            self.db.execute("INSERT INTO fts(rowid, title, headings, body) VALUES (?,?,?,?)",
                            (i, title, headings, d.body))
        self.db.commit()

    @staticmethod
    def available() -> bool:
        import sqlite3
        try:
            c = sqlite3.connect(":memory:")
            c.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
            return True
        except Exception:
            return False

    def rank(self, query: str) -> list[str]:
        terms = re.findall(r"[a-z0-9]+", query.lower())
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in terms)
        rows = self.db.execute(
            "SELECT p.slug FROM fts JOIN pages p ON p.id = fts.rowid "
            "WHERE fts MATCH ? ORDER BY bm25(fts, 10.0, 5.0, 1.0)",
            (match,),
        ).fetchall()
        return [r[0] for r in rows]


class GraphPPR(Retriever):
    """Tier 2 — BM25-seeded Personalized PageRank over the existing wikilink graph.

    Embedding-free, no LLM extraction (the [[wikilink]]/related: graph already exists). BM25
    picks seed pages; PPR diffuses probability along the (undirected) link graph so pages that
    are *connected* to strong lexical hits surface even when they don't share the query
    vocabulary. Hub pages are de-weighted (IDF-style, by degree) so PPR isn't dragged toward
    high-degree nodes — the documented failure mode.

    This is a faithful in-bench prototype of the production Tier 2 lane: if it lifts
    multihop/sensemaking recall here, the design is worth shipping; if not, it isn't.
    """

    name = "ppr"

    def __init__(self, docs: list[Doc], seeds: int = 5, alpha: float = 0.85, iters: int = 30):
        self.alpha, self.iters, self.seeds = alpha, iters, seeds
        self.bm25 = BM25(docs)
        slugset = {d.slug for d in docs}
        # undirected adjacency, restricted to real pages
        self.adj: dict[str, list[str]] = {d.slug: [] for d in docs}
        for d in docs:
            for t in d.links:
                if t in slugset and t != d.slug:
                    self.adj[d.slug].append(t)
                    self.adj[t].append(d.slug)
        self.adj = {k: sorted(set(v)) for k, v in self.adj.items()}
        self.deg = {k: max(len(v), 1) for k, v in self.adj.items()}

    def rank(self, query: str) -> list[str]:
        seed_pages = self.bm25.rank(query)[: self.seeds]
        if not seed_pages:
            return []
        # personalization: BM25 rank-weighted, hub-deweighted (1/sqrt(deg))
        pers: dict[str, float] = {}
        for i, s in enumerate(seed_pages):
            pers[s] = (1.0 / (i + 1)) / (self.deg[s] ** 0.5)
        z = sum(pers.values()) or 1.0
        pers = {k: v / z for k, v in pers.items()}
        # power iteration
        score = dict(pers)
        for _ in range(self.iters):
            nxt = {k: (1 - self.alpha) * pers.get(k, 0.0) for k in self.adj}
            for node, sc in score.items():
                nbrs = self.adj.get(node, ())
                if not nbrs:
                    continue
                share = self.alpha * sc / len(nbrs)
                for m in nbrs:
                    nxt[m] = nxt.get(m, 0.0) + share
            score = nxt
        return [s for s, _ in sorted(score.items(), key=lambda x: -x[1]) if score[s] > 0]


# --------------------------------------------------------------------------------------
# Tier 3 (optional, benchmark-only) — local dense embeddings + HyDE
#
# These two lanes are the *only* part of kb-bench that reaches outside the stdlib. The
# import is lazy (inside __init__), so `--self-test`, the default eval, and ad-hoc query
# never touch torch — the product/harness stays stdlib-only. They are constructed only in
# the dedicated `--compare` driver. Install once into a throwaway venv:
#   uv venv ~/.venvs/kb-bench
#   ~/.venvs/kb-bench/bin/python -m pip ... (see README "Benchmark-only deps")
# and run with that interpreter.
#
# Fairness contract (so the dense/HyDE comparison can't be accused of being rigged):
#   * passage text = title + aliases + body ONLY — never the slug (the slug IS the gold
#     label; embedding it would leak the answer), never `related`/`[[wikilinks]]`.
#   * bge-small-en-v1.5 instruction convention: real queries get the official
#     "Represent this sentence for searching relevant passages: " prefix; passages get no
#     prefix; embeddings are L2-normalized so dot product == cosine.
#   * HyDE embeds the hypothetical *document* as a PASSAGE (no query prefix) — canonical
#     HyDE — against the SAME page-embedding matrix the dense lane uses.
#   * full deterministic ranking over every page, ties broken by (-score, slug) — identical
#     tiebreak policy to the lexical lanes (see BM25.rank_weighted).
# --------------------------------------------------------------------------------------

# Bump when anything that changes the embeddings (model, prefix, truncation policy) changes,
# to invalidate every on-disk cache entry.
DENSE_CACHE_VERSION = "1"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
# Char cap on embedded passage text. bge-small truncates at max_seq_length=512 tokens
# (~2k chars for English); we cap a touch under that and let title+aliases LEAD the string
# so the discriminative fields always survive truncation on long pages.
DENSE_MAX_CHARS = 2200


def _resolve_model_revision(model_name: str) -> str:
    """Best-effort local snapshot commit hash for the cache key (no network call)."""
    try:
        import glob
        from huggingface_hub.constants import HF_HUB_CACHE
        base = os.path.join(HF_HUB_CACHE, "models--" + model_name.replace("/", "--"), "snapshots")
        snaps = sorted(d for d in glob.glob(base + "/*") if os.path.isdir(d))
        if snaps:
            return os.path.basename(snaps[-1])
    except Exception:
        pass
    return "unknown"


class DenseRetriever(Retriever):
    """Tier 3 — local sentence-embedding dense retrieval (bge-small-en-v1.5, CPU).

    Embeds every page once (cached to disk) and ranks pages by cosine similarity to the
    embedded query. This is the *real* semantic retriever the embedding-free claim must be
    measured against — not a strawman. Optional, benchmark-only; torch is imported lazily.
    """

    name = "dense"

    def __init__(
        self,
        docs: list[Doc],
        model_name: str = "BAAI/bge-small-en-v1.5",
        cache_dir: Path | None = None,
        max_chars: int = DENSE_MAX_CHARS,
    ):
        try:
            import numpy as np
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover - environment guard
            raise SystemExit(
                "The dense/HyDE lanes need the benchmark-only deps (torch + "
                "sentence-transformers). Create the venv and run with it:\n"
                "  uv venv ~/.venvs/kb-bench\n"
                "  uv pip install --python ~/.venvs/kb-bench/bin/python torch "
                "--index-url https://download.pytorch.org/whl/cpu\n"
                "  uv pip install --python ~/.venvs/kb-bench/bin/python sentence-transformers\n"
                "  ~/.venvs/kb-bench/bin/python kb_bench/bench.py --vault <vault> --compare"
            ) from e
        self._np = np
        self.model_name = model_name
        self.max_chars = max_chars
        self.model = SentenceTransformer(model_name)
        try:
            self.max_seq_length = int(self.model.max_seq_length)
        except Exception:
            self.max_seq_length = 0
        self.revision = _resolve_model_revision(model_name)
        self.slugs = [d.slug for d in docs]
        self.passages = [self._passage_text(d, max_chars) for d in docs]
        self.emb = self._load_or_build(cache_dir)  # (n_docs, dim) float32, L2-normalized

    @staticmethod
    def _passage_text(d: Doc, max_chars: int) -> str:
        """Embedded text = title + aliases + body (title/aliases LEAD so they survive
        truncation). NEVER includes the slug (the gold label) or link/related targets."""
        head = d.title
        if d.aliases:
            head = head + " " + " ".join(d.aliases)
        return (head + "\n" + d.body)[:max_chars]

    def _cache_path(self, cache_dir: Path | None) -> Path | None:
        if cache_dir is None:
            return None
        import hashlib

        meta = {
            "v": DENSE_CACHE_VERSION,
            "model": self.model_name,
            "revision": self.revision,
            "normalize": True,
            "query_prefix": BGE_QUERY_PREFIX,
            "passage_prefix": "",
            "max_chars": self.max_chars,
            "max_seq_length": self.max_seq_length,
        }
        h = hashlib.sha256()
        h.update(json.dumps(meta, sort_keys=True).encode())
        # content hash binds the EXACT post-truncation passage strings + their slug identity
        for slug, p in zip(self.slugs, self.passages):
            h.update(slug.encode("utf-8"))
            h.update(b"\x00")
            h.update(p.encode("utf-8"))
            h.update(b"\x01")
        model_tag = self.model_name.replace("/", "_")
        return cache_dir / f"emb-{model_tag}-{h.hexdigest()[:16]}.npz"

    def _load_or_build(self, cache_dir: Path | None):
        np = self._np
        path = self._cache_path(cache_dir)
        if path is not None and path.is_file():
            data = np.load(path, allow_pickle=False)
            if list(data["slugs"]) == self.slugs:
                return data["emb"].astype("float32")
        emb = self.model.encode(
            self.passages, normalize_embeddings=True, batch_size=64, show_progress_bar=False
        )
        emb = np.asarray(emb, dtype="float32")
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, slugs=np.array(self.slugs), emb=emb)
        return emb

    def _rank_by_vector(self, qv) -> list[str]:
        scores = self.emb @ qv  # cosine (both sides L2-normalized)
        order = sorted(range(len(self.slugs)), key=lambda i: (-float(scores[i]), self.slugs[i]))
        return [self.slugs[i] for i in order]

    def embed_query(self, query: str):
        v = self.model.encode([BGE_QUERY_PREFIX + query], normalize_embeddings=True)[0]
        return self._np.asarray(v, dtype="float32")

    def embed_passage(self, text: str):
        v = self.model.encode([text], normalize_embeddings=True)[0]
        return self._np.asarray(v, dtype="float32")

    def rank(self, query: str) -> list[str]:
        return self._rank_by_vector(self.embed_query(query))


class HydeRetriever(Retriever):
    """HyDE — Hypothetical Document Embeddings. An LLM writes a hypothetical answer passage
    for the query (frozen, blind, offline — see gold/hyde_docs.json); we embed that passage
    (as a PASSAGE, no query prefix) and rank pages against the SHARED dense page-embedding
    matrix. The sibling method a reviewer demands next to a plain dense lane.

    `hyde_by_id` maps query-id -> hypothetical passage. Queries with no frozen hypothetical
    (the non-semantic controls) fall back to plain dense retrieval on the verbatim query, so
    the over-all-52 column is well defined; the semantic-21 column uses only frozen docs.
    """

    name = "hyde"

    def __init__(self, dense: DenseRetriever, hyde_by_id: dict[str, str]):
        self.dense = dense
        self.hyde_by_id = hyde_by_id

    def rank_for(self, qid: str, query: str) -> list[str]:
        passage = self.hyde_by_id.get(qid)
        if passage:
            return self.dense._rank_by_vector(self.dense.embed_passage(passage))
        return self.dense.rank(query)  # fallback: verbatim-query dense

    def rank(self, query: str) -> list[str]:  # pragma: no cover - use rank_for in compare
        return self.dense.rank(query)


# --------------------------------------------------------------------------------------
# Fusion — Reciprocal Rank Fusion (score-free; the canonical lexical+graph combiner)
# --------------------------------------------------------------------------------------


def rrf(rankings: list[list[str]], k: int = 60, depth: int = 100) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, slug in enumerate(ranking[:depth], start=1):
            scores[slug] = scores.get(slug, 0.0) + 1.0 / (k + rank)
    return [s for s, _ in sorted(scores.items(), key=lambda x: -x[1])]


# --------------------------------------------------------------------------------------
# Metrics — Recall@k, MRR, nDCG@k, exact-lookup-success@1 (binary relevance)
# --------------------------------------------------------------------------------------


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for i, slug in enumerate(ranked, start=1):
        if slug in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    dcg = 0.0
    for i, slug in enumerate(ranked[:k], start=1):
        if slug in relevant:
            dcg += 1.0 / math.log2(i + 1)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return (dcg / ideal) if ideal else 0.0


def exact_success_at_1(ranked: list[str], relevant: set[str]) -> float:
    return 1.0 if ranked and ranked[0] in relevant else 0.0


# --------------------------------------------------------------------------------------
# Read-budget model — reads-per-query as a first-class metric (CORE, stdlib-only)
#
# The load-bearing systems-track claim: a Tier 0 *sharded* manifest (slim router +
# per-type shards) lets an agent answer a query while reading far fewer bytes than the
# pre-sharding *monolithic* flat manifest. Classical IR assumes free random reads; an agent
# pays a per-document I/O cost because every tool read is truncated at a fixed budget
# (GitHub Copilot CLI truncates at 20 KB). So "reads per query" is the real cost unit.
#
# This is NOT an architectural assertion — it is measured off the actual manifest bytes on
# disk and the actual gold pages, deterministically. See docs/RETRIEVAL_ARCHITECTURE.md
# (which asserts "27 -> 2-3 reads, 89-93% fewer"); this instrument reports the REAL numbers,
# which differ because shards have themselves grown past one read (concepts.md is ~96 KB).
# --------------------------------------------------------------------------------------

DEFAULT_READ_BUDGET = 20480  # bytes an agent consumes per truncated read (Copilot CLI cap)

# Page type -> registry shard filename. Mirrors tools/kb-indexer SHARD_OF exactly. Types
# without a dedicated shard co-locate in concepts.md (the indexer's documented fallback).
SHARD_OF = {
    "concept": "concepts.md",
    "project": "projects.md",
    "person": "people.md",
    "decision": "decisions.md",
    "tool": "tools.md",
    "meeting": "meetings.md",
}
SHARD_FALLBACK = "concepts.md"
GRAPH_SHARD = "graph.md"
ROUTER_REL = "wiki/_index.md"
SHARD_DIR_REL = "wiki/_index"
# Registry shards that make up the page metadata an agent scans. (changelog.md is generation
# history, never read to answer a query, so it is excluded from the manifest payload.)
REGISTRY_SHARDS = ["concepts.md", "projects.md", "people.md", "decisions.md", "tools.md", "meetings.md"]
# Query classes whose answers span linked pages -> the read protocol also reads graph.md
# ("graph.md only if broad/multi-hop", docs/RETRIEVAL_ARCHITECTURE.md).
GRAPH_CLASSES = {"multihop", "sensemaking"}


def reads_for(nbytes: int, budget: int = DEFAULT_READ_BUDGET) -> int:
    """Truncated reads needed to consume a file of nbytes at the given per-read budget.

    reads(file) = ceil(size_bytes / budget); an empty/missing file costs 0 reads."""
    if nbytes <= 0:
        return 0
    return max(1, math.ceil(nbytes / budget))


@dataclass
class ManifestModel:
    """Byte sizes of the live Tier 0 sharded manifest, read straight off disk. Deterministic.

    Two monolithic baselines are exposed so the reduction can't be accused of cherry-picking:
      * registry  = the 6 per-type shards concatenated (just "all page metadata")
      * flat      = registry + graph.md (matches the historical pre-sharding flat _index.md,
                    the ~525 KB / ~27-read file Tier 0 replaced)
    """

    router_bytes: int
    shard_bytes: dict[str, int]  # filename -> on-disk size (incl. graph.md)

    @classmethod
    def from_vault(cls, vault: Path) -> "ManifestModel | None":
        router = vault / ROUTER_REL
        sdir = vault / SHARD_DIR_REL
        if not router.is_file() or not sdir.is_dir():
            return None
        shard_bytes: dict[str, int] = {}
        for name in REGISTRY_SHARDS + [GRAPH_SHARD]:
            p = sdir / name
            shard_bytes[name] = p.stat().st_size if p.is_file() else 0
        return cls(router_bytes=router.stat().st_size, shard_bytes=shard_bytes)

    def registry_bytes(self) -> int:
        return sum(self.shard_bytes.get(s, 0) for s in REGISTRY_SHARDS)

    def flat_bytes(self) -> int:
        return self.registry_bytes() + self.shard_bytes.get(GRAPH_SHARD, 0)

    def monolithic_bytes(self, baseline: str) -> int:
        return self.flat_bytes() if baseline == "flat" else self.registry_bytes()


@dataclass
class ReadCost:
    """Per-query read accounting under one manifest regime, at one read budget."""

    manifest_reads: int  # reads to LOCATE the page(s) (router + shard(s), or the flat file)
    page_reads: int      # reads to CONSUME the gold page(s) — identical across regimes

    @property
    def total(self) -> int:
        return self.manifest_reads + self.page_reads


def shard_for_type(dtype: str) -> str:
    return SHARD_OF.get(dtype, SHARD_FALLBACK)


def query_read_cost(
    gold_docs: list[Doc],
    qclass: str,
    model: ManifestModel,
    budget: int,
    baseline: str,
) -> tuple[ReadCost, ReadCost]:
    """(monolithic, sharded) read cost to answer one query given its gold pages.

    Monolithic: scan the whole flat/registry manifest, then read the answer page(s).
    Sharded:    router (always 1 read) + only the type shard(s) the gold pages live in
                (+ graph.md for multi-hop/sensemaking), then read the answer page(s).
    Answer-page reads are identical in both regimes (they cancel in the reduction) but are
    included in `.total` so the absolute end-to-end cost is honest.
    """
    page_reads = sum(reads_for(d.size_bytes, budget) for d in gold_docs)

    mono = ReadCost(manifest_reads=reads_for(model.monolithic_bytes(baseline), budget),
                    page_reads=page_reads)

    needed = {shard_for_type(d.dtype) for d in gold_docs}
    if qclass in GRAPH_CLASSES:
        needed.add(GRAPH_SHARD)
    shard_reads = sum(reads_for(model.shard_bytes.get(s, 0), budget) for s in needed)
    sharded = ReadCost(manifest_reads=reads_for(model.router_bytes, budget) + shard_reads,
                       page_reads=page_reads)
    return mono, sharded




@dataclass
class Aggregate:
    n: int = 0
    recall: float = 0.0
    mrr: float = 0.0
    ndcg: float = 0.0
    exact: float = 0.0
    latency_ms: list[float] = field(default_factory=list)

    def add(self, ranked, relevant, k):
        self.n += 1
        self.recall += recall_at_k(ranked, relevant, k)
        self.mrr += reciprocal_rank(ranked, relevant)
        self.ndcg += ndcg_at_k(ranked, relevant, k)
        self.exact += exact_success_at_1(ranked, relevant)

    def row(self, name, k):
        if self.n == 0:
            return f"{name:<16} (no queries)"
        p = sorted(self.latency_ms)
        p95 = p[min(int(len(p) * 0.95), len(p) - 1)] if p else 0.0
        return (
            f"{name:<16} R@{k}={self.recall/self.n:.3f}  MRR={self.mrr/self.n:.3f}  "
            f"nDCG@{k}={self.ndcg/self.n:.3f}  exact@1={self.exact/self.n:.3f}  "
            f"p95={p95:.1f}ms  (n={self.n})"
        )


def build_retrievers(docs: list[Doc]) -> list[Retriever]:
    retrievers: list[Retriever] = [NaiveTF(docs), BM25(docs), BM25RM3(docs)]
    if FTS5.available():
        retrievers.append(FTS5(docs))
    # Tier 2 graph lane — only meaningful if the corpus actually has a link graph.
    if any(d.links for d in docs):
        retrievers.append(GraphPPR(docs))
    return retrievers


def run_eval(docs: list[Doc], gold: dict, write_runs: Path | None = None) -> int:
    k = int(gold.get("k", 10))
    queries = gold["queries"]
    retrievers = build_retrievers(docs)
    slugset = {d.slug for d in docs}

    # Keep the harness honest: warn about gold judgments that don't resolve to a real page.
    missing = sorted({r for q in queries for r in q["relevant"]} - slugset)
    if missing:
        shown = ", ".join(missing[:8]) + (" …" if len(missing) > 8 else "")
        print(f"⚠  {len(missing)} gold relevance target(s) not in corpus: {shown}\n")

    # RRF fuses the real lexical lanes (everything but naive and the graph lane).
    fuse_names = [r.name for r in retrievers if r.name not in ("naive-tf", "ppr")]
    fuse_label = "rrf(" + "+".join(fuse_names) + ")"
    have_ppr = any(r.name == "ppr" for r in retrievers)
    aggs = {r.name: Aggregate() for r in retrievers}
    aggs[fuse_label] = Aggregate()
    if have_ppr:
        aggs["rrf(bm25+ppr)"] = Aggregate()  # the Tier 2 question: does graph lift recall?
    runs: dict[str, list[str]] = {}

    for q in queries:
        relevant = set(q["relevant"])
        by_name: dict[str, list[str]] = {}
        for r in retrievers:
            t0 = time.perf_counter()
            ranked = r.rank(q["query"])
            aggs[r.name].latency_ms.append((time.perf_counter() - t0) * 1000)
            by_name[r.name] = ranked
            aggs[r.name].add(ranked, relevant, k)
            runs[f"{q['id']}::{r.name}"] = ranked[:k]
        fused = rrf([by_name[n] for n in fuse_names])
        aggs[fuse_label].add(fused, relevant, k)
        runs[f"{q['id']}::rrf"] = fused[:k]
        if have_ppr:
            fused2 = rrf([by_name["bm25"], by_name["ppr"]])
            aggs["rrf(bm25+ppr)"].add(fused2, relevant, k)
            runs[f"{q['id']}::rrf_bm25_ppr"] = fused2[:k]

    print(f"Corpus: {len(docs)} pages   Queries: {len(queries)}   k={k}\n")
    print("Aggregate metrics (higher is better):")
    for name, a in aggs.items():
        print("  " + a.row(name, k))

    # Per-class breakdown — compare lexical vs graph vs fusion, so any Tier 2 lift is visible.
    classes = sorted({q.get("class", "") for q in queries if q.get("class")})
    if classes:
        systems = [("bm25", BM25(docs))]
        if have_ppr:
            systems.append(("ppr", next(r for r in retrievers if r.name == "ppr")))
        print("\nPer-class Recall@%d (relevant-set coverage):" % k)
        header = "  " + "class".ljust(14) + "".join(s[0].ljust(10) for s in systems)
        if have_ppr:
            header += "rrf(bm25+ppr)"
        print(header)
        for cls in classes:
            cq = [q for q in queries if q.get("class") == cls]
            cells = []
            for _, sysr in systems:
                rec = sum(recall_at_k(sysr.rank(q["query"]), set(q["relevant"]), k) for q in cq) / len(cq)
                cells.append(f"{rec:.3f}".ljust(10))
            line = "  " + cls.ljust(14) + "".join(cells)
            if have_ppr:
                bm, pr = next(s[1] for s in systems if s[0] == "bm25"), next(s[1] for s in systems if s[0] == "ppr")
                rec = sum(recall_at_k(rrf([bm.rank(q["query"]), pr.rank(q["query"])]), set(q["relevant"]), k) for q in cq) / len(cq)
                line += f"{rec:.3f}"
            print(line + f"   (n={len(cq)})")

    if write_runs:
        write_runs.parent.mkdir(parents=True, exist_ok=True)
        with write_runs.open("w") as fh:
            for key, ranked in runs.items():
                qid, _, sysname = key.partition("::")
                for rank, slug in enumerate(ranked, start=1):
                    fh.write(f"{qid} Q0 {slug} {rank} {1.0/rank:.6f} {sysname}\n")
        print(f"\nTREC run file written: {write_runs}")
    return 0


def run_adhoc(docs: list[Doc], query: str, k: int = 10) -> int:
    print(f"Corpus: {len(docs)} pages   Query: {query!r}\n")
    for r in build_retrievers(docs):
        t0 = time.perf_counter()
        ranked = r.rank(query)
        dt = (time.perf_counter() - t0) * 1000
        print(f"[{r.name}]  ({dt:.1f} ms)")
        for slug in ranked[:k]:
            print(f"    {slug}")
        if not ranked:
            print("    (no matches)")
        print()
    return 0


# --------------------------------------------------------------------------------------
# Read-cost driver — reads-per-query, monolithic vs Tier 0 sharded (CORE, stdlib-only)
# --------------------------------------------------------------------------------------


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _aggregate_read_cost(items: list[dict], model: ManifestModel, budget: int, baseline: str) -> dict:
    """Mean read costs + recall over a set of (gold_docs, class, recall) query items."""
    mono_man, mono_tot, shard_man, shard_tot, recalls = [], [], [], [], []
    for it in items:
        mono, sharded = query_read_cost(it["gold_docs"], it["class"], model, budget, baseline)
        mono_man.append(mono.manifest_reads)
        mono_tot.append(mono.total)
        shard_man.append(sharded.manifest_reads)
        shard_tot.append(sharded.total)
        recalls.append(it["recall"])
    mm, mt = _mean(mono_man), _mean(mono_tot)
    sm, st = _mean(shard_man), _mean(shard_tot)
    rec = _mean(recalls)
    return {
        "n": len(items),
        "mono_manifest": mm, "mono_total": mt,
        "sharded_manifest": sm, "sharded_total": st,
        "recall": rec,
        "manifest_reduction": (mm - sm) / mm if mm else 0.0,
        "total_reduction": (mt - st) / mt if mt else 0.0,
        # read-adjusted recall = relevance per read (higher is better)
        "rar_mono": rec / mt if mt else 0.0,
        "rar_sharded": rec / st if st else 0.0,
    }


def run_read_cost(
    docs: list[Doc],
    vault: Path,
    gold: dict,
    budget: int = DEFAULT_READ_BUDGET,
    baseline: str = "flat",
    csv_path: Path | None = None,
    sweep: bool = True,
) -> int:
    model = ManifestModel.from_vault(vault)
    if model is None:
        raise SystemExit(
            "--read-cost needs a Tier 0 sharded manifest (wiki/_index.md + wiki/_index/). "
            "Run tools/kb-indexer on the vault first, or point --vault at a sharded vault."
        )
    k = int(gold.get("k", 10))
    queries = gold["queries"]
    by_slug = {d.slug: d for d in docs}
    bm25 = BM25(docs)

    missing = sorted({r for q in queries for r in q["relevant"]} - set(by_slug))
    if missing:
        shown = ", ".join(missing[:8]) + (" …" if len(missing) > 8 else "")
        print(f"⚠  {len(missing)} gold relevance target(s) not in corpus: {shown}\n")

    # ---- manifest model summary (so the numbers are auditable from the file sizes) ----
    print(f"Corpus: {len(docs)} pages   Queries: {len(queries)}   k={k}")
    print(f"Read-budget model — budget={budget} B/read   monolithic baseline={baseline}\n")
    print(f"  router  wiki/_index.md{'':<16}{model.router_bytes:>8} B -> {reads_for(model.router_bytes, budget):>2} read(s)")
    for s in REGISTRY_SHARDS + [GRAPH_SHARD]:
        b = model.shard_bytes.get(s, 0)
        print(f"  shard   wiki/_index/{s:<17}{b:>8} B -> {reads_for(b, budget):>2} read(s)")
    reg, flat = model.registry_bytes(), model.flat_bytes()
    print(f"  monolithic registry (6 type shards){'':<2}{reg:>8} B -> {reads_for(reg, budget):>2} reads")
    print(f"  monolithic flat (registry + graph){'':<3}{flat:>8} B -> {reads_for(flat, budget):>2} reads\n")

    # ---- per-query accounting ----
    items: list[dict] = []
    csv_rows: list[dict] = []
    for q in queries:
        gold_docs = [by_slug[s] for s in q["relevant"] if s in by_slug]
        if not gold_docs:
            continue
        qclass = q.get("class", "")
        recall = recall_at_k(bm25.rank(q["query"]), set(q["relevant"]), k)
        mono, sharded = query_read_cost(gold_docs, qclass, model, budget, baseline)
        items.append({"id": q["id"], "class": qclass, "gold_docs": gold_docs, "recall": recall})
        csv_rows.append({
            "qid": q["id"], "class": qclass, "n_gold": len(gold_docs),
            "mono_manifest_reads": mono.manifest_reads, "mono_total_reads": mono.total,
            "sharded_manifest_reads": sharded.manifest_reads, "sharded_total_reads": sharded.total,
            "recall_at_k": f"{recall:.4f}",
        })

    agg = _aggregate_read_cost(items, model, budget, baseline)
    print("Reads per query (lower is better) — monolithic vs Tier 0 sharded:")
    print(f"  {'regime':<22}{'mean manifest':>14}{'mean total':>12}{'R@'+str(k):>9}{'rel/read':>10}")
    print(f"  {'monolithic ('+baseline+')':<22}{agg['mono_manifest']:>14.2f}{agg['mono_total']:>12.2f}"
          f"{agg['recall']:>9.3f}{agg['rar_mono']:>10.3f}")
    print(f"  {'sharded (Tier 0)':<22}{agg['sharded_manifest']:>14.2f}{agg['sharded_total']:>12.2f}"
          f"{agg['recall']:>9.3f}{agg['rar_sharded']:>10.3f}")
    print(f"\n  manifest-read reduction: {agg['manifest_reduction']*100:.1f}%   "
          f"end-to-end (incl. answer page) reduction: {agg['total_reduction']*100:.1f}%")
    print(f"  BM25 Recall@{k} is identical across regimes (same ranker): {agg['recall']:.3f} — "
          f"sharding cuts reads without touching recall.\n")

    # ---- per-class breakdown ----
    classes = sorted({it["class"] for it in items if it["class"]})
    if classes:
        print(f"Per-class (mean manifest reads | mean total reads | R@{k} | reduction%):")
        print(f"  {'class':<14}{'mono.man':>9}{'shard.man':>10}{'mono.tot':>9}{'shard.tot':>10}{'R@'+str(k):>8}{'red%':>8}")
        for cls in classes:
            sub = [it for it in items if it["class"] == cls]
            a = _aggregate_read_cost(sub, model, budget, baseline)
            print(f"  {cls:<14}{a['mono_manifest']:>9.1f}{a['sharded_manifest']:>10.1f}"
                  f"{a['mono_total']:>9.1f}{a['sharded_total']:>10.1f}{a['recall']:>8.3f}"
                  f"{a['manifest_reduction']*100:>7.0f}% (n={a['n']})")
        print()

    # ---- read budget sweep (the read–recall tradeoff frontier) ----
    if sweep:
        budgets = sorted({4096, 8192, 16384, budget, 32768, 65536})
        print("Read-budget sweep (read–recall tradeoff; recall is budget-invariant):")
        print(f"  {'budget(B)':>10}{'mono.man':>10}{'shard.man':>11}{'mono.tot':>10}{'shard.tot':>11}"
              f"{'red%':>7}{'R@'+str(k):>8}{'rel/read':>10}")
        for b in budgets:
            a = _aggregate_read_cost(items, model, b, baseline)
            tag = "  <- default" if b == budget else ""
            print(f"  {b:>10}{a['mono_manifest']:>10.2f}{a['sharded_manifest']:>11.2f}"
                  f"{a['mono_total']:>10.2f}{a['sharded_total']:>11.2f}{a['manifest_reduction']*100:>6.0f}%"
                  f"{a['recall']:>8.3f}{a['rar_sharded']:>10.3f}{tag}")
        print()

    # ---- optional CSV (per-query at the default budget + the sweep) ----
    if csv_path:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        import csv as _csv
        with csv_path.open("w", newline="") as fh:
            w = _csv.writer(fh, lineterminator="\n")
            w.writerow(["section", "qid", "class", "n_gold", "budget",
                        "mono_manifest_reads", "mono_total_reads",
                        "sharded_manifest_reads", "sharded_total_reads", "recall_at_k"])
            for r in csv_rows:
                w.writerow(["per_query", r["qid"], r["class"], r["n_gold"], budget,
                            r["mono_manifest_reads"], r["mono_total_reads"],
                            r["sharded_manifest_reads"], r["sharded_total_reads"], r["recall_at_k"]])
            for b in sorted({4096, 8192, 16384, budget, 32768, 65536}):
                a = _aggregate_read_cost(items, model, b, baseline)
                w.writerow(["sweep", "ALL", "all", a["n"], b,
                            f"{a['mono_manifest']:.4f}", f"{a['mono_total']:.4f}",
                            f"{a['sharded_manifest']:.4f}", f"{a['sharded_total']:.4f}",
                            f"{a['recall']:.4f}"])
        print(f"Read-cost CSV written: {csv_path}")
    return 0


# --------------------------------------------------------------------------------------
# Compare driver — the dense/HyDE bake-off (optional, benchmark-only)
#
# Answers the load-bearing research question: does putting the semantic tier in the AGENT'S
# query reformulation (reformulated-BM25) match or beat putting it in an embedding INDEX
# (dense / HyDE)?  All four lanes start from the SAME raw user paraphrase and differ only in
# how they bridge it to the corpus:
#   verbatim-BM25      raw paraphrase -> BM25                      (the strawman floor)
#   reformulated-BM25  raw paraphrase -> LLM rewrite -> BM25       (embedding-free, 1 LLM call)
#   dense              raw paraphrase -> bge-small -> cosine       (real semantic retriever)
#   HyDE               raw paraphrase -> LLM hypo-doc -> bge cosine (sibling, 1 LLM call)
# Scored by the UNCHANGED metric functions against the UNCHANGED gold `relevant` labels.
# --------------------------------------------------------------------------------------


def _metrics(rankings_by_qid: dict[str, list[str]], queries: list[dict], k: int) -> Aggregate:
    agg = Aggregate()
    for q in queries:
        agg.add(rankings_by_qid[q["id"]], set(q["relevant"]), k)
    return agg


def _reform_map(path: Path) -> dict[str, str]:
    data = json.loads(path.read_text())
    return {q["id"]: q["query"] for q in data["queries"]}


def run_compare(
    docs: list[Doc],
    here: Path,
    gold_path: Path,
    embed_model: str = "BAAI/bge-small-en-v1.5",
) -> int:
    gold = json.loads(gold_path.read_text())
    k = int(gold.get("k", 10))
    queries = gold["queries"]
    base_q = {q["id"]: q["query"] for q in queries}
    slugset = {d.slug for d in docs}
    missing = sorted({r for q in queries for r in q["relevant"]} - slugset)
    if missing:
        shown = ", ".join(missing[:8]) + (" …" if len(missing) > 8 else "")
        print(f"⚠  {len(missing)} gold relevance target(s) not in corpus: {shown}\n")

    gdir = here / "gold"
    reform_full = _reform_map(gdir / "queries.reformulated.json")
    hyde_blob = json.loads((gdir / "hyde_docs.json").read_text())
    hyde_by_id = hyde_blob["docs"] if "docs" in hyde_blob else hyde_blob

    print(f"Corpus: {len(docs)} pages   Queries: {len(queries)}   k={k}")
    print(f"Dense/HyDE model: {embed_model}\n")
    print("Building lexical + dense indexes (one snapshot, shared page embeddings)…")
    bm25 = BM25(docs)
    cache_dir = here / ".cache"
    t_build = time.perf_counter()
    dense = DenseRetriever(docs, model_name=embed_model, cache_dir=cache_dir)
    build_ms = (time.perf_counter() - t_build) * 1000
    hyde = HydeRetriever(dense, hyde_by_id)
    print(
        f"  dense index ready in {build_ms:.0f} ms  "
        f"(dim={dense.emb.shape[1]}, revision={dense.revision})\n"
    )

    # --- compute one ranking per (system, query); time each call ---
    lat: dict[str, list[float]] = {n: [] for n in ("verbatim-bm25", "reformulated-bm25", "dense", "hyde")}
    ranks: dict[str, dict[str, list[str]]] = {n: {} for n in lat}
    for q in queries:
        qid = q["id"]
        for name, fn in (
            ("verbatim-bm25", lambda: bm25.rank(base_q[qid])),
            ("reformulated-bm25", lambda: bm25.rank(reform_full.get(qid, base_q[qid]))),
            ("dense", lambda: dense.rank(base_q[qid])),
            ("hyde", lambda: hyde.rank_for(qid, base_q[qid])),
        ):
            t0 = time.perf_counter()
            ranks[name][qid] = fn()
            lat[name].append((time.perf_counter() - t0) * 1000)

    systems = ["verbatim-bm25", "reformulated-bm25", "dense", "hyde"]
    sem_q = [q for q in queries if q.get("class") == "semantic"]

    def _table(title: str, qset: list[dict]) -> None:
        print(title)
        print(f"  {'system':<18}{'R@'+str(k):>8}{'MRR':>8}{'nDCG@'+str(k):>9}{'exact@1':>9}{'p50ms':>9}")
        for name in systems:
            a = _metrics(ranks[name], qset, k)
            ps = sorted(lat[name])
            p50 = ps[len(ps) // 2] if ps else 0.0
            print(
                f"  {name:<18}{a.recall/a.n:>8.3f}{a.mrr/a.n:>8.3f}{a.ndcg/a.n:>9.3f}"
                f"{a.exact/a.n:>9.3f}{p50:>9.1f}"
            )
        print()

    _table(f"=== ALL {len(queries)} QUERIES ===", queries)
    _table(f"=== SEMANTIC ONLY ({len(sem_q)}) — the contested class ===", sem_q)

    # per-class Recall@k
    classes = sorted({q.get("class", "") for q in queries if q.get("class")})
    print(f"=== Per-class Recall@{k} ===")
    print(f"  {'class':<14}" + "".join(f"{n:>19}" for n in systems))
    for cls in classes:
        cq = [q for q in queries if q.get("class") == cls]
        cells = []
        for name in systems:
            rec = sum(recall_at_k(ranks[name][q["id"]], set(q["relevant"]), k) for q in cq) / len(cq)
            cells.append(f"{rec:>19.3f}")
        print(f"  {cls:<14}" + "".join(cells) + f"   (n={len(cq)})")
    print()

    # --- reformulation bracket: full-vocab vs shard-scoped vs weaker-model (semantic R@10) ---
    print("=== Reformulation bracket — semantic Recall@%d (BM25, unchanged harness) ===" % k)
    variants = [("full-vocab (titles+aliases, strong model)", "queries.reformulated.json")]
    for label, fn in (
        ("shard-scoped (titles-only ~12KB, strong model)", "queries.reformulated.shard.json"),
        ("weaker-model (titles+aliases, claude-haiku-4.5)", "queries.reformulated.weak.json"),
    ):
        if (gdir / fn).is_file():
            variants.append((label, fn))
    sem_ids = [q["id"] for q in sem_q]
    rel_by_id = {q["id"]: set(q["relevant"]) for q in queries}
    for label, fn in variants:
        rm = _reform_map(gdir / fn)
        rec = sum(recall_at_k(bm25.rank(rm[i]), rel_by_id[i], k) for i in sem_ids) / len(sem_ids)
        print(f"  {label:<48} sem R@{k} = {rec:.3f}")
    # context: verbatim and the embedding lanes on the same 21
    v_rec = sum(recall_at_k(ranks["verbatim-bm25"][i], rel_by_id[i], k) for i in sem_ids) / len(sem_ids)
    d_rec = sum(recall_at_k(ranks["dense"][i], rel_by_id[i], k) for i in sem_ids) / len(sem_ids)
    h_rec = sum(recall_at_k(ranks["hyde"][i], rel_by_id[i], k) for i in sem_ids) / len(sem_ids)
    print(f"  {'verbatim-BM25 (no reformulation)':<48} sem R@{k} = {v_rec:.3f}")
    print(f"  {'dense (bge-small, raw paraphrase)':<48} sem R@{k} = {d_rec:.3f}")
    print(f"  {'HyDE (bge-small, hypothetical doc)':<48} sem R@{k} = {h_rec:.3f}")
    print()
    print(f"(dense index build: {build_ms:.0f} ms one-time; cached under {cache_dir}/)")
    return 0


# --------------------------------------------------------------------------------------
# Vault detection + CLI
# --------------------------------------------------------------------------------------


def find_vault(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get("SCRIPTORIUM_VAULT_PATH")
    if env and (Path(env) / "AGENTS.md").is_file():
        return Path(env).expanduser().resolve()
    cur = Path.cwd()
    for _ in range(6):
        if (cur / "AGENTS.md").is_file():
            return cur
        cur = cur.parent
    raise SystemExit("No vault found: pass --vault PATH or set SCRIPTORIUM_VAULT_PATH.")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="kb-bench — markdown vault retrieval bake-off")
    ap.add_argument("--vault", help="vault root (contains wiki/). Defaults to env/walk-up.")
    ap.add_argument("--gold", help="gold-query JSON file (default: gold/queries.json)")
    ap.add_argument("--query", help="ad-hoc query; print top results per retriever, no eval")
    ap.add_argument("--self-test", action="store_true", help="run on the bundled example/ corpus")
    ap.add_argument("--runs", help="optional path to write a TREC run file")
    ap.add_argument(
        "--compare",
        action="store_true",
        help="dense/HyDE bake-off: verbatim-BM25 | reformulated-BM25 | dense | HyDE "
        "(needs the benchmark-only venv; see README)",
    )
    ap.add_argument(
        "--embed-model",
        default="BAAI/bge-small-en-v1.5",
        help="sentence-transformers model for the dense/HyDE lanes (default: bge-small-en-v1.5)",
    )
    ap.add_argument(
        "--read-cost",
        action="store_true",
        help="reads-per-query metric: monolithic vs Tier 0 sharded manifest (stdlib-only core)",
    )
    ap.add_argument(
        "--read-budget",
        type=int,
        default=DEFAULT_READ_BUDGET,
        help=f"bytes consumed per truncated agent read (default {DEFAULT_READ_BUDGET} = 20 KB Copilot cap)",
    )
    ap.add_argument(
        "--read-baseline",
        choices=["flat", "registry"],
        default="flat",
        help="monolithic baseline: 'flat' = 6 type shards + graph (historical pre-sharding "
        "manifest); 'registry' = 6 type shards only (conservative). Default: flat.",
    )
    ap.add_argument("--read-csv", help="optional path to write per-query + sweep read-cost CSV")
    args = ap.parse_args(argv)

    here = Path(__file__).resolve().parent

    if args.self_test:
        docs = load_corpus(here / "example")
        gold = json.loads((here / "example" / "gold.json").read_text())
        rc = run_eval(docs, gold)
        ok = len(docs) > 0 and rc == 0
        print("\nself-test:", "PASS" if ok else "FAIL")
        return 0 if ok else 1

    vault = find_vault(args.vault)
    docs = load_corpus(vault)
    if not docs:
        raise SystemExit(f"No wiki pages found under {vault}/wiki/")

    if args.query:
        return run_adhoc(docs, args.query)

    gold_path = Path(args.gold) if args.gold else here / "gold" / "queries.json"
    if not gold_path.is_file():
        raise SystemExit(
            f"Gold set not found: {gold_path}\n"
            "Seed it from gold/queries.example.json with slugs from YOUR vault, "
            "or run --query for ad-hoc retrieval, or --self-test."
        )

    if args.compare:
        return run_compare(docs, here, gold_path, embed_model=args.embed_model)

    gold = json.loads(gold_path.read_text())
    if args.read_cost:
        return run_read_cost(
            docs, vault, gold,
            budget=args.read_budget,
            baseline=args.read_baseline,
            csv_path=Path(args.read_csv) if args.read_csv else None,
        )
    return run_eval(docs, gold, write_runs=Path(args.runs) if args.runs else None)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

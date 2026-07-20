---
title: "SQLite FTS5"
aliases: ["fts5", "full-text search"]
type: tool
---

SQLite FTS5 is a full-text search extension that builds an inverted index over text columns.
It provides a built-in bm25 ranking function with configurable column weights, several
tokenizers (unicode61, porter, trigram), and external-content tables that avoid duplicating
the source body. It produces a single-file database, making it easy to rebuild per machine.

---
title: "Vault Search Project"
aliases: ["retrieval upgrade"]
type: project
---

This project adds a local retrieval layer to the the vault vault so agents fetch only the
relevant pages instead of loading the whole manifest. The plan starts with a lexical BM25
lane backed by SQLite FTS5, then evaluates a graph lane (personalized PageRank over the
wikilink graph) using the kb-bench harness before committing to any heavier approach.

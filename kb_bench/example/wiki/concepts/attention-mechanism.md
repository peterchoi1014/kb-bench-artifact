---
title: "Attention Mechanism"
aliases: ["self-attention", "scaled dot-product attention"]
type: concept
---

The attention mechanism lets a model weigh different input tokens when producing each
output token. Scaled dot-product attention computes query, key, and value projections and
softmaxes the query-key similarities. Multi-head attention runs several attention operations
in parallel. Attention is the core building block of the transformer architecture.

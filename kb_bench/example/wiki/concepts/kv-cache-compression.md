---
title: "KV-Cache Compression"
aliases: ["key-value cache", "kv cache"]
type: concept
---

KV-cache compression reduces the memory used by the key-value cache during autoregressive
inference. Techniques include StreamingLLM, SnapKV, and expected-attention pruning, which
drop or quantize cache entries to fit longer contexts in the same GPU memory. The trade-off
is recall: aggressive eviction can lose information needed for needle-in-haystack retrieval.

# RESULTS — blind-win: index-free design rules vs the oracle configuration

**Module:** `kb_bench/blind_win.py` (stdlib, deterministic, `--self-test`, REPORT-DIGEST).
**Composes:** `regime_predictor_widened.py` (whether to shard) + `whichkey_predictor_widened.py` (which key).

## Claim
From only cheap, a-priori, **index-free** features per corpus (flat-manifest reads, shard count, and a one-pass routing predictor) — no agent run, no embeddings, no trained index — the two design rules pick the shard configuration an **oracle** would, capturing most of the achievable value. Rules are parameter-free, so this is leave-one-corpus-out.

## Step 1 — whether to shard
Over 13 corpora, following the rule yields mean agent success **0.511** vs always-monolithic 0.324 (oracle 0.514); it matches the oracle on **12/13** corpora and captures **99%** of the achievable success gain over always-monolithic — with zero index built.

## Step 2 — which key
Over 9 corpora, following the rule yields mean routing tax **7.70 pts** vs worst-key 31.56 (oracle 7.70); it matches the oracle key on **9/9** corpora and captures **100%** of the achievable tax reduction over the worst key.

## Joint (full config decided blind): django, flink-java, githubdocs, goeth-go, juju-go, k8s, react, thredds-java

## Integrity
Stdlib, deterministic, composes frozen validated modules; parameter-free rules (pooled == LOCO). `--self-test` PASS. STOP for operator review. No verdict drawn.

REPORT-DIGEST sha256=f76f4877894549e739669633d9098b4ed98dee3df142c573e79cb9f410aa5381

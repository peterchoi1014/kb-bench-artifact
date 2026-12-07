# Archived single-target sensitivity trace receipts

Prepared 2026-12-04. Repository inspected read-only: `~/repos/read-budget-retrieval`. All delivered files are under `<scratch>/sensitivity-receipts`.

Receipt validation: PASS - 5 CLI checks, 40 complete groups, 1,080 episodes, zero paired flips.

## Scope and acceptance

The inventory contains 50 `results/*-traces.jsonl` archives. Query-ID prefixes identify 35 candidates for React, Django, Kubernetes, and GitHub Docs; the remaining 15 archives target other corpora. Corpus classification and observed counts are diagnostic. Only a run-time RESULTS record, log, or summary can supply the expected receipt roster and source checkout identity. Receipt groups were enumerated from the cited records, and the CLI checked JSONL completeness against that independent roster. No receipt roster was derived from observed trace rows.

Five validated receipts cover 40 declared groups and 1,080 episodes: React 2, Django 1, Kubernetes 2, GitHub Docs 0, HugoDocs 0. Thirty candidate archives are skipped. The primary React gpt-4.1 archive is `agent-trace-llm-v3-traces.jsonl`. No HugoDocs single-target agent episode archive is present under results, including the direct filesystem inventory of ignored files. `RESULTS-fourth-corpus.md:3-14,20-24,48-59` records the pinned deterministic mixed-query read-budget experiment; it does not supply an LLM episode archive or agent group roster. Its pin is not reused as an agent-run attestation.

Several optional-model logs record a 12-character checkout abbreviation. Those prefixes were retained as evidence, but no full pin was issued by expanding them from the worksheet. Local `git rev-parse --verify <prefix>^{commit}` in the logged React, Django, and Kubernetes source-clone paths each exited 128 because those clones are absent. These optional archives are conservatively skipped until their recorded abbreviations can be resolved independently to full identities.

The receipt source identity remains operator-attested; this audit cannot independently reconstruct a historical checkout. Candidate indexes are omitted because no complete original index identity was established for every applicable run mode. Candidate coverage remains unknown. No source, trace, label, code, or paper file in the repository was edited. No model or network call was made.

## Accepted receipt roster

Every receipt group uses `manifest_style=descriptive`, `policy=llm` in the trace, and an absent `run_index` for the official single run. The products below enumerate all expected groups; each JSON receipt spells them out individually.

| Corpus | Receipt | Model / model revision | Expected modes | Budgets | Queries/group | Groups | Expected/observed rows |
|---|---|---|---|---|---:|---:|---:|
| react | `agent-trace-llm-v2-receipt.json` | `meta-llama/Llama-3.1-8B-Instruct` / `0e9e39f249a16976918f6564b8830bc894c89659` | `monolithic`, `sharded:directory`, `sharded:semantic` | 5, 10, 20, 40 | 28 | 12 | 336/336 |
| react | `agent-trace-llm-v3-receipt.json` | `gpt-4.1_2025-04-14` / `gpt-4.1-2025-04-14` | `monolithic`, `sharded:directory`, `sharded:semantic` | 5, 10, 20, 40 | 28 | 12 | 336/336 |
| django | `agent-trace-llm-v4-django-receipt.json` | `gpt-4.1_2025-04-14` / `gpt-4.1-2025-04-14` | `monolithic`, `sharded:directory`, `sharded:semantic` | 5, 10, 20, 40 | 24 | 12 | 288/288 |
| kubernetes | `agent-trace-kubernetes-gpt-4.1_2025-04-14-receipt.json` | `gpt-4.1_2025-04-14` / `gpt-4.1-2025-04-14` | `monolithic`, `sharded:directory` | 10 | 30 | 2 | 60/60 |
| kubernetes | `agent-trace-kubernetes-gpt-4o_2024-11-20-receipt.json` | `gpt-4o_2024-11-20` / `gpt-4o-2024-11-20` | `monolithic`, `sharded:directory` | 10 | 30 | 2 | 60/60 |

## Frozen-author tool check inputs

These CSVs contain the frozen author single-target paths and exact query texts. They are labeled fixture solely for tool verification; they provide no independent-label evidence. Five worksheets are retained, including the two corpora without accepted traces.

| Corpus | Source gold | Gold SHA-256 | Worksheet full source pin | Query count | Check CSV |
|---|---|---|---|---:|---|
| react | `kb_bench/gold/codebase_queries.json` | `36b79b2ca5b9cf8ac2131b32e2ccd0d6b8698353337e7c1e50aefeef593159ac` | `ad78e251e2f64638a326c038fe130b5ed00a2726` | 28 | `tool-checks/react-frozen-author-gold.csv` |
| django | `kb_bench/gold/codebase_queries_django.json` | `2a356ee1a99c3bfb3c2b9c18b356a86ecc0619d3ac1b2e3a1e1d99818996c2d8` | `879e5d587b84e6fc961829611999431778eb9f6a` | 24 | `tool-checks/django-frozen-author-gold.csv` |
| kubernetes | `kb_bench/gold/codebase_queries_kubernetes.json` | `75002bcf41833aa5d0b3d76cfef8897bc759877f4f2ddc3b99d1c6f4489a3ad1` | `3f7a50f38688eb332e2a1b013678c6435d539ae6` | 30 | `tool-checks/kubernetes-frozen-author-gold.csv` |
| githubdocs | `kb_bench/gold/codebase_queries_githubdocs.json` | `57fd6da70c58393d9b94dd873da41e5e9bf748586e00bc7dd22fde01fc92f9b2` | `6bbac12f692331057f64881bba6232c15e1e1fe8` | 24 | `tool-checks/githubdocs-frozen-author-gold.csv` |
| hugodocs | `kb_bench/gold/codebase_queries_hugodocs.json` | `055aa91d21ea03ffce5c4ddabf89edc80cd46a11684fb54de2b49d9d12948fab` | `edc02f64025ced707dd49b9d33567bb8acb1045b` | 24 | `tool-checks/hugodocs-frozen-author-gold.csv` |

## Tool checks

All five required CLI checks exited 0. Every declared group has the complete worksheet QID roster. Across 40 groups and 1,080 episodes, wrong-to-correct flips = 0 and correct-to-wrong flips = 0; original and alternate success counts agree in every group. All five CSVs also passed the tool label parser and exactly equal their frozen author gold (130 query rows total).

| Corpus | Checked trace | Exit | Groups | Episodes | Wrong to correct | Correct to wrong | Output |
|---|---|---:|---:|---:|---:|---:|---|
| react | `agent-trace-llm-v2-traces.jsonl` | 0 | 12 | 336 | 0 | 0 | `tool-checks/agent-trace-llm-v2-tool-check.json` |
| react | `agent-trace-llm-v3-traces.jsonl` | 0 | 12 | 336 | 0 | 0 | `tool-checks/agent-trace-llm-v3-tool-check.json` |
| django | `agent-trace-llm-v4-django-traces.jsonl` | 0 | 12 | 288 | 0 | 0 | `tool-checks/agent-trace-llm-v4-django-tool-check.json` |
| kubernetes | `agent-trace-kubernetes-gpt-4.1_2025-04-14-traces.jsonl` | 0 | 2 | 60 | 0 | 0 | `tool-checks/agent-trace-kubernetes-gpt-4.1_2025-04-14-tool-check.json` |
| kubernetes | `agent-trace-kubernetes-gpt-4o_2024-11-20-traces.jsonl` | 0 | 2 | 60 | 0 | 0 | `tool-checks/agent-trace-kubernetes-gpt-4o_2024-11-20-tool-check.json` |

Reports are retained in `tool-checks/*-tool-check.json`, stderr in `*-tool-check.stderr.txt` (empty for all five checks), and command arguments, process exit codes, group counts, paired flip totals, and worksheet hashes in `tool-checks/CHECK-RESULTS.json`. The complete command for every receipt follows:

```bash
cd ~/repos/read-budget-retrieval
'python3' '-B' '-m' 'kb_bench.human_eval.sensitivity' '--corpus' 'react' '--labeled' '<scratch>/sensitivity-receipts/tool-checks/react-frozen-author-gold.csv' '--labels-kind' 'fixture' '--labels-commit' 'ad78e251e2f64638a326c038fe130b5ed00a2726' '--trace' 'results/agent-trace-llm-v2-traces.jsonl' '--trace-receipt' '<scratch>/sensitivity-receipts/agent-trace-llm-v2-receipt.json'
'python3' '-B' '-m' 'kb_bench.human_eval.sensitivity' '--corpus' 'react' '--labeled' '<scratch>/sensitivity-receipts/tool-checks/react-frozen-author-gold.csv' '--labels-kind' 'fixture' '--labels-commit' 'ad78e251e2f64638a326c038fe130b5ed00a2726' '--trace' 'results/agent-trace-llm-v3-traces.jsonl' '--trace-receipt' '<scratch>/sensitivity-receipts/agent-trace-llm-v3-receipt.json'
'python3' '-B' '-m' 'kb_bench.human_eval.sensitivity' '--corpus' 'django' '--labeled' '<scratch>/sensitivity-receipts/tool-checks/django-frozen-author-gold.csv' '--labels-kind' 'fixture' '--labels-commit' '879e5d587b84e6fc961829611999431778eb9f6a' '--trace' 'results/agent-trace-llm-v4-django-traces.jsonl' '--trace-receipt' '<scratch>/sensitivity-receipts/agent-trace-llm-v4-django-receipt.json'
'python3' '-B' '-m' 'kb_bench.human_eval.sensitivity' '--corpus' 'kubernetes' '--labeled' '<scratch>/sensitivity-receipts/tool-checks/kubernetes-frozen-author-gold.csv' '--labels-kind' 'fixture' '--labels-commit' '3f7a50f38688eb332e2a1b013678c6435d539ae6' '--trace' 'results/agent-trace-kubernetes-gpt-4.1_2025-04-14-traces.jsonl' '--trace-receipt' '<scratch>/sensitivity-receipts/agent-trace-kubernetes-gpt-4.1_2025-04-14-receipt.json'
'python3' '-B' '-m' 'kb_bench.human_eval.sensitivity' '--corpus' 'kubernetes' '--labeled' '<scratch>/sensitivity-receipts/tool-checks/kubernetes-frozen-author-gold.csv' '--labels-kind' 'fixture' '--labels-commit' '3f7a50f38688eb332e2a1b013678c6435d539ae6' '--trace' 'results/agent-trace-kubernetes-gpt-4o_2024-11-20-traces.jsonl' '--trace-receipt' '<scratch>/sensitivity-receipts/agent-trace-kubernetes-gpt-4o_2024-11-20-receipt.json'
```

## Complete candidate ledger

Paths in citations are relative to the repository root. Line numbers are one-based. Every observed roster below is a Cartesian product of the listed field values; ABSENT means the JSONL omits the field. Observed rosters and counts document the archive and never establish acceptance. Only the expected rosters in the cited run records establish accepted receipt groups. A recorded one-query pilot can be complete for its pilot run while still being incomplete for a frozen full-corpus worksheet.

### react

#### SKIPPED - `agent-trace-capability-curve-Qwen_Qwen3.5-122B-A10B-react-traces.jsonl`

- Decision: The run-time checkout is recorded only as ad78e251e2f6. No run-specific record establishes its full 40-character identity. Local expansion could not be verified because the recorded source clone is absent (git rev-parse exited 128). Prefix agreement with a worksheet pin alone was not promoted to full checkout attestation.
- Source/run evidence: `results/agent-trace-capability-curve-Qwen_Qwen3.5-122B-A10B-react.log:1`; `results/agent-trace-capability-curve-Qwen_Qwen3.5-122B-A10B-react.log:2`; `results/RESULTS-agent-trace-capability-curve.md:7-16`.
- Run-record expectation: The log declares 28 queries x {monolithic, sharded:directory} x R=10 x 1 run.
- Observed: 56 JSONL rows; 28 unique QIDs; 2 groups; rows per observed group: 28.
- Observed roster (diagnostic): `model=["Qwen/Qwen3.5-122B-A10B"]; revision=["Qwen/Qwen3.5-122B-A10B"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory"]; budget=[10]; run_index=[1]; policy=["llm"]`.
- Exact trace SHA-256: `e2103a397df40a04821d92caee249c1b247498af1e3db1f2147b99196038be55`.

#### SKIPPED - `agent-trace-capability-curve-Qwen_Qwen3.5-27B-react-traces.jsonl`

- Decision: The run-time checkout is recorded only as ad78e251e2f6. No run-specific record establishes its full 40-character identity. Local expansion could not be verified because the recorded source clone is absent (git rev-parse exited 128). Prefix agreement with a worksheet pin alone was not promoted to full checkout attestation.
- Source/run evidence: `results/agent-trace-capability-curve-Qwen_Qwen3.5-27B-react.log:1`; `results/agent-trace-capability-curve-Qwen_Qwen3.5-27B-react.log:2`; `results/RESULTS-agent-trace-capability-curve.md:7-16`.
- Run-record expectation: The log declares 28 queries x {monolithic, sharded:directory} x R=10 x 1 run.
- Observed: 56 JSONL rows; 28 unique QIDs; 2 groups; rows per observed group: 28.
- Observed roster (diagnostic): `model=["Qwen/Qwen3.5-27B"]; revision=["Qwen/Qwen3.5-27B"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory"]; budget=[10]; run_index=[1]; policy=["llm"]`.
- Exact trace SHA-256: `6f4c8f7bbb5d84545fff918da142cf127a1b595798ad8158283fd9d3c0c6baa3`.

#### SKIPPED - `agent-trace-capability-curve-Qwen_Qwen3.5-397B-A17B-GPTQ-Int4-react-pure64-pilot-traces.jsonl`

- Decision: The run-time checkout is recorded only as ad78e251e2f6. No run-specific record establishes its full 40-character identity. Local expansion could not be verified because the recorded source clone is absent (git rev-parse exited 128). Prefix agreement with a worksheet pin alone was not promoted to full checkout attestation. It also contains just one of the 28 required worksheet QIDs.
- Source/run evidence: `results/agent-trace-capability-curve-Qwen_Qwen3.5-397B-A17B-GPTQ-Int4-react-pure64-pilot.log:4`; `results/agent-trace-capability-curve-Qwen_Qwen3.5-397B-A17B-GPTQ-Int4-react-pure64-pilot.log:5-6`; `results/RESULTS-agent-trace-capability-curve.md:32-37`.
- Run-record expectation: The log declares only cb-01: 1 query x sharded:directory x R=10; it is a pilot subset, so it cannot cover the full 28-query worksheet.
- Observed: 1 JSONL rows; 1 unique QIDs; 1 groups; rows per observed group: 1.
- Observed roster (diagnostic): `model=["Qwen/Qwen3.5-397B-A17B-GPTQ-Int4"]; revision=["Qwen/Qwen3.5-397B-A17B-GPTQ-Int4"]; manifest_style=["descriptive"]; mode=["sharded:directory"]; budget=[10]; run_index=["ABSENT"]; policy=["llm"]`.
- Exact trace SHA-256: `b6fcd07e4b0e24baa96a9ddef39ee0474e82d858ab2bed0ef863b3452af9ee89`.

#### SKIPPED - `agent-trace-capability-curve-Qwen_Qwen3.5-397B-A17B-GPTQ-Int4-react-traces.jsonl`

- Decision: The run-time checkout is recorded only as ad78e251e2f6. No run-specific record establishes its full 40-character identity. Local expansion could not be verified because the recorded source clone is absent (git rev-parse exited 128). Prefix agreement with a worksheet pin alone was not promoted to full checkout attestation.
- Source/run evidence: `results/agent-trace-capability-curve-Qwen_Qwen3.5-397B-A17B-GPTQ-Int4-react.log:4`; `results/agent-trace-capability-curve-Qwen_Qwen3.5-397B-A17B-GPTQ-Int4-react.log:5-6`; `results/RESULTS-agent-trace-capability-curve.md:7-16`.
- Run-record expectation: The log declares 28 queries x {monolithic, sharded:directory} x R=10 x 1 run.
- Observed: 56 JSONL rows; 28 unique QIDs; 2 groups; rows per observed group: 28.
- Observed roster (diagnostic): `model=["Qwen/Qwen3.5-397B-A17B-GPTQ-Int4"]; revision=["Qwen/Qwen3.5-397B-A17B-GPTQ-Int4"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory"]; budget=[10]; run_index=["ABSENT"]; policy=["llm"]`.
- Exact trace SHA-256: `4e7dca4e038493eb62c82980509246927ec9a103d7c1a27151dd4ee0b42d7544`.

#### SKIPPED - `agent-trace-capability-curve-Qwen_Qwen3.5-9B-react-pure64-pilot-traces.jsonl`

- Decision: The run-time checkout is recorded only as ad78e251e2f6. No run-specific record establishes its full 40-character identity. Local expansion could not be verified because the recorded source clone is absent (git rev-parse exited 128). Prefix agreement with a worksheet pin alone was not promoted to full checkout attestation. It also contains just one of the 28 required worksheet QIDs.
- Source/run evidence: `results/agent-trace-capability-curve-Qwen_Qwen3.5-9B-react-pure64-pilot.log:4`; `results/agent-trace-capability-curve-Qwen_Qwen3.5-9B-react-pure64-pilot.log:5-6`; `results/RESULTS-agent-trace-capability-curve.md:32-37`.
- Run-record expectation: The log declares only cb-01: 1 query x sharded:directory x R=10; it is a pilot subset, so it cannot cover the full 28-query worksheet.
- Observed: 1 JSONL rows; 1 unique QIDs; 1 groups; rows per observed group: 1.
- Observed roster (diagnostic): `model=["Qwen/Qwen3.5-9B"]; revision=["Qwen/Qwen3.5-9B"]; manifest_style=["descriptive"]; mode=["sharded:directory"]; budget=[10]; run_index=["ABSENT"]; policy=["llm"]`.
- Exact trace SHA-256: `42c9c4a8b532c3bfe0be8c67886bd43cdaa87ac2177bcad0fcbbcb0946ec4a2f`.

#### SKIPPED - `agent-trace-capability-curve-Qwen_Qwen3.5-9B-react-traces.jsonl`

- Decision: The run-time checkout is recorded only as ad78e251e2f6. No run-specific record establishes its full 40-character identity. Local expansion could not be verified because the recorded source clone is absent (git rev-parse exited 128). Prefix agreement with a worksheet pin alone was not promoted to full checkout attestation.
- Source/run evidence: `results/agent-trace-capability-curve-Qwen_Qwen3.5-9B-react.log:1`; `results/agent-trace-capability-curve-Qwen_Qwen3.5-9B-react.log:2`; `results/RESULTS-agent-trace-capability-curve.md:7-16`.
- Run-record expectation: The log declares 28 queries x {monolithic, sharded:directory} x R=10 x 1 run.
- Observed: 56 JSONL rows; 28 unique QIDs; 2 groups; rows per observed group: 28.
- Observed roster (diagnostic): `model=["Qwen/Qwen3.5-9B"]; revision=["Qwen/Qwen3.5-9B"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory"]; budget=[10]; run_index=[1]; policy=["llm"]`.
- Exact trace SHA-256: `3421dc247979dee2fd020edab70bab1e055b03fa8ca7d27f791d980cc0533c11`.

#### SKIPPED - `agent-trace-capability-curve-gpt-5_2025-08-07-react-traces.jsonl`

- Decision: The run-time checkout is recorded only as ad78e251e2f6. No run-specific record establishes its full 40-character identity. Local expansion could not be verified because the recorded source clone is absent (git rev-parse exited 128). Prefix agreement with a worksheet pin alone was not promoted to full checkout attestation.
- Source/run evidence: `results/agent-trace-capability-curve-gpt-5_2025-08-07-react.log:1`; `results/agent-trace-capability-curve-gpt-5_2025-08-07-react.log:2`; `results/RESULTS-agent-trace-capability-curve.md:7-16`.
- Run-record expectation: The log declares 28 queries x {monolithic, sharded:directory} x R=10 x 3 repetitions.
- Observed: 168 JSONL rows; 28 unique QIDs; 6 groups; rows per observed group: 28.
- Observed roster (diagnostic): `model=["gpt-5_2025-08-07"]; revision=["gpt-5-2025-08-07"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory"]; budget=[10]; run_index=[1,2,3]; policy=["llm"]`.
- Exact trace SHA-256: `5e17f8639b41e52e66386a0fe4ba704d4e874fced88bffbd8111d17b2a0797de`.

#### SKIPPED - `agent-trace-dense-rag-react-traces.jsonl`

- Decision: The run record omits the source checkout commit. The dense-rag mode and its evidence shape are outside sensitivity_checks.Group/replay, and the trace omits manifest_style. A receipt cannot make this archive replayable by the current tool.
- Source/run evidence: `results/RESULTS-dense-rag-headtohead.md:9-16`; `results/RESULTS-dense-rag-headtohead.md:34-47`; `results/RESULTS-dense-rag-headtohead.md:95-98`.
- Run-record expectation: The record declares dense-rag x budgets {2,3,5,10}; 28 queries per group; served gpt-4.1-2025-04-14. No supported manifest-style group roster exists.
- Observed: 112 JSONL rows; 28 unique QIDs; 4 groups; rows per observed group: 28.
- Observed roster (diagnostic): `model=["gpt-4.1_2025-04-14"]; revision=["gpt-4.1-2025-04-14"]; manifest_style=["ABSENT"]; mode=["dense-rag"]; budget=[2,3,5,10]; run_index=["ABSENT"]; policy=["llm"]`.
- Exact trace SHA-256: `5e58d68926d4207ee5f91946995fbe649fde4aec5ecab391484d872339719410`.

#### SKIPPED - `agent-trace-grep-react-traces.jsonl`

- Decision: grep-react mode/policy is outside the supported monolithic/sharded llm trace contract; revision and manifest_style are absent in the archived rows. The run record also omits a checkout commit.
- Source/run evidence: `results/RESULTS-grep-react-baseline.md:8-18`; `results/RESULTS-grep-react-baseline.md:38-39`.
- Run-record expectation: One grep-react condition at R=10 with 28 queries; model deployment recorded, exact revision and manifest_style unestablished.
- Observed: 28 JSONL rows; 28 unique QIDs; 1 groups; rows per observed group: 28.
- Observed roster (diagnostic): `model=["gpt-4.1_2025-04-14"]; revision=["ABSENT"]; manifest_style=["ABSENT"]; mode=["grep-react"]; budget=[10]; run_index=["ABSENT"]; policy=["grep-react"]`.
- Exact trace SHA-256: `e74a4e44cf796a691ebb266fd3b222725fd625efbe8cecee7383904db2b0d992`.

#### SKIPPED - `agent-trace-llm-traces.jsonl`

- Decision: The v1 run has a valid full React checkout pin and mode/budget roster, but every archived row omits required manifest_style. The immutable archive cannot pass the current Group.parse contract.
- Source/run evidence: `results/RESULTS-agent-trace-llm.md:18-30`; `results/RESULTS-agent-trace-llm.md:48-51`; `results/RESULTS-agent-trace-llm.md:251`.
- Run-record expectation: Llama-3.1-8B-Instruct at model revision 0e9e39f249a16976918f6564b8830bc894c89659; 3 modes x 4 budgets {5,10,20,40}; 28 queries per cell, 336 rows. Required manifest_style is unestablished in the archived rows.
- Observed: 336 JSONL rows; 28 unique QIDs; 12 groups; rows per observed group: 28.
- Observed roster (diagnostic): `model=["meta-llama/Llama-3.1-8B-Instruct"]; revision=["0e9e39f249a16976918f6564b8830bc894c89659"]; manifest_style=["ABSENT"]; mode=["monolithic","sharded:directory","sharded:semantic"]; budget=[5,10,20,40]; run_index=["ABSENT"]; policy=["llm"]`.
- Exact trace SHA-256: `d5928aa1c62765acbc96ceac272ea3192c630369a3513b40b837fb23ebb398df`.

#### ACCEPTED - `agent-trace-llm-v2-traces.jsonl`

- Decision: The run record supplies the full source checkout pin and the complete official group roster. Tool validation is recorded below.
- Source/run evidence: `results/RESULTS-agent-trace-llm-v2.md:41-51`; `results/RESULTS-agent-trace-llm-v2.md:135-143`; `results/RESULTS-agent-trace-llm-v2.md:378`.
- Run-record expectation: 12 groups; 28 queries per group; 336 expected rows; run_index absent for the official single run.
- Observed: 336 JSONL rows; 28 unique QIDs; 12 groups; rows per observed group: 28.
- Observed roster (diagnostic): `model=["meta-llama/Llama-3.1-8B-Instruct"]; revision=["0e9e39f249a16976918f6564b8830bc894c89659"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory","sharded:semantic"]; budget=[5,10,20,40]; run_index=["ABSENT"]; policy=["llm"]`.
- Exact trace SHA-256: `e4337d89cadbad1ba36c7e6be96f2aeda9eac828c928ec5b124c952eb27113c1`.
- Receipt: `agent-trace-llm-v2-receipt.json`; source `facebook/react` at `ad78e251e2f64638a326c038fe130b5ed00a2726`.

#### ACCEPTED - `agent-trace-llm-v3-traces.jsonl`

- Decision: The run record supplies the full source checkout pin and the complete official group roster. Tool validation is recorded below.
- Source/run evidence: `results/RESULTS-agent-trace-llm-v3-trapi.md:29`; `results/RESULTS-agent-trace-llm-v3-trapi.md:45-54`; `results/RESULTS-agent-trace-llm-v3-trapi.md:63-66`; `results/RESULTS-agent-trace-llm-v3-trapi.md:196-198`; `results/RESULTS-agent-trace-llm-v3-trapi.md:319`.
- Run-record expectation: 12 groups; 28 queries per group; 336 expected rows; run_index absent for the official single run.
- Observed: 336 JSONL rows; 28 unique QIDs; 12 groups; rows per observed group: 28.
- Observed roster (diagnostic): `model=["gpt-4.1_2025-04-14"]; revision=["gpt-4.1-2025-04-14"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory","sharded:semantic"]; budget=[5,10,20,40]; run_index=["ABSENT"]; policy=["llm"]`.
- Exact trace SHA-256: `79a9b24f264eacf44be37d232109b4956a3acbcf3d86da42e31e02e12a03aeb3`.
- Receipt: `agent-trace-llm-v3-receipt.json`; source `facebook/react` at `ad78e251e2f64638a326c038fe130b5ed00a2726`.

#### SKIPPED - `agent-trace-multimodel-gpt-4.1-mini_2025-04-14-react-traces.jsonl`

- Decision: The run record identifies the model, served revision, frozen manifests, and R=10 conditions, but omits the source checkout commit for these new model-swap runs. The earlier v3/v4 pin cannot establish a later checkout.
- Source/run evidence: `results/RESULTS-agent-trace-multimodel.md:7-16`; `results/RESULTS-agent-trace-multimodel.md:23`; `results/RESULTS-agent-trace-multimodel.md:129-144`.
- Run-record expectation: 2 conditions {monolithic, sharded:directory} x R=10; 28 queries per condition; one model-swap run.
- Observed: 56 JSONL rows; 28 unique QIDs; 2 groups; rows per observed group: 28.
- Observed roster (diagnostic): `model=["gpt-4.1-mini_2025-04-14"]; revision=["gpt-4.1-mini-2025-04-14"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory"]; budget=[10]; run_index=["ABSENT"]; policy=["llm"]`.
- Exact trace SHA-256: `52be3c0ea7f9327293707d40a6a29df36109adcdb7f992bcc92bb7f6fb99ae8f`.

#### SKIPPED - `agent-trace-multimodel-gpt-4o-mini_2024-07-18-react-traces.jsonl`

- Decision: The run record identifies the model, served revision, frozen manifests, and R=10 conditions, but omits the source checkout commit for these new model-swap runs. The earlier v3/v4 pin cannot establish a later checkout.
- Source/run evidence: `results/RESULTS-agent-trace-multimodel.md:7-16`; `results/RESULTS-agent-trace-multimodel.md:23`; `results/RESULTS-agent-trace-multimodel.md:129-144`.
- Run-record expectation: 2 conditions {monolithic, sharded:directory} x R=10; 28 queries per condition; one model-swap run.
- Observed: 56 JSONL rows; 28 unique QIDs; 2 groups; rows per observed group: 28.
- Observed roster (diagnostic): `model=["gpt-4o-mini_2024-07-18"]; revision=["gpt-4o-mini-2024-07-18"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory"]; budget=[10]; run_index=["ABSENT"]; policy=["llm"]`.
- Exact trace SHA-256: `e74e6928818ab39a26c996f564f8303280e8512cb7f892a5f6695cd4b226b1b2`.

#### SKIPPED - `agent-trace-multimodel-gpt-4o_2024-11-20-react-traces.jsonl`

- Decision: The run record identifies the model, served revision, frozen manifests, and R=10 conditions, but omits the source checkout commit for these new model-swap runs. The earlier v3/v4 pin cannot establish a later checkout.
- Source/run evidence: `results/RESULTS-agent-trace-multimodel.md:7-16`; `results/RESULTS-agent-trace-multimodel.md:23`; `results/RESULTS-agent-trace-multimodel.md:129-144`.
- Run-record expectation: 2 conditions {monolithic, sharded:directory} x R=10; 28 queries per condition; one model-swap run.
- Observed: 56 JSONL rows; 28 unique QIDs; 2 groups; rows per observed group: 28.
- Observed roster (diagnostic): `model=["gpt-4o_2024-11-20"]; revision=["gpt-4o-2024-11-20"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory"]; budget=[10]; run_index=["ABSENT"]; policy=["llm"]`.
- Exact trace SHA-256: `270bce702012e07465e4903609dd16477dc69269390f9ea5ed2ebf86c2f78b27`.

#### SKIPPED - `agent-trace-sharded-tight-react-traces.jsonl`

- Decision: The record establishes the new B=2/3 run and its roster, but does not state its source checkout commit. Invoking a v3/v4 runner or reusing older B=5/10 traces does not establish the checkout used by the new run.
- Source/run evidence: `results/RESULTS-dense-rag-headtohead.md:9-15`; `results/RESULTS-dense-rag-headtohead.md:95-100`; `results/RESULTS-dense-rag-headtohead.md:123-124`.
- Run-record expectation: 2 groups: gpt-4.1_2025-04-14 / gpt-4.1-2025-04-14, descriptive parent harness, sharded:directory x budgets {2,3}; 28 queries per group.
- Observed: 56 JSONL rows; 28 unique QIDs; 2 groups; rows per observed group: 28.
- Observed roster (diagnostic): `model=["gpt-4.1_2025-04-14"]; revision=["gpt-4.1-2025-04-14"]; manifest_style=["descriptive"]; mode=["sharded:directory"]; budget=[2,3]; run_index=["ABSENT"]; policy=["llm"]`.
- Exact trace SHA-256: `add3fe3b4246f0abb7b833c6a603976fefae44a6a666cc81c6fe506d4f45c0e4`.

### django

#### SKIPPED - `agent-trace-capability-curve-Qwen_Qwen3.5-122B-A10B-django-traces.jsonl`

- Decision: The run-time checkout is recorded only as 879e5d587b84. No run-specific record establishes its full 40-character identity. Local expansion could not be verified because the recorded source clone is absent (git rev-parse exited 128). Prefix agreement with a worksheet pin alone was not promoted to full checkout attestation.
- Source/run evidence: `results/agent-trace-capability-curve-Qwen_Qwen3.5-122B-A10B-django.log:4`; `results/agent-trace-capability-curve-Qwen_Qwen3.5-122B-A10B-django.log:5-6`; `results/RESULTS-agent-trace-capability-curve.md:7-16`.
- Run-record expectation: The log declares 24 queries x {monolithic, sharded:directory} x R=10 x 1 run.
- Observed: 48 JSONL rows; 24 unique QIDs; 2 groups; rows per observed group: 24.
- Observed roster (diagnostic): `model=["Qwen/Qwen3.5-122B-A10B"]; revision=["Qwen/Qwen3.5-122B-A10B"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory"]; budget=[10]; run_index=["ABSENT"]; policy=["llm"]`.
- Exact trace SHA-256: `ce10e45e17c79f2f3713d82a378e3860ae01c29a399589dca36e2c6657b1377a`.

#### SKIPPED - `agent-trace-capability-curve-Qwen_Qwen3.5-27B-django-traces.jsonl`

- Decision: The run-time checkout is recorded only as 879e5d587b84. No run-specific record establishes its full 40-character identity. Local expansion could not be verified because the recorded source clone is absent (git rev-parse exited 128). Prefix agreement with a worksheet pin alone was not promoted to full checkout attestation.
- Source/run evidence: `results/agent-trace-capability-curve-Qwen_Qwen3.5-27B-django.log:1`; `results/agent-trace-capability-curve-Qwen_Qwen3.5-27B-django.log:2`; `results/RESULTS-agent-trace-capability-curve.md:7-16`.
- Run-record expectation: The log declares 24 queries x {monolithic, sharded:directory} x R=10 x 1 run.
- Observed: 48 JSONL rows; 24 unique QIDs; 2 groups; rows per observed group: 24.
- Observed roster (diagnostic): `model=["Qwen/Qwen3.5-27B"]; revision=["Qwen/Qwen3.5-27B"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory"]; budget=[10]; run_index=[1]; policy=["llm"]`.
- Exact trace SHA-256: `66be39805401ff9eefc55eda7d40139cda0ece04883ef03be587ad76b878dab7`.

#### SKIPPED - `agent-trace-capability-curve-Qwen_Qwen3.5-397B-A17B-GPTQ-Int4-django-traces.jsonl`

- Decision: The run-time checkout is recorded only as 879e5d587b84. No run-specific record establishes its full 40-character identity. Local expansion could not be verified because the recorded source clone is absent (git rev-parse exited 128). Prefix agreement with a worksheet pin alone was not promoted to full checkout attestation.
- Source/run evidence: `results/agent-trace-capability-curve-Qwen_Qwen3.5-397B-A17B-GPTQ-Int4-django.log:4`; `results/agent-trace-capability-curve-Qwen_Qwen3.5-397B-A17B-GPTQ-Int4-django.log:5-6`; `results/RESULTS-agent-trace-capability-curve.md:7-16`.
- Run-record expectation: The log declares 24 queries x {monolithic, sharded:directory} x R=10 x 1 run.
- Observed: 48 JSONL rows; 24 unique QIDs; 2 groups; rows per observed group: 24.
- Observed roster (diagnostic): `model=["Qwen/Qwen3.5-397B-A17B-GPTQ-Int4"]; revision=["Qwen/Qwen3.5-397B-A17B-GPTQ-Int4"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory"]; budget=[10]; run_index=["ABSENT"]; policy=["llm"]`.
- Exact trace SHA-256: `1851d1c02b3efdf745adf1723451daa37bb55da754897c5a8af72da2b525e82f`.

#### SKIPPED - `agent-trace-capability-curve-Qwen_Qwen3.5-9B-django-traces.jsonl`

- Decision: The run-time checkout is recorded only as 879e5d587b84. No run-specific record establishes its full 40-character identity. Local expansion could not be verified because the recorded source clone is absent (git rev-parse exited 128). Prefix agreement with a worksheet pin alone was not promoted to full checkout attestation.
- Source/run evidence: `results/agent-trace-capability-curve-Qwen_Qwen3.5-9B-django.log:1`; `results/agent-trace-capability-curve-Qwen_Qwen3.5-9B-django.log:2`; `results/RESULTS-agent-trace-capability-curve.md:7-16`.
- Run-record expectation: The log declares 24 queries x {monolithic, sharded:directory} x R=10 x 1 run.
- Observed: 48 JSONL rows; 24 unique QIDs; 2 groups; rows per observed group: 24.
- Observed roster (diagnostic): `model=["Qwen/Qwen3.5-9B"]; revision=["Qwen/Qwen3.5-9B"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory"]; budget=[10]; run_index=[1]; policy=["llm"]`.
- Exact trace SHA-256: `be619af3ddb5b3fc71bce200f291d1a78da81cc9fdb85c81db4d183ea9c4ad87`.

#### SKIPPED - `agent-trace-capability-curve-gpt-5_2025-08-07-django-traces.jsonl`

- Decision: The run-time checkout is recorded only as 879e5d587b84. No run-specific record establishes its full 40-character identity. Local expansion could not be verified because the recorded source clone is absent (git rev-parse exited 128). Prefix agreement with a worksheet pin alone was not promoted to full checkout attestation.
- Source/run evidence: `results/agent-trace-capability-curve-gpt-5_2025-08-07-django.log:1`; `results/agent-trace-capability-curve-gpt-5_2025-08-07-django.log:2`; `results/RESULTS-agent-trace-capability-curve.md:7-16`.
- Run-record expectation: The log declares 24 queries x {monolithic, sharded:directory} x R=10 x 3 repetitions.
- Observed: 144 JSONL rows; 24 unique QIDs; 6 groups; rows per observed group: 24.
- Observed roster (diagnostic): `model=["gpt-5_2025-08-07"]; revision=["gpt-5-2025-08-07"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory"]; budget=[10]; run_index=[1,2,3]; policy=["llm"]`.
- Exact trace SHA-256: `caa3e1264ddf943d941271767489a0f6b86b00e570fd328c5b8a78c2b61948b2`.

#### SKIPPED - `agent-trace-dense-rag-django-traces.jsonl`

- Decision: The run record omits the source checkout commit. The dense-rag mode and its evidence shape are outside sensitivity_checks.Group/replay, and the trace omits manifest_style. A receipt cannot make this archive replayable by the current tool.
- Source/run evidence: `results/RESULTS-dense-rag-headtohead.md:9-16`; `results/RESULTS-dense-rag-headtohead.md:34-47`; `results/RESULTS-dense-rag-headtohead.md:95-98`.
- Run-record expectation: The record declares dense-rag x budgets {2,3,5,10}; 24 queries per group; served gpt-4.1-2025-04-14. No supported manifest-style group roster exists.
- Observed: 96 JSONL rows; 24 unique QIDs; 4 groups; rows per observed group: 24.
- Observed roster (diagnostic): `model=["gpt-4.1_2025-04-14"]; revision=["gpt-4.1-2025-04-14"]; manifest_style=["ABSENT"]; mode=["dense-rag"]; budget=[2,3,5,10]; run_index=["ABSENT"]; policy=["llm"]`.
- Exact trace SHA-256: `202d98a6a61f6e9259db08905cd603651c0232371313a46858b6d1af1803e501`.

#### SKIPPED - `agent-trace-grep-django-traces.jsonl`

- Decision: grep-react mode/policy is outside the supported monolithic/sharded llm trace contract; revision and manifest_style are absent in the archived rows. The run record also omits a checkout commit.
- Source/run evidence: `results/RESULTS-grep-react-baseline.md:8-18`; `results/RESULTS-grep-react-baseline.md:38-39`.
- Run-record expectation: One grep-react condition at R=10 with 24 queries; model deployment recorded, exact revision and manifest_style unestablished.
- Observed: 24 JSONL rows; 24 unique QIDs; 1 groups; rows per observed group: 24.
- Observed roster (diagnostic): `model=["gpt-4.1_2025-04-14"]; revision=["ABSENT"]; manifest_style=["ABSENT"]; mode=["grep-react"]; budget=[10]; run_index=["ABSENT"]; policy=["grep-react"]`.
- Exact trace SHA-256: `da71da8bc87c7568df715ff18112a6139175df46106e142f13ada8bd2cab3074`.

#### ACCEPTED - `agent-trace-llm-v4-django-traces.jsonl`

- Decision: The run record supplies the full source checkout pin and the complete official group roster. Tool validation is recorded below.
- Source/run evidence: `results/RESULTS-agent-trace-llm-v4-django.md:30-33`; `results/RESULTS-agent-trace-llm-v4-django.md:48-57`; `results/RESULTS-agent-trace-llm-v4-django.md:64-67`; `results/RESULTS-agent-trace-llm-v4-django.md:204-206`; `results/RESULTS-agent-trace-llm-v4-django.md:367-368`.
- Run-record expectation: 12 groups; 24 queries per group; 288 expected rows; run_index absent for the official single run.
- Observed: 288 JSONL rows; 24 unique QIDs; 12 groups; rows per observed group: 24.
- Observed roster (diagnostic): `model=["gpt-4.1_2025-04-14"]; revision=["gpt-4.1-2025-04-14"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory","sharded:semantic"]; budget=[5,10,20,40]; run_index=["ABSENT"]; policy=["llm"]`.
- Exact trace SHA-256: `8f817bbc5c7445298320615f91dcc2bcd6af4309f15380c6d93cb9b82a3aec42`.
- Receipt: `agent-trace-llm-v4-django-receipt.json`; source `django/django` at `879e5d587b84e6fc961829611999431778eb9f6a`.

#### SKIPPED - `agent-trace-multimodel-gpt-4.1-mini_2025-04-14-django-traces.jsonl`

- Decision: The run record identifies the model, served revision, frozen manifests, and R=10 conditions, but omits the source checkout commit for these new model-swap runs. The earlier v3/v4 pin cannot establish a later checkout.
- Source/run evidence: `results/RESULTS-agent-trace-multimodel.md:7-16`; `results/RESULTS-agent-trace-multimodel.md:23`; `results/RESULTS-agent-trace-multimodel.md:129-144`.
- Run-record expectation: 2 conditions {monolithic, sharded:directory} x R=10; 24 queries per condition; one model-swap run.
- Observed: 48 JSONL rows; 24 unique QIDs; 2 groups; rows per observed group: 24.
- Observed roster (diagnostic): `model=["gpt-4.1-mini_2025-04-14"]; revision=["gpt-4.1-mini-2025-04-14"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory"]; budget=[10]; run_index=["ABSENT"]; policy=["llm"]`.
- Exact trace SHA-256: `0c6d69c8129e6dc5820d744101dd4da385a4dd06791363376c36e10ba3dedaa7`.

#### SKIPPED - `agent-trace-multimodel-gpt-4o-mini_2024-07-18-django-traces.jsonl`

- Decision: The run record identifies the model, served revision, frozen manifests, and R=10 conditions, but omits the source checkout commit for these new model-swap runs. The earlier v3/v4 pin cannot establish a later checkout.
- Source/run evidence: `results/RESULTS-agent-trace-multimodel.md:7-16`; `results/RESULTS-agent-trace-multimodel.md:23`; `results/RESULTS-agent-trace-multimodel.md:129-144`.
- Run-record expectation: 2 conditions {monolithic, sharded:directory} x R=10; 24 queries per condition; one model-swap run.
- Observed: 48 JSONL rows; 24 unique QIDs; 2 groups; rows per observed group: 24.
- Observed roster (diagnostic): `model=["gpt-4o-mini_2024-07-18"]; revision=["gpt-4o-mini-2024-07-18"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory"]; budget=[10]; run_index=["ABSENT"]; policy=["llm"]`.
- Exact trace SHA-256: `3ac4585c796681abc1f1afbb4a8001f5ccf2b6e801c26e7e076adee1ce1f2bed`.

#### SKIPPED - `agent-trace-multimodel-gpt-4o_2024-11-20-django-traces.jsonl`

- Decision: The run record identifies the model, served revision, frozen manifests, and R=10 conditions, but omits the source checkout commit for these new model-swap runs. The earlier v3/v4 pin cannot establish a later checkout.
- Source/run evidence: `results/RESULTS-agent-trace-multimodel.md:7-16`; `results/RESULTS-agent-trace-multimodel.md:23`; `results/RESULTS-agent-trace-multimodel.md:129-144`.
- Run-record expectation: 2 conditions {monolithic, sharded:directory} x R=10; 24 queries per condition; one model-swap run.
- Observed: 48 JSONL rows; 24 unique QIDs; 2 groups; rows per observed group: 24.
- Observed roster (diagnostic): `model=["gpt-4o_2024-11-20"]; revision=["gpt-4o-2024-11-20"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory"]; budget=[10]; run_index=["ABSENT"]; policy=["llm"]`.
- Exact trace SHA-256: `b6993851290312362372a38b985b634095fa3fc644e1f4abbdbcb626983601c4`.

#### SKIPPED - `agent-trace-sharded-tight-django-traces.jsonl`

- Decision: The record establishes the new B=2/3 run and its roster, but does not state its source checkout commit. Invoking a v3/v4 runner or reusing older B=5/10 traces does not establish the checkout used by the new run.
- Source/run evidence: `results/RESULTS-dense-rag-headtohead.md:9-15`; `results/RESULTS-dense-rag-headtohead.md:95-100`; `results/RESULTS-dense-rag-headtohead.md:123-125`.
- Run-record expectation: 2 groups: gpt-4.1_2025-04-14 / gpt-4.1-2025-04-14, descriptive parent harness, sharded:directory x budgets {2,3}; 24 queries per group.
- Observed: 48 JSONL rows; 24 unique QIDs; 2 groups; rows per observed group: 24.
- Observed roster (diagnostic): `model=["gpt-4.1_2025-04-14"]; revision=["gpt-4.1-2025-04-14"]; manifest_style=["descriptive"]; mode=["sharded:directory"]; budget=[2,3]; run_index=["ABSENT"]; policy=["llm"]`.
- Exact trace SHA-256: `d9ee813895238fe8f334cfb8468fec2fb6cd8aacc4a964ddbe16c4397a4ad627`.

### kubernetes

#### SKIPPED - `agent-trace-capability-curve-Qwen_Qwen3.5-397B-A17B-GPTQ-Int4-kubernetes-traces.jsonl`

- Decision: The run-time checkout is recorded only as 3f7a50f38688. No run-specific record establishes its full 40-character identity. Local expansion could not be verified because the recorded source clone is absent (git rev-parse exited 128). Prefix agreement with a worksheet pin alone was not promoted to full checkout attestation.
- Source/run evidence: `results/agent-trace-capability-curve-Qwen_Qwen3.5-397B-A17B-GPTQ-Int4-kubernetes.log:4`; `results/agent-trace-capability-curve-Qwen_Qwen3.5-397B-A17B-GPTQ-Int4-kubernetes.log:5-6`; `results/RESULTS-agent-trace-capability-curve.md:7-16`.
- Run-record expectation: The log declares 30 queries x {monolithic, sharded:directory} x R=10 x 1 run.
- Observed: 60 JSONL rows; 30 unique QIDs; 2 groups; rows per observed group: 30.
- Observed roster (diagnostic): `model=["Qwen/Qwen3.5-397B-A17B-GPTQ-Int4"]; revision=["Qwen/Qwen3.5-397B-A17B-GPTQ-Int4"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory"]; budget=[10]; run_index=["ABSENT"]; policy=["llm"]`.
- Exact trace SHA-256: `af38dca93008ebc745de27fc19bb29ff534017de9392a188a71f3c994deb0355`.

#### SKIPPED - `agent-trace-capability-curve-gpt-5_2025-08-07-kubernetes-traces.jsonl`

- Decision: The run-time checkout is recorded only as 3f7a50f38688. No run-specific record establishes its full 40-character identity. Local expansion could not be verified because the recorded source clone is absent (git rev-parse exited 128). Prefix agreement with a worksheet pin alone was not promoted to full checkout attestation.
- Source/run evidence: `results/agent-trace-capability-curve-gpt-5_2025-08-07-kubernetes.log:1`; `results/agent-trace-capability-curve-gpt-5_2025-08-07-kubernetes.log:2`; `results/RESULTS-agent-trace-capability-curve.md:7-16`.
- Run-record expectation: The log declares 30 queries x {monolithic, sharded:directory} x R=10 x 3 repetitions.
- Observed: 180 JSONL rows; 30 unique QIDs; 6 groups; rows per observed group: 30.
- Observed roster (diagnostic): `model=["gpt-5_2025-08-07"]; revision=["gpt-5-2025-08-07"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory"]; budget=[10]; run_index=[1,2,3]; policy=["llm"]`.
- Exact trace SHA-256: `40b94800ae6cd6f5d865f79452caa70595053c4c7589cb65531c55ed4a523039`.

#### SKIPPED - `agent-trace-kubernetes-baseline-traces.jsonl`

- Decision: The source pin and four baseline policy/condition cells are recorded, but the rows are deterministic oracle/bm25-router episodes. The sensitivity tool requires policy=llm.
- Source/run evidence: `results/RESULTS-agent-trace-kubernetes.md:5-7`; `results/RESULTS-agent-trace-kubernetes.md:23-24`; `results/RESULTS-agent-trace-kubernetes.md:77-78`.
- Run-record expectation: 2 deterministic policies {oracle,bm25-router} x 2 modes {monolithic,sharded:directory} x R=10, 30 queries per cell; 120 rows. Policy is not part of a sensitivity receipt Group, so this is not a valid LLM receipt roster.
- Observed: 120 JSONL rows; 30 unique QIDs; 4 groups; rows per observed group: 30.
- Observed roster (diagnostic): `model=["deterministic"]; revision=["agent_bench"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory"]; budget=[10]; run_index=["ABSENT"]; policy=["oracle","bm25-router"]`.
- Exact trace SHA-256: `8948e8d44067fde2ff8a571d7c4bb366271fc264199ffe980e83c6483275d62a`.

#### ACCEPTED - `agent-trace-kubernetes-gpt-4.1_2025-04-14-traces.jsonl`

- Decision: The run record supplies the full source checkout pin and the complete official group roster. Tool validation is recorded below.
- Source/run evidence: `results/RESULTS-agent-trace-kubernetes.md:5-7`; `results/RESULTS-agent-trace-kubernetes.md:19-27`; `results/RESULTS-agent-trace-kubernetes.md:47-48`; `results/RESULTS-agent-trace-kubernetes.md:89`; `results/agent-trace-kubernetes-gpt-4.1_2025-04-14-summary.json:25-59`.
- Run-record expectation: 2 groups; 30 queries per group; 60 expected rows; run_index absent for the official single run.
- Observed: 60 JSONL rows; 30 unique QIDs; 2 groups; rows per observed group: 30.
- Observed roster (diagnostic): `model=["gpt-4.1_2025-04-14"]; revision=["gpt-4.1-2025-04-14"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory"]; budget=[10]; run_index=["ABSENT"]; policy=["llm"]`.
- Exact trace SHA-256: `bb2adadb22379583504c90dbd0262941003947447a541b8ae31dcce36f511578`.
- Receipt: `agent-trace-kubernetes-gpt-4.1_2025-04-14-receipt.json`; source `kubernetes/kubernetes` at `3f7a50f38688eb332e2a1b013678c6435d539ae6`.

#### ACCEPTED - `agent-trace-kubernetes-gpt-4o_2024-11-20-traces.jsonl`

- Decision: The run record supplies the full source checkout pin and the complete official group roster. Tool validation is recorded below.
- Source/run evidence: `results/RESULTS-agent-trace-kubernetes.md:5-7`; `results/RESULTS-agent-trace-kubernetes.md:19-27`; `results/RESULTS-agent-trace-kubernetes.md:47-48`; `results/RESULTS-agent-trace-kubernetes.md:89`; `results/agent-trace-kubernetes-gpt-4o_2024-11-20-summary.json:25-59`.
- Run-record expectation: 2 groups; 30 queries per group; 60 expected rows; run_index absent for the official single run.
- Observed: 60 JSONL rows; 30 unique QIDs; 2 groups; rows per observed group: 30.
- Observed roster (diagnostic): `model=["gpt-4o_2024-11-20"]; revision=["gpt-4o-2024-11-20"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory"]; budget=[10]; run_index=["ABSENT"]; policy=["llm"]`.
- Exact trace SHA-256: `a681b94d6f95c8d0173469b153a1d7441de747e81a252250ce13e36e37e267a2`.
- Receipt: `agent-trace-kubernetes-gpt-4o_2024-11-20-receipt.json`; source `kubernetes/kubernetes` at `3f7a50f38688eb332e2a1b013678c6435d539ae6`.

#### SKIPPED - `agent-trace-open-reasoning-deepseek-v3.2-kubernetes-k72-r10-traces.jsonl`

- Decision: The run record supplies only source commit abbreviation 3f7a50f38688. No run-specific full identity is recorded, and the historical source clone is absent, so local full-hash expansion could not be verified.
- Source/run evidence: `results/RESULTS-open-reasoning-k8s.md:8-18`; `results/RESULTS-open-reasoning-k8s.md:29-34`; `results/agent-trace-open-reasoning-deepseek-v3.2-kubernetes-k72-r10-summary.json:26-52`.
- Run-record expectation: DeepSeek-V3.2_1 / deepseek-v3.2, descriptive, sharded:directory, R=10, run_index=1; 30 queries and 30 expected rows.
- Observed: 30 JSONL rows; 30 unique QIDs; 1 groups; rows per observed group: 30.
- Observed roster (diagnostic): `model=["DeepSeek-V3.2_1"]; revision=["deepseek-v3.2"]; manifest_style=["descriptive"]; mode=["sharded:directory"]; budget=[10]; run_index=[1]; policy=["llm"]`.
- Exact trace SHA-256: `4697e34faa69c4aaa9a6f1939db3601c032fcbc6d112d775694751fa4ff846a8`.

### githubdocs

#### SKIPPED - `agent-trace-githubdocs-gpt-4.1_2025-04-14-traces.jsonl`

- Decision: The agent summary records a repository path, model, revision, query count, and complete groups, but no checkout commit. RESULTS-fifth-corpus.md pins a different deterministic mixed single/multi-target experiment and cannot attest this agent run.
- Source/run evidence: `results/agent-trace-githubdocs-gpt-4.1_2025-04-14-summary.json:23-31`; `results/agent-trace-githubdocs-gpt-4.1_2025-04-14-summary.json:32-136`; `results/RESULTS-fifth-corpus.md:3-8`; `results/RESULTS-fifth-corpus.md:20-24`.
- Run-record expectation: The companion runtime summary declares 8 groups: monolithic and sharded:directory x R={5,10,20,40}; 24 queries each, 192 episodes; descriptive gpt-4.1_2025-04-14 / gpt-4.1-2025-04-14.
- Observed: 192 JSONL rows; 24 unique QIDs; 8 groups; rows per observed group: 24.
- Observed roster (diagnostic): `model=["gpt-4.1_2025-04-14"]; revision=["gpt-4.1-2025-04-14"]; manifest_style=["descriptive"]; mode=["monolithic","sharded:directory"]; budget=[5,10,20,40]; run_index=["ABSENT"]; policy=["llm"]`.
- Exact trace SHA-256: `a35d55daf1554a735c806b691567a21730e25369f4c1236376e4490022e82808`.

### hugodocs

No candidate JSONL found; no receipt or trace validation possible. The historical corpus pin is recorded at `results/RESULTS-fourth-corpus.md:6-7,20-24,39-43`. Those records describe a deterministic mixed-query experiment. An LLM expected group roster and per-episode rows are unavailable.

## Inventory and evidence snapshots

`tool-checks/TRACE-INVENTORY.txt` lists all 50 discovered trace archives. `tool-checks/EVIDENCE-SHA256.json` hashes the source run records cited above and the sensitivity contract files read for this audit. `tool-checks/REPOSITORY-STATUS-BEFORE.txt` records the repository's pre-existing modified tracked files. The repository was already dirty before this task; its tracked status was unchanged after artifact generation (see `tool-checks/REPOSITORY-STATUS-AFTER.txt`). Source clones recorded by optional-run logs are absent; no fetch was attempted.

Fifteen archives fall outside the five requested corpora:

- `agent-trace-cdk-java-gpt-4.1_2025-04-14-traces.jsonl`
- `agent-trace-csn-qiskit-traces.jsonl`
- `agent-trace-csn-union-traces.jsonl`
- `agent-trace-flink-java-gpt-4.1_2025-04-14-traces.jsonl`
- `agent-trace-goeth-go-gpt-4.1_2025-04-14-traces.jsonl`
- `agent-trace-influx-go-gpt-4.1_2025-04-14-traces.jsonl`
- `agent-trace-juju-go-gpt-4.1_2025-04-14-traces.jsonl`
- `agent-trace-locbench-dask-gpt4o-traces.jsonl`
- `agent-trace-locbench-dask-traces.jsonl`
- `agent-trace-locbench-sqlglot-gpt4o-traces.jsonl`
- `agent-trace-locbench-sqlglot-traces.jsonl`
- `agent-trace-moby-go-gpt-4.1_2025-04-14-traces.jsonl`
- `agent-trace-swebench-astropy-traces.jsonl`
- `agent-trace-swebench-sympy-traces.jsonl`
- `agent-trace-thredds-java-gpt-4.1_2025-04-14-traces.jsonl`

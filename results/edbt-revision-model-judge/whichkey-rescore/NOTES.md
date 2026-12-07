# Which-key model-judge rescore

Exported HEAD `8530b8a49f4afde8c481d14f99ed19c5565d13e3`; original baselines ran first using frozen maps.
Unchanged helpers compute predicted tax `100*(beta-beta*rho)`, measured tax `100*(beta-recall_routed)`, and macro entropy C with nominal K; Table 7 means average routing budgets 1, 2, and 3. Picks follow the paper's corrected tie rule.

Query IDs/text stay identical; submitted sets are trimmed and deduplicated. Empty/wholly absent sets follow the helper's skip rule; partly absent paths stay in recall denominators. Actual empty sets: 0; queries with corpus-absent paths: 0.

Values below are **original run / judge run**; tax and regret are recall percentage points.

| Corpus | Key | Predicted tax O / J | Measured tax O / J | C O / J |
|---|---|---:|---:|---:|
| react | directory | 29.7261 / 22.7045 | 26.8519 / 20.4167 | 0.810650 / 0.813989 |
| react | semantic | 19.2419 / 12.7770 | 10.4167 / 6.6435 | 0.847326 / 0.794484 |
| react | lexical | 28.8966 / 23.8708 | 23.4954 / 19.5139 | 0.833921 / 0.755461 |
| django | directory | 25.6173 / 21.5883 | 16.6667 / 13.7269 | 0.744447 / 0.793834 |
| django | semantic | 30.0926 / 28.5247 | 22.6852 / 21.6898 | 0.772512 / 0.776224 |
| django | lexical | 21.6049 / 20.9915 | 11.8056 / 13.5880 | 0.726272 / 0.744754 |
| kubernetes | directory | 9.6258 / 7.5679 | 1.1574 / -0.1157 | 0.836727 / 0.904531 |
| kubernetes | semantic | 14.0239 / 11.6728 | 4.1667 / -0.5820 | 0.806911 / 0.810860 |
| kubernetes | lexical | 15.6250 / 12.5278 | 8.3333 / 0.5489 | 0.808462 / 0.787642 |
| github-docs | directory | 2.5000 / 2.5000 | -4.1319 / -4.7917 | 1.000000 / 1.000000 |
| github-docs | semantic | 73.0000 / 70.8819 | 72.9167 / 70.7986 | 0.994268 / 0.994268 |
| github-docs | lexical | 0.1944 / 0.1944 | 0.2778 / 0.2778 | 0.994268 / 0.994268 |
| hugodocs | directory | 36.6175 / 39.2409 | 31.8866 / 35.3009 | 0.878046 / 0.898536 |
| hugodocs | semantic | 69.0972 / 73.0903 | 69.0972 / 73.0903 | 0.924356 / 0.922455 |
| hugodocs | lexical | 2.7778 / 2.7778 | 2.7778 / 2.7778 | 1.000000 / 1.000000 |

| Corpus | Raw O / J | Corrected O / J | Oracle O / J | Judge regret raw / corrected |
|---|---|---|---|---:|
| react | semantic / semantic | semantic / semantic | semantic / semantic | 0.0000 / 0.0000 |
| django | lexical / lexical | lexical / directory | lexical / lexical | 0.0000 / 0.1389 |
| kubernetes | directory / directory | directory / directory | directory / semantic | 0.4663 / 0.4663 |
| github-docs | lexical / lexical | directory / directory | directory / directory | 5.0694 / 0.0000 |
| hugodocs | lexical / lexical | lexical / lexical | lexical / lexical | 0.0000 / 0.0000 |

Eligible-corpus counts under judge labels: raw 3/5, corrected 3/5. Combined with the four unchanged corpora: raw 7/9, corrected 7/9.

| Corpus | Table 7 measured taxes | Table corrected/oracle | Retained cell field mismatches |
|---|---|---|---:|
| react | match | match | 0 |
| django | match | match | 0 |
| kubernetes | match | match | 3 |
| github-docs | match | match | 0 |
| hugodocs | match | match | 0 |

Every mismatch is recorded with retained text, actual value, and signed delta in the JSON. Comparisons use the decimal precision literally retained in the CSV. No partitions, labels, or scoring constants were adjusted to obtain agreement.

- kubernetes directory at topk=1: K retained `73`, run `72` (delta `-1.0`).
- kubernetes directory at topk=2: K retained `73`, run `72` (delta `-1.0`).
- kubernetes directory at topk=3: K retained `73`, run `72` (delta `-1.0`).
- Model-judge labels are unadjudicated; this measures sensitivity, not human agreement.
- GitHub Docs and HugoDocs retain their 24 original single-target queries and replace only their 24 multi-target sets; their reported means cover 48 queries.
- The four external-gold corpora are carried forward from retained cells and not rerun.
- Retained concentration and tax cells have rounded precision. All literal mismatches, including nominal K differences, are retained without tuning.
- The successful model loader explicitly pins the cached revision; default unpinned loading is not possible offline because refs/main is missing.
- The caption specifies corrected ties by raw tax; the frozen selector code ties by key name. This measurement follows the caption. Both tie conventions select directory on the four unchanged corpora; measured five-corpus selections have no corrected ties.
- Repository-wide unchanged verification failed: unrelated grounding-sensitivity files appeared and artifact/make_artifact.sh changed; git files, caches and measurement inputs were unchanged.
- Harness diagnostics: 0 errors and 248 warnings; warnings are unsuppressed and chiefly concern untyped JSON/repository interfaces.
- Unchanged gold: `codesearchnet_{flink-java,goeth-go,thredds-java,juju-go}.json`.
- Copied missing timing references: `results/edbt-revision-whichkey-timing/{NOTES.md,timing.py,semantic_timing.py}`; copied the shared model cache. Scoring code, gold, maps and submissions came from HEAD.
- No web access, paid calls, package installation, reclustering, or source-repository writes.
- Repository status unchanged: False; all 2209 file/symlink metadata entries, including `.git` and caches, unchanged: False.
- Skipped corpora: none. JSON contains commands, outputs, environment, hashes and per-query data.

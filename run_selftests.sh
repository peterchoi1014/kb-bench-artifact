#!/usr/bin/env bash
# Tier-1 reproducibility verifier for the read-budget-aware retrieval artifact.
#
# Runs `--self-test` on every kb_bench module that has one. Each self-test recomputes its result
# from frozen inputs and prints a REPORT-DIGEST; a mismatch fails the module. Pure stdlib — no
# network, no GPU, no LLM API.
#
# Classification:
#   PASS  module ran its --self-test and returned 0
#   SKIP  module has no --self-test flag (helper/agent-runner module)
#   VENV  module needs an optional third-party package (Tier 3; see requirements.txt)
#   FAIL  module has a --self-test that returned non-zero  <-- the only fatal case
#
# Exit status: 0 iff no module FAILs.
set -u

PY="${PYTHON:-python3}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT" || exit 2

pass=0 skip=0 venv=0 fail=0
failed_modules=""

for m in kb_bench/*.py; do
  name="$(basename "$m")"
  out="$("$PY" "$m" --self-test 2>&1)"; rc=$?
  if [ $rc -eq 0 ]; then
    dg="$(printf '%s\n' "$out" | grep -ioE 'REPORT-DIGEST[^ ]* sha256=[0-9a-f]+|REPORT-DIGEST [0-9a-f]{64}' | head -1)"
    printf 'PASS  %-34s %s\n' "$name" "$dg"; pass=$((pass+1))
  elif printf '%s\n' "$out" | grep -qiE 'unrecognized arguments: --self-test|invalid choice|no such option'; then
    printf 'SKIP  %-34s (no --self-test)\n' "$name"; skip=$((skip+1))
  elif printf '%s\n' "$out" | grep -qiE "No module named '(torch|numpy|matplotlib|sentence_transformers|sentence-transformers|pyarrow|huggingface_hub|openai|azure)'"; then
    miss="$(printf '%s\n' "$out" | grep -oE "No module named '[^']+'" | head -1)"
    printf 'VENV  %-34s (%s; see requirements.txt)\n' "$name" "$miss"; venv=$((venv+1))
  else
    printf 'FAIL  %-34s %s\n' "$name" "$(printf '%s\n' "$out" | tail -1)"; fail=$((fail+1))
    failed_modules="$failed_modules $name"
  fi
done

echo "----------------------------------------------------------------"
echo "PASS=$pass  SKIP=$skip  VENV=$venv  FAIL=$fail"
if [ $fail -ne 0 ]; then
  echo "FAILED:$failed_modules"
  exit 1
fi
echo "All self-tests passed (Tier 1 reproducibility verified)."

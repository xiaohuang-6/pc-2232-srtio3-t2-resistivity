#!/usr/bin/env bash
set -euo pipefail

# Refuse optimized Python flags (which strip assert statements) with literal exit 2.
if [ "${PYTHONOPTIMIZE:-0}" != "0" ] && [ -n "${PYTHONOPTIMIZE:-}" ]; then
  echo "REFUSED: PYTHONOPTIMIZE=${PYTHONOPTIMIZE} is disallowed." >&2
  exit 2
fi
for arg in "$@"; do
  case "$arg" in
    -O|-OO|-O*) echo "REFUSED: Python optimization flag ${arg} is disallowed." >&2; exit 2 ;;
  esac
done

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 FLINT_NUM_THREADS=1

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# Clean any stray bytecode
find "$ROOT" -maxdepth 4 \( -name '*.pyc' -o -name '__pycache__' \) -exec rm -rf {} + 2>/dev/null || true

MODE="${1:-verify}"

if [ "$MODE" = "generate" ]; then
  python3 scripts/prove_theorem_1.py
  python3 scripts/prove_theorem_2.py
  python3 scripts/prove_theorem_3.py
  python3 scripts/prove_theorem_4.py
  g++ -std=c++17 -O2 -Wall -Wextra -Werror -o cpp/crosscheck cpp/crosscheck.cpp -lm
  ./cpp/crosscheck > data/cpp_crosscheck.json
  rm -f cpp/crosscheck
  python3 scripts/audit_literature.py
  python3 scripts/build_manifest.py build
  python3 scripts/tamper_tests.py
  python3 scripts/build_manifest.py build
  python3 scripts/check_hygiene.py
  exit 0
fi

# Verify mode: re-run everything into temp comparison or in-place determinism check
TMPDIR_RUN="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_RUN"' EXIT

# Save committed JSON outputs to compare byte-for-byte
cp -a data "$TMPDIR_RUN/data_ref"

python3 scripts/prove_theorem_1.py
python3 scripts/prove_theorem_2.py
python3 scripts/prove_theorem_3.py
python3 scripts/prove_theorem_4.py
g++ -std=c++17 -O2 -Wall -Wextra -Werror -o "$TMPDIR_RUN/crosscheck" cpp/crosscheck.cpp -lm
"$TMPDIR_RUN/crosscheck" > data/cpp_crosscheck.json
python3 scripts/audit_literature.py
python3 scripts/tamper_tests.py

# Byte-exact cross-check against committed reference outputs
for f in results_t1.json results_t2.json results_t3.json results_t4.json audit_report.json cpp_crosscheck.json tamper_report.json; do
  if ! cmp -s "data/$f" "$TMPDIR_RUN/data_ref/$f"; then
    echo "DETERMINISM MISMATCH: data/$f" >&2
    diff -u "$TMPDIR_RUN/data_ref/$f" "data/$f" | head -n 40 >&2 || true
    exit 1
  fi
done
echo "BYTE_IDENTICAL=7/7"

python3 scripts/build_manifest.py verify
python3 scripts/check_hygiene.py
echo "VERIFY_PASS=1"

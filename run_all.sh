#!/usr/bin/env bash
# run_all.sh — end-to-end reproduction of GVG-IR experiments
#
# Usage:
#   bash run_all.sh
#
# Prerequisites:
#   pip install -r requirements.txt
#   Java JDK 11+ on PATH (see README for macOS setup)

set -euo pipefail

# ── locate the repo root (directory containing this script) ─────────────────
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# ── Java: prefer JAVA_HOME if set, otherwise try to find brew openjdk ────────
if [[ -z "${JAVA_HOME:-}" ]]; then
  BREW_JDK="$(brew --prefix openjdk 2>/dev/null || true)"
  if [[ -n "$BREW_JDK" ]]; then
    CANDIDATE="$BREW_JDK/libexec/openjdk.jdk/Contents/Home"
    if [[ -d "$CANDIDATE" ]]; then
      export JAVA_HOME="$CANDIDATE"
      export JVM_PATH="$JAVA_HOME/lib/server/libjvm.dylib"
    fi
  fi
fi

if [[ -z "${JAVA_HOME:-}" ]]; then
  echo "WARNING: JAVA_HOME is not set. Terrier-based steps may fail." >&2
  echo "         Run: export JAVA_HOME=<path-to-jdk>" >&2
fi

# ── SSL certificates (needed on macOS Python.org installs) ───────────────────
if python3 -c "import certifi" 2>/dev/null; then
  export SSL_CERT_FILE="$(python3 -c 'import certifi; print(certifi.where())')"
fi

# ── helper ───────────────────────────────────────────────────────────────────
run_step() {
  local step="$1"; shift
  echo ""
  echo "════════════════════════════════════════════════════════"
  echo "  Step $step: $*"
  echo "════════════════════════════════════════════════════════"
  python3 "$@"
}

# ── pipeline ─────────────────────────────────────────────────────────────────
run_step 1 src/dataset.py
run_step 2 src/indexing.py
run_step 3 src/retrieval.py
run_step 4 src/dense_retrieval.py --similarity cosine
run_step 5 src/evaluation.py
run_step 6 src/analysis.py

echo ""
echo "All steps completed. Results in results/ and figures/."

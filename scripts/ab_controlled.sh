#!/usr/bin/env bash
# Interleaved A/B of the stock versus patched tokenizers crate.
#
# Runs the same benchmark cells alternately (stock, patch, stock, patch, ...) so
# drift from thermals and background load lands on both sides. The patch is
# wired in with cargo's inline --config, so Cargo.toml stays stock.
#
# Setup (once): a tokenizers checkout with optimization-attempt.patch applied.
#   git clone --depth 1 --branch v0.20.4 https://github.com/huggingface/tokenizers /tmp/tokenizers-src
#   git -C /tmp/tokenizers-src apply "$(dirname "$0")/../optimization-attempt.patch"
#
# Usage: scripts/ab_controlled.sh [pairs]
# Output: ab2_base_N.txt / ab2_patch_N.txt, then:
#   python3 scripts/ab_summary.py ab2_*.txt
set -euo pipefail

PAIRS="${1:-3}"
PATCH_SRC="${TOKENIZERS_PATCH_SRC:-/tmp/tokenizers-src/tokenizers}"
CELLS="${CELLS:-bytelevel_bpe/b8_s128|bytelevel_bpe/b8_s512|wordpiece/b8_s128|wordpiece/b8_s512}"
CRITERION_ARGS=(--warm-up-time 1 --measurement-time 3 --sample-size 20)

[ -d "$PATCH_SRC" ] || {
  echo "patched tokenizers source not found at $PATCH_SRC" >&2
  echo "see the setup note at the top of this script" >&2
  exit 1
}

cd "$(dirname "$0")/.."

for i in $(seq 1 "$PAIRS"); do
  echo "pair $i/$PAIRS: stock"
  cargo bench --bench encode -- "$CELLS" "${CRITERION_ARGS[@]}" > "ab2_base_$i.txt" 2>&1
  echo "pair $i/$PAIRS: patch"
  cargo bench --bench encode --config "patch.crates-io.tokenizers.path=\"$PATCH_SRC\"" -- \
    "$CELLS" "${CRITERION_ARGS[@]}" > "ab2_patch_$i.txt" 2>&1
done

echo "done; summarize with: python3 scripts/ab_summary.py ab2_*.txt"

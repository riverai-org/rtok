#!/usr/bin/env bash
# Compare rtok with HF tokenizers on every model fetch-tokenizers.sh pins.
#
# usage: parity.sh <dir> quick|full
#   quick: fuzz:20000, edge and a small corpus of this repository's own files
#   full:  fuzz:2000000, codepoints, edge, decode:200000 and the corpus
# RTOK_PARITY names the rtok-parity binary (default target/release/rtok-parity).
set -uo pipefail

dir=${1:?usage: parity.sh <dir> quick|full}
mode=${2:?usage: parity.sh <dir> quick|full}
parity=${RTOK_PARITY:-target/release/rtok-parity}
root=$(cd "$(dirname "$0")/.." && pwd)
# This crate's own files (Apache-2.0): English prose, Rust source, and
# text in many scripts (the test corpus and the fuzz pools).
corpus="corpus:$root/README.md,$root/src/lib.rs,$root/tests/parity.rs,$root/tools/parity.rs"

case $mode in
  quick) suites=(fuzz:20000:20261114 edge "$corpus") ;;
  full) suites=(fuzz:2000000:20261112 codepoints edge decode:200000:7 "$corpus") ;;
  *)
    echo "parity.sh: mode must be quick or full, not $mode" >&2
    exit 2
    ;;
esac

status=0
for model in glm dsv kimi qwen4 qwen38 qwen35; do
  for suite in "${suites[@]}"; do
    "$parity" live "$dir/$model/tokenizer.json" "$suite" || status=1
  done
done
exit "$status"

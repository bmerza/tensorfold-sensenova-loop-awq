#!/usr/bin/env bash
# Apply the TensorFold 1.3.7 memory-margin patch to a source checkout.
#
#   scripts/patch-tensorfold.sh /path/to/TensorFold-1.3.7
#
# The Homebrew binary is never touched. Idempotent: re-running is safe.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 /path/to/TensorFold-1.3.7" >&2
  exit 2
fi

src=$1
file="$src/zig/src/families/qwen27/prompt_memory.zig"

if [[ ! -f "$file" ]]; then
  echo "error: not a TensorFold source tree: $file not found" >&2
  exit 2
fi

if grep -q '^pub const margin: usize = 1 << 30;$' "$file"; then
  echo "already patched: margin = 1 GiB"
  exit 0
fi

if ! grep -q '^pub const margin: usize = 8 << 30;$' "$file"; then
  echo "error: expected margin line not found; this is a different TensorFold version" >&2
  grep -n 'pub const margin' "$file" >&2 || true
  exit 2
fi

cp "$file" "$file.orig"
perl -0pi -e 's/pub const margin: usize = 8 << 30;/pub const margin: usize = 1 << 30;/' "$file"

if ! grep -q '^pub const margin: usize = 1 << 30;$' "$file"; then
  echo "error: patch failed; restoring original" >&2
  mv "$file.orig" "$file"
  exit 1
fi

echo "patched: $file"
echo "  margin: 8 GiB -> 1 GiB"
echo "  original saved as $file.orig"

#!/usr/bin/env bash
# Build TensorFold 1.3.7 with the reduced memory margin.
#
#   scripts/build-tensorfold-custom.sh /path/to/TensorFold-1.3.7 [/path/to/zig]
#
# Requires: Zig 0.17.0 and the Metal Toolchain.
#   xcodebuild -downloadComponent MetalToolchain
#
# The resulting binary is separate from /opt/homebrew/bin/tensorfold-native.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 /path/to/TensorFold-1.3.7 [/path/to/zig]" >&2
  exit 2
fi

src=$1
zig_bin=${2:-$(command -v zig || true)}

if [[ -z "$zig_bin" || ! -x "$zig_bin" ]]; then
  echo "error: zig not found; pass the path to zig 0.17.0 as the second argument" >&2
  exit 2
fi

if [[ ! -f "$src/zig/src/families/qwen27/prompt_memory.zig" ]]; then
  echo "error: not a TensorFold source tree: $src" >&2
  exit 2
fi

version=$("$zig_bin" version)
if [[ "$version" != 0.17.0 ]]; then
  echo "warning: TensorFold 1.3.7 pins Zig 0.17.0; found $version" >&2
fi

if ! xcrun metal --version >/dev/null 2>&1; then
  echo "error: Metal Toolchain missing. Run: xcodebuild -downloadComponent MetalToolchain" >&2
  exit 2
fi

if ! grep -q '^pub const margin: usize = 1 << 30;$' "$src/zig/src/families/qwen27/prompt_memory.zig"; then
  echo "warning: memory margin is not patched; run scripts/patch-tensorfold.sh first" >&2
fi

echo "building with $("$zig_bin" version) ..."
(
  cd "$src"
  "$zig_bin" build native -Dcpu=apple_m1
)

binary="$src/zig-out/native/bin/tensorfold-native"
if [[ ! -x "$binary" ]]; then
  echo "error: build did not produce $binary" >&2
  exit 1
fi

echo "built: $binary"
if cmp -s "$binary" /opt/homebrew/bin/tensorfold-native 2>/dev/null; then
  echo "warning: binary is identical to the Homebrew install (unexpected)" >&2
else
  echo "ok: separate from /opt/homebrew/bin/tensorfold-native"
fi

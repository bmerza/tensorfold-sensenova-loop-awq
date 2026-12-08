#!/usr/bin/env bash
# Serve the corrected SenseNova-Loop checkpoint with the patched TensorFold binary.
#
# Required:
#   MODEL=/path/to/SenseNova-Loop-9B-AWQ-tf
#   TENSORFOLD_BIN=/path/to/TensorFold-1.3.7/zig-out/native/bin/tensorfold-native
#
# Optional:
#   NAME=sense-nova  CONTEXT=4096  PARALLEL=1  TF_Q27_KV_GROW=2048
#
# Extra arguments are passed to `tensorfold-native serve`.
set -euo pipefail

: "${MODEL:?set MODEL to the corrected -tf checkpoint directory}"
: "${TENSORFOLD_BIN:?set TENSORFOLD_BIN to the patched tensorfold-native binary}"

NAME=${NAME:-sense-nova}
CONTEXT=${CONTEXT:-4096}
PARALLEL=${PARALLEL:-1}
TF_Q27_KV_GROW=${TF_Q27_KV_GROW:-2048}
export TF_Q27_KV_GROW

if [[ ! -d "$MODEL" ]]; then
  echo "error: MODEL is not a directory: $MODEL" >&2
  exit 2
fi
if [[ ! -x "$TENSORFOLD_BIN" ]]; then
  echo "error: TENSORFOLD_BIN is not executable: $TENSORFOLD_BIN" >&2
  exit 2
fi

exec "$TENSORFOLD_BIN" serve "$MODEL" \
  --name "$NAME" \
  --context "$CONTEXT" \
  --parallel "$PARALLEL" \
  --no-thinking \
  --no-drafts \
  "$@"

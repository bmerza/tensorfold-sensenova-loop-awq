#!/usr/bin/env bash
# Smoke-test the OpenAI-compatible endpoint.
#
#   scripts/test-chat.sh [model-name] [base-url]
#
# Defaults: sense-nova  http://127.0.0.1:8080
set -euo pipefail

model=${1:-sense-nova}
url=${2:-http://127.0.0.1:8080}

payload=$(printf '{"model":"%s","messages":[{"role":"user","content":"What is 17 plus 25? Answer briefly."}],"max_tokens":160,"temperature":0}' "$model")

response=$(curl -fsS "$url/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "$payload")

printf '%s\n' "$response"
if command -v python3 >/dev/null 2>&1; then
  printf '%s' "$response" | python3 -c 'import json,sys; d=json.load(sys.stdin); print("\ncontent:", d["choices"][0]["message"]["content"]); print("finish:", d["choices"][0].get("finish_reason")); print("stats:", d.get("tensorfold"))'
fi

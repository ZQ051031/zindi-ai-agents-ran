#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVER="${LLAMA_SERVER:-$ROOT/../llama.cpp/build/bin/llama-server}"
MODEL="${QWEN_GGUF:-$ROOT/../ran-models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}"
[[ -x "$SERVER" ]] || { printf 'llama-server is not executable: %s\n' "$SERVER" >&2; exit 1; }
[[ -r "$MODEL" ]] || { printf 'Qwen GGUF is not readable: %s\n' "$MODEL" >&2; exit 1; }

exec "$SERVER" --model "$MODEL" --alias Qwen/Qwen3.6-35B-A3B \
    --host 127.0.0.1 --port "${QWEN_PORT:-8000}" --threads "${QWEN_THREADS:-8}" \
    --ctx-size "${QWEN_CONTEXT:-16384}" --parallel 1 --n-gpu-layers 0 --jinja \
    --reasoning off --no-reasoning-preserve

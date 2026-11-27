#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OFFICIAL="${RAN_OFFICIAL_DIR:?Set RAN_OFFICIAL_DIR to the official participant resources directory}"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
RUNNER="$OFFICIAL/run_problems.py"
PORT="${QWEN_PORT:-8000}"
[[ "$PORT" =~ ^[0-9]{1,5}$ ]] || { echo 'QWEN_PORT must be a numeric port.' >&2; exit 1; }
MODEL_URL="http://127.0.0.1:$PORT/v1"
MODEL="Qwen/Qwen3.6-35B-A3B"
AGENT="ran_agent.challenge.giulia_agent:GiuliaAgent"
[[ -f "$RUNNER" && -f "$OFFICIAL/agent.py" ]] || {
    echo 'Download the official participant resources before running Stage 1.' >&2
    exit 1
}
: "${GIULIA_API_KEY:?Set the assigned Giulia API key in the environment}"
unset MODEL_API_KEY
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

resume=false
output=submission.csv
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
    case "${args[i]}" in
        --m*|--a*)
            echo 'This wrapper fixes the model, endpoint, and agent for quota-safe execution.' >&2
            exit 1 ;;
        --resume) resume=true ;;
        --output) output="${args[i+1]:?Missing --output filename}"; i=$((i + 1)) ;;
        --output=*) output="${args[i]#*=}" ;;
        --res*|--out*)
            echo 'Use the full --resume and --output options.' >&2
            exit 1 ;;
    esac
done

if $resume; then
    "$PYTHON" - "$output" "$MODEL_URL" "$MODEL" "$AGENT" <<'PY'
import json
from pathlib import Path
import sys

output = Path(sys.argv[1])
settings = output.with_name(f"{output.stem}_run") / "run.json"
try:
    saved = json.loads(settings.read_text())
except (OSError, ValueError) as exc:
    raise SystemExit(f"Cannot validate resume settings: {exc}")
if [saved.get(key) for key in ("model_url", "model", "agent")] != sys.argv[2:]:
    raise SystemExit("Only runs saved with this wrapper's local model and agent can be resumed.")
PY
    exec "$PYTHON" "$RUNNER" "$@"
fi
exec "$PYTHON" "$RUNNER" --model-url "$MODEL_URL" --model "$MODEL" --agent "$AGENT" "$@"

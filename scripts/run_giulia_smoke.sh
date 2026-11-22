#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export GIULIA_ROOT="${GIULIA_ROOT:-$ROOT/third_party/OpenGiuliaSLS}"
export SHADOWING_FILES="${SHADOWING_FILES:-$ROOT/third_party/shadowing}"
if [[ -z "${GIULIA_PYTHON:-}" && -x "$ROOT/third_party/giulia-venv/bin/python" ]]; then
    export GIULIA_PYTHON="$ROOT/third_party/giulia-venv/bin/python"
fi
cd "$ROOT"
"$ROOT/.venv/bin/python" - <<'PY'
import json
from ran_agent.sim import make_backend
backend = make_backend({"backend": "giulia", "model": "3GPPTR38_901_5G", "seed": 0})
baseline = backend.simulate({})
shutdown = backend.simulate({"cell_0": {"status": "carrier_shutdown"}})
assert shutdown["network"]["total_power_kW"] < baseline["network"]["total_power_kW"]
print(json.dumps({"baseline": baseline["network"], "cell_0_shutdown": shutdown["network"]}, indent=2))
PY

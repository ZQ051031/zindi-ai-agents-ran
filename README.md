# RAN agent development core

Preparation for the [Zindi AI Agents for RAN Challenge](https://zindi.africa/competitions/ai-agents-for-ran-challenge)
(ITU x Huawei x GSMA). Competition window: **Nov 27, 2026–Feb 6, 2027**.
The required base model is **Qwen/Qwen3.6-35B-A3B** on Hugging Face.
Nothing in this repository registers, logs in to, or submits directly to Zindi.

Python >=3.10. Install with `uv venv --python python3.10 .venv` then
`uv pip install --python .venv/bin/python -e '.[test]'`. Activate `.venv` before
using `ran-agent`. Run `pytest -q` and
`ran-agent eval --tasks tasks/examples --model baseline --out results/`.
Single task: `ran-agent run --task tasks/examples/fault-11.json --model baseline`.

`--model openai` uses **Qwen/Qwen3.6-35B-A3B**. Set `OPENAI_BASE_URL`
and optionally `OPENAI_API_KEY` for local vLLM/SGLang/llama.cpp, or `HF_TOKEN`
for the default HF router `https://router.huggingface.co/v1`. Actual availability
and tool support depend on the server. Credentials are not recorded in traces.
No network LLM integration was required for the offline test suite.

The NumPy simulator is a deterministic, uncalibrated tests/dev surrogate, NOT
Giulia. It uses fixed 570 UEs, 19 sites/57 sectors, 500 m ISD, fixed shadowing,
UMa-like pathloss and sector attenuation, full-buffer interference, capped
Shannon rates and equal PRB sharing. PRB usage is a load proxy. Baseline observations
and simulation reports expose effects, while list_cells only returns nominal
configuration. Giulia is imported lazily from `ran_agent.sim.giulia`.

Tools are the permission/budget boundary, not a Python sandbox. A failed backend
trial costs budget once accepted for execution; invalid input does not. Baseline
policies use the same public tools and make no external LLM calls. Fault policy
detects outages from observed status and otherwise heuristically selects low
throughput cells as power drops; it is deliberately not a universal fault solver.

Development evaluation saves per-task traces, JSON metrics and Markdown.
Reasoning scores are structural heuristics, not official judging. The local
simulator and provisional `ran_agent/official.py` adapter are not used for Stage 1.

## Giulia setup and execution

CPU execution works (~14 seconds per simulation on the verified machine); a GPU
is recommended for larger evaluations. This worker currently requests CPU mode.
Giulia has a separate Python 3.11 environment so its scientific dependencies do
not expand the lightweight Python 3.10 agent dependencies.

```sh
./scripts/setup_giulia.sh
# Export the three paths printed by setup; defaults are:
export GIULIA_ROOT="$PWD/third_party/OpenGiuliaSLS"
export SHADOWING_FILES="$PWD/third_party/shadowing"
export GIULIA_PYTHON="$PWD/third_party/giulia-venv/bin/python"
./scripts/run_giulia_smoke.sh
.venv/bin/pytest -q -m 'not giulia'
.venv/bin/pytest -q -m giulia
.venv/bin/ran-agent eval --tasks tasks/giulia --model baseline --out results/giulia
```

Setup pins OpenGiuliaSLS to `f2b4701ac1b205055d375f43f87c8144cf4df237`,
creates a uv Python 3.11 venv and installs direct dependencies matching the
verified `~/giulia-venv`. Its pyproject refers to a missing `requirements.txt`,
so setup uses its installer dependency list instead of installing the project.
Heavy Sionna/PyTorch dependencies may require substantial disk/download space.
Setup uses `UV` to override the default `~/.local/bin/uv` executable.

Official shadowing maps must be obtained from UPV (their downloader needs the UPV
network/VPN). Point `SHADOWING_FILES` at those maps **before** setup to reuse them.
Otherwise setup generates synthetic maps with `generate_shadowing_maps.py`;
existing files are never overwritten. Synthetic maps are statistically similar,
not numerically identical to official maps. Do not mix map sources for benchmark
comparisons. Results depend on map source, simulator commit, seed and hardware.

Verified seed-0 `3GPPTR38_901_5G` reference values using the synthetic maps:

| Configuration | Power (kW) | Mean UE throughput (Mbps) |
|---|---:|---:|
| Baseline | 27.4466 | 169.512 |
| cell_0 outage | 27.2877 | 167.906 |

The outage example uses those numbers with 2% relative tolerance; regenerate
references if using official maps or a different simulator version. Grading
optimisation tasks performs additional fresh simulations outside the agent budget.

`GiuliaBackend` requires valid `GIULIA_ROOT` and `SHADOWING_FILES` directories.
It starts one worker per simulation and caches a nominal describe-only call.
`GIULIA_PYTHON` selects the interpreter, otherwise `~/giulia-venv/bin/python` is
used if present, falling back to the running interpreter. Worker stderr is
captured and reported on failure. Empty-cell SINR is mapped to -120 dB.
Candidate sites are supported: the worker initially sleeps their cells and
explicit status changes can activate them. The adapter mirrors that state in
describe-only configs, which precede the worker's candidate-site initialisation.

Both backends apply hidden faults **after** the agent's requested changes, so
commands cannot override an injected fault (e.g. a power drop is relative to the
commanded power).

## Stage 1: GiuliaAPI

Download the gated [participant resources](https://huggingface.co/datasets/netop/AI-Agents-for-RAN-Challenge)
into a separate directory and install their requirements into the agent's
Python environment. Set `RAN_OFFICIAL_DIR` to that directory and
`GIULIA_API_KEY` to the assigned key in your environment. Do not put keys in
files or use paid quota/overage. Check the included Giulia allowance before
running the demo or all problems; both use the same allowance.

For local CPU inference, build [llama.cpp](https://github.com/ggml-org/llama.cpp)
with the `llama-server` target and download the public
[Qwen3.6-35B-A3B UD-Q4_K_M GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF).
Supply the paths to `LLAMA_SERVER` and `QWEN_GGUF` (the launcher defaults to
sibling `llama.cpp` and `ran-models` directories). The GGUF alone is roughly
22 GB. The launcher exposes local OpenAI-compatible chat completions with
tool calling enabled. Use the same `QWEN_PORT` for both scripts if changing the
default of 8000.

```sh
./scripts/start_local_qwen.sh
# In a separate terminal:
mkdir -p results
./scripts/run_stage1.sh --demo --output results/demo.csv
./scripts/run_stage1.sh --problems C01 --output results/trial.csv
./scripts/run_stage1.sh --output results/submission.csv
.venv/bin/python "$RAN_OFFICIAL_DIR/trace_contract.py" results/submission.csv
```

Inspect the demo and trial traces before spending quota on the full run. The
official runner saves settings and conversations in
`results/submission_run/`. The submission uses the official template's
`ID,Value` columns and 144 rows, including one trace per problem. Do not submit
demo or subset files. Only the participant uploads the final CSV.

`ran_agent.challenge.giulia_agent:GiuliaAgent` is the reusable challenge agent.
It discovers workspace tools from GiuliaAPI and records each call before sending
it. The official runner manages workspace creation and cleanup. If that runner
is unavailable but you already have assigned workspaces, the fallback
`python -m ran_agent.challenge.run --help` runs against a problem file, sample
CSV and a JSON mapping of problem IDs to workspace IDs; it does not create,
delete or share workspaces. Use the organizer's validator and official runner
for the final submission.

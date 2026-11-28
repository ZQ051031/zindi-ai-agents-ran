import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread

import pytest

from ran_agent.challenge.contract import requested_fields, run_budget, validate_trace
from ran_agent.challenge.giulia_agent import GiuliaAgent
from ran_agent.challenge.submission import write_submission


GIULIA_KEY = "mock-giulia-credential"
MODEL_KEY = "mock-model-credential"


@pytest.fixture
def services():
    responses = []
    events = []
    tools = ["inspect_network", "run_simulation", "get_simulation_results"]

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, data, code=200):
            encoded = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def giulia_auth(self):
            assert self.headers["X-API-Key"] == GIULIA_KEY
            assert self.headers["X-Workspace-ID"] == "workspace-1"
            assert not self.headers.get("Authorization")

        def do_GET(self):
            assert self.path == "/api/tools/openai"
            self.giulia_auth()
            self.send_json({"tools": [
                {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
                for name in tools
            ]})

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/v1/chat/completions":
                assert self.headers["Authorization"] == f"Bearer {MODEL_KEY}"
                assert not self.headers.get("X-API-Key")
                assert data["chat_template_kwargs"] == {"enable_thinking": False}
                assert data["tool_choice"] == (
                    "auto" if any(event[0] == "/api/inspect_network" for event in events) else "required"
                )
                events.append(("model", data["messages"]))
                next_message = responses.pop(0)
                if callable(next_message):
                    next_message = next_message()
                self.send_json({"choices": [{"message": next_message}]})
            elif self.path.removeprefix("/api/") in tools:
                self.giulia_auth()
                events.append((self.path, data))
                if self.path == "/api/inspect_network":
                    self.send_json({"scenario": "UMa", "echoed_key": GIULIA_KEY})
                elif data.get("quota_test"):
                    self.send_json({"error": "included quota exhausted"}, code=429)
                elif data.get("ack_only"):
                    self.send_json({"status": "completed", "sim_id": "a"})
                else:
                    self.send_json({"status": "completed", "mean_throughput_Mbps": 7.597})
            else:
                self.send_json({"error": "unexpected path"}, code=404)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        agent = GiuliaAgent("Qwen/Qwen3.6-35B-A3B", f"{url}/v1", MODEL_KEY)
        task = {"id": "C01", "prompt": "Run baseline. Simulation budget: 1.\nOutput fields: `mean_Mbps`",
                "timeout_s": 6, "giulia": {"url": url, "api_key": GIULIA_KEY, "workspace_id": "workspace-1"}}
        try:
            yield agent, task, responses, events
        finally:
            server.shutdown()
            thread.join()


def call(name, arguments="{}", call_id="call_model"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def test_agent_grounding_repair_budget_and_csv(services, tmp_path):
    agent, task, responses, events = services
    responses.extend([
        {"content": '{"mean_Mbps":999}'},
        {"content": "<think>private</think><tool_call>bad</tool_call>"},
        {"tool_calls": [call("inspect_network", "{malformed"), call("../other", call_id="other")]},
        {"content": "<tool_call><function=inspect_network></function></tool_call>"},
        {"tool_calls": [call("run_simulation", '{"sim_id":"a"}'), call("run_simulation", '{"sim_id":"b"}')]},
        {"content": '{"wrong":7.597}'},
        {"content": '```json\n{"mean_Mbps":7.597}\n```', "reasoning_content": MODEL_KEY},
    ])
    result = agent.run(task)
    assert result["status"] == "completed"
    assert json.loads(result["final_answer"]) == {"mean_Mbps": 7.597}
    assert result["conversation"] is agent.conversation
    validate_trace(agent.conversation)
    assert [event for event in events if event[0] != "model"] == [
        ("/api/inspect_network", {}), ("/api/run_simulation", {"sim_id": "a"}),
    ]
    trace = json.dumps(agent.conversation)
    assert GIULIA_KEY not in trace and MODEL_KEY not in trace and "private" not in trace
    assert "{malformed" in trace and "No verified simulation budget remains" in trace
    assert "Collect successful Giulia observations" in trace and "exactly these fields" in trace

    sample = tmp_path / "sample.csv"
    output = tmp_path / "submission.csv"
    row_ids = ["C01_mean_Mbps", "C01_status", "C02_mean_Mbps", "C02_status", "C01_trace", "C02_trace"]
    sample.write_text("ID,Value\n" + "".join(f"{row_id},\n" for row_id in row_ids))
    assert write_submission(sample, output, {"C01": result}) == {"C01"}
    with output.open(newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == ["ID", "Value"]
        rows = {row["ID"]: row["Value"] for row in reader}
    assert list(rows) == row_ids
    assert rows["C01_mean_Mbps"] == "7.597"
    assert rows["C01_status"] == "ANSWERED"
    assert rows["C02_mean_Mbps"] == rows["C02_status"] == ""
    assert json.loads(rows["C01_trace"]) == {"id": "C01", "conversation": agent.conversation}
    assert json.loads(rows["C02_trace"]) == {"id": "C02", "conversation": []}


def test_kill_during_model_request_prevents_tool_dispatch(services):
    agent, task, responses, events = services

    def cancel():
        agent.kill()
        return {"tool_calls": [call("run_simulation")]}

    responses.append(cancel)
    result = agent.run(task)
    assert result["status"] == "killed"
    assert [event[0] for event in events] == ["model"]
    assert result["conversation"][-1]["content"] == task["prompt"]
    validate_trace(result["conversation"], complete=False)


def test_simulation_answer_rejects_configuration_only_evidence(services):
    agent, task, responses, events = services
    responses.extend([
        {"tool_calls": [call("inspect_network")]},
        {"content": '{"mean_Mbps":999}'},
        {"tool_calls": [call("run_simulation")]},
        {"content": '{"mean_Mbps":7.597}'},
    ])
    result = agent.run(task)
    assert result["status"] == "completed"
    assert json.loads(result["final_answer"]) == {"mean_Mbps": 7.597}
    assert any(event[0] == "/api/run_simulation" for event in events)


def test_simulation_acknowledgement_requires_a_result_read(services):
    agent, task, responses, events = services
    responses.extend([
        {"tool_calls": [call("inspect_network"), call("run_simulation", '{"ack_only":true}')]},
        {"content": '{"mean_Mbps":999}'},
        {"tool_calls": [call("get_simulation_results", '{"sim_id":"a"}')]},
        {"content": '{"mean_Mbps":7.597}'},
    ])
    result = agent.run(task)
    assert result["status"] == "completed"
    assert json.loads(result["final_answer"]) == {"mean_Mbps": 7.597}
    assert ("/api/get_simulation_results", {"sim_id": "a"}) in events


@pytest.mark.parametrize(
    ("prompt", "answer"),
    [
        ("Report the scenario. Simulation budget: 0.", {"scenario": "UMa"}),
        ("Run baseline. Simulation budget: 1.", {"status": "NOT_SOLVABLE"}),
    ],
)
def test_simulation_not_required_for_zero_budget_or_not_solvable(services, prompt, answer):
    agent, task, responses, events = services
    task["prompt"] = prompt + "\nOutput fields: `scenario`"
    responses.extend([{"tool_calls": [call("inspect_network")]}, {"content": json.dumps(answer)}])
    result = agent.run(task)
    assert result["status"] == "completed"
    assert json.loads(result["final_answer"]) == answer
    assert not any(event[0] == "/api/run_simulation" for event in events)


@pytest.mark.parametrize(
    ("prompt", "field"),
    [
        ("Objective: Optimize coverage by choosing a configured site.\nSimulation budget: 2 runs.", "site_id"),
        ("Run up to 2 simulations to identify the best site.", "site_id"),
        ("Objective: Identify the best site.\nConstraints: Perform a simulation before answering.\n"
         "Simulation budget: 1 run.", "site_id"),
        ("Perform a simulation to identify the best site.\nSimulation budget: 1 run.", "site_id"),
        ("Report the configured baseline transmit power.\nSimulation budget: 1 run.", "baseline_tx_power_dBm"),
        ("What is the configured network scenario? Simulation budget: 1.", "scenario"),
        ("What is the configured network scenario? Simulation budget: 1 run.", "scenario"),
        ("If there are no simulations, run the baseline. Simulation budget: 1.", "mean_Mbps"),
    ],
)
def test_positive_budget_requires_simulation_for_every_prompt(services, prompt, field):
    agent, task, responses, events = services
    task["prompt"] = prompt + f"\nOutput fields: `{field}`"
    assert run_budget(task) in (1, 2)
    answer = {field: 7}
    responses.extend([
        {"tool_calls": [call("inspect_network")]},
        {"content": json.dumps({field: 999})},
        {"tool_calls": [call("run_simulation")]},
        {"content": json.dumps(answer)},
    ])
    result = agent.run(task)
    assert result["status"] == "completed"
    assert json.loads(result["final_answer"]) == answer
    assert ("/api/run_simulation", {}) in events
    assert {"role": "user", "content": "Collect a successful Giulia simulation result before answering."} in result["conversation"]


def test_unknown_budget_accepts_inspection_without_dispatching_new_run(services):
    agent, task, responses, events = services
    task["prompt"] = "What is the configured network scenario?\nOutput fields: `scenario`"
    assert run_budget(task) is None
    responses.extend([
        {"content": '{"scenario":"unverified"}'},
        {"tool_calls": [call("run_simulation"), call("inspect_network")]},
        {"content": '{"scenario":"UMa"}'},
        {"tool_calls": [call("get_simulation_results", '{"sim_id":"a"}')]},
        {"content": '{"scenario":"UMa"}'},
    ])
    result = agent.run(task)
    assert result["status"] == "completed"
    assert json.loads(result["final_answer"]) == {"scenario": "UMa"}
    assert [event for event in events if event[0] != "model"] == [("/api/inspect_network", {})]
    assert "Collect successful Giulia observations before answering." in json.dumps(result["conversation"])


@pytest.mark.parametrize("instruction", [
    "Do not run simulations.",
    "Do not run any simulations.",
    "You must not simulate.",
    "No simulations.",
    "Report the scenario without simulating.",
    "Report the scenario without running simulations.",
])
def test_explicit_no_run_instruction_sets_zero_without_numeric_budget(services, instruction):
    agent, task, responses, events = services
    task["prompt"] = f"{instruction}\nOutput fields: `scenario`"
    assert run_budget(task) == 0
    responses.extend([
        {"tool_calls": [call("run_simulation"), call("inspect_network")]},
        {"content": '{"scenario":"UMa"}'},
    ])
    result = agent.run(task)
    assert result["status"] == "completed"
    assert json.loads(result["final_answer"]) == {"scenario": "UMa"}
    assert [event for event in events if event[0] != "model"] == [("/api/inspect_network", {})]


def test_quota_error_stops_further_requests_and_preserves_call(services):
    agent, task, responses, events = services
    responses.append({"tool_calls": [call("run_simulation", '{"quota_test":true}'), call("inspect_network")]})
    result = agent.run(task)
    assert result["status"] == "failed"
    assert "429" in result["error"]
    assert [event[0] for event in events] == ["model", "/api/run_simulation"]
    assert len(result["conversation"][-2]["tool_calls"]) == 2
    assert "included quota exhausted" in result["conversation"][-1]["content"]
    validate_trace(result["conversation"], complete=False)
    with pytest.raises(ValueError, match="Incomplete"):
        validate_trace(result["conversation"])


def test_trace_rejects_orphan_tool_reply():
    with pytest.raises(ValueError, match="Unexpected tool reply"):
        validate_trace([{"role": "tool", "tool_call_id": "missing", "content": "{}"}], complete=False)


def test_parse_task_fields_and_limit():
    task = {"prompt": "**Simulation budget (`max_runs`):** 4 runs. Use at most 3 simulations.\n"
            'Expected output:\n```json\n{"site_id": 1, "output_Mbps": 0}\n```'}
    assert run_budget(task) == 3
    assert run_budget({"prompt": "**Simulation budget (`max_runs`):** 4 runs."}) == 4
    assert run_budget({"prompt": "No simulations have been run yet. Simulation budget: 2."}) == 2
    assert run_budget({"prompt": "If there are no simulations, run the baseline."}) is None
    assert run_budget({"prompt": "Do not run simulations. Simulation budget: 2."}) == 2
    assert run_budget({"prompt": "Do not run simulations.", "max_runs": 2}) == 2
    assert requested_fields(task) == ("site_id", "output_Mbps")
    assert run_budget({**task, "max_runs": 2}) == 2
    assert requested_fields({**task, "output_fields": ["other"]}) == ("other",)

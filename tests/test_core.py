import copy
import csv
import json
import time
from pathlib import Path
import pytest
from ran_agent.sim import make_backend
from ran_agent.tasks import load_task, load_tasks
from ran_agent.tasks.graders import grade
from ran_agent.tools import TaskTools
from ran_agent.llm import ScriptedModel, parse_message, OpenAICompatibleModel, DEFAULT_MODEL
from ran_agent.agent import RANAgent
from ran_agent.baselines import run_baseline
from ran_agent.eval import evaluate, reasoning_score
from ran_agent.official import load_official, write_submission

EXAMPLES = Path(__file__).resolve().parents[1]/"tasks/examples"


def task(name="fault-11"):
    return load_task(EXAMPLES/f"{name}.json")


def call(name, arguments):
    return {"tool_calls": [{"id": "c", "function": {"name": name, "arguments": json.dumps(arguments)}}]}


def test_surrogate_determinism_and_speed():
    start = time.perf_counter()
    a, b = make_backend({"seed": 1}), make_backend({"seed": 1})
    assert a.simulate({}) == b.simulate({})
    assert time.perf_counter()-start < 1
    assert a.simulate({}) != make_backend({"seed": 2}).simulate({})
    assert len(a.cells()) == 57
    assert len({c["site"] for c in a.cells()}) == 19
    assert a.simulate({})["network"]["num_ues"] == 570


def test_shutdown_physics_and_no_mutation():
    b = make_backend({"seed": 11})
    before = b.simulate({})
    after = b.simulate({"cell_0": {"status": "carrier_shutdown"}})
    assert after["network"]["total_power_kW"] < before["network"]["total_power_kW"]
    assert after["cells"]["cell_0"]["ues"] == 0
    assert sum(c["ues"] for c in after["cells"].values()) == 570
    assert any(after["cells"][f"cell_{i}"]["ues"] > before["cells"][f"cell_{i}"]["ues"] for i in range(1, 21))
    assert b.simulate({}) == before
    nominal = b.cells()
    nominal[0]["tx_power_dBm"] = 0
    assert b.cells()[0]["tx_power_dBm"] == 43


def test_power_tilt_faults_and_empty_network():
    b = make_backend({"seed": 4})
    base = b.simulate({})
    low = b.simulate({c["name"]: {"tx_power_dBm": 10} for c in b.cells()})
    assert low["network"]["total_power_kW"] < base["network"]["total_power_kW"]
    assert low["network"]["mean_ue_throughput_Mbps"] < base["network"]["mean_ue_throughput_Mbps"]
    assert b.simulate({"cell_0": {"tilt_deg": 30}}) != base
    for kind in ["outage", "power_drop", "tilt_misconfig"]:
        faulty = make_backend({"seed": 4, "faults": [{"cell": "cell_0", "type": kind, "value": 25}]})
        assert faulty.cells() == b.cells()
        assert faulty.simulate({}) != base
    off = b.simulate({c["name"]: {"status": "carrier_shutdown"} for c in b.cells()})
    assert off["network"]["coverage_ratio"] == 0
    assert off["network"]["mean_ue_throughput_Mbps"] == 0
    assert all(c["ues"] == 0 for c in off["cells"].values())


@pytest.mark.parametrize("changes", [{"absent": {}}, {"cell_0": {"power": 10}}, {"cell_0": {"tx_power_dBm": 100}}, {"cell_0": {"tilt_deg": -11}}, {"cell_0": {"status": "off"}}, {"cell_0": {"tilt_deg": float("nan")}}, {"cell_0": {"tilt_deg": True}}, []])
def test_invalid_simulator_changes(changes):
    with pytest.raises(ValueError):
        make_backend({}).simulate(changes)


def test_budget_permissions_cache_and_comparison():
    t = task("outage-11")
    t.sim_budget = 1
    tools = TaskTools(t, make_backend(t.scenario))
    public = tools.call("get_task", {})
    assert all(k not in public for k in ("scenario", "ground_truth", "grader"))
    assert "error" in tools.call("run_simulation", {"changes": {"cell_1": {"status": "carrier_shutdown"}}})
    assert "error" in tools.call("run_simulation", {"changes": {"cell_0": {"tilt_deg": 9}}})
    assert tools.used == 0
    baseline = tools.call("get_baseline_kpis", {})
    baseline["network"]["coverage_ratio"] = -1
    assert tools.call("get_baseline_kpis", {})["network"]["coverage_ratio"] > 0
    assert tools.used == 0
    result = tools.call("run_simulation", {"changes": {}})
    assert result["id"] == "sim_1"
    assert all(v == 0 for v in tools.call("compare_kpis", {"a": "baseline", "b": "sim_1"}).values())
    assert "exhausted" in tools.call("run_simulation", {"changes": {}})["error"]
    assert "error" in tools.call("compare_kpis", {"a": "missing", "b": "baseline"})
    assert "error" in tools.call("no_tool", {})
    assert "error" in tools.call("get_cell_config", {"cell": "missing"})
    assert tools.call("get_cell_config", {"cell": "cell_0"})["name"] == "cell_0"
    assert len(tools.specs()) == 7


@pytest.mark.parametrize("native", [True, False])
def test_tool_call_parsing(native):
    function = {"name": "list_cells", "arguments": {}}
    message = {"content": '<think>private thought</think>'+('' if native else '<tool_call>'+json.dumps(function)+'</tool_call>')}
    if native:
        message["tool_calls"] = [{"id": "native", "function": function}]
    result = parse_message(message, {"total_tokens": 5})
    assert result.reasoning == "private thought"
    assert "think" not in result.content
    assert json.loads(result.tool_calls[0]["function"]["arguments"]) == {}
    assert result.usage["total_tokens"] == 5
    assert not parse_message({"content": "<tool_call>bad json</tool_call>"}).tool_calls


def test_transport(monkeypatch):
    def post(url, **kwargs):
        assert url == "http://local/v1/chat/completions"
        assert kwargs["json"]["model"] == DEFAULT_MODEL
        assert kwargs["headers"] == {"Authorization": "Bearer test"}
        class Response:
            def raise_for_status(self):
                pass
            def json(self):
                return {"choices": [{"message": {"content": "ok"}}]}
        return Response()
    monkeypatch.setattr("ran_agent.llm.requests.post", post)
    assert OpenAICompatibleModel("http://local/v1/", "test").chat([], []).content == "ok"


def test_agent_invalid_answer_retry_and_trace(tmp_path):
    responses = [{"content": json.dumps({"hypotheses": ["outage"], "experiments": ["baseline"], "stop_criteria": "identified"})},
                 call("get_baseline_kpis", {}), call("submit_answer", {"answer": {}}),
                 call("submit_answer", {"answer": {"cell": "cell_0", "fault_type": "outage"}})]
    path = tmp_path/"trace.json"
    result = RANAgent(ScriptedModel(responses)).run(task(), path)
    assert grade(task(), result["answer"])["score"] == 1
    trace = json.loads(path.read_text())
    assert trace["steps"] == 3
    assert trace["simulations_used"] == 0
    assert "validation_errors" in trace["tool_calls"][1]["result"]
    assert trace["plan"]["hypotheses"]


def test_agent_max_steps_and_malformed_arguments():
    responses = [{"content": "not a plan"}, {"tool_calls": [{"id": "x", "function": {"name": "list_cells", "arguments": "{"}}]}]
    result = RANAgent(ScriptedModel(responses), max_steps=1).run(task())
    assert result["answer"] is None
    assert "error" in result["trace"]["tool_calls"][0]["result"]
    assert reasoning_score(result["trace"], None)["invalid_tool_call_rate"] == 1


@pytest.mark.parametrize("t", load_tasks(EXAMPLES), ids=lambda t: t.id)
def test_every_example_baseline_and_graders(t):
    result = run_baseline(t)
    assert grade(t, result["answer"])["score"] > 0
    assert result["trace"]["simulations_used"] <= t.sim_budget
    assert grade(t, {})["score"] == 0
    if t.family == "outage_impact":
        backend = make_backend(t.scenario)
        actual = backend.simulate({"cell_0": {"status": "carrier_shutdown"}})["network"]
        for key, value in t.ground_truth.items():
            assert actual[key] == pytest.approx(value, rel=1e-12)
        wrong = {k: v*2 for k, v in t.ground_truth.items()}
        assert grade(t, wrong)["score"] == 0
    elif t.family == "fault_diagnosis":
        assert grade(t, {"cell": "cell_55", "fault_type": "outage"})["score"] == 0
    else:
        assert grade(t, {"changes": {"missing": {"status": "active"}}})["score"] == 0
        assert grade(t, {"changes": {"cell_0": None}})["score"] == 0
        strict = copy.deepcopy(t)
        strict.constraints = {"total_power_kW": {"max": 0}}
        assert grade(strict, result["answer"])["score"] == 0


def test_reports_and_empty_eval(tmp_path):
    markdown = evaluate([task()], out=tmp_path)
    assert "fault-11" in markdown
    report = json.loads((tmp_path/"report.json").read_text())
    assert report["aggregate"]["mean_accuracy"] == 1
    assert (tmp_path/"trace_0000.json").exists()
    assert (tmp_path/"report.md").read_text() == markdown
    assert "Tasks: 0" in evaluate([], out=tmp_path/"empty")


def test_yaml_and_official_adapter(tmp_path):
    import yaml
    from dataclasses import asdict
    data = asdict(task())
    path = tmp_path/"task.yaml"
    path.write_text(yaml.safe_dump(data))
    assert load_task(path).id == "fault-11"
    data["answer_format"] = data.pop("answer_schema")
    path = tmp_path/"official.json"
    path.write_text(json.dumps([data]))
    assert load_official(path)[0].id == "fault-11"
    path = tmp_path/"official.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data))
        writer.writeheader()
        writer.writerow({k: json.dumps(v) if isinstance(v, dict) else v for k, v in data.items()})
    assert load_official(path)[0].scenario == data["scenario"]
    path = tmp_path/"submission.csv"
    write_submission(path, {"fault-11": {"cell": "cell_0"}})
    with path.open() as handle:
        row = list(csv.DictReader(handle))[0]
    assert json.loads(row["answer"]) == {"cell": "cell_0"}

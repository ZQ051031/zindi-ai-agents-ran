"""Adapter contract without importing Giulia or starting a heavy subprocess."""
import json
from types import SimpleNamespace
import subprocess

import pytest

from ran_agent.sim import make_backend
from ran_agent.sim.giulia import GiuliaBackend


@pytest.fixture
def environment(monkeypatch, tmp_path):
    monkeypatch.setenv("GIULIA_ROOT", str(tmp_path))
    monkeypatch.setenv("SHADOWING_FILES", str(tmp_path))
    monkeypatch.setenv("GIULIA_PYTHON", "/custom/python")


@pytest.mark.parametrize("missing", ["GIULIA_ROOT", "SHADOWING_FILES"])
def test_environment_errors(environment, monkeypatch, missing):
    monkeypatch.delenv(missing)
    with pytest.raises(ValueError, match=missing):
        GiuliaBackend({})
    monkeypatch.setenv(missing, "/path/does/not/exist")
    with pytest.raises(ValueError, match=missing):
        GiuliaBackend({})


def test_subprocess_requests_caching_and_candidate_config(environment, monkeypatch):
    calls = []
    def run(command, **kwargs):
        assert command[0] == "/custom/python"
        assert command[1].endswith("giulia_worker.py")
        assert kwargs["env"]["GIULIA_ROOT"]
        assert kwargs["env"]["SHADOWING_FILES"]
        assert kwargs["timeout"] == 300
        request = json.loads(kwargs["input"])
        calls.append(request)
        config = [{"name": "cell_0", "site": 0, "status": "active", "tx_power_dBm": 43, "tilt_deg": 6}]
        result = {"cells": config} if request.get("describe_only") else {
            "network": {"total_power_kW": 1}, "cells": {"cell_0": {"mean_sinr_dB": None}}, "config": config, "meta": {}}
        return SimpleNamespace(returncode=0, stdout=json.dumps(result), stderr="")
    monkeypatch.setattr("ran_agent.sim.giulia.subprocess.run", run)
    backend = make_backend({"backend": "giulia", "seed": 7, "candidate_sites": [0], "faults": [{"cell": "cell_0", "type": "outage"}]})
    nominal = backend.cells()
    assert nominal[0]["status"] == "carrier_shutdown"
    nominal[0]["status"] = "active"
    assert backend.cells()[0]["status"] == "carrier_shutdown"
    assert len(calls) == 1
    changes = {"cell_0": {"status": "active"}}
    result = backend.simulate(changes)
    assert result == {"network": {"total_power_kW": 1}, "cells": {"cell_0": {"mean_sinr_dB": -120}}}
    assert calls[-1]["changes"] == changes
    assert calls[-1]["seed"] == 7
    assert calls[-1]["faults"][0]["type"] == "outage"
    assert calls[-1]["candidate_sites"] == [0]
    with pytest.raises(ValueError):
        backend.simulate({"missing": {}})
    assert len(calls) == 2
    backend.simulate({})
    assert len(calls) == 3


@pytest.mark.parametrize("mode", ["exit", "json", "timeout", "missing_python"])
def test_worker_errors(environment, monkeypatch, mode):
    def run(*args, **kwargs):
        if mode == "timeout":
            raise subprocess.TimeoutExpired("worker", 300)
        if mode == "missing_python":
            raise FileNotFoundError("python missing")
        return SimpleNamespace(returncode=1 if mode == "exit" else 0, stdout="not JSON", stderr="worker failure")
    monkeypatch.setattr("ran_agent.sim.giulia.subprocess.run", run)
    with pytest.raises(RuntimeError, match="Giulia worker"):
        GiuliaBackend({}).cells()

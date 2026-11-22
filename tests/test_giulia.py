"""Opt-in real simulator checks; allow ~one minute on CPU."""
from pathlib import Path

import pytest

from ran_agent.baselines import run_baseline
from ran_agent.sim import make_backend
from ran_agent.tasks import load_task
from ran_agent.tasks.graders import grade

pytestmark = pytest.mark.giulia


def test_shutdown_lowers_network_power():
    backend = make_backend({"backend": "giulia", "model": "3GPPTR38_901_5G", "seed": 0})
    nominal = backend.cells()
    baseline = backend.simulate({})
    shutdown = backend.simulate({"cell_0": {"status": "carrier_shutdown"}})
    assert shutdown["network"]["total_power_kW"] < baseline["network"]["total_power_kW"]
    assert shutdown["cells"]["cell_0"]["status"] == "carrier_shutdown"
    assert backend.cells() == nominal
    assert len(nominal) == 57


def test_baseline_solves_giulia_fault_task():
    path = Path(__file__).resolve().parents[1]/"tasks/giulia/fault-outage.json"
    task = load_task(path)
    result = run_baseline(task)
    assert grade(task, result["answer"])["score"] > 0
    assert result["trace"]["simulations_used"] <= task.sim_budget

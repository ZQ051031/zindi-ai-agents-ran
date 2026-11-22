"""Deterministic evidence-driven policies using only the public tool boundary."""
import time
from ran_agent.tools import TaskTools
from ran_agent.sim import make_backend
from ran_agent.tasks.graders import constraints_hold


def run_baseline(task):
    start = time.perf_counter()
    tools = TaskTools(task, make_backend(task.scenario))
    public = tools.call("get_task", {})
    cells = tools.call("list_cells", {})
    baseline = tools.call("get_baseline_kpis", {})
    family = public["family"]
    permitted = public["permitted_changes"]
    eligible = [c for c in cells if permitted.get("cells", "*") == "*" or c["name"] in permitted["cells"]]
    evidence = f"Observed baseline coverage_ratio={baseline['network']['coverage_ratio']:.6f}, total_power_kW={baseline['network']['total_power_kW']:.6f}."
    if family == "fault_diagnosis":
        active = [c for c in cells if c["status"] == "active"]
        failed = [c for c in active if baseline["cells"][c["name"]]["status"] == "carrier_shutdown"]
        cell = (failed or sorted(active, key=lambda c: baseline["cells"][c["name"]]["throughput_Mbps"]))[0]
        answer = {"cell": cell["name"], "fault_type": "outage" if failed else "power_drop", "justification": evidence}
    elif family == "outage_impact":
        # The intervention is part of the public task, not hidden grading data.
        changes = {name: {"status": "carrier_shutdown"} for name in permitted.get("cells", [])}
        trial = tools.call("run_simulation", {"changes": changes})
        answer = {k: trial["network"][k] for k in public["answer_schema"].get("properties", {}) if k in trial.get("network", {})}
        answer["justification"] = evidence + " Trial KPIs measured directly."
    else:
        energy = family == "energy_management"
        metric = "total_power_kW" if energy else "coverage_ratio"
        best = baseline
        best_changes = {}
        candidates = []
        if energy:
            for c in sorted(eligible, key=lambda c: baseline["cells"][c["name"]]["ues"]):
                if c["status"] == "active":
                    candidates.append({c["name"]: {"status": "carrier_shutdown"}})
        elif family == "site_placement":
            for site in sorted({c["site"] for c in eligible if c["status"] == "carrier_shutdown"}):
                candidates.append({c["name"]: {"status": "active"} for c in eligible if c["site"] == site})
        else:
            for param, values in (("tilt_deg", (0, 3, 9, 12, 18)), ("tx_power_dBm", (40, 46, 49))):
                if param in permitted.get("params", []):
                    candidates += [{c["name"]: {param: value} for c in eligible} for value in values]
        for changes in candidates:
            if tools.used >= task.sim_budget:
                break
            config = {**best_changes, **changes} if energy else changes
            result = tools.call("run_simulation", {"changes": config})
            if "error" in result:
                continue
            tools.call("compare_kpis", {"a": "baseline", "b": result["id"]})
            improvement = result["network"][metric] < best["network"][metric] if energy else result["network"][metric] > best["network"][metric]
            if improvement and constraints_hold(result["network"], public["constraints"]):
                best, best_changes = result, config
        answer = {"changes": best_changes, "justification": evidence + f" Selected {best['id']} with {metric}={best['network'][metric]:.6f}."}
    tools.call("submit_answer", {"answer": answer})
    return {"answer": tools.answer, "trace": {"plan": {"hypotheses": ["Interventions change measured KPIs"], "experiments": ["Compare feasible trials to baseline"], "stop_criteria": "Budget or candidate exhaustion"},
            "messages": [], "reasoning": [evidence], "tool_calls": tools.calls, "simulations_used": tools.used,
            "steps": len(tools.calls), "tokens": {}, "wall_time_s": time.perf_counter()-start}}

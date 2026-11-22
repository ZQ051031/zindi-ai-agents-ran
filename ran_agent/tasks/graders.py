"""Independent grading; no hidden reference data is exposed through tools."""
from jsonschema import Draft202012Validator
from ran_agent.sim import make_backend


def permitted(task, changes):
    if not isinstance(changes, dict) or any(not isinstance(v, dict) for v in changes.values()):
        raise ValueError("changes must map cell names to parameter objects")
    allowed = task.permitted_changes
    for name, params in changes.items():
        if allowed.get("cells", "*") != "*" and name not in allowed["cells"]:
            raise ValueError(f"Cell not permitted: {name}")
        if any(p not in allowed.get("params", []) for p in params):
            raise ValueError(f"Parameter not permitted for {name}")


def constraints_hold(network, constraints):
    return all(k in network and ("min" not in bounds or network[k] >= bounds["min"]) and
               ("max" not in bounds or network[k] <= bounds["max"]) for k, bounds in constraints.items())


def grade(task, answer):
    errors = list(Draft202012Validator(task.answer_schema).iter_errors(answer))
    if errors:
        return {"score": 0., "reason": errors[0].message}
    if task.family == "fault_diagnosis":
        ok = all(answer.get(k) == task.ground_truth[k] for k in ("cell", "fault_type"))
        return {"score": float(ok)}
    if task.family == "outage_impact":
        tol = task.grader.get("relative_tolerance", .05)
        checks = [abs(answer.get(k, float("inf"))-v) <= tol*max(abs(v), 1e-8) for k, v in task.ground_truth.items()]
        return {"score": sum(checks)/len(checks) if checks else 0.}
    try:
        changes = answer["changes"]
        permitted(task, changes)
        backend = make_backend(task.scenario)
        baseline = backend.simulate({})["network"]
        result = backend.simulate(changes)["network"]
        if not constraints_hold(result, task.constraints):
            return {"score": 0., "reason": "Constraints violated", "network": result}
        metric = task.grader.get("metric", "total_power_kW" if task.family == "energy_management" else "coverage_ratio")
        direction = task.grader.get("direction", "min" if task.family == "energy_management" else "max")
        delta = (result[metric]-baseline[metric]) * (-1 if direction == "min" else 1)
        score = max(0., min(1., delta/max(abs(baseline[metric])*task.grader.get("target_fraction", .1), 1e-8)))
        return {"score": score, "network": result, "baseline": baseline}
    except (ValueError, KeyError, TypeError) as exc:
        return {"score": 0., "reason": str(exc)}

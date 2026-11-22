import copy
from dataclasses import dataclass
from jsonschema import Draft202012Validator
from ran_agent.tasks.graders import permitted


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    handler: object

    def spec(self):
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


class TaskTools:
    def __init__(self, task, backend):
        self.task, self.backend = task, backend
        self.used = 0
        self.results = {}
        self.answer = None
        self.calls = []
        self.registry = {}
        definitions = [
            ("get_task", "Read objective, constraints and budget", {}, [], lambda: task.public()),
            ("list_cells", "List nominal cells (hidden faults not shown)", {}, [], backend.cells),
            ("get_cell_config", "Read nominal cell configuration", {"cell": {"type": "string"}}, ["cell"], self.cell_config),
            ("get_baseline_kpis", "Free cached baseline report, id baseline", {}, [], self.baseline),
            ("run_simulation", "Independent baseline-relative trial; costs one simulation", {"changes": {"type": "object", "additionalProperties": {"type": "object"}}}, ["changes"], self.simulate),
            ("compare_kpis", "Network KPI b minus a for saved result ids", {"a": {"type": "string"}, "b": {"type": "string"}}, ["a", "b"], self.compare),
            ("submit_answer", "Submit an answer matching answer_schema", {"answer": {}}, ["answer"], self.submit),
        ]
        for name, description, properties, required, handler in definitions:
            self.registry[name] = Tool(name, description, {"type": "object", "properties": properties, "required": required, "additionalProperties": False}, handler)

    def specs(self):
        return [t.spec() for t in self.registry.values()]

    def call(self, name, arguments):
        try:
            tool = self.registry[name]
            errors = list(Draft202012Validator(tool.parameters).iter_errors(arguments))
            if errors:
                raise ValueError(errors[0].message)
            result = tool.handler(**arguments)
        except (ValueError, KeyError, TypeError) as exc:
            result = {"error": str(exc)}
        self.calls.append({"name": name, "arguments": copy.deepcopy(arguments), "result": copy.deepcopy(result)})
        return copy.deepcopy(result)

    def cell_config(self, cell):
        for config in self.backend.cells():
            if config["name"] == cell:
                return config
        raise ValueError(f"Unknown cell: {cell}")

    def baseline(self):
        if "baseline" not in self.results:
            self.results["baseline"] = {"id": "baseline", **self.backend.simulate({})}
        return self.results["baseline"]

    def simulate(self, changes):
        if self.used >= self.task.sim_budget:
            return {"error": "Simulation budget exhausted"}
        permitted(self.task, changes)
        self.backend.validate_changes(changes)
        self.used += 1
        result = self.backend.simulate(changes)
        identity = f"sim_{self.used}"
        self.results[identity] = {"id": identity, **result}
        return self.results[identity]

    def compare(self, a, b):
        return {k: self.results[b]["network"][k]-v for k, v in self.results[a]["network"].items()}

    def submit(self, answer):
        errors = [e.message for e in Draft202012Validator(self.task.answer_schema).iter_errors(answer)]
        if errors:
            return {"error": "Invalid answer", "validation_errors": errors}
        self.answer = copy.deepcopy(answer)
        return {"accepted": True}

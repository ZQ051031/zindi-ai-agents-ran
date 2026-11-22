from dataclasses import dataclass, field
from pathlib import Path
import copy
import yaml
from jsonschema import Draft202012Validator


@dataclass
class Task:
    id: str
    family: str
    scenario: dict
    objective: str
    permitted_changes: dict
    constraints: dict
    answer_schema: dict
    sim_budget: int = 10
    ground_truth: dict = field(default_factory=dict, repr=False)
    grader: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if self.sim_budget < 0:
            raise ValueError("sim_budget must be nonnegative")
        Draft202012Validator.check_schema(self.answer_schema)

    def public(self):
        return copy.deepcopy({k: getattr(self, k) for k in ("id", "family", "objective", "permitted_changes", "constraints", "answer_schema", "sim_budget")})


def load_task(path):
    return Task(**yaml.safe_load(Path(path).read_text()))


def load_tasks(directory):
    return [load_task(p) for p in sorted(Path(directory).rglob("*")) if p.suffix.lower() in (".json", ".yaml", ".yml")]

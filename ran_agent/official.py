"""Provisional adapter, NOT an official challenge format.

Assumes one record per task, JSON-encoded nested fields in CSV, and the local
answer-schema convention. Edit FIELD_MAPPING once the Nov 27 release is known.
No official grader, metric, task fields or submission format is asserted here.
"""
import csv
import json
from pathlib import Path
from ran_agent.tasks import Task

# Keys are internal Task fields; values are assumed external field names.
FIELD_MAPPING = {"id": "id", "family": "family", "scenario": "scenario", "objective": "objective",
                 "permitted_changes": "permitted_changes", "constraints": "constraints", "answer_schema": "answer_format",
                 "sim_budget": "sim_budget"}


def load_official(path, mapping=None):
    mapping = mapping or FIELD_MAPPING
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open(newline="") as handle:
            records = list(csv.DictReader(handle))
    else:
        records = json.loads(path.read_text())
        if isinstance(records, dict):
            records = records.get("tasks", [records])
    tasks = []
    for record in records:
        fields = {key: record[value] for key, value in mapping.items() if value in record}
        for key in ("scenario", "permitted_changes", "constraints", "answer_schema"):
            if isinstance(fields.get(key), str):
                fields[key] = json.loads(fields[key])
        if "sim_budget" in fields:
            fields["sim_budget"] = int(fields["sim_budget"])
        fields["id"] = str(fields["id"])
        tasks.append(Task(**fields))
    return tasks


def write_submission(path, answers):
    """Assumed CSV format: id,answer (a compact JSON object)."""
    with Path(path).open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "answer"])
        for identity, answer in answers.items():
            writer.writerow([identity, json.dumps(answer, separators=(",", ":"))])

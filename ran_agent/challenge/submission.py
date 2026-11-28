"""Assemble documented CSV rows in the original template order."""
import csv
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .contract import parse_json, validate_answer, validate_trace


def write_submission(template, output, results, *, expected_fields=None):
    with Path(template).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["ID", "Value"]:
            raise ValueError("Expected a competition template with ID,Value columns.")
        row_ids = [row["ID"] for row in reader]
    available_rows = set(row_ids)
    if len(available_rows) != len(row_ids):
        raise ValueError("Duplicate IDs in submission template.")
    required_rows = {
        f"{identity}_{field}"
        for identity, fields in (expected_fields or {}).items()
        for field in ("status", "trace", *fields)
    }
    if missing := required_rows - available_rows:
        raise ValueError("Submission template is missing required rows: " + ", ".join(sorted(missing)))
    identities = [row_id.removesuffix("_trace") for row_id in row_ids if row_id.endswith("_trace")]
    if not identities or set(results) - set(identities):
        raise ValueError("Template does not contain a trace row for every executed problem.")
    values = {}
    completed = set()
    for identity in identities:
        prefix = f"{identity}_"
        fields = [key[len(prefix):] for key in row_ids
                  if key.startswith(prefix) and key not in (prefix + "status", prefix + "trace")]
        if prefix + "status" not in row_ids or not fields:
            raise ValueError(f"Incomplete template for {identity}.")
        result = results.get(identity, {})
        conversation = result.get("conversation", [])
        validate_trace(conversation, complete=False)
        values[prefix + "trace"] = _encode({"id": identity, "conversation": conversation})
        if result.get("status") != "completed":
            continue
        try:
            validate_trace(conversation)
            answer = parse_json(result["final_answer"])
            status = validate_answer(answer, fields)
        except (KeyError, TypeError, ValueError):
            continue
        values[prefix + "status"] = status
        if status == "ANSWERED":
            for field, value in answer.items():
                values[prefix + field] = value if isinstance(value, str) else _encode(value)
        completed.add(identity)

    output = Path(output)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", dir=output.parent, encoding="utf-8",
                                newline="", delete=False) as handle:
            temporary = Path(handle.name)
            writer = csv.writer(handle)
            writer.writerow(["ID", "Value"])
            writer.writerows((row_id, values.get(row_id, "")) for row_id in row_ids)
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return completed


def _encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))

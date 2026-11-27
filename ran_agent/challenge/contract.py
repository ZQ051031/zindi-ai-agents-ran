"""The participant README's agent result and conversation formats."""
from collections.abc import Mapping
import json
import math
import re


def parse_json(text):
    def invalid_constant(value):
        raise ValueError(f"Invalid JSON constant {value}.")

    return json.loads(text, parse_constant=invalid_constant)


def _flat_field(value):
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is list:
        return all(not isinstance(item, list) and _flat_field(item) for item in value)
    return value is None or type(value) in (bool, int, str)


def validate_answer(answer, fields=()):
    if answer == {"status": "NOT_SOLVABLE"}:
        return "NOT_SOLVABLE"
    if (not isinstance(answer, dict) or not answer or "status" in answer
            or any(not _flat_field(value) for value in answer.values())):
        raise ValueError("Return a nonempty flat JSON object of answer fields.")
    if fields and set(answer) != set(fields):
        raise ValueError("The answer must contain exactly these fields: " + ", ".join(fields))
    return "ANSWERED"


def requested_fields(task):
    fields = task.get("output_fields")
    if isinstance(fields, Mapping):
        return tuple(fields)
    if isinstance(fields, (list, tuple)) and all(isinstance(field, str) for field in fields):
        return tuple(fields)
    prompt = task["prompt"]
    inline = re.search(
        r"(?im)^[ \t]*(?:\*\*)?(?:output|required answer) fields(?:\*\*)?[ \t]*:[ \t]*(?:\*\*)?([^\n]*)",
        prompt,
    )
    if inline:
        names = re.findall(r"`([A-Za-z_][\w]*)`", inline[1])
        if names:
            return tuple(names)
        try:
            names = parse_json(inline[1])
        except ValueError:
            names = [item.strip() for item in inline[1].split(",")]
        if isinstance(names, list) and names and all(isinstance(x, str) and x.isidentifier() for x in names):
            return tuple(names)
    blocks = list(re.finditer(r"```json\s*(\{[^{}]*\})\s*```", prompt, re.I))
    for block in reversed(blocks):
        heading = prompt[:block.start()].splitlines()
        heading = next((line for line in reversed(heading) if line.strip()), "")
        if re.search(r"\b(?:answer|output|return|respond)\b", heading, re.I):
            names = re.findall(r'"([^"\n]+)"\s*:', block[1])
            if names and "status" not in names:
                return tuple(names)
    return ()


def run_budget(task):
    prompt = task["prompt"]
    patterns = (
        r"\b(?:max_runs|simulation\s+budget|maximum\s+(?:number\s+of\s+)?simulation\s+runs)"
        r"\b(?:\s*\(\s*`?max_runs`?\s*\))?[\s*:`=\-]*(\d+)\b",
        r"\b(?:at\s+most|up\s+to|maximum\s+of|no\s+more\s+than)\s+\*{0,2}(\d+)\*{0,2}"
        r"\s+simulations?\b",
    )
    budgets = [int(value) for pattern in patterns
               for value in re.findall(pattern, prompt, re.I)]
    if type(task.get("max_runs")) is int:
        budgets.append(task["max_runs"])
    if budgets:
        return min(budgets)
    if re.search(
        r"\b(?:do\s+not\s+run\s+(?:any\s+)?simulations?|must\s+not\s+simulate"
        r"|without\s+(?:simulating|running\s+(?:any\s+)?simulations?))\b"
        r"|^[ \t]*no[ \t]+simulations?(?:[ \t]+(?:are[ \t]+)?(?:allowed|permitted))?[.!]?[ \t]*$",
        prompt, re.I | re.M,
    ):
        return 0
    return None


def validate_trace(conversation, *, complete=True):
    if not isinstance(conversation, list):
        raise ValueError("Conversation must be a list.")
    pending = set()
    seen = set()
    has_user = False
    for message in conversation:
        if not isinstance(message, dict):
            raise ValueError("Trace messages must be objects.")
        role = message.get("role")
        content = message.get("content")
        if role not in ("system", "user", "assistant", "tool"):
            raise ValueError("Unknown message role.")
        if "content" not in message or not (isinstance(content, str) or role == "assistant" and content is None):
            raise ValueError("Invalid message content.")
        if pending and role != "tool":
            raise ValueError("Tool calls must receive their replies before the next turn.")
        has_user |= role == "user"
        if "tool_calls" in message:
            calls = message["tool_calls"]
            if role != "assistant" or not isinstance(calls, list) or not calls:
                raise ValueError("Tool calls belong to assistant messages.")
            for call in calls:
                if not isinstance(call, dict) or call.get("type") != "function":
                    raise ValueError("Invalid tool call type.")
                call_id = call.get("id")
                function = call.get("function")
                if (not isinstance(call_id, str) or not call_id or call_id in seen
                        or not isinstance(function, dict) or not isinstance(function.get("name"), str)
                        or not function["name"] or not isinstance(function.get("arguments"), str)):
                    raise ValueError("Invalid or duplicate tool call.")
                seen.add(call_id)
                pending.add(call_id)
        if role == "tool":
            call_id = message.get("tool_call_id")
            if not isinstance(call_id, str) or call_id not in pending:
                raise ValueError("Unexpected tool reply.")
            pending.remove(call_id)
    if complete and (pending or not has_user or conversation[-1]["role"] != "assistant"
                     or not isinstance(conversation[-1]["content"], str)):
        raise ValueError("Incomplete conversation.")

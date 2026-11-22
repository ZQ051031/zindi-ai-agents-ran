import json
import time
from pathlib import Path
from ran_agent.tools import TaskTools
from ran_agent.sim import make_backend

SYSTEM = """You are a radio-network engineer. Inspect evidence, test hypotheses and respect the simulation budget. Nominal configurations hide faults. Simulations are independent trials, not incremental mutations. Use observed KPIs in your justification. Submit a schema-valid answer with submit_answer. Never claim unobserved results."""


class RANAgent:
    def __init__(self, model, max_steps=30):
        self.model, self.max_steps = model, max_steps

    def run(self, task, trace_path=None):
        start = time.perf_counter()
        tools = TaskTools(task, make_backend(task.scenario))
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": json.dumps(task.public())},
                    {"role": "user", "content": "Before tool use, return a JSON plan with hypotheses, experiments, stop_criteria."}]
        reasoning, usage = [], {}
        plan = None
        steps = 0
        for turn in range(self.max_steps+1):
            response = self.model.chat(messages, [] if turn == 0 else tools.specs())
            reasoning.append(response.reasoning)
            for key, value in response.usage.items():
                if isinstance(value, (int, float)):
                    usage[key] = usage.get(key, 0)+value
            if turn == 0:
                try:
                    plan = json.loads(response.content)
                except ValueError:
                    plan = None
                messages.append({"role": "assistant", "content": response.content})
                messages.append({"role": "user", "content": "Now inspect the network and execute your plan using tools."})
                continue
            steps += 1
            message = {"role": "assistant", "content": response.content}
            if response.tool_calls:
                message["tool_calls"] = response.tool_calls
            messages.append(message)
            for call in response.tool_calls:
                try:
                    arguments = json.loads(call["function"].get("arguments", "{}"))
                    result = tools.call(call["function"]["name"], arguments)
                except (ValueError, TypeError) as exc:
                    result = {"error": str(exc)}
                    tools.calls.append({"name": call["function"].get("name"), "result": result})
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
                if tools.answer is not None:
                    break
            if tools.answer is not None:
                break
        trace = {"messages": messages, "tool_calls": tools.calls, "reasoning": reasoning, "plan": plan,
                 "simulations_used": tools.used, "steps": steps, "tokens": usage, "wall_time_s": time.perf_counter()-start}
        if trace_path:
            Path(trace_path).write_text(json.dumps(trace, indent=2))
        return {"answer": tools.answer, "trace": trace}

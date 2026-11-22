"""CLI evaluation with transparent, heuristic trace rubric (not an LLM judge)."""
import argparse
import json
from pathlib import Path
from ran_agent.tasks import load_task, load_tasks
from ran_agent.tasks.graders import grade
from ran_agent.agent import RANAgent
from ran_agent.baselines import run_baseline
from ran_agent.llm import OpenAICompatibleModel


def reasoning_score(trace, answer):
    plan = trace.get("plan")
    calls = trace.get("tool_calls", [])
    submitted = next((i for i, c in enumerate(calls) if c["name"] == "submit_answer"), len(calls))
    evidence = any(c["name"] in ("get_baseline_kpis", "run_simulation") and "error" not in c["result"] for c in calls[:submitted])
    justification = str((answer or {}).get("justification", "")).lower()
    invalid = sum("error" in c["result"] for c in calls)/max(len(calls), 1)
    rubric = {"plan_present": bool(isinstance(plan, dict) and all(k in plan for k in ("hypotheses", "experiments", "stop_criteria"))),
              "hypotheses_stated": bool(isinstance(plan, dict) and plan.get("hypotheses")), "evidence_before_answer": evidence,
              "kpi_justification": any(k in justification for k in ("coverage", "power", "throughput", "sinr", "prb", "ues")),
              "invalid_tool_call_rate": invalid}
    return {"score": (sum(float(rubric[k]) for k in rubric if k != "invalid_tool_call_rate")+1-invalid)/5, **rubric}


def evaluate(tasks, model="baseline", out="results"):
    directory = Path(out)
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for index, task in enumerate(tasks):
        result = run_baseline(task) if model == "baseline" else RANAgent(OpenAICompatibleModel()).run(task)
        trace = result["trace"]
        record = {"id": task.id, "family": task.family, "accuracy": grade(task, result["answer"]),
                  "efficiency": {"simulations_used": trace["simulations_used"], "sim_budget": task.sim_budget,
                                 "budget_fraction": trace["simulations_used"]/max(task.sim_budget, 1), "steps": trace["steps"],
                                 "tokens": trace["tokens"], "wall_time_s": trace["wall_time_s"]},
                  "reasoning": reasoning_score(trace, result["answer"]), "answer": result["answer"]}
        records.append(record)
        (directory/f"trace_{index:04d}.json").write_text(json.dumps(trace, indent=2))
    aggregate = {"tasks": len(records), "mean_accuracy": sum(r["accuracy"]["score"] for r in records)/max(len(records), 1),
                 "mean_reasoning": sum(r["reasoning"]["score"] for r in records)/max(len(records), 1),
                 "simulations_used": sum(r["efficiency"]["simulations_used"] for r in records)}
    report = {"aggregate": aggregate, "results": records}
    (directory/"report.json").write_text(json.dumps(report, indent=2))
    markdown = "# RAN agent evaluation\n\n" + f"Tasks: {len(records)} | Mean accuracy: {aggregate['mean_accuracy']:.3f} | Mean reasoning: {aggregate['mean_reasoning']:.3f}\n\n"
    markdown += "| Task | Accuracy | Simulations | Steps | Reasoning |\n|---|---:|---:|---:|---:|\n"
    for r in records:
        e = r["efficiency"]
        markdown += f"| {r['id']} | {r['accuracy']['score']:.3f} | {e['simulations_used']}/{e['sim_budget']} | {e['steps']} | {r['reasoning']['score']:.3f} |\n"
    (directory/"report.md").write_text(markdown)
    return markdown


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "eval"):
        command = sub.add_parser(name)
        command.add_argument("--task" if name == "run" else "--tasks", required=True)
        command.add_argument("--model", choices=("baseline", "openai"), default="baseline")
        command.add_argument("--out", default="results/")
    args = parser.parse_args()
    tasks = [load_task(args.task)] if args.command == "run" else load_tasks(args.tasks)
    print(evaluate(tasks, args.model, args.out))

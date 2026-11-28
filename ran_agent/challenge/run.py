"""Fallback evaluator for manually assigned GiuliaAPI workspaces."""
import argparse
import json
import os
from pathlib import Path

from ran_agent.llm import DEFAULT_MODEL

from .contract import requested_fields
from .giulia_agent import GiuliaAgent
from .submission import write_submission


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problems-file", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--workspaces", type=Path, required=True, help="JSON object mapping problem IDs to assigned workspaces")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--problems", nargs="+")
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    key = os.getenv("GIULIA_API_KEY")
    if not key:
        parser.error("Set the assigned GIULIA_API_KEY.")
    if args.output.exists():
        parser.error("--output already exists; use a new filename.")
    if args.timeout <= 0:
        parser.error("--timeout must be positive.")
    raw = json.loads(args.problems_file.read_text())
    if isinstance(raw, dict):
        raw = raw.get("problems", [raw])
    problems = {problem["id"]: problem for problem in raw}
    workspaces = json.loads(args.workspaces.read_text())
    selected = args.problems or list(problems)
    if not selected or set(selected) - (problems.keys() & workspaces.keys()):
        parser.error("Each selected problem must exist and have an assigned workspace.")
    if any(not isinstance(workspaces[identity], str) or not workspaces[identity] for identity in selected):
        parser.error("Each assigned workspace must be a nonempty ID string.")
    results = {}
    expected_fields = {
        identity: requested_fields({**problems[identity], "prompt": problems[identity]["question"]})
        for identity in selected
    }
    try:
        completed = write_submission(args.sample, args.output, results, expected_fields=expected_fields)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for identity in selected:
        problem = problems[identity]
        task = {**problem, "prompt": problem["question"], "timeout_s": args.timeout,
                "giulia": {"url": "https://platform.giuliaapi.com", "api_key": key,
                           "workspace_id": workspaces[identity]}}
        agent = GiuliaAgent(DEFAULT_MODEL, f"http://127.0.0.1:{args.port}/v1")
        try:
            results[identity] = agent.run(task)
        except KeyboardInterrupt:
            results[identity] = {"status": "killed", "conversation": agent.conversation}
            return 130
        finally:
            agent.kill()
            completed = write_submission(args.sample, args.output, results)
            if identity in results:
                print(f"{identity}: {'complete' if identity in completed else results[identity]['status']}")
    return 0 if set(selected) <= completed else 1


if __name__ == "__main__":
    raise SystemExit(main())

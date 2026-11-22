"""Process-isolated OpenGiuliaSLS adapter (Giulia owns global simulator state)."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

from .base import SimulatorBackend


class GiuliaBackend(SimulatorBackend):
    def __init__(self, scenario: dict):
        super().__init__(copy.deepcopy(scenario))
        self._env = os.environ.copy()
        for key in ("GIULIA_ROOT", "SHADOWING_FILES"):
            value = self._env.get(key)
            if not value or not Path(value).expanduser().is_dir():
                raise ValueError(f"Set {key} to an existing directory; see README Giulia setup")
            self._env[key] = str(Path(value).expanduser().resolve())
        default = Path.home()/"giulia-venv/bin/python"
        self.python = str(Path(os.environ.get("GIULIA_PYTHON", str(default) if default.is_file() else sys.executable)).expanduser())
        self._nominal = None

    def _run(self, **overrides):
        request = {k: v for k, v in self.scenario.items() if k in ("model", "seed", "faults", "candidate_sites")}
        request.update(overrides)
        try:
            process = subprocess.run([self.python, str(Path(__file__).with_name("giulia_worker.py"))],
                                     input=json.dumps(request), text=True, capture_output=True,
                                     env=self._env, timeout=300, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"Giulia worker could not run using {self.python}: {exc}") from exc
        if process.returncode:
            raise RuntimeError(f"Giulia worker exited {process.returncode}: {process.stderr[-4000:]}")
        try:
            result = json.loads(process.stdout)
            if not isinstance(result, dict):
                raise ValueError("Expected JSON object")
            return result
        except ValueError as exc:
            raise RuntimeError("Giulia worker returned invalid JSON") from exc

    def cells(self):
        if self._nominal is None:
            self._nominal = self._run(describe_only=True)["cells"]
            # describe_only precedes process_static, where candidate sites sleep.
            candidates = self.scenario.get("candidate_sites", [])
            for cell in self._nominal:
                if cell["site"] in candidates:
                    cell["status"] = "carrier_shutdown"
        return copy.deepcopy(self._nominal)

    def simulate(self, changes: dict[str, dict]) -> dict:
        self.validate_changes(changes)
        result = self._run(changes=changes)
        cells = copy.deepcopy(result["cells"])
        for cell in cells.values():
            if cell["mean_sinr_dB"] is None:
                cell["mean_sinr_dB"] = -120.
        return {"network": result["network"], "cells": cells}

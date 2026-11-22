"""Shared backend contract. Configurations are independent baseline-relative trials."""
from abc import ABC, abstractmethod
import math


class SimulatorBackend(ABC):
    def __init__(self, scenario: dict):
        self.scenario = scenario

    @abstractmethod
    def cells(self) -> list[dict]:
        """Return nominal visible configuration, never hidden faults."""

    def validate_changes(self, changes: dict[str, dict]) -> None:
        if not isinstance(changes, dict):
            raise ValueError("changes must be an object")
        names = {c["name"] for c in self.cells()}
        for name, params in changes.items():
            if name not in names or not isinstance(params, dict):
                raise ValueError(f"Unknown cell or invalid parameters: {name}")
            for key, value in params.items():
                if key == "status":
                    if value not in ("active", "carrier_shutdown"):
                        raise ValueError("Invalid status")
                elif key in ("tx_power_dBm", "tilt_deg"):
                    lo, hi = (0, 49) if key == "tx_power_dBm" else (-10, 30)
                    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not lo <= value <= hi:
                        raise ValueError(f"{key} must be in [{lo}, {hi}]")
                else:
                    raise ValueError(f"Unknown parameter: {key}")

    @abstractmethod
    def simulate(self, changes: dict[str, dict]) -> dict:
        """Return network and per-cell KPIs, raising ValueError for invalid changes."""

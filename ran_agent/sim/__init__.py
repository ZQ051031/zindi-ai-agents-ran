from .base import SimulatorBackend


def make_backend(scenario: dict) -> SimulatorBackend:
    kind = scenario.get("backend", "surrogate")
    if kind == "giulia":
        from .giulia import GiuliaBackend
        return GiuliaBackend(scenario)
    if kind == "surrogate":
        from .surrogate import SurrogateBackend
        return SurrogateBackend(scenario)
    raise ValueError(f"Unknown backend: {kind}")

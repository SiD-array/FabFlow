"""Process routes and operations for the fab."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Operation:
    """A single processing step on a named station."""

    step_index: int
    station: str
    mean_proc_time: float
    std_proc_time: float

    def sample_proc_time(self, rng) -> float:
        t = float(rng.normal(self.mean_proc_time, self.std_proc_time))
        return max(0.5, t)


class RouteBook:
    """Maps route names to ordered station sequences using station configs."""

    def __init__(self, routes: dict[str, list[str]], stations: list[dict[str, Any]]):
        self._station_cfg = {s["name"]: s for s in stations}
        self._routes = routes

    @property
    def route_names(self) -> list[str]:
        return list(self._routes.keys())

    def build(self, route_name: str) -> list[Operation]:
        stations = self._routes[route_name]
        ops: list[Operation] = []
        for i, station in enumerate(stations):
            cfg = self._station_cfg[station]
            ops.append(
                Operation(
                    step_index=i,
                    station=station,
                    mean_proc_time=float(cfg["mean_proc_time"]),
                    std_proc_time=float(cfg["std_proc_time"]),
                )
            )
        return ops

    def total_mean_proc(self, route_name: str) -> float:
        return sum(op.mean_proc_time for op in self.build(route_name))

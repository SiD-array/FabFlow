"""Metric extraction helpers."""

from __future__ import annotations

from typing import Any

from src.simulator.fab import SimulationResult


CORE_METRICS = [
    "mean_tardiness",
    "weighted_tardiness",
    "mean_flow_time",
    "makespan",
    "throughput",
    "mean_utilization",
    "on_time_rate",
    "mean_waiting_time",
]


def metrics_from_result(result: SimulationResult | dict[str, Any]) -> dict[str, float]:
    if isinstance(result, SimulationResult):
        d = result.to_dict()
    else:
        d = dict(result)
    return {k: float(d.get(k, float("nan"))) for k in CORE_METRICS}

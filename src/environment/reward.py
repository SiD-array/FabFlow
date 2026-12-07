"""Configurable reward functions for fab scheduling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from src.simulator.fab import FabSimulator, SimulationResult


@dataclass
class RewardConfig:
    mode: str = "balanced"  # tardiness | balanced
    weights: Optional[dict[str, float]] = None
    tardiness_penalty: float = 1.0
    completion_bonus: float = 5.0
    idle_penalty: float = 0.01

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RewardConfig":
        return cls(
            mode=str(d.get("mode", "balanced")),
            weights=dict(d.get("weights") or {}),
            tardiness_penalty=float(d.get("tardiness_penalty", 1.0)),
            completion_bonus=float(d.get("completion_bonus", 5.0)),
            idle_penalty=float(d.get("idle_penalty", 0.01)),
        )


class RewardCalculator:
    """
    Incremental reward between successive decision points.

    A. tardiness-focused: penalize weighted tardiness growth; bonus on completions.
    B. balanced: also reward throughput / utilization and penalize setups / waiting.
    """

    def __init__(self, cfg: RewardConfig):
        self.cfg = cfg
        self.prev_completed = 0
        self.prev_weighted_tardiness = 0.0
        self.prev_waiting = 0.0
        self.prev_setup_count = 0
        self.prev_util_proxy = 0.0

    def reset(self) -> None:
        self.prev_completed = 0
        self.prev_weighted_tardiness = 0.0
        self.prev_waiting = 0.0
        self.prev_setup_count = 0
        self.prev_util_proxy = 0.0

    def _current_stats(self, sim: FabSimulator) -> dict[str, float]:
        completed = [lot for lot in sim.lots if lot.is_done]
        # Potential tardiness for unfinished lots (optimistic lower bound using now)
        assert sim.env is not None
        now = sim.env.now
        wt = 0.0
        waiting = 0.0
        for lot in sim.lots:
            waiting += lot.waiting_time
            if lot.is_done:
                wt += lot.weighted_tardiness()
            else:
                # soft pressure toward due dates
                wt += lot.priority * max(0.0, now - lot.due_date)
        busy = sum(1 for m in sim.machines.values() if m.status.name in ("BUSY", "SETUP"))
        util_proxy = busy / max(len(sim.machines), 1)
        return {
            "completed": float(len(completed)),
            "weighted_tardiness": float(wt),
            "waiting": float(waiting),
            "setup_count": float(sim.setup_count),
            "util_proxy": float(util_proxy),
        }

    def step_reward(self, sim: FabSimulator, invalid_action: bool = False) -> float:
        if invalid_action:
            return -1.0

        stats = self._current_stats(sim)
        d_complete = stats["completed"] - self.prev_completed
        d_wt = stats["weighted_tardiness"] - self.prev_weighted_tardiness
        d_wait = stats["waiting"] - self.prev_waiting
        d_setup = stats["setup_count"] - self.prev_setup_count
        util = stats["util_proxy"]

        w = self.cfg.weights or {}
        if self.cfg.mode == "tardiness":
            reward = (
                self.cfg.completion_bonus * d_complete
                - self.cfg.tardiness_penalty * d_wt
                - self.cfg.idle_penalty * (1.0 - util)
            )
        else:
            # balanced
            reward = (
                float(w.get("throughput", 0.5)) * self.cfg.completion_bonus * d_complete
                - float(w.get("tardiness", 1.0)) * self.cfg.tardiness_penalty * d_wt
                - float(w.get("waiting", 0.1)) * 0.01 * d_wait
                + float(w.get("utilization", 0.2)) * util
                - float(w.get("setup", 0.15)) * d_setup
                - self.cfg.idle_penalty * (1.0 - util)
            )

        self.prev_completed = stats["completed"]
        self.prev_weighted_tardiness = stats["weighted_tardiness"]
        self.prev_waiting = stats["waiting"]
        self.prev_setup_count = stats["setup_count"]
        self.prev_util_proxy = util
        return float(reward)

    def terminal_bonus(self, result: SimulationResult) -> float:
        """Small shaped terminal signal from final KPIs."""
        if self.cfg.mode == "tardiness":
            return -0.1 * result.weighted_tardiness + 2.0 * result.on_time_rate
        return (
            -0.05 * result.weighted_tardiness
            + 1.0 * result.on_time_rate
            + 0.5 * result.mean_utilization
            + 0.01 * result.throughput
        )

"""Reward function tests."""

from __future__ import annotations

from src.environment.reward import RewardCalculator, RewardConfig
from src.simulator.fab import FabSimulator
from src.baselines.fifo import fifo_policy
from src.utils.config import load_config


def test_tardiness_and_balanced_configs():
    cfg = load_config("config/experiment.yaml")
    cfg["fab"]["lots"]["n_lots"] = 5
    for mode in ("tardiness", "balanced"):
        calc = RewardCalculator(RewardConfig(mode=mode))
        sim = FabSimulator(cfg, seed=0)
        sim.reset_interactive()
        r = calc.step_reward(sim, invalid_action=False)
        assert isinstance(r, float)
        inv = calc.step_reward(sim, invalid_action=True)
        assert inv == -1.0


def test_terminal_bonus_finite():
    cfg = load_config("config/experiment.yaml")
    cfg["fab"]["lots"]["n_lots"] = 5
    result = FabSimulator(cfg, seed=1).run(fifo_policy)
    calc = RewardCalculator(RewardConfig(mode="balanced"))
    bonus = calc.terminal_bonus(result)
    assert np_isfinite(bonus)


def np_isfinite(x: float) -> bool:
    import math

    return math.isfinite(x)

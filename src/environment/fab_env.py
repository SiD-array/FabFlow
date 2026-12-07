"""Gymnasium environment wrapping the SimPy fab simulator."""

from __future__ import annotations

from typing import Any, Optional, SupportsFloat

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.environment.action_space import action_mask, make_action_space
from src.environment.observations import build_observation, observation_size
from src.environment.reward import RewardCalculator, RewardConfig
from src.simulator.fab import FabSimulator
from src.utils.config import load_config


class FabSchedulingEnv(gym.Env):
    """
    Discrete-action fab scheduling environment.

    Action
    ------
    Integer lot_id to dispatch onto the currently pending idle machine.

    Action masking
    --------------
    ``action_masks()`` returns a boolean vector over lots; True = feasible
    for the pending machine (waiting, correct station, prerequisites done).
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        config: Optional[dict[str, Any]] = None,
        config_path: Optional[str] = None,
        reward_mode: Optional[str] = None,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        if config is None:
            config = load_config(config_path)
        self.config = config
        if reward_mode is not None:
            self.config = {**self.config, "reward": {**self.config.get("reward", {}), "mode": reward_mode}}

        self.render_mode = render_mode
        self.n_lots = int(self.config["fab"]["lots"]["n_lots"])
        n_machines = sum(int(s["n_machines"]) for s in self.config["fab"]["stations"])
        self.n_machines = n_machines

        self.action_space = make_action_space(self.n_lots)
        obs_dim = observation_size(self.n_lots, n_machines)
        self.observation_space = spaces.Box(
            low=-2.0, high=2.0, shape=(obs_dim,), dtype=np.float32
        )

        self.reward_calc = RewardCalculator(RewardConfig.from_dict(self.config.get("reward", {})))
        self.sim: Optional[FabSimulator] = None
        self._last_seed: Optional[int] = None
        self._step_count = 0
        self._max_steps = int(4 * self.n_lots * 8)  # safety bound

    def action_masks(self) -> np.ndarray:
        assert self.sim is not None
        mask = action_mask(self.sim, self.n_lots)
        if not mask.any() and self.sim is not None and not self.sim.done:
            # Safety: if we are at a spurious state, mark done on next step
            pass
        return mask

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is None:
            seed = int(self.config.get("seed", 42))
        self._last_seed = int(seed)
        self.sim = FabSimulator(self.config, seed=self._last_seed)
        self.sim.reset_interactive()
        self.reward_calc.reset()
        self._step_count = 0

        # If no decision at start (lots not released yet), advance
        if self.sim.pending_machine is None and not self.sim.done:
            needs = self.sim.advance_to_decision()
            if not needs:
                # empty episode edge case
                pass

        obs = build_observation(self.sim)
        info = {"seed": self._last_seed, "action_mask": self.action_masks()}
        return obs, info

    def step(self, action: int) -> tuple[np.ndarray, SupportsFloat, bool, bool, dict[str, Any]]:
        assert self.sim is not None
        self._step_count += 1
        action = int(action)
        mask = self.action_masks()

        invalid = False
        if action < 0 or action >= self.n_lots or not mask[action]:
            invalid = True
            # If mask has any valid action, treat as invalid penalty without advancing
            if mask.any():
                obs = build_observation(self.sim)
                reward = self.reward_calc.step_reward(self.sim, invalid_action=True)
                info = {"invalid_action": True, "action_mask": mask}
                terminated = False
                truncated = self._step_count >= self._max_steps
                return obs, reward, terminated, truncated, info
            # No valid actions → episode must end
            result = self.sim.collect_results()
            reward = self.reward_calc.terminal_bonus(result)
            obs = build_observation(self.sim)
            return obs, reward, True, False, {"invalid_action": True, "result": result.to_dict()}

        valid, needs_decision = self.sim.step_interactive(action)
        reward = self.reward_calc.step_reward(self.sim, invalid_action=not valid)

        terminated = bool(self.sim.done or all(l.is_done for l in self.sim.lots))
        truncated = self._step_count >= self._max_steps or (
            self.sim.env is not None and self.sim.env.now >= self.sim.horizon
        )

        info: dict[str, Any] = {"invalid_action": False, "action_mask": self.action_masks()}

        if terminated or truncated:
            result = self.sim.collect_results()
            reward += self.reward_calc.terminal_bonus(result)
            info["result"] = result.to_dict()
            # If truncated by horizon, mark unfinished
            if truncated and not terminated:
                info["truncated_reason"] = "horizon_or_max_steps"

        # If action consumed but no new decision and not done, advance further
        if not terminated and not truncated and not needs_decision:
            needs = self.sim.advance_to_decision()
            terminated = not needs
            if terminated:
                result = self.sim.collect_results()
                reward += self.reward_calc.terminal_bonus(result)
                info["result"] = result.to_dict()

        obs = build_observation(self.sim)
        return obs, float(reward), bool(terminated), bool(truncated and not terminated), info

    def render(self) -> None:
        if self.sim is None or self.sim.env is None:
            print("Env not reset")
            return
        print(
            f"t={self.sim.env.now:.1f} completed="
            f"{sum(1 for l in self.sim.lots if l.is_done)}/{len(self.sim.lots)} "
            f"pending={self.sim.pending_machine.machine_id if self.sim.pending_machine else None}"
        )

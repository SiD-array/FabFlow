"""Shared policy helpers for evaluation rollouts."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from src.agents.action_masking import get_action_masks, select_masked_action
from src.baselines import POLICIES
from src.environment.fab_env import FabSchedulingEnv
from src.simulator.fab import FabSimulator, SimulationResult


def run_heuristic(config: dict[str, Any], policy_name: str, seed: int) -> SimulationResult:
    sim = FabSimulator(config, seed=seed)
    policy = POLICIES[policy_name]
    return sim.run(policy)


def rollout_sb3_model(
    env: FabSchedulingEnv,
    model: Any,
    seed: int,
    use_mask: bool = True,
    deterministic: bool = True,
) -> tuple[SimulationResult, float]:
    """Roll out a trained SB3 / sb3-contrib model; return metrics and episode return."""
    obs, info = env.reset(seed=seed)
    done = False
    truncated = False
    total_reward = 0.0
    while not (done or truncated):
        if use_mask:
            mask = info.get("action_mask")
            if mask is None:
                mask = get_action_masks(env)
            action, _ = model.predict(obs, action_masks=mask, deterministic=deterministic)
        else:
            # DQN path: predict Q via policy and mask manually when possible
            if hasattr(model, "predict"):
                # Try masked predict first (custom wrapper may support it)
                try:
                    action, _ = model.predict(obs, deterministic=deterministic)
                except TypeError:
                    action, _ = model.predict(obs, deterministic=deterministic)
                mask = get_action_masks(env)
                if not mask[int(action)]:
                    # Fallback: pick random valid
                    valid = np.flatnonzero(mask)
                    action = int(valid[0]) if len(valid) else int(action)
            else:
                action = 0
        obs, reward, done, truncated, info = env.step(int(action))
        total_reward += float(reward)

    if "result" in info:
        # Reconstruct SimulationResult-like dict usage
        from src.simulator.fab import SimulationResult

        r = info["result"]
        result = SimulationResult(
            makespan=r["makespan"],
            throughput=r["throughput"],
            mean_tardiness=r["mean_tardiness"],
            weighted_tardiness=r["weighted_tardiness"],
            mean_flow_time=r["mean_flow_time"],
            mean_waiting_time=r["mean_waiting_time"],
            on_time_rate=r["on_time_rate"],
            machine_utilization={
                k.replace("util_", ""): v for k, v in r.items() if k.startswith("util_")
            },
            mean_utilization=r["mean_utilization"],
            n_completed=r["n_completed"],
            n_lots=r["n_lots"],
            setup_count=r["setup_count"],
            total_setup_time=r["total_setup_time"],
        )
        return result, total_reward

    assert env.sim is not None
    return env.sim.collect_results(), total_reward


def dqn_predict_masked(model, obs: np.ndarray, env: FabSchedulingEnv, deterministic: bool = True) -> int:
    """Valid-action selection for standard SB3 DQN."""
    import torch as th

    obs_t = th.as_tensor(obs).float().unsqueeze(0)
    device = model.device
    obs_t = obs_t.to(device)
    with th.no_grad():
        q = model.q_net(obs_t).cpu().numpy()[0]
    mask = get_action_masks(env)
    eps = 0.0 if deterministic else float(getattr(model, "exploration_rate", 0.05))
    return select_masked_action(q, mask, epsilon=eps)

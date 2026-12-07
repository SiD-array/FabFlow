"""
Action masking utilities.

MaskablePPO (sb3-contrib) uses env.action_masks() via MaskableEnv / ActionMasker.

Standard SB3 DQN does **not** support Gymnasium action masks natively.
For DQN we implement valid-action ε-greedy selection in ``MaskedDQNPolicy`` /
``select_dqn_action`` that:
1. Computes Q-values for all discrete actions.
2. Sets Q-values of invalid actions to -inf.
3. Greedy / ε-greedy chooses only among valid actions.

This is documented clearly so we never claim SB3 DQN has built-in masking.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np


def get_action_masks(env) -> np.ndarray:
    """Fetch boolean action mask from env or wrapped env."""
    if hasattr(env, "action_masks"):
        return np.asarray(env.action_masks(), dtype=bool)
    if hasattr(env, "unwrapped") and hasattr(env.unwrapped, "action_masks"):
        return np.asarray(env.unwrapped.action_masks(), dtype=bool)
    raise AttributeError("Environment does not expose action_masks()")


def select_masked_action(
    q_values: np.ndarray,
    mask: np.ndarray,
    epsilon: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """ε-greedy action selection among valid actions only."""
    rng = rng or np.random.default_rng()
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return int(np.argmax(q_values))
    valid_idx = np.flatnonzero(mask)
    if rng.random() < epsilon:
        return int(rng.choice(valid_idx))
    masked_q = np.full_like(q_values, -np.inf, dtype=float)
    masked_q[valid_idx] = q_values[valid_idx]
    return int(np.argmax(masked_q))


def make_mask_fn(env) -> Callable[[], np.ndarray]:
    return lambda: get_action_masks(env)

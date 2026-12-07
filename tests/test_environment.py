"""Gymnasium environment tests."""

from __future__ import annotations

import numpy as np
from gymnasium.utils.env_checker import check_env

from src.environment.fab_env import FabSchedulingEnv
from src.utils.config import load_config


def _env():
    cfg = load_config("config/experiment.yaml")
    cfg["fab"]["lots"]["n_lots"] = 6
    cfg["fab"]["sim_horizon"] = 250.0
    return FabSchedulingEnv(config=cfg)


def test_reset_step_shapes():
    env = _env()
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    assert "action_mask" in info
    mask = env.action_masks()
    assert mask.shape == (env.n_lots,)
    if mask.any():
        action = int(np.flatnonzero(mask)[0])
        obs2, reward, term, trunc, info2 = env.step(action)
        assert obs2.shape == env.observation_space.shape
        assert isinstance(reward, float)
        assert isinstance(term, bool)
        assert isinstance(trunc, bool)


def test_gymnasium_check_env():
    env = _env()
    # skip_render_check: render is optional text
    check_env(env, skip_render_check=True)


def test_episode_terminates():
    env = _env()
    obs, info = env.reset(seed=1)
    done = False
    truncated = False
    steps = 0
    while not (done or truncated) and steps < 500:
        mask = env.action_masks()
        if not mask.any():
            break
        action = int(np.flatnonzero(mask)[0])
        obs, reward, done, truncated, info = env.step(action)
        steps += 1
    assert steps > 0
    assert done or truncated or steps >= 500

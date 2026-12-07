"""Lightweight end-to-end integration tests (no long training)."""

from __future__ import annotations

import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.monitor import Monitor

from src.agents.action_masking import get_action_masks
from src.agents.train_dqn import ValidActionDQN
from src.environment.fab_env import FabSchedulingEnv
from src.evaluation.statistics import summarize
from src.utils.config import load_config


def _tiny_cfg():
    cfg = load_config("config/experiment.yaml")
    cfg["fab"]["lots"]["n_lots"] = 5
    cfg["fab"]["sim_horizon"] = 200.0
    cfg["fab"]["enable_breakdowns"] = False
    return cfg


def test_short_maskable_ppo_learn():
    cfg = _tiny_cfg()

    def mask_fn(env):
        return get_action_masks(env)

    env = Monitor(FabSchedulingEnv(config=cfg))
    env = ActionMasker(env, mask_fn)
    model = MaskablePPO("MlpPolicy", env, n_steps=64, batch_size=32, verbose=0, seed=0)
    model.learn(total_timesteps=256)
    obs, info = env.reset(seed=0)
    mask = env.action_masks()
    action, _ = model.predict(obs, action_masks=mask, deterministic=True)
    assert int(action) >= 0


def test_short_dqn_learn():
    cfg = _tiny_cfg()
    env = Monitor(FabSchedulingEnv(config=cfg))
    model = ValidActionDQN(
        "MlpPolicy",
        env,
        learning_starts=50,
        buffer_size=1000,
        verbose=0,
        seed=0,
    )
    model.learn(total_timesteps=300)
    obs, _ = env.reset(seed=1)
    action, _ = model.predict(obs, deterministic=True)
    assert int(np.asarray(action).reshape(-1)[0]) >= 0


def test_summarize_ci():
    s = summarize([1.0, 2.0, 3.0, 4.0], confidence=0.95)
    assert s["n"] == 4
    assert s["ci_low"] <= s["mean"] <= s["ci_high"]

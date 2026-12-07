"""Action mask tests."""

from __future__ import annotations

import numpy as np

from src.agents.action_masking import select_masked_action
from src.environment.fab_env import FabSchedulingEnv
from src.utils.config import load_config


def test_mask_only_waiting_compatible_lots():
    cfg = load_config("config/experiment.yaml")
    cfg["fab"]["lots"]["n_lots"] = 8
    env = FabSchedulingEnv(config=cfg)
    obs, info = env.reset(seed=5)
    mask = env.action_masks()
    assert mask.dtype == bool
    if env.sim.pending_machine is not None:
        for lid, ok in enumerate(mask):
            if ok:
                lot = env.sim.get_lot(lid)
                assert lot.current_station == env.sim.pending_machine.station


def test_invalid_action_penalized():
    cfg = load_config("config/experiment.yaml")
    cfg["fab"]["lots"]["n_lots"] = 8
    env = FabSchedulingEnv(config=cfg)
    env.reset(seed=5)
    mask = env.action_masks()
    if mask.any() and (~mask).any():
        bad = int(np.flatnonzero(~mask)[0])
        _, reward, _, _, info = env.step(bad)
        assert info.get("invalid_action") is True
        assert reward < 0


def test_select_masked_action():
    q = np.array([0.1, 5.0, 0.2])
    mask = np.array([True, False, True])
    a = select_masked_action(q, mask, epsilon=0.0)
    assert a == 2

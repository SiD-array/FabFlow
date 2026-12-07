"""Simulator unit tests."""

from __future__ import annotations

import numpy as np

from src.baselines import edd_policy, fifo_policy, spt_policy
from src.simulator.fab import FabSimulator
from src.utils.config import load_config


def _tiny_config():
    cfg = load_config("config/experiment.yaml")
    cfg["fab"]["lots"]["n_lots"] = 6
    cfg["fab"]["sim_horizon"] = 300.0
    cfg["fab"]["enable_breakdowns"] = True
    return cfg


def test_lot_progression_and_completion():
    cfg = _tiny_config()
    sim = FabSimulator(cfg, seed=1)
    result = sim.run(fifo_policy)
    assert result.n_lots == 6
    assert result.n_completed >= 1
    assert result.makespan > 0


def test_reentrant_route_present():
    cfg = _tiny_config()
    route = cfg["fab"]["routes"]["standard"]
    assert route.count("lithography") >= 2


def test_reproducibility():
    cfg = _tiny_config()
    r1 = FabSimulator(cfg, seed=7).run(fifo_policy)
    r2 = FabSimulator(cfg, seed=7).run(fifo_policy)
    assert np.isclose(r1.makespan, r2.makespan)
    assert np.isclose(r1.weighted_tardiness, r2.weighted_tardiness)


def test_setup_and_breakdown_fields():
    cfg = _tiny_config()
    cfg["fab"]["enable_setups"] = True
    cfg["fab"]["enable_breakdowns"] = True
    result = FabSimulator(cfg, seed=3).run(spt_policy)
    assert result.setup_count >= 0
    assert result.total_setup_time >= 0


def test_policies_run():
    cfg = _tiny_config()
    for policy in (fifo_policy, spt_policy, edd_policy):
        res = FabSimulator(cfg, seed=2).run(policy)
        assert res.n_completed >= 0

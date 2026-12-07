"""Baseline policy and CP-SAT tests."""

from __future__ import annotations

from src.agents.policies import run_heuristic
from src.baselines.cp_sat import solve_cp_sat
from src.utils.config import load_config


def test_fifo_spt_edd_metrics():
    cfg = load_config("config/experiment.yaml")
    cfg["fab"]["lots"]["n_lots"] = 6
    for name in ("fifo", "spt", "edd"):
        res = run_heuristic(cfg, name, seed=11)
        assert res.n_lots == 6
        assert res.makespan >= 0


def test_cp_sat_small_instance():
    cfg = load_config("config/experiment.yaml")
    cfg["cp_sat"]["n_lots"] = 4
    cfg["cp_sat"]["time_limit_s"] = 10
    res = solve_cp_sat(cfg, seed=0)
    assert res.status in ("optimal", "feasible", "unknown", "infeasible")
    if res.status in ("optimal", "feasible"):
        assert res.makespan > 0
        assert res.n_lots == 4

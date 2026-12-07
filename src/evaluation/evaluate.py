"""Evaluation framework comparing heuristics, RL, and CP-SAT."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from sb3_contrib import MaskablePPO

from src.agents.policies import dqn_predict_masked, run_heuristic
from src.agents.train_dqn import ValidActionDQN
from src.baselines.cp_sat import solve_cp_sat
from src.environment.fab_env import FabSchedulingEnv
from src.evaluation.metrics import CORE_METRICS, metrics_from_result
from src.evaluation.statistics import relative_improvement, summarize
from src.evaluation.visualizations import (
    plot_learning_curve,
    plot_metric_comparison,
    plot_tardiness_by_policy,
    plot_utilization,
)
from src.utils.config import load_config
from src.utils.logging import get_logger

logger = get_logger(__name__)


def evaluate_heuristic(config: dict[str, Any], policy: str, seeds: list[int]) -> list[dict[str, Any]]:
    rows = []
    for seed in seeds:
        result = run_heuristic(config, policy, seed)
        m = metrics_from_result(result)
        m.update({"policy": policy, "seed": seed})
        rows.append(m)
    return rows


def evaluate_cp_sat(config: dict[str, Any], seeds: list[int]) -> list[dict[str, Any]]:
    rows = []
    for seed in seeds:
        res = solve_cp_sat(config, seed=seed)
        m = res.to_metrics()
        # Keep CORE_METRICS keys
        row = {k: float(m.get(k, float("nan"))) for k in CORE_METRICS}
        row.update(
            {
                "policy": "cp_sat",
                "seed": seed,
                "cp_sat_status": res.status,
                "cp_sat_proven_optimal": res.proven_optimal,
            }
        )
        rows.append(row)
    return rows


def evaluate_maskable_ppo(
    config: dict[str, Any], model_path: str | Path, seeds: list[int]
) -> list[dict[str, Any]]:
    model = MaskablePPO.load(str(model_path))
    env = FabSchedulingEnv(config=config)
    rows = []
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        done = truncated = False
        while not (done or truncated):
            mask = info.get("action_mask")
            if mask is None:
                mask = env.action_masks()
            action, _ = model.predict(obs, action_masks=mask, deterministic=True)
            obs, _, done, truncated, info = env.step(int(action))
        result = info.get("result") or env.sim.collect_results().to_dict()
        m = metrics_from_result(result)
        m.update({"policy": "maskable_ppo", "seed": seed})
        rows.append(m)
    env.close()
    return rows


def evaluate_dqn(
    config: dict[str, Any], model_path: str | Path, seeds: list[int]
) -> list[dict[str, Any]]:
    model = ValidActionDQN.load(str(model_path))
    env = FabSchedulingEnv(config=config)
    rows = []
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        done = truncated = False
        while not (done or truncated):
            action = dqn_predict_masked(model, obs, env, deterministic=True)
            obs, _, done, truncated, info = env.step(int(action))
        result = info.get("result") or env.sim.collect_results().to_dict()
        m = metrics_from_result(result)
        m.update({"policy": "dqn", "seed": seed})
        rows.append(m)
    env.close()
    return rows


def evaluate_policy(
    policy: str,
    config: dict[str, Any],
    seeds: list[int],
    model_path: Optional[str | Path] = None,
) -> list[dict[str, Any]]:
    if policy in ("fifo", "spt", "edd"):
        return evaluate_heuristic(config, policy, seeds)
    if policy == "cp_sat":
        return evaluate_cp_sat(config, seeds)
    if policy == "maskable_ppo":
        if model_path is None:
            raise FileNotFoundError("maskable_ppo requires model_path")
        return evaluate_maskable_ppo(config, model_path, seeds)
    if policy == "dqn":
        if model_path is None:
            raise FileNotFoundError("dqn requires model_path")
        return evaluate_dqn(config, model_path, seeds)
    raise ValueError(f"Unknown policy: {policy}")


def evaluate_all(
    config: Optional[dict[str, Any]] = None,
    config_path: str = "config/experiment.yaml",
    model_dir: str | Path = "models",
    out_dir: str | Path = "results",
    ppo_model: Optional[str] = None,
    dqn_model: Optional[str] = None,
) -> dict[str, Any]:
    config = config or load_config(config_path)
    ecfg = config.get("evaluation", {})
    seeds = list(ecfg.get("seeds", [100, 101, 102, 103, 104]))
    confidence = float(ecfg.get("confidence", 0.95))
    policies = list(ecfg.get("policies", ["fifo", "spt", "edd", "cp_sat"]))

    model_dir = Path(model_dir)
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    table_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    ppo_path = Path(ppo_model) if ppo_model else model_dir / "maskable_ppo_seed0.zip"
    dqn_path = Path(dqn_model) if dqn_model else model_dir / "dqn_seed0.zip"

    all_rows: list[dict[str, Any]] = []
    incomplete: list[str] = []

    for policy in policies:
        try:
            if policy == "maskable_ppo":
                if not ppo_path.exists():
                    incomplete.append("maskable_ppo (model missing)")
                    logger.warning("Skipping maskable_ppo — %s not found", ppo_path)
                    continue
                rows = evaluate_policy(policy, config, seeds, ppo_path)
            elif policy == "dqn":
                if not dqn_path.exists():
                    incomplete.append("dqn (model missing)")
                    logger.warning("Skipping dqn — %s not found", dqn_path)
                    continue
                rows = evaluate_policy(policy, config, seeds, dqn_path)
            else:
                rows = evaluate_policy(policy, config, seeds)
            all_rows.extend(rows)
            logger.info("Evaluated %s on %d seeds", policy, len(seeds))
        except Exception as exc:  # noqa: BLE001
            incomplete.append(f"{policy} ({exc})")
            logger.exception("Failed evaluating %s", policy)

    raw_df = pd.DataFrame(all_rows)
    raw_path = table_dir / "raw_metrics.csv"
    raw_df.to_csv(raw_path, index=False)

    # Summary with CI
    summary_rows = []
    for policy in raw_df["policy"].unique():
        sub = raw_df[raw_df["policy"] == policy]
        for metric in CORE_METRICS:
            stats = summarize(sub[metric].tolist(), confidence=confidence)
            summary_rows.append({"policy": policy, "metric": metric, **stats})
    summary_df = pd.DataFrame(summary_rows)
    summary_path = table_dir / "summary_metrics.csv"
    summary_df.to_csv(summary_path, index=False)

    # Relative improvement vs FIFO
    improvements = []
    if (raw_df["policy"] == "fifo").any():
        fifo_means = {
            m: summarize(raw_df.loc[raw_df["policy"] == "fifo", m])["mean"] for m in CORE_METRICS
        }
        lower_better = {
            "mean_tardiness": True,
            "weighted_tardiness": True,
            "mean_flow_time": True,
            "makespan": True,
            "mean_waiting_time": True,
            "throughput": False,
            "mean_utilization": False,
            "on_time_rate": False,
        }
        for policy in raw_df["policy"].unique():
            if policy == "fifo":
                continue
            for metric in CORE_METRICS:
                val = summarize(raw_df.loc[raw_df["policy"] == policy, metric])["mean"]
                improvements.append(
                    {
                        "policy": policy,
                        "metric": metric,
                        "fifo_mean": fifo_means[metric],
                        "policy_mean": val,
                        "pct_improvement_vs_fifo": relative_improvement(
                            fifo_means[metric], val, lower_is_better=lower_better[metric]
                        ),
                    }
                )
    improv_df = pd.DataFrame(improvements)
    improv_path = table_dir / "improvement_vs_fifo.csv"
    improv_df.to_csv(improv_path, index=False)

    # Plots
    for metric in ["weighted_tardiness", "makespan", "on_time_rate", "mean_utilization", "throughput"]:
        plot_metric_comparison(
            summary_df,
            metric,
            fig_dir / f"compare_{metric}.png",
        )
    if not raw_df.empty and "weighted_tardiness" in raw_df.columns:
        plot_tardiness_by_policy(raw_df, fig_dir / "tardiness_boxplot.png")

    # Utilization from one FIFO run
    if "fifo" in raw_df["policy"].values:
        from src.agents.policies import run_heuristic as rh

        demo = rh(config, "fifo", seeds[0])
        plot_utilization(demo.machine_utilization, fig_dir / "fifo_utilization.png")

    # Placeholder learning curve if monitor logs exist
    for algo, log_glob in [("ppo", "results/ppo_logs/**/evaluations.npz"), ("dqn", "results/dqn_logs/**/evaluations.npz")]:
        import glob

        files = glob.glob(log_glob, recursive=True)
        if files:
            import numpy as np

            data = np.load(files[0])
            if "results" in data:
                # shape (n_evals, n_episodes)
                means = data["results"].mean(axis=1).tolist()
                plot_learning_curve(means, fig_dir / f"{algo}_learning_curve.png", title=f"{algo.upper()} eval return")

    experiment_summary = {
        "seeds": seeds,
        "policies_evaluated": sorted(raw_df["policy"].unique().tolist()) if not raw_df.empty else [],
        "incomplete": incomplete,
        "n_rows": len(raw_df),
        "tables": {
            "raw": str(raw_path),
            "summary": str(summary_path),
            "improvement_vs_fifo": str(improv_path),
        },
        "best_by_weighted_tardiness": None,
    }
    if not summary_df.empty:
        wt = summary_df[summary_df["metric"] == "weighted_tardiness"].sort_values("mean")
        if not wt.empty:
            best = wt.iloc[0]
            experiment_summary["best_by_weighted_tardiness"] = {
                "policy": str(best["policy"]),
                "mean": float(best["mean"]),
                "ci_low": float(best["ci_low"]),
                "ci_high": float(best["ci_high"]),
            }
            # Best among full stochastic simulator policies (exclude CP-SAT model mismatch)
            stochastic = wt[~wt["policy"].isin(["cp_sat"])]
            if not stochastic.empty:
                sbest = stochastic.iloc[0]
                experiment_summary["best_stochastic_weighted_tardiness"] = {
                    "policy": str(sbest["policy"]),
                    "mean": float(sbest["mean"]),
                    "ci_low": float(sbest["ci_low"]),
                    "ci_high": float(sbest["ci_high"]),
                }

    summary_json = out_dir / "experiment_summary.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(experiment_summary, f, indent=2)

    logger.info("Wrote evaluation summary to %s", summary_json)
    return experiment_summary

#!/usr/bin/env python
"""Sync results/*.csv into dashboard/public/data/dashboard_data.json."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def maybe_float(v: str):
    if v in ("", None):
        return None
    try:
        return float(v)
    except ValueError:
        return v


def load_csv(path: Path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        item = {}
        for k, v in r.items():
            if k in ("policy", "metric", "cp_sat_status"):
                item[k] = v
            else:
                item[k] = maybe_float(v)
        out.append(item)
    return out


def main() -> None:
    summary = load_csv(ROOT / "results/tables/summary_metrics.csv")
    raw = load_csv(ROOT / "results/tables/raw_metrics.csv")
    improv = load_csv(ROOT / "results/tables/improvement_vs_fifo.csv")
    exp_path = ROOT / "results/experiment_summary.json"
    exp = json.loads(exp_path.read_text(encoding="utf-8")) if exp_path.exists() else {}

    by_policy: dict = {}
    for r in summary:
        by_policy.setdefault(r["policy"], {})[r["metric"]] = {
            "mean": r["mean"],
            "std": r["std"],
            "ci_low": r["ci_low"],
            "ci_high": r["ci_high"],
            "n": int(r["n"] or 0),
        }

    payload = {
        "summary": summary,
        "by_policy": by_policy,
        "raw": raw,
        "improvement_vs_fifo": improv,
        "experiment": exp,
        "policies": ["fifo", "spt", "edd", "maskable_ppo", "dqn", "cp_sat"],
        "metrics": [
            {"id": "weighted_tardiness", "label": "Weighted tardiness", "lowerBetter": True},
            {"id": "makespan", "label": "Makespan", "lowerBetter": True},
            {"id": "mean_tardiness", "label": "Mean tardiness", "lowerBetter": True},
            {"id": "on_time_rate", "label": "On-time rate", "lowerBetter": False},
            {"id": "mean_utilization", "label": "Utilization", "lowerBetter": False},
            {"id": "throughput", "label": "Throughput", "lowerBetter": False},
            {"id": "mean_waiting_time", "label": "Waiting time", "lowerBetter": True},
            {"id": "mean_flow_time", "label": "Flow time", "lowerBetter": True},
        ],
        "policy_meta": {
            "fifo": {
                "name": "FIFO",
                "family": "Heuristic",
                "blurb": "Serve the lot waiting longest at the machine.",
            },
            "spt": {
                "name": "SPT",
                "family": "Heuristic",
                "blurb": "Prefer shorter remaining processing work.",
            },
            "edd": {
                "name": "EDD",
                "family": "Heuristic",
                "blurb": "Prioritize earliest due dates and higher priority lots.",
            },
            "maskable_ppo": {
                "name": "MaskablePPO",
                "family": "Reinforcement Learning",
                "blurb": "On-policy RL with invalid-action masking.",
            },
            "dqn": {
                "name": "DQN",
                "family": "Reinforcement Learning",
                "blurb": "Off-policy RL with valid-action Q selection.",
            },
            "cp_sat": {
                "name": "CP-SAT",
                "family": "Mathematical Optimization",
                "blurb": "Exact/feasible solver on a small deterministic model.",
            },
        },
    }

    out = ROOT / "dashboard/public/data/dashboard_data.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
    sys.exit(0)

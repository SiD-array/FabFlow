#!/usr/bin/env python
"""Run FIFO / SPT / EDD / CP-SAT baselines and print metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.policies import run_heuristic  # noqa: E402
from src.baselines.cp_sat import solve_cp_sat  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="results/tables/baselines_smoke.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out = {}
    for name in ("fifo", "spt", "edd"):
        res = run_heuristic(cfg, name, args.seed)
        out[name] = res.to_dict()
        logger.info(
            "%s: wtard=%.2f makespan=%.1f on_time=%.2f util=%.2f",
            name,
            res.weighted_tardiness,
            res.makespan,
            res.on_time_rate,
            res.mean_utilization,
        )

    cps = solve_cp_sat(cfg, seed=args.seed)
    out["cp_sat"] = cps.to_metrics()
    out["cp_sat"]["status"] = cps.status
    logger.info("cp_sat: status=%s obj=%.2f", cps.status, cps.objective)

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Train MaskablePPO and DQN for configured seeds."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.train_dqn import train_dqn  # noqa: E402
from src.agents.train_ppo import train_maskable_ppo  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--ppo-only", action="store_true")
    parser.add_argument("--dqn-only", action="store_true")
    parser.add_argument("--timesteps", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)

    if not args.dqn_only:
        for seed in cfg.get("training", {}).get("seeds", [0]):
            logger.info("=== MaskablePPO seed %s ===", seed)
            train_maskable_ppo(
                config=cfg,
                seed=int(seed),
                total_timesteps=args.timesteps,
                model_dir=args.model_dir,
            )

    if not args.ppo_only:
        for seed in cfg.get("dqn", {}).get("seeds", [0]):
            logger.info("=== DQN seed %s ===", seed)
            train_dqn(
                config=cfg,
                seed=int(seed),
                total_timesteps=args.timesteps,
                model_dir=args.model_dir,
            )


if __name__ == "__main__":
    main()

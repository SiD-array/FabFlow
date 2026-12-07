#!/usr/bin/env python
"""Evaluate all available policies and write results/figures."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.evaluate import evaluate_all  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--ppo-model", default=None)
    parser.add_argument("--dqn-model", default=None)
    args = parser.parse_args()
    summary = evaluate_all(
        config_path=args.config,
        model_dir=args.model_dir,
        out_dir=args.out_dir,
        ppo_model=args.ppo_model,
        dqn_model=args.dqn_model,
    )
    logger.info("Evaluation complete: %s", summary)


if __name__ == "__main__":
    main()

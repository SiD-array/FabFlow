"""Train MaskablePPO (sb3-contrib) on the fab scheduling environment."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from src.agents.action_masking import get_action_masks
from src.environment.fab_env import FabSchedulingEnv
from src.utils.config import load_config
from src.utils.logging import get_logger
from src.utils.seed import set_global_seed

logger = get_logger(__name__)


def mask_fn(env) -> np.ndarray:
    return get_action_masks(env)


def make_env(config: dict[str, Any], seed: int, rank: int = 0) -> Callable:
    def _init():
        env = FabSchedulingEnv(config=config)
        env = Monitor(env)
        # ActionMasker must be outermost so MaskablePPO can call action_masks()
        env = ActionMasker(env, mask_fn)
        env.reset(seed=seed + rank)
        return env

    return _init


def train_maskable_ppo(
    config: Optional[dict[str, Any]] = None,
    config_path: Optional[str] = None,
    seed: int = 0,
    total_timesteps: Optional[int] = None,
    model_dir: str | Path = "models",
    log_dir: str | Path = "results/ppo_logs",
    run_name: Optional[str] = None,
) -> MaskablePPO:
    config = config or load_config(config_path)
    tcfg = config.get("training", {})
    total_timesteps = int(total_timesteps or tcfg.get("total_timesteps", 20000))
    n_envs = int(tcfg.get("n_envs", 2))

    set_global_seed(seed)
    model_dir = Path(model_dir)
    log_dir = Path(log_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    name = run_name or f"maskable_ppo_seed{seed}"
    env = DummyVecEnv([make_env(config, seed, i) for i in range(n_envs)])

    model = MaskablePPO(
        "MlpPolicy",
        env,
        learning_rate=float(tcfg.get("learning_rate", 3e-4)),
        n_steps=int(tcfg.get("n_steps", 128)),
        batch_size=int(tcfg.get("batch_size", 64)),
        gamma=float(tcfg.get("gamma", 0.99)),
        ent_coef=float(tcfg.get("ent_coef", 0.01)),
        verbose=1,
        seed=seed,
        tensorboard_log=str(log_dir),
    )

    eval_env = DummyVecEnv([make_env(config, seed + 1000, 0)])
    eval_cb = MaskableEvalCallback(
        eval_env,
        best_model_save_path=str(model_dir / f"{name}_best"),
        log_path=str(log_dir / name),
        eval_freq=max(int(tcfg.get("eval_freq", 5000)) // n_envs, 1),
        n_eval_episodes=int(tcfg.get("n_eval_episodes", 3)),
        deterministic=True,
        render=False,
    )

    logger.info("Training MaskablePPO seed=%s timesteps=%s", seed, total_timesteps)
    model.learn(total_timesteps=total_timesteps, callback=eval_cb, progress_bar=False)

    out = model_dir / f"{name}.zip"
    model.save(str(out))
    logger.info("Saved model to %s", out)

    # MLflow optional
    try:
        import mlflow

        mlcfg = config.get("mlflow", {})
        mlflow.set_tracking_uri(mlcfg.get("tracking_uri", "mlruns"))
        mlflow.set_experiment(mlcfg.get("experiment_name", "fabflow-scheduling"))
        with mlflow.start_run(run_name=name):
            mlflow.log_params(
                {
                    "algo": "maskable_ppo",
                    "seed": seed,
                    "total_timesteps": total_timesteps,
                    "n_envs": n_envs,
                    "reward_mode": config.get("reward", {}).get("mode"),
                    "n_lots": config["fab"]["lots"]["n_lots"],
                }
            )
            mlflow.log_artifact(str(out))
    except Exception as exc:  # noqa: BLE001
        logger.warning("MLflow logging skipped: %s", exc)

    env.close()
    eval_env.close()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MaskablePPO on FabFlow")
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--model-dir", default="models")
    args = parser.parse_args()
    cfg = load_config(args.config)
    train_maskable_ppo(
        config=cfg,
        seed=args.seed,
        total_timesteps=args.timesteps,
        model_dir=args.model_dir,
    )


if __name__ == "__main__":
    main()

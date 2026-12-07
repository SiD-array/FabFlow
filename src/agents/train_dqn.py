"""
Train DQN (Stable-Baselines3) with valid-action selection.

IMPORTANT: SB3's DQN does not support action masks natively. During training we
use a custom ``MaskedDQN`` wrapper around predict / collect that filters invalid
actions. Invalid actions taken by the explorer receive an env-level penalty and
do not advance the simulator (see FabSchedulingEnv.step).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from src.agents.action_masking import get_action_masks, select_masked_action
from src.environment.fab_env import FabSchedulingEnv
from src.utils.config import load_config
from src.utils.logging import get_logger
from src.utils.seed import set_global_seed

logger = get_logger(__name__)


class ValidActionDQN(DQN):
    """DQN subclass that masks invalid actions during ``predict`` and exploration."""

    def predict(
        self,
        observation,
        state=None,
        episode_start=None,
        deterministic: bool = False,
        action_masks=None,
    ):
        # Use parent to get raw greedy action from Q-net, then re-select with mask
        obs = observation
        if isinstance(obs, dict):
            return super().predict(obs, state, episode_start, deterministic)

        import torch as th

        # Vectorized obs from DummyVecEnv: shape (n_envs, obs_dim)
        obs_arr = np.asarray(obs)
        single = obs_arr.ndim == 1
        if single:
            obs_arr = obs_arr[None, ...]

        actions = []
        device = self.device
        with th.no_grad():
            q_values = self.q_net(th.as_tensor(obs_arr).float().to(device)).cpu().numpy()

        for i, q in enumerate(q_values):
            mask = None
            if action_masks is not None:
                mask = np.asarray(action_masks[i] if np.asarray(action_masks).ndim > 1 else action_masks)
            else:
                # Best-effort: ask underlying env
                try:
                    env = self.env.envs[i] if hasattr(self.env, "envs") else self.env
                    mask = get_action_masks(env)
                except Exception:  # noqa: BLE001
                    mask = np.ones(self.action_space.n, dtype=bool)

            eps = 0.0 if deterministic else float(self.exploration_rate)
            actions.append(select_masked_action(q, mask, epsilon=eps))

        act = np.array(actions)
        if single:
            return act[0], state
        return act, state

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        # Override exploration sampling to prefer valid actions when possible.
        # SB3 expects (actions, buffer_actions) both as ndarrays.
        if self.num_timesteps < learning_starts and not (self.use_sde and self.sde_sample_freq > 0):
            actions = np.array([self.action_space.sample() for _ in range(n_envs)])
            try:
                for i in range(n_envs):
                    env = self.env.envs[i]
                    mask = get_action_masks(env)
                    if mask.any() and not mask[int(actions[i])]:
                        actions[i] = int(np.random.choice(np.flatnonzero(mask)))
            except Exception:  # noqa: BLE001
                pass
            return actions, actions
        return super()._sample_action(learning_starts, action_noise=action_noise, n_envs=n_envs)


def make_env(config: dict[str, Any], seed: int, rank: int = 0) -> Callable:
    def _init():
        env = FabSchedulingEnv(config=config)
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env

    return _init


def train_dqn(
    config: Optional[dict[str, Any]] = None,
    config_path: Optional[str] = None,
    seed: int = 0,
    total_timesteps: Optional[int] = None,
    model_dir: str | Path = "models",
    log_dir: str | Path = "results/dqn_logs",
    run_name: Optional[str] = None,
) -> ValidActionDQN:
    config = config or load_config(config_path)
    dcfg = config.get("dqn", {})
    total_timesteps = int(total_timesteps or dcfg.get("total_timesteps", 20000))

    set_global_seed(seed)
    model_dir = Path(model_dir)
    log_dir = Path(log_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    name = run_name or f"dqn_seed{seed}"

    env = DummyVecEnv([make_env(config, seed, 0)])
    model = ValidActionDQN(
        "MlpPolicy",
        env,
        learning_rate=float(dcfg.get("learning_rate", 1e-4)),
        buffer_size=int(dcfg.get("buffer_size", 10000)),
        learning_starts=int(dcfg.get("learning_starts", 500)),
        batch_size=int(dcfg.get("batch_size", 64)),
        gamma=float(dcfg.get("gamma", 0.99)),
        exploration_fraction=float(dcfg.get("exploration_fraction", 0.3)),
        exploration_final_eps=float(dcfg.get("exploration_final_eps", 0.05)),
        target_update_interval=int(dcfg.get("target_update_interval", 500)),
        verbose=1,
        seed=seed,
        tensorboard_log=str(log_dir),
    )

    eval_env = DummyVecEnv([make_env(config, seed + 1000, 0)])
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(model_dir / f"{name}_best"),
        log_path=str(log_dir / name),
        eval_freq=2000,
        n_eval_episodes=3,
        deterministic=True,
    )

    logger.info("Training DQN (valid-action selection) seed=%s timesteps=%s", seed, total_timesteps)
    model.learn(total_timesteps=total_timesteps, callback=eval_cb, progress_bar=False)

    out = model_dir / f"{name}.zip"
    model.save(str(out))
    logger.info("Saved DQN model to %s", out)

    try:
        import mlflow

        mlcfg = config.get("mlflow", {})
        mlflow.set_tracking_uri(mlcfg.get("tracking_uri", "mlruns"))
        mlflow.set_experiment(mlcfg.get("experiment_name", "fabflow-scheduling"))
        with mlflow.start_run(run_name=name):
            mlflow.log_params(
                {
                    "algo": "dqn_valid_action",
                    "seed": seed,
                    "total_timesteps": total_timesteps,
                    "reward_mode": config.get("reward", {}).get("mode"),
                }
            )
            mlflow.log_artifact(str(out))
    except Exception as exc:  # noqa: BLE001
        logger.warning("MLflow logging skipped: %s", exc)

    env.close()
    eval_env.close()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DQN on FabFlow")
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--model-dir", default="models")
    args = parser.parse_args()
    cfg = load_config(args.config)
    train_dqn(config=cfg, seed=args.seed, total_timesteps=args.timesteps, model_dir=args.model_dir)


if __name__ == "__main__":
    main()

"""Plot generation for evaluation results."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def plot_metric_comparison(
    summary_df: pd.DataFrame,
    metric: str,
    out_path: str | Path,
    title: str | None = None,
) -> Path:
    out_path = Path(out_path)
    _ensure_dir(out_path.parent)
    sub = summary_df[summary_df["metric"] == metric].copy()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=sub, x="policy", y="mean", ax=ax, color="#2F6F8F")
    ax.errorbar(
        x=np.arange(len(sub)),
        y=sub["mean"],
        yerr=[sub["mean"] - sub["ci_low"], sub["ci_high"] - sub["mean"]],
        fmt="none",
        ecolor="black",
        capsize=4,
    )
    ax.set_title(title or metric.replace("_", " ").title())
    ax.set_ylabel(metric)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def plot_learning_curve(rewards: list[float], out_path: str | Path, title: str = "Learning curve") -> Path:
    out_path = Path(out_path)
    _ensure_dir(out_path.parent)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(rewards, color="#2F6F8F")
    if len(rewards) >= 10:
        window = max(5, len(rewards) // 20)
        kernel = np.ones(window) / window
        smooth = np.convolve(rewards, kernel, mode="valid")
        ax.plot(range(window - 1, window - 1 + len(smooth)), smooth, color="#C46B3A", label="smoothed")
        ax.legend()
    ax.set_title(title)
    ax.set_xlabel("Episode / checkpoint")
    ax.set_ylabel("Return")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def plot_utilization(util_map: dict[str, float], out_path: str | Path) -> Path:
    out_path = Path(out_path)
    _ensure_dir(out_path.parent)
    fig, ax = plt.subplots(figsize=(8, 4))
    keys = list(util_map.keys())
    vals = [util_map[k] for k in keys]
    ax.bar(keys, vals, color="#3D8B6E")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Utilization")
    ax.set_title("Machine utilization")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def plot_tardiness_by_policy(raw_df: pd.DataFrame, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    _ensure_dir(out_path.parent)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=raw_df, x="policy", y="weighted_tardiness", ax=ax, color="#D9E6EE")
    ax.set_title("Weighted tardiness by policy")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path

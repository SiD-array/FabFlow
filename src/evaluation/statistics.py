"""Statistical summaries and confidence intervals."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from scipy import stats


def summarize(values: Iterable[float], confidence: float = 0.95) -> dict[str, float]:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n": 0,
        }
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n > 1 and std > 0:
        sem = float(stats.sem(arr))
        ci = stats.t.interval(confidence, n - 1, loc=mean, scale=sem)
        ci_low, ci_high = float(ci[0]), float(ci[1])
    else:
        ci_low = ci_high = mean
    return {"mean": mean, "std": std, "ci_low": ci_low, "ci_high": ci_high, "n": n}


def relative_improvement(baseline: float, value: float, lower_is_better: bool = True) -> float:
    if baseline == 0:
        return 0.0
    if lower_is_better:
        return (baseline - value) / abs(baseline) * 100.0
    return (value - baseline) / abs(baseline) * 100.0

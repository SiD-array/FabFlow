#!/usr/bin/env python
"""Generate a markdown experiment report from results/."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="results/EXPERIMENT_REPORT.md")
    args = parser.parse_args()
    results = Path(args.results)
    summary_path = results / "experiment_summary.json"
    summary = {}
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

    lines = ["# FabFlow Experiment Report", ""]
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Policies evaluated: {summary.get('policies_evaluated', [])}")
    lines.append(f"- Evaluation seeds: {summary.get('seeds', [])}")
    lines.append(f"- Incomplete: {summary.get('incomplete', [])}")
    best = summary.get("best_by_weighted_tardiness")
    if best:
        lines.append(
            f"- Best weighted tardiness (all methods): **{best['policy']}** "
            f"(mean={best['mean']:.3f}, 95% CI [{best['ci_low']:.3f}, {best['ci_high']:.3f}])"
        )
    sbest = summary.get("best_stochastic_weighted_tardiness")
    if sbest:
        lines.append(
            f"- Best on full stochastic SimPy env: **{sbest['policy']}** "
            f"(mean={sbest['mean']:.3f}, 95% CI [{sbest['ci_low']:.3f}, {sbest['ci_high']:.3f}])"
        )
    lines.append(
        "- Note: CP-SAT uses a smaller deterministic model (no breakdowns/setups); "
        "it is not directly comparable to stochastic SimPy policies."
    )
    lines.append("")

    summary_csv = results / "tables" / "summary_metrics.csv"
    if summary_csv.exists():
        df = pd.read_csv(summary_csv)
        lines.append("## Metric table (mean ± std)")
        lines.append("")
        pivot = df.pivot_table(index="policy", columns="metric", values="mean")
        lines.append(pivot.to_markdown())
        lines.append("")

    improv = results / "tables" / "improvement_vs_fifo.csv"
    if improv.exists():
        idf = pd.read_csv(improv)
        lines.append("## Improvement vs FIFO (%)")
        lines.append("")
        sub = idf[idf["metric"].isin(["weighted_tardiness", "makespan", "on_time_rate"])]
        lines.append(sub.to_markdown(index=False))
        lines.append("")

    lines.append("## Figures")
    lines.append("")
    fig_dir = results / "figures"
    if fig_dir.exists():
        for p in sorted(fig_dir.glob("*.png")):
            lines.append(f"- `{p.as_posix()}`")
    lines.append("")
    lines.append(
        "> All metrics are from executed runs. Incomplete methods are listed explicitly."
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

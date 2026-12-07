# FabFlow Experiment Report

## Summary

- Policies evaluated: ['cp_sat', 'dqn', 'edd', 'fifo', 'maskable_ppo', 'spt']
- Evaluation seeds: [100, 101, 102, 103, 104]
- Incomplete: []
- Best weighted tardiness (all methods): **cp_sat** (mean=2.600, 95% CI [-0.120, 5.320])
- Best on full stochastic SimPy env: **spt** (mean=547.477, 95% CI [478.803, 616.150])
- Note: CP-SAT uses a smaller deterministic model (no breakdowns/setups); it is not directly comparable to stochastic SimPy policies.

## Metric table (mean ± std)

| policy       |   makespan |   mean_flow_time |   mean_tardiness |   mean_utilization |   mean_waiting_time |   on_time_rate |   throughput |   weighted_tardiness |
|:-------------|-----------:|-----------------:|-----------------:|-------------------:|--------------------:|---------------:|-------------:|---------------------:|
| cp_sat       |     49.6   |          49.6    |           0.28   |           0        |              0      |           0.84 |     10.1446  |                2.6   |
| dqn          |    118.847 |          66.6746 |          30.2426 |           0.402341 |             25.4685 |           0    |      8.4618  |              663.633 |
| edd          |    118.422 |          60.4752 |          24.0492 |           0.404476 |             19.773  |           0.04 |      8.50039 |              547.477 |
| fifo         |    108.986 |          65.4237 |          28.9939 |           0.438837 |             24.332  |           0.02 |      9.22566 |              658.781 |
| maskable_ppo |    128.443 |          69.9411 |          33.5113 |           0.374985 |             28.9984 |           0.02 |      7.88162 |              746.19  |
| spt          |    118.422 |          60.4752 |          24.0492 |           0.404476 |             19.773  |           0.04 |      8.50039 |              547.477 |

## Improvement vs FIFO (%)

| policy       | metric             |   fifo_mean |   policy_mean |   pct_improvement_vs_fifo |
|:-------------|:-------------------|------------:|--------------:|--------------------------:|
| spt          | weighted_tardiness |     658.781 |       547.477 |                 16.8954   |
| spt          | makespan           |     108.986 |       118.422 |                 -8.65876  |
| spt          | on_time_rate       |       0.02  |         0.04  |                100        |
| edd          | weighted_tardiness |     658.781 |       547.477 |                 16.8954   |
| edd          | makespan           |     108.986 |       118.422 |                 -8.65876  |
| edd          | on_time_rate       |       0.02  |         0.04  |                100        |
| maskable_ppo | weighted_tardiness |     658.781 |       746.19  |                -13.2684   |
| maskable_ppo | makespan           |     108.986 |       128.443 |                -17.8537   |
| maskable_ppo | on_time_rate       |       0.02  |         0.02  |                  0        |
| dqn          | weighted_tardiness |     658.781 |       663.633 |                 -0.736565 |
| dqn          | makespan           |     108.986 |       118.847 |                 -9.0481   |
| dqn          | on_time_rate       |       0.02  |         0     |               -100        |
| cp_sat       | weighted_tardiness |     658.781 |         2.6   |                 99.6053   |
| cp_sat       | makespan           |     108.986 |        49.6   |                 54.4894   |
| cp_sat       | on_time_rate       |       0.02  |         0.84  |               4100        |

## Figures

- `results/figures/compare_makespan.png`
- `results/figures/compare_mean_utilization.png`
- `results/figures/compare_on_time_rate.png`
- `results/figures/compare_throughput.png`
- `results/figures/compare_weighted_tardiness.png`
- `results/figures/dqn_learning_curve.png`
- `results/figures/fifo_utilization.png`
- `results/figures/ppo_learning_curve.png`
- `results/figures/tardiness_boxplot.png`

> All metrics are from executed runs. Incomplete methods are listed explicitly.
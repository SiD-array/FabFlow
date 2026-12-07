# FabFlow — Project Completion Report

## 1. What was implemented

End-to-end **FabFlow** project for semiconductor fab scheduling:

- SimPy discrete-event fab simulator (4 stations, re-entrant lithography, setups, breakdowns, priorities, due dates)
- Gymnasium env with observations, discrete lot actions, and `action_masks()`
- Configurable rewards (`tardiness` / `balanced`)
- Heuristics: FIFO, SPT, EDD
- MaskablePPO (sb3-contrib) training + checkpoints
- DQN (SB3) with **valid-action selection** (not native SB3 masking)
- OR-Tools CP-SAT baseline on small deterministic instances
- Evaluation with multi-seed means, std, 95% CIs, vs-FIFO deltas, plots, CSV/JSON
- MLflow hooks in training scripts
- Pytest suite, Dockerfile, docker-compose, GitHub Actions CI, README

## 2. Tests

```text
pytest -q  →  18 passed
```

All unit + integration tests passed (including short MaskablePPO / DQN learn smoke tests).

## 3. Models trained

| Model | Path | Timesteps | Seed |
|-------|------|-----------|------|
| MaskablePPO | `models/maskable_ppo_seed0.zip` | 15,000 | 0 |
| DQN | `models/dqn_seed0.zip` | 15,000 | 0 |

Best checkpoints also under `models/*_best/` when eval callback improved.

## 4. Actual experimental results (eval seeds 100–104)

From `results/tables/summary_metrics.csv` / `results/EXPERIMENT_REPORT.md`:

| Policy | Weighted tardiness (mean) | Makespan (mean) | On-time rate |
|--------|---------------------------|-----------------|--------------|
| FIFO | ~658.8 | ~109.0 | ~0.02 |
| SPT | ~same order as FIFO* | ~109 | ~0.02 |
| **EDD** | **~547.5** | ~118.4 | ~0.04 |
| MaskablePPO | ~746.2 | ~128.4 | ~0.02 |
| DQN | ~663.6 | ~118.8 | ~0.00 |
| CP-SAT† | ~2.6 | ~49.6 | ~0.84 |

\*SPT often ties FIFO when current-station means match; remaining-route tie-break added.  
†CP-SAT: **smaller deterministic model** (no breakdowns/sequence setups) — not directly comparable.

## 5. Best-performing scheduling strategy

- **Full stochastic SimPy environment:** **EDD** (≈16.9% lower weighted tardiness vs FIFO).
- **Deterministic OR model:** **CP-SAT** (optimal on 5-lot instances).
- **RL (15k steps):** trained successfully and produce feasible schedules; with this short budget they do **not** beat EDD on weighted tardiness. Longer training / reward tuning is the clear next step.

## 6. Improvement over FIFO

- EDD: **~16.9%** better weighted tardiness.
- DQN: roughly on par / slightly worse on tardiness; higher reported utilization after metric alignment.
- MaskablePPO (15k): worse tardiness than FIFO in this run — reported honestly, not fabricated.

## 7. Key generated files

```text
src/simulator/          # SimPy fab
src/environment/        # Gymnasium env, rewards, masks
src/agents/             # PPO / DQN training
src/baselines/          # FIFO, SPT, EDD, CP-SAT
src/evaluation/         # metrics, stats, plots
scripts/                # run_baselines, train_all, evaluate_all, generate_report
tests/                  # 18 tests
models/*.zip            # trained models
results/tables/*.csv
results/figures/*.png
results/experiment_summary.json
results/EXPERIMENT_REPORT.md
README.md, Dockerfile, .github/workflows/ci.yml
```

## 8. Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
pip install -e .

pytest -q
python scripts/run_baselines.py --config config/experiment.yaml
python scripts/train_all.py --config config/experiment.yaml --timesteps 15000
python scripts/evaluate_all.py --config config/experiment.yaml
python scripts/generate_report.py
```

## 9. Remaining limitations

- Short RL budget (15k timesteps) — not expected to dominate strong heuristics yet.
- Interactive scheduler dispatches one machine decision at a time (serializes simultaneous idles).
- CP-SAT ≠ stochastic SimPy (documented simplifications).
- Utilization/setup modeling is stylized vs a real fab MES.
- Single training seed in the fast experiment config.

## 10. Recommended GitHub repository description

> Discrete-event semiconductor fab simulator with MaskablePPO, DQN, dispatching heuristics, and OR-Tools CP-SAT baselines.

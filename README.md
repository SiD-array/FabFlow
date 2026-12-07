# FabFlow

**Reinforcement Learning for Semiconductor Fab Scheduling**

FabFlow is a portfolio-quality research/engineering project that combines discrete-event simulation, Reinforcement Learning, classical dispatching heuristics, and mathematical optimization for semiconductor fabrication (fab) scheduling.

> Recommended GitHub description: *Discrete-event semiconductor fab simulator with MaskablePPO, DQN, dispatching heuristics, and OR-Tools CP-SAT baselines.*

---

## 1. Project overview

Semiconductor fabs schedule lots across tools with re-entrant process flows, sequence-dependent setups, stochastic processing times, and machine failures. FabFlow provides:

1. A **SimPy** fab simulator (stations, lots, setups, breakdowns, re-entrancy).
2. A **Gymnasium** scheduling environment with **action masking**.
3. **MaskablePPO** (sb3-contrib) and **DQN** (SB3 + valid-action selection).
4. Heuristic baselines: **FIFO**, **SPT**, **EDD**.
5. An **OR-Tools CP-SAT** baseline on small deterministic instances.
6. Evaluation with confidence intervals, plots, CSV/JSON, and **MLflow** tracking.
7. Tests, Docker, and GitHub Actions CI.

---

## 2. Problem statement

Given a set of lots with routes, priorities, and due dates, decide which waiting lot to process next on each idle machine to:

- minimize weighted tardiness,
- improve throughput and on-time delivery,
- maintain healthy machine utilization,
- avoid unnecessary setup changes.

---

## 3. Why semiconductor scheduling is hard

- **Re-entrant flows**: lots revisit earlier stations (e.g., lithography).
- **Competing objectives**: tardiness vs utilization vs setups.
- **Uncertainty**: process-time noise and breakdowns.
- **Combinatorial action spaces**: many lot–machine assignments, most invalid at any time.
- **Exact OR methods** scale poorly; heuristics are fast but myopic; RL can learn reactive policies under uncertainty.

---

## 4. System architecture

```mermaid
flowchart TB
  CFG[YAML config] --> SIM[SimPy FabSimulator]
  SIM --> ENV[Gymnasium FabSchedulingEnv]
  ENV --> MASK[Action masks]
  ENV --> REW[Reward modules]
  MASK --> PPO[MaskablePPO]
  MASK --> DQN[DQN + valid-action selection]
  SIM --> HEUR[FIFO / SPT / EDD]
  CFG --> CPSAT[OR-Tools CP-SAT]
  PPO --> EVAL[Evaluation]
  DQN --> EVAL
  HEUR --> EVAL
  CPSAT --> EVAL
  EVAL --> MLF[MLflow]
  EVAL --> FIG[Figures / CSV / JSON]
```

---

## 5. Simulation assumptions

| Aspect | Assumption |
|--------|------------|
| Stations | Lithography, Etch, Deposition, Metrology |
| Machines | Configurable parallel tools per station |
| Routes | `standard` (re-entrant lithography) and `short` |
| Lots | 10–12 by default; priorities ∈ {1,2,3}; staggered releases |
| Processing | Gaussian around station mean (clipped ≥ 0.5) |
| Setups | Sequence-dependent by lot family |
| Breakdowns | Exponential TTF / repair (deferred if busy) |
| Horizon | Fixed simulation horizon (config) |

---

## 6. RL formulation

- **State**: normalized vector of time, machine status/availability/queues/setup, lot progress/priorities/due-date slack, pending machine indicator.
- **Decision points**: whenever an idle machine has eligible waiting lots.
- **Action**: discrete `lot_id` to start on the pending machine.
- **Transition**: SimPy advances through setup + processing until the next decision or termination.
- **Episode end**: all lots complete, horizon reached, or max steps.

### Observation space

`Box(-2, 2, shape=(1 + 6M + 8L + M,))` for `M` machines and `L` lots (normalized features).

### Action space

`Discrete(L)` — select a lot index. Invalid indices are masked.

### Action masking

Masks forbid:

- unavailable / non-pending machines (selection is lot-only for the pending machine),
- lots whose current station ≠ pending machine station,
- lots not waiting (prerequisites incomplete or already finished).

**MaskablePPO** uses `sb3-contrib` masks natively.  
**DQN**: standard SB3 DQN does **not** support masks; FabFlow implements **valid-action ε-greedy** over Q-values (`ValidActionDQN` / `select_masked_action`). Invalid actions also receive an environment penalty.

### Reward function

Two modes (`config.reward.mode`):

| Mode | Intent |
|------|--------|
| `tardiness` | Completion bonus − weighted tardiness pressure − idle penalty |
| `balanced` | Weighted mix of throughput, tardiness, waiting, utilization, setups |

Weights are configurable in `config/default.yaml`. Rewards are incremental between decisions, with a small terminal KPI bonus. The design avoids rewarding early episode termination or systematic idling.

---

## 7. Algorithms

| Method | Role |
|--------|------|
| FIFO / SPT / EDD | Fast reactive heuristics |
| MaskablePPO | On-policy RL with action masks |
| DQN + valid-action selection | Off-policy RL with replay buffer |
| CP-SAT | Exact/feasible OR on small deterministic instances |

### OR-Tools formulation (summary)

- Optional intervals assign each operation to a compatible machine.
- Precedence within each lot; no-overlap per machine.
- Release-time constraints; minimize weighted tardiness or makespan.
- **Simplifications vs SimPy**: deterministic times, no breakdowns, no sequence-dependent setups.
- Solver status reported as `optimal` / `feasible` / `unknown` / `infeasible`.

---

## 8. Trade-offs

| Approach | Strength | Weakness |
|----------|----------|----------|
| Heuristics | Fast, interpretable | Myopic, limited adaptability |
| RL | Handles stochastic reactive control | Needs training compute; sensitive to reward design |
| CP-SAT | Strong on small deterministic models | Does not scale to full stochastic fab; model mismatch |

---

## 9. Installation

Requires **Python 3.11+** (3.11 recommended).

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

---

## 10. Usage

```bash
# Heuristic + CP-SAT smoke run
python scripts/run_baselines.py --config config/experiment.yaml

# Train MaskablePPO and DQN (fast experiment config)
python scripts/train_all.py --config config/experiment.yaml --timesteps 20000

# Evaluate all available policies
python scripts/evaluate_all.py --config config/experiment.yaml

# Markdown report from results/
python scripts/generate_report.py
```

Train a single seed:

```bash
python -m src.agents.train_ppo --config config/experiment.yaml --seed 0
python -m src.agents.train_dqn --config config/experiment.yaml --seed 0
```

Tests:

```bash
pytest -q
```

---

## 11. Interactive dashboard

An explainer website lives in `dashboard/` (Vite + React). It visualizes the fab floor, action masking, and real evaluation metrics.

```bash
python scripts/sync_dashboard_data.py
cd dashboard
npm install
npm run dev
```

Then open `http://localhost:5173`. Details: `dashboard/README.md`.

---

## 12. Docker

```bash
docker build -t fabflow .
docker run --rm fabflow
# or
docker compose run --rm fabflow pytest -q
```

---

## 13. Experimental methodology

- Training seeds and evaluation seeds are separated (`training.seeds` vs `evaluation.seeds`).
- Policies are compared on identical evaluation seeds.
- Metrics: mean/weighted tardiness, flow time, makespan, throughput, utilization, on-time rate, waiting time.
- Reports include mean, std, and 95% confidence intervals, plus % improvement vs FIFO.
- **Results are never fabricated** — incomplete runs are marked in `results/experiment_summary.json`.

See `results/EXPERIMENT_REPORT.md` after running evaluation.

### Latest executed results (fast experiment config, 5 eval seeds)

| Policy | Mean weighted tardiness | Notes |
|--------|-------------------------|-------|
| EDD | **best among SimPy policies** (~17% better than FIFO) | Strong due-date heuristic |
| FIFO / SPT | baseline | SPT may tie FIFO when station means match |
| DQN (15k steps) | near FIFO | Valid-action selection; needs longer training |
| MaskablePPO (15k steps) | behind EDD | Learns feasible policy; short budget |
| CP-SAT | lowest on its **own** deterministic model | Not directly comparable to stochastic SimPy |

Figures: `results/figures/`. Raw tables: `results/tables/`.

---

## 14. MLflow

Training scripts log parameters and model artifacts when MLflow is available:

```bash
mlflow ui --backend-store-uri mlruns
```

---

## 15. Limitations

- Fab size is intentionally small for one-day reproducibility.
- Interactive SimPy stepping uses a 0.5 time-unit polling granularity.
- CP-SAT instance ≠ full stochastic simulator.
- Short default timesteps favor demonstration over SOTA performance.
- DQN masking is custom (not native SB3).

---

## 16. Future improvements

- Larger multi-bay fab models and calendar maintenance.
- Hierarchical / multi-agent RL across bays.
- Domain randomization and sim-to-real transfer studies.
- Warm-start RL from CP-SAT schedules on deterministic slices.

---

## License

MIT — see `LICENSE`.

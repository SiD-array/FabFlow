# Project: Reinforcement Learning for Semiconductor Fab Scheduling

## Your Role

Act as a Senior Machine Learning Engineer, Reinforcement Learning Researcher, Operations Research Specialist, and Python Software Architect.

Your task is to design, implement, test, train, evaluate, and document a complete, portfolio-quality project demonstrating the application of Reinforcement Learning (RL), Operations Research (OR), and Machine Learning to semiconductor manufacturing scheduling.

You must work autonomously within the current Cursor workspace. Do not merely provide code snippets, explanations, or implementation suggestions. Actually create the project structure, implement the code, execute it, debug errors, run tests, train models, evaluate results, and produce the final documentation.

I want to complete the entire project in ONE DAY. Therefore, prioritize a functional end-to-end implementation, efficient experimentation, reproducibility, and engineering quality over unnecessary complexity.

---

# 1. Project Objective

Build a discrete-event semiconductor fabrication (fab) scheduling simulator and use Reinforcement Learning to optimize production scheduling.

The simulated fab should contain:

- Multiple machines and processing stations.
- Multiple production lots.
- Sequential processing stages.
- Re-entrant manufacturing flows where lots return to previously visited machines.
- Different processing times depending on machine and operation.
- Machine setup times and sequence-dependent setup costs.
- Machine breakdowns and maintenance periods.
- Different lot priorities.
- Different due dates.
- Machine availability constraints.
- Queue management and scheduling decisions.

The ultimate objective is to minimize production tardiness, improve throughput, and optimize machine utilization.

The project must compare traditional scheduling heuristics, Reinforcement Learning approaches, and Mathematical Optimization.

# 2. Technology Stack

Use the following technologies:

- Python 3.11+
- SimPy: Discrete-event manufacturing simulation.
- Gymnasium: RL environment.
- Stable-Baselines3: PPO and DQN implementations.
- sb3-contrib: MaskablePPO implementation.
- OR-Tools: CP-SAT optimization baseline.
- NumPy and Pandas: Data processing.
- Matplotlib and Seaborn: Visualization.
- Scikit-learn: Statistical evaluation utilities if necessary.
- MLflow: Experiment tracking.
- Pytest: Unit and integration testing.
- Docker: Containerization.
- GitHub Actions: CI/CD.

Use compatible package versions and create a requirements.txt with pinned or appropriately constrained dependencies.

IMPORTANT:
Stable-Baselines3's standard DQN does not support action masking. Do not incorrectly claim otherwise. Implement action masking for MaskablePPO using sb3-contrib. For DQN, implement a valid-action selection mechanism that prevents invalid scheduling actions, and clearly document this implementation.

# 3. Project Architecture

Create a clean, modular repository with the following structure:

fab-rl-scheduling/
│
├── config/
│   ├── default.yaml
│   └── experiment.yaml
│
├── src/
│   ├── simulator/
│   │   ├── fab.py
│   │   ├── machine.py
│   │   ├── lot.py
│   │   ├── operations.py
│   │   └── events.py
│   │
│   ├── environment/
│   │   ├── fab_env.py
│   │   ├── observations.py
│   │   ├── action_space.py
│   │   └── reward.py
│   │
│   ├── agents/
│   │   ├── train_ppo.py
│   │   ├── train_dqn.py
│   │   ├── policies.py
│   │   └── action_masking.py
│   │
│   ├── baselines/
│   │   ├── fifo.py
│   │   ├── spt.py
│   │   ├── edd.py
│   │   └── cp_sat.py
│   │
│   ├── evaluation/
│   │   ├── evaluate.py
│   │   ├── metrics.py
│   │   ├── statistics.py
│   │   └── visualizations.py
│   │
│   └── utils/
│       ├── seed.py
│       ├── config.py
│       └── logging.py
│
├── tests/
│   ├── test_simulator.py
│   ├── test_environment.py
│   ├── test_action_masking.py
│   ├── test_reward.py
│   ├── test_baselines.py
│   └── test_integration.py
│
├── scripts/
│   ├── run_baselines.py
│   ├── train_all.py
│   ├── evaluate_all.py
│   └── generate_report.py
│
├── results/
│   ├── figures/
│   ├── tables/
│   └── experiment_summary.json
│
├── models/
├── .github/workflows/ci.yml
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore

You may adjust the structure if a more practical implementation is necessary, but preserve separation between simulation, environment, agents, baselines, and evaluation.

# 4. Day-1 to Day-7 Tasks — Complete in One Session

## Task 1: Build the SimPy Fab Simulator

Implement a discrete-event simulation.

Requirements:

1. Model at least 4 processing stations and 10–20 lots.
2. Include at least 3 different processing stages.
3. Include a re-entrant route where at least one lot revisits an earlier processing station.
4. Model processing time variability.
5. Include machine setup times, including sequence-dependent setup times.
6. Introduce stochastic machine breakdowns and repair times.
7. Support lot priorities and due dates.
8. Track machine utilization, queue lengths, waiting times, completion times, and throughput.
9. Make all stochastic behavior reproducible using configurable random seeds.

Ensure the simulation correctly handles simultaneous events, resource availability, interrupted processing, and machine recovery.

Implement FIFO, Shortest Processing Time (SPT), and Earliest Due Date (EDD) scheduling policies.

## Task 2: Develop the Gymnasium Environment

Wrap the simulator in a valid Gymnasium-compatible environment.

Implement:

- reset()
- step()
- render() if useful
- action_space
- observation_space
- action_masks()

Define a practical scheduling action space that allows the agent to select a feasible lot-machine-operation assignment.

Observations should include:

- Current simulation time.
- Machine status.
- Machine availability.
- Queue lengths.
- Lot processing progress.
- Remaining processing times.
- Lot priorities.
- Remaining time until due dates.
- Machine setup state.
- Breakdown status.

Use normalized numerical observations wherever practical.

Action masking must prevent:

- Selecting unavailable machines.
- Scheduling lots whose prerequisites are incomplete.
- Scheduling already completed operations.
- Assigning incompatible machine-operation combinations.

Verify that observations and actions satisfy Gymnasium's API requirements.

## Task 3: Design the Reward Function

Create a configurable reward function.

The primary reward should incentivize:

- Lower weighted tardiness.
- Higher throughput.
- Lower waiting time.
- Better machine utilization.
- Fewer unnecessary setup changes.

Avoid reward functions that unintentionally encourage the agent to idle machines or terminate episodes prematurely.

Implement at least two reward configurations:

A. Tardiness-focused reward.

B. Balanced reward combining tardiness, throughput, and utilization.

Document reward components and their relative weights.

## Task 4: Train MaskablePPO

Use sb3-contrib's MaskablePPO.

Requirements:

- Implement a training pipeline.
- Support multiple random seeds.
- Save checkpoints.
- Track training rewards.
- Record episode statistics.
- Generate learning curves.
- Save the final trained model.

Use a small computationally practical configuration initially. Allow training timesteps and environment sizes to be configured through YAML or CLI arguments.

Verify that the agent actually learns rather than simply completing a training loop.

## Task 5: Implement DQN

Implement DQN using Stable-Baselines3.

Requirements:

- Use a discrete action space.
- Handle invalid actions through valid-action selection or a documented action-masking mechanism.
- Maintain an experience replay buffer.
- Configure exploration and learning schedules.
- Save model checkpoints.
- Compare performance against PPO.

Do not assume that standard SB3 DQN natively supports Gymnasium action masks.

## Task 6: Implement OR-Tools CP-SAT

Build a mathematical optimization baseline for small scheduling instances.

Model:

- Operation precedence constraints.
- Machine capacity constraints.
- Processing times.
- Due dates.
- Makespan or tardiness objective.

Use CP-SAT to generate an optimized schedule for small deterministic instances.

Clearly distinguish between:
- Exact or optimal solutions.
- Feasible solutions.
- Time-limited best-known solutions.

Explain any simplifications between the CP-SAT model and the full stochastic SimPy simulator.

The goal is to demonstrate how Reinforcement Learning and Mathematical Optimization can complement each other.

## Task 7: Experimental Evaluation

Create a comprehensive evaluation framework.

Compare:

1. FIFO
2. SPT
3. EDD
4. MaskablePPO
5. DQN
6. OR-Tools CP-SAT on compatible small instances

Use fixed evaluation seeds that are separate from training seeds.

Calculate:

- Mean tardiness.
- Weighted tardiness.
- Average flow time.
- Makespan.
- Throughput.
- Machine utilization.
- On-time delivery percentage.
- Average waiting time.

Use multiple independent evaluation seeds.

Report:
- Mean performance.
- Standard deviation.
- 95% confidence intervals.
- Relative improvement over FIFO.
- Statistical comparisons where appropriate.

Ensure every policy is evaluated on identical test instances.

Generate:

- Learning curves.
- Algorithm comparison charts.
- Machine utilization charts.
- Tardiness comparison plots.
- Performance tables.

Store numerical results as CSV and JSON.

IMPORTANT: Never fabricate experimental results. Every reported metric must come from actual executed experiments. If a method cannot be trained or evaluated within the available time, clearly identify it as incomplete rather than inventing results.

# 5. MLflow Experiment Tracking

Integrate MLflow.

Track:

- Algorithm.
- Hyperparameters.
- Random seed.
- Training timesteps.
- Reward configuration.
- Training rewards.
- Evaluation metrics.
- Model artifacts.
- Experiment configuration.

Ensure experiments can be reproduced from logged parameters.

# 6. Software Engineering and Testing

Implement comprehensive tests.

Test:

- Lot progression through operations.
- Re-entrant routing.
- Machine availability.
- Setup time calculations.
- Breakdown and repair behavior.
- Scheduling feasibility.
- Action masking.
- Reward calculation.
- Gymnasium environment compliance.
- Reproducibility.
- Baseline scheduling policies.
- End-to-end training and evaluation on a tiny instance.

Run pytest and resolve all critical failures.

Also use Gymnasium/SB3 environment checking utilities wherever compatible with the custom environment.

# 7. Docker and GitHub Actions

Create:

- Dockerfile.
- docker-compose.yml if useful.
- requirements.txt.
- GitHub Actions workflow.

The CI workflow should:

1. Install dependencies.
2. Run linting or basic code-quality checks.
3. Execute unit tests.
4. Execute lightweight integration tests.

Do not run lengthy RL training inside CI.

# 8. README and Documentation

Create a professional GitHub README containing:

1. Project overview.
2. Problem statement.
3. Why semiconductor scheduling is challenging.
4. System architecture.
5. Simulation assumptions.
6. RL formulation.
7. Observation space.
8. Action space.
9. Reward function.
10. Algorithm descriptions.
11. OR-Tools optimization formulation.
12. Experimental methodology.
13. Results and visualizations.
14. Installation instructions.
15. Usage examples.
16. Docker instructions.
17. Limitations.
18. Future improvements.

Include an architecture diagram using Mermaid.

Explain the trade-offs between heuristic scheduling, RL, and mathematical optimization.

Do not exaggerate performance or make unsupported claims.

# 9. Execution Strategy: Complete Today

You must work in the following implementation order:

PHASE 1 — Foundation
- Inspect the workspace.
- Create the repository structure.
- Implement the SimPy simulator.
- Implement FIFO, SPT, and EDD.
- Run basic simulations.

PHASE 2 — Reinforcement Learning
- Implement the Gymnasium environment.
- Implement action masking.
- Implement and test the reward function.
- Train MaskablePPO.

PHASE 3 — Comparative Methods
- Implement DQN.
- Implement CP-SAT.
- Run baseline and algorithm comparisons.

PHASE 4 — Evaluation
- Run multiple evaluation seeds.
- Calculate confidence intervals.
- Generate comparison plots and CSV files.

PHASE 5 — Engineering and Delivery
- Integrate MLflow.
- Add Docker.
- Add GitHub Actions.
- Run tests.
- Generate README and final report.

Prioritize an end-to-end working implementation over advanced features that prevent project completion.

Use configurable fast-development settings first, then run the best experiments possible within available computational resources.

Do not waste time repeatedly asking for approval. Make reasonable engineering decisions and document them.

# 10. Execution Rules

These rules are mandatory:

1. First inspect the existing workspace before modifying files.
2. Do not overwrite existing unrelated files.
3. Create a TODO checklist and track implementation progress.
4. Implement actual working code, not pseudocode.
5. Execute scripts and tests instead of assuming they work.
6. Fix dependency conflicts and runtime errors.
7. Avoid unnecessary abstractions and overengineering.
8. Keep the implementation modular and readable.
9. Do not hardcode experimental results.
10. Do not claim that a test, training run, Docker build, or CI execution succeeded unless it actually did.
11. Use deterministic seeds wherever possible.
12. Provide clear commands to reproduce the experiments.
13. Keep a record of incomplete tasks and known limitations.
14. Do not stop after generating the initial files. Continue through execution, debugging, evaluation, and documentation.

# 11. Final Deliverables

Before declaring the project complete, verify that the workspace contains:

- Working SimPy fab simulator.
- Gymnasium-compatible scheduling environment.
- FIFO, SPT, and EDD baselines.
- Trained MaskablePPO model.
- DQN implementation and evaluation.
- OR-Tools CP-SAT implementation.
- Reproducible evaluation framework.
- Confidence interval calculations.
- MLflow tracking.
- Automated tests.
- Docker configuration.
- GitHub Actions workflow.
- Generated experiment results.
- Comparison charts.
- Comprehensive README.
- Reproducible execution instructions.

At the end, provide a concise project completion report containing:

1. What was implemented.
2. What tests passed and failed.
3. Which models were successfully trained.
4. Actual experimental results.
5. Best-performing scheduling strategy.
6. Performance improvements over FIFO, if demonstrated.
7. Generated files and their locations.
8. Commands to reproduce the results.
9. Remaining limitations.
10. Recommended GitHub repository description.

Start by inspecting the current workspace, then implement the project end to end. Do not stop at planning.
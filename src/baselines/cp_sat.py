"""
OR-Tools CP-SAT baseline for a small deterministic job-shop-like fab instance.

Simplifications vs. the full SimPy simulator
--------------------------------------------
- Deterministic processing times (station means; no sampling).
- No machine breakdowns / repairs.
- No sequence-dependent setups (optional constant setup ignored for tractability).
- Single machine per station (or aggregated capacity = n_machines with
  identical parallel machines modeled as separate optional intervals).
- Static release times and due dates from the same lot generator seed.
- Objective: weighted tardiness or makespan.

Status labels
-------------
- optimal: CP-SAT proves optimality within time limit
- feasible: feasible solution found, not proven optimal
- unknown / infeasible: no solution
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from ortools.sat.python import cp_model

from src.simulator.operations import RouteBook
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class CPSATResult:
    status: str
    objective: float
    makespan: float
    weighted_tardiness: float
    mean_tardiness: float
    on_time_rate: float
    schedule: list[dict[str, Any]]
    solve_time_s: float
    n_lots: int
    proven_optimal: bool

    def to_metrics(self) -> dict[str, float]:
        return {
            "makespan": self.makespan,
            "weighted_tardiness": self.weighted_tardiness,
            "mean_tardiness": self.mean_tardiness,
            "on_time_rate": self.on_time_rate,
            "throughput": self.n_lots / max(self.makespan, 1e-6) * 100.0,
            "mean_flow_time": self.makespan,  # proxy when per-lot flow unavailable aggregated
            "mean_waiting_time": 0.0,
            "mean_utilization": 0.0,
            "n_completed": float(self.n_lots) if self.status in ("optimal", "feasible") else 0.0,
            "n_lots": float(self.n_lots),
            "setup_count": 0.0,
            "total_setup_time": 0.0,
            "cp_sat_objective": self.objective,
            "cp_sat_solve_time_s": self.solve_time_s,
            "cp_sat_proven_optimal": 1.0 if self.proven_optimal else 0.0,
        }


def _build_instance(config: dict[str, Any], seed: int, n_lots: int):
    rng = np.random.default_rng(seed)
    fab = config["fab"]
    stations = fab["stations"]
    route_book = RouteBook(fab["routes"], stations)
    lot_cfg = fab["lots"]
    families = list(lot_cfg["families"])
    priorities = list(lot_cfg["priority_levels"])
    arrival_interval = float(lot_cfg["arrival_interval"])
    slack = float(lot_cfg["due_date_slack_factor"])
    route_mix = lot_cfg["route_mix"]
    route_names = list(route_mix.keys())
    route_probs = np.array([route_mix[r] for r in route_names], dtype=float)
    route_probs /= route_probs.sum()

    # Parallel machines per station
    machine_ids: list[tuple[str, str]] = []  # (machine_id, station)
    for st in stations:
        for i in range(int(st["n_machines"])):
            machine_ids.append((f"{st['name']}_{i}", st["name"]))

    lots = []
    for i in range(n_lots):
        route_name = str(rng.choice(route_names, p=route_probs))
        ops = route_book.build(route_name)
        release = int(round(i * arrival_interval))
        due = int(round(release + slack * route_book.total_mean_proc(route_name)))
        lots.append(
            {
                "lot_id": i,
                "family": str(rng.choice(families)),
                "priority": int(rng.choice(priorities)),
                "release": release,
                "due": due,
                "ops": [
                    {"station": op.station, "proc": max(1, int(round(op.mean_proc_time)))}
                    for op in ops
                ],
            }
        )
    return lots, machine_ids


def solve_cp_sat(
    config: dict[str, Any],
    seed: int = 0,
    n_lots: Optional[int] = None,
    time_limit_s: Optional[float] = None,
    objective: Optional[str] = None,
) -> CPSATResult:
    cps = config.get("cp_sat", {})
    n_lots = int(n_lots or cps.get("n_lots", 5))
    time_limit_s = float(time_limit_s or cps.get("time_limit_s", 20))
    objective = str(objective or cps.get("objective", "weighted_tardiness"))

    lots, machine_ids = _build_instance(config, seed, n_lots)
    # Horizon bound
    horizon = sum(op["proc"] for lot in lots for op in lot["ops"]) + sum(
        lot["release"] for lot in lots
    )
    horizon = int(horizon + 50)

    model = cp_model.CpModel()
    # Interval per operation on a chosen machine of the right station
    # presence literals for optional intervals
    op_starts = {}
    op_ends = {}
    op_intervals_by_machine: dict[str, list] = {m: [] for m, _ in machine_ids}

    for lot in lots:
        prev_end = None
        for step, op in enumerate(lot["ops"]):
            duration = op["proc"]
            start = model.NewIntVar(0, horizon, f"s_{lot['lot_id']}_{step}")
            end = model.NewIntVar(0, horizon, f"e_{lot['lot_id']}_{step}")
            model.Add(end == start + duration)
            model.Add(start >= lot["release"])
            if prev_end is not None:
                model.Add(start >= prev_end)
            prev_end = end
            op_starts[(lot["lot_id"], step)] = start
            op_ends[(lot["lot_id"], step)] = end

            candidates = [m for m, st in machine_ids if st == op["station"]]
            presences = []
            for mid in candidates:
                pres = model.NewBoolVar(f"p_{lot['lot_id']}_{step}_{mid}")
                interval = model.NewOptionalIntervalVar(
                    start, duration, end, pres, f"iv_{lot['lot_id']}_{step}_{mid}"
                )
                op_intervals_by_machine[mid].append(interval)
                presences.append(pres)
            model.AddExactlyOne(presences)

    for mid, intervals in op_intervals_by_machine.items():
        model.AddNoOverlap(intervals)

    # Completion = end of last op
    completions = []
    tardiness_vars = []
    for lot in lots:
        last = len(lot["ops"]) - 1
        comp = op_ends[(lot["lot_id"], last)]
        completions.append(comp)
        tard = model.NewIntVar(0, horizon, f"tard_{lot['lot_id']}")
        # tard >= comp - due
        model.Add(tard >= comp - lot["due"])
        model.Add(tard >= 0)
        tardiness_vars.append((tard, lot["priority"]))

    makespan = model.NewIntVar(0, horizon, "makespan")
    model.AddMaxEquality(makespan, completions)

    if objective == "makespan":
        model.Minimize(makespan)
    else:
        weighted = []
        for tard, pri in tardiness_vars:
            weighted.append(tard * int(pri))
        total_wt = model.NewIntVar(0, horizon * 10 * n_lots, "total_wt")
        model.Add(total_wt == sum(weighted))
        model.Minimize(total_wt)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    solver.parameters.random_seed = int(seed)
    status_code = solver.Solve(model)

    status_map = {
        cp_model.OPTIMAL: "optimal",
        cp_model.FEASIBLE: "feasible",
        cp_model.INFEASIBLE: "infeasible",
        cp_model.MODEL_INVALID: "invalid",
        cp_model.UNKNOWN: "unknown",
    }
    status = status_map.get(status_code, "unknown")
    proven = status_code == cp_model.OPTIMAL

    schedule: list[dict[str, Any]] = []
    if status in ("optimal", "feasible"):
        ms = solver.Value(makespan)
        wt = 0.0
        tards = []
        on_time = 0
        for lot in lots:
            last = len(lot["ops"]) - 1
            comp = solver.Value(op_ends[(lot["lot_id"], last)])
            tard = max(0, comp - lot["due"])
            tards.append(tard)
            wt += lot["priority"] * tard
            on_time += 1 if tard == 0 else 0
            for step, op in enumerate(lot["ops"]):
                schedule.append(
                    {
                        "lot_id": lot["lot_id"],
                        "step": step,
                        "station": op["station"],
                        "start": solver.Value(op_starts[(lot["lot_id"], step)]),
                        "end": solver.Value(op_ends[(lot["lot_id"], step)]),
                    }
                )
        obj = float(solver.ObjectiveValue())
        result = CPSATResult(
            status=status,
            objective=obj,
            makespan=float(ms),
            weighted_tardiness=float(wt),
            mean_tardiness=float(np.mean(tards)) if tards else 0.0,
            on_time_rate=on_time / max(n_lots, 1),
            schedule=schedule,
            solve_time_s=float(solver.WallTime()),
            n_lots=n_lots,
            proven_optimal=proven,
        )
    else:
        logger.warning("CP-SAT status=%s seed=%s", status, seed)
        result = CPSATResult(
            status=status,
            objective=float("nan"),
            makespan=float("nan"),
            weighted_tardiness=float("nan"),
            mean_tardiness=float("nan"),
            on_time_rate=float("nan"),
            schedule=[],
            solve_time_s=float(solver.WallTime()),
            n_lots=n_lots,
            proven_optimal=False,
        )

    logger.info(
        "CP-SAT %s objective=%.2f makespan=%.1f time=%.2fs",
        result.status,
        result.objective if result.objective == result.objective else -1,
        result.makespan if result.makespan == result.makespan else -1,
        result.solve_time_s,
    )
    return result

"""SimPy discrete-event semiconductor fab simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
import simpy

from .lot import Lot, LotStatus
from .machine import Machine, MachineStatus
from .operations import RouteBook


DispatchPolicy = Callable[["FabSimulator", Machine, list[Lot]], Optional[Lot]]


@dataclass
class SimulationResult:
    makespan: float
    throughput: float
    mean_tardiness: float
    weighted_tardiness: float
    mean_flow_time: float
    mean_waiting_time: float
    on_time_rate: float
    machine_utilization: dict[str, float]
    mean_utilization: float
    n_completed: int
    n_lots: int
    setup_count: int
    total_setup_time: float
    lot_records: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = {
            "makespan": self.makespan,
            "throughput": self.throughput,
            "mean_tardiness": self.mean_tardiness,
            "weighted_tardiness": self.weighted_tardiness,
            "mean_flow_time": self.mean_flow_time,
            "mean_waiting_time": self.mean_waiting_time,
            "on_time_rate": self.on_time_rate,
            "mean_utilization": self.mean_utilization,
            "n_completed": self.n_completed,
            "n_lots": self.n_lots,
            "setup_count": self.setup_count,
            "total_setup_time": self.total_setup_time,
            **{f"util_{k}": v for k, v in self.machine_utilization.items()},
        }
        d.update(self.metrics)
        return d


class FabSimulator:
    """
    Discrete-event fab with re-entrant flows, setups, and breakdowns.

    Modes
    -----
    - policy mode: ``run(policy)`` auto-dispatches with FIFO/SPT/EDD/custom.
    - interactive mode: used by the Gymnasium env — call ``reset_interactive``,
      then repeatedly ``apply_action`` / ``advance_to_decision``.
    """

    def __init__(self, config: dict[str, Any], seed: int = 42):
        self.config = config
        self.fab_cfg = config["fab"]
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        self.env: Optional[simpy.Environment] = None
        self.lots: list[Lot] = []
        self.machines: dict[str, Machine] = {}
        self.machines_by_station: dict[str, list[Machine]] = {}
        self.route_book: Optional[RouteBook] = None

        self.enable_breakdowns = bool(self.fab_cfg.get("enable_breakdowns", True))
        self.enable_setups = bool(self.fab_cfg.get("enable_setups", True))
        self.horizon = float(self.fab_cfg.get("sim_horizon", 500.0))

        self.policy: Optional[DispatchPolicy] = None
        self.interactive = False
        self.pending_machine: Optional[Machine] = None
        self.pending_lots: list[Lot] = []
        self.decision_trigger: Optional[simpy.Event] = None
        self.chosen_lot_id: Optional[int] = None
        self.done = False
        self.setup_count = 0
        self._busy_since: dict[str, float] = {}
        self._down_since: dict[str, float] = {}

    # ------------------------------------------------------------------ build
    def _build(self) -> None:
        self.env = simpy.Environment()
        self.lots = []
        self.machines = {}
        self.machines_by_station = {}
        self.pending_machine = None
        self.pending_lots = []
        self.decision_trigger = None
        self.chosen_lot_id = None
        self.done = False
        self.setup_count = 0
        self._busy_since = {}
        self._down_since = {}
        self.rng = np.random.default_rng(self.seed)

        stations = self.fab_cfg["stations"]
        self.route_book = RouteBook(self.fab_cfg["routes"], stations)

        for st in stations:
            self.machines_by_station[st["name"]] = []
            for i in range(int(st["n_machines"])):
                mid = f"{st['name']}_{i}"
                m = Machine(
                    machine_id=mid,
                    station=st["name"],
                    setup_base=float(st["setup_base"]),
                    breakdown_mean_ttf=float(st["breakdown_mean_ttf"]),
                    breakdown_mean_repair=float(st["breakdown_mean_repair"]),
                )
                if self.enable_breakdowns:
                    m.next_failure_time = float(
                        self.env.now
                        + self.rng.exponential(m.breakdown_mean_ttf)
                    )
                self.machines[mid] = m
                self.machines_by_station[st["name"]].append(m)

        lot_cfg = self.fab_cfg["lots"]
        n_lots = int(lot_cfg["n_lots"])
        families = list(lot_cfg["families"])
        priorities = list(lot_cfg["priority_levels"])
        arrival_interval = float(lot_cfg["arrival_interval"])
        slack = float(lot_cfg["due_date_slack_factor"])
        route_mix = lot_cfg["route_mix"]
        route_names = list(route_mix.keys())
        route_probs = np.array([route_mix[r] for r in route_names], dtype=float)
        route_probs = route_probs / route_probs.sum()

        for i in range(n_lots):
            route_name = str(self.rng.choice(route_names, p=route_probs))
            ops = self.route_book.build(route_name)
            release = i * arrival_interval
            total_mean = self.route_book.total_mean_proc(route_name)
            due = release + slack * total_mean
            lot = Lot(
                lot_id=i,
                family=str(self.rng.choice(families)),
                priority=int(self.rng.choice(priorities)),
                release_time=release,
                due_date=due,
                operations=ops,
            )
            self.lots.append(lot)

    # ----------------------------------------------------------------- helpers
    def get_lot(self, lot_id: int) -> Lot:
        return self.lots[lot_id]

    def eligible_lots_for_machine(self, machine: Machine) -> list[Lot]:
        if machine.status != MachineStatus.IDLE:
            return []
        out: list[Lot] = []
        for lot in self.lots:
            if lot.status != LotStatus.WAITING:
                continue
            if lot.current_station != machine.station:
                continue
            out.append(lot)
        return out

    def all_idle_decisions(self) -> list[tuple[Machine, list[Lot]]]:
        decisions = []
        for m in self.machines.values():
            elig = self.eligible_lots_for_machine(m)
            if elig:
                decisions.append((m, elig))
        return decisions

    def _enqueue_lot(self, lot: Lot) -> None:
        station = lot.current_station
        assert station is not None
        for m in self.machines_by_station[station]:
            if lot.lot_id not in m.queue:
                m.queue.append(lot.lot_id)

    def _remove_from_queues(self, lot: Lot) -> None:
        for m in self.machines.values():
            if lot.lot_id in m.queue:
                m.queue.remove(lot.lot_id)

    # -------------------------------------------------------------- simpy procs
    def _lot_release_process(self, lot: Lot):
        assert self.env is not None
        if lot.release_time > self.env.now:
            yield self.env.timeout(lot.release_time - self.env.now)
        lot.status = LotStatus.WAITING
        lot.arrival_to_queue = self.env.now
        self._enqueue_lot(lot)

    def _breakdown_watch(self, machine: Machine):
        assert self.env is not None
        while True:
            if not self.enable_breakdowns or machine.next_failure_time is None:
                yield self.env.timeout(self.horizon)
                return
            delay = machine.next_failure_time - self.env.now
            if delay > 0:
                yield self.env.timeout(delay)
            # If busy/setup, interrupt happens at next idle boundary via flag
            if machine.status == MachineStatus.IDLE:
                machine.status = MachineStatus.DOWN
                self._down_since[machine.machine_id] = self.env.now
                repair = float(self.rng.exponential(machine.breakdown_mean_repair))
                yield self.env.timeout(repair)
                machine.down_time += self.env.now - self._down_since[machine.machine_id]
                machine.status = MachineStatus.IDLE
                machine.next_failure_time = self.env.now + float(
                    self.rng.exponential(machine.breakdown_mean_ttf)
                )
            else:
                # Defer failure until machine becomes idle — nudge clock slightly
                machine.next_failure_time = self.env.now + 0.01

    def _process_job(self, machine: Machine, lot: Lot):
        """Execute setup + processing for an assigned lot on a machine."""
        assert self.env is not None
        self._remove_from_queues(lot)
        setup = machine.setup_duration(lot.family, self.enable_setups)
        lot.status = LotStatus.PROCESSING
        lot.assigned_machine = machine.machine_id
        wait = self.env.now - lot.arrival_to_queue
        lot.waiting_time += max(0.0, wait)
        lot.start_times.append(self.env.now)

        if setup > 0:
            machine.status = MachineStatus.SETUP
            self.setup_count += 1
            yield self.env.timeout(setup)
            machine.setup_time_total += setup

        op = lot.current_operation
        assert op is not None
        proc = op.sample_proc_time(self.rng)
        machine.status = MachineStatus.BUSY
        machine.current_lot_id = lot.lot_id
        self._busy_since[machine.machine_id] = self.env.now
        yield self.env.timeout(proc)
        machine.busy_time += self.env.now - self._busy_since[machine.machine_id]
        machine.jobs_completed += 1
        machine.current_lot_id = None
        machine.last_family = lot.family
        machine.status = MachineStatus.IDLE

        finish = self.env.now
        lot.advance_after_op(finish)
        if not lot.is_done:
            self._enqueue_lot(lot)

        if all(lot.is_done for lot in self.lots):
            self.done = True

    def _machine_process(self, machine: Machine):
        """Heuristic-mode machine loop (auto-dispatch via policy)."""
        assert self.env is not None
        while True:
            if self.env.now >= self.horizon or self.done:
                return
            if machine.status == MachineStatus.DOWN:
                yield self.env.timeout(0.5)
                continue

            elig = self.eligible_lots_for_machine(machine)
            if not elig:
                yield self.env.timeout(0.5)
                if all(lot.is_done for lot in self.lots):
                    self.done = True
                    return
                continue

            assert self.policy is not None
            lot = self.policy(self, machine, elig)
            if lot is None:
                yield self.env.timeout(0.5)
                continue

            yield from self._process_job(machine, lot)

    def _scheduler_process(self):
        """
        Interactive-mode central scheduler.

        Requests exactly one decision at a time and pauses the event calendar
        until the agent acts — prevents machines from overwriting each other's
        decision events or advancing time while a decision is outstanding.
        """
        assert self.env is not None
        while True:
            if self.env.now >= self.horizon or self.done:
                self.done = True
                return
            if all(lot.is_done for lot in self.lots):
                self.done = True
                return

            decisions = self.all_idle_decisions()
            if not decisions:
                # No dispatch possible — advance time for releases / completions / repairs
                yield self.env.timeout(0.5)
                continue

            machine, elig = decisions[0]
            self.pending_machine = machine
            self.pending_lots = list(elig)
            self.decision_trigger = self.env.event()
            yield self.decision_trigger

            lot = self.get_lot(int(self.chosen_lot_id))
            self.pending_machine = None
            self.pending_lots = []
            self.decision_trigger = None

            if lot.status != LotStatus.WAITING or lot.current_station != machine.station:
                continue
            if machine.status != MachineStatus.IDLE:
                continue

            # Job runs concurrently so other completions/releases can occur
            self.env.process(self._process_job(machine, lot))
            # Allow the job process to start and claim the machine before next decision
            yield self.env.timeout(0)

    def _start_processes(self) -> None:
        assert self.env is not None
        for lot in self.lots:
            self.env.process(self._lot_release_process(lot))
        if self.enable_breakdowns:
            for machine in self.machines.values():
                self.env.process(self._breakdown_watch(machine))
        if self.interactive:
            self.env.process(self._scheduler_process())
        else:
            for machine in self.machines.values():
                self.env.process(self._machine_process(machine))

    # ------------------------------------------------------------------- run API
    def run(self, policy: DispatchPolicy, until: Optional[float] = None) -> SimulationResult:
        self.interactive = False
        self.policy = policy
        self._build()
        self._start_processes()
        assert self.env is not None
        limit = float(until or self.horizon)
        # Step until all lots complete (or horizon) so KPIs are not diluted by idle tail time
        while self.env.now < limit and not self.done and not all(lot.is_done for lot in self.lots):
            if self.env.peek() is None or self.env.peek() > limit:
                break
            self.env.step()
        if all(lot.is_done for lot in self.lots):
            self.done = True
        return self.collect_results()

    def reset_interactive(self) -> None:
        self.interactive = True
        self.policy = None
        self._build()
        self._start_processes()
        self.advance_to_decision()

    def _has_pending_decision(self) -> bool:
        return (
            self.pending_machine is not None
            and self.decision_trigger is not None
            and not self.decision_trigger.triggered
        )

    def _pump(self) -> bool:
        """
        Advance the SimPy calendar one event at a time until a decision is
        pending or the episode ends. Returns True if a decision is needed.
        """
        assert self.env is not None
        stall_guard = 0
        while self.env.now < self.horizon and not self.done:
            if self._has_pending_decision():
                return True
            if all(lot.is_done for lot in self.lots):
                self.done = True
                return False

            next_time = self.env.peek()
            if next_time is None:
                # No timed events left. If a decision is pending, pause for agent.
                if self._has_pending_decision():
                    return True
                # Deadlock / empty schedule with unfinished work — end episode
                self.done = True
                return False
            if next_time > self.horizon:
                self.done = True
                return False

            self.env.step()
            stall_guard += 1
            if stall_guard > 100000:
                self.done = True
                return False
        self.done = True
        return False

    def advance_to_decision(self) -> bool:
        """Advance simulation until a decision is pending or terminal."""
        return self._pump()

    def apply_action(self, lot_id: int) -> bool:
        """Apply lot selection for the pending machine; returns False if invalid."""
        if not self._has_pending_decision():
            return False
        elig_ids = {lot.lot_id for lot in self.pending_lots}
        if lot_id not in elig_ids:
            return False
        self.chosen_lot_id = lot_id
        assert self.decision_trigger is not None
        if not self.decision_trigger.triggered:
            self.decision_trigger.succeed()
        return True

    def step_interactive(self, lot_id: int) -> tuple[bool, bool]:
        """
        Apply action and advance to next decision.

        Returns (valid, needs_decision).
        """
        valid = self.apply_action(lot_id)
        if not valid:
            return False, True
        needs = self._pump()
        return True, needs

    # ----------------------------------------------------------------- results
    def collect_results(self) -> SimulationResult:
        assert self.env is not None
        completed = [lot for lot in self.lots if lot.is_done]
        n_completed = len(completed)
        makespan = (
            max((lot.completion_time or 0.0) for lot in completed) if completed else self.env.now
        )
        # Use makespan (or now if none completed) — avoid diluting KPIs with post-completion idle time
        horizon = max(makespan, 1e-6)

        mean_tard = float(np.mean([lot.tardiness() for lot in completed])) if completed else 0.0
        wtard = (
            float(np.sum([lot.weighted_tardiness() for lot in completed])) if completed else 0.0
        )
        mean_flow = float(np.mean([lot.flow_time() for lot in completed])) if completed else 0.0
        mean_wait = float(np.mean([lot.waiting_time for lot in completed])) if completed else 0.0
        on_time = (
            float(np.mean([1.0 if lot.tardiness() <= 0 else 0.0 for lot in completed]))
            if completed
            else 0.0
        )
        utils = {m.machine_id: m.utilization(horizon) for m in self.machines.values()}
        mean_util = float(np.mean(list(utils.values()))) if utils else 0.0
        total_setup = float(sum(m.setup_time_total for m in self.machines.values()))

        records = [
            {
                "lot_id": lot.lot_id,
                "family": lot.family,
                "priority": lot.priority,
                "release_time": lot.release_time,
                "due_date": lot.due_date,
                "completion_time": lot.completion_time,
                "tardiness": lot.tardiness(),
                "weighted_tardiness": lot.weighted_tardiness(),
                "flow_time": lot.flow_time(),
                "waiting_time": lot.waiting_time,
                "completed": lot.is_done,
                "n_ops": len(lot.operations),
            }
            for lot in self.lots
        ]

        return SimulationResult(
            makespan=float(makespan),
            throughput=n_completed / horizon * 100.0,
            mean_tardiness=mean_tard,
            weighted_tardiness=wtard,
            mean_flow_time=mean_flow,
            mean_waiting_time=mean_wait,
            on_time_rate=on_time,
            machine_utilization=utils,
            mean_utilization=mean_util,
            n_completed=n_completed,
            n_lots=len(self.lots),
            setup_count=self.setup_count,
            total_setup_time=total_setup,
            lot_records=records,
        )

    def snapshot_state(self) -> dict[str, Any]:
        """Compact state dict for observations / debugging."""
        assert self.env is not None
        return {
            "time": float(self.env.now),
            "done": self.done or all(lot.is_done for lot in self.lots),
            "lots": self.lots,
            "machines": self.machines,
            "pending_machine": self.pending_machine,
            "pending_lots": self.pending_lots,
            "horizon": self.horizon,
        }

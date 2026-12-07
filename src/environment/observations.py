"""Observation vector construction for the fab scheduling env."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from src.simulator.lot import LotStatus
from src.simulator.machine import MachineStatus

if TYPE_CHECKING:
    from src.simulator.fab import FabSimulator


def observation_size(n_lots: int, n_machines: int) -> int:
    # time(1) + per-machine(6) + per-lot(8) + pending one-hot machine(n_machines)
    return 1 + n_machines * 6 + n_lots * 8 + n_machines


def build_observation(sim: "FabSimulator") -> np.ndarray:
    assert sim.env is not None
    n_lots = len(sim.lots)
    machine_list = list(sim.machines.values())
    n_machines = len(machine_list)
    horizon = max(sim.horizon, 1.0)

    feats: list[float] = [sim.env.now / horizon]

    status_map = {
        MachineStatus.IDLE: 0.0,
        MachineStatus.BUSY: 1.0,
        MachineStatus.SETUP: 0.5,
        MachineStatus.DOWN: -1.0,
    }

    pending_id = sim.pending_machine.machine_id if sim.pending_machine else None

    for m in machine_list:
        feats.append(status_map[m.status])
        feats.append(1.0 if m.status != MachineStatus.DOWN else 0.0)
        # queue length at station (approx)
        qlen = sum(
            1
            for lot in sim.lots
            if lot.status == LotStatus.WAITING and lot.current_station == m.station
        )
        feats.append(min(qlen / max(n_lots, 1), 1.0))
        feats.append(m.utilization(max(sim.env.now, 1e-6)))
        feats.append(1.0 if m.last_family else 0.0)
        feats.append(1.0 if pending_id == m.machine_id else 0.0)

    max_priority = 3.0
    for lot in sim.lots:
        feats.append(lot.priority / max_priority)
        slack = (lot.due_date - sim.env.now) / horizon
        feats.append(float(np.clip(slack, -1.0, 1.0)))
        feats.append(lot.remaining_ops / max(len(lot.operations), 1))
        feats.append(lot.remaining_mean_proc() / horizon)
        feats.append(1.0 if lot.status == LotStatus.WAITING else 0.0)
        feats.append(1.0 if lot.status == LotStatus.PROCESSING else 0.0)
        feats.append(1.0 if lot.is_done else 0.0)
        # family hash-ish
        fam = (ord(lot.family[0]) - ord("A")) / 2.0 if lot.family else 0.0
        feats.append(float(np.clip(fam, 0.0, 1.0)))

    # pending machine one-hot
    for m in machine_list:
        feats.append(1.0 if pending_id == m.machine_id else 0.0)

    obs = np.asarray(feats, dtype=np.float32)
    expected = observation_size(n_lots, n_machines)
    if obs.shape[0] != expected:
        # pad / trim defensively
        out = np.zeros(expected, dtype=np.float32)
        n = min(expected, obs.shape[0])
        out[:n] = obs[:n]
        return out
    return obs

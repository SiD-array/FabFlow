"""Machine / tool state for fab simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional


class MachineStatus(Enum):
    IDLE = auto()
    BUSY = auto()
    SETUP = auto()
    DOWN = auto()


@dataclass
class Machine:
    machine_id: str
    station: str
    setup_base: float
    breakdown_mean_ttf: float
    breakdown_mean_repair: float
    status: MachineStatus = MachineStatus.IDLE
    current_lot_id: Optional[int] = None
    last_family: Optional[str] = None
    busy_time: float = 0.0
    setup_time_total: float = 0.0
    down_time: float = 0.0
    jobs_completed: int = 0
    next_failure_time: Optional[float] = None
    queue: list[int] = field(default_factory=list)  # lot ids waiting at this station

    def setup_duration(self, next_family: str, enable_setups: bool) -> float:
        if not enable_setups:
            return 0.0
        if self.last_family is None:
            return self.setup_base * 0.5
        if self.last_family == next_family:
            return 0.0
        # Sequence-dependent: different families cost more
        return self.setup_base * (1.0 + 0.5 * (self.last_family != next_family))

    def utilization(self, horizon: float) -> float:
        if horizon <= 0:
            return 0.0
        return min(1.0, self.busy_time / horizon)

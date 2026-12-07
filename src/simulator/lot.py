"""Lot (wafer batch) state for fab simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

from .operations import Operation


class LotStatus(Enum):
    WAITING = auto()
    PROCESSING = auto()
    COMPLETED = auto()
    NOT_RELEASED = auto()


@dataclass
class Lot:
    lot_id: int
    family: str
    priority: int
    release_time: float
    due_date: float
    operations: list[Operation]
    current_op: int = 0
    status: LotStatus = LotStatus.NOT_RELEASED
    arrival_to_queue: float = 0.0
    start_times: list[float] = field(default_factory=list)
    finish_times: list[float] = field(default_factory=list)
    waiting_time: float = 0.0
    completion_time: Optional[float] = None
    assigned_machine: Optional[str] = None

    @property
    def remaining_ops(self) -> int:
        return max(0, len(self.operations) - self.current_op)

    @property
    def is_done(self) -> bool:
        return self.status == LotStatus.COMPLETED

    @property
    def current_operation(self) -> Optional[Operation]:
        if self.current_op >= len(self.operations):
            return None
        return self.operations[self.current_op]

    @property
    def current_station(self) -> Optional[str]:
        op = self.current_operation
        return op.station if op else None

    def remaining_mean_proc(self) -> float:
        return sum(op.mean_proc_time for op in self.operations[self.current_op :])

    def tardiness(self) -> float:
        if self.completion_time is None:
            return 0.0
        return max(0.0, self.completion_time - self.due_date)

    def weighted_tardiness(self) -> float:
        return self.priority * self.tardiness()

    def flow_time(self) -> float:
        if self.completion_time is None:
            return 0.0
        return self.completion_time - self.release_time

    def advance_after_op(self, finish_time: float) -> None:
        self.finish_times.append(finish_time)
        self.current_op += 1
        self.assigned_machine = None
        if self.current_op >= len(self.operations):
            self.status = LotStatus.COMPLETED
            self.completion_time = finish_time
        else:
            self.status = LotStatus.WAITING
            self.arrival_to_queue = finish_time

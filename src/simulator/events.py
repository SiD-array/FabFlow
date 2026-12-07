"""Event type markers for the discrete-event fab simulator."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto


class EventType(Enum):
    LOT_RELEASE = auto()
    PROCESS_COMPLETE = auto()
    SETUP_COMPLETE = auto()
    BREAKDOWN = auto()
    REPAIR_COMPLETE = auto()
    DECISION = auto()


@dataclass
class SimEvent:
    event_type: EventType
    time: float
    machine_id: str | None = None
    lot_id: int | None = None

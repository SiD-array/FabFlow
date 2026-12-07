"""First-In-First-Out dispatching."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from src.simulator.fab import FabSimulator
    from src.simulator.lot import Lot
    from src.simulator.machine import Machine


def fifo_policy(sim: "FabSimulator", machine: "Machine", eligible: list["Lot"]) -> Optional["Lot"]:
    if not eligible:
        return None
    return min(eligible, key=lambda lot: (lot.arrival_to_queue, lot.lot_id))

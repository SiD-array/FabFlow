"""Earliest Due Date dispatching."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from src.simulator.fab import FabSimulator
    from src.simulator.lot import Lot
    from src.simulator.machine import Machine


def edd_policy(sim: "FabSimulator", machine: "Machine", eligible: list["Lot"]) -> Optional["Lot"]:
    if not eligible:
        return None
    return min(eligible, key=lambda lot: (lot.due_date, -lot.priority, lot.lot_id))

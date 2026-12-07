"""Shortest Processing Time dispatching."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from src.simulator.fab import FabSimulator
    from src.simulator.lot import Lot
    from src.simulator.machine import Machine


def spt_policy(sim: "FabSimulator", machine: "Machine", eligible: list["Lot"]) -> Optional["Lot"]:
    if not eligible:
        return None

    def key(lot: "Lot"):
        # Prefer remaining route work (not just current station mean) so SPT
        # differs from FIFO when multiple lots share a station mean time.
        op = lot.current_operation
        current = op.mean_proc_time if op else 1e9
        remaining = lot.remaining_mean_proc()
        return (current, remaining, lot.arrival_to_queue, lot.lot_id)

    return min(eligible, key=key)

"""Action space helpers.

Actions are discrete lot indices in ``[0, n_lots)``.
Invalid lot selections are masked / rejected.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from gymnasium import spaces

if TYPE_CHECKING:
    from src.simulator.fab import FabSimulator


def make_action_space(n_lots: int) -> spaces.Discrete:
    return spaces.Discrete(n_lots)


def valid_lot_ids(sim: "FabSimulator") -> list[int]:
    if sim.pending_machine is None:
        return []
    return [lot.lot_id for lot in sim.pending_lots]


def action_mask(sim: "FabSimulator", n_lots: int) -> np.ndarray:
    mask = np.zeros(n_lots, dtype=bool)
    for lid in valid_lot_ids(sim):
        if 0 <= lid < n_lots:
            mask[lid] = True
    # If somehow empty but not done, allow no-op fallback on lot 0 masked false —
    # MaskablePPO requires at least one True; use a safe sentinel handled by env.
    if not mask.any() and not sim.done:
        # Should not happen at a true decision point; keep all False and let env end.
        pass
    return mask

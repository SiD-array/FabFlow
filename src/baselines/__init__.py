from .fifo import fifo_policy
from .spt import spt_policy
from .edd import edd_policy
from .cp_sat import solve_cp_sat

POLICIES = {
    "fifo": fifo_policy,
    "spt": spt_policy,
    "edd": edd_policy,
}

__all__ = ["fifo_policy", "spt_policy", "edd_policy", "solve_cp_sat", "POLICIES"]

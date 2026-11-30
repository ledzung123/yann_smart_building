"""One-pass inter-zone heat correction; experimental extension of frozen v1r.

Only the occupied heat interval changes. Learning, capacity equations, calendar,
optimal start, night flush and final-command commit remain inherited from v1r.
No claim of author-code equivalence or improved closed-loop performance.
"""

import numpy as np

from smart_buildings.baselines.paper_v1r_control import PaperV1RControlCore
from smart_buildings.baselines.paper_v1r_policy import PaperV1RPolicy


def corrected_interval(model, context, low, high, initial_heat_kw):
    """One fixed-point step using the heat actually requested by the plant map.

    For H=2, e=(K-diag(K*1))*Q has the closed form from paper B.2.
    Recompute unclipped bounds before clipping to the original capacities;
    shifting already clipped bounds would mishandle saturated zones.
    """
    current, mass = context["current"], context["planning_mass"]
    outside = float(context["state"]["outside"].mean())
    scheduled = context["scheduled"]
    free, _ = model.rollout(current, mass, outside, 0., scheduled, 2)
    unit, _ = model.rollout(current, mass, outside, 1., scheduled, 2)
    gain = np.maximum(unit - free, 1e-4)
    b, coupling = model.theta[:, 1], model.theta[:, 3]
    q = model._vector(initial_heat_kw)
    error = coupling * (np.mean(b * q) - q * np.mean(b))
    center = free + 2 * model.disturbance + error
    heating, cooling = context["heating_capacity_kw"], context["cooling_capacity_kw"]
    lo = np.clip((low + .283 - center) / gain, -cooling, heating)
    hi = np.clip((high - .260 - center) / gain, -cooling, heating)
    return lo, np.maximum(hi, lo), error


class CoupledControlCore(PaperV1RControlCore):
    def __init__(self, metadata):
        super().__init__(metadata)
        self.coupling_steps = 0
        self.max_coupling_error_k = 0.
        self.last_coupling = {}

    def prepare(self, obs, *, scheduled, occupied, disturbance_active):
        context = super().prepare(obs, scheduled=scheduled, occupied=occupied,
                                  disturbance_active=disturbance_active)
        self.last_coupling = {"coupling_correction": False, "coupling_max_abs_error_k": 0.}
        if occupied:
            state = context["state"]
            initial = self.plant.map_intervals(context["current"], state["full_capacity"],
                state["outside"], state["water"], context["lo_kw"], context["hi_kw"])
            low, high = self.interface.meta["comfort_temp_window"]
            lo, hi, error = corrected_interval(self.adapter.model, context, low, high, initial["heat_kw"])
            context["lo_kw"], context["hi_kw"] = lo, hi
            maximum = float(np.max(np.abs(error)))
            self.coupling_steps += 1
            self.max_coupling_error_k = max(self.max_coupling_error_k, maximum)
            self.last_coupling = {"coupling_correction": True, "coupling_max_abs_error_k": maximum}
        return context


class PaperV1RCoupledPolicy(PaperV1RPolicy):
    def __init__(self, metadata, action_spec=None):
        super().__init__(metadata, action_spec)
        self.core = CoupledControlCore(metadata)

    def get_action(self, obs):
        action = super().get_action(obs)
        self.stats.update(coupling_steps=self.core.coupling_steps,
                          max_coupling_error_k=self.core.max_coupling_error_k)
        self.last_diagnostics.update(self.core.last_coupling)
        return action

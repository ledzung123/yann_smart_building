"""Experimental comfort-triggered coupling correction, without refilling margins.

Keep the frozen v1r and unconditional coupled implementations as references.
Only occupied intervals with a predicted violation of the actual comfort band
can change. One correction pass is not a coupled feasibility guarantee.
"""
import numpy as np

from smart_buildings.baselines.paper_v1r_control import PaperV1RControlCore
from smart_buildings.baselines.paper_v1r_coupled import CoupledControlCore, PaperV1RCoupledPolicy


def conditional_interval(model, context, low, high, initial_heat_kw):
    q = model._vector(initial_heat_kw)
    current, mass = context["current"], context["planning_mass"]
    outside = float(context["state"]["outside"].mean())
    scheduled = context["scheduled"]
    prediction, _ = model.rollout(current, mass, outside, q, scheduled, 2)
    prediction += 2 * model.disturbance
    below, above = prediction < low - 1e-8, prediction > high + 1e-8
    lo, hi = context["lo_kw"].copy(), context["hi_kw"].copy()
    risk = below | above
    if np.any(risk):
        free, _ = model.rollout(current, mass, outside, 0., scheduled, 2)
        unit, _ = model.rollout(current, mass, outside, 1., scheduled, 2)
        gain = np.maximum(unit - free, 1e-4)
        # Repair only the predicted true-band deficit, not the original interior
        # safety margin. Non-risk zones retain their original v1r constraints.
        lo[below] = np.maximum(lo[below], (q + (low - prediction) / gain)[below])
        hi[above] = np.minimum(hi[above], (q + (high - prediction) / gain)[above])
        heating, cooling = context["heating_capacity_kw"], context["cooling_capacity_kw"]
        lo, hi = np.clip(lo, -cooling, heating), np.clip(hi, -cooling, heating)
        hi = np.maximum(hi, lo)
    return lo, hi, risk


class ConditionalControlCore(CoupledControlCore):
    def prepare(self, obs, *, scheduled, occupied, disturbance_active):
        context = PaperV1RControlCore.prepare(self, obs, scheduled=scheduled, occupied=occupied,
                                             disturbance_active=disturbance_active)
        self.last_coupling = {"coupling_correction": False, "coupling_max_abs_error_k": 0.,
                              "comfort_risk_zones": 0}
        if occupied:
            state = context["state"]
            initial = self.plant.map_intervals(context["current"], state["full_capacity"],
                state["outside"], state["water"], context["lo_kw"], context["hi_kw"])
            low, high = self.interface.meta["comfort_temp_window"]
            lo, hi, risk = conditional_interval(self.adapter.model, context, low, high, initial["heat_kw"])
            changed = bool(np.any(lo != context["lo_kw"]) or np.any(hi != context["hi_kw"]))
            context["lo_kw"], context["hi_kw"] = lo, hi
            b, coupling = self.adapter.model.theta[:, 1], self.adapter.model.theta[:, 3]
            q = initial["heat_kw"]
            maximum = float(np.max(np.abs(coupling * (np.mean(b*q) - q*np.mean(b)))))
            self.coupling_steps += int(changed)
            self.max_coupling_error_k = max(self.max_coupling_error_k, maximum)
            self.last_coupling = {"coupling_correction": changed,
                                  "coupling_max_abs_error_k": maximum,
                                  "comfort_risk_zones": int(risk.sum())}
        return context


class PaperV1RConditionalPolicy(PaperV1RCoupledPolicy):
    def __init__(self, metadata, action_spec=None):
        super().__init__(metadata, action_spec)
        self.core = ConditionalControlCore(metadata)

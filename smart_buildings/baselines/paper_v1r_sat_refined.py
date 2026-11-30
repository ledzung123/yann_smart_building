"""Group extension: refine cooling SAT within v1r's original [285, 293] K.

Retain all original candidates and interval constraints. This minimizes the
existing analytic surrogate more finely, not the measured competition score.
"""
import numpy as np

from smart_buildings.baselines.paper_v1r_control import PaperV1RPlant, WATER_FACTOR
from smart_buildings.baselines.paper_v1r_policy import PaperV1RPolicy


PARAMETERS = dict(sat_min_k=285., sat_max_k=293., spacing_k=.5,
                  violation_tolerance_kw=1e-8, minimum_cost_gain_w=1e-6)
EXTRA_SATS = tuple(float(x) for x in np.arange(285., 293.01, .5)
                   if x not in (285., 287., 289., 291., 293.))


def violations(heat, lo, hi):
    return np.maximum(lo - heat, 0), np.maximum(heat - hi, 0)


class RefinedSATPlant(PaperV1RPlant):
    def __init__(self, members):
        super().__init__(members)
        self.cooling_groups = self.changed_groups = self.extra_evaluations = 0
        self.surrogate_gain_w = 0.

    def map_intervals(self, temp, full, outside, water, lo, hi):
        plan = super().map_intervals(temp, full, outside, water, lo, hi)
        temp, full, lo, hi = [np.asarray(x, dtype=float) for x in (temp, full, lo, hi)]
        water = max(float(water), 310.)
        for a, idx in enumerate(self.members):
            if not np.any(hi[idx] < 0):
                continue
            self.cooling_groups += 1
            original_cost = min(plan['candidate_costs'][a])
            best_cost, chosen = original_cost, None
            base_low, base_high = violations(plan['heat_kw'][idx], lo[idx], hi[idx])
            returned = temp[idx].mean()
            for sat in EXTRA_SATS:
                recirc = .7
                if outside[a] < returned - 1:
                    recirc = float(np.clip(1 - (returned - sat) / (returned - outside[a]), 0, .7))
                item = self._group(temp[idx], full[idx], outside[a], water, lo[idx], hi[idx], sat, recirc)
                self.extra_evaluations += 1
                plan['candidate_costs'][a].append(item['cost'])
                lower, upper = violations(item['heat_kw'], lo[idx], hi[idx])
                tol = PARAMETERS['violation_tolerance_kw']
                if (item['cost'] < best_cost - PARAMETERS['minimum_cost_gain_w'] and
                        np.all(lower <= base_low + tol) and np.all(upper <= base_high + tol)):
                    best_cost, chosen = item['cost'], item
            if chosen is None:
                continue
            self.changed_groups += 1
            self.surrogate_gain_w += original_cost - best_cost
            for key in ('sat', 'pressure', 'recirc'):
                plan[key][a] = chosen[key]
            for key in ('capacity', 'discharge', 'water_capacity', 'damper', 'heat_kw'):
                plan[key][idx] = chosen[key]
        # Recompute the shared pump/valves after ALL AHUs have been refined.
        water_c = plan['water_capacity']
        plan['pump'] = float(np.clip((1.05 * water_c.max() / WATER_FACTOR) ** 2, 1, 20)) if np.any(water_c > 0) else 0.
        plan['valve'] = np.clip(water_c / (WATER_FACTOR * np.sqrt(plan['pump'])), 0, 1) if plan['pump'] else np.zeros(len(temp))
        return plan


class PaperV1RRefinedSATPolicy(PaperV1RPolicy):
    def __init__(self, metadata, action_spec=None):
        super().__init__(metadata, action_spec)
        self.core.plant = RefinedSATPlant(self.core.interface.members)

    def get_action(self, obs):
        action = super().get_action(obs)
        plant = self.core.plant
        self.stats.update(sat_cooling_groups=plant.cooling_groups,
                          sat_changed_groups=plant.changed_groups,
                          sat_extra_evaluations=plant.extra_evaluations,
                          sat_surrogate_gain_w_sum=plant.surrogate_gain_w)
        return action

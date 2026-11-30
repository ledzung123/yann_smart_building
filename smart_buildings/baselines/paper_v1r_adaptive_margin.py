"""Bounded online cooling-margin experiment; frozen v1r remains the reference.

H2 predictions issued at k are scored against the delayed sensor at k+3.
These are empirical planning errors, not a formal uncertainty bound.
"""

from collections import deque

import numpy as np

from smart_buildings.baselines.paper_v1r_control import PaperV1RControlCore, HORIZON
from smart_buildings.baselines.paper_v1r_policy import PaperV1RPolicy


PARAMETERS = dict(window=144, min_samples=60, quantile=.99, buffer_k=.03,
                  floor_k=.16, default_k=.260, decrease_k=.002, recovery_steps=24)


class CoolingMargin:
    """Learn only arrived labels; reduce slowly and restore immediately on risk."""

    def __init__(self, n):
        self.errors = [deque(maxlen=PARAMETERS['window']) for _ in range(n)]
        self.margin = np.full(n, PARAMETERS['default_k'])
        self.hold = np.zeros(n, dtype=int)

    def observe(self, error, eligible):
        for j in np.flatnonzero(eligible):
            risk = max(0., -float(error[j]))
            self.errors[j].append(risk)
            if risk > PARAMETERS['default_k']:
                self.hold[j] = PARAMETERS['recovery_steps']

    def update(self, sensed, high):
        self.hold[sensed > high] = PARAMETERS['recovery_steps']
        for j, samples in enumerate(self.errors):
            target = PARAMETERS['default_k']
            if len(samples) >= PARAMETERS['min_samples'] and self.hold[j] == 0:
                target = float(np.clip(np.quantile(samples, PARAMETERS['quantile']) +
                    PARAMETERS['buffer_k'], PARAMETERS['floor_k'], PARAMETERS['default_k']))
            self.margin[j] = max(target, self.margin[j] - PARAMETERS['decrease_k'])
        self.hold = np.maximum(0, self.hold - 1)
        return self.margin.copy()


class AdaptiveMarginCore(PaperV1RControlCore):
    def __init__(self, metadata):
        super().__init__(metadata)
        self.calibrator = CoolingMargin(len(self.interface.vavs))
        self.pending = deque()
        self.step_index = 0
        self.modified_zone_steps = self.labels = 0
        self.last_margin = self.calibrator.margin.copy()

    def prepare(self, obs, *, scheduled, occupied, disturbance_active):
        sensed = self.interface.snapshot(obs)['temperature']
        norm = float(self.interface.meta.get('occupancy_normalization_constant', 0.))
        raw = obs[self.interface.indices['num_occupants']]
        present = raw * (norm + 1) + norm > 1e-3
        if self.pending and self.pending[0][0] < self.step_index:
            raise RuntimeError('Missed delayed forecast label')
        while self.pending and self.pending[0][0] == self.step_index:
            _, prediction, eligible = self.pending.popleft()
            eligible = eligible & present
            self.calibrator.observe(prediction - sensed, eligible)
            self.labels += int(eligible.sum())
        context = super().prepare(obs, scheduled=scheduled, occupied=occupied,
                                  disturbance_active=disturbance_active)
        high = self.interface.meta['comfort_temp_window'][1]
        margin = self.calibrator.update(sensed, high)
        self.last_margin = margin
        context['margin_occupied'] = bool(occupied)
        if occupied:
            model = self.adapter.model
            outside = float(context['state']['outside'].mean())
            free, _ = model.rollout(context['current'], context['planning_mass'], outside, 0, scheduled, HORIZON)
            unit, _ = model.rollout(context['current'], context['planning_mass'], outside, 1, scheduled, HORIZON)
            center = free + HORIZON * model.disturbance
            gain = np.maximum(unit - free, 1e-4)
            # Heating end is unchanged; only relax cooling's upper temperature pad.
            hi = np.clip((high - margin - center) / gain,
                         -context['cooling_capacity_kw'], context['heating_capacity_kw'])
            context['hi_kw'] = np.maximum(hi, context['lo_kw'])
            self.modified_zone_steps += int((margin < PARAMETERS['default_k'] - 1e-12).sum())
        return context

    def finish(self, context, plan):
        model = self.adapter.model
        outside = float(context['state']['outside'].mean())
        free, _ = model.rollout(context['current'], context['planning_mass'], outside, 0,
                                context['scheduled'], HORIZON)
        unit, _ = model.rollout(context['current'], context['planning_mass'], outside, 1,
                                context['scheduled'], HORIZON)
        heat = plan['capacity'] * (plan['discharge'] - context['current']) / 1000
        prediction = free + np.maximum(unit - free, 1e-4) * heat + HORIZON * model.disturbance
        eligible = (heat < -.01) & context['margin_occupied']
        # Capture immutable final-command prediction, including trim/flush overrides.
        action = super().finish(context, plan)
        self.pending.append((self.step_index + 1 + HORIZON, prediction.copy(), eligible.copy()))
        self.step_index += 1
        return action


class PaperV1RAdaptiveMarginPolicy(PaperV1RPolicy):
    def __init__(self, metadata, action_spec=None):
        super().__init__(metadata, action_spec)
        self.core = AdaptiveMarginCore(metadata)

    def get_action(self, obs):
        action = super().get_action(obs)
        self.stats.update(adaptive_zone_steps=self.core.modified_zone_steps,
                          arrived_cooling_labels=self.core.labels)
        self.last_diagnostics.update(cooling_margin_mean=float(self.core.last_margin.mean()),
                                     cooling_margin_min=float(self.core.last_margin.min()))
        return action

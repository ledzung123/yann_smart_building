"""v1r model equations reconstructed from arXiv:2611.33656v1, Sec.4/A/B.

Foundation only: not an action policy. Callers must align delayed labels with
commands k-2; this numerical core does not guess observation timing or schedule.
No simulator imports, paths, building IDs, saved fits, or old MPC fallback are used.
"""
import numpy as np
# ---- Tunable constants (defaults = v1r values from arXiv:2611.33656 App. A) ----
LOW_MARGIN = 0.23         # band margin above T_lo (K)  [v1r: 0.283]
HIGH_MARGIN = 0.21        # band margin below T_hi (K)  [v1r: 0.26]
KAPPA = 0.752             # optimal-start capacity share
FLUSH_WINDOW = 44         # night flush window (steps before start)
FLUSH_OA_MARGIN = 3.3     # min (return - outside) for flush (K)
FLUSH_WARM = 1.08         # warmest zone >= T_lo + this
FLUSH_COLD = 0.6          # coldest zone >= T_lo + this
FLUSH_OPEN = 0.98         # damper fully open above T_lo + this
HOLIDAY_WAIT = 0.979      # hours after morning start before holiday call
PRIOR_ENV_GAIN = 1.3      # envelope prior factor  [v1r: 1.1]
WARM_SCALE_DROP = 0.65    # heat-gain prior reduction in warm weather
GLOBAL_PRIOR = np.array([0.018, 0.115, 0.31, 0.05, 0.3, 0.08])
INITIAL_COVARIANCE = np.diag([1e-05, 0.001, 0.001, 0.001, 0.01, 0.001])
FORGETTING = 0.9995
SLAB_STEPS = 24
DISTURBANCE_STEPS = 5.8  # [v1r: 7.28]

def floorplan_prior(vav_ids, zone_map, first_outside_k):
    """Paper Sec.4.2/B.12/B.13: four-connected rooms, two-step exterior reach.

    Return explicit diagnostics for global fallbacks. Invalid VAV numbering
    falls back for ALL rooms, as Appendix A specifies, rather than guessing.
    """
    ids = list(vav_ids)
    theta = np.tile(GLOBAL_PRIOR, (len(ids), 1))
    info = {'mode': 'global', 'reason': None, 'room_cells': [], 'exterior_cells': []}
    if not np.isfinite(first_outside_k):
        raise ValueError('Initial outside temperature must be finite')
    if zone_map is None or np.asarray(zone_map).ndim != 2:
        info['reason'] = 'missing_or_non_2d_zone_map'
        return (theta, info)
    grid = np.asarray(zone_map)
    if not np.isin(grid, [0, 1, 2]).all():
        info['reason'] = 'invalid_zone_map_values'
        return (theta, info)
    try:
        from scipy import ndimage
    except ImportError:
        info['reason'] = 'scipy_unavailable'
        return (theta, info)
    structure = ndimage.generate_binary_structure(2, 1)
    labels, count = ndimage.label(grid == 0, structure=structure)
    numbers = []
    for name in ids:
        prefix, sep, number = name.rpartition('_')
        if prefix not in ('VAV', 'room') or not sep or (not number.isdigit()) or (not 1 <= int(number) <= count):
            info['reason'] = 'unmatched_room_number'
            return (theta, info)
        numbers.append(int(number))
    exterior_reach = ndimage.binary_dilation(grid == 2, structure=structure, iterations=2)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    exposed = np.bincount(labels[exterior_reach].ravel(), minlength=count + 1)
    n, e = (sizes[numbers], exposed[numbers])
    scale = 1 - WARM_SCALE_DROP * np.clip((first_outside_k - 278) / 15, 0, 1)
    usable = n > 50
    theta[usable, 0] = np.clip(PRIOR_ENV_GAIN * e[usable] / n[usable], 0, 0.05)
    theta[usable, 1] = np.clip(scale * 1000 / n[usable], 0.01, 0.5)
    info.update(mode='floorplan', room_cells=n.tolist(), exterior_cells=e.tolist(), small_room_fallback=(~usable).tolist(), heat_scale=float(scale))
    return (theta, info)

class PaperV1RThermalModel:
    """Six-feature model, RLS safeguards and fast signed disturbance estimate."""
    FEATURES = ('outdoor_gap_k', 'delivered_heat_kw', 'slab_gap_k', 'building_mean_gap_k', 'scheduled_occupied', 'constant')

    def __init__(self, vav_ids, zone_map, initial_temperature_k, first_outside_k):
        self.vavs = tuple(vav_ids)
        self.n = len(self.vavs)
        if self.n == 0 or len(set(self.vavs)) != self.n:
            raise ValueError('Require nonempty unique zone identifiers')
        initial = self._vector(initial_temperature_k)
        if not np.isfinite(initial).all():
            raise ValueError('Initial zone temperatures must be finite')
        self.theta, self.prior_info = floorplan_prior(self.vavs, zone_map, first_outside_k)
        self.cov = np.tile(INITIAL_COVARIANCE, (self.n, 1, 1))
        self.mass = initial.copy()
        self.disturbance = np.zeros(self.n)
        self.accepted_updates = np.zeros(self.n, dtype=int)

    def _vector(self, value):
        return np.broadcast_to(np.asarray(value, dtype=float), (self.n,)).copy()

    def features(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None):
        temp = self._vector(temperature_k)
        mass = self.mass if mass_k is None else self._vector(mass_k)
        return np.column_stack((self._vector(outside_k) - temp, self._vector(delivered_heat_kw), mass - temp, temp.mean() - temp, self._vector(scheduled), np.ones(self.n)))

    def fit_transition(self, features, measured_delta_k, disturbance_active):
        """Consume an already time-aligned transition, never a future label.

        Skips are per zone. Disturbance uses pre-RLS residual; RLS excludes it.
        The activation mask is supplied by the future schedule layer.
        """
        phi = np.asarray(features, dtype=float)
        if phi.shape != (self.n, 6):
            raise ValueError('Expected features with shape (zones, 6)')
        delta = self._vector(measured_delta_k)
        active = np.broadcast_to(np.asarray(disturbance_active, dtype=bool), (self.n,))
        self.disturbance[~active] = 0
        valid = np.isfinite(delta) & (np.abs(delta) < 3) & np.isfinite(phi).all(axis=1)
        for i in np.flatnonzero(valid):
            x, p = (phi[i], self.cov[i])
            residual = delta[i] - self.theta[i] @ x
            px = p @ x
            denominator = FORGETTING + x @ px
            if not np.isfinite(denominator) or denominator <= 0:
                continue
            if active[i]:
                self.disturbance[i] += np.clip(residual - self.disturbance[i], -0.5, 0.5) / DISTURBANCE_STEPS
            gain = px / denominator
            self.theta[i] += gain * np.clip(residual, -0.5, 0.5)
            self.theta[i, :4] = np.clip(self.theta[i, :4], [0, 0.002, 0, 0], [0.05, 0.5, 0.8, 0.3])
            self.cov[i] = (p - np.outer(gain, px)) / FORGETTING
            trace = np.trace(self.cov[i])
            if trace > 1:
                self.cov[i] /= trace
            self.accepted_updates[i] += 1
        return valid

    def predict(self, temperature_k, outside_k, delivered_heat_kw, scheduled, mass_k=None, disturbance_k=0):
        """One numerical model step; does not mutate learning or mass."""
        temp = self._vector(temperature_k)
        phi = self.features(temp, outside_k, delivered_heat_kw, scheduled, mass_k)
        return temp + np.einsum('ij,ij->i', self.theta, phi) + self._vector(disturbance_k)

    def rollout(self, temperature_k, mass_k, outside_k, heat_kw, scheduled, steps, disturbance_k=0):
        """Frozen-coefficient forecast; the caller decides where bias is added."""
        if not isinstance(steps, int) or steps < 0:
            raise ValueError('Forecast steps must be a nonnegative integer')
        temp, mass = (self._vector(temperature_k), self._vector(mass_k))
        for _ in range(steps):
            temp = self.predict(temp, outside_k, heat_kw, scheduled, mass, disturbance_k)
            mass += (temp - mass) / SLAB_STEPS
        return (temp, mass)

"""Reconstructed v1r interface, lag adapter, heat intervals and plant mapping.

Reference: arXiv:2611.33656v1 Eq.5-10, Appendix A.1/B.11/B.15.
Numerical control core ONLY: schedule, optimal start, flush and trim are not
implemented here. Callers supply schedule/occupancy flags explicitly. No V5
fallback or old MPC action grid is used. This is not yet a submission policy.
"""
import numpy as np
AIR_CAPACITY = 1.2 * 1006
WATER_FACTOR = 1000 * 4180 * 0.108 / 3600
MAX_DISCHARGE_K = 308.15
HORIZON = 2

class PaperV1RInterface:
    """Public metadata/observation/action translation; no simulator access."""

    def __init__(self, metadata):
        self.meta = metadata
        self.names = tuple(metadata['observation_field_names'])
        self.indices = {name: i for i, name in enumerate(self.names)}
        self.ahus = sorted(metadata['ahu_zone_assignments'], key=lambda s: int(s.rsplit('_', 1)[1]))
        rooms = [r for a in self.ahus for r in metadata['ahu_zone_assignments'][a]]
        if not rooms or len(set(rooms)) != len(rooms):
            raise ValueError('Require nonempty, disjoint AHU zone assignments')
        self.vavs = tuple((r.replace('room_', 'VAV_') for r in rooms))
        self.group = np.array([i for i, a in enumerate(self.ahus) for _ in metadata['ahu_zone_assignments'][a]])
        self.members = [np.flatnonzero(self.group == i) for i in range(len(self.ahus))]

    def read(self, obs, device, measurement):
        key = f'{device}_{measurement}' if device else None
        normalization_key = measurement
        if key not in self.indices:
            suffix = '_' + key if key else '_' + measurement
            matches = [name for name in self.names if name.endswith(suffix)]
            if len(matches) != 1:
                raise ValueError(f'Missing or ambiguous observation: {key or measurement}')
            if device:
                normalization_key = key
            key = matches[0]
        value = float(obs[self.indices[key]])
        norm = self.meta['observation_normalization_metadata'].get(normalization_key)
        if norm:
            value = value * norm['sample_std'] + norm['sample_mean']
        if not np.isfinite(value):
            raise ValueError(f'Non-finite public input: {key}')
        return value

    def snapshot(self, obs):
        if np.shape(obs) != (len(self.names),):
            raise ValueError('Observation width differs from metadata')
        temps = np.array([self.read(obs, v, 'zone_air_temperature_sensor') for v in self.vavs])
        outside = np.array([self.read(obs, a, 'outside_air_temperature_sensor') for a in self.ahus])
        full = AIR_CAPACITY * np.array([self.read(obs, v, 'supply_air_flowrate_setpoint') for v in self.vavs])
        if np.any(full <= 0):
            raise ValueError('v1r mapping requires positive design airflow')
        return {'temperature': temps, 'outside': outside, 'full_capacity': full, 'water': self.read(obs, None, 'supply_water_temperature_sensor')}

    def _set(self, action, index, field, value):
        norm = self.meta['action_normalization_metadata'][field]
        fraction = (value - norm['min_native_value']) / (norm['max_native_value'] - norm['min_native_value'])
        if not np.isfinite(fraction) or not -1e-06 <= fraction <= 1.000001:
            raise ValueError(f'v1r command outside metadata action range: {field}={value}')
        action['continuous_action'][index] = norm['min_normalized_value'] + np.clip(fraction, 0, 1) * (norm['max_normalized_value'] - norm['min_normalized_value'])

    def encode(self, plan):
        action = {'continuous_action': np.full(self.meta['n_continuous_action'], -1, np.float32), 'discrete_action': np.zeros(self.meta['n_discrete_action'], np.int32)}
        for i, ahu in enumerate(self.ahus):
            action['discrete_action'][i] = int(plan['running'][i])
            for key, indices, field in (('sat', 'temp_indices', 'supply_air_temperature_setpoint'), ('pressure', 'pressure_indices', 'supply_air_static_pressure_setpoint'), ('recirc', 'recirculation_indices', 'recirculation_percentage_command')):
                self._set(action, self.meta[indices][i], f'{ahu}_{field}', plan[key][i])
        for j, vav in enumerate(self.vavs):
            indices = self.meta['zone_action_indices'][vav]
            for key, field in (('damper', 'supply_air_damper_percentage_command'), ('valve', 'reheat_valve_percentage_command')):
                self._set(action, indices[field], field, plan[key][j])
        action['discrete_action'][-1] = int(plan['pump'] > 0)
        self._set(action, self.meta['pressure_indices'][-1], 'differential_pressure_setpoint', plan['pump'])
        self._set(action, self.meta['water_indices'][0], 'supply_water_temperature_setpoint', 350.0)
        return action

class PaperV1RLagAdapter:
    """Keep delayed identification and present-state planning on separate clocks.

    Stored commands are C/Td, so Q is reconstructed at the transition's sensor
    temperature. Slab follows the observed clock; planning slab advances once.
    These ordering choices are explicit reconstruction assumptions, not author-code equivalence.
    """

    def __init__(self, model):
        self.model = model
        self.previous_sensor = self.last_command = self.pending = None
        self.ready_to_commit = False
        self.decisions = 0
        self.last_fit_command_step = None

    def observe(self, sensed, disturbance_active):
        if self.ready_to_commit:
            raise RuntimeError('Commit exactly one issued command per observation')
        m = self.model
        sensed = m._vector(sensed)
        if not np.isfinite(sensed).all():
            raise ValueError('Zone sensor must be finite')
        if self.pending is not None:
            phi, base, command_step = self.pending
            m.fit_transition(phi, sensed - base, disturbance_active)
            self.last_fit_command_step = command_step
        m.disturbance[~np.broadcast_to(np.asarray(disturbance_active, bool), (m.n,))] = 0
        if self.previous_sensor is not None:
            m.mass += (sensed - m.mass) / SLAB_STEPS
        if self.last_command is None:
            self.current, self.planning_mass = (sensed.copy(), m.mass.copy())
        else:
            command = self.last_command
            heat = command['capacity'] * (command['discharge'] - sensed) / 1000
            phi = m.features(sensed, command['outside'], heat, command['scheduled'], m.mass)
            self.current = sensed + np.einsum('ij,ij->i', m.theta, phi) + m.disturbance
            self.planning_mass = m.mass + (self.current - m.mass) / SLAB_STEPS
            self.pending = (phi.copy(), sensed.copy(), command['step'])
        self.previous_sensor = sensed.copy()
        self.ready_to_commit = True
        return (self.current.copy(), self.planning_mass.copy())

    def commit(self, capacity, discharge, outside, scheduled):
        if not self.ready_to_commit:
            raise RuntimeError('Observe before committing a command')
        m = self.model
        c, td = (m._vector(capacity), m._vector(discharge))
        if not np.isfinite(c).all() or not np.isfinite(td).all() or np.any(c < 0):
            raise ValueError('Non-finite or negative command capacity')
        if not np.isfinite(outside):
            raise ValueError('Non-finite outside temperature')
        self.last_command = {'capacity': c, 'discharge': td, 'outside': float(outside), 'scheduled': bool(scheduled), 'step': self.decisions}
        self.decisions += 1
        self.ready_to_commit = False

def heat_interval(model, current, mass, outside, low, high, heating_capacity, cooling_capacity, occupied, *, scheduled=True):
    """Eq.5/B.15; diagonal interval approximation, not a feasibility guarantee."""
    low, high = (model._vector(low) + LOW_MARGIN, model._vector(high) - HIGH_MARGIN)
    if np.any(low > high):
        raise ValueError('Comfort band narrower than the v1r interior margins')
    if not occupied:
        return (np.full(model.n, -np.inf), np.full(model.n, np.inf))
    free, _ = model.rollout(current, mass, outside, 0, scheduled, HORIZON)
    unit, _ = model.rollout(current, mass, outside, 1, scheduled, HORIZON)
    gain = np.maximum(unit - free, 0.0001)
    center = free + HORIZON * model.disturbance
    heating, cooling = (model._vector(heating_capacity), model._vector(cooling_capacity))
    lo = np.clip((low - center) / gain, -cooling, heating)
    hi = np.clip((high - center) / gain, -cooling, heating)
    return (lo, np.maximum(hi, lo))

class PaperV1RPlant:
    """Analytic v1r airflow, reheat, pump and SAT selection (Appendix A.1)."""

    def __init__(self, members):
        self.members = tuple((np.asarray(i, dtype=int) for i in members))

    def capacities(self, temp, full, outside, water):
        water = max(float(water), 310.0)
        heating, cooling = (np.zeros(len(temp)), np.zeros(len(temp)))
        maximum_water = WATER_FACTOR * np.sqrt(20)
        for a, idx in enumerate(self.members):
            mixed = 0.7 * temp[idx].mean() + 0.3 * outside[a]
            supply = min(mixed, 305.0)
            optimum_c = np.minimum(full[idx], maximum_water * (water - supply) / max(MAX_DISCHARGE_K - supply, 0.5))
            discharge = np.minimum(MAX_DISCHARGE_K, supply + np.minimum(1, maximum_water / optimum_c) * (water - supply))
            heating[idx] = optimum_c * np.maximum(discharge - temp[idx], 0) / 1000
            cooling[idx] = full[idx] * np.maximum(temp[idx] - min(285.0, mixed), 0) / 1000
        return (heating, cooling)

    @staticmethod
    def _group(temp, full, outside, water, lo, hi, sat, recirc, return_k=None):
        mixed = recirc * (temp.mean() if return_k is None else return_k) + (1 - recirc) * outside
        supply = min(mixed, sat)
        kink = WATER_FACTOR * np.sqrt(20) * max(water - supply, 0) / max(MAX_DISCHARGE_K - supply, 0.5)
        cooling = (hi < 0) & (temp > supply + 0.2)
        desired = np.zeros(len(temp))
        desired[cooling] = np.minimum(full[cooling], -1000 * hi[cooling] / (temp[cooling] - supply))
        heating = ~cooling & (lo > 0)
        desired[heating] = np.minimum(np.minimum(full[heating], 1000 * lo[heating] / np.maximum(MAX_DISCHARGE_K - temp[heating], 0.5)), kink)
        pressure = float(np.clip(2000 * np.max(desired / full) ** 2, 200, 2000))
        available = full * np.sqrt(pressure / 2000)
        delivered_c = np.clip(desired, 0.1 * available, available)
        needs_reheat = delivered_c * (supply - temp) / 1000 < lo
        required = np.minimum(temp + 1000 * lo / delivered_c, MAX_DISCHARGE_K)
        effectiveness = np.where(needs_reheat, np.clip((required - supply) / (water - supply), 0, 1), 0)
        water_c = effectiveness * delivered_c
        discharge = supply + effectiveness * (water - supply)
        heat = delivered_c * (discharge - temp) / 1000
        volume = delivered_c.sum() / AIR_CAPACITY
        cost = 2 * (volume * pressure * (2 - recirc) / 0.9 + AIR_CAPACITY * volume * max(mixed - supply, 0) / 3.5) + np.sum(delivered_c * np.maximum(discharge - supply, 0)) + 1000000.0 * np.maximum(heat - hi, 0).sum()
        return {'cost': float(cost), 'sat': sat, 'recirc': recirc, 'pressure': pressure, 'capacity': delivered_c, 'discharge': discharge, 'water_capacity': water_c, 'damper': delivered_c / available, 'heat_kw': heat}

    def map_intervals(self, temp, full, outside, water, lo, hi):
        temp, full, lo, hi = [np.asarray(x, dtype=float) for x in (temp, full, lo, hi)]
        if not temp.shape == full.shape == lo.shape == hi.shape or temp.ndim != 1:
            raise ValueError('Expected matching per-zone vectors')
        if np.any(full <= 0) or not np.isfinite(temp).all() or (not np.isfinite(full).all()):
            raise ValueError('Require finite temperature and positive design capacity')
        if np.isnan(lo).any() or np.isnan(hi).any() or np.any(lo > hi):
            raise ValueError('Invalid heat interval')
        water = max(float(water), 310.0)
        n, k = (len(temp), len(self.members))
        plan = {'running': np.zeros(k, bool), 'sat': np.full(k, 305.0), 'pressure': np.zeros(k), 'recirc': np.full(k, 0.7), 'capacity': np.zeros(n), 'discharge': temp.copy(), 'water_capacity': np.zeros(n), 'damper': np.zeros(n), 'heat_kw': np.zeros(n), 'candidate_costs': []}
        for a, idx in enumerate(self.members):
            if not np.any((lo[idx] > 0) | (hi[idx] < 0)):
                plan['candidate_costs'].append([])
                continue
            plan['running'][a] = True
            returned = temp[idx].mean()
            sats = (285.0, 287.0, 289.0, 291.0, 293.0) if np.any(hi[idx] < 0) else (305.0,)
            candidates = []
            for sat in sats:
                recirc = 0.7
                if sat != 305 and outside[a] < returned - 1:
                    recirc = float(np.clip(1 - (returned - sat) / (returned - outside[a]), 0, 0.7))
                candidates.append(self._group(temp[idx], full[idx], outside[a], water, lo[idx], hi[idx], sat, recirc))
            chosen = min(candidates, key=lambda item: item['cost'])
            plan['candidate_costs'].append([item['cost'] for item in candidates])
            for key in ('sat', 'pressure', 'recirc'):
                plan[key][a] = chosen[key]
            for key in ('capacity', 'discharge', 'water_capacity', 'damper', 'heat_kw'):
                plan[key][idx] = chosen[key]
        water_c = plan['water_capacity']
        plan['pump'] = float(np.clip((1.05 * water_c.max() / WATER_FACTOR) ** 2, 1, 20)) if np.any(water_c > 0) else 0.0
        plan['valve'] = np.clip(water_c / (WATER_FACTOR * np.sqrt(plan['pump'])), 0, 1) if plan['pump'] else np.zeros(n)
        return plan

class PaperV1RControlCore:
    """Integration seam for the future schedule layer; deliberately no get_action."""

    def __init__(self, metadata):
        self.interface = PaperV1RInterface(metadata)
        self.plant = PaperV1RPlant(self.interface.members)
        self.adapter = None

    def step(self, obs, *, scheduled, occupied, disturbance_active):
        context = self.prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
        state = context['state']
        plan = self.plant.map_intervals(context['current'], state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'])
        return (self.finish(context, plan), {**context, 'plan': plan})

    def prepare(self, obs, *, scheduled, occupied, disturbance_active):
        interface = self.interface
        state = interface.snapshot(obs)
        outside = float(state['outside'].mean())
        if self.adapter is None:
            self.adapter = PaperV1RLagAdapter(PaperV1RThermalModel(interface.vavs, interface.meta.get('zone_map'), state['temperature'], outside))
        current, mass = self.adapter.observe(state['temperature'], disturbance_active)
        heating, cooling = self.plant.capacities(current, state['full_capacity'], state['outside'], state['water'])
        low, high = interface.meta['comfort_temp_window']
        lo, hi = heat_interval(self.adapter.model, current, mass, outside, low, high, heating, cooling, occupied, scheduled=scheduled)
        return {'state': state, 'current': current, 'planning_mass': mass, 'lo_kw': lo, 'hi_kw': hi, 'heating_capacity_kw': heating, 'cooling_capacity_kw': cooling, 'scheduled': scheduled}

    def finish(self, context, plan):
        action = self.interface.encode(plan)
        self.adapter.commit(plan['capacity'], plan['discharge'], float(context['state']['outside'].mean()), context['scheduled'])
        return action

"""Published v1r reconstruction, including calendar and preconditioning.

arXiv:2611.33656v1 Appendix A/B. Not the authors' unpublished code.
Clock uses public phase-zero sin/cos; Monday=0, five-minute decisions.
Occupancy defaults to raw counts, as in the current starter-kit environment.
Other normalization constants must be supplied explicitly in metadata.
Daily holiday/departure flags are reconstruction choices.
"""
import numpy as np

class PaperV1RSchedule:

    def __init__(self, metadata):
        self.index = {name: i for i, name in enumerate(metadata['observation_field_names'])}
        self.morning = float(metadata['morning_start_hour'])
        self.evening = float(metadata['evening_start_hour'])
        self.occupancy_norm = float(metadata.get('occupancy_normalization_constant', 0.0))
        self.day = None
        self.holiday = self.departed = False
        self.hot_today = self.cooling_yesterday = False
        self.cooling_steps = 0

    def read(self, obs):

        def phase(prefix, period):
            angle = np.arctan2(obs[self.index[prefix + '_sin_000']], obs[self.index[prefix + '_cos_000']]) % (2 * np.pi)
            return float(angle * period / (2 * np.pi))
        hour = round(phase('hod', 24) * 12) % 288 / 12
        day = round(phase('dow', 7)) % 7
        if day != self.day:
            self.cooling_yesterday = self.hot_today or self.cooling_steps >= 12
            self.hot_today, self.cooling_steps = (False, 0)
            self.holiday = self.departed = False
            self.day = day
        count = float(obs[self.index['num_occupants']]) * (self.occupancy_norm + 1) + self.occupancy_norm
        if not np.isfinite(count):
            raise ValueError('Non-finite occupant count')
        present = count > 0.001
        scheduled = day < 5 and self.morning <= hour < self.evening
        if day < 5 and (not present):
            if self.morning + HOLIDAY_WAIT <= hour < 12:
                self.holiday = True
            if 13 <= hour < self.evening:
                self.departed = True
        occupied = present or (scheduled and (not self.holiday) and (not self.departed))
        starts = [(offset * 24 + self.morning - hour) * 12 for offset in range(8) if (day + offset) % 7 < 5 and offset * 24 + self.morning >= hour]
        until = int(round(min(starts)))
        trim = day < 5 and round(hour * 12) in (round(self.evening * 12) - 1, round(self.evening * 12))
        return {'hour': hour, 'day': day, 'scheduled': scheduled, 'occupied': occupied, 'until_start': until, 'disturbance_active': occupied or until <= 24, 'trim': trim, 'observed_occupants': max(0.0, count)}

    def record(self, outside, plan, occupied):
        self.hot_today |= bool(np.max(outside) > 295)
        if occupied and np.any(plan['running'] & (plan['sat'] < 304)):
            self.cooling_steps += 1

class PaperV1RPolicy:

    def __init__(self, metadata, action_spec=None):
        self.core = PaperV1RControlCore(metadata)
        self.schedule = PaperV1RSchedule(metadata)
        self.decisions = 0
        self.start_heat = self.start_cool = None
        self.stats = {'optimal_start_steps': 0, 'flush_ahu_steps': 0, 'evening_trim_steps': 0}
        self.last_diagnostics = {}

    def optimal_start(self, context, clock):
        n = len(context['current'])
        heating = np.zeros(n, bool)
        cooling = np.zeros(n, bool)
        remaining = clock['until_start']
        if not clock['occupied'] and 2 < remaining < 432:
            if self.decisions % 3 == 0 or self.start_heat is None:
                model = self.core.adapter.model
                temp = context['current'].copy()
                mass = context['planning_mass'].copy()
                free, unit = (temp.copy(), temp.copy())
                fm, um = (mass.copy(), mass.copy())
                outside = float(context['state']['outside'].mean())
                for step in range(min(remaining, 192)):
                    free, fm = model.rollout(free, fm, outside, 0.0, False, 1)
                    unit, um = model.rollout(unit, um, outside, float(step >= 2), False, 1)
                gain = np.maximum(unit - free, 0)
                low, high = self.core.interface.meta['comfort_temp_window']
                self.start_heat = free + KAPPA * gain * context['heating_capacity_kw'] < low
                self.start_cool = (free - KAPPA * gain * context['cooling_capacity_kw'] > high) & ~self.start_heat
            heating, cooling = (self.start_heat, self.start_cool)
        else:
            self.start_heat = self.start_cool = None
        return (heating, cooling)

    def get_action(self, obs):
        clock = self.schedule.read(obs)
        context = self.core.prepare(obs, scheduled=clock['scheduled'], occupied=clock['occupied'], disturbance_active=clock['disturbance_active'])
        state = context['state']
        current = context['current']
        low, high = self.core.interface.meta['comfort_temp_window']
        heating, cooling = self.optimal_start(context, clock)
        if not clock['occupied'] and clock['until_start'] <= 2:
            context['lo_kw'], context['hi_kw'] = heat_interval(self.core.adapter.model, current, context['planning_mass'], float(state['outside'].mean()), low, high, context['heating_capacity_kw'], context['cooling_capacity_kw'], True, scheduled=clock['scheduled'])
        else:
            context['lo_kw'][heating] = self.preheat_request[heating]
            context['hi_kw'][cooling] = -context['cooling_capacity_kw'][cooling]
        plan = self.core.plant.map_intervals(current, state['full_capacity'], state['outside'], state['water'], context['lo_kw'], context['hi_kw'])
        self.schedule.hot_today |= bool(np.max(state['outside']) > 295)
        flushes = 0
        if not clock['occupied'] and 0 < clock['until_start'] <= FLUSH_WINDOW and (self.schedule.cooling_yesterday or self.schedule.hot_today):
            for a, idx in enumerate(self.core.interface.members):
                observed = state['temperature'][idx]
                returned, outdoor = (observed.mean(), state['outside'][a])
                if plan['running'][a] or outdoor > returned - FLUSH_OA_MARGIN or observed.max() < low + FLUSH_WARM or (observed.min() < low + FLUSH_COLD):
                    continue
                recirc = float(np.clip((289 - outdoor) / (returned - outdoor), 0, 0.7)) if outdoor < 289 else 0.0
                damper = np.where(observed > low + FLUSH_OPEN, 1.0, 0.1)
                plan['running'][a], plan['sat'][a], plan['pressure'][a], plan['recirc'][a] = (True, 305.0, 200.0, recirc)
                plan['damper'][idx] = damper
                plan['capacity'][idx] = state['full_capacity'][idx] * damper * np.sqrt(0.1)
                plan['discharge'][idx] = recirc * returned + (1 - recirc) * outdoor
                plan['heat_kw'][idx] = plan['capacity'][idx] * (plan['discharge'][idx] - current[idx]) / 1000
                flushes += 1
        if clock['trim']:
            plan['running'][:] = False
            plan['pressure'][:] = 0
            for key in ('capacity', 'water_capacity', 'damper', 'valve', 'heat_kw'):
                plan[key][:] = 0
            plan['discharge'][:] = current
            plan['pump'] = 0.0
            flushes = 0
        self.schedule.record(state['outside'], plan, clock['occupied'])
        action = self.core.finish(context, plan)
        self.stats['optimal_start_steps'] += int(np.any(heating | cooling))
        self.stats['flush_ahu_steps'] += flushes
        self.stats['evening_trim_steps'] += int(clock['trim'])
        self.last_diagnostics = {**clock, 'flush_ahus': flushes, 'preheat_zones': int(heating.sum()), 'precool_zones': int(cooling.sum())}
        self.decisions += 1
        return action


COOLING_MODE = 'state'
_CoolingParent = PaperV1RPolicy
class StateCoolingPolicy(_CoolingParent):
    def __init__(self, metadata, action_spec=None):
        super().__init__(metadata, action_spec)
        self.cool_margin = None
        self.stable = None
        self.hysteresis_retained = 0
        self.errors = []
        self.pending_forecasts = []
        self.changed_zone_steps = 0
        self.first_intervention = None
        prepare, finish = self.core.prepare, self.core.finish
        def cooling_prepare(obs, *, scheduled, occupied, disturbance_active):
            ctx = prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
            model = self.core.adapter.model
            sensed = ctx['state']['temperature']
            if self.cool_margin is None:
                self.cool_margin = np.full(len(sensed), HIGH_MARGIN)
                self.stable = np.zeros(len(sensed), dtype=int)
                self.cool_latched = np.zeros(len(sensed), dtype=bool)
                self.heat_latched = np.zeros(len(sensed), dtype=bool)
            for due, prediction in self.pending_forecasts:
                if due == self.decisions and occupied:
                    self.errors.append(sensed-prediction)
                    self.errors = self.errors[-48:]
            self.pending_forecasts = [(due,pred) for due,pred in self.pending_forecasts if due>self.decisions]
            low, high = self.core.interface.meta['comfort_temp_window']
            current = ctx['current']
            inside = (np.minimum(sensed,current)>=low+.1) & (np.maximum(sensed,current)<=high-.08)
            self.stable = np.where(inside & occupied, self.stable+1, 0)
            angle = np.arctan2(obs[self.schedule.index['hod_sin_000']],obs[self.schedule.index['hod_cos_000']]) % (2*np.pi)
            hour = round(float(angle*24/(2*np.pi))*12)%288/12
            target = np.full(len(sensed), HIGH_MARGIN)
            if not (occupied and hour >= self.schedule.morning+3 and len(self.errors)>=24):
                self.cool_latched[:] = False
            if occupied and hour >= self.schedule.morning+3:
                if COOLING_MODE == 'clock':
                    target[:] = .12
                elif len(self.errors)>=24:
                    # One-sided measured-minus-predicted error: positive is
                    # the cooling-risk side. Labels are consumed only at k+2.
                    risk = np.maximum(0,np.quantile(np.asarray(self.errors),.99,axis=0))
                    entry = (self.stable>=12) & (model.accepted_updates>=200)
                    safe = (np.minimum(sensed,current)>=low+.02) & (np.maximum(sensed,current)<=high-.02)
                    self.cool_latched = (self.cool_latched | entry) & safe
                    ready = self.cool_latched
                    self.hysteresis_retained += int(np.count_nonzero(ready & ~entry))
                    target[ready] = np.clip(risk[ready]+.04,.08,HIGH_MARGIN)
            if COOLING_MODE == 'clock':
                self.cool_margin = target
            else:
                self.cool_margin = np.where(target<self.cool_margin,np.maximum(target,self.cool_margin-.02),target)
            cool = (ctx['hi_kw']<0) & (self.cool_margin<HIGH_MARGIN-1e-10)
            if np.any(cool):
                outside = float(ctx['state']['outside'].mean())
                free,_ = model.rollout(current,ctx['planning_mass'],outside,0,scheduled,HORIZON)
                unit,_ = model.rollout(current,ctx['planning_mass'],outside,1,scheduled,HORIZON)
                gain = np.maximum(unit-free,.0001)
                ctx['hi_kw'][cool] = np.minimum(0,ctx['hi_kw'][cool]+(HIGH_MARGIN-self.cool_margin[cool])/gain[cool])
                self.changed_zone_steps += int(cool.sum())
                if self.first_intervention is None: self.first_intervention = self.decisions
            return ctx
        def cooling_finish(ctx,plan):
            if self.core.adapter is not None:
                model = self.core.adapter.model
                x = ctx['current']
                q = plan['capacity']*(plan['discharge']-x)/1000
                predicted,_ = model.rollout(x,ctx['planning_mass'],float(ctx['state']['outside'].mean()),q,ctx['scheduled'],1,disturbance_k=model.disturbance)
                self.pending_forecasts.append((self.decisions+2,predicted.copy()))
            return finish(ctx,plan)
        self.core.prepare, self.core.finish = cooling_prepare, cooling_finish
PaperV1RPolicy = StateCoolingPolicy


_DualParent = PaperV1RPolicy
class DualRiskPolicy(_DualParent):
    def __init__(self, metadata, action_spec=None):
        super().__init__(metadata, action_spec)
        self.heat_margin = None
        self.heating_changes = 0
        self.first_heating_change = None
        prepare = self.core.prepare
        def dual_prepare(obs, *, scheduled, occupied, disturbance_active):
            ctx = prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
            model = self.core.adapter.model
            if self.heat_margin is None:
                self.heat_margin = np.full(model.n,LOW_MARGIN)
                self.hourly_surplus = np.zeros((24,model.n))
                self.hourly_samples = np.zeros((24,model.n),dtype=int)
            angle = np.arctan2(obs[self.schedule.index['hod_sin_000']],obs[self.schedule.index['hod_cos_000']]) % (2*np.pi)
            hour = round(float(angle*24/(2*np.pi))*12)%288/12
            target = np.full(model.n,LOW_MARGIN)
            if not (occupied and self.schedule.morning+3<=hour<self.schedule.evening-1 and len(self.errors)>=24):
                self.heat_latched[:] = False
            low,_ = self.core.interface.meta['comfort_temp_window']
            if occupied and self.schedule.morning+3<=hour<self.schedule.evening-1 and len(self.errors)>=24:
                # Heating risk has the opposite sign from cooling risk.
                # Factor 2 is a conservative H=2 heuristic, not a coverage proof.
                risk = np.maximum(0,np.quantile(-np.asarray(self.errors),.99,axis=0))
                entry = ((self.stable>=12) & (model.accepted_updates>=200)
                    & (np.minimum(ctx['current'],ctx['state']['temperature'])>=low+.15))
                _,high = self.core.interface.meta['comfort_temp_window']
                safe = (np.minimum(ctx['current'],ctx['state']['temperature'])>=low+.02) & (np.maximum(ctx['current'],ctx['state']['temperature'])<=high-.02)
                self.heat_latched = (self.heat_latched | entry) & safe
                ready = self.heat_latched
                self.hysteresis_retained += int(np.count_nonzero(ready & ~entry))
                target[ready] = np.clip(1.414*risk[ready]+.04,.08,.30)
                slot = int(hour) % 24
                measured = ctx['state']['temperature']-low
                learn = ready & self.feedback_delivered & np.isfinite(measured)
                first = learn & (self.hourly_samples[slot]==0)
                self.hourly_surplus[slot,first] = measured[first]
                self.hourly_surplus[slot,learn] += 0.186*(measured[learn]-self.hourly_surplus[slot,learn])
                self.hourly_samples[slot,learn] += 1
                eligible = ready & (self.hourly_samples[slot]>=4) & (np.minimum(ctx['current'],ctx['state']['temperature'])>=low+.12)
                correction = np.clip(self.hourly_surplus[slot]-0.086,0,0.138)
                before = target.copy()
                target[eligible] = np.maximum(.08,target[eligible]-correction[eligible])
                self.feedback_zone_steps += int(np.count_nonzero(target<before-1e-10))
            self.heat_margin = np.where(target<self.heat_margin,np.maximum(target,self.heat_margin-.02),target)
            heat = (ctx['lo_kw']>0) & (np.abs(self.heat_margin-LOW_MARGIN)>1e-10)
            if np.any(heat):
                outside = float(ctx['state']['outside'].mean())
                free,_ = model.rollout(ctx['current'],ctx['planning_mass'],outside,0,scheduled,HORIZON)
                unit,_ = model.rollout(ctx['current'],ctx['planning_mass'],outside,1,scheduled,HORIZON)
                gain = np.maximum(unit-free,.0001)
                ctx['lo_kw'][heat] = np.clip(ctx['lo_kw'][heat]+(self.heat_margin[heat]-LOW_MARGIN)/gain[heat],0,ctx['heating_capacity_kw'][heat])
                ctx['hi_kw'] = np.maximum(ctx['hi_kw'],ctx['lo_kw'])
                self.heating_changes += int(heat.sum())
                if self.first_heating_change is None: self.first_heating_change = self.decisions
            return ctx
        self.core.prepare = dual_prepare
PaperV1RPolicy = DualRiskPolicy

_HourlyParent = PaperV1RPolicy
class HourlyHeatPolicy(_HourlyParent):
    def __init__(self,metadata,action_spec=None):
        super().__init__(metadata,action_spec)
        self.feedback_queue=[]
        self.feedback_delivered=False
        self.feedback_zone_steps=0
        finish=self.core.finish
        def record_final(ctx,plan):
            q=plan['capacity']*(plan['discharge']-ctx['current'])/1000
            self.feedback_queue.append(q>.1)
            return finish(ctx,plan)
        self.core.finish=record_final
    def get_action(self,obs):
        self.feedback_delivered=self.feedback_queue.pop(0) if len(self.feedback_queue)>=2 else False
        return super().get_action(obs)
PaperV1RPolicy=HourlyHeatPolicy

_AdaptivePreheatParent = PaperV1RPolicy
class AdaptivePreheatPolicy(_AdaptivePreheatParent):
    def optimal_start(self,context,clock):
        heating,cooling=super().optimal_start(context,clock)
        capacity=context['heating_capacity_kw']
        self.preheat_request=KAPPA*capacity
        if heating.any():
            model=self.core.adapter.model
            n=min(clock['until_start'],192)
            x,m=context['current'],context['planning_mass']
            outside=float(context['state']['outside'].mean())
            free,_=model.rollout(x,m,outside,0.,False,n)
            unit,_=model.rollout(x,m,outside,1.,False,n)
            gain=np.maximum(unit-free,.0001)
            low,_=self.core.interface.meta['comfort_temp_window']
            required=(low+.05-free)/gain
            self.preheat_request=np.clip(required,.4*capacity,capacity)
            self.adaptive_preheat_zone_steps+=int(heating.sum())
        return heating,cooling
    def __init__(self,metadata,action_spec=None):
        super().__init__(metadata,action_spec)
        self.adaptive_preheat_zone_steps=0
PaperV1RPolicy=AdaptivePreheatPolicy

_FlowMixBase = PaperV1RPlant
class FlowMixPlant(_FlowMixBase):
    # Same interval, minimum airflow, pressure and reheat equations as parent.
    # Only supply mixing is made consistent with the resulting zone airflows.
    @staticmethod
    def _group(temp, full, outside, water, lo, hi, sat, recirc):
        baseline = _FlowMixBase._group(temp,full,outside,water,lo,hi,sat,recirc)
        returned = float(temp.mean())
        result = baseline
        for _ in range(8):
            share = .7
            if sat != 305 and outside < returned - 1:
                share = float(np.clip(1-(returned-sat)/(returned-outside),0,.7))
            result = _FlowMixBase._group(temp,full,outside,water,lo,hi,sat,share,return_k=returned)
            flow = result['capacity']
            if flow.sum() <= 0:
                return baseline
            actual_return = float(np.dot(flow,temp)/flow.sum())
            if abs(actual_return-returned) < .001:
                return result
            returned = actual_return
        # Do not issue a nonconverged fixed-point plan.
        return baseline
PaperV1RPlant = FlowMixPlant

class ImplicitAirsideAdapter(PaperV1RLagAdapter):
    def observe(self,sensed,disturbance_active):
        if self.ready_to_commit:
            raise RuntimeError('Commit exactly once')
        m=self.model
        sensed=m._vector(sensed)
        if self.pending is not None:
            phi,base,command_step,capacity=self.pending
            fitted=phi.copy()
            # End-temperature heat is available ONLY after this label arrives.
            fitted[:,1]-=capacity*(sensed-base)/1000
            m.fit_transition(fitted,sensed-base,disturbance_active)
            self.last_fit_command_step=command_step
        m.disturbance[~np.broadcast_to(np.asarray(disturbance_active,bool),(m.n,))]=0
        if self.previous_sensor is not None:
            m.mass+=(sensed-m.mass)/SLAB_STEPS
        if self.last_command is None:
            self.current,self.planning_mass=sensed.copy(),m.mass.copy()
        else:
            cmd=self.last_command
            heat=cmd['capacity']*(cmd['discharge']-sensed)/1000
            phi=m.features(sensed,cmd['outside'],heat,cmd['scheduled'],m.mass)
            delta=(np.einsum('ij,ij->i',m.theta,phi)+m.disturbance)/(1+m.theta[:,1]*cmd['capacity']/1000)
            self.current=sensed+delta
            self.planning_mass=m.mass+(self.current-m.mass)/SLAB_STEPS
            self.pending=(phi.copy(),sensed.copy(),cmd['step'],cmd['capacity'].copy())
        self.previous_sensor=sensed.copy()
        self.ready_to_commit=True
        return self.current.copy(),self.planning_mass.copy()

PaperV1RLagAdapter=ImplicitAirsideAdapter
_ImplicitPlantParent=PaperV1RPlant
class ImplicitAirsidePlant(_ImplicitPlantParent):
    def map_intervals(self,temp,full,outside,water,lo,hi):
        plan=super().map_intervals(temp,full,outside,water,lo,hi)
        ctx=getattr(self,'implicit_context',None)
        if ctx is None or not np.any(np.isfinite(lo)|np.isfinite(hi)):
            return plan
        model,mass,scheduled=ctx
        # Net heat interval is interpreted at the end-of-step zone temperature.
        # Convert it back to the existing mapper's start-temperature reference.
        for _ in range(2):
            c,td=plan['capacity'],plan['discharge']
            q=c*(td-temp)/1000
            phi=model.features(temp,float(outside.mean()),q,scheduled,mass)
            delta=(np.einsum('ij,ij->i',model.theta,phi)+model.disturbance)/(1+model.theta[:,1]*c/1000)
            if not np.isfinite(delta).all() or np.max(abs(delta))>.5:
                # No aggressive fixed-point correction on large transients.
                return super().map_intervals(temp,full,outside,water,lo,hi)
            shift=c*delta/1000
            plan=super().map_intervals(temp,full,outside,water,lo+shift,hi+shift)
        return plan
PaperV1RPlant=ImplicitAirsidePlant
_ImplicitCoreParent=PaperV1RControlCore
class ImplicitAirsideCore(_ImplicitCoreParent):
    def prepare(self,*args,**kwargs):
        ctx=super().prepare(*args,**kwargs)
        self.plant.implicit_context=(self.adapter.model,ctx['planning_mass'],ctx['scheduled'])
        return ctx
PaperV1RControlCore=ImplicitAirsideCore

"""Six report methods; direct Python, no runtime notebook loading.
Factories isolate historical constants to preserve submitted behavior.
See docs/methods.md for the report chain and attribution.
"""
from __future__ import annotations
from types import SimpleNamespace
import numpy as np
DEFAULT_METHOD = "joint_economizer"


class _PolicyBase:
    """Local equivalent of the gateway base, not the control algorithm."""
    def __init__(self, building_meta_data, action_spec):
        self.building_meta_data = building_meta_data
        self.action_spec = action_spec

def _build_thermal_interval_tuned():
    smart_buildings_inference_server = SimpleNamespace(Policy=_PolicyBase)

    # Original control stage 1
    import numpy as np

    LOW_MARGIN = 0.23

    HIGH_MARGIN = 0.21

    KAPPA = 0.752

    FLUSH_WINDOW = 44

    FLUSH_OA_MARGIN = 3.3

    FLUSH_WARM = 1.08

    FLUSH_COLD = 0.6

    FLUSH_OPEN = 0.98

    HOLIDAY_WAIT = 0.979

    PRIOR_ENV_GAIN = 1.3

    WARM_SCALE_DROP = 0.65

    GLOBAL_PRIOR = np.array([0.018, 0.115, 0.31, 0.05, 0.3, 0.08])

    INITIAL_COVARIANCE = np.diag([1e-05, 0.001, 0.001, 0.001, 0.01, 0.001])

    FORGETTING = 0.9995

    SLAB_STEPS = 24

    DISTURBANCE_STEPS = 5.8

    def floorplan_prior(vav_ids, zone_map, first_outside_k):
        """floorplan_prior: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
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

    class ZoneThermalModel:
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

    import numpy as np

    AIR_CAPACITY = 1.2 * 1006

    WATER_FACTOR = 1000 * 4180 * 0.108 / 3600

    MAX_DISCHARGE_K = 308.15

    HORIZON = 2

    class BuildingInterface:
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
                raise ValueError('thermal_interval mapping requires positive design airflow')
            return {'temperature': temps, 'outside': outside, 'full_capacity': full, 'water': self.read(obs, None, 'supply_water_temperature_sensor')}

        def _set(self, action, index, field, value):
            norm = self.meta['action_normalization_metadata'][field]
            fraction = (value - norm['min_native_value']) / (norm['max_native_value'] - norm['min_native_value'])
            if not np.isfinite(fraction) or not -1e-06 <= fraction <= 1.000001:
                raise ValueError(f'thermal_interval command outside metadata action range: {field}={value}')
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

    class DelayedStateAdapter:
        """DelayedStateAdapter: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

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
        """heat_interval: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        low, high = (model._vector(low) + LOW_MARGIN, model._vector(high) - HIGH_MARGIN)
        if np.any(low > high):
            raise ValueError('Comfort band narrower than the thermal_interval interior margins')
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

    class AirWaterPlant:
        """AirWaterPlant: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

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
        def _group(temp, full, outside, water, lo, hi, sat, recirc):
            mixed = recirc * temp.mean() + (1 - recirc) * outside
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

    class ThermalControlCore:
        """Integration seam for the future schedule layer; deliberately no get_action."""

        def __init__(self, metadata):
            self.interface = BuildingInterface(metadata)
            self.plant = AirWaterPlant(self.interface.members)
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
                self.adapter = DelayedStateAdapter(ZoneThermalModel(interface.vavs, interface.meta.get('zone_map'), state['temperature'], outside))
            current, mass = self.adapter.observe(state['temperature'], disturbance_active)
            heating, cooling = self.plant.capacities(current, state['full_capacity'], state['outside'], state['water'])
            low, high = interface.meta['comfort_temp_window']
            lo, hi = heat_interval(self.adapter.model, current, mass, outside, low, high, heating, cooling, occupied, scheduled=scheduled)
            return {'state': state, 'current': current, 'planning_mass': mass, 'lo_kw': lo, 'hi_kw': hi, 'heating_capacity_kw': heating, 'cooling_capacity_kw': cooling, 'scheduled': scheduled}

        def finish(self, context, plan):
            action = self.interface.encode(plan)
            self.adapter.commit(plan['capacity'], plan['discharge'], float(context['state']['outside'].mean()), context['scheduled'])
            return action

    import numpy as np

    class OccupancySchedule:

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

    class ThermalIntervalPolicy:

        def __init__(self, metadata, action_spec=None):
            self.core = ThermalControlCore(metadata)
            self.schedule = OccupancySchedule(metadata)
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
                context['lo_kw'][heating] = context['heating_capacity_kw'][heating]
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


    # Original control stage 2
    class SubmissionPolicy(smart_buildings_inference_server.Policy):
        """SubmissionPolicy: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._occupancy_index = building_meta_data['observation_field_names'].index('num_occupants')
            self._occupancy_norm = float(building_meta_data.get('occupancy_normalization_constant', 0.0))
            self._controller = ThermalIntervalPolicy(building_meta_data, action_spec)

        def get_action(self, obs):
            count = float(obs[self._occupancy_index]) * (self._occupancy_norm + 1.0) + self._occupancy_norm
            if not np.isfinite(count) or count < -0.001:
                raise ValueError('Gateway occupancy contract mismatch: expected raw counts or an explicit occupancy_normalization_constant in metadata.')
            return self._controller.get_action(obs)

    return SubmissionPolicy

ThermalIntervalTunedImplementation = _build_thermal_interval_tuned()

def _build_dual_hysteresis():
    smart_buildings_inference_server = SimpleNamespace(Policy=_PolicyBase)

    # Original control stage 1
    import numpy as np

    LOW_MARGIN = 0.23

    HIGH_MARGIN = 0.21

    KAPPA = 0.752

    FLUSH_WINDOW = 44

    FLUSH_OA_MARGIN = 3.3

    FLUSH_WARM = 1.08

    FLUSH_COLD = 0.6

    FLUSH_OPEN = 0.98

    HOLIDAY_WAIT = 0.979

    PRIOR_ENV_GAIN = 1.3

    WARM_SCALE_DROP = 0.65

    GLOBAL_PRIOR = np.array([0.018, 0.115, 0.31, 0.05, 0.3, 0.08])

    INITIAL_COVARIANCE = np.diag([1e-05, 0.001, 0.001, 0.001, 0.01, 0.001])

    FORGETTING = 0.9995

    SLAB_STEPS = 24

    DISTURBANCE_STEPS = 5.8

    def floorplan_prior(vav_ids, zone_map, first_outside_k):
        """floorplan_prior: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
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

    class ZoneThermalModel:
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

    import numpy as np

    AIR_CAPACITY = 1.2 * 1006

    WATER_FACTOR = 1000 * 4180 * 0.108 / 3600

    MAX_DISCHARGE_K = 308.15

    HORIZON = 2

    class BuildingInterface:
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
                raise ValueError('thermal_interval mapping requires positive design airflow')
            return {'temperature': temps, 'outside': outside, 'full_capacity': full, 'water': self.read(obs, None, 'supply_water_temperature_sensor')}

        def _set(self, action, index, field, value):
            norm = self.meta['action_normalization_metadata'][field]
            fraction = (value - norm['min_native_value']) / (norm['max_native_value'] - norm['min_native_value'])
            if not np.isfinite(fraction) or not -1e-06 <= fraction <= 1.000001:
                raise ValueError(f'thermal_interval command outside metadata action range: {field}={value}')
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

    class DelayedStateAdapter:
        """DelayedStateAdapter: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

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
        """heat_interval: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        low, high = (model._vector(low) + LOW_MARGIN, model._vector(high) - HIGH_MARGIN)
        if np.any(low > high):
            raise ValueError('Comfort band narrower than the thermal_interval interior margins')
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

    class AirWaterPlant:
        """AirWaterPlant: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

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
        def _group(temp, full, outside, water, lo, hi, sat, recirc):
            mixed = recirc * temp.mean() + (1 - recirc) * outside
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

    class ThermalControlCore:
        """Integration seam for the future schedule layer; deliberately no get_action."""

        def __init__(self, metadata):
            self.interface = BuildingInterface(metadata)
            self.plant = AirWaterPlant(self.interface.members)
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
                self.adapter = DelayedStateAdapter(ZoneThermalModel(interface.vavs, interface.meta.get('zone_map'), state['temperature'], outside))
            current, mass = self.adapter.observe(state['temperature'], disturbance_active)
            heating, cooling = self.plant.capacities(current, state['full_capacity'], state['outside'], state['water'])
            low, high = interface.meta['comfort_temp_window']
            lo, hi = heat_interval(self.adapter.model, current, mass, outside, low, high, heating, cooling, occupied, scheduled=scheduled)
            return {'state': state, 'current': current, 'planning_mass': mass, 'lo_kw': lo, 'hi_kw': hi, 'heating_capacity_kw': heating, 'cooling_capacity_kw': cooling, 'scheduled': scheduled}

        def finish(self, context, plan):
            action = self.interface.encode(plan)
            self.adapter.commit(plan['capacity'], plan['discharge'], float(context['state']['outside'].mean()), context['scheduled'])
            return action

    import numpy as np

    class OccupancySchedule:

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

    class ThermalIntervalPolicy:

        def __init__(self, metadata, action_spec=None):
            self.core = ThermalControlCore(metadata)
            self.schedule = OccupancySchedule(metadata)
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
                context['lo_kw'][heating] = context['heating_capacity_kw'][heating]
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

    _CoolingParent = ThermalIntervalPolicy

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
            prepare, finish = (self.core.prepare, self.core.finish)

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
                        self.errors.append(sensed - prediction)
                        self.errors = self.errors[-48:]
                self.pending_forecasts = [(due, pred) for due, pred in self.pending_forecasts if due > self.decisions]
                low, high = self.core.interface.meta['comfort_temp_window']
                current = ctx['current']
                inside = (np.minimum(sensed, current) >= low + 0.1) & (np.maximum(sensed, current) <= high - 0.08)
                self.stable = np.where(inside & occupied, self.stable + 1, 0)
                angle = np.arctan2(obs[self.schedule.index['hod_sin_000']], obs[self.schedule.index['hod_cos_000']]) % (2 * np.pi)
                hour = round(float(angle * 24 / (2 * np.pi)) * 12) % 288 / 12
                target = np.full(len(sensed), HIGH_MARGIN)
                if not (occupied and hour >= self.schedule.morning + 3 and (len(self.errors) >= 24)):
                    self.cool_latched[:] = False
                if occupied and hour >= self.schedule.morning + 3:
                    if COOLING_MODE == 'clock':
                        target[:] = 0.12
                    elif len(self.errors) >= 24:
                        risk = np.maximum(0, np.quantile(np.asarray(self.errors), 0.99, axis=0))
                        entry = (self.stable >= 12) & (model.accepted_updates >= 200)
                        safe = (np.minimum(sensed, current) >= low + 0.02) & (np.maximum(sensed, current) <= high - 0.02)
                        self.cool_latched = (self.cool_latched | entry) & safe
                        ready = self.cool_latched
                        self.hysteresis_retained += int(np.count_nonzero(ready & ~entry))
                        target[ready] = np.clip(risk[ready] + 0.04, 0.12, HIGH_MARGIN)
                if COOLING_MODE == 'clock':
                    self.cool_margin = target
                else:
                    self.cool_margin = np.where(target < self.cool_margin, np.maximum(target, self.cool_margin - 0.02), target)
                cool = (ctx['hi_kw'] < 0) & (self.cool_margin < HIGH_MARGIN - 1e-10)
                if np.any(cool):
                    outside = float(ctx['state']['outside'].mean())
                    free, _ = model.rollout(current, ctx['planning_mass'], outside, 0, scheduled, HORIZON)
                    unit, _ = model.rollout(current, ctx['planning_mass'], outside, 1, scheduled, HORIZON)
                    gain = np.maximum(unit - free, 0.0001)
                    ctx['hi_kw'][cool] = np.minimum(0, ctx['hi_kw'][cool] + (HIGH_MARGIN - self.cool_margin[cool]) / gain[cool])
                    self.changed_zone_steps += int(cool.sum())
                    if self.first_intervention is None:
                        self.first_intervention = self.decisions
                return ctx

            def cooling_finish(ctx, plan):
                if self.core.adapter is not None:
                    model = self.core.adapter.model
                    x = ctx['current']
                    q = plan['capacity'] * (plan['discharge'] - x) / 1000
                    predicted, _ = model.rollout(x, ctx['planning_mass'], float(ctx['state']['outside'].mean()), q, ctx['scheduled'], 1, disturbance_k=model.disturbance)
                    self.pending_forecasts.append((self.decisions + 2, predicted.copy()))
                return finish(ctx, plan)
            self.core.prepare, self.core.finish = (cooling_prepare, cooling_finish)

    ThermalIntervalPolicy = StateCoolingPolicy

    _DualParent = ThermalIntervalPolicy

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
                    self.heat_margin = np.full(model.n, LOW_MARGIN)
                angle = np.arctan2(obs[self.schedule.index['hod_sin_000']], obs[self.schedule.index['hod_cos_000']]) % (2 * np.pi)
                hour = round(float(angle * 24 / (2 * np.pi)) * 12) % 288 / 12
                target = np.full(model.n, LOW_MARGIN)
                if not (occupied and self.schedule.morning + 3 <= hour < self.schedule.evening - 2 and (len(self.errors) >= 24)):
                    self.heat_latched[:] = False
                low, _ = self.core.interface.meta['comfort_temp_window']
                if occupied and self.schedule.morning + 3 <= hour < self.schedule.evening - 2 and (len(self.errors) >= 24):
                    risk = np.maximum(0, np.quantile(-np.asarray(self.errors), 0.99, axis=0))
                    entry = (self.stable >= 12) & (model.accepted_updates >= 200) & (np.minimum(ctx['current'], ctx['state']['temperature']) >= low + 0.15)
                    _, high = self.core.interface.meta['comfort_temp_window']
                    safe = (np.minimum(ctx['current'], ctx['state']['temperature']) >= low + 0.02) & (np.maximum(ctx['current'], ctx['state']['temperature']) <= high - 0.02)
                    self.heat_latched = (self.heat_latched | entry) & safe
                    ready = self.heat_latched
                    self.hysteresis_retained += int(np.count_nonzero(ready & ~entry))
                    target[ready] = np.clip(2 * risk[ready] + 0.04, 0.1, 0.3)
                self.heat_margin = np.where(target < self.heat_margin, np.maximum(target, self.heat_margin - 0.02), target)
                heat = (ctx['lo_kw'] > 0) & (np.abs(self.heat_margin - LOW_MARGIN) > 1e-10)
                if np.any(heat):
                    outside = float(ctx['state']['outside'].mean())
                    free, _ = model.rollout(ctx['current'], ctx['planning_mass'], outside, 0, scheduled, HORIZON)
                    unit, _ = model.rollout(ctx['current'], ctx['planning_mass'], outside, 1, scheduled, HORIZON)
                    gain = np.maximum(unit - free, 0.0001)
                    ctx['lo_kw'][heat] = np.clip(ctx['lo_kw'][heat] + (self.heat_margin[heat] - LOW_MARGIN) / gain[heat], 0, ctx['heating_capacity_kw'][heat])
                    ctx['hi_kw'] = np.maximum(ctx['hi_kw'], ctx['lo_kw'])
                    self.heating_changes += int(heat.sum())
                    if self.first_heating_change is None:
                        self.first_heating_change = self.decisions
                return ctx
            self.core.prepare = dual_prepare

    ThermalIntervalPolicy = DualRiskPolicy


    # Original control stage 2
    class SubmissionPolicy(smart_buildings_inference_server.Policy):
        """SubmissionPolicy: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._occupancy_index = building_meta_data['observation_field_names'].index('num_occupants')
            self._occupancy_norm = float(building_meta_data.get('occupancy_normalization_constant', 0.0))
            self._controller = ThermalIntervalPolicy(building_meta_data, action_spec)

        def get_action(self, obs):
            count = float(obs[self._occupancy_index]) * (self._occupancy_norm + 1.0) + self._occupancy_norm
            if not np.isfinite(count) or count < -0.001:
                raise ValueError('Gateway occupancy contract mismatch: expected raw counts or an explicit occupancy_normalization_constant in metadata.')
            return self._controller.get_action(obs)

    return SubmissionPolicy

DualHysteresisImplementation = _build_dual_hysteresis()

def _build_hourly_heatlearn():
    smart_buildings_inference_server = SimpleNamespace(Policy=_PolicyBase)

    # Original control stage 1
    import numpy as np

    LOW_MARGIN = 0.23

    HIGH_MARGIN = 0.21

    KAPPA = 0.752

    FLUSH_WINDOW = 44

    FLUSH_OA_MARGIN = 3.3

    FLUSH_WARM = 1.08

    FLUSH_COLD = 0.6

    FLUSH_OPEN = 0.98

    HOLIDAY_WAIT = 0.979

    PRIOR_ENV_GAIN = 1.3

    WARM_SCALE_DROP = 0.65

    GLOBAL_PRIOR = np.array([0.018, 0.115, 0.31, 0.05, 0.3, 0.08])

    INITIAL_COVARIANCE = np.diag([1e-05, 0.001, 0.001, 0.001, 0.01, 0.001])

    FORGETTING = 0.9995

    SLAB_STEPS = 24

    DISTURBANCE_STEPS = 5.8

    def floorplan_prior(vav_ids, zone_map, first_outside_k):
        """floorplan_prior: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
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

    class ZoneThermalModel:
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

    import numpy as np

    AIR_CAPACITY = 1.2 * 1006

    WATER_FACTOR = 1000 * 4180 * 0.108 / 3600

    MAX_DISCHARGE_K = 308.15

    HORIZON = 2

    class BuildingInterface:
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
                raise ValueError('thermal_interval mapping requires positive design airflow')
            return {'temperature': temps, 'outside': outside, 'full_capacity': full, 'water': self.read(obs, None, 'supply_water_temperature_sensor')}

        def _set(self, action, index, field, value):
            norm = self.meta['action_normalization_metadata'][field]
            fraction = (value - norm['min_native_value']) / (norm['max_native_value'] - norm['min_native_value'])
            if not np.isfinite(fraction) or not -1e-06 <= fraction <= 1.000001:
                raise ValueError(f'thermal_interval command outside metadata action range: {field}={value}')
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

    class DelayedStateAdapter:
        """DelayedStateAdapter: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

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
        """heat_interval: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        low, high = (model._vector(low) + LOW_MARGIN, model._vector(high) - HIGH_MARGIN)
        if np.any(low > high):
            raise ValueError('Comfort band narrower than the thermal_interval interior margins')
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

    class AirWaterPlant:
        """AirWaterPlant: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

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
        def _group(temp, full, outside, water, lo, hi, sat, recirc):
            mixed = recirc * temp.mean() + (1 - recirc) * outside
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

    class ThermalControlCore:
        """Integration seam for the future schedule layer; deliberately no get_action."""

        def __init__(self, metadata):
            self.interface = BuildingInterface(metadata)
            self.plant = AirWaterPlant(self.interface.members)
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
                self.adapter = DelayedStateAdapter(ZoneThermalModel(interface.vavs, interface.meta.get('zone_map'), state['temperature'], outside))
            current, mass = self.adapter.observe(state['temperature'], disturbance_active)
            heating, cooling = self.plant.capacities(current, state['full_capacity'], state['outside'], state['water'])
            low, high = interface.meta['comfort_temp_window']
            lo, hi = heat_interval(self.adapter.model, current, mass, outside, low, high, heating, cooling, occupied, scheduled=scheduled)
            return {'state': state, 'current': current, 'planning_mass': mass, 'lo_kw': lo, 'hi_kw': hi, 'heating_capacity_kw': heating, 'cooling_capacity_kw': cooling, 'scheduled': scheduled}

        def finish(self, context, plan):
            action = self.interface.encode(plan)
            self.adapter.commit(plan['capacity'], plan['discharge'], float(context['state']['outside'].mean()), context['scheduled'])
            return action

    import numpy as np

    class OccupancySchedule:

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

    class ThermalIntervalPolicy:

        def __init__(self, metadata, action_spec=None):
            self.core = ThermalControlCore(metadata)
            self.schedule = OccupancySchedule(metadata)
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
                context['lo_kw'][heating] = context['heating_capacity_kw'][heating]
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

    _CoolingParent = ThermalIntervalPolicy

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
            prepare, finish = (self.core.prepare, self.core.finish)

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
                        self.errors.append(sensed - prediction)
                        self.errors = self.errors[-48:]
                self.pending_forecasts = [(due, pred) for due, pred in self.pending_forecasts if due > self.decisions]
                low, high = self.core.interface.meta['comfort_temp_window']
                current = ctx['current']
                inside = (np.minimum(sensed, current) >= low + 0.1) & (np.maximum(sensed, current) <= high - 0.08)
                self.stable = np.where(inside & occupied, self.stable + 1, 0)
                angle = np.arctan2(obs[self.schedule.index['hod_sin_000']], obs[self.schedule.index['hod_cos_000']]) % (2 * np.pi)
                hour = round(float(angle * 24 / (2 * np.pi)) * 12) % 288 / 12
                target = np.full(len(sensed), HIGH_MARGIN)
                if not (occupied and hour >= self.schedule.morning + 3 and (len(self.errors) >= 24)):
                    self.cool_latched[:] = False
                if occupied and hour >= self.schedule.morning + 3:
                    if COOLING_MODE == 'clock':
                        target[:] = 0.12
                    elif len(self.errors) >= 24:
                        risk = np.maximum(0, np.quantile(np.asarray(self.errors), 0.99, axis=0))
                        entry = (self.stable >= 12) & (model.accepted_updates >= 200)
                        safe = (np.minimum(sensed, current) >= low + 0.02) & (np.maximum(sensed, current) <= high - 0.02)
                        self.cool_latched = (self.cool_latched | entry) & safe
                        ready = self.cool_latched
                        self.hysteresis_retained += int(np.count_nonzero(ready & ~entry))
                        target[ready] = np.clip(risk[ready] + 0.04, 0.08, HIGH_MARGIN)
                if COOLING_MODE == 'clock':
                    self.cool_margin = target
                else:
                    self.cool_margin = np.where(target < self.cool_margin, np.maximum(target, self.cool_margin - 0.02), target)
                cool = (ctx['hi_kw'] < 0) & (self.cool_margin < HIGH_MARGIN - 1e-10)
                if np.any(cool):
                    outside = float(ctx['state']['outside'].mean())
                    free, _ = model.rollout(current, ctx['planning_mass'], outside, 0, scheduled, HORIZON)
                    unit, _ = model.rollout(current, ctx['planning_mass'], outside, 1, scheduled, HORIZON)
                    gain = np.maximum(unit - free, 0.0001)
                    ctx['hi_kw'][cool] = np.minimum(0, ctx['hi_kw'][cool] + (HIGH_MARGIN - self.cool_margin[cool]) / gain[cool])
                    self.changed_zone_steps += int(cool.sum())
                    if self.first_intervention is None:
                        self.first_intervention = self.decisions
                return ctx

            def cooling_finish(ctx, plan):
                if self.core.adapter is not None:
                    model = self.core.adapter.model
                    x = ctx['current']
                    q = plan['capacity'] * (plan['discharge'] - x) / 1000
                    predicted, _ = model.rollout(x, ctx['planning_mass'], float(ctx['state']['outside'].mean()), q, ctx['scheduled'], 1, disturbance_k=model.disturbance)
                    self.pending_forecasts.append((self.decisions + 2, predicted.copy()))
                return finish(ctx, plan)
            self.core.prepare, self.core.finish = (cooling_prepare, cooling_finish)

    ThermalIntervalPolicy = StateCoolingPolicy

    _DualParent = ThermalIntervalPolicy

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
                    self.heat_margin = np.full(model.n, LOW_MARGIN)
                    self.hourly_surplus = np.zeros((24, model.n))
                    self.hourly_samples = np.zeros((24, model.n), dtype=int)
                angle = np.arctan2(obs[self.schedule.index['hod_sin_000']], obs[self.schedule.index['hod_cos_000']]) % (2 * np.pi)
                hour = round(float(angle * 24 / (2 * np.pi)) * 12) % 288 / 12
                target = np.full(model.n, LOW_MARGIN)
                if not (occupied and self.schedule.morning + 3 <= hour < self.schedule.evening - 1 and (len(self.errors) >= 24)):
                    self.heat_latched[:] = False
                low, _ = self.core.interface.meta['comfort_temp_window']
                if occupied and self.schedule.morning + 3 <= hour < self.schedule.evening - 1 and (len(self.errors) >= 24):
                    risk = np.maximum(0, np.quantile(-np.asarray(self.errors), 0.99, axis=0))
                    entry = (self.stable >= 12) & (model.accepted_updates >= 200) & (np.minimum(ctx['current'], ctx['state']['temperature']) >= low + 0.15)
                    _, high = self.core.interface.meta['comfort_temp_window']
                    safe = (np.minimum(ctx['current'], ctx['state']['temperature']) >= low + 0.02) & (np.maximum(ctx['current'], ctx['state']['temperature']) <= high - 0.02)
                    self.heat_latched = (self.heat_latched | entry) & safe
                    ready = self.heat_latched
                    self.hysteresis_retained += int(np.count_nonzero(ready & ~entry))
                    target[ready] = np.clip(2 * risk[ready] + 0.04, 0.08, 0.3)
                    slot = int(hour) % 24
                    measured = ctx['state']['temperature'] - low
                    learn = ready & self.feedback_delivered & np.isfinite(measured)
                    first = learn & (self.hourly_samples[slot] == 0)
                    self.hourly_surplus[slot, first] = measured[first]
                    self.hourly_surplus[slot, learn] += 0.2 * (measured[learn] - self.hourly_surplus[slot, learn])
                    self.hourly_samples[slot, learn] += 1
                    eligible = ready & (self.hourly_samples[slot] >= 6) & (np.minimum(ctx['current'], ctx['state']['temperature']) >= low + 0.12)
                    correction = np.clip(self.hourly_surplus[slot] - 0.12, 0, 0.1)
                    before = target.copy()
                    target[eligible] = np.maximum(0.08, target[eligible] - correction[eligible])
                    self.feedback_zone_steps += int(np.count_nonzero(target < before - 1e-10))
                self.heat_margin = np.where(target < self.heat_margin, np.maximum(target, self.heat_margin - 0.02), target)
                heat = (ctx['lo_kw'] > 0) & (np.abs(self.heat_margin - LOW_MARGIN) > 1e-10)
                if np.any(heat):
                    outside = float(ctx['state']['outside'].mean())
                    free, _ = model.rollout(ctx['current'], ctx['planning_mass'], outside, 0, scheduled, HORIZON)
                    unit, _ = model.rollout(ctx['current'], ctx['planning_mass'], outside, 1, scheduled, HORIZON)
                    gain = np.maximum(unit - free, 0.0001)
                    ctx['lo_kw'][heat] = np.clip(ctx['lo_kw'][heat] + (self.heat_margin[heat] - LOW_MARGIN) / gain[heat], 0, ctx['heating_capacity_kw'][heat])
                    ctx['hi_kw'] = np.maximum(ctx['hi_kw'], ctx['lo_kw'])
                    self.heating_changes += int(heat.sum())
                    if self.first_heating_change is None:
                        self.first_heating_change = self.decisions
                return ctx
            self.core.prepare = dual_prepare

    ThermalIntervalPolicy = DualRiskPolicy

    _HourlyParent = ThermalIntervalPolicy

    class HourlyHeatPolicy(_HourlyParent):

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.feedback_queue = []
            self.feedback_delivered = False
            self.feedback_zone_steps = 0
            finish = self.core.finish

            def record_final(ctx, plan):
                q = plan['capacity'] * (plan['discharge'] - ctx['current']) / 1000
                self.feedback_queue.append(q > 0.1)
                return finish(ctx, plan)
            self.core.finish = record_final

        def get_action(self, obs):
            self.feedback_delivered = self.feedback_queue.pop(0) if len(self.feedback_queue) >= 2 else False
            return super().get_action(obs)

    ThermalIntervalPolicy = HourlyHeatPolicy


    # Original control stage 2
    class SubmissionPolicy(smart_buildings_inference_server.Policy):
        """SubmissionPolicy: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._occupancy_index = building_meta_data['observation_field_names'].index('num_occupants')
            self._occupancy_norm = float(building_meta_data.get('occupancy_normalization_constant', 0.0))
            self._controller = ThermalIntervalPolicy(building_meta_data, action_spec)

        def get_action(self, obs):
            count = float(obs[self._occupancy_index]) * (self._occupancy_norm + 1.0) + self._occupancy_norm
            if not np.isfinite(count) or count < -0.001:
                raise ValueError('Gateway occupancy contract mismatch: expected raw counts or an explicit occupancy_normalization_constant in metadata.')
            return self._controller.get_action(obs)

    return SubmissionPolicy

HourlyHeatlearnImplementation = _build_hourly_heatlearn()

def _build_joint_economizer():
    smart_buildings_inference_server = SimpleNamespace(Policy=_PolicyBase)

    # Original control stage 1
    import numpy as np

    LOW_MARGIN = 0.23

    HIGH_MARGIN = 0.21

    KAPPA = 0.752

    FLUSH_WINDOW = 44

    FLUSH_OA_MARGIN = 3.3

    FLUSH_WARM = 1.08

    FLUSH_COLD = 0.6

    FLUSH_OPEN = 0.98

    HOLIDAY_WAIT = 0.979

    PRIOR_ENV_GAIN = 1.3

    WARM_SCALE_DROP = 0.65

    GLOBAL_PRIOR = np.array([0.018, 0.115, 0.31, 0.05, 0.3, 0.08])

    INITIAL_COVARIANCE = np.diag([1e-05, 0.001, 0.001, 0.001, 0.01, 0.001])

    FORGETTING = 0.9995

    SLAB_STEPS = 24

    DISTURBANCE_STEPS = 5.8

    def floorplan_prior(vav_ids, zone_map, first_outside_k):
        """floorplan_prior: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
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

    class ZoneThermalModel:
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

    import numpy as np

    AIR_CAPACITY = 1.2 * 1006

    WATER_FACTOR = 1000 * 4180 * 0.108 / 3600

    MAX_DISCHARGE_K = 308.15

    HORIZON = 2

    class BuildingInterface:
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
                raise ValueError('thermal_interval mapping requires positive design airflow')
            return {'temperature': temps, 'outside': outside, 'full_capacity': full, 'water': self.read(obs, None, 'supply_water_temperature_sensor')}

        def _set(self, action, index, field, value):
            norm = self.meta['action_normalization_metadata'][field]
            fraction = (value - norm['min_native_value']) / (norm['max_native_value'] - norm['min_native_value'])
            if not np.isfinite(fraction) or not -1e-06 <= fraction <= 1.000001:
                raise ValueError(f'thermal_interval command outside metadata action range: {field}={value}')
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

    class DelayedStateAdapter:
        """DelayedStateAdapter: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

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
        """heat_interval: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""
        low, high = (model._vector(low) + LOW_MARGIN, model._vector(high) - HIGH_MARGIN)
        if np.any(low > high):
            raise ValueError('Comfort band narrower than the thermal_interval interior margins')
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

    class AirWaterPlant:
        """AirWaterPlant: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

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

    class ThermalControlCore:
        """Integration seam for the future schedule layer; deliberately no get_action."""

        def __init__(self, metadata):
            self.interface = BuildingInterface(metadata)
            self.plant = AirWaterPlant(self.interface.members)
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
                self.adapter = DelayedStateAdapter(ZoneThermalModel(interface.vavs, interface.meta.get('zone_map'), state['temperature'], outside))
            current, mass = self.adapter.observe(state['temperature'], disturbance_active)
            heating, cooling = self.plant.capacities(current, state['full_capacity'], state['outside'], state['water'])
            low, high = interface.meta['comfort_temp_window']
            lo, hi = heat_interval(self.adapter.model, current, mass, outside, low, high, heating, cooling, occupied, scheduled=scheduled)
            return {'state': state, 'current': current, 'planning_mass': mass, 'lo_kw': lo, 'hi_kw': hi, 'heating_capacity_kw': heating, 'cooling_capacity_kw': cooling, 'scheduled': scheduled}

        def finish(self, context, plan):
            action = self.interface.encode(plan)
            self.adapter.commit(plan['capacity'], plan['discharge'], float(context['state']['outside'].mean()), context['scheduled'])
            return action

    import numpy as np

    class OccupancySchedule:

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

    class ThermalIntervalPolicy:

        def __init__(self, metadata, action_spec=None):
            self.core = ThermalControlCore(metadata)
            self.schedule = OccupancySchedule(metadata)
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

    _CoolingParent = ThermalIntervalPolicy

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
            prepare, finish = (self.core.prepare, self.core.finish)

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
                        self.errors.append(sensed - prediction)
                        self.errors = self.errors[-48:]
                self.pending_forecasts = [(due, pred) for due, pred in self.pending_forecasts if due > self.decisions]
                low, high = self.core.interface.meta['comfort_temp_window']
                current = ctx['current']
                inside = (np.minimum(sensed, current) >= low + 0.1) & (np.maximum(sensed, current) <= high - 0.08)
                self.stable = np.where(inside & occupied, self.stable + 1, 0)
                angle = np.arctan2(obs[self.schedule.index['hod_sin_000']], obs[self.schedule.index['hod_cos_000']]) % (2 * np.pi)
                hour = round(float(angle * 24 / (2 * np.pi)) * 12) % 288 / 12
                target = np.full(len(sensed), HIGH_MARGIN)
                if not (occupied and hour >= self.schedule.morning + 3 and (len(self.errors) >= 24)):
                    self.cool_latched[:] = False
                if occupied and hour >= self.schedule.morning + 3:
                    if COOLING_MODE == 'clock':
                        target[:] = 0.12
                    elif len(self.errors) >= 24:
                        risk = np.maximum(0, np.quantile(np.asarray(self.errors), 0.99, axis=0))
                        entry = (self.stable >= 12) & (model.accepted_updates >= 200)
                        safe = (np.minimum(sensed, current) >= low + 0.02) & (np.maximum(sensed, current) <= high - 0.02)
                        self.cool_latched = (self.cool_latched | entry) & safe
                        ready = self.cool_latched
                        self.hysteresis_retained += int(np.count_nonzero(ready & ~entry))
                        target[ready] = np.clip(risk[ready] + 0.04, 0.08, HIGH_MARGIN)
                if COOLING_MODE == 'clock':
                    self.cool_margin = target
                else:
                    self.cool_margin = np.where(target < self.cool_margin, np.maximum(target, self.cool_margin - 0.02), target)
                cool = (ctx['hi_kw'] < 0) & (self.cool_margin < HIGH_MARGIN - 1e-10)
                if np.any(cool):
                    outside = float(ctx['state']['outside'].mean())
                    free, _ = model.rollout(current, ctx['planning_mass'], outside, 0, scheduled, HORIZON)
                    unit, _ = model.rollout(current, ctx['planning_mass'], outside, 1, scheduled, HORIZON)
                    gain = np.maximum(unit - free, 0.0001)
                    ctx['hi_kw'][cool] = np.minimum(0, ctx['hi_kw'][cool] + (HIGH_MARGIN - self.cool_margin[cool]) / gain[cool])
                    self.changed_zone_steps += int(cool.sum())
                    if self.first_intervention is None:
                        self.first_intervention = self.decisions
                return ctx

            def cooling_finish(ctx, plan):
                if self.core.adapter is not None:
                    model = self.core.adapter.model
                    x = ctx['current']
                    q = plan['capacity'] * (plan['discharge'] - x) / 1000
                    predicted, _ = model.rollout(x, ctx['planning_mass'], float(ctx['state']['outside'].mean()), q, ctx['scheduled'], 1, disturbance_k=model.disturbance)
                    self.pending_forecasts.append((self.decisions + 2, predicted.copy()))
                return finish(ctx, plan)
            self.core.prepare, self.core.finish = (cooling_prepare, cooling_finish)

    ThermalIntervalPolicy = StateCoolingPolicy

    _DualParent = ThermalIntervalPolicy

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
                    self.heat_margin = np.full(model.n, LOW_MARGIN)
                    self.hourly_surplus = np.zeros((24, model.n))
                    self.hourly_samples = np.zeros((24, model.n), dtype=int)
                angle = np.arctan2(obs[self.schedule.index['hod_sin_000']], obs[self.schedule.index['hod_cos_000']]) % (2 * np.pi)
                hour = round(float(angle * 24 / (2 * np.pi)) * 12) % 288 / 12
                target = np.full(model.n, LOW_MARGIN)
                if not (occupied and self.schedule.morning + 3 <= hour < self.schedule.evening - 1 and (len(self.errors) >= 24)):
                    self.heat_latched[:] = False
                low, _ = self.core.interface.meta['comfort_temp_window']
                if occupied and self.schedule.morning + 3 <= hour < self.schedule.evening - 1 and (len(self.errors) >= 24):
                    risk = np.maximum(0, np.quantile(-np.asarray(self.errors), 0.99, axis=0))
                    entry = (self.stable >= 12) & (model.accepted_updates >= 200) & (np.minimum(ctx['current'], ctx['state']['temperature']) >= low + 0.15)
                    _, high = self.core.interface.meta['comfort_temp_window']
                    safe = (np.minimum(ctx['current'], ctx['state']['temperature']) >= low + 0.02) & (np.maximum(ctx['current'], ctx['state']['temperature']) <= high - 0.02)
                    self.heat_latched = (self.heat_latched | entry) & safe
                    ready = self.heat_latched
                    self.hysteresis_retained += int(np.count_nonzero(ready & ~entry))
                    target[ready] = np.clip(1.414 * risk[ready] + 0.04, 0.08, 0.3)
                    slot = int(hour) % 24
                    measured = ctx['state']['temperature'] - low
                    learn = ready & self.feedback_delivered & np.isfinite(measured)
                    first = learn & (self.hourly_samples[slot] == 0)
                    self.hourly_surplus[slot, first] = measured[first]
                    self.hourly_surplus[slot, learn] += 0.186 * (measured[learn] - self.hourly_surplus[slot, learn])
                    self.hourly_samples[slot, learn] += 1
                    eligible = ready & (self.hourly_samples[slot] >= 4) & (np.minimum(ctx['current'], ctx['state']['temperature']) >= low + 0.12)
                    correction = np.clip(self.hourly_surplus[slot] - 0.086, 0, 0.138)
                    before = target.copy()
                    target[eligible] = np.maximum(0.08, target[eligible] - correction[eligible])
                    self.feedback_zone_steps += int(np.count_nonzero(target < before - 1e-10))
                self.heat_margin = np.where(target < self.heat_margin, np.maximum(target, self.heat_margin - 0.02), target)
                heat = (ctx['lo_kw'] > 0) & (np.abs(self.heat_margin - LOW_MARGIN) > 1e-10)
                if np.any(heat):
                    outside = float(ctx['state']['outside'].mean())
                    free, _ = model.rollout(ctx['current'], ctx['planning_mass'], outside, 0, scheduled, HORIZON)
                    unit, _ = model.rollout(ctx['current'], ctx['planning_mass'], outside, 1, scheduled, HORIZON)
                    gain = np.maximum(unit - free, 0.0001)
                    ctx['lo_kw'][heat] = np.clip(ctx['lo_kw'][heat] + (self.heat_margin[heat] - LOW_MARGIN) / gain[heat], 0, ctx['heating_capacity_kw'][heat])
                    ctx['hi_kw'] = np.maximum(ctx['hi_kw'], ctx['lo_kw'])
                    self.heating_changes += int(heat.sum())
                    if self.first_heating_change is None:
                        self.first_heating_change = self.decisions
                return ctx
            self.core.prepare = dual_prepare

    ThermalIntervalPolicy = DualRiskPolicy

    _HourlyParent = ThermalIntervalPolicy

    class HourlyHeatPolicy(_HourlyParent):

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.feedback_queue = []
            self.feedback_delivered = False
            self.feedback_zone_steps = 0
            finish = self.core.finish

            def record_final(ctx, plan):
                q = plan['capacity'] * (plan['discharge'] - ctx['current']) / 1000
                self.feedback_queue.append(q > 0.1)
                return finish(ctx, plan)
            self.core.finish = record_final

        def get_action(self, obs):
            self.feedback_delivered = self.feedback_queue.pop(0) if len(self.feedback_queue) >= 2 else False
            return super().get_action(obs)

    ThermalIntervalPolicy = HourlyHeatPolicy

    _AdaptivePreheatParent = ThermalIntervalPolicy

    class AdaptivePreheatPolicy(_AdaptivePreheatParent):

        def optimal_start(self, context, clock):
            heating, cooling = super().optimal_start(context, clock)
            capacity = context['heating_capacity_kw']
            self.preheat_request = KAPPA * capacity
            if heating.any():
                model = self.core.adapter.model
                n = min(clock['until_start'], 192)
                x, m = (context['current'], context['planning_mass'])
                outside = float(context['state']['outside'].mean())
                free, _ = model.rollout(x, m, outside, 0.0, False, n)
                unit, _ = model.rollout(x, m, outside, 1.0, False, n)
                gain = np.maximum(unit - free, 0.0001)
                low, _ = self.core.interface.meta['comfort_temp_window']
                required = (low + 0.05 - free) / gain
                self.preheat_request = np.clip(required, 0.4 * capacity, capacity)
                self.adaptive_preheat_zone_steps += int(heating.sum())
            return (heating, cooling)

        def __init__(self, metadata, action_spec=None):
            super().__init__(metadata, action_spec)
            self.adaptive_preheat_zone_steps = 0

    ThermalIntervalPolicy = AdaptivePreheatPolicy

    _FlowMixBase = AirWaterPlant

    class FlowMixPlant(_FlowMixBase):

        @staticmethod
        def _group(temp, full, outside, water, lo, hi, sat, recirc):
            baseline = _FlowMixBase._group(temp, full, outside, water, lo, hi, sat, recirc)
            returned = float(temp.mean())
            result = baseline
            for _ in range(8):
                share = 0.7
                if sat != 305 and outside < returned - 1:
                    share = float(np.clip(1 - (returned - sat) / (returned - outside), 0, 0.7))
                result = _FlowMixBase._group(temp, full, outside, water, lo, hi, sat, share, return_k=returned)
                flow = result['capacity']
                if flow.sum() <= 0:
                    return baseline
                actual_return = float(np.dot(flow, temp) / flow.sum())
                if abs(actual_return - returned) < 0.001:
                    return result
                returned = actual_return
            return baseline

    AirWaterPlant = FlowMixPlant

    _JointEconomizerParent = AirWaterPlant

    class JointEconomizerPlant(_JointEconomizerParent):

        @staticmethod
        def fixed_share(temp, full, outside, water, lo, hi, sat, share):
            returned = float(temp.mean())
            for _ in range(8):
                p = _FlowMixBase._group(temp, full, outside, water, lo, hi, sat, share, return_k=returned)
                actual = float(np.dot(p['capacity'], temp) / p['capacity'].sum())
                if abs(actual - returned) < 0.001:
                    return p
                returned = actual
            return None

        def map_intervals(self, temp, full, outside, water, lo, hi):
            plan = super().map_intervals(temp, full, outside, water, lo, hi)
            water = max(float(water), 310.0)
            for a, idx in enumerate(self.members):
                if not np.any(hi[idx] < 0):
                    continue
                before_under = np.maximum(lo[idx] - plan['heat_kw'][idx], 0)
                before_over = np.maximum(plan['heat_kw'][idx] - hi[idx], 0)
                best_cost = min(plan['candidate_costs'][a])
                chosen = None
                for sat in (285.0, 287.0, 289.0, 291.0, 293.0):
                    for share in (0.0, 0.35, 0.7):
                        p = self.fixed_share(temp[idx], full[idx], outside[a], water, lo[idx], hi[idx], sat, share)
                        if p is None:
                            continue
                        if (np.maximum(lo[idx] - p['heat_kw'], 0) > before_under + 1e-08).any():
                            continue
                        if (np.maximum(p['heat_kw'] - hi[idx], 0) > before_over + 1e-08).any():
                            continue
                        if p['cost'] < best_cost - 1e-06:
                            chosen, best_cost = (p, p['cost'])
                if chosen is None:
                    continue
                for key in ('sat', 'pressure', 'recirc'):
                    plan[key][a] = chosen[key]
                for key in ('capacity', 'discharge', 'water_capacity', 'damper', 'heat_kw'):
                    plan[key][idx] = chosen[key]
                plan['candidate_costs'][a].append(best_cost)
            wc = plan['water_capacity']
            plan['pump'] = float(np.clip((1.05 * wc.max() / WATER_FACTOR) ** 2, 1, 20)) if np.any(wc > 0) else 0.0
            plan['valve'] = np.clip(wc / (WATER_FACTOR * np.sqrt(plan['pump'])), 0, 1) if plan['pump'] else np.zeros(len(temp))
            return plan

    AirWaterPlant = JointEconomizerPlant


    # Original control stage 2
    class SubmissionPolicy(smart_buildings_inference_server.Policy):
        """SubmissionPolicy: adaptive thermal modelling, delayed observations and constrained HVAC control. Method details and source references are documented separately."""

        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._occupancy_index = building_meta_data['observation_field_names'].index('num_occupants')
            self._occupancy_norm = float(building_meta_data.get('occupancy_normalization_constant', 0.0))
            self._controller = ThermalIntervalPolicy(building_meta_data, action_spec)

        def get_action(self, obs):
            count = float(obs[self._occupancy_index]) * (self._occupancy_norm + 1.0) + self._occupancy_norm
            if not np.isfinite(count) or count < -0.001:
                raise ValueError('Gateway occupancy contract mismatch: expected raw counts or an explicit occupancy_normalization_constant in metadata.')
            return self._controller.get_action(obs)

    return SubmissionPolicy, AirWaterPlant

JointEconomizerImplementation, _FlowMixPlant = _build_joint_economizer()

def _build_hbd(water350=False, regime_overrides=None):
    # ============ EXPERIMENT SWITCH (the only edit between runs is VARIANT) ============
    # 'control' reproduces the pasted run (Atlanta total -22.7343). Every other variant changes ONE thing.
    VARIANTS = {'control': {}, 'water_350': {'water350': True}}
    VARIANT = 'water_350' if water350 else 'control'
    print('[variant]', VARIANT, VARIANTS[VARIANT], flush=True)

    """Heat-Balance Dispatch controller for the Smart Buildings challenge.

    Written from scratch against the public simulator equations. Three layers:

    1. ZoneObserver   - one heat-balance equation per zone, identified online, used
                        to bridge the one-step-old temperature readings.
    2. Dispatch       - for every air handler, enumerate operating points
                        (pressure, supply setpoint, recirculation, or OFF), solve
                        each zone's cheapest damper and coil duty in closed form,
                        and keep the cheapest point in fuel-weighted watts.
    3. OccupancySense - attribute each head-count drop to the zone whose temperature
                        shows the matching one-occupant heat step, and release zones
                        that are provably empty.

    Only the supplied metadata and current or past observations are used.
    """

    import math
    import re

    import numpy as np


    def _natural(text):
        return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(text))]


    class HeatBalanceDispatchPolicy:
        name = "heat_balance_dispatch"

        # --- plant constants published in the simulator source ---
        AIR_WK = 1.2 * 1006.0            # W/K per m3/s of air
        COIL_WK = 4180.0 * 1000.0 * 0.108 / 3600.0   # W/K of water per unit valve at 1 bar
        DISCHARGE_LIMIT = 308.15         # K, hottest air a VAV box may discharge
        DESIGN_PRESSURE = 2000.0         # Pa at which a full damper gives rated flow
        PRESSURE_FLOOR = 200.0
        DAMPER_FLOOR = 0.10
        RECIRCULATION_CAP = 0.70
        FAN_EFFICIENCY = 0.90
        COOLING_COP = 3.5
        STEP_SECONDS = 300.0
        PERSON_W = 70.0

        # --- tuning ---
        ELECTRIC_WEIGHT = 1.9            # one W of electricity costs about 1.9 W of gas in reward
        COMFORT_W_PER_K = 30000.0        # reward value of one zone-kelvin outside the band
        ZONE_J_PER_M2K = 3620.0          # room air heat capacity per m2 of floor (3 m ceiling)
        MASS_W_PER_M2K = 8.0             # coupling of room air to slab, furnishings and partitions
        MASS_RATE = 0.022                # share of the air-to-mass gap the mass closes per step
        GAIN_STEP_W_PER_M2 = 8.0         # schedule-driven internal gain step at mode changes
        BASE_MARGIN = 0.06
        MARGIN_SIGMA = 2.5
        MAX_MARGIN = 0.50
        DISTURBANCE_RATE = 0.50
        GAIN_RATE = 0.04
        SETBACK_COLD = 12.0
        SETBACK_WARM = 10.0
        HOT_WATER_ACTIVE = 332.0
        HOT_WATER_IDLE = 310.0
        HOT_WATER_BOOST = 350.0
        EMPTY_CONFIRM_HOURS = 1.0
        LEAD_BASE_HOURS = 0.20
        LEAD_HOURS_PER_K = 0.11
        LEAD_MIN_HOURS = 0.5
        LEAD_MAX_HOURS = 3.0

        PRESSURES = np.array([200.0, 260.0, 340.0, 450.0, 600.0, 800.0, 1100.0, 1500.0, 2000.0])
        SETPOINTS = np.array([285.0, 286.5, 288.0, 290.0, 292.0, 294.0, 296.0, 298.0, 301.0, 305.0])
        RECIRCULATIONS = np.array([0.70, 0.50, 0.25, 0.0])

        # --- occupancy sensing ---
        OCC_ENABLED = True
        OCC_ONE = (0.62, 1.50)
        OCC_TWO_TOLERANCE = 0.42
        OCC_GRAY = 0.45
        OCC_MAX_SPREAD = 0.30
        OCC_MIN_SAMPLES = 8
        OCC_SIGNATURE_RANGE = (0.3, 3.0)
        OCC_RELEASE_COLD = 3.0
        OCC_RELEASE_WARM = 10.0

        # ------------------------------------------------------------------ setup
        def __init__(self, building_meta_data, action_spec=None):
            meta = building_meta_data
            self.meta = meta
            self.n_continuous = int(meta["n_continuous_action"])
            self.n_discrete = int(meta["n_discrete_action"])
            names = [str(name) for name in meta["observation_field_names"]]
            self.n_obs = len(names)
            self.col = {name: i for i, name in enumerate(names)}
            self.obs_norm = meta.get("observation_normalization_metadata", {}) or {}
            self.act_norm = meta.get("action_normalization_metadata", {}) or {}

            zone_actions = meta["zone_action_indices"]
            self.zones = sorted(zone_actions, key=_natural)
            self.nz = len(self.zones)
            index_of = {zone: i for i, zone in enumerate(self.zones)}
            self.damper_slot = np.array([zone_actions[z]["supply_air_damper_percentage_command"] for z in self.zones])
            self.valve_slot = np.array([zone_actions[z]["reheat_valve_percentage_command"] for z in self.zones])
            self.temp_col = np.array([self.col[f"{z}_zone_air_temperature_sensor"] for z in self.zones])
            self.flow_col = np.array([self.col.get(f"{z}_supply_air_flowrate_setpoint", -1) for z in self.zones])

            assignments = meta.get("ahu_zone_assignments") or meta.get("aha_zone_assignments") or {}
            self.ahus = sorted(assignments, key=_natural)
            self.na = len(self.ahus)
            self.members = []
            self.zone_ahu = np.zeros(self.nz, dtype=int)
            self.outside_col = []
            for a, ahu in enumerate(self.ahus):
                group = np.array([index_of[str(room).replace("room_", "VAV_")] for room in assignments[ahu]
                                  if str(room).replace("room_", "VAV_") in index_of], dtype=int)
                self.members.append(group)
                self.zone_ahu[group] = a
                self.outside_col.append(self._find(f"ahs_{ahu}_outside_air_temperature_sensor",
                                                   "outside_air_temperature_sensor"))
            self.sat_slot = list(meta["temp_indices"])
            self.pressure_slot = list(meta["pressure_indices"])
            self.recirc_slot = list(meta["recirculation_indices"])
            self.water_slot = list(meta["water_indices"])
            self.water_col = self._find("hws_supply_water_temperature_sensor", "supply_water_temperature_sensor")
            self.now_col = self.col.get("comfort_mode_now")
            self.count_col = self.col.get("num_occupants")
            self.comfort = tuple(float(v) for v in meta["comfort_temp_window"])
            self.day_start = float(meta.get("morning_start_hour", 6))
            self.day_end = float(meta.get("evening_start_hour", 19))
            self.area = self._floor_areas(meta.get("zone_map"))

            # operating-point grid, flattened to one axis
            p, s, r = np.meshgrid(self.PRESSURES, self.SETPOINTS, self.RECIRCULATIONS, indexing="ij")
            self.grid_p, self.grid_s, self.grid_r = p.ravel(), s.ravel(), r.ravel()
            self.reset()

        def _find(self, exact, suffix):
            if exact in self.col:
                return self.col[exact]
            for name, i in self.col.items():
                if name.endswith(suffix):
                    return i
            return None

        def _floor_areas(self, zone_map):
            """Floor area in m2 per zone: rooms are the connected interior regions of
            the public zone map, numbered in row-major order of their first cell."""
            fallback = np.full(self.nz, 120.0)
            if zone_map is None:
                return fallback
            try:
                grid = np.asarray(zone_map)
                if grid.ndim != 2 or grid.size > 6_000_000:
                    return fallback
                interior = grid == 0
                label = np.zeros(grid.shape, dtype=np.int32)
                sizes = []
                rows, cols = grid.shape
                for start in np.flatnonzero(interior.ravel()):
                    r0, c0 = divmod(int(start), cols)
                    if label[r0, c0]:
                        continue
                    tag = len(sizes) + 1
                    label[r0, c0] = tag
                    stack = [(r0, c0)]
                    count = 0
                    while stack:
                        r, c = stack.pop()
                        count += 1
                        for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                            if 0 <= rr < rows and 0 <= cc < cols and interior[rr, cc] and not label[rr, cc]:
                                label[rr, cc] = tag
                                stack.append((rr, cc))
                    sizes.append(count)
                if len(sizes) != self.nz:
                    return fallback
                out = fallback.copy()
                for i, zone in enumerate(self.zones):
                    found = re.search(r"(\d+)$", zone)
                    number = int(found.group(1)) - 1 if found else i
                    if 0 <= number < len(sizes):
                        out[i] = max(4.0, 0.04 * sizes[number])
                return out
            except Exception:
                return fallback

        def reset(self):
            n = self.nz
            self.k = 0
            self.gain0 = self.STEP_SECONDS / (self.ZONE_J_PER_M2K * self.area)   # K per W per step
            self.gain = self.gain0.copy()
            self.load = np.zeros(n)                       # W of unmodelled heat into each zone
            self.coupling = self.MASS_W_PER_M2K * self.area    # W/K between room air and its thermal mass
            self.mass = None                              # slow thermal-mass temperature
            self.mode_step = self.GAIN_STEP_W_PER_M2 * self.area
            self.noise = np.full(n, 0.03)
            self.seen = None                              # last temperature reading
            self.applied = []                             # recent (G, Ts, q, mode) per step
            self.last_flow = np.full(n, 0.1)
            self.heat_clock = 10 ** 6
            self.boost_until = -1
            self.lead_scale = 1.0
            self.morning_checked = True
            self.hours_in_day = 0.0
            self.innovation = None
            self.sensitivity = None
            # occupancy sensing
            self.count_1 = None
            self.count_2 = None
            self.departures = np.zeros(n, dtype=int)
            self.released = np.zeros(n, dtype=bool)
            self.peak = 0.0
            self.leaving = False
            self.day_off = False
            self.sense_dead = False
            self.samples = []
            self.stats = {"departures_seen": 0, "departures_credited": 0, "released_zone_steps": 0,
                          "ahu_on_steps": 0, "ahu_off_steps": 0, "shortfall_k": 0.0}

        # ------------------------------------------------------------- decoding
        def _kelvin(self, value, key, default):
            value = float(value)
            if 150.0 < value < 450.0:
                return value
            info = self.obs_norm.get(key, {})
            mean = float(info.get("sample_mean", default))
            std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 1.0)))))
            value = value * std + mean
            return value if np.isfinite(value) and 150.0 < value < 450.0 else default

        def _zone_temperatures(self, obs):
            info = self.obs_norm.get("zone_air_temperature_sensor", {})
            mean = float(info.get("sample_mean", 295.0))
            std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 25.0)))))
            raw = obs[self.temp_col]
            value = np.where((raw > 150.0) & (raw < 450.0), raw, raw * std + mean)
            backup = self.seen if self.seen is not None else np.full(self.nz, 295.0)
            return np.where(np.isfinite(value) & (value > 150.0) & (value < 450.0), value, backup)

        def _clock(self, obs):
            hour = (self.day_start + self.k / 12.0) % 24.0
            day = None
            if "hod_sin_000" in self.col and "hod_cos_000" in self.col:
                hour = (math.atan2(obs[self.col["hod_sin_000"]], obs[self.col["hod_cos_000"]]) % (2 * math.pi)) * 12 / math.pi
            if "dow_sin_000" in self.col and "dow_cos_000" in self.col:
                day = int(round((math.atan2(obs[self.col["dow_sin_000"]], obs[self.col["dow_cos_000"]])
                                 % (2 * math.pi)) * 7 / (2 * math.pi))) % 7
            return hour, day

        def _hours_to_start(self, hour, day):
            """Hours until the next scheduled comfort period (Monday is day 0)."""
            if day is None:
                return (self.day_start - hour) % 24.0
            if day <= 4 and hour < self.day_start:
                return self.day_start - hour
            tomorrow = (day + 1) % 7
            if tomorrow <= 4:
                return 24.0 - hour + self.day_start
            return 99.0

        def _encode(self, key, value, low, high):
            info = self.act_norm.get(key, {})
            lo = float(info.get("min_native_value", low))
            hi = float(info.get("max_native_value", high))
            nlo = float(info.get("min_normalized_value", -1.0))
            nhi = float(info.get("max_normalized_value", 1.0))
            value = np.clip(value, lo, hi)
            return nlo + (value - lo) * (nhi - nlo) / max(hi - lo, 1e-9)

        # ------------------------------------------------------------- observer
        def _step_model(self, temperature, record, load):
            conductance, supply, coil = record[0], record[1], record[2]
            return (temperature + self.gain * (coil + conductance * supply + self.coupling * record[4] + load)) / (
                1.0 + self.gain * (conductance + self.coupling))

        def _mode_load(self, mode):
            return self.load + (self.mode_step if mode else 0.0)

        def _observe(self, reading):
            """Fold one new (one step old) reading into the zone heat balances."""
            self.innovation = None
            self.sensitivity = None
            if self.mass is None:
                self.mass = reading.copy()
            else:
                self.mass = self.mass + self.MASS_RATE * (reading - self.mass)
            if self.seen is not None and len(self.applied) >= 2:
                record = self.applied[-2]                 # the action that produced this reading
                total = self._mode_load(record[3])
                predicted = self._step_model(self.seen, record, total)
                error = np.clip(reading - predicted, -3.0, 3.0)
                stiffness = (1.0 + self.gain * (record[0] + self.coupling)) / self.gain
                self.innovation = error
                self.sensitivity = 1.0 / stiffness
                self.noise = 0.95 * self.noise + 0.05 * np.minimum(np.abs(error), 1.0)
                changed = len(self.applied) >= 3 and self.applied[-3][3] != record[3]
                if changed:
                    # The schedule switched internal gains: learn the step itself.
                    sign = 1.0 if record[3] else -1.0
                    self.mode_step = np.clip(self.mode_step + 0.5 * sign * error * stiffness, 0.0, 40.0 * self.area)
                else:
                    self.load = self.load + self.DISTURBANCE_RATE * error * stiffness
                drive = record[2] + record[0] * (record[1] - predicted) + self.coupling * (record[4] - predicted) + total
                self.gain = np.clip(self.gain + self.GAIN_RATE * error * (1.0 + self.gain * (record[0] + self.coupling)) * drive
                                    / (drive * drive + 400.0 ** 2), 0.35 * self.gain0, 3.0 * self.gain0)
            self.seen = reading.copy()

        # ----------------------------------------------------- occupancy sensing
        def _capacity(self):
            return max(1, int(math.ceil(self.peak / max(1, self.nz) - 1e-9)))

        def _sense(self, obs):
            if self.sense_dead or self.count_col is None:
                return
            count = float(obs[self.count_col])
            if not np.isfinite(count) or count < -0.5 or abs(count - round(count)) > 1e-6:
                self.sense_dead = True
                self.released[:] = False
                return
            count = float(round(count))
            previous, older = self.count_1, self.count_2
            self.count_2, self.count_1 = previous, count
            if previous is None:
                return
            if count == 0.0 and previous == 0.0:
                self.departures[:] = 0
                self.released[:] = False
                self.leaving = False
                self.day_off = False
                return
            self.peak = max(self.peak, count)
            if older is None or previous == older:
                return
            change = previous - older
            if change > 0.0 and self.leaving:
                self.day_off = True
                self.released[:] = False
            if change < 0.0:
                self.leaving = True
                self.stats["departures_seen"] += int(round(-change))
            if self.innovation is None or self.sensitivity is None:
                return
            moved = int(round(abs(change)))
            raw = math.copysign(1.0, change) * self.innovation / (self.PERSON_W * self.sensitivity)
            surprise = raw - np.median(raw)
            for group in self.members:
                if group.size >= 4:
                    surprise[group] = raw[group] - np.median(raw[group])
            if moved == 1 and self.nz >= 3:
                order = np.argsort(surprise)
                best, second = float(surprise[order[-1]]), float(surprise[order[-2]])
                spread = 1.4826 * float(np.median(np.abs(surprise)))
                low, high = self.OCC_SIGNATURE_RANGE
                if low < best < high and best > 8.0 * spread and best > 3.0 * max(second, 0.0):
                    self.samples.append(best)
                    if len(self.samples) > 400:
                        del self.samples[0]
            if change > 0.0 or self.day_off or len(self.samples) < self.OCC_MIN_SAMPLES:
                return
            people = surprise / float(np.median(self.samples))
            if 1.4826 * float(np.median(np.abs(people))) > self.OCC_MAX_SPREAD:
                return
            credit = np.zeros(self.nz, dtype=int)
            for zone in range(self.nz):
                value = float(people[zone])
                if value >= self.OCC_ONE[0]:
                    if value <= self.OCC_ONE[1]:
                        credit[zone] = 1
                    elif abs(value - round(value)) <= self.OCC_TWO_TOLERANCE:
                        credit[zone] = int(round(value))
                    else:
                        return
                elif value > self.OCC_GRAY:
                    return
            capacity = self._capacity()
            if int(credit.sum()) != moved or np.any(self.departures + credit > capacity):
                return
            self.departures += credit
            self.stats["departures_credited"] += moved
            self.released |= self.departures >= capacity

        # -------------------------------------------------------------- targets
        def _targets(self, obs, estimate, hour, day):
            now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
            count = float(obs[self.count_col]) if self.count_col is not None else 1.0
            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
            comfort_low = self.comfort[0] + margin
            comfort_high = self.comfort[1] - margin
            idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
            idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
            if now:
                elapsed = (hour - self.day_start) % 24.0
                if not self.morning_checked and elapsed < 0.5:
                    # Self-tuning start: late zones lengthen tomorrow's lead, early ones shorten it.
                    late = float(np.max(np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])))
                    self.lead_scale = float(np.clip(self.lead_scale * (1.3 if late > 0.25 else 0.96), 0.5, 4.0))
                    self.morning_checked = True
                empty = np.isfinite(count) and count == 0.0 and elapsed >= self.EMPTY_CONFIRM_HOURS
                if empty:
                    return idle_low, idle_high, now, False
                low, high = comfort_low.copy(), comfort_high.copy()
                if self.OCC_ENABLED and not self.sense_dead and not self.day_off and self.leaving and self.released.any():
                    gone = self.released
                    low = np.where(gone, self.comfort[0] - self.OCC_RELEASE_COLD, low)
                    high = np.where(gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
                    self.stats["released_zone_steps"] += int(gone.sum())
                return low, high, now, True
            wait = self._hours_to_start(hour, day)
            gap = float(np.max(np.maximum(comfort_low - estimate, estimate - comfort_high)))
            lead = float(np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(gap, 0.0)) * self.lead_scale,
                                 self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
            if wait <= lead:
                self.morning_checked = False
                steps_left = max(1.0, wait * 12.0 - 3.0)
                low = np.where(estimate < comfort_low, estimate + (comfort_low - estimate) / steps_left, comfort_low)
                high = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) / steps_left, comfort_high)
                return np.minimum(low, comfort_low), np.maximum(high, comfort_high), now, True
            return idle_low, idle_high, now, False

        # ------------------------------------------------------------- dispatch
        def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
            """Cheapest operating point for one air handler. Returns a dict of commands."""
            gain = self.gain[group]
            tie = self.coupling[group]
            pull = load + tie * mass                       # everything that is not the air handler or coil
            need_low = (low - temp) / gain + tie * low - pull     # W needed to reach the lower limit
            need_high = (high - temp) / gain + tie * high - pull  # W allowed before crossing the upper limit
            floating = (temp + gain * pull) / (1.0 + gain * tie)
            miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
            cost_off = self.COMFORT_W_PER_K * float(miss_off.sum())
            off = {"run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": self.RECIRCULATION_CAP,
                   "damper": np.full(group.size, self.DAMPER_FLOOR), "conductance": np.zeros(group.size),
                   "supply": np.full(group.size, outside), "coil": np.zeros(group.size), "miss": float(miss_off.sum())}
            if cost_off <= 0.0 or not engaged:
                return off
            weights = self.last_flow[group]
            back = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))
            p, s, r = self.grid_p, self.grid_s, self.grid_r
            mixed = r * back + (1.0 - r) * outside
            supply = np.minimum(s, mixed)[:, None]                       # (C, 1)
            full = self.AIR_WK * max_flow[None, :] * np.sqrt(p / self.DESIGN_PRESSURE)[:, None]   # (C, Z)
            least = self.DAMPER_FLOOR * full
            hot = min(self.DISCHARGE_LIMIT, water)
            lo, hi = low[None, :], high[None, :]
            nl, nh = need_low[None, :], need_high[None, :]
            # heating branch: least air that lets the coil cover the need at the discharge limit
            heat = least * (supply - lo) < nl
            span = np.maximum(hot - lo, 0.5)
            # The pump tops out at 20 bar, so a coil cannot give more than this however much
            # air passes it; air beyond the point where that heat reaches the discharge
            # limit only dilutes it with cold supply air.
            water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)       # (C, 1)
            useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
            g_heat = np.clip(np.maximum(least, nl / span), least, np.minimum(full, useful))
            warm_air = supply > lo + 0.5
            g_warm = np.clip(nl / np.maximum(supply - lo, 0.5), least, full)
            g_heat = np.where(warm_air, g_warm, g_heat)
            coil = np.clip(nl + g_heat * (lo - supply), 0.0,
                           np.minimum(g_heat * np.maximum(hot - supply, 0.0), water_cap))
            # cooling branch: just enough air at this supply temperature
            cool = least * (supply - hi) > nh
            g_cool = np.where(supply < hi - 0.3, np.clip(-nh / np.maximum(hi - supply, 0.3), least, full),
                              np.where(supply < temp[None, :], full, least))
            conductance = np.where(heat, g_heat, np.where(cool, g_cool, least))
            coil = np.where(heat, coil, 0.0)
            after = (temp[None, :] + gain[None, :] * (coil + conductance * supply + pull[None, :])) / (
                1.0 + gain[None, :] * (conductance + tie[None, :]))
            miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
            air = conductance.sum(axis=1)
            fan = air / self.AIR_WK * np.maximum(p, self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY * (2.0 - r)
            chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP
            cost = (self.ELECTRIC_WEIGHT * (fan + chiller) + coil.sum(axis=1)
                    + self.COMFORT_W_PER_K * miss.sum(axis=1))
            best = int(np.argmin(cost))
            if cost_off <= cost[best]:
                return off
            return {"run": 1, "pressure": float(p[best]), "setpoint": float(s[best]), "recirc": float(r[best]),
                    "damper": np.clip(conductance[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
                    "conductance": conductance[best], "supply": np.full(group.size, float(supply[best, 0])),
                    "coil": coil[best], "miss": float(miss[best].sum())}

        # --------------------------------------------------------------- action
        def get_action(self, obs):
            """Never let one bad step end the episode: on any error repeat the last action."""
            try:
                action = self._decide(obs)
                self.last_action = action
                return action
            except Exception:
                self.stats["guarded_steps"] = self.stats.get("guarded_steps", 0) + 1
                self.k += 1
                if getattr(self, "last_action", None) is not None:
                    return self.last_action
                continuous = np.zeros(self.n_continuous, dtype=np.float32)
                continuous[self.valve_slot] = -1.0
                return {"continuous_action": continuous, "discrete_action": np.ones(self.n_discrete, dtype=np.int32)}

        def _decide(self, obs):
            obs = np.asarray(obs, dtype=float).reshape(-1)
            reading = self._zone_temperatures(obs)
            self._observe(reading)
            try:
                self._sense(obs)
            except Exception:
                self.sense_dead = True
                self.released[:] = False
            hour, day = self._clock(obs)
            now_flag = bool(obs[self.now_col] > 0.5) if self.now_col is not None else True
            # Bridge the reading delay: replay the action that is still in flight.
            estimate = reading
            if self.applied:
                estimate = self._step_model(reading, self.applied[-1], self._mode_load(self.applied[-1][3]))
                estimate = np.clip(estimate, reading - 6.0, reading + 6.0)
            mass_now = self.mass + self.MASS_RATE * (estimate - self.mass)
            low, high, now, engaged = self._targets(obs, estimate, hour, day)
            load = self._mode_load(now_flag)
            self.debug = (estimate.copy(), low.copy(), high.copy(), reading.copy())
            outside = np.array([self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
                                for c in self.outside_col])
            water = self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", 330.0) if self.water_col is not None else 330.0
            max_flow = np.full(self.nz, 2.0)
            known = self.flow_col >= 0
            if np.any(known):
                listed = obs[self.flow_col[known]]
                max_flow[known] = np.where(np.isfinite(listed) & (listed > 0.01) & (listed < 100.0), listed, 2.0)

            continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
            discrete = np.zeros(self.n_discrete, dtype=np.int32)
            conductance = np.zeros(self.nz)
            supply = np.full(self.nz, 290.0)
            coil = np.zeros(self.nz)
            for a, group in enumerate(self.members):
                if not group.size:
                    continue
                plan = self._dispatch(group, estimate[group], low[group], high[group], load[group], mass_now[group],
                                      float(outside[a]), water, max_flow[group], engaged)
                discrete[a] = plan["run"]
                self.stats["ahu_on_steps" if plan["run"] else "ahu_off_steps"] += 1
                self.stats["shortfall_k"] += plan["miss"]
                name = self.ahus[a]
                continuous[self.sat_slot[a]] = self._encode(f"{name}_supply_air_temperature_setpoint", plan["setpoint"], 285.0, 305.0)
                continuous[self.pressure_slot[a]] = self._encode(f"{name}_supply_air_static_pressure_setpoint", plan["pressure"], 0.0, 2000.0)
                continuous[self.recirc_slot[a]] = self._encode(f"{name}_recirculation_percentage_command", plan["recirc"], 0.0, 1.0)
                continuous[self.damper_slot[group]] = self._encode("supply_air_damper_percentage_command", plan["damper"], 0.0, 1.0)
                conductance[group] = plan["conductance"]
                supply[group] = plan["supply"]
                coil[group] = plan["coil"]
            # Hot water: one pump pressure for the hungriest coil, each valve its own share.
            lift = np.maximum(water - supply, 1.0)
            want = coil / (self.COIL_WK * lift)
            pressure = float(np.clip(np.max(want) ** 2 * 1.03, 0.0, 20.0)) if np.any(coil > 1.0) else 0.0
            if pressure > 0.0:
                valve = np.clip(want / math.sqrt(pressure), 0.0, 1.0)
                discrete[-1] = 1
                self.heat_clock = 0
            else:
                valve = np.zeros(self.nz)
                self.heat_clock += 1
            delivered = np.minimum(self.COIL_WK * math.sqrt(pressure) * valve * np.maximum(water - supply, 0.0),
                                   conductance * np.maximum(self.DISCHARGE_LIMIT - supply, 0.0))
            continuous[self.valve_slot] = self._encode("reheat_valve_percentage_command", valve, 0.0, 1.0)
            if self.water_slot:
                if pressure > 9.0:
                    self.boost_until = self.k + 36        # coils near their limit: run the loop hotter
                target = self.HOT_WATER_IDLE
                if self.heat_clock < 24:
                    target = self.HOT_WATER_BOOST if self.k < self.boost_until else self.HOT_WATER_ACTIVE
                continuous[self.water_slot[0]] = self._encode("supply_water_temperature_setpoint", target, 310.0, 350.0)
            if len(self.pressure_slot) > self.na:
                continuous[self.pressure_slot[-1]] = self._encode("differential_pressure_setpoint", pressure, 0.0, 20.0)
            self.applied.append((conductance, supply, delivered, now_flag, mass_now))
            if len(self.applied) > 4:
                del self.applied[0]
            moving = conductance / self.AIR_WK
            if np.any(moving > 0.0):
                self.last_flow = np.where(moving > 0.0, moving, 1e-3)
            self.k += 1
            return {"continuous_action": np.clip(np.nan_to_num(continuous, nan=-1.0), -1.0, 1.0).astype(np.float32),
                    "discrete_action": discrete.astype(np.int32)}

        def experiment_diagnostics(self):
            return {**{"occupancy_" + key: value for key, value in self.stats.items()},
                    "occupancy_signature": float(np.median(self.samples)) if self.samples else 0.0,
                    "occupancy_capacity": self._capacity(), "occupancy_day_disabled": 0.0,
                    "occupancy_lead_scale": self.lead_scale}


    # ---------------------------------------------------------------------------------------------------------------
    # Weather regime (ours): sbx/controller/hbd_regime.py. Two sets of the notebook's own constants,
    # tuned by CMA-ES (sbx/tune.py), chosen by a 24 h average of the outdoor temperature.
    # ---------------------------------------------------------------------------------------------------------------
    from typing import Any, Mapping  # noqa: E402

    BASE = HeatBalanceDispatchPolicy
    PARAMS = ["BASE_MARGIN", "COMFORT_W_PER_K", "DISTURBANCE_RATE", "ELECTRIC_WEIGHT", "EMPTY_CONFIRM_HOURS", "GAIN_RATE", "GAIN_STEP_W_PER_M2", "HOT_WATER_ACTIVE", "HOT_WATER_BOOST", "HOT_WATER_IDLE", "LEAD_BASE_HOURS", "LEAD_HOURS_PER_K", "LEAD_MAX_HOURS", "LEAD_MIN_HOURS", "MARGIN_SIGMA", "MASS_RATE", "MASS_W_PER_M2K", "MAX_MARGIN", "OCC_RELEASE_COLD", "OCC_RELEASE_WARM", "SETBACK_COLD", "SETBACK_WARM", "ZONE_J_PER_M2K"]
    DEFAULTS = {k: float(getattr(BASE, k)) for k in PARAMS}


    REGIME_KEYS = {"mild", "cold", "threshold_c", "tau_hours", "hysteresis_k"}


    def _checked(params: Mapping[str, float] | None, which: str) -> dict[str, float]:
        p = dict(params or {})
        unknown = set(p) - set(PARAMS)
        if unknown:
            raise ValueError(f"Unknown {which} parameters: {sorted(unknown)}")
        return {**DEFAULTS, **{k: float(v) for k, v in p.items()}}


    class RegimeHBD(BASE):
        """HeatBalanceDispatchPolicy switching between a `mild` and a `cold` constant set by the outdoor temperature."""

        def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any = None,
                     params: Mapping[str, Any] | None = None) -> None:
            cfg = dict(params or {})
            unknown = set(cfg) - REGIME_KEYS
            if unknown:
                raise ValueError(f"Unknown regime keys: {sorted(unknown)} (expected {sorted(REGIME_KEYS)})")
            self.sets = {"mild": _checked(cfg.get("mild"), "mild"), "cold": _checked(cfg.get("cold"), "cold")}
            self.threshold_k = 273.15 + float(cfg.get("threshold_c", -12.0))
            self.hysteresis_k = float(cfg.get("hysteresis_k", 4.0))
            self.alpha = 1.0 / max(1.0, float(cfg.get("tau_hours", 24.0)) * 12.0)
            self.regime = "mild"
            self._set_constants(self.sets["mild"])
            super().__init__(building_meta_data, action_spec)

        def reset(self):
            super().reset()
            self.outside_ema = None
            self.regime_steps = {"mild": 0, "cold": 0}
            self.switches = 0

        def _set_constants(self, values: Mapping[str, float]) -> None:
            for k, v in values.items():
                if v != DEFAULTS[k]:
                    setattr(self, k, v)
                elif k in vars(self):
                    delattr(self, k)  # back to the class (notebook) value

        def _switch(self, regime: str) -> None:
            old_zone_j = self.ZONE_J_PER_M2K
            self._set_constants(self.sets[regime])
            self.regime = regime
            self.switches += 1
            ratio = old_zone_j / self.ZONE_J_PER_M2K
            self.gain0 = self.STEP_SECONDS / (self.ZONE_J_PER_M2K * self.area)
            self.gain = np.clip(self.gain * ratio, 0.35 * self.gain0, 3.0 * self.gain0)
            self.coupling = self.MASS_W_PER_M2K * self.area

        def _decide(self, obs):
            arr = np.asarray(obs, dtype=float).reshape(-1)
            temps = [self._kelvin(arr[c], "outside_air_temperature_sensor", np.nan) for c in self.outside_col if c is not None]
            temps = [t for t in temps if np.isfinite(t)]
            if temps:
                now = float(np.mean(temps))
                first = self.outside_ema is None
                self.outside_ema = now if first else self.outside_ema + self.alpha * (now - self.outside_ema)
                half = 0.5 * self.hysteresis_k
                if first:
                    target = "cold" if self.outside_ema < self.threshold_k else "mild"
                elif self.regime == "mild" and self.outside_ema < self.threshold_k - half:
                    target = "cold"
                elif self.regime == "cold" and self.outside_ema > self.threshold_k + half:
                    target = "mild"
                else:
                    target = self.regime
                if target != self.regime:
                    self._switch(target)
            self.regime_steps[self.regime] += 1
            return super()._decide(obs)

        def experiment_diagnostics(self):
            return {**super().experiment_diagnostics(), "regime_cold_share":
                    self.regime_steps["cold"] / max(1, sum(self.regime_steps.values())), "regime_switches": self.switches}


    REGIME_PARAMS = {
        "cold": {
            "BASE_MARGIN": 0.0,
            "COMFORT_W_PER_K": 34146.45207138393,
            "DISTURBANCE_RATE": 0.8470960704817884,
            "ELECTRIC_WEIGHT": 2.2324403158352517,
            "EMPTY_CONFIRM_HOURS": 0.25,
            "GAIN_RATE": 0.043431718316063114,
            "GAIN_STEP_W_PER_M2": 6.289992966766509,
            "HOT_WATER_ACTIVE": 319.85197276668424,
            "HOT_WATER_BOOST": 350.0,
            "HOT_WATER_IDLE": 313.5136189691242,
            "LEAD_BASE_HOURS": 0.2,
            "LEAD_HOURS_PER_K": 0.11,
            "LEAD_MAX_HOURS": 3.0,
            "LEAD_MIN_HOURS": 0.5,
            "MARGIN_SIGMA": 1.3727398620470603,
            "MASS_RATE": 0.025952373733113678,
            "MASS_W_PER_M2K": 12.469445627915878,
            "MAX_MARGIN": 0.36608535682345944,
            "OCC_RELEASE_COLD": 7.1495120412468705,
            "OCC_RELEASE_WARM": 10.46399271245116,
            "SETBACK_COLD": 13.196069061652349,
            "SETBACK_WARM": 12.41439924287902,
            "ZONE_J_PER_M2K": 3892.270160151098
        },
        "hysteresis_k": 4.0,
        "mild": {
            "BASE_MARGIN": 0.0,
            "COMFORT_W_PER_K": 34146.45207138393,
            "DISTURBANCE_RATE": 0.8470960704817884,
            "ELECTRIC_WEIGHT": 2.2324403158352517,
            "EMPTY_CONFIRM_HOURS": 0.25,
            "GAIN_RATE": 0.043431718316063114,
            "GAIN_STEP_W_PER_M2": 6.289992966766509,
            "HOT_WATER_ACTIVE": 319.85197276668424,
            "HOT_WATER_BOOST": 350.0,
            "HOT_WATER_IDLE": 313.5136189691242,
            "LEAD_BASE_HOURS": 0.13784002531625686,
            "LEAD_HOURS_PER_K": 0.0,
            "LEAD_MAX_HOURS": 4.127870798703885,
            "LEAD_MIN_HOURS": 0.7457654240881219,
            "MARGIN_SIGMA": 1.3727398620470603,
            "MASS_RATE": 0.025952373733113678,
            "MASS_W_PER_M2K": 12.469445627915878,
            "MAX_MARGIN": 0.36608535682345944,
            "OCC_RELEASE_COLD": 7.1495120412468705,
            "OCC_RELEASE_WARM": 10.46399271245116,
            "SETBACK_COLD": 13.196069061652349,
            "SETBACK_WARM": 12.41439924287902,
            "ZONE_J_PER_M2K": 3892.270160151098
        },
        "tau_hours": 24.0,
        "threshold_c": -16.0
    }


    if regime_overrides is not None:
        for regime, values in regime_overrides.items():
            REGIME_PARAMS[regime].update(values)

    # ---- overrides, applied after REGIME_PARAMS exists and before any policy is built ----
    _V = VARIANTS[VARIANT]
    if not _V.get('occ', True):
        BASE.OCC_ENABLED = False
    for _k, _v in _V.get('params', {}).items():
        assert _k in PARAMS, _k
        for _s in ('mild', 'cold'):
            REGIME_PARAMS[_s][_k] = float(_v)
    if _V.get('water350'):
        for _s in ('mild', 'cold'):
            for _k in ('HOT_WATER_ACTIVE', 'HOT_WATER_IDLE', 'HOT_WATER_BOOST'):
                REGIME_PARAMS[_s][_k] = 350.0
    if _V.get('lead_default'):
        for _k in ('LEAD_BASE_HOURS', 'LEAD_HOURS_PER_K', 'LEAD_MAX_HOURS', 'LEAD_MIN_HOURS'):
            REGIME_PARAMS['mild'][_k] = DEFAULTS[_k]

    class TunedPolicy(RegimeHBD):
        def __init__(self, building_meta_data, action_spec=None):
            super().__init__(building_meta_data, action_spec, REGIME_PARAMS)


    # ---------------------------------------------------------------------------------------------------------------
    # Submission safety layer (ours). One invalid action fails the whole submission, so every action goes through
    # Sanitizer, and an exception inside the controller repeats the last valid action instead of propagating.
    # ---------------------------------------------------------------------------------------------------------------
    from dataclasses import dataclass, field  # noqa: E402
    from typing import Any  # noqa: E402

    @dataclass
    class Sanitizer:
        """Makes any policy output a valid action: finite, clipped to the spec, right dtype and shape.

        One invalid action fails the whole Kaggle submission, so this sits in front of every rollout.
        `fixes` counts how often it had to change something (should stay 0 for a correct policy).
        """

        spec: Any
        fixes: dict[str, int] = field(default_factory=lambda: {"nonfinite": 0, "clipped": 0, "shape": 0})

        def __call__(self, action: dict) -> dict:
            out = {}
            for key, dtype in (("continuous_action", np.float32), ("discrete_action", np.int32)):
                box = self.spec[key]
                a = np.asarray(action[key], dtype=np.float64).reshape(-1)
                if a.shape != tuple(box.shape):
                    self.fixes["shape"] += 1
                    a = np.resize(a, box.shape) if a.size else np.zeros(box.shape)
                bad = ~np.isfinite(a)
                if bad.any():
                    self.fixes["nonfinite"] += 1
                    a = np.where(bad, 0.0, a)
                if key == "discrete_action":
                    a = np.rint(a)
                clipped = np.clip(a, box.low, box.high)
                if np.any(clipped != a):
                    self.fixes["clipped"] += 1
                out[key] = clipped.astype(dtype)
            return out

    class SafePolicy(TunedPolicy):
        """TunedPolicy behind the sanitizer, with a last-valid-action fallback."""

        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._sanitize = Sanitizer(action_spec)
            self._last_action = None
            self.controller_errors = 0

        def _neutral_action(self):
            spec = self._sanitize.spec
            return {k: (np.asarray(spec[k].low, np.float64) + np.asarray(spec[k].high, np.float64)) / 2.0
                    for k in ("continuous_action", "discrete_action")}

        def get_action(self, obs):
            try:
                action = super().get_action(obs)
            except Exception:
                self.controller_errors += 1
                action = self._last_action if self._last_action is not None else self._neutral_action()
            action = self._sanitize(action)
            self._last_action = action
            return action
    return SafePolicy

def _hybrid_class(hbd, plant_cls):
    class DemandFlowMix(hbd):
        name = "hbd_demand_flowmix_dispatch"

        def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
            # Local group vectors avoid any dependence on different global zone orders.
            if not hasattr(self, "bridge_calls"):
                self.bridge_calls = 0
            self.bridge_calls += 1
            gain, tie = self.gain[group], self.coupling[group]
            pull = load + tie * mass
            need_low = (low - temp) / gain + tie * low - pull
            need_high = (high - temp) / gain + tie * high - pull
            floating = (temp + gain * pull) / (1.0 + gain * tie)
            if not engaged:
                lo, hi = np.full(len(group), -np.inf), np.full(len(group), np.inf)
            else:
                # Flow-Mix defines net heat at current T; HBD's implicit balance
                # defines it at endpoint T. Iterate C*(T_limit-T_current) to
                # translate W at the endpoints into Flow-Mix's kW intervals.
                conductance = np.zeros(len(group))
                plant = plant_cls([np.arange(len(group))])
                for _ in range(4):
                    lo = (need_low + conductance * (low - temp)) / 1000.0
                    hi = (need_high + conductance * (high - temp)) / 1000.0
                    plan = plant.map_intervals(temp, self.AIR_WK * max_flow,
                                               np.array([outside]), water, lo, hi)
                    revised = plan["capacity"]
                    if np.max(np.abs(revised - conductance)) < 1e-3:
                        break
                    conductance = revised.copy()
            if not engaged:
                plant = plant_cls([np.arange(len(group))])
                plan = plant.map_intervals(temp, self.AIR_WK * max_flow,
                                           np.array([outside]), water, lo, hi)
            c = plan["capacity"]
            discharge = plan["discharge"]
            returned = float(np.dot(c, temp) / c.sum()) if c.sum() > 0 else float(temp.mean())
            supply = min(float(plan["sat"][0]), float(plan["recirc"][0]) *
                         returned + (1 - float(plan["recirc"][0])) * outside)
            coil = np.maximum(c * (discharge - supply), 0)
            after = (temp + gain * (coil + c * supply + pull)) / (1 + gain * (c + tie))
            miss = float((np.maximum(low - after, 0) + np.maximum(after - high, 0)).sum())
            return dict(run=int(plan["running"][0]), pressure=float(plan["pressure"][0]),
                        setpoint=float(plan["sat"][0]), recirc=float(plan["recirc"][0]),
                        damper=plan["damper"], conductance=c, supply=np.full(len(group), supply),
                        coil=coil, miss=miss)

        def get_action(self, obs):
            # Do not allow the notebook's exception guard to hide a broken bridge.
            action = super().get_action(obs)
            if self.stats.get("guarded_steps", 0) or getattr(self, "controller_errors", 0):
                raise RuntimeError("HBD exception fallback activated; comparison invalid")
            return action

    return DemandFlowMix


def _arbitration_class(parent, hbd):

    class Arbitration(parent):
        name = 'flowmix_hbd_cost_arbitration'

        def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
            flow_plan = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
            hbd_plan = hbd._dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged)

            def score(plan):
                c, supply, coil = (plan['conductance'], plan['supply'], plan['coil'])
                gain, tie = (self.gain[group], self.coupling[group])
                after = (temp + gain * (coil + c * supply + load + tie * mass)) / (1 + gain * (c + tie))
                miss = float((np.maximum(low - after, 0) + np.maximum(after - high, 0)).sum())
                air = float(c.sum())
                returned = float(np.dot(c, temp) / air) if air > 0 else float(temp.mean())
                mixed = plan['recirc'] * returned + (1 - plan['recirc']) * outside
                fan = air / self.AIR_WK * max(plan['pressure'], self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY * (2 - plan['recirc'])
                chiller = air * max(mixed - float(supply[0]), 0) / self.COOLING_COP
                return self.ELECTRIC_WEIGHT * (fan + chiller) + float(coil.sum()) + self.COMFORT_W_PER_K * miss
            if score(flow_plan) < score(hbd_plan) - 1e-06:
                self.stats['arbitration_flowmix'] = self.stats.get('arbitration_flowmix', 0) + 1
                return flow_plan
            self.stats['arbitration_hbd_or_tie'] = self.stats.get('arbitration_hbd_or_tie', 0) + 1
            return hbd_plan
    return Arbitration


_HBD = _build_hbd()
DemandImplementation = _hybrid_class(_HBD, _FlowMixPlant)
ArbitrationImplementation = _arbitration_class(DemandImplementation, _HBD)

METHODS = {'thermal_interval_tuned': {'source': 'notebook691c4ac0e5 (1).ipynb', 'source_sha256': 'b59fb6486cbd159fcb2afa37d1219c35780f012b44386f03e0d17d850880c3d7', 'kind': 'submitted', 'export': 'SubmissionPolicy'}, 'dual_hysteresis': {'source': 'notebook60e7bb8a4c.ipynb', 'source_sha256': 'f2f99fec1d8b0ed53d8864612c385ff7f10f4beab0d54fb566004d52c3733abd', 'kind': 'submitted', 'export': 'SubmissionPolicy'}, 'hourly_heatlearn': {'source': 'smart-learning-heatlearn.ipynb', 'source_sha256': '65b62638e1d6fcd74bc9a0e45a32c0910198a14c104420061533c02667281fb8', 'kind': 'submitted', 'export': 'SubmissionPolicy'}, 'joint_economizer': {'source': 'smart-buildings-flow-mix.ipynb', 'source_sha256': 'f9308aea39edfd32b8290501045192028e3bed3321f2975153ab52f13c18702b', 'kind': 'submitted', 'export': 'SubmissionPolicy'}, 'demand': {'source': 'smart-buildings-demand.ipynb', 'source_sha256': '237b3ef2e0ea573693da572069c7631bd0c2dcad600eb0b89223cb865ee40dcb', 'kind': 'submitted', 'export': 'SubmissionPolicy'}}

_IMPLEMENTATIONS = {'thermal_interval_tuned': ThermalIntervalTunedImplementation, 'dual_hysteresis': DualHysteresisImplementation, 'hourly_heatlearn': HourlyHeatlearnImplementation, 'joint_economizer': JointEconomizerImplementation, 'demand': DemandImplementation}

METHODS['arbitration'] = {'source': 'smart-buildings-arbitration.ipynb', 'source_sha256': 'cc0e25be2ac953d8af08cbad937abfb33d614d3a357e83ca1c344c671787f2a1', 'kind': 'submitted_notebook', 'export': 'SubmissionPolicy'}
_IMPLEMENTATIONS['arbitration'] = ArbitrationImplementation

# Retained configuration from the attributed Native-Flow submission. These are
# inherited offline constants, not online estimates or a new parameter search.
NATIVE_FLOW_MILD = dict(
    BASE_MARGIN=0.03352344075714655, COMFORT_W_PER_K=22267.832256011687,
    DISTURBANCE_RATE=0.9, ELECTRIC_WEIGHT=2.166454871978498,
    GAIN_RATE=0.008392531360651647, GAIN_STEP_W_PER_M2=8.315128089838183,
    HOT_WATER_ACTIVE=320.29590406739175, HOT_WATER_IDLE=314.0788008954194,
    LEAD_BASE_HOURS=0.11728666154540417, LEAD_MAX_HOURS=5.155940450426034,
    LEAD_MIN_HOURS=0.8295463262533156, MARGIN_SIGMA=0.0,
    MASS_RATE=0.023169262990708716, MASS_W_PER_M2K=11.067091598692572,
    MAX_MARGIN=0.491238045042086, OCC_RELEASE_COLD=6.635192342922891,
    OCC_RELEASE_WARM=9.460884594589265, SETBACK_COLD=15.119873286803367,
    SETBACK_WARM=11.084937298057588, ZONE_J_PER_M2K=3703.086442223085)
_NATIVE_HBD = _build_hbd(regime_overrides={'mild': NATIVE_FLOW_MILD})
NativeFlowImplementation = _arbitration_class(_hybrid_class(_NATIVE_HBD, _FlowMixPlant), _NATIVE_HBD)
METHODS['native_flow'] = {'source': 'smart-buildings-native-flow-arbitration.ipynb',
                        'kind': 'submitted_notebook', 'export': 'SubmissionPolicy'}
_IMPLEMENTATIONS['native_flow'] = NativeFlowImplementation

class TransferPolicy:
    """Select one of the seven report milestones. Default remains Flow-Mix."""
    METHOD = DEFAULT_METHOD
    name = 'transfer'
    def __init__(self, building_meta_data, action_spec=None, *, method=None, water350=False):
        self.method = self.METHOD if method is None else method
        if self.method not in _IMPLEMENTATIONS:
            raise ValueError(f'Unknown method {self.method!r}; choose {tuple(METHODS)}')
        if water350 and self.method != 'demand':
            raise ValueError('water350 is only the Demand water-control ablation')
        cls = _hybrid_class(_build_hbd(True), _FlowMixPlant) if water350 else _IMPLEMENTATIONS[self.method]
        self._controller = cls(building_meta_data, action_spec)
    def get_action(self, obs):
        return self._controller.get_action(obs)

def method_info(method):
    return dict(METHODS[method])

def _controller_class(method):
    return _IMPLEMENTATIONS[method]


class ThermalIntervalTunedPolicy(TransferPolicy):
    METHOD = 'thermal_interval_tuned'
    name = 'thermal_interval_tuned'

class DualHysteresisPolicy(TransferPolicy):
    METHOD = 'dual_hysteresis'
    name = 'dual_hysteresis'

class HourlyHeatlearnPolicy(TransferPolicy):
    METHOD = 'hourly_heatlearn'
    name = 'hourly_heatlearn'

class JointEconomizerPolicy(TransferPolicy):
    METHOD = 'joint_economizer'
    name = 'joint_economizer'

class DemandPolicy(TransferPolicy):
    METHOD = 'demand'
    name = 'demand'

METHOD_POLICIES = {'thermal_interval_tuned': ThermalIntervalTunedPolicy, 'dual_hysteresis': DualHysteresisPolicy, 'hourly_heatlearn': HourlyHeatlearnPolicy, 'joint_economizer': JointEconomizerPolicy, 'demand': DemandPolicy}


class ArbitrationPolicy(TransferPolicy):
    METHOD = "arbitration"
    name = "arbitration"

METHOD_POLICIES["arbitration"] = ArbitrationPolicy

class NativeFlowPolicy(TransferPolicy):
    METHOD = 'native_flow'
    name = 'native_flow'

METHOD_POLICIES['native_flow'] = NativeFlowPolicy

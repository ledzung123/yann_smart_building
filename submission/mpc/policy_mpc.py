from collections.abc import Mapping
from typing import Any
import numpy as np

class TransferPolicy:
    """Beginner-friendly per-zone proportional HVAC controller.

    A 2 K excursion requests full airflow/reheat; fan pressure follows the
    largest zone request. These are initial tuning choices, not fitted values.
    """
    name = 'transfer'
    FULL_DEMAND_K = 2.0
    COOLING_SUPPLY_K = 290.0

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        """Set up whatever your policy needs, once per building.

        Args:
            building_meta_data: Action indices, observation field names,
                zone-to-AHU assignment, floor plan, comfort schedule and
                normalisation constants for this building. Build any index
                tables here, not in ``get_action`` -- this runs once, that runs
                8640 times.
            action_spec: The hybrid action spec for this building.
        """
        self.metadata = building_meta_data
        self.action_spec = action_spec
        self.n_discrete = int(building_meta_data['n_discrete_action'])
        self.n_continuous = int(building_meta_data['n_continuous_action'])
        self.num_ahus = len(building_meta_data['temp_indices'])
        self.fields = {name: i for i, name in enumerate(building_meta_data['observation_field_names'])}
        self.obs_normalizers = building_meta_data['observation_normalization_metadata']
        self.action_normalizers = building_meta_data['action_normalization_metadata']
        self.controllers = []
        ahu_ids = sorted(building_meta_data['ahu_zone_assignments'], key=lambda name: int(name.rsplit('_', 1)[-1]))
        if len(ahu_ids) != self.num_ahus:
            raise ValueError('AHU assignments and action indices disagree')
        for i, ahu_id in enumerate(ahu_ids):
            zones = []
            for room in building_meta_data['ahu_zone_assignments'][ahu_id]:
                vav_id = room.replace('room_', 'VAV_')
                sensors = {}
                for measurement in ('zone_air_temperature_sensor', 'zone_air_heating_temperature_setpoint_sensor', 'zone_air_cooling_temperature_setpoint_sensor'):
                    sensors[measurement] = self.fields[f'{vav_id}_{measurement}']
                zones.append((sensors, building_meta_data['zone_action_indices'][vav_id]))
            self.controllers.append((i, ahu_id, zones))

    def _read(self, obs, sensors, measurement):
        """Undo only this measurement's normalization (unlisted fields are raw)."""
        value = float(obs[sensors[measurement]])
        norm = self.obs_normalizers.get(measurement)
        if norm is not None:
            value = value * norm['sample_std'] + norm['sample_mean']
        if not np.isfinite(value):
            raise ValueError(f'Non-finite observation: {measurement}')
        return value

    def _normalize(self, setpoint, native_value):
        """Map physical units to the action interval using supplied metadata."""
        norm = self.action_normalizers[setpoint]
        fraction = np.clip((native_value - norm['min_native_value']) / (norm['max_native_value'] - norm['min_native_value']), 0.0, 1.0)
        return float(norm['min_normalized_value'] + fraction * (norm['max_normalized_value'] - norm['min_normalized_value']))

    def _supply_air_target(self, cooling_need: float) -> float:
        """V2: let dampers/pressure regulate demand while cooling air stays fixed.

        This is a setpoint, not a guarantee of actual supply temperature: the
        AHU can only cool, and mixed air may already be colder than the target.
        """
        return self.COOLING_SUPPLY_K if cooling_need > 0.0 else 305.0

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Return one action for the current observation.

        Args:
            obs: Flat observation vector for this building.

        Returns:
            ``{"continuous_action": float32 (3K+2+2V,),
               "discrete_action": int32 (K+1,)}``
        """
        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        largest_heating_need = 0.0
        for i, ahu_id, zones in self.controllers:
            heating_need = cooling_need = 0.0
            for sensors, actions in zones:
                temperature = self._read(obs, sensors, 'zone_air_temperature_sensor')
                low = self._read(obs, sensors, 'zone_air_heating_temperature_setpoint_sensor')
                high = self._read(obs, sensors, 'zone_air_cooling_temperature_setpoint_sensor')
                if high <= low:
                    raise ValueError('Zone comfort band must have low < high')
                heat = max(low - temperature, 0.0)
                cool = max(temperature - high, 0.0)
                heating_need = max(heating_need, heat)
                cooling_need = max(cooling_need, cool)
                damper = min(max(heat, cool) / self.FULL_DEMAND_K, 1.0)
                reheat = min(heat / self.FULL_DEMAND_K, 1.0)
                continuous[actions['supply_air_damper_percentage_command']] = self._normalize('supply_air_damper_percentage_command', damper)
                continuous[actions['reheat_valve_percentage_command']] = self._normalize('reheat_valve_percentage_command', reheat)
            demand = max(heating_need, cooling_need)
            effort = min(demand / self.FULL_DEMAND_K, 1.0)
            discrete[i] = int(demand > 0.0)
            supply_kelvin = self._supply_air_target(cooling_need)
            continuous[self.metadata['temp_indices'][i]] = self._normalize(f'{ahu_id}_supply_air_temperature_setpoint', supply_kelvin)
            continuous[self.metadata['pressure_indices'][i]] = self._normalize(f'{ahu_id}_supply_air_static_pressure_setpoint', 2000.0 * effort)
            continuous[self.metadata['recirculation_indices'][i]] = self._normalize(f'{ahu_id}_recirculation_percentage_command', 0.7)
            largest_heating_need = max(largest_heating_need, heating_need)
        water_effort = min(largest_heating_need / self.FULL_DEMAND_K, 1.0)
        continuous[self.metadata['water_indices'][0]] = self._normalize('supply_water_temperature_setpoint', 310.0 + 40.0 * water_effort)
        continuous[self.metadata['pressure_indices'][-1]] = self._normalize('differential_pressure_setpoint', 20.0 if largest_heating_need > 0 else 0.0)
        discrete[-1] = int(largest_heating_need > 0.0)
        return {'continuous_action': continuous, 'discrete_action': discrete}
class TransferPolicyV3(TransferPolicy):
    """Halve the physical damper request only in zones below their heat limit.

    The simulator still applies its ventilation floor. All other commands match
    V2 for the same observation; feedback can change them later in a rollout.
    """
    name = 'transfer_v3'
    HEATING_AIRFLOW_SCALE = 0.5

    def get_action(self, obs):
        action = super().get_action(obs)
        for _, _, zones in self.controllers:
            for sensors, actions in zones:
                temperature = self._read(obs, sensors, 'zone_air_temperature_sensor')
                low = self._read(obs, sensors, 'zone_air_heating_temperature_setpoint_sensor')
                heat = max(low - temperature, 0.0)
                if heat > 0.0:
                    damper = self.HEATING_AIRFLOW_SCALE * min(heat / self.FULL_DEMAND_K, 1.0)
                    action['continuous_action'][actions['supply_air_damper_percentage_command']] = self._normalize('supply_air_damper_percentage_command', damper)
        return action
class TransferPolicyV4PressureOnly(TransferPolicyV3):
    """Ablation: V3 run decisions and V4 damper-based air pressure, no dwell."""
    name = 'transfer_v4_pressure'

    def get_action(self, obs):
        action = super().get_action(obs)
        norm = self.action_normalizers['supply_air_damper_percentage_command']
        for i, ahu_id, zones in self.controllers:
            max_damper = 0.0
            for _, indices in zones:
                value = float(action['continuous_action'][indices['supply_air_damper_percentage_command']])
                fraction = (value - norm['min_normalized_value']) / (norm['max_normalized_value'] - norm['min_normalized_value'])
                physical = norm['min_native_value'] + fraction * (norm['max_native_value'] - norm['min_native_value'])
                max_damper = max(max_damper, physical)
            pressure = max(200.0, 2000.0 * max_damper) if action['discrete_action'][i] else 0.0
            action['continuous_action'][self.metadata['pressure_indices'][i]] = self._normalize(f'{ahu_id}_supply_air_static_pressure_setpoint', pressure)
        return action
class TransferPolicyV5Tuned(TransferPolicyV4PressureOnly):
    """Unchanged V4 rules with three explicit, instance-local physical parameters."""
    name = 'transfer_v5_tuned'
    PARAMETER_LIMITS = {'HEATING_AIRFLOW_SCALE': (0.1, 1.0), 'FULL_DEMAND_K': (0.1, 10.0), 'COOLING_SUPPLY_K': (285.0, 295.0)}

    def __init__(self, building_meta_data, action_spec, parameters=None):
        parameters = {} if parameters is None else dict(parameters)
        unknown = set(parameters) - self.PARAMETER_LIMITS.keys()
        if unknown:
            raise ValueError(f'Unknown control parameters: {sorted(unknown)}')
        for name, value in parameters.items():
            low, high = self.PARAMETER_LIMITS[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or (not np.isfinite(value)) or (not low <= value <= high):
                raise ValueError(f'{name} must be finite and inside [{low}, {high}]')
            setattr(self, name, float(value))
        super().__init__(building_meta_data, action_spec)
class AdaptiveThermalModel:
    FEATURES = ('bias', 'outdoor_gap', 'slow_gap', 'building_gap', 'air_kw', 'reheat_proxy_kw', 'previous_delta')

    def __init__(self, metadata):
        self.meta = metadata
        self.names = metadata['observation_field_names']
        self.indices = {name: i for i, name in enumerate(self.names)}
        self.ahus = sorted(metadata['ahu_zone_assignments'], key=lambda s: int(s.rsplit('_', 1)[1]))
        self.zones = [room for ahu in self.ahus for room in metadata['ahu_zone_assignments'][ahu]]
        if len(set(self.zones)) != len(self.zones):
            raise ValueError('Prototype requires one AHU per zone')
        self.vavs = [room.replace('room_', 'VAV_') for room in self.zones]
        self.group = np.array([i for i, ahu in enumerate(self.ahus) for _ in metadata['ahu_zone_assignments'][ahu]])
        self.n = len(self.zones)
        self.theta = np.zeros((self.n, len(self.FEATURES)))
        self.theta[:, 4:6] = 0.1
        self.cov = np.tile(np.eye(len(self.FEATURES)) * 10, (self.n, 1, 1))
        self.count = 0
        self.previous = self.slow = self.last_record = self.pending = None
        self.observed = False

    def _read(self, obs, device, measurement):
        name = f'{device}_{measurement}' if device else next((name for name in self.names if name.endswith('_' + measurement)))
        normalization_key = measurement
        if name not in self.indices:
            matches = [field for field in self.names if field.endswith('_' + name)]
            if len(matches) != 1:
                raise ValueError(f'Missing or ambiguous public observation: {name}')
            normalization_key = name
            name = matches[0]
        value = float(obs[self.indices[name]])
        normalizer = self.meta['observation_normalization_metadata'].get(normalization_key)
        if normalizer:
            value = value * normalizer['sample_std'] + normalizer['sample_mean']
        if not np.isfinite(value):
            raise ValueError(f'Non-finite observation: {name}')
        return value

    def _native(self, action, index, field):
        norm = self.meta['action_normalization_metadata'][field]
        v = float(action['continuous_action'][index])
        fraction = np.clip((v - norm['min_normalized_value']) / (norm['max_normalized_value'] - norm['min_normalized_value']), 0, 1)
        return norm['min_native_value'] + fraction * (norm['max_native_value'] - norm['min_native_value'])

    def _features(self, temp, record):
        flow = record['flow']
        supply = np.empty(self.n)
        for i in range(len(self.ahus)):
            members = self.group == i
            weights = flow[members]
            returned = np.average(temp[members], weights=weights) if weights.sum() > 0 else temp[members].mean()
            mixed = record['recirc'][i] * returned + (1 - record['recirc'][i]) * record['outside'][i]
            supply[members] = min(mixed, record['sat'][i])
        air = 1.2 * 1.006 * flow * (supply - temp)
        effectiveness = np.minimum(1, record['valve'] * np.sqrt(record['pump'] / 20) / np.maximum(flow, 0.05))
        lift = np.maximum(0, np.minimum(record['water'], 308.15) - supply)
        reheat = 1.2 * 1.006 * flow * effectiveness * lift
        x = np.column_stack([np.ones(self.n), (record['outside'][self.group] - temp) / 10, self.slow - temp, temp.mean() - temp, air, reheat, self.delta])
        return (x, {'flow_m3_s': flow.copy(), 'supply_k': supply, 'air_kw': air, 'reheat_proxy_kw': reheat})

    def _predict(self, temp, x):
        return temp + np.clip(np.einsum('ij,ij->i', self.theta, x), -8, 8)

    def observe(self, obs):
        if self.observed:
            raise RuntimeError('Commit one sent action before the next observation')
        obs = np.asarray(obs)
        if obs.shape != (len(self.names),):
            raise ValueError('Observation width mismatch')
        sensed = np.array([self._read(obs, v, 'zone_air_temperature_sensor') for v in self.vavs])
        if self.slow is None:
            self.slow = sensed.copy()
        self.delta = np.zeros(self.n) if self.previous is None else sensed - self.previous
        if self.pending is not None:
            x, base = self.pending
            error = sensed - base - np.einsum('ij,ij->i', self.theta, x)
            px = np.einsum('nij,nj->ni', self.cov, x)
            gain = px / (0.995 + np.einsum('ij,ij->i', x, px))[:, None]
            self.theta += gain * np.clip(error, -8, 8)[:, None]
            self.cov = (self.cov - np.einsum('ni,nj->nij', gain, px)) / 0.995
            self.cov = (self.cov + self.cov.transpose(0, 2, 1)) / 2
        self.obs = obs.copy()
        self.sensed = sensed
        if self.last_record is None:
            self.current = sensed.copy()
            self.pending = None
        else:
            x, _ = self._features(sensed, self.last_record)
            self.current = self._predict(sensed, x)
            self.pending = (x.copy(), sensed.copy())
        self.previous = sensed.copy()
        self.slow += (sensed - self.slow) / 36
        self.observed = True
        return self.current.copy()

    def _record(self, action):
        flow = np.empty(self.n)
        valve = np.empty(self.n)
        outside, sat, recirc = ([], [], [])
        for i, ahu in enumerate(self.ahus):
            outside.append(self._read(self.obs, ahu, 'outside_air_temperature_sensor'))
            sat.append(self._native(action, self.meta['temp_indices'][i], f'{ahu}_supply_air_temperature_setpoint'))
            recirc.append(np.clip(self._native(action, self.meta['recirculation_indices'][i], f'{ahu}_recirculation_percentage_command'), 0, 0.7))
            pressure = max(200, self._native(action, self.meta['pressure_indices'][i], f'{ahu}_supply_air_static_pressure_setpoint'))
            running = bool(action['discrete_action'][i])
            for j in np.flatnonzero(self.group == i):
                indices = self.meta['zone_action_indices'][self.vavs[j]]
                damper = self._native(action, indices['supply_air_damper_percentage_command'], 'supply_air_damper_percentage_command')
                design_flow = self._read(self.obs, self.vavs[j], 'supply_air_flowrate_setpoint')
                flow[j] = max(1e-05, max(0.1, damper) * design_flow * np.sqrt(pressure / 2000)) if running else 1e-05
                valve[j] = self._native(action, indices['reheat_valve_percentage_command'], 'reheat_valve_percentage_command') if running else 0
        pump = max(0, self._native(action, self.meta['pressure_indices'][-1], 'differential_pressure_setpoint')) if action['discrete_action'][-1] else 0
        return {'flow': flow, 'valve': valve, 'outside': np.array(outside), 'sat': np.array(sat), 'recirc': np.array(recirc), 'pump': pump, 'water': self._read(self.obs, None, 'supply_water_temperature_sensor')}

    def preview(self, action):
        if not self.observed:
            raise RuntimeError('Observe before preview')
        record = self._record(action)
        x, diagnostics = self._features(self.current, record)
        return (self._predict(self.current, x), diagnostics)

    def commit(self, action):
        if not self.observed:
            raise RuntimeError('Observe before commit')
        self.last_record = self._record(action)
        self.count += 1
        self.observed = False
V5_PARAMETERS = {'HEATING_AIRFLOW_SCALE': 0.4, 'FULL_DEMAND_K': 2.75, 'COOLING_SUPPLY_K': 289.0}

class GuardedThermalModel(AdaptiveThermalModel):

    def __init__(self, metadata):
        super().__init__(metadata)
        self.residual = np.ones(self.n)
        self.excitation = np.zeros((self.n, 2))
        self.input_mean = np.zeros((self.n, 2))
        self.updates = 0

    def _project(self):
        self.theta[:, 4] = np.clip(self.theta[:, 4], 0.002, 1.5)
        self.theta[:, 5] = np.clip(self.theta[:, 5], 0, 1.5)

    def _predict(self, temp, x):
        self._project()
        return super()._predict(temp, x)

    def observe(self, obs):
        if self.pending is not None:
            x, base = self.pending
            sensed = np.array([self._read(obs, v, 'zone_air_temperature_sensor') for v in self.vavs])
            error = sensed - base - np.einsum('ij,ij->i', self.theta, x)
            self.residual = 0.95 * self.residual + 0.05 * np.minimum(np.abs(error), 8)
            difference = x[:, 4:6] - self.input_mean
            self.input_mean += 0.05 * difference
            self.excitation = 0.95 * (self.excitation + 0.05 * difference ** 2)
            self.updates += 1
        value = super().observe(obs)
        self._project()
        return value

    def reliable(self, members, heating):
        air = self.excitation[members, 0] > 0.0025
        heat = self.excitation[members, 1] > 0.0025
        return self.updates >= 48 and bool(np.all(self.residual[members] < 0.75)) and bool(np.all(air)) and (not heating or bool(np.all(heat)))

class AdaptiveMPCPolicy:
    name = 'adaptive_mpc_step2b'
    DAMPERS = np.array([0.1, 0.25, 0.5, 0.75, 1.0])
    VALVES = np.array([0.0, 0.1, 0.3, 1.0])
    SATS = (285.0, 290.0, 305.0)
    PRESSURES = (600.0, 1500.0)
    ENERGY_WEIGHT = 0.002

    def __init__(self, metadata, action_spec):
        self.base = TransferPolicyV5Tuned(metadata, action_spec, V5_PARAMETERS)
        self.model = GuardedThermalModel(metadata)
        self.meta = metadata
        self.stats = {'decisions': 0, 'optimized_ahu_decisions': 0, 'fallback_ahu_decisions': 0, 'selected_off': 0}
        self.last_diagnostics = {}

    def _set(self, action, index, field, value):
        action['continuous_action'][index] = self.base._normalize(field, value)

    @staticmethod
    def _loss(temperature, low, high, energy):
        violation = np.maximum(low - temperature, 0) + np.maximum(temperature - high, 0)
        return violation ** 2 + AdaptiveMPCPolicy.ENERGY_WEIGHT * energy

    def _optimize_group(self, i, low, high, obs):
        m = self.model
        members = np.flatnonzero(m.group == i)
        temp = m.current[members]
        design = np.array([m._read(obs, m.vavs[j], 'supply_air_flowrate_setpoint') for j in members])
        outside = m._read(obs, m.ahus[i], 'outside_air_temperature_sensor')
        water = m._read(obs, None, 'supply_water_temperature_sensor')
        theta = m.theta[members]
        drift = theta[:, 0] + theta[:, 1] * (outside - temp) / 10 + theta[:, 2] * (m.slow[members] - temp) + theta[:, 3] * (m.current.mean() - temp) + theta[:, 6] * m.delta[members]
        off_prediction = temp + np.clip(drift, -8, 8)
        best = (float(self._loss(off_prediction, low, high, 0).sum()), False, 305.0, 0.0, np.zeros(len(members)), np.zeros(len(members)))
        damper, valve = np.meshgrid(self.DAMPERS, self.VALVES, indexing='ij')
        d, v = (damper.ravel(), valve.ravel())
        for sat in self.SATS:
            for pressure in self.PRESSURES:
                flow = design[:, None] * d * np.sqrt(pressure / 2000)
                returned = temp.mean()
                chosen = None
                for _ in range(2):
                    mixed = 0.7 * returned + 0.3 * outside
                    supply = min(mixed, sat)
                    air = 1.2 * 1.006 * flow * (supply - temp[:, None])
                    effect = np.minimum(1, v / np.maximum(flow, 0.05))
                    heat = 1.2 * 1.006 * flow * effect * max(0, min(water, 308.15) - supply)
                    prediction = temp[:, None] + np.clip(drift[:, None] + theta[:, 4, None] * air + theta[:, 5, None] * heat, -8, 8)
                    energy = flow * pressure / 650 + heat / 0.85 + 1.2 * 1.006 * flow * max(0, mixed - sat) / 3.5
                    cost = self._loss(prediction, low[:, None], high[:, None], energy)
                    chosen = np.argmin(cost, axis=1)
                    selected_flow = flow[np.arange(len(members)), chosen]
                    returned = np.average(temp, weights=selected_flow)
                score = float(cost[np.arange(len(members)), chosen].sum())
                if score < best[0]:
                    best = (score, True, sat, pressure, d[chosen], v[chosen])
        return (members, best)

    def get_action(self, obs):
        m = self.model
        m.observe(obs)
        action = self.base.get_action(obs)
        self.stats['decisions'] += 1
        optimized = False
        for i, ahu in enumerate(m.ahus):
            members = np.flatnonzero(m.group == i)
            low = np.array([m._read(obs, m.vavs[j], 'zone_air_heating_temperature_setpoint_sensor') for j in members])
            high = np.array([m._read(obs, m.vavs[j], 'zone_air_cooling_temperature_setpoint_sensor') for j in members])
            low, high = (low + 0.15, high - 0.15)
            heating = bool(np.any(m.current[members] < low))
            if not m.reliable(members, heating):
                self.stats['fallback_ahu_decisions'] += 1
                continue
            members, (_, running, sat, pressure, dampers, valves) = self._optimize_group(i, low, high, obs)
            self.stats['optimized_ahu_decisions'] += 1
            optimized = True
            self.stats['selected_off'] += int(not running)
            action['discrete_action'][i] = int(running)
            self._set(action, self.meta['temp_indices'][i], f'{ahu}_supply_air_temperature_setpoint', sat)
            self._set(action, self.meta['pressure_indices'][i], f'{ahu}_supply_air_static_pressure_setpoint', pressure)
            self._set(action, self.meta['recirculation_indices'][i], f'{ahu}_recirculation_percentage_command', 0.7)
            for j, damper, valve in zip(members, dampers, valves):
                indices = self.meta['zone_action_indices'][m.vavs[j]]
                self._set(action, indices['supply_air_damper_percentage_command'], 'supply_air_damper_percentage_command', damper)
                self._set(action, indices['reheat_valve_percentage_command'], 'reheat_valve_percentage_command', valve)
        has_heat = any((action['discrete_action'][m.group[j]] and m._native(action, self.meta['zone_action_indices'][v]['reheat_valve_percentage_command'], 'reheat_valve_percentage_command') > 0 for j, v in enumerate(m.vavs)))
        if optimized:
            action['discrete_action'][-1] = int(has_heat)
            self._set(action, self.meta['pressure_indices'][-1], 'differential_pressure_setpoint', 20 if has_heat else 0)
        if optimized and has_heat:
            target = m._native(action, self.meta['water_indices'][0], 'supply_water_temperature_setpoint')
            self._set(action, self.meta['water_indices'][0], 'supply_water_temperature_setpoint', max(330, target))
        prediction, detail = m.preview(action)
        self.last_diagnostics = {'max_residual_k': float(m.residual.max()), 'max_predicted_temperature_k': float(prediction.max()), 'max_estimated_flow_m3_s': float(detail['flow_m3_s'].max())}
        m.commit(action)
        return action

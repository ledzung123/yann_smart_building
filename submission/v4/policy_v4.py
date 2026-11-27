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

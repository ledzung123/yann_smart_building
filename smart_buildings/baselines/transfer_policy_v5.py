"""V5 candidate: schedule-aware targets and coordinated cold-zone recovery."""

import numpy as np

from smart_buildings.baselines.transfer_policy_v4 import TransferPolicyV4, TransferPolicyV4PressureOnly


class TransferPolicyV5Tuned(TransferPolicyV4PressureOnly):
    """Unchanged V4 rules with three explicit, instance-local physical parameters."""

    name = "transfer_v5_tuned"
    PARAMETER_LIMITS = {
        "HEATING_AIRFLOW_SCALE": (0.1, 1.0),
        "FULL_DEMAND_K": (0.1, 10.0),
        "COOLING_SUPPLY_K": (285.0, 295.0),
    }

    def __init__(self, building_meta_data, action_spec, parameters=None):
        parameters = {} if parameters is None else dict(parameters)
        unknown = set(parameters) - self.PARAMETER_LIMITS.keys()
        if unknown:
            raise ValueError(f"Unknown control parameters: {sorted(unknown)}")
        for name, value in parameters.items():
            low, high = self.PARAMETER_LIMITS[name]
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                    not np.isfinite(value) or not low <= value <= high):
                raise ValueError(f"{name} must be finite and inside [{low}, {high}]")
            setattr(self, name, float(value))
        super().__init__(building_meta_data, action_spec)


class TransferPolicyV5(TransferPolicyV4PressureOnly):
    """Stateless grouped experiment; no inferred occupancy or scenario IDs."""

    name = "transfer_v5"
    COMFORT_MARGIN_K = 0.5
    ECO_EXTENSION_K = 0.5
    SEVERE_COLD_K = 3.0
    RECOVERY_AIRFLOW_SCALE = 0.25
    ENABLE_PREHEAT = True

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self._schedule_ready = all(name in self.fields for name in
                                   ("comfort_mode_now", "comfort_mode_soon"))
        for name in ("comfort_temp_window", "eco_temp_window"):
            window = building_meta_data.get(name)
            valid = (isinstance(window, (list, tuple, np.ndarray)) and len(window) == 2
                     and np.isfinite(window).all() and window[0] < window[1])
            self._schedule_ready = self._schedule_ready and valid

    def _write_measurement(self, obs, sensors, measurement, value):
        norm = self.obs_normalizers.get(measurement)
        if norm is not None:
            value = (value - norm["sample_mean"]) / norm["sample_std"]
        obs[sensors[measurement]] = value

    def get_action(self, obs):
        if not self._schedule_ready:
            return super().get_action(obs)
        flags = [float(obs[self.fields[name]]) for name in ("comfort_mode_now", "comfort_mode_soon")]
        if any(not np.isfinite(v) or v not in (0.0, 1.0) for v in flags):
            return super().get_action(obs)
        now, soon = map(bool, flags)
        adjusted = np.array(obs, copy=True)
        recovery = []
        for _, _, zones in self.controllers:
            for sensors, actions in zones:
                temperature = self._read(obs, sensors, "zone_air_temperature_sensor")
                low = self._read(obs, sensors, "zone_air_heating_temperature_setpoint_sensor")
                high = self._read(obs, sensors, "zone_air_cooling_temperature_setpoint_sensor")
                if high <= low:
                    raise ValueError("Zone comfort band must have low < high")
                severe = low - temperature >= self.SEVERE_COLD_K
                if now:
                    margin = min(self.COMFORT_MARGIN_K, (high - low) / 4.0)
                    low, high = low + margin, high - margin
                elif soon and self.ENABLE_PREHEAT:
                    low, high = self.metadata["comfort_temp_window"]
                elif not soon:
                    low, high = low - self.ECO_EXTENSION_K, high + self.ECO_EXTENSION_K
                self._write_measurement(adjusted, sensors, "zone_air_heating_temperature_setpoint_sensor", low)
                self._write_measurement(adjusted, sensors, "zone_air_cooling_temperature_setpoint_sensor", high)
                if severe and temperature < low:
                    recovery.append((actions, low - temperature))
        action = super().get_action(adjusted)
        if not recovery:
            return action
        # Reheat/water already follow the new thermal targets. Reduce cold air
        # in severely cold zones, then coordinate pressure with final dampers.
        for actions, heat in recovery:
            damper = self.RECOVERY_AIRFLOW_SCALE * min(heat / self.FULL_DEMAND_K, 1.0)
            action["continuous_action"][actions["supply_air_damper_percentage_command"]] = self._normalize(
                "supply_air_damper_percentage_command", damper)
        norm = self.action_normalizers["supply_air_damper_percentage_command"]
        for i, ahu_id, zones in self.controllers:
            max_damper = 0.0
            for _, actions in zones:
                value = float(action["continuous_action"][actions["supply_air_damper_percentage_command"]])
                fraction = ((value - norm["min_normalized_value"]) /
                            (norm["max_normalized_value"] - norm["min_normalized_value"]))
                physical = norm["min_native_value"] + fraction * (norm["max_native_value"] - norm["min_native_value"])
                max_damper = max(max_damper, physical)
            pressure = max(TransferPolicyV4.MIN_AIR_PRESSURE_PA,
                           TransferPolicyV4.MAX_AIR_PRESSURE_PA * max_damper) if action["discrete_action"][i] else 0.0
            action["continuous_action"][self.metadata["pressure_indices"][i]] = self._normalize(
                f"{ahu_id}_supply_air_static_pressure_setpoint", pressure)
        return action


class TransferPolicyV5NoMargin(TransferPolicyV5):
    """Ablation: retain preheat, eco and cold recovery; no occupied margin."""

    name = "transfer_v5_no_margin"
    COMFORT_MARGIN_K = 0.0


class TransferPolicyV5EcoRecovery(TransferPolicyV5NoMargin):
    """Ablation: eco extension and cold recovery, no preheat or margin."""

    name = "transfer_v5_eco_recovery"
    ENABLE_PREHEAT = False


class TransferPolicyV5RecoveryOnly(TransferPolicyV5EcoRecovery):
    """Ablation: change only severe-cold airflow relative to V4."""

    name = "transfer_v5_recovery"
    ECO_EXTENSION_K = 0.0


class TransferPolicyV5CoolingFlow(TransferPolicyV4PressureOnly):
    """Coordinate colder supply and lower flow on cooling-only AHUs.

    For the pressure/damper approximation Q ~ damper * sqrt(pressure),
    scaling both requests by r**(2/3) scales airflow by r. Native ventilation
    floors and AHU flow caps make this an approximation, checked in rollouts.
    """

    name = "transfer_v5_cooling_flow"
    COLD_SUPPLY_K = 285.0

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self._outside_sensors = {}
        measurement = "outside_air_temperature_sensor"
        for _, ahu_id, _ in self.controllers:
            matches = [(name, idx) for name, idx in self.fields.items() if name.endswith(f"{ahu_id}_{measurement}")]
            if len(matches) == 1:
                name, idx = matches[0]
                # AHU-system observations have measurement IDs such as
                # ahu_1_outside_air_temperature_sensor, not the generic suffix.
                # The normalizer matches exact measurement IDs in this kit.
                field_id = f"{ahu_id}_{measurement}" if name.startswith("ahs_") else measurement
                self._outside_sensors[ahu_id] = (field_id, {field_id: idx})

    def get_action(self, obs):
        action = super().get_action(obs)
        for i, ahu_id, zones in self.controllers:
            if ahu_id not in self._outside_sensors or not action["discrete_action"][i]:
                continue
            field_id, sensors = self._outside_sensors[ahu_id]
            outside = self._read(obs, sensors, field_id)
            states = [(self._read(obs, sensors, "zone_air_temperature_sensor"),
                       self._read(obs, sensors, "zone_air_heating_temperature_setpoint_sensor"),
                       self._read(obs, sensors, "zone_air_cooling_temperature_setpoint_sensor"), actions)
                      for sensors, actions in zones]
            # Require warm ambient and no zone needing heat. Otherwise retain V4.
            if (outside < self.COOLING_SUPPLY_K or any(t < low for t, low, _, _ in states)
                    or min(t for t, _, _, _ in states) <= self.COOLING_SUPPLY_K + 1.0
                    or not any(t > high for t, _, high, _ in states)):
                continue
            norm = self.action_normalizers[f"{ahu_id}_supply_air_temperature_setpoint"]
            target = max(norm["min_native_value"], self.COLD_SUPPLY_K)
            if target >= self.COOLING_SUPPLY_K:
                continue
            max_damper = 0.0
            for t, _, high, indices in states:
                cool = max(t - high, 0.0)
                ratio = (t - self.COOLING_SUPPLY_K) / (t - target)
                damper = min(cool / self.FULL_DEMAND_K, 1.0) * ratio ** (2.0 / 3.0)
                max_damper = max(max_damper, damper)
                action["continuous_action"][indices["supply_air_damper_percentage_command"]] = self._normalize(
                    "supply_air_damper_percentage_command", damper)
            action["continuous_action"][self.metadata["temp_indices"][i]] = self._normalize(
                f"{ahu_id}_supply_air_temperature_setpoint", target)
            pressure = max(TransferPolicyV4.MIN_AIR_PRESSURE_PA, TransferPolicyV4.MAX_AIR_PRESSURE_PA * max_damper)
            action["continuous_action"][self.metadata["pressure_indices"][i]] = self._normalize(
                f"{ahu_id}_supply_air_static_pressure_setpoint", pressure)
        return action


class TransferPolicyV5CoolingFlowMild(TransferPolicyV5CoolingFlow):
    """Same coordination with a smaller supply-temperature change."""

    name = "transfer_v5_cooling_flow_mild"
    COLD_SUPPLY_K = 288.0


class TransferPolicyV5HeatPriority(TransferPolicyV4PressureOnly):
    """Redistribute finite shared hot-water flow when cold errors exceed 5 K.

    Keep V4 airflow/plant settings; rank reheat requests by physical deficit
    instead of saturating every valve at 2 K. No changes when deficits are mild.
    """

    name = "transfer_v5_heat_priority"
    PRIORITY_TRIGGER_K = 5.0

    def get_action(self, obs):
        action = super().get_action(obs)
        requests = []
        for _, _, zones in self.controllers:
            for sensors, indices in zones:
                heat = max(self._read(obs, sensors, "zone_air_heating_temperature_setpoint_sensor")
                           - self._read(obs, sensors, "zone_air_temperature_sensor"), 0.0)
                requests.append((indices, heat))
        largest = max((heat for _, heat in requests), default=0.0)
        if largest <= self.PRIORITY_TRIGGER_K:
            return action
        for indices, heat in requests:
            action["continuous_action"][indices["reheat_valve_percentage_command"]] = self._normalize(
                "reheat_valve_percentage_command", heat / largest)
        return action

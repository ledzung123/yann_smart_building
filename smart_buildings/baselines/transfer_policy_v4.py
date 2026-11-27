"""V4 candidate: AHU hysteresis, minimum dwell and damper-based air pressure."""

from smart_buildings.baselines.transfer_policy_v3 import TransferPolicyV3


class TransferPolicyV4(TransferPolicyV3):
    """State is per AHU and per policy instance; call once per environment step.

    Three decisions mean 15 minutes at the shipped five-minute timestep.
    These are initial experimental constants, not fitted or safety guarantees.
    Water settings and zone requests retain V3 rules for the same observation.
    """

    name = "transfer_v4"
    TURN_ON_K = 0.3
    TURN_OFF_K = 0.1
    MIN_ON_STEPS = 3
    MIN_OFF_STEPS = 3
    URGENT_K = 2.0
    MIN_AIR_PRESSURE_PA = 200.0
    MAX_AIR_PRESSURE_PA = 2000.0

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self._ahu_on = [False] * self.num_ahus
        # Do not delay a necessary start on the first observation.
        self._state_steps = [self.MIN_OFF_STEPS] * self.num_ahus

    def get_action(self, obs):
        action = super().get_action(obs)
        norm = self.action_normalizers["supply_air_damper_percentage_command"]
        for i, ahu_id, zones in self.controllers:
            demand = max_damper = 0.0
            for sensors, indices in zones:
                temperature = self._read(obs, sensors, "zone_air_temperature_sensor")
                low = self._read(obs, sensors, "zone_air_heating_temperature_setpoint_sensor")
                high = self._read(obs, sensors, "zone_air_cooling_temperature_setpoint_sensor")
                demand = max(demand, low - temperature, temperature - high)
                value = float(action["continuous_action"][indices["supply_air_damper_percentage_command"]])
                fraction = (value - norm["min_normalized_value"]) / (
                    norm["max_normalized_value"] - norm["min_normalized_value"])
                physical = norm["min_native_value"] + fraction * (
                    norm["max_native_value"] - norm["min_native_value"])
                max_damper = max(max_damper, physical)

            was_on = self._ahu_on[i]
            on = was_on
            if was_on:
                if demand <= self.TURN_OFF_K and self._state_steps[i] >= self.MIN_ON_STEPS:
                    on = False
            elif demand >= self.URGENT_K or (
                demand >= self.TURN_ON_K and self._state_steps[i] >= self.MIN_OFF_STEPS
            ):
                on = True
            self._state_steps[i] = self._state_steps[i] + 1 if on == was_on else 1
            self._ahu_on[i] = on
            action["discrete_action"][i] = int(on)
            pressure = max(self.MIN_AIR_PRESSURE_PA, self.MAX_AIR_PRESSURE_PA * max_damper) if on else 0.0
            action["continuous_action"][self.metadata["pressure_indices"][i]] = self._normalize(
                f"{ahu_id}_supply_air_static_pressure_setpoint", pressure)
        return action


class TransferPolicyV4StabilityOnly(TransferPolicyV4):
    """Ablation: V4 run decisions, with all continuous requests restored to V3.

    V3 is stateless, so this extra call does not advance controller state.
    AHU hardware still applies its pressure floor when a held-on unit runs.
    """

    name = "transfer_v4_stability"

    def get_action(self, obs):
        baseline = TransferPolicyV3.get_action(self, obs)
        controlled = super().get_action(obs)
        baseline["discrete_action"][:self.num_ahus] = controlled["discrete_action"][:self.num_ahus]
        return baseline


class TransferPolicyV4PressureOnly(TransferPolicyV3):
    """Ablation: V3 run decisions and V4 damper-based air pressure, no dwell."""

    name = "transfer_v4_pressure"

    def get_action(self, obs):
        action = super().get_action(obs)
        norm = self.action_normalizers["supply_air_damper_percentage_command"]
        for i, ahu_id, zones in self.controllers:
            max_damper = 0.0
            for _, indices in zones:
                value = float(action["continuous_action"][indices["supply_air_damper_percentage_command"]])
                fraction = (value - norm["min_normalized_value"]) / (
                    norm["max_normalized_value"] - norm["min_normalized_value"])
                physical = norm["min_native_value"] + fraction * (
                    norm["max_native_value"] - norm["min_native_value"])
                max_damper = max(max_damper, physical)
            pressure = max(TransferPolicyV4.MIN_AIR_PRESSURE_PA,
                           TransferPolicyV4.MAX_AIR_PRESSURE_PA * max_damper) if action["discrete_action"][i] else 0.0
            action["continuous_action"][self.metadata["pressure_indices"][i]] = self._normalize(
                f"{ahu_id}_supply_air_static_pressure_setpoint", pressure)
        return action

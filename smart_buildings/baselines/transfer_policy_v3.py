"""V3 experiment: reduce heating airflow while retaining V2 reheat demand."""

from smart_buildings.baselines.transfer_policy import TransferPolicy


class TransferPolicyV3(TransferPolicy):
    """Halve the physical damper request only in zones below their heat limit.

    The simulator still applies its ventilation floor. All other commands match
    V2 for the same observation; feedback can change them later in a rollout.
    """

    name = "transfer_v3"
    HEATING_AIRFLOW_SCALE = 0.5

    def get_action(self, obs):
        action = super().get_action(obs)
        for _, _, zones in self.controllers:
            for sensors, actions in zones:
                temperature = self._read(obs, sensors, "zone_air_temperature_sensor")
                low = self._read(obs, sensors, "zone_air_heating_temperature_setpoint_sensor")
                heat = max(low - temperature, 0.0)
                if heat > 0.0:
                    damper = self.HEATING_AIRFLOW_SCALE * min(heat / self.FULL_DEMAND_K, 1.0)
                    action["continuous_action"][actions["supply_air_damper_percentage_command"]] = (
                        self._normalize("supply_air_damper_percentage_command", damper)
                    )
        return action

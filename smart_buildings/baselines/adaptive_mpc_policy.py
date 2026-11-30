"""Bounded one-step predictive prototype; V5 fallback, public interface only.

Enumerates AHU settings and vectorized per-zone damper/reheat choices. This is
an approximate shooting controller, not a reproduction of a published MPC.
"""

import numpy as np

from smart_buildings.baselines.adaptive_thermal_model import AdaptiveThermalModel
from smart_buildings.baselines.transfer_policy_v5 import TransferPolicyV5Tuned

V5_PARAMETERS = {"HEATING_AIRFLOW_SCALE": .4, "FULL_DEMAND_K": 2.75,
                 "COOLING_SUPPLY_K": 289.0}


class GuardedThermalModel(AdaptiveThermalModel):
    def __init__(self, metadata):
        super().__init__(metadata)
        self.residual = np.ones(self.n)
        self.excitation = np.zeros((self.n, 2))
        self.input_mean = np.zeros((self.n, 2))
        self.updates = 0

    def _project(self):
        self.theta[:, 4] = np.clip(self.theta[:, 4], .002, 1.5)
        self.theta[:, 5] = np.clip(self.theta[:, 5], 0, 1.5)

    def _predict(self, temp, x):
        self._project()
        return super()._predict(temp, x)

    def observe(self, obs):
        if self.pending is not None:
            x, base = self.pending
            sensed = np.array([self._read(obs, v, "zone_air_temperature_sensor") for v in self.vavs])
            error = sensed - base - np.einsum("ij,ij->i", self.theta, x)
            self.residual = .95 * self.residual + .05 * np.minimum(np.abs(error), 8)
            difference = x[:, 4:6] - self.input_mean
            self.input_mean += .05 * difference
            self.excitation = .95 * (self.excitation + .05 * difference ** 2)
            self.updates += 1
        value = super().observe(obs)
        self._project()
        return value

    def reliable(self, members, heating):
        air = self.excitation[members, 0] > .0025
        heat = self.excitation[members, 1] > .0025
        return (self.updates >= 48 and bool(np.all(self.residual[members] < .75))
                and bool(np.all(air)) and (not heating or bool(np.all(heat))))


class AdaptiveMPCPolicy:
    name = "adaptive_mpc_step2b"
    DAMPERS = np.array([.1, .25, .5, .75, 1.0])
    VALVES = np.array([0.0, .1, .3, 1.0])
    SATS = (285.0, 290.0, 305.0)
    PRESSURES = (600.0, 1500.0)
    ENERGY_WEIGHT = .002

    def __init__(self, metadata, action_spec):
        self.base = TransferPolicyV5Tuned(metadata, action_spec, V5_PARAMETERS)
        self.model = GuardedThermalModel(metadata)
        self.meta = metadata
        self.stats = {"decisions": 0, "optimized_ahu_decisions": 0,
                      "fallback_ahu_decisions": 0, "selected_off": 0}
        self.last_diagnostics = {}

    def _set(self, action, index, field, value):
        action["continuous_action"][index] = self.base._normalize(field, value)

    @staticmethod
    def _loss(temperature, low, high, energy):
        violation = np.maximum(low - temperature, 0) + np.maximum(temperature - high, 0)
        return violation ** 2 + AdaptiveMPCPolicy.ENERGY_WEIGHT * energy

    def _optimize_group(self, i, low, high, obs):
        m = self.model
        members = np.flatnonzero(m.group == i)
        temp = m.current[members]
        design = np.array([m._read(obs, m.vavs[j], "supply_air_flowrate_setpoint") for j in members])
        outside = m._read(obs, m.ahus[i], "outside_air_temperature_sensor")
        water = m._read(obs, None, "supply_water_temperature_sensor")
        theta = m.theta[members]
        drift = (theta[:, 0] + theta[:, 1] * (outside - temp) / 10
                 + theta[:, 2] * (m.slow[members] - temp)
                 + theta[:, 3] * (m.current.mean() - temp) + theta[:, 6] * m.delta[members])
        off_prediction = temp + np.clip(drift, -8, 8)
        best = (float(self._loss(off_prediction, low, high, 0).sum()), False, 305., 0.,
                np.zeros(len(members)), np.zeros(len(members)))
        damper, valve = np.meshgrid(self.DAMPERS, self.VALVES, indexing="ij")
        d, v = damper.ravel(), valve.ravel()
        for sat in self.SATS:
            for pressure in self.PRESSURES:
                flow = design[:, None] * d * np.sqrt(pressure / 2000)
                returned = temp.mean()
                chosen = None
                for _ in range(2):
                    mixed = .7 * returned + .3 * outside
                    supply = min(mixed, sat)
                    air = 1.2 * 1.006 * flow * (supply - temp[:, None])
                    effect = np.minimum(1, v / np.maximum(flow, .05))
                    heat = 1.2 * 1.006 * flow * effect * max(0, min(water, 308.15) - supply)
                    prediction = temp[:, None] + np.clip(
                        drift[:, None] + theta[:, 4, None] * air + theta[:, 5, None] * heat, -8, 8)
                    # Electrical/gas demand proxy, not the official reward or carbon.
                    energy = (flow * pressure / 650 + heat / .85
                              + 1.2 * 1.006 * flow * max(0, mixed - sat) / 3.5)
                    cost = self._loss(prediction, low[:, None], high[:, None], energy)
                    chosen = np.argmin(cost, axis=1)
                    selected_flow = flow[np.arange(len(members)), chosen]
                    returned = np.average(temp, weights=selected_flow)
                score = float(cost[np.arange(len(members)), chosen].sum())
                if score < best[0]:
                    best = (score, True, sat, pressure, d[chosen], v[chosen])
        return members, best

    def get_action(self, obs):
        m = self.model
        m.observe(obs)
        action = self.base.get_action(obs)
        self.stats["decisions"] += 1
        optimized = False
        for i, ahu in enumerate(m.ahus):
            members = np.flatnonzero(m.group == i)
            low = np.array([m._read(obs, m.vavs[j], "zone_air_heating_temperature_setpoint_sensor") for j in members])
            high = np.array([m._read(obs, m.vavs[j], "zone_air_cooling_temperature_setpoint_sensor") for j in members])
            # A fixed 0.15 K interior target, not uncertainty-based adaptation.
            low, high = low + .15, high - .15
            heating = bool(np.any(m.current[members] < low))
            if not m.reliable(members, heating):
                self.stats["fallback_ahu_decisions"] += 1
                continue
            members, (_, running, sat, pressure, dampers, valves) = self._optimize_group(i, low, high, obs)
            self.stats["optimized_ahu_decisions"] += 1
            optimized = True
            self.stats["selected_off"] += int(not running)
            action["discrete_action"][i] = int(running)
            self._set(action, self.meta["temp_indices"][i], f"{ahu}_supply_air_temperature_setpoint", sat)
            self._set(action, self.meta["pressure_indices"][i], f"{ahu}_supply_air_static_pressure_setpoint", pressure)
            self._set(action, self.meta["recirculation_indices"][i], f"{ahu}_recirculation_percentage_command", .7)
            for j, damper, valve in zip(members, dampers, valves):
                indices = self.meta["zone_action_indices"][m.vavs[j]]
                self._set(action, indices["supply_air_damper_percentage_command"], "supply_air_damper_percentage_command", damper)
                self._set(action, indices["reheat_valve_percentage_command"], "reheat_valve_percentage_command", valve)
        has_heat = any(action["discrete_action"][m.group[j]] and
                       m._native(action, self.meta["zone_action_indices"][v]["reheat_valve_percentage_command"],
                                 "reheat_valve_percentage_command") > 0 for j, v in enumerate(m.vavs))
        if optimized:
            action["discrete_action"][-1] = int(has_heat)
            self._set(action, self.meta["pressure_indices"][-1], "differential_pressure_setpoint", 20 if has_heat else 0)
        # Preserve V5 water target where possible; give newly requested heat a
        # generic target. Prediction uses measured water, not this new target.
        if optimized and has_heat:
            target = m._native(action, self.meta["water_indices"][0], "supply_water_temperature_setpoint")
            self._set(action, self.meta["water_indices"][0], "supply_water_temperature_setpoint", max(330, target))
        prediction, detail = m.preview(action)
        self.last_diagnostics = {"max_residual_k": float(m.residual.max()),
                                 "max_predicted_temperature_k": float(prediction.max()),
                                 "max_estimated_flow_m3_s": float(detail["flow_m3_s"].max())}
        m.commit(action)
        return action

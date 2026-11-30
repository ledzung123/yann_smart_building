"""Observation-only state estimator prototype; not yet an action policy.

No simulator, paths, scenario IDs, saved coefficients or reward labels are read.
Call observe once per step, preview any candidates, then commit the sent action.
"""

import numpy as np


class AdaptiveThermalModel:
    FEATURES = ("bias", "outdoor_gap", "slow_gap", "building_gap",
                "air_kw", "reheat_proxy_kw", "previous_delta")

    def __init__(self, metadata):
        self.meta = metadata
        self.names = metadata["observation_field_names"]
        self.indices = {name: i for i, name in enumerate(self.names)}
        self.ahus = sorted(metadata["ahu_zone_assignments"], key=lambda s: int(s.rsplit("_", 1)[1]))
        self.zones = [room for ahu in self.ahus for room in metadata["ahu_zone_assignments"][ahu]]
        if len(set(self.zones)) != len(self.zones):
            raise ValueError("Prototype requires one AHU per zone")
        self.vavs = [room.replace("room_", "VAV_") for room in self.zones]
        self.group = np.array([i for i, ahu in enumerate(self.ahus)
                               for _ in metadata["ahu_zone_assignments"][ahu]])
        self.n = len(self.zones)
        self.theta = np.zeros((self.n, len(self.FEATURES)))
        # Generic temperature response prior, not fitted to a building.
        self.theta[:, 4:6] = 0.1
        self.cov = np.tile(np.eye(len(self.FEATURES)) * 10, (self.n, 1, 1))
        self.count = 0
        self.previous = self.slow = self.last_record = self.pending = None
        self.observed = False

    def _read(self, obs, device, measurement):
        name = f"{device}_{measurement}" if device else next(
            name for name in self.names if name.endswith("_" + measurement))
        normalization_key = measurement
        if name not in self.indices:
            matches = [field for field in self.names if field.endswith("_" + name)]
            if len(matches) != 1:
                raise ValueError(f"Missing or ambiguous public observation: {name}")
            # AHU system exposes device='ahs', measurement='ahu_N_<field>'.
            # Generic temperature normalizers do not transform that key.
            normalization_key = name
            name = matches[0]
        value = float(obs[self.indices[name]])
        normalizer = self.meta["observation_normalization_metadata"].get(normalization_key)
        if normalizer:
            value = value * normalizer["sample_std"] + normalizer["sample_mean"]
        if not np.isfinite(value):
            raise ValueError(f"Non-finite observation: {name}")
        return value

    def _native(self, action, index, field):
        norm = self.meta["action_normalization_metadata"][field]
        v = float(action["continuous_action"][index])
        fraction = np.clip((v - norm["min_normalized_value"]) /
                           (norm["max_normalized_value"] - norm["min_normalized_value"]), 0, 1)
        return norm["min_native_value"] + fraction * (norm["max_native_value"] - norm["min_native_value"])

    def _features(self, temp, record):
        flow = record["flow"]
        supply = np.empty(self.n)
        for i in range(len(self.ahus)):
            members = self.group == i
            weights = flow[members]
            returned = np.average(temp[members], weights=weights) if weights.sum() > 0 else temp[members].mean()
            mixed = record["recirc"][i] * returned + (1 - record["recirc"][i]) * record["outside"][i]
            supply[members] = min(mixed, record["sat"][i])
        air = 1.2 * 1.006 * flow * (supply - temp)
        # Proxy only: neither coil water factors nor header resistance are public.
        # Unit effectiveness prior is learned around by per-zone RLS, not claimed
        # as exact delivered heat. Never use this quantity to certify billing.
        effectiveness = np.minimum(1, record["valve"] * np.sqrt(record["pump"] / 20) /
                                   np.maximum(flow, 0.05))
        lift = np.maximum(0, np.minimum(record["water"], 308.15) - supply)
        reheat = 1.2 * 1.006 * flow * effectiveness * lift
        x = np.column_stack([np.ones(self.n), (record["outside"][self.group] - temp) / 10,
                             self.slow - temp, temp.mean() - temp, air, reheat, self.delta])
        return x, {"flow_m3_s": flow.copy(), "supply_k": supply,
                   "air_kw": air, "reheat_proxy_kw": reheat}

    def _predict(self, temp, x):
        return temp + np.clip(np.einsum("ij,ij->i", self.theta, x), -8, 8)

    def observe(self, obs):
        if self.observed:
            raise RuntimeError("Commit one sent action before the next observation")
        obs = np.asarray(obs)
        if obs.shape != (len(self.names),):
            raise ValueError("Observation width mismatch")
        sensed = np.array([self._read(obs, v, "zone_air_temperature_sensor") for v in self.vavs])
        if self.slow is None:
            self.slow = sensed.copy()
        self.delta = np.zeros(self.n) if self.previous is None else sensed - self.previous
        if self.pending is not None:
            x, base = self.pending
            error = sensed - base - np.einsum("ij,ij->i", self.theta, x)
            px = np.einsum("nij,nj->ni", self.cov, x)
            gain = px / (0.995 + np.einsum("ij,ij->i", x, px))[:, None]
            self.theta += gain * np.clip(error, -8, 8)[:, None]
            self.cov = (self.cov - np.einsum("ni,nj->nij", gain, px)) / 0.995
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
        outside, sat, recirc = [], [], []
        for i, ahu in enumerate(self.ahus):
            outside.append(self._read(self.obs, ahu, "outside_air_temperature_sensor"))
            sat.append(self._native(action, self.meta["temp_indices"][i], f"{ahu}_supply_air_temperature_setpoint"))
            recirc.append(np.clip(self._native(action, self.meta["recirculation_indices"][i], f"{ahu}_recirculation_percentage_command"), 0, 0.7))
            pressure = max(200, self._native(action, self.meta["pressure_indices"][i], f"{ahu}_supply_air_static_pressure_setpoint"))
            running = bool(action["discrete_action"][i])
            for j in np.flatnonzero(self.group == i):
                indices = self.meta["zone_action_indices"][self.vavs[j]]
                damper = self._native(action, indices["supply_air_damper_percentage_command"], "supply_air_damper_percentage_command")
                design_flow = self._read(self.obs, self.vavs[j], "supply_air_flowrate_setpoint")
                flow[j] = max(1e-5, max(0.1, damper) * design_flow * np.sqrt(pressure / 2000)) if running else 1e-5
                valve[j] = self._native(action, indices["reheat_valve_percentage_command"], "reheat_valve_percentage_command") if running else 0
        pump = max(0, self._native(action, self.meta["pressure_indices"][-1], "differential_pressure_setpoint")) if action["discrete_action"][-1] else 0
        return {"flow": flow, "valve": valve, "outside": np.array(outside),
                "sat": np.array(sat), "recirc": np.array(recirc), "pump": pump,
                "water": self._read(self.obs, None, "supply_water_temperature_sensor")}

    def preview(self, action):
        if not self.observed:
            raise RuntimeError("Observe before preview")
        record = self._record(action)
        x, diagnostics = self._features(self.current, record)
        return self._predict(self.current, x), diagnostics

    def commit(self, action):
        if not self.observed:
            raise RuntimeError("Observe before commit")
        self.last_record = self._record(action)
        self.count += 1
        self.observed = False

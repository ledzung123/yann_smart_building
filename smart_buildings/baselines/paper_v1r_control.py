"""Reconstructed v1r interface, lag adapter, heat intervals and plant mapping.

Reference: arXiv:2611.33656v1 Eq.5-10, Appendix A.1/B.11/B.15.
Numerical control core ONLY: schedule, optimal start, flush and trim are not
implemented here. Callers supply schedule/occupancy flags explicitly. No V5
fallback or old MPC action grid is used. This is not yet a submission policy.
"""

import numpy as np

from smart_buildings.baselines.paper_v1r_model import PaperV1RThermalModel, SLAB_STEPS


AIR_CAPACITY = 1.2 * 1006  # W/K per m3/s, paper Appendix A.1
WATER_FACTOR = 1000 * 4180 * .108 / 3600  # W/K per sqrt(bar); Kv assumption recorded in docs
MAX_DISCHARGE_K = 308.15
HORIZON = 2


class PaperV1RInterface:
    """Public metadata/observation/action translation; no simulator access."""

    def __init__(self, metadata):
        self.meta = metadata
        self.names = tuple(metadata["observation_field_names"])
        self.indices = {name: i for i, name in enumerate(self.names)}
        self.ahus = sorted(metadata["ahu_zone_assignments"], key=lambda s: int(s.rsplit("_", 1)[1]))
        rooms = [r for a in self.ahus for r in metadata["ahu_zone_assignments"][a]]
        if not rooms or len(set(rooms)) != len(rooms):
            raise ValueError("Require nonempty, disjoint AHU zone assignments")
        self.vavs = tuple(r.replace("room_", "VAV_") for r in rooms)
        self.group = np.array([i for i, a in enumerate(self.ahus) for _ in metadata["ahu_zone_assignments"][a]])
        self.members = [np.flatnonzero(self.group == i) for i in range(len(self.ahus))]

    def read(self, obs, device, measurement):
        key = f"{device}_{measurement}" if device else None
        normalization_key = measurement
        if key not in self.indices:
            suffix = "_" + key if key else "_" + measurement
            matches = [name for name in self.names if name.endswith(suffix)]
            if len(matches) != 1:
                raise ValueError(f"Missing or ambiguous observation: {key or measurement}")
            if device:
                normalization_key = key  # AHU wrapper measurement includes ahu_N prefix
            key = matches[0]
        value = float(obs[self.indices[key]])
        norm = self.meta["observation_normalization_metadata"].get(normalization_key)
        if norm:
            value = value * norm["sample_std"] + norm["sample_mean"]
        if not np.isfinite(value):
            raise ValueError(f"Non-finite public input: {key}")
        return value

    def snapshot(self, obs):
        if np.shape(obs) != (len(self.names),):
            raise ValueError("Observation width differs from metadata")
        temps = np.array([self.read(obs, v, "zone_air_temperature_sensor") for v in self.vavs])
        outside = np.array([self.read(obs, a, "outside_air_temperature_sensor") for a in self.ahus])
        full = AIR_CAPACITY * np.array([self.read(obs, v, "supply_air_flowrate_setpoint") for v in self.vavs])
        if np.any(full <= 0):
            raise ValueError("v1r mapping requires positive design airflow")
        return {"temperature": temps, "outside": outside, "full_capacity": full,
                "water": self.read(obs, None, "supply_water_temperature_sensor")}

    def _set(self, action, index, field, value):
        norm = self.meta["action_normalization_metadata"][field]
        fraction = (value - norm["min_native_value"]) / (norm["max_native_value"] - norm["min_native_value"])
        # Do not silently alter the reconstructed physical commands for an incompatible action spec.
        if not np.isfinite(fraction) or not -.000001 <= fraction <= 1.000001:
            raise ValueError(f"v1r command outside metadata action range: {field}={value}")
        action["continuous_action"][index] = norm["min_normalized_value"] + np.clip(fraction, 0, 1) * (
            norm["max_normalized_value"] - norm["min_normalized_value"])

    def encode(self, plan):
        action = {"continuous_action": np.full(self.meta["n_continuous_action"], -1, np.float32),
                  "discrete_action": np.zeros(self.meta["n_discrete_action"], np.int32)}
        for i, ahu in enumerate(self.ahus):
            action["discrete_action"][i] = int(plan["running"][i])
            for key, indices, field in (("sat", "temp_indices", "supply_air_temperature_setpoint"),
                                        ("pressure", "pressure_indices", "supply_air_static_pressure_setpoint"),
                                        ("recirc", "recirculation_indices", "recirculation_percentage_command")):
                self._set(action, self.meta[indices][i], f"{ahu}_{field}", plan[key][i])
        for j, vav in enumerate(self.vavs):
            indices = self.meta["zone_action_indices"][vav]
            for key, field in (("damper", "supply_air_damper_percentage_command"),
                               ("valve", "reheat_valve_percentage_command")):
                self._set(action, indices[field], field, plan[key][j])
        action["discrete_action"][-1] = int(plan["pump"] > 0)
        self._set(action, self.meta["pressure_indices"][-1], "differential_pressure_setpoint", plan["pump"])
        self._set(action, self.meta["water_indices"][0], "supply_water_temperature_setpoint", 350.)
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
            raise RuntimeError("Commit exactly one issued command per observation")
        m = self.model
        sensed = m._vector(sensed)
        if not np.isfinite(sensed).all():
            raise ValueError("Zone sensor must be finite")
        if self.pending is not None:
            phi, base, command_step = self.pending
            m.fit_transition(phi, sensed - base, disturbance_active)
            self.last_fit_command_step = command_step
        m.disturbance[~np.broadcast_to(np.asarray(disturbance_active, bool), (m.n,))] = 0
        if self.previous_sensor is not None:
            m.mass += (sensed - m.mass) / SLAB_STEPS
        if self.last_command is None:
            self.current, self.planning_mass = sensed.copy(), m.mass.copy()
        else:
            command = self.last_command
            heat = command["capacity"] * (command["discharge"] - sensed) / 1000
            phi = m.features(sensed, command["outside"], heat, command["scheduled"], m.mass)
            self.current = sensed + np.einsum("ij,ij->i", m.theta, phi) + m.disturbance
            self.planning_mass = m.mass + (self.current - m.mass) / SLAB_STEPS
            self.pending = (phi.copy(), sensed.copy(), command["step"])
        self.previous_sensor = sensed.copy()
        self.ready_to_commit = True
        return self.current.copy(), self.planning_mass.copy()

    def commit(self, capacity, discharge, outside, scheduled):
        if not self.ready_to_commit:
            raise RuntimeError("Observe before committing a command")
        m = self.model
        c, td = m._vector(capacity), m._vector(discharge)
        if not np.isfinite(c).all() or not np.isfinite(td).all() or np.any(c < 0):
            raise ValueError("Non-finite or negative command capacity")
        if not np.isfinite(outside):
            raise ValueError("Non-finite outside temperature")
        self.last_command = {"capacity": c, "discharge": td, "outside": float(outside),
                             "scheduled": bool(scheduled), "step": self.decisions}
        self.decisions += 1
        self.ready_to_commit = False


def heat_interval(model, current, mass, outside, low, high, heating_capacity, cooling_capacity, occupied,
                  *, scheduled=True):
    """Eq.5/B.15; diagonal interval approximation, not a feasibility guarantee."""
    low, high = model._vector(low) + .283, model._vector(high) - .260
    if np.any(low > high):
        raise ValueError("Comfort band narrower than the v1r interior margins")
    if not occupied:
        return np.full(model.n, -np.inf), np.full(model.n, np.inf)
    free, _ = model.rollout(current, mass, outside, 0, scheduled, HORIZON)
    unit, _ = model.rollout(current, mass, outside, 1, scheduled, HORIZON)
    # Bias is added to the free response once as H*d, not repropagated through dynamics.
    gain = np.maximum(unit - free, 1e-4)
    center = free + HORIZON * model.disturbance
    heating, cooling = model._vector(heating_capacity), model._vector(cooling_capacity)
    lo = np.clip((low - center) / gain, -cooling, heating)
    hi = np.clip((high - center) / gain, -cooling, heating)
    return lo, np.maximum(hi, lo)  # heating end wins a conflicting interval


class PaperV1RPlant:
    """Analytic v1r airflow, reheat, pump and SAT selection (Appendix A.1)."""

    def __init__(self, members):
        self.members = tuple(np.asarray(i, dtype=int) for i in members)

    def capacities(self, temp, full, outside, water):
        water = max(float(water), 310.)
        heating, cooling = np.zeros(len(temp)), np.zeros(len(temp))
        maximum_water = WATER_FACTOR * np.sqrt(20)
        for a, idx in enumerate(self.members):
            mixed = .7 * temp[idx].mean() + .3 * outside[a]
            supply = min(mixed, 305.)
            optimum_c = np.minimum(full[idx], maximum_water * (water - supply) /
                                    max(MAX_DISCHARGE_K - supply, .5))
            discharge = np.minimum(MAX_DISCHARGE_K, supply + np.minimum(1, maximum_water / optimum_c) * (water - supply))
            heating[idx] = optimum_c * np.maximum(discharge - temp[idx], 0) / 1000
            cooling[idx] = full[idx] * np.maximum(temp[idx] - min(285., mixed), 0) / 1000
        return heating, cooling

    @staticmethod
    def _group(temp, full, outside, water, lo, hi, sat, recirc):
        mixed = recirc * temp.mean() + (1 - recirc) * outside
        supply = min(mixed, sat)
        kink = WATER_FACTOR * np.sqrt(20) * max(water - supply, 0) / max(MAX_DISCHARGE_K - supply, .5)
        cooling = (hi < 0) & (temp > supply + .2)
        desired = np.zeros(len(temp))
        desired[cooling] = np.minimum(full[cooling], -1000 * hi[cooling] / (temp[cooling] - supply))
        heating = (~cooling) & (lo > 0)
        desired[heating] = np.minimum(np.minimum(full[heating],
            1000 * lo[heating] / np.maximum(MAX_DISCHARGE_K - temp[heating], .5)), kink)
        pressure = float(np.clip(2000 * np.max(desired / full) ** 2, 200, 2000))
        available = full * np.sqrt(pressure / 2000)
        delivered_c = np.clip(desired, .1 * available, available)
        needs_reheat = delivered_c * (supply - temp) / 1000 < lo
        required = np.minimum(temp + 1000 * lo / delivered_c, MAX_DISCHARGE_K)
        effectiveness = np.where(needs_reheat, np.clip((required - supply) / (water - supply), 0, 1), 0)
        water_c = effectiveness * delivered_c
        discharge = supply + effectiveness * (water - supply)
        heat = delivered_c * (discharge - temp) / 1000
        volume = delivered_c.sum() / AIR_CAPACITY
        cost = (2 * (volume * pressure * (2 - recirc) / .9 + AIR_CAPACITY * volume * max(mixed - supply, 0) / 3.5)
                + np.sum(delivered_c * np.maximum(discharge - supply, 0))
                + 1e6 * np.maximum(heat - hi, 0).sum())
        return {"cost": float(cost), "sat": sat, "recirc": recirc, "pressure": pressure,
                "capacity": delivered_c, "discharge": discharge, "water_capacity": water_c,
                "damper": delivered_c / available, "heat_kw": heat}

    def map_intervals(self, temp, full, outside, water, lo, hi):
        temp, full, lo, hi = [np.asarray(x, dtype=float) for x in (temp, full, lo, hi)]
        if not (temp.shape == full.shape == lo.shape == hi.shape) or temp.ndim != 1:
            raise ValueError("Expected matching per-zone vectors")
        if np.any(full <= 0) or not np.isfinite(temp).all() or not np.isfinite(full).all():
            raise ValueError("Require finite temperature and positive design capacity")
        if np.isnan(lo).any() or np.isnan(hi).any() or np.any(lo > hi):
            raise ValueError("Invalid heat interval")
        water = max(float(water), 310.)
        n, k = len(temp), len(self.members)
        plan = {"running": np.zeros(k, bool), "sat": np.full(k, 305.), "pressure": np.zeros(k),
                "recirc": np.full(k, .7), "capacity": np.zeros(n), "discharge": temp.copy(),
                "water_capacity": np.zeros(n), "damper": np.zeros(n), "heat_kw": np.zeros(n),
                "candidate_costs": []}
        for a, idx in enumerate(self.members):
            if not np.any((lo[idx] > 0) | (hi[idx] < 0)):
                plan["candidate_costs"].append([])
                continue
            plan["running"][a] = True
            returned = temp[idx].mean()
            sats = (285., 287., 289., 291., 293.) if np.any(hi[idx] < 0) else (305.,)
            candidates = []
            for sat in sats:
                recirc = .7
                if sat != 305 and outside[a] < returned - 1:
                    recirc = float(np.clip(1 - (returned - sat) / (returned - outside[a]), 0, .7))
                candidates.append(self._group(temp[idx], full[idx], outside[a], water, lo[idx], hi[idx], sat, recirc))
            chosen = min(candidates, key=lambda item: item["cost"])
            plan["candidate_costs"].append([item["cost"] for item in candidates])
            for key in ("sat", "pressure", "recirc"):
                plan[key][a] = chosen[key]
            for key in ("capacity", "discharge", "water_capacity", "damper", "heat_kw"):
                plan[key][idx] = chosen[key]
        water_c = plan["water_capacity"]
        plan["pump"] = float(np.clip((1.05 * water_c.max() / WATER_FACTOR) ** 2, 1, 20)) if np.any(water_c > 0) else 0.
        plan["valve"] = np.clip(water_c / (WATER_FACTOR * np.sqrt(plan["pump"])), 0, 1) if plan["pump"] else np.zeros(n)
        return plan


class PaperV1RControlCore:
    """Integration seam for the future schedule layer; deliberately no get_action."""

    def __init__(self, metadata):
        self.interface = PaperV1RInterface(metadata)
        self.plant = PaperV1RPlant(self.interface.members)
        self.adapter = None

    def step(self, obs, *, scheduled, occupied, disturbance_active):
        context = self.prepare(obs, scheduled=scheduled, occupied=occupied, disturbance_active=disturbance_active)
        state = context["state"]
        plan = self.plant.map_intervals(context["current"], state["full_capacity"], state["outside"],
                                        state["water"], context["lo_kw"], context["hi_kw"])
        return self.finish(context, plan), {**context, "plan": plan}

    def prepare(self, obs, *, scheduled, occupied, disturbance_active):
        interface = self.interface
        state = interface.snapshot(obs)
        outside = float(state["outside"].mean())
        if self.adapter is None:
            self.adapter = PaperV1RLagAdapter(PaperV1RThermalModel(interface.vavs,
                interface.meta.get("zone_map"), state["temperature"], outside))
        current, mass = self.adapter.observe(state["temperature"], disturbance_active)
        heating, cooling = self.plant.capacities(current, state["full_capacity"], state["outside"], state["water"])
        low, high = interface.meta["comfort_temp_window"]
        # RLS's c is the schedule; planner forecasts c=scheduled, not observed occupancy.
        lo, hi = heat_interval(self.adapter.model, current, mass, outside, low, high, heating, cooling, occupied,
                               scheduled=scheduled)
        return {"state": state, "current": current, "planning_mass": mass, "lo_kw": lo, "hi_kw": hi,
                "heating_capacity_kw": heating, "cooling_capacity_kw": cooling, "scheduled": scheduled}

    def finish(self, context, plan):
        # Commit only the FINAL command, including schedule overrides.
        action = self.interface.encode(plan)
        self.adapter.commit(plan["capacity"], plan["discharge"],
                            float(context["state"]["outside"].mean()), context["scheduled"])
        return action

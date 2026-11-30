"""Published v1r reconstruction, including calendar and preconditioning.

arXiv:2611.33656v1 Appendix A/B. Not the authors' unpublished code.
Clock uses public phase-zero sin/cos; Monday=0, five-minute decisions.
Occupancy defaults to raw counts, as in the current starter-kit environment.
Other normalization constants must be supplied explicitly in metadata.
Daily holiday/departure flags are reconstruction choices.
"""

import numpy as np

from smart_buildings.baselines.paper_v1r_control import PaperV1RControlCore, heat_interval


class PaperV1RSchedule:
    def __init__(self, metadata):
        self.index = {name: i for i, name in enumerate(metadata["observation_field_names"])}
        self.morning = float(metadata["morning_start_hour"])
        self.evening = float(metadata["evening_start_hour"])
        self.occupancy_norm = float(metadata.get("occupancy_normalization_constant", 0.))
        self.day = None
        self.holiday = self.departed = False
        self.hot_today = self.cooling_yesterday = False
        self.cooling_steps = 0

    def read(self, obs):
        def phase(prefix, period):
            angle = np.arctan2(obs[self.index[prefix + "_sin_000"]],
                               obs[self.index[prefix + "_cos_000"]]) % (2 * np.pi)
            return float(angle * period / (2 * np.pi))
        hour = (round(phase("hod", 24) * 12) % 288) / 12
        day = round(phase("dow", 7)) % 7
        if day != self.day:
            self.cooling_yesterday = self.hot_today or self.cooling_steps >= 12
            self.hot_today, self.cooling_steps = False, 0
            self.holiday = self.departed = False
            self.day = day
        count = float(obs[self.index["num_occupants"]]) * (self.occupancy_norm + 1) + self.occupancy_norm
        if not np.isfinite(count):
            raise ValueError("Non-finite occupant count")
        # Empty float32 observations decode within ~1e-5 of zero.
        present = count > 1e-3
        scheduled = day < 5 and self.morning <= hour < self.evening
        if day < 5 and not present:
            if self.morning + .979 <= hour < 12:
                self.holiday = True
            if 13 <= hour < self.evening:
                self.departed = True
        occupied = present or (scheduled and not self.holiday and not self.departed)
        starts = [(offset * 24 + self.morning - hour) * 12 for offset in range(8)
                  if (day + offset) % 7 < 5 and offset * 24 + self.morning >= hour]
        until = int(round(min(starts)))
        trim = day < 5 and round(hour * 12) in (round(self.evening * 12) - 1, round(self.evening * 12))
        return {"hour": hour, "day": day, "scheduled": scheduled, "occupied": occupied,
                "until_start": until, "disturbance_active": occupied or until <= 24, "trim": trim,
                "observed_occupants": max(0., count)}

    def record(self, outside, plan, occupied):
        self.hot_today |= bool(np.max(outside) > 295)
        if occupied and np.any(plan["running"] & (plan["sat"] < 304)):
            self.cooling_steps += 1


class PaperV1RPolicy:
    def __init__(self, metadata, action_spec=None):
        self.core = PaperV1RControlCore(metadata)
        self.schedule = PaperV1RSchedule(metadata)
        self.decisions = 0
        self.start_heat = self.start_cool = None
        self.stats = {"optimal_start_steps": 0, "flush_ahu_steps": 0, "evening_trim_steps": 0}
        self.last_diagnostics = {}

    def optimal_start(self, context, clock):
        n = len(context["current"])
        heating = np.zeros(n, bool)
        cooling = np.zeros(n, bool)
        remaining = clock["until_start"]
        if not clock["occupied"] and 2 < remaining < 432:
            if self.decisions % 3 == 0 or self.start_heat is None:
                model = self.core.adapter.model
                temp = context["current"].copy()
                mass = context["planning_mass"].copy()
                free, unit = temp.copy(), temp.copy()
                fm, um = mass.copy(), mass.copy()
                outside = float(context["state"]["outside"].mean())
                for step in range(min(remaining, 192)):
                    free, fm = model.rollout(free, fm, outside, 0., False, 1)
                    unit, um = model.rollout(unit, um, outside, float(step >= 2), False, 1)
                gain = np.maximum(unit - free, 0)
                low, high = self.core.interface.meta["comfort_temp_window"]
                self.start_heat = free + .752 * gain * context["heating_capacity_kw"] < low
                self.start_cool = (free - .752 * gain * context["cooling_capacity_kw"] > high) & ~self.start_heat
            heating, cooling = self.start_heat, self.start_cool
        else:
            self.start_heat = self.start_cool = None
        return heating, cooling

    def get_action(self, obs):
        clock = self.schedule.read(obs)
        context = self.core.prepare(obs, scheduled=clock["scheduled"], occupied=clock["occupied"],
                                    disturbance_active=clock["disturbance_active"])
        state = context["state"]
        current = context["current"]
        low, high = self.core.interface.meta["comfort_temp_window"]
        heating, cooling = self.optimal_start(context, clock)
        if not clock["occupied"] and clock["until_start"] <= 2:
            context["lo_kw"], context["hi_kw"] = heat_interval(self.core.adapter.model, current,
                context["planning_mass"], float(state["outside"].mean()), low, high,
                context["heating_capacity_kw"], context["cooling_capacity_kw"], True,
                scheduled=clock["scheduled"])
        else:
            context["lo_kw"][heating] = context["heating_capacity_kw"][heating]
            context["hi_kw"][cooling] = -context["cooling_capacity_kw"][cooling]
        plan = self.core.plant.map_intervals(current, state["full_capacity"], state["outside"],
                                            state["water"], context["lo_kw"], context["hi_kw"])
        self.schedule.hot_today |= bool(np.max(state["outside"]) > 295)
        flushes = 0
        if (not clock["occupied"] and 0 < clock["until_start"] <= 44 and
                (self.schedule.cooling_yesterday or self.schedule.hot_today)):
            for a, idx in enumerate(self.core.interface.members):
                observed = state["temperature"][idx]
                returned, outdoor = observed.mean(), state["outside"][a]
                if (plan["running"][a] or outdoor > returned - 3.3 or
                        observed.max() < low + 1.08 or observed.min() < low + .6):
                    continue
                recirc = float(np.clip((289 - outdoor) / (returned - outdoor), 0, .7)) if outdoor < 289 else 0.
                damper = np.where(observed > low + .98, 1., .1)
                plan["running"][a], plan["sat"][a], plan["pressure"][a], plan["recirc"][a] = True, 305., 200., recirc
                plan["damper"][idx] = damper
                plan["capacity"][idx] = state["full_capacity"][idx] * damper * np.sqrt(.1)
                plan["discharge"][idx] = recirc * returned + (1 - recirc) * outdoor
                plan["heat_kw"][idx] = plan["capacity"][idx] * (plan["discharge"][idx] - current[idx]) / 1000
                flushes += 1
        if clock["trim"]:
            plan["running"][:] = False
            plan["pressure"][:] = 0
            for key in ("capacity", "water_capacity", "damper", "valve", "heat_kw"):
                plan[key][:] = 0
            plan["discharge"][:] = current
            plan["pump"] = 0.
            flushes = 0
        self.schedule.record(state["outside"], plan, clock["occupied"])
        action = self.core.finish(context, plan)
        self.stats["optimal_start_steps"] += int(np.any(heating | cooling))
        self.stats["flush_ahu_steps"] += flushes
        self.stats["evening_trim_steps"] += int(clock["trim"])
        self.last_diagnostics = {**clock, "flush_ahus": flushes,
            "preheat_zones": int(heating.sum()), "precool_zones": int(cooling.sum())}
        self.decisions += 1
        return action

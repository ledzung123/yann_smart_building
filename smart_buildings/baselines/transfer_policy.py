"""Starting point for your own policy. Edit this file.

This version implements a small proportional rule-based controller: each zone
requests heating or cooling from its own measured comfort band. Each AHU runs
according to the largest request among its zones, and the water loop runs only
when a zone requests heat. V2 holds the cooling supply-air target at 290 K;
TransferPolicyV1 preserves the previous demand-dependent target for comparison.
No training or scenario identifiers are used.

Run it with:

    python -m smart_buildings.evaluate --policies transfer \\
        --buildings building_train_1 --weathers fairbanks_1

A policy needs exactly two things: ``__init__(building_meta_data, action_spec)``
and ``get_action(obs)``. Nothing else is required, there is no base class to
subclass, and nothing needs registering unless you rename the class -- in which
case update ``POLICY_MAP`` in ``evaluate.py``.

## The action

Hybrid, and its shape depends on the building. For a building with ``K`` air
handlers and ``V`` VAV boxes (one per zone):

    discrete_action    int32,   shape (K + 1,)       on/off per AHU, plus the pump
    continuous_action  float32, shape (3K + 2 + 2V,) three setpoints per AHU, two
                                                     for the hot-water system, and
                                                     two per VAV box

Continuous values are normalised to ``[-1, 1]`` and the environment maps them to
physical units. Discrete values are ``{0, 1}``.

**The continuous layout is interleaved, not grouped.** The plant entries run
``[temp_0, pressure_0, recirculation_0, temp_1, ...]`` with the two water-system
entries appended, and the zone entries follow those. Do not assume the ordering:
read ``building_meta_data["temp_indices"]``, ``["pressure_indices"]``,
``["recirculation_indices"]``, ``["water_indices"]`` and
``["zone_action_indices"]`` and scatter into those positions. A policy that
hardcodes the layout will appear to work and quietly drive the wrong actuator.

The first four are positional lists in AHU order. ``zone_action_indices`` is not:
it maps VAV id (``"VAV_7"``) to setpoint name to index, because a zone decision is
about one particular box and there is no order to count along.
``building_meta_data["ahu_zone_assignments"]`` tells you which zones each AHU
serves, in ``room_N`` form -- the matching box is ``VAV_N``.

## What the continuous setpoints do

Per air handler:

| setpoint | effect |
|---|---|
| supply air temperature | how cold or hot the air arriving at the zones is |
| supply air static pressure | how hard the fan pushes, so how much air moves |
| recirculation | fraction of return air reused instead of drawn from outside |

Per VAV box, so per zone:

| setpoint | effect |
|---|---|
| supply air damper | this zone's share of the air the fan is moving |
| reheat valve | hot water to this zone's coil, to temper air that is too cold |

And for the hot-water system:

| setpoint | effect |
|---|---|
| supply water temperature | how hot the heating loop runs |
| differential pressure | how hard the pump pushes water round the loop |

The air side is what moves zone temperature quickly. The water side sets how much
heating capacity is available for the air side to use. The AHU picks one supply
air temperature for every zone it serves, so the dampers and reheat valves are
the only place a per-zone decision can be made at all -- that is where the
headroom over the shipped baselines mostly is.

**The air handler can only cool. All heat in this building comes from the VAV
reheat coils, fed by the hot-water loop.** The AHU mixes return air with outside
air and then cools that mixture down to your setpoint, so what actually leaves it
is::

    supply air = min(mixed air temperature, your setpoint)

Read that formula before you tune the supply air temperature action, because it
means the action goes dead whenever the mixed air is already colder than the
coldest value you are allowed to command. That is not a rare corner.

Work out when it happens. Mixing gives ``mixed = r*return + (1-r)*outside``
with ``r`` capped at 0.70, the coldest setpoint you can command is 285 K, and
return air from a building in band is about 293 K. So the setpoint is inert
whenever outside air is below **-6.8 C**, whatever you command. Over the scored
window of the shipped strips that works out as:

| station | ambient range | hours the setpoint is inert |
|---|---|---|
| singapore | 22.9 to 34.0 C | 0.0% |
| phoenix | 0.4 to 45.6 C | 0.0% |
| atlanta | -3.9 to 35.0 C | 0.0% |
| denver | -21.1 to 37.2 C | 3.8% |
| fairbanks | -42.0 to 28.9 C | 31.5% |

So in the cold the real levers are the hot-water temperature and the reheat
valves, and the supply air temperature action is mostly along for the ride. In
the heat it is one of the strongest levers you have. This is a property of the
plant, stated here so you do not have to discover it by ablation.

**Ventilation floors are enforced by the simulator, not by you.** A running AHU
holds a minimum static pressure, cannot recirculate more than 70%, and every VAV
damper is floored at 10% open. Commanding below a floor is not an error; you
simply get the floor. Occupied zones have to keep receiving outside air, so
"close everything" is not available as an energy strategy.

## The observation

One flat float vector whose length varies by building: 352 for
``building_train_1``, 271 for ``building_train_8``.
``building_meta_data["observation_field_names"]`` gives a name per element, so
build an index table once in ``__init__`` and slice with it, rather than
assuming offsets.

It contains, per zone: air temperature, current heating and cooling setpoints,
damper position, reheat valve position, airflow setpoint. Per air handler: supply
air temperature and setpoint, static pressure and setpoint, airflow and setpoint,
outside air temperature, recirculation, cooling request count, fan status. Plus
the hot-water system, building occupancy, comfort-schedule flags, and cyclically
encoded time of day and day of week.

The damper and reheat positions are what the boxes actually took, which is not
always what you asked for: a command below the ventilation floor is reported back
at the floor.

**There is no weather label, month, station name or building id.** Which climate
you are in has to be inferred from ``outside_air_temperature_sensor``, building
state and time of day. This is deliberate: hardcoding a reference to a held-out
config or weather seed is disqualifying under the competition rules.

## What you are scored on

Per step, a weighted trade-off: 0.6 occupant comfort, 0.2 energy cost, 0.2
carbon. Comfort is judged against a band that widens outside comfort hours, and
the penalty is **unbounded** -- it grows quadratically once a zone is more than
5 K outside the band, so one badly neglected zone can dominate a whole episode.

Doing nothing is not safe, and the zero action is not "nothing". Zero is the
*middle* of each normalised range, so the original zero-action template commanded
every damper and reheat valve half open. This controller writes explicit values
instead. Look at the shipped baselines in this directory for reference points.
The four reference controllers are ``bang_bang``, ``fixed_setpoint``, ``pid`` and
``pid_water`` (they do not enter the metric), and the
two weak ones fail in opposite climates: ``bang_bang`` is the worst of the four
in the cold, ``fixed_setpoint`` the worst of the four in the heat. So the
bottom of the scale is not one controller's bad day, and a policy that beats
the floor everywhere has to be good in both. ``all_off`` is runnable too, as a
sense of what an actually-off building costs, but it is not one of the four.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np


class TransferPolicy:
    """Beginner-friendly per-zone proportional HVAC controller.

    A 2 K excursion requests full airflow/reheat; fan pressure follows the
    largest zone request. These are initial tuning choices, not fitted values.
    """

    name = "transfer"
    FULL_DEMAND_K = 2.0
    # Initial experiment: 290 K = 16.85 C, midway in V1's 285--295 K
    # cooling range. This value is not fitted to a particular scenario.
    COOLING_SUPPLY_K = 290.0

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
    ) -> None:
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
        self.n_discrete = int(building_meta_data["n_discrete_action"])
        self.n_continuous = int(building_meta_data["n_continuous_action"])

        # Number of air handlers. Counted from the index table rather than from
        # the action width, which also carries the water system and two entries
        # per VAV box.
        self.num_ahus = len(building_meta_data["temp_indices"])
        self.fields = {
            name: i for i, name in enumerate(building_meta_data["observation_field_names"])
        }
        self.obs_normalizers = building_meta_data["observation_normalization_metadata"]
        self.action_normalizers = building_meta_data["action_normalization_metadata"]
        self.controllers = []
        ahu_ids = sorted(
            building_meta_data["ahu_zone_assignments"],
            key=lambda name: int(name.rsplit("_", 1)[-1]),
        )
        if len(ahu_ids) != self.num_ahus:
            raise ValueError("AHU assignments and action indices disagree")
        for i, ahu_id in enumerate(ahu_ids):
            zones = []
            for room in building_meta_data["ahu_zone_assignments"][ahu_id]:
                vav_id = room.replace("room_", "VAV_")
                # Resolve names once, rather than searching each simulation step.
                sensors = {}
                for measurement in (
                    "zone_air_temperature_sensor",
                    "zone_air_heating_temperature_setpoint_sensor",
                    "zone_air_cooling_temperature_setpoint_sensor",
                ):
                    sensors[measurement] = self.fields[f"{vav_id}_{measurement}"]
                zones.append((sensors, building_meta_data["zone_action_indices"][vav_id]))
            self.controllers.append((i, ahu_id, zones))

    def _read(self, obs, sensors, measurement):
        """Undo only this measurement's normalization (unlisted fields are raw)."""
        value = float(obs[sensors[measurement]])
        norm = self.obs_normalizers.get(measurement)
        if norm is not None:
            value = value * norm["sample_std"] + norm["sample_mean"]
        if not np.isfinite(value):
            raise ValueError(f"Non-finite observation: {measurement}")
        return value

    def _normalize(self, setpoint, native_value):
        """Map physical units to the action interval using supplied metadata."""
        norm = self.action_normalizers[setpoint]
        fraction = np.clip(
            (native_value - norm["min_native_value"])
            / (norm["max_native_value"] - norm["min_native_value"]),
            0.0, 1.0,
        )
        return float(norm["min_normalized_value"] + fraction * (
            norm["max_normalized_value"] - norm["min_normalized_value"]
        ))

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
        # Explicit low settings: zero would mean half-open valves, not closed.
        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        largest_heating_need = 0.0

        for i, ahu_id, zones in self.controllers:
            heating_need = cooling_need = 0.0
            for sensors, actions in zones:
                temperature = self._read(obs, sensors, "zone_air_temperature_sensor")
                low = self._read(obs, sensors, "zone_air_heating_temperature_setpoint_sensor")
                high = self._read(obs, sensors, "zone_air_cooling_temperature_setpoint_sensor")
                if high <= low:
                    raise ValueError("Zone comfort band must have low < high")
                heat = max(low - temperature, 0.0)
                cool = max(temperature - high, 0.0)
                heating_need = max(heating_need, heat)
                cooling_need = max(cooling_need, cool)
                # The simulator applies its ventilation floor to the damper.
                damper = min(max(heat, cool) / self.FULL_DEMAND_K, 1.0)
                reheat = min(heat / self.FULL_DEMAND_K, 1.0)
                continuous[actions["supply_air_damper_percentage_command"]] = (
                    self._normalize("supply_air_damper_percentage_command", damper)
                )
                continuous[actions["reheat_valve_percentage_command"]] = (
                    self._normalize("reheat_valve_percentage_command", reheat)
                )

            demand = max(heating_need, cooling_need)
            effort = min(demand / self.FULL_DEMAND_K, 1.0)
            discrete[i] = int(demand > 0.0)
            # Cooling takes priority when zones disagree; cold zones reheat
            # locally. With no cooling demand, avoid chilling air unnecessarily.
            supply_kelvin = self._supply_air_target(cooling_need)
            continuous[self.metadata["temp_indices"][i]] = self._normalize(
                f"{ahu_id}_supply_air_temperature_setpoint", supply_kelvin
            )
            continuous[self.metadata["pressure_indices"][i]] = self._normalize(
                f"{ahu_id}_supply_air_static_pressure_setpoint", 2000.0 * effort
            )
            # Keep warm return air in winter. Economizer logic is a later step.
            continuous[self.metadata["recirculation_indices"][i]] = self._normalize(
                f"{ahu_id}_recirculation_percentage_command", 0.7
            )
            largest_heating_need = max(largest_heating_need, heating_need)

        water_effort = min(largest_heating_need / self.FULL_DEMAND_K, 1.0)
        continuous[self.metadata["water_indices"][0]] = self._normalize(
            "supply_water_temperature_setpoint", 310.0 + 40.0 * water_effort
        )
        continuous[self.metadata["pressure_indices"][-1]] = self._normalize(
            "differential_pressure_setpoint", 20.0 if largest_heating_need > 0 else 0.0
        )
        discrete[-1] = int(largest_heating_need > 0.0)
        return {"continuous_action": continuous, "discrete_action": discrete}


class TransferPolicyV1(TransferPolicy):
    """Previous control rule; only the cooling supply target differs from V2."""

    name = "transfer_v1"

    def _supply_air_target(self, cooling_need: float) -> float:
        cooling_effort = min(cooling_need / self.FULL_DEMAND_K, 1.0)
        return 295.0 - 10.0 * cooling_effort if cooling_need > 0.0 else 305.0

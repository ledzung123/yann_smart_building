"""Isolate and passively diagnose the JointEconomizerPlant mapper layer."""
from __future__ import annotations

import copy
import time
from types import MethodType
from typing import Any

import numpy as np


JOINT_VARIANTS = {"joint_on", "joint_off"}
ACTION_FIELDS = ("continuous_action", "discrete_action")
PLAN_ARRAY_FIELDS = (
    "running",
    "sat",
    "pressure",
    "recirc",
    "capacity",
    "discharge",
    "water_capacity",
    "damper",
    "heat_kw",
    "pump",
    "valve",
)


def _locate_joint_plant(policy: Any) -> tuple[Any, Any, type[Any], type[Any]]:
    try:
        core = policy._controller._controller.core
        plant = core.plant
    except AttributeError as exc:
        raise TypeError("joint_economizer policy does not expose its expected thermal core") from exc
    plant_type = type(plant)
    if plant_type.__name__ != "JointEconomizerPlant":
        raise TypeError(f"Expected JointEconomizerPlant, got {plant_type.__qualname__}")
    if len(plant_type.__mro__) < 2:
        raise TypeError("JointEconomizerPlant has no parent mapper")
    parent_type = plant_type.__mro__[1]
    if parent_type.__name__ != "FlowMixPlant":
        raise TypeError(f"Expected FlowMixPlant parent, got {parent_type.__qualname__}")
    if "map_intervals" not in plant_type.__dict__:
        raise TypeError("JointEconomizerPlant must define its mapper override")
    if not callable(getattr(parent_type, "map_intervals", None)):
        raise TypeError("FlowMixPlant must resolve a callable parent mapper")
    return core, plant, plant_type, parent_type


def make_joint_off(policy: Any) -> dict[str, Any]:
    """Replace only this plant instance's map_intervals with its FlowMix parent."""
    _, plant, plant_type, parent_type = _locate_joint_plant(policy)
    if "map_intervals" in plant.__dict__:
        raise RuntimeError("Plant mapper was already overridden before joint-off setup")
    parent_mapper = getattr(parent_type, "map_intervals")
    plant.map_intervals = MethodType(parent_mapper, plant)
    bound_mapper = plant.__dict__["map_intervals"]
    if bound_mapper.__self__ is not plant or bound_mapper.__func__ is not parent_mapper:
        raise RuntimeError("joint_off failed to bind the exact FlowMix parent mapper")
    return {
        "variant": "joint_off",
        "joint_economizer_enabled": False,
        "changed_instance_attribute": "map_intervals",
        "joint_class": plant_type.__qualname__,
        "parent_class": parent_type.__name__,
        "parent_class_qualname": parent_type.__qualname__,
        "active_mapper": f"{parent_mapper.__module__}.{parent_mapper.__qualname__}",
        "retained_flowmix_group": getattr(parent_type, "_group", None).__qualname__,
    }


def joint_on_provenance(policy: Any) -> dict[str, Any]:
    """Assert the default registry policy still uses the class's original joint method."""
    _, plant, plant_type, parent_type = _locate_joint_plant(policy)
    mapper = plant_type.__dict__["map_intervals"]
    active = plant.map_intervals
    if "map_intervals" in plant.__dict__ or active.__func__ is not mapper:
        raise RuntimeError("joint_on is not using the unmodified JointEconomizerPlant mapper")
    return {
        "variant": "joint_on",
        "joint_economizer_enabled": True,
        "changed_instance_attribute": None,
        "joint_class": plant_type.__qualname__,
        "parent_class": parent_type.__name__,
        "parent_class_qualname": parent_type.__qualname__,
        "active_mapper": f"{mapper.__module__}.{mapper.__qualname__}",
        "retained_flowmix_group": getattr(parent_type, "_group", None).__qualname__,
    }


def make_stateful_parity_sequence(
    observation: np.ndarray,
    metadata: dict[str, Any],
) -> list[np.ndarray]:
    """Create deterministic public-observation perturbations for a no-step parity check."""
    fields = metadata["observation_field_names"]
    normalization = metadata["observation_normalization_metadata"]["zone_air_temperature_sensor"]
    std = float(normalization["sample_std"])
    if not np.isfinite(std) or std <= 0:
        raise ValueError("Zone temperature normalization standard deviation must be finite and positive")
    indexes = [
        index for index, name in enumerate(fields)
        if name.endswith("_zone_air_temperature_sensor")
    ]
    if not indexes:
        raise ValueError("No zone air-temperature observations available for parity verification")
    sequence = []
    for delta_k in (0.0, 0.18, -0.12, 0.31, -0.24, 0.0):
        state = np.array(observation, dtype=float, copy=True)
        state[indexes] += delta_k / std
        if not np.isfinite(state).all():
            raise ValueError("Synthetic parity observation contains non-finite values")
        sequence.append(state)
    return sequence


def verify_joint_on_parity(
    policy_class: type[Any],
    metadata: dict[str, Any],
    action_spec: Any,
    observation_sequence: list[np.ndarray],
    validate_action,
) -> dict[str, Any]:
    """Compare two fresh registry instances over a stateful public-input sequence."""
    if not observation_sequence:
        raise ValueError("Parity verification requires at least one observation")
    candidate = policy_class(metadata, action_spec)
    reference = policy_class(metadata, action_spec)
    candidate_provenance = joint_on_provenance(candidate)
    reference_provenance = joint_on_provenance(reference)
    max_difference = 0.0
    for step, observation in enumerate(observation_sequence, start=1):
        candidate_action = validate_action(candidate.get_action(observation.copy()), action_spec)
        reference_action = validate_action(reference.get_action(observation.copy()), action_spec)
        for field in ACTION_FIELDS:
            left = candidate_action[field]
            right = reference_action[field]
            if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
                raise ValueError(f"Invalid parity action at sequence step {step}: {field}")
            difference = float(np.max(np.abs(left.astype(float) - right.astype(float)))) if left.size else 0.0
            max_difference = max(max_difference, difference)
            if not np.array_equal(left, right):
                raise AssertionError(
                    f"joint_on registry parity failed at sequence step {step} for {field}; "
                    f"max absolute difference={difference}"
                )
    return {
        "status": "passed",
        "observation_count": len(observation_sequence),
        "simulator_steps": 0,
        "reward_calls": 0,
        "uses_only_public_observation_sequence": True,
        "instances_reset_by_reconstruction": True,
        "max_action_absolute_difference": max_difference,
        "candidate_provenance": candidate_provenance,
        "reference_provenance": reference_provenance,
    }


class JointMapMonitor:
    """Count mapper decisions and compare joint output with FlowMix at identical inputs."""

    def __init__(self, policy: Any, variant: str):
        if variant not in JOINT_VARIANTS:
            raise ValueError(f"Unsupported joint variant {variant!r}")
        self.core, self.plant, self.joint_type, self.parent_type = _locate_joint_plant(policy)
        self.variant = variant
        if variant == "joint_off":
            self.provenance = make_joint_off(policy)
            self.mapper = getattr(self.parent_type, "map_intervals")
        else:
            self.provenance = joint_on_provenance(policy)
            self.mapper = self.joint_type.__dict__["map_intervals"]
        self.parent_mapper = getattr(self.parent_type, "map_intervals")
        self.totals = {
            "plant_mapper_calls": 0,
            "joint_map_calls": 0,
            "economizer_eligible_ahu_count": 0,
            "joint_optimizer_ahu_candidates": 0,
            "joint_candidate_evaluations": 0,
            "joint_selected_ahu_count": 0,
            "joint_fallback_ahu_count": 0,
            "joint_map_action_changed_continuous_dimensions": 0,
            "joint_map_action_changed_discrete_dimensions": 0,
            "joint_mapper_errors": 0,
            "mapper_logic_seconds": 0.0,
            "inference_instrumentation_seconds": 0.0,
            "counterfactual_diagnostic_seconds": 0.0,
        }
        self._step: dict[str, Any] | None = None
        self._original_instance_mapper = self.plant.__dict__.get("map_intervals")
        self._install()

    @staticmethod
    def _copy_arguments(arguments: tuple[Any, ...]) -> tuple[Any, ...]:
        return tuple(
            np.array(value, copy=True) if isinstance(value, np.ndarray) else copy.deepcopy(value)
            for value in arguments
        )

    @staticmethod
    def _copy_plan(plan: dict[str, Any]) -> dict[str, Any]:
        snapshot = {}
        for key in PLAN_ARRAY_FIELDS:
            if key in plan:
                value = plan[key]
                snapshot[key] = np.array(value, copy=True) if isinstance(value, np.ndarray) else copy.deepcopy(value)
        if "candidate_costs" in plan:
            snapshot["candidate_costs"] = copy.deepcopy(plan["candidate_costs"])
        return snapshot

    def _install(self) -> None:
        mapper = self.mapper

        def monitored_map(plant, *arguments, **kwargs):
            wrapper_started = time.perf_counter()
            captured_arguments = self._copy_arguments(arguments)
            eligible = [
                bool(np.any(np.asarray(arguments[5])[indexes] < 0))
                for indexes in plant.members
            ]
            pre_mapper_seconds = time.perf_counter() - wrapper_started
            mapper_started = time.perf_counter()
            try:
                plan = mapper(plant, *arguments, **kwargs)
            except Exception:
                self.totals["plant_mapper_calls"] += 1
                self.totals["joint_map_calls"] += int(self.variant == "joint_on")
                self.totals["joint_mapper_errors"] += 1
                self._step = {
                    "plant_mapper_calls": 1,
                    "joint_map_calls": int(self.variant == "joint_on"),
                    "economizer_eligible_ahu_count": sum(eligible),
                    "joint_optimizer_ahu_candidates": 0,
                    "joint_candidate_evaluations": 0,
                    "joint_selected_ahu_count": 0,
                    "joint_fallback_ahu_count": 0,
                    "joint_map_action_changed_continuous_dimensions": 0,
                    "joint_map_action_changed_discrete_dimensions": 0,
                    "joint_mapper_errors": 1,
                }
                raise
            mapper_seconds = time.perf_counter() - mapper_started
            plan_snapshot = self._copy_plan(plan)
            wrapper_seconds = time.perf_counter() - wrapper_started
            instrumentation_seconds = max(0.0, wrapper_seconds - mapper_seconds)
            self.totals["mapper_logic_seconds"] += mapper_seconds
            self.totals["inference_instrumentation_seconds"] += instrumentation_seconds
            eligible_count = sum(eligible)
            is_on = self.variant == "joint_on"
            self._step = {
                "plant_mapper_calls": 1,
                "joint_map_calls": int(is_on),
                "economizer_eligible_ahu_count": eligible_count,
                "joint_optimizer_ahu_candidates": eligible_count if is_on else 0,
                "joint_candidate_evaluations": 15 * eligible_count if is_on else 0,
                "joint_selected_ahu_count": 0,
                "joint_fallback_ahu_count": 0,
                "joint_map_action_changed_continuous_dimensions": 0,
                "joint_map_action_changed_discrete_dimensions": 0,
                "joint_mapper_errors": 0,
                "mapper_logic_seconds": mapper_seconds,
                "inference_instrumentation_seconds": instrumentation_seconds,
                "counterfactual_diagnostic_seconds": 0.0,
                "_arguments": captured_arguments,
                "_plan": plan_snapshot,
                "_eligible": eligible,
            }
            if self.variant == "joint_off":
                self._step["joint_fallback_ahu_count"] = 0
            return plan

        self.plant.map_intervals = MethodType(monitored_map, self.plant)

    def finish_step(self) -> dict[str, Any]:
        if self._step is None:
            raise RuntimeError("Expected one plant map_intervals call for this policy action")
        step = self._step
        self._step = None
        result = {key: value for key, value in step.items() if not key.startswith("_")}
        if step["plant_mapper_calls"] != 1:
            raise RuntimeError(
                f"Expected one plant mapper call, observed {step['plant_mapper_calls']}"
            )
        if self.variant == "joint_on":
            started = time.perf_counter()
            parent_plan = self.parent_mapper(self.plant, *step["_arguments"])
            joint_action = self.core.interface.encode(step["_plan"])
            parent_action = self.core.interface.encode(parent_plan)
            continuous_diff = np.abs(
                joint_action["continuous_action"].astype(float)
                - parent_action["continuous_action"].astype(float)
            ) > 1e-7
            discrete_diff = (
                joint_action["discrete_action"] != parent_action["discrete_action"]
            )
            result["joint_map_action_changed_continuous_dimensions"] = int(continuous_diff.sum())
            result["joint_map_action_changed_discrete_dimensions"] = int(discrete_diff.sum())
            base_costs = parent_plan["candidate_costs"]
            joint_costs = step["_plan"]["candidate_costs"]
            if len(base_costs) != len(joint_costs):
                raise ValueError("Joint mapper changed candidate-cost group count")
            selected = 0
            for index, (base, joint) in enumerate(zip(base_costs, joint_costs)):
                appended = len(joint) - len(base)
                if appended not in (0, 1):
                    raise ValueError(f"Unexpected joint candidate-cost append count for AHU {index}: {appended}")
                if appended:
                    selected += 1
            if selected > result["joint_optimizer_ahu_candidates"]:
                raise ValueError("Joint mapper selected more AHUs than it considered")
            result["joint_selected_ahu_count"] = selected
            result["joint_fallback_ahu_count"] = (
                result["joint_optimizer_ahu_candidates"] - selected
            )
            self.totals["joint_selected_ahu_count"] += selected
            self.totals["joint_fallback_ahu_count"] += result["joint_fallback_ahu_count"]
            self.totals["joint_map_action_changed_continuous_dimensions"] += result[
                "joint_map_action_changed_continuous_dimensions"
            ]
            self.totals["joint_map_action_changed_discrete_dimensions"] += result[
                "joint_map_action_changed_discrete_dimensions"
            ]
            diagnostic_seconds = time.perf_counter() - started
            result["counterfactual_diagnostic_seconds"] = diagnostic_seconds
            self.totals["counterfactual_diagnostic_seconds"] += diagnostic_seconds
        for key in (
            "plant_mapper_calls",
            "joint_map_calls",
            "economizer_eligible_ahu_count",
            "joint_optimizer_ahu_candidates",
            "joint_candidate_evaluations",
            "joint_mapper_errors",
        ):
            self.totals[key] += int(result[key])
        return result

    def totals_snapshot(self) -> dict[str, Any]:
        return dict(self.totals)

    def restore(self) -> None:
        if self._original_instance_mapper is None:
            self.plant.__dict__.pop("map_intervals", None)
        else:
            self.plant.map_intervals = self._original_instance_mapper

"""Isolated instance-local variants for strengthening evidence."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from types import MethodType
from typing import Any

import numpy as np

SUPPORTED_VARIANTS = (
    "default",
    "theta_frozen",
    "hourly_off",
    "latch_off",
    "adaptive_preheat_off",
    "cooling_adaptation_off",
    "heating_adaptation_off",
)


def locate_controller(policy: Any) -> Any:
    try:
        return policy._controller
    except AttributeError as exc:
        raise TypeError("Policy has no _controller implementation") from exc


def locate_core(policy: Any) -> tuple[Any, Any]:
    controller = locate_controller(policy)
    try:
        core = controller._controller.core
    except AttributeError as exc:
        raise TypeError("Policy does not expose the expected final thermal core") from exc
    try:
        model = core.adapter.model
    except AttributeError as exc:
        raise TypeError("Thermal core does not expose the adaptive model") from exc
    return core, model


def peel_base_prepare(core: Any) -> Any:
    """Find the ThermalControlCore.prepare closure before final policy wrappers."""
    current = core.prepare
    seen = set()
    while callable(current):
        marker = id(current)
        if marker in seen:
            break
        seen.add(marker)
        closure_vars = getattr(current, "__closure__", None)
        names = getattr(current, "__code__", None)
        if names is None:
            break
        free_names = names.co_freevars
        values = {}
        if closure_vars:
            values = dict(zip(free_names, (cell.cell_contents for cell in closure_vars)))
        parent = values.get("prepare")
        if callable(parent):
            current = parent
            continue
        return current
    raise RuntimeError("Cannot locate base ThermalControlCore.prepare")


class VariantMonitor:
    def __init__(self, variant: str, output: Path):
        self.variant = variant
        self.output = output
        self.output.mkdir(parents=True, exist_ok=True)
        self.started = time.perf_counter()
        self.eligibility = 0
        self.changed_zone_steps = 0
        self.changed_action_steps = 0
        self.shadow_correction_steps = 0
        self.mechanism_path = self.output / "mechanism_diagnostics.csv"
        self.stream = self.mechanism_path.open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(
            self.stream,
            fieldnames=(
                "step", "zone_id", "ahu_id", "eligibility", "shadow_correction",
                "applied_value", "preheat_trigger", "parent_request", "adaptive_request",
                "latch_entry", "latch_keep", "latch_state", "changed_zone_steps",
                "changed_action_steps",
            ),
            extrasaction="raise",
        )
        self.writer.writeheader()

    def close(self) -> None:
        self.stream.flush()
        self.stream.close()
        learning_stream = getattr(self, "learning_stream", None)
        if learning_stream is not None:
            learning_stream.flush()
            learning_stream.close()

    def snapshot(self) -> dict[str, Any]:
        self.stream.flush()
        return {
            "variant": self.variant,
            "eligibility": self.eligibility,
            "changed_zone_steps": self.changed_zone_steps,
            "changed_action_steps": self.changed_action_steps,
            "shadow_correction_steps": self.shadow_correction_steps,
            "monitor_lifetime_seconds": time.perf_counter() - self.started,
        }

    def write_step(self, step: int, zone_count: int, zone_ids: Any, ahu_ids: Any,
                   eligibility: np.ndarray, applied: np.ndarray,
                   latch_entry: np.ndarray | None = None,
                   latch_keep: np.ndarray | None = None,
                   latch_state: np.ndarray | None = None,
                   preheat_trigger: np.ndarray | None = None,
                   parent_request: np.ndarray | None = None,
                   adaptive_request: np.ndarray | None = None,
                   shadow_correction: np.ndarray | None = None) -> None:
        for index in range(zone_count):
            eligible = bool(eligibility[index]) if eligibility.size > index else False
            latch_e = bool(latch_entry[index]) if latch_entry is not None and latch_entry.size > index else False
            latch_k = bool(latch_keep[index]) if latch_keep is not None and latch_keep.size > index else False
            latch_s = bool(latch_state[index]) if latch_state is not None and latch_state.size > index else False
            preheat = bool(preheat_trigger[index]) if preheat_trigger is not None and preheat_trigger.size > index else False
            parent = float(parent_request[index]) if parent_request is not None and parent_request.size > index else 0.0
            adaptive = float(adaptive_request[index]) if adaptive_request is not None and adaptive_request.size > index else 0.0
            shadow = float(shadow_correction[index]) if shadow_correction is not None and shadow_correction.size > index else 0.0
            value = float(applied[index]) if applied.size > index else 0.0
            zone_id = zone_ids[index] if index < len(zone_ids) else str(index)
            ahu_id = ahu_ids[index] if index < len(ahu_ids) else ""
            self.writer.writerow({
                "step": step,
                "zone_id": zone_id,
                "ahu_id": ahu_id,
                "eligibility": eligible,
                "shadow_correction": shadow,
                "applied_value": value,
                "preheat_trigger": preheat,
                "parent_request": parent,
                "adaptive_request": adaptive,
                "latch_entry": latch_e,
                "latch_keep": latch_k,
                "latch_state": latch_s,
                "changed_zone_steps": int(np.count_nonzero(eligibility)),
                "changed_action_steps": 0,
            })
        self.stream.flush()


def install_theta_frozen(policy: Any, output: Path) -> tuple[VariantMonitor, dict[str, Any]]:
    core, model = locate_core(policy)
    original_fit = model.fit_transition
    prior_theta = np.array(model.theta, copy=True)
    trace = output / "learning_trace.csv"
    stream = trace.open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(
        stream,
        fieldnames=(
            "run_id", "scenario", "zone_id", "command_step", "issued_step", "target_step",
            "issued_timestamp", "target_timestamp", "forecast_pre_update",
            "measured_target", "valid_mask", "reject_reason", "theta_update_applied",
            "accepted_count", "theta_move_from_prior", "disturbance",
        ),
        extrasaction="raise",
    )
    writer.writeheader()
    stream.flush()

    state = {
        "prior_theta": prior_theta,
        "stream": stream,
        "writer": writer,
        "fit_calls": 0,
        "trace_timing_audited": False,
    }

    def frozen_fit(instance, features, measured_delta_k, disturbance_active):
        before = np.array(instance.theta, copy=True)
        cov_before = np.array(instance.cov, copy=True)
        accepted_before = np.array(instance.accepted_updates, copy=True)
        phi = np.asarray(features, dtype=float)
        delta = np.asarray(measured_delta_k, dtype=float)
        forecast = np.einsum("ij,ij->i", before, phi)
        valid = original_fit(features, measured_delta_k, disturbance_active)
        instance.theta[:] = before
        if not np.allclose(instance.theta, before, rtol=0.0, atol=1e-12):
            raise RuntimeError("Theta frozen failed to restore theta")
        for index in range(instance.n):
            valid_i = bool(valid[index])
            reject = "accepted_or_processed" if valid_i else "rejected_guard_or_inactive"
            state["fit_calls"] += 1
            writer.writerow({
                "run_id": output.name,
                "scenario": "",
                "zone_id": str(index),
                "command_step": getattr(core.adapter, "last_fit_command_step", None),
                "issued_step": -1,
                "target_step": -1,
                "issued_timestamp": "",
                "target_timestamp": "",
                "forecast_pre_update": float(forecast[index]),
                "measured_target": float(delta[index]),
                "valid_mask": valid_i,
                "reject_reason": reject,
                "theta_update_applied": False,
                "accepted_count": int(instance.accepted_updates[index]),
                "theta_move_from_prior": float(np.max(np.abs(instance.theta[index] - prior_theta[index]))),
                "disturbance": float(instance.disturbance[index]),
            })
        stream.flush()
        return valid

    model.fit_transition = MethodType(frozen_fit, model)
    monitor = VariantMonitor("theta_frozen", output)
    monitor.learning_stream = stream
    return monitor, state


def install_hourly_off(policy: Any, monitor: VariantMonitor) -> dict[str, Any]:
    return install_risk_prepare_variant(policy, monitor, "hourly_off")


def install_latch_off(policy: Any, monitor: VariantMonitor) -> dict[str, Any]:
    return install_risk_prepare_variant(policy, monitor, "latch_off")


def install_risk_prepare_variant(
    policy: Any,
    monitor: VariantMonitor,
    variant: str,
) -> dict[str, Any]:
    """Replace only the final risk/prepare pipeline with a variant-visible prepare."""
    core, model = locate_core(policy)
    inner = locate_controller(policy)._controller
    required = (
        "cool_margin", "heat_margin", "cool_latched", "heat_latched",
        "stable", "errors", "pending_forecasts", "hourly_surplus",
        "hourly_samples", "feedback_delivered", "feedback_queue",
    )
    missing = [name for name in required if not hasattr(inner, name)]
    if missing:
        raise TypeError(f"Final controller missing required latch/risk state: {missing}")

    base_prepare = peel_base_prepare(core)
    high_margin = 0.21
    low_margin = 0.23
    horizon = 2

    def corrected_prepare(obs, *, scheduled, occupied, disturbance_active):
        ctx = base_prepare(
            obs,
            scheduled=scheduled,
            occupied=occupied,
            disturbance_active=disturbance_active,
        )
        sensed = np.asarray(ctx["state"]["temperature"], dtype=float)
        current = np.asarray(ctx["current"], dtype=float)
        model_n = len(sensed)
        if model_n != model.n:
            raise RuntimeError("Prepare state zone count differs from thermal model")

        if inner.cool_margin is None:
            inner.cool_margin = np.full(model_n, high_margin)
            inner.stable = np.zeros(model_n, dtype=int)
            inner.cool_latched = np.zeros(model_n, dtype=bool)
            inner.heat_latched = np.zeros(model_n, dtype=bool)

        for due, prediction in list(inner.pending_forecasts):
            if due == inner.decisions and occupied:
                inner.errors.append(sensed - prediction)
                inner.errors = inner.errors[-48:]
        inner.pending_forecasts = [
            (due, prediction)
            for due, prediction in inner.pending_forecasts
            if due > inner.decisions
        ]

        low, high = core.interface.meta["comfort_temp_window"]
        inside = (
            (np.minimum(sensed, current) >= low + 0.1)
            & (np.maximum(sensed, current) <= high - 0.08)
        )
        inner.stable = np.where(inside & occupied, inner.stable + 1, 0)

        angle = np.arctan2(
            obs[inner.schedule.index["hod_sin_000"]],
            obs[inner.schedule.index["hod_cos_000"]],
        ) % (2 * np.pi)
        hour = round(float(angle * 24 / (2 * np.pi)) * 12) % 288 / 12

        cool_target = np.full(model_n, high_margin)
        cool_previous = np.array(inner.cool_latched, copy=True)
        cool_ready_default = np.zeros(model_n, dtype=bool)
        cool_ready_off = np.zeros(model_n, dtype=bool)
        cooling_window = occupied and hour >= inner.schedule.morning + 3
        if not cooling_window or len(inner.errors) < 24:
            inner.cool_latched[:] = False
        if cooling_window and len(inner.errors) >= 24:
            risk = np.maximum(
                0,
                np.quantile(np.asarray(inner.errors), 0.99, axis=0),
            )
            cool_entry = (inner.stable >= 12) & (model.accepted_updates >= 200)
            cool_safe = (
                (np.minimum(sensed, current) >= low + 0.02)
                & (np.maximum(sensed, current) <= high - 0.02)
            )
            if variant == "latch_off":
                cool_ready = cool_entry & cool_safe
                cool_ready_off = cool_ready.copy()
                cool_ready_default = (cool_previous | cool_entry) & cool_safe
            else:
                cool_ready = (cool_previous | cool_entry) & cool_safe
                cool_ready_default = cool_ready.copy()
            inner.cool_latched = cool_ready.copy()
            adaptive_cool_target = np.clip(risk + 0.04, 0.08, high_margin)
            cool_shadow = adaptive_cool_target.copy()
            if variant == "cooling_adaptation_off":
                cool_selected_target = np.full(model_n, high_margin)
            else:
                cool_selected_target = adaptive_cool_target
            cool_target[inner.cool_latched] = cool_selected_target[inner.cool_latched]
        else:
            cool_shadow = np.full(model_n, high_margin)

        if variant == "cooling_adaptation_off":
            selected_cool_margin = np.full(model_n, high_margin)
        else:
            selected_cool_margin = np.where(
                cool_target < inner.cool_margin,
                np.maximum(cool_target, inner.cool_margin - 0.02),
                cool_target,
            )
        inner.cool_margin = selected_cool_margin

        cool = (ctx["hi_kw"] < 0) & (inner.cool_margin < high_margin - 1e-10)
        if np.any(cool):
            outside = float(ctx["state"]["outside"].mean())
            free, _ = model.rollout(
                current, ctx["planning_mass"], outside, 0,
                scheduled, horizon,
            )
            unit, _ = model.rollout(
                current, ctx["planning_mass"], outside, 1,
                scheduled, horizon,
            )
            gain = np.maximum(unit - free, 0.0001)
            ctx["hi_kw"][cool] = np.minimum(
                0,
                ctx["hi_kw"][cool]
                + (high_margin - inner.cool_margin[cool]) / gain[cool],
            )

        heat_target = np.full(model_n, low_margin)
        heat_previous = np.array(inner.heat_latched, copy=True)
        heat_ready_default = np.zeros(model_n, dtype=bool)
        heat_ready_off = np.zeros(model_n, dtype=bool)
        heating_window = (
            occupied
            and inner.schedule.morning + 3 <= hour < inner.schedule.evening - 1
        )
        if not heating_window or len(inner.errors) < 24:
            inner.heat_latched[:] = False

        heat_shadow = np.full(model_n, low_margin)
        hourly_correction_raw = np.zeros(model_n)
        hourly_correction_applied = np.zeros(model_n)
        if heating_window and len(inner.errors) >= 24:
            risk = np.maximum(
                0,
                np.quantile(-np.asarray(inner.errors), 0.99, axis=0),
            )
            heat_entry = (
                (inner.stable >= 12)
                & (model.accepted_updates >= 200)
                & (np.minimum(current, sensed) >= low + 0.15)
            )
            heat_safe = (
                (np.minimum(current, sensed) >= low + 0.02)
                & (np.maximum(current, sensed) <= high - 0.02)
            )
            if variant == "latch_off":
                heat_ready = heat_entry & heat_safe
                heat_ready_off = heat_ready.copy()
                heat_ready_default = (heat_previous | heat_entry) & heat_safe
            else:
                heat_ready = (heat_previous | heat_entry) & heat_safe
                heat_ready_default = heat_ready.copy()
            inner.heat_latched = heat_ready.copy()

            adaptive_heat_target = np.clip(
                1.414 * risk + 0.04,
                0.08,
                0.30,
            )
            heat_shadow = adaptive_heat_target.copy()
            if variant == "heating_adaptation_off":
                selected_heat_target = np.full(model_n, low_margin)
            else:
                selected_heat_target = adaptive_heat_target
            heat_target[inner.heat_latched] = selected_heat_target[inner.heat_latched]

            slot = int(hour) % 24
            measured = sensed - low
            learn = (
                inner.heat_latched
                & inner.feedback_delivered
                & np.isfinite(measured)
            )
            first = learn & (inner.hourly_samples[slot] == 0)
            inner.hourly_surplus[slot, first] = measured[first]
            inner.hourly_surplus[slot, learn] += (
                0.186 * (measured[learn] - inner.hourly_surplus[slot, learn])
            )
            inner.hourly_samples[slot, learn] += 1

            eligible = (
                inner.heat_latched
                & (inner.hourly_samples[slot] >= 4)
                & (np.minimum(current, sensed) >= low + 0.12)
            )
            raw = np.clip(inner.hourly_surplus[slot] - 0.086, 0, 0.138)
            hourly_correction_raw = raw.copy()
            if variant == "hourly_off":
                applied = np.zeros(model_n)
            else:
                applied = np.where(eligible, raw, 0.0)
            hourly_correction_applied = applied
            before_hourly = heat_target.copy()
            heat_target[eligible] = np.maximum(
                0.08,
                before_hourly[eligible] - applied[eligible],
            )

        selected_heat_margin = np.where(
            heat_target < inner.heat_margin,
            np.maximum(heat_target, inner.heat_margin - 0.02),
            heat_target,
        )
        inner.heat_margin = selected_heat_margin

        heat = (
            (ctx["lo_kw"] > 0)
            & (np.abs(inner.heat_margin - low_margin) > 1e-10)
        )
        if np.any(heat):
            outside = float(ctx["state"]["outside"].mean())
            free, _ = model.rollout(
                current, ctx["planning_mass"], outside, 0,
                scheduled, horizon,
            )
            unit, _ = model.rollout(
                current, ctx["planning_mass"], outside, 1,
                scheduled, horizon,
            )
            gain = np.maximum(unit - free, 0.0001)
            ctx["lo_kw"][heat] = np.clip(
                ctx["lo_kw"][heat]
                + (inner.heat_margin[heat] - low_margin) / gain[heat],
                0,
                ctx["heating_capacity_kw"][heat],
            )
            ctx["hi_kw"] = np.maximum(ctx["hi_kw"], ctx["lo_kw"])

        eligibility = np.logical_or(inner.cool_latched, inner.heat_latched)
        monitor.eligibility += int(np.count_nonzero(eligibility))
        if variant == "hourly_off":
            changed_target = hourly_correction_raw > 1e-10
            applied_value = hourly_correction_applied
            shadow = hourly_correction_raw
        elif variant == "latch_off":
            changed_target = np.logical_xor(
                np.logical_or(cool_ready_default, heat_ready_default),
                np.logical_or(cool_ready_off, heat_ready_off),
            )
            applied_value = np.where(
                inner.heat_latched,
                inner.heat_margin,
                inner.cool_margin,
            )
            shadow = np.where(
                np.logical_or(cool_ready_default, heat_ready_default),
                np.where(inner.heat_latched, heat_shadow, cool_shadow),
                0.0,
            )
        elif variant == "cooling_adaptation_off":
            changed_target = np.abs(cool_shadow - inner.cool_margin) > 1e-10
            applied_value = inner.cool_margin
            shadow = cool_shadow
        elif variant == "heating_adaptation_off":
            changed_target = np.abs(heat_shadow - inner.heat_margin) > 1e-10
            applied_value = inner.heat_margin
            shadow = heat_shadow
        else:
            changed_target = np.zeros(model_n, dtype=bool)
            applied_value = inner.heat_margin
            shadow = heat_shadow

        changed_count = int(np.count_nonzero(changed_target))
        monitor.changed_zone_steps += changed_count
        zone_ids = tuple(getattr(core.interface, "vavs", ()))
        ahu_ids = tuple(getattr(core.interface, "ahus", ()))
        latch_entry = np.logical_or(
            np.asarray(inner.cool_latched, dtype=bool),
            np.asarray(inner.heat_latched, dtype=bool),
        )
        monitor.write_step(
            inner.decisions,
            model_n,
            zone_ids,
            ahu_ids,
            eligibility,
            applied_value,
            latch_entry=latch_entry,
            latch_keep=np.logical_or(
                np.asarray(inner.cool_latched, dtype=bool),
                np.asarray(inner.heat_latched, dtype=bool),
            ),
            latch_state=latch_entry,
            shadow_correction=shadow,
        )
        return ctx

    core.prepare = corrected_prepare
    monitor_patch = {
        "default": "validation_only.unmodified_risk_pipeline",
        "hourly_off": "DualRiskPolicy.dual_prepare.hourly_correction",
        "latch_off": "DualRiskPolicy.cool_heat_latch",
        "cooling_adaptation_off": "StateCoolingPolicy.fixed_cooling_margin",
        "heating_adaptation_off": "DualRiskPolicy.fixed_heating_target",
    }[variant]
    return {"patch": monitor_patch, "status": "installed"}


def install_adaptive_preheat_off(policy: Any, monitor: VariantMonitor | None = None) -> dict[str, Any]:
    controller = locate_controller(policy)
    try:
        inner = controller._controller
    except AttributeError as exc:
        raise TypeError("Cannot locate adaptive preheat implementation") from exc
    if not hasattr(inner, "optimal_start"):
        raise TypeError("Adaptive preheat optimal_start is not exposed")
    original = inner.optimal_start
    parent_request = 0.752
    state = {"triggers": 0, "adaptive_requests": 0, "parent_requests": 0}

    def off_optimal_start(self, context, clock):
        heating, cooling = original(context, clock)
        capacity = np.asarray(context["heating_capacity_kw"], dtype=float)
        adaptive_request = getattr(inner, "preheat_request", None)
        inner.preheat_request = np.clip(0.752 * capacity, 0.0, capacity)
        if monitor is not None:
            triggered = np.asarray(heating, dtype=bool)
            shadow = np.array(adaptive_request, copy=True)
            changed = triggered & (np.abs(shadow-inner.preheat_request)>1e-10)
            monitor.eligibility += int(triggered.sum())
            monitor.changed_zone_steps += int(changed.sum())
            monitor.write_step(
                getattr(inner, 'decisions', 0), len(capacity),
                tuple(inner.core.interface.vavs), (), triggered,
                inner.preheat_request, preheat_trigger=triggered,
                parent_request=inner.preheat_request, adaptive_request=shadow,
            )
        state["triggers"] += int(np.count_nonzero(heating))
        if heating.any():
            state["adaptive_requests"] += int(np.count_nonzero(
                np.asarray(adaptive_request) != np.asarray(inner.preheat_request)
            )) if adaptive_request is not None else 0
        state["parent_requests"] += int(np.count_nonzero(
            np.asarray(inner.preheat_request) != np.asarray(adaptive_request)
        )) if adaptive_request is not None else int(np.count_nonzero(heating))
        return heating, cooling

    inner.optimal_start = MethodType(off_optimal_start, inner)
    return {"patch": "AdaptivePreheatPolicy.optimal_start", "status": "installed", "state": state}


def install_cooling_adaptation_off(policy: Any, monitor: VariantMonitor) -> dict[str, Any]:
    return install_risk_prepare_variant(policy, monitor, "cooling_adaptation_off")


def install_heating_adaptation_off(policy: Any, monitor: VariantMonitor) -> dict[str, Any]:
    return install_risk_prepare_variant(policy, monitor, "heating_adaptation_off")


def apply_variant(policy: Any, variant: str, output: Path) -> dict[str, Any]:
    if variant not in SUPPORTED_VARIANTS:
        raise ValueError(f"Unsupported strengthening variant: {variant!r}")
    monitor = VariantMonitor(variant, output)
    if variant == "default":
        provenance = {"variant": variant, "patch_target": "none", "status": "unmodified"}
    elif variant == "theta_frozen":
        monitor, state = install_theta_frozen(policy, output)
        provenance = {"variant": variant, "patch_target": "ZoneThermalModel.fit_transition", "status": "installed", "state": state}
    elif variant == "hourly_off":
        provenance = {"variant": variant, **install_hourly_off(policy, monitor)}
    elif variant == "latch_off":
        provenance = {"variant": variant, **install_latch_off(policy, monitor)}
    elif variant == "adaptive_preheat_off":
        provenance = {"variant": variant, **install_adaptive_preheat_off(policy, monitor)}
    elif variant == "cooling_adaptation_off":
        provenance = {"variant": variant, **install_cooling_adaptation_off(policy, monitor)}
    elif variant == "heating_adaptation_off":
        provenance = {"variant": variant, **install_heating_adaptation_off(policy, monitor)}
    else:
        raise AssertionError("Variant dispatch missed")
    provenance["monitor"] = monitor
    return provenance

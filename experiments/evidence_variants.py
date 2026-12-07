"""Instance-local variants for the final evidence plan."""
from __future__ import annotations

import copy
import csv
import json
import time
from pathlib import Path
from types import MethodType
from typing import Any

import numpy as np


def locate_controller(policy: Any) -> Any:
    try:
        return policy._controller
    except AttributeError as exc:
        raise TypeError("Policy has no transfer-policy controller") from exc


def locate_joint(policy: Any) -> tuple[Any, Any]:
    controller = locate_controller(policy)
    try:
        core = controller._controller.core
        return core, core.adapter.model
    except AttributeError as exc:
        raise TypeError("Joint policy does not expose its thermal core/model") from exc


class ThetaFreezeMonitor:
    """Freeze theta while retaining covariance, disturbance and update bookkeeping."""

    def __init__(self, policy: Any, output_dir: Path):
        _, model = locate_joint(policy)
        if not hasattr(model, "fit_transition") or not hasattr(model, "theta"):
            raise TypeError("Joint policy model does not expose theta/fit_transition")
        self.model = model
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.output_dir / "learning_trace.csv"
        self.stream = self.path.open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(
            self.stream,
            fieldnames=(
                "fit_call", "issued_step", "target_step", "valid", "reject_reason",
                "theta_update_applied", "accepted_before", "accepted_after",
                "theta_before_json", "theta_after_json", "prior_snapshot_json",
                "covariance_before_json", "covariance_after_json",
                "disturbance_before_json", "disturbance_after_json",
                "phi_json", "measured_delta_json", "structural_forecast_json",
                "pending_fit_command_step",
            ),
            extrasaction="raise",
        )
        self.writer.writeheader()
        self.stream.flush()
        self.prior_theta = np.array(model.theta, copy=True)
        self.fit_call = 0
        self.instrumentation_seconds = 0.0
        self.original_fit = model.fit_transition

        def frozen_fit(instance, features, measured_delta_k, disturbance_active):
            started = time.perf_counter()
            before_theta = np.array(instance.theta, copy=True)
            before_cov = np.array(instance.cov, copy=True)
            before_disturbance = np.array(instance.disturbance, copy=True)
            before_accepted = np.array(instance.accepted_updates, copy=True)
            phi = np.asarray(features, dtype=float)
            delta = np.asarray(measured_delta_k, dtype=float)
            forecast = instance.theta @ phi.T
            forecast = np.diag(forecast) if forecast.shape == (instance.n, instance.n) else np.asarray(
                np.einsum("ij,ij->i", instance.theta, phi)
            )

            valid = self.original_fit(features, measured_delta_k, disturbance_active)
            instance.theta[:] = before_theta
            after_cov = np.array(instance.cov, copy=True)
            after_disturbance = np.array(instance.disturbance, copy=True)
            after_accepted = np.array(instance.accepted_updates, copy=True)

            if not np.allclose(instance.theta, before_theta, rtol=0.0, atol=1e-12):
                raise RuntimeError("Theta update occurred despite theta-frozen monitor")

            for index in range(instance.n):
                if not np.isfinite(phi[index]).all():
                    reject_reason = "nonfinite_feature"
                elif not np.isfinite(delta[index]):
                    reject_reason = "nonfinite_label"
                elif abs(delta[index]) >= 3:
                    reject_reason = "label_out_of_guard"
                else:
                    reject_reason = "rejected_guard_or_inactive"
                if bool(valid[index]):
                    reject_reason = "accepted_or_processed"
                self.fit_call += 1
                self.writer.writerow({
                    "fit_call": self.fit_call,
                    "issued_step": -1,
                    "target_step": -1,
                    "valid": bool(valid[index]),
                    "reject_reason": reject_reason,
                    "theta_update_applied": False,
                    "accepted_before": int(before_accepted[index]),
                    "accepted_after": int(after_accepted[index]),
                    "theta_before_json": json.dumps(before_theta[index].tolist()),
                    "theta_after_json": json.dumps(before_theta[index].tolist()),
                    "prior_snapshot_json": json.dumps(self.prior_theta[index].tolist()),
                    "covariance_before_json": json.dumps(before_cov[index].tolist()),
                    "covariance_after_json": json.dumps(after_cov[index].tolist()),
                    "disturbance_before_json": json.dumps(before_disturbance[index].tolist()),
                    "disturbance_after_json": json.dumps(after_disturbance[index].tolist()),
                    "phi_json": json.dumps(phi[index].tolist()),
                    "measured_delta_json": json.dumps(float(delta[index]) if np.ndim(delta) else delta.tolist()),
                    "structural_forecast_json": json.dumps(float(forecast[index]) if np.ndim(forecast) else float(forecast)),
                    "pending_fit_command_step": getattr(instance, "_ignored_pending_command_step", None),
                })
            self.stream.flush()
            self.instrumentation_seconds += time.perf_counter() - started
            return valid

        self.model.fit_transition = MethodType(frozen_fit, self.model)

    def close(self) -> None:
        self.stream.flush()
        self.stream.close()

    def snapshot(self) -> dict[str, Any]:
        self.stream.flush()
        return {
            "theta_frozen": True,
            "theta_max_move_from_prior": float(
                np.max(np.abs(np.asarray(self.model.theta) - self.prior_theta))
            ),
            "theta_equal_initial": bool(np.allclose(
                np.asarray(self.model.theta), self.prior_theta, rtol=0.0, atol=1e-12
            )),
            "instrumentation_seconds": self.instrumentation_seconds,
        }


def install_theta_frozen(policy: Any, output_dir: Path) -> ThetaFreezeMonitor:
    _, model = locate_joint(policy)
    return ThetaFreezeMonitor(policy, output_dir)


class LearningTraceMonitor:
    """Record the joint model's real RLS transitions without changing fit logic."""

    def __init__(self, policy: Any, output_dir: Path):
        _, model = locate_joint(policy)
        self.model = model
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.output_dir / "learning_trace.csv"
        self.stream = self.path.open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(
            self.stream,
            fieldnames=(
                "fit_call", "issued_step", "target_step", "valid", "reject_reason",
                "theta_update_applied", "accepted_before", "accepted_after",
                "theta_before_json", "theta_after_json", "prior_snapshot_json",
                "covariance_before_json", "covariance_after_json",
                "disturbance_before_json", "disturbance_after_json",
                "phi_json", "measured_delta_json", "structural_forecast_json",
                "pending_fit_command_step",
            ),
            extrasaction="raise",
        )
        self.writer.writeheader()
        self.stream.flush()
        self.prior_theta = np.array(model.theta, copy=True)
        self.fit_call = 0
        self.instrumentation_seconds = 0.0
        self.original_fit = model.fit_transition

        def monitored_fit(instance, features, measured_delta_k, disturbance_active):
            started = time.perf_counter()
            before_theta = np.array(instance.theta, copy=True)
            before_cov = np.array(instance.cov, copy=True)
            before_disturbance = np.array(instance.disturbance, copy=True)
            before_accepted = np.array(instance.accepted_updates, copy=True)
            phi = np.asarray(features, dtype=float)
            delta = np.asarray(measured_delta_k, dtype=float)
            forecast = np.einsum("ij,ij->i", before_theta, phi)
            valid = self.original_fit(features, measured_delta_k, disturbance_active)
            after_theta = np.array(instance.theta, copy=True)
            after_cov = np.array(instance.cov, copy=True)
            after_disturbance = np.array(instance.disturbance, copy=True)
            after_accepted = np.array(instance.accepted_updates, copy=True)
            for index in range(instance.n):
                if not np.isfinite(phi[index]).all():
                    reject_reason = "nonfinite_feature"
                elif not np.isfinite(delta[index]):
                    reject_reason = "nonfinite_label"
                elif abs(delta[index]) >= 3:
                    reject_reason = "label_out_of_guard"
                else:
                    reject_reason = "rejected_guard_or_inactive"
                if bool(valid[index]):
                    reject_reason = "accepted_or_processed"
                changed = not np.allclose(
                    before_theta[index], after_theta[index], rtol=0.0, atol=1e-12
                )
                self.fit_call += 1
                self.writer.writerow({
                    "fit_call": self.fit_call,
                    "issued_step": -1,
                    "target_step": -1,
                    "valid": bool(valid[index]),
                    "reject_reason": reject_reason,
                    "theta_update_applied": changed,
                    "accepted_before": int(before_accepted[index]),
                    "accepted_after": int(after_accepted[index]),
                    "theta_before_json": json.dumps(before_theta[index].tolist()),
                    "theta_after_json": json.dumps(after_theta[index].tolist()),
                    "prior_snapshot_json": json.dumps(self.prior_theta[index].tolist()),
                    "covariance_before_json": json.dumps(before_cov[index].tolist()),
                    "covariance_after_json": json.dumps(after_cov[index].tolist()),
                    "disturbance_before_json": json.dumps(before_disturbance[index].tolist()),
                    "disturbance_after_json": json.dumps(after_disturbance[index].tolist()),
                    "phi_json": json.dumps(phi[index].tolist()),
                    "measured_delta_json": json.dumps(float(delta[index]) if np.ndim(delta) else delta.tolist()),
                    "structural_forecast_json": json.dumps(float(forecast[index]) if np.ndim(forecast) else float(forecast)),
                    "pending_fit_command_step": getattr(instance, "_ignored_pending_command_step", None),
                })
            self.stream.flush()
            self.instrumentation_seconds += time.perf_counter() - started
            return valid

        self.model.fit_transition = MethodType(monitored_fit, self.model)

    def close(self) -> None:
        self.stream.flush()
        self.stream.close()

    def snapshot(self) -> dict[str, Any]:
        self.stream.flush()
        return {
            "theta_frozen": False,
            "theta_max_move_from_prior": float(
                np.max(np.abs(np.asarray(self.model.theta) - self.prior_theta))
            ),
            "theta_equal_initial": bool(np.allclose(
                np.asarray(self.model.theta), self.prior_theta, rtol=0.0, atol=1e-12
            )),
            "instrumentation_seconds": self.instrumentation_seconds,
        }


def install_learning_trace(policy: Any, output_dir: Path) -> LearningTraceMonitor:
    _, model = locate_joint(policy)
    return LearningTraceMonitor(policy, output_dir)

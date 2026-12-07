"""Run one frozen-plan remaining-evidence attempt."""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import gin
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import smart_buildings.evaluate as ev  # noqa: E402
from evaluate_submitted import (  # noqa: E402
    DIAGNOSTIC_FIELDS,
    REWARD_FIELDS,
    _write_batch,
    atomic_json,
    config_start_timestamp,
    observation_diagnostics,
    reward_row,
)
from remaining_evidence_support import SUPPORTED_VARIANTS, apply_variant  # noqa: E402


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_environment(config: Path, occupancy_seed: int | None) -> tuple[Any, int, int]:
    gin.clear_config()
    with gin.unlock_config():
        gin.parse_config_file(str(config))
        if occupancy_seed is not None:
            gin.bind_parameter(
                "randomized_occupancy/RandomizedArrivalDepartureOccupancy.seed",
                occupancy_seed,
            )
    try:
        effective_occupancy = int(gin.query_parameter(
            "randomized_occupancy/RandomizedArrivalDepartureOccupancy.seed"
        ))
    except (ValueError, AttributeError) as exc:
        raise RuntimeError("Cannot verify occupancy seed") from exc
    try:
        effective_convection = int(gin.query_parameter(
            "StochasticConvectionSimulator.seed"
        ))
    except (ValueError, AttributeError) as exc:
        raise RuntimeError("Cannot verify convection seed") from exc
    env = ev.hybrid_action_environment.HybridActionEnvironment()
    return env, effective_occupancy, effective_convection


def validate_action(raw: Any, action_spec: Any) -> dict[str, np.ndarray]:
    if not isinstance(raw, dict) or "continuous_action" not in raw or "discrete_action" not in raw:
        raise ValueError("Policy action must contain continuous_action and discrete_action")
    continuous = np.asarray(raw["continuous_action"], dtype=np.float64)
    discrete = np.asarray(raw["discrete_action"], dtype=np.float64)
    if not np.isfinite(continuous).all() or not np.isfinite(discrete).all():
        raise ValueError("Policy emitted a non-finite action")
    if not np.equal(discrete, np.rint(discrete)).all() or not np.isin(discrete, (0, 1)).all():
        raise ValueError("Discrete action is outside the binary HVAC contract")
    action = ev.validate_action(raw, action_spec)
    if not np.isfinite(action["continuous_action"]).all():
        raise ValueError("Validated continuous action contains non-finite values")
    low = np.asarray(action_spec["continuous_action"].low, dtype=np.float32)
    high = np.asarray(action_spec["continuous_action"].high, dtype=np.float32)
    if np.any(action["continuous_action"] < low) or np.any(action["continuous_action"] > high):
        raise ValueError("Continuous action is outside action bounds")
    return action


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stage", choices=("T1", "T3", "T4a", "T4b", "SMOKE"), required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--process-seed", type=int, required=True)
    parser.add_argument("--occupancy-seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--progress-interval", type=int, default=72)
    args = parser.parse_args()

    if args.variant not in SUPPORTED_VARIANTS:
        raise ValueError(f"Unsupported strengthening variant: {args.variant!r}")
    if args.method not in ev.POLICY_MAP:
        raise ValueError("Unknown method")
    if args.variant == "theta_frozen" and args.method != "joint_economizer":
        raise ValueError("theta_frozen only applies to final policy")

    output = args.output.resolve()
    if output.exists() and any(
        path.name not in {"protocol.json", "stdout.log", "stderr.log"}
        for path in output.iterdir()
    ):
        raise FileExistsError(f"Attempt directory already contains artifacts: {output}")
    output.mkdir(parents=True, exist_ok=True)

    random.seed(args.process_seed)
    np.random.seed(args.process_seed)
    started = time.perf_counter()
    completed = 0
    env = None
    provenance = None
    reward_stream = (output / "reward_components.csv").open("w", newline="", encoding="utf-8")
    diagnostic_stream = (output / "diagnostics.csv").open("w", newline="", encoding="utf-8")
    reward_writer = csv.DictWriter(reward_stream, fieldnames=REWARD_FIELDS, extrasaction="raise")
    diagnostic_writer = csv.DictWriter(diagnostic_stream, fieldnames=DIAGNOSTIC_FIELDS, extrasaction="raise")
    reward_writer.writeheader()
    diagnostic_writer.writeheader()
    reward_stream.flush()
    diagnostic_stream.flush()

    reward_buffer: list[dict[str, Any]] = []
    diagnostic_buffer: list[dict[str, Any]] = []
    action_buffer: list[dict[str, Any]] = []
    action_stream = None
    action_writer = None
    environment_seconds = policy_init_seconds = policy_seconds = rollout_seconds = 0.0
    end_reason = "not_started"
    last_timestamp = ""

    def progress(status: str, **extra: Any) -> None:
        atomic_json(output / "progress.json", {
            "method": args.method,
            "variant": args.variant,
            "scenario": args.scenario,
            "status": status,
            "completed_steps": completed,
            "requested_steps": args.steps,
            "elapsed_seconds": time.perf_counter() - started,
            "last_update": utc_now(),
            **extra,
        })

    try:
        tick = time.perf_counter()
        env, effective_occupancy, effective_convection = load_environment(
            args.config.resolve(), args.occupancy_seed
        )
        env.metrics_path = None
        environment_seconds = time.perf_counter() - tick
        progress("running", phase="environment_creation",
                 effective_occupancy_seed=effective_occupancy,
                 effective_convection_seed=effective_convection)

        metadata = ev.create_building_meta_data(env, args.config.resolve().parent)
        metadata["occupancy_normalization_constant"] = env.occupancy_normalization_constant
        action_names = list(getattr(env, "action_names", getattr(env, "_action_names", ()) ))
        from smart_buildings.smart_control.environment.hybrid_action_environment import is_discrete_action
        continuous_names = [name for name in action_names if not is_discrete_action(name)]
        discrete_names = [name for name in action_names if is_discrete_action(name)]
        action_fields = (
            ["step", "timestamp"]
            + [f"continuous_{name}" for name in continuous_names]
            + [f"discrete_{name}" for name in discrete_names]
        )
        action_path = output / "action_trace.csv"
        action_stream = action_path.open("w", newline="", encoding="utf-8")
        action_writer = csv.DictWriter(
            action_stream,
            fieldnames=action_fields,
            extrasaction="raise",
        )
        action_writer.writeheader()
        action_stream.flush()

        tick = time.perf_counter()
        policy = ev.POLICY_MAP[args.method](metadata, env.action_spec())
        provenance = None
        policy_init_seconds = time.perf_counter() - tick

        weights = (
            float(env.reward_function._productivity_weight),
            float(env.reward_function._energy_cost_weight),
            float(env.reward_function._carbon_emission_weight),
        )
        configured_start = config_start_timestamp(args.config.resolve())
        actual_initial = str(env.building.current_timestamp)
        if actual_initial[:16] != configured_start[:16]:
            raise RuntimeError("Environment start differs from scenario config timestamp")

        observation, _ = env.reset()
        tick = time.perf_counter()
        warm_action = validate_action(policy.get_action(observation), env.action_spec())
        policy_seconds += time.perf_counter() - tick
        if provenance is None:
            provenance = apply_variant(policy, args.variant, output)
        pending_first_action = warm_action
        capture = {"count": 0, "response": None}
        original_reward = env.get_reward_info_and_response

        def capture_reward_once():
            result = original_reward()
            capture["count"] += 1
            capture["response"] = result[1]
            return result

        env.get_reward_info_and_response = capture_reward_once
        progress("running", phase="rollout")
        terminated = truncated = False
        for index in range(args.steps):
            pre_timestamp = str(env.building.current_timestamp)
            if index == 0:
                action = pending_first_action
            else:
                tick = time.perf_counter()
                raw_action = policy.get_action(observation)
                policy_seconds += time.perf_counter() - tick
                action = validate_action(raw_action, env.action_spec())
            diagnostic = observation_diagnostics(
                observation, metadata, action,
                continuous_names, discrete_names,
                index + 1, pre_timestamp,
            )
            action_row = {"step": index + 1, "timestamp": pre_timestamp}
            for position, name in enumerate(continuous_names):
                action_row[f"continuous_{name}"] = float(action["continuous_action"][position])
            for position, name in enumerate(discrete_names):
                action_row[f"discrete_{name}"] = int(action["discrete_action"][position])
            action_buffer.append(action_row)
            before_capture = capture["count"]
            tick = time.perf_counter()
            next_observation, reward, terminated, truncated, _ = env.step(action)
            rollout_seconds += time.perf_counter() - tick
            if capture["count"] != before_capture + 1:
                raise RuntimeError("env.step did not compute exactly one reward response")
            response = capture["response"]
            post_timestamp = str(env.building.current_timestamp)
            diagnostic["next_timestamp"] = post_timestamp
            reward_buffer.append(reward_row(index + 1, post_timestamp, float(reward), response, weights))
            diagnostic_buffer.append(diagnostic)
            completed += 1
            observation = next_observation
            last_timestamp = post_timestamp
            if completed % args.progress_interval == 0:
                _write_batch(reward_writer, reward_stream, reward_buffer)
                _write_batch(diagnostic_writer, diagnostic_stream, diagnostic_buffer)
                action_writer.writerows(action_buffer)
                action_stream.flush()
                action_buffer.clear()
                progress("running", phase="rollout", last_timestamp=last_timestamp)
            if terminated or truncated:
                end_reason = "terminated" if terminated else "truncated"
                break
        else:
            end_reason = "requested_steps_reached"

        _write_batch(reward_writer, reward_stream, reward_buffer)
        _write_batch(diagnostic_writer, diagnostic_stream, diagnostic_buffer)
        action_writer.writerows(action_buffer)
        action_stream.flush()
        action_buffer.clear()
        reward_stream.flush()
        diagnostic_stream.flush()
        import pandas as pd
        frame = pd.read_csv(output / "reward_components.csv")
        if len(frame) != completed or frame.isna().any().any():
            raise RuntimeError("Reward output row count or finite-value validation failed")
        complete = completed == args.steps
        status = "complete" if complete else "incomplete"

        monitor_data = provenance.get("monitor").snapshot() if provenance and provenance.get("monitor") else {}
        summary = {
            "status": status,
            "method": args.method,
            "variant": args.variant,
            "scenario": args.scenario,
            "steps": completed,
            "requested_steps": args.steps,
            "total_reward": float(frame["agent_reward"].sum()) if completed else None,
            "mean_reward": float(frame["agent_reward"].mean()) if completed else None,
            "loss": float(frame["loss"].mean()) if completed else None,
            "comfort_loss": float(frame["comfort_loss"].mean()) if completed else None,
            "energy_loss": float(frame["energy_loss"].mean()) if completed else None,
            "carbon_loss": float(frame["carbon_loss"].mean()) if completed else None,
            "first_timestamp": str(frame["timestamp"].iloc[0]) if completed else None,
            "last_timestamp": str(frame["timestamp"].iloc[-1]) if completed else None,
            "end_reason": end_reason,
            "process_seed": args.process_seed,
            "requested_occupancy_seed": args.occupancy_seed,
            "effective_occupancy_seed": effective_occupancy,
            "effective_convection_seed": effective_convection,
            "runtime_seconds": {
                "environment_creation": environment_seconds,
                "policy_initialization": policy_init_seconds,
                "policy_inference_total": policy_seconds,
                "env_step_total": rollout_seconds,
                "whole_run": time.perf_counter() - started,
            },
            "mechanism": monitor_data,
            "reward_decomposition_validated": True,
            "trace_timing_audited": False,
        }
        atomic_json(output / "summary.json", summary)
        progress(status, phase="finished", end_reason=end_reason)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return 0 if status == "complete" else 2
    except Exception as exc:
        _write_batch(reward_writer, reward_stream, reward_buffer)
        _write_batch(diagnostic_writer, diagnostic_stream, diagnostic_buffer)
        if action_writer is not None:
            action_writer.writerows(action_buffer)
            action_stream.flush()
        error = {
            "status": "error",
            "method": args.method,
            "variant": args.variant,
            "scenario": args.scenario,
            "completed_steps": completed,
            "requested_steps": args.steps,
            "error": repr(exc),
            "runtime_seconds": {"whole_run": time.perf_counter() - started},
        }
        atomic_json(output / "summary.json", error)
        progress("error", phase="finished", error=repr(exc))
        raise
    finally:
        if provenance and provenance.get("monitor"):
            provenance["monitor"].close()
        if env is not None:
            env.close()
        reward_stream.close()
        diagnostic_stream.close()
        if action_stream is not None:
            action_stream.close()


if __name__ == "__main__":
    raise SystemExit(main())

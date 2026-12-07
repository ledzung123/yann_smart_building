"""Run one final-evidence rollout without changing policy or simulator defaults."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
from evidence_variants import install_learning_trace, install_theta_frozen  # noqa: E402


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
    low = np.asarray(action_spec["continuous_action"].low, dtype=np.float32)
    high = np.asarray(action_spec["continuous_action"].high, dtype=np.float32)
    if np.any(action["continuous_action"] < low) or np.any(action["continuous_action"] > high):
        raise ValueError("Continuous action is outside the simulator action space")
    return action


def construct_policy(method: str, variant: str, metadata: dict[str, Any], action_spec: Any, output: Path):
    cls = ev.POLICY_MAP.get(method)
    if cls is None:
        raise ValueError(f"Method {method!r} is not registered in POLICY_MAP")
    policy = cls(metadata, action_spec)
    return policy, None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--progress-interval", type=int, default=72)
    args = parser.parse_args()

    config = args.config.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    reward_path = output / "reward_components.csv"
    diagnostic_path = output / "diagnostics.csv"
    reward_stream = reward_path.open("w", newline="", encoding="utf-8")
    diagnostic_stream = diagnostic_path.open("w", newline="", encoding="utf-8")
    reward_writer = csv.DictWriter(reward_stream, fieldnames=REWARD_FIELDS, extrasaction="raise")
    diagnostic_writer = csv.DictWriter(diagnostic_stream, fieldnames=DIAGNOSTIC_FIELDS, extrasaction="raise")
    reward_writer.writeheader()
    diagnostic_writer.writeheader()
    reward_stream.flush()
    diagnostic_stream.flush()

    random.seed(args.seed)
    np.random.seed(args.seed)
    env = None
    monitor = None
    completed = 0
    environment_seconds = policy_init_seconds = policy_seconds = rollout_seconds = 0.0
    reward_buffer: list[dict[str, Any]] = []
    diagnostic_buffer: list[dict[str, Any]] = []
    end_reason = "unknown"
    started = time.perf_counter()

    def progress(status: str, **extra: Any) -> None:
        value = {
            "method": args.method,
            "variant": args.variant,
            "scenario": args.scenario,
            "status": status,
            "completed_steps": completed,
            "requested_steps": args.steps,
            "elapsed_seconds": time.perf_counter() - started,
            "last_update": datetime.now(timezone.utc).isoformat(),
            **extra,
        }
        atomic_json(output / "progress.json", value)

    try:
        tick = time.perf_counter()
        env = ev.load_hybrid_environment(config)
        env.metrics_path = None
        environment_seconds = time.perf_counter() - tick

        metadata = ev.create_building_meta_data(env, config.parent)
        metadata["occupancy_normalization_constant"] = env.occupancy_normalization_constant
        action_names = list(getattr(env, "action_names", getattr(env, "_action_names", ())))
        from smart_buildings.smart_control.environment.hybrid_action_environment import is_discrete_action
        continuous_names = [name for name in action_names if not is_discrete_action(name)]
        discrete_names = [name for name in action_names if is_discrete_action(name)]

        tick = time.perf_counter()
        policy, monitor = construct_policy(args.method, args.variant, metadata, env.action_spec(), output)
        policy_init_seconds = time.perf_counter() - tick

        weights = (
            float(env.reward_function._productivity_weight),
            float(env.reward_function._energy_cost_weight),
            float(env.reward_function._carbon_emission_weight),
        )
        configured_start = config_start_timestamp(config)
        actual_initial_timestamp = str(env.building.current_timestamp)
        if actual_initial_timestamp[:16] != configured_start[:16]:
            raise RuntimeError("Environment start differs from scenario config default")

        observation, _ = env.reset()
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
        last_timestamp = actual_initial_timestamp
        for index in range(args.steps):
            pre_timestamp = str(env.building.current_timestamp)
            tick = time.perf_counter()
            raw_action = policy.get_action(observation)
            policy_seconds += time.perf_counter() - tick
            if monitor is None and args.method == "joint_economizer" and args.variant == "theta_frozen":
                monitor = install_theta_frozen(policy, output)
            if monitor is None and args.method == "joint_economizer" and args.variant == "default":
                monitor = install_learning_trace(policy, output)
            action = validate_action(raw_action, env.action_spec())
            diagnostic = observation_diagnostics(
                observation,
                metadata,
                action,
                continuous_names,
                discrete_names,
                index + 1,
                pre_timestamp,
            )
            before_capture = capture["count"]
            tick = time.perf_counter()
            next_observation, reward, terminated, truncated, _ = env.step(action)
            rollout_seconds += time.perf_counter() - tick
            if capture["count"] != before_capture + 1:
                raise RuntimeError("env.step did not compute exactly one reward response")
            response = capture["response"]
            reward_timestamp = str(env.building.current_timestamp)
            diagnostic["next_timestamp"] = reward_timestamp
            reward_buffer.append(reward_row(index + 1, reward_timestamp, float(reward), response, weights))
            diagnostic_buffer.append(diagnostic)
            completed += 1
            observation = next_observation
            last_timestamp = reward_timestamp
            if completed % args.progress_interval == 0:
                _write_batch(reward_writer, reward_stream, reward_buffer)
                _write_batch(diagnostic_writer, diagnostic_stream, diagnostic_buffer)
                progress("running", phase="rollout", last_reward_timestamp=last_timestamp)
            if terminated or truncated:
                end_reason = "terminated" if terminated else "truncated"
                break
        else:
            end_reason = "requested_steps_reached"

        _write_batch(reward_writer, reward_stream, reward_buffer)
        _write_batch(diagnostic_writer, diagnostic_stream, diagnostic_buffer)
        complete = completed == args.steps
        status = "complete" if complete and not (terminated or truncated) else ("complete" if complete else "incomplete")
        reward_stream.flush()
        diagnostic_stream.flush()
        import pandas as pd
        frame = pd.read_csv(reward_path)
        if len(frame) != completed or frame.isna().any().any():
            raise RuntimeError("Reward output row count or finite-value validation failed")

        monitor_data = monitor.snapshot() if monitor is not None else None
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
            "default_start_timestamp": configured_start,
            "actual_start_timestamp": actual_initial_timestamp,
            "end_reason": end_reason,
            "runtime_seconds": {
                "environment_creation": environment_seconds,
                "policy_initialization": policy_init_seconds,
                "policy_inference_total": policy_seconds,
                "rollout_total": rollout_seconds,
                "whole_run": time.perf_counter() - started,
                "learning_instrumentation": monitor_data["instrumentation_seconds"] if monitor_data else 0.0,
            },
            "learning_trace": monitor_data,
            "reward_decomposition_validated": True,
            "kaggle_score": None,
        }
        atomic_json(output / "summary.json", summary)
        progress(status, phase="finished", end_reason=end_reason)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return 0 if status == "complete" else 2
    except Exception as exc:
        _write_batch(reward_writer, reward_stream, reward_buffer)
        _write_batch(diagnostic_writer, diagnostic_stream, diagnostic_buffer)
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
        if monitor is not None:
            monitor.close()
        if env is not None:
            env.close()
        reward_stream.close()
        diagnostic_stream.close()


if __name__ == "__main__":
    raise SystemExit(main())

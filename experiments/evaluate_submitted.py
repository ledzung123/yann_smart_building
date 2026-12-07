"""Run one registered TransferPolicy method with crash-tolerant local evidence.

This is a local simulator experiment, not a Kaggle gateway or leaderboard score.
The reward response is captured from the single reward computation performed by
env.step; diagnostics use the observation immediately before the action.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import sys
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from notebook_tools import load_policy
from report_common import (
    POLICY_PATH,
    config_start_timestamp,
    make_run_protocol,
)

REWARD_FIELDS = (
    "step",
    "timestamp",
    "agent_reward",
    "productivity_reward",
    "electricity_energy_cost",
    "natural_gas_energy_cost",
    "carbon_emitted",
    "normalized_productivity_regret",
    "normalized_energy_cost",
    "normalized_carbon_emission",
    "total_occupancy",
    "comfort_loss",
    "energy_loss",
    "carbon_loss",
    "loss",
)
DIAGNOSTIC_FIELDS = (
    "step",
    "phase",
    "timestamp",
    "next_timestamp",
    "zone_ids_json",
    "zone_temperature_sensor_k_json",
    "comfort_low_sensor_k_json",
    "comfort_high_sensor_k_json",
    "mean_zone_temperature_sensor_k",
    "min_zone_temperature_sensor_k",
    "max_zone_temperature_sensor_k",
    "mean_comfort_low_sensor_k",
    "mean_comfort_high_sensor_k",
    "continuous_action_normalized_json",
    "discrete_action_json",
)


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def select_method(policy_path: Path, method: str, metadata: dict[str, Any], action_spec: Any):
    """Load exactly the requested method; never fall back to a default method."""
    sys.path.insert(0, str(ROOT))
    from smart_buildings.baselines.transfer_policy import METHODS

    if method not in METHODS:
        raise ValueError(f"Unknown --method {method!r}; choose one of {tuple(METHODS)}")
    if policy_path.resolve() != POLICY_PATH.resolve():
        raise ValueError(
            "--method currently selects methods from smart_buildings/baselines/transfer_policy.py; "
            f"unsupported policy module: {policy_path}"
        )
    policy_class = load_policy(policy_path)
    policy = policy_class(metadata, action_spec, method=method)
    actual = getattr(policy, "method", None)
    if actual != method:
        raise RuntimeError(f"Requested method {method!r}, but instantiated {actual!r}")
    return policy


def _native_observation_value(
    observation: np.ndarray,
    field_index: int,
    measurement: str,
    normalization: dict[str, dict[str, float]],
) -> float:
    value = float(observation[field_index])
    norm = normalization.get(measurement)
    if norm is not None:
        value = value * float(norm["sample_std"]) + float(norm["sample_mean"])
    if not np.isfinite(value):
        raise ValueError(f"Non-finite observation value for {measurement}")
    return value


def observation_diagnostics(
    observation: np.ndarray,
    metadata: dict[str, Any],
    action: dict[str, np.ndarray],
    continuous_action_names: list[str],
    discrete_action_names: list[str],
    step: int,
    timestamp: str,
) -> dict[str, Any]:
    """Record pre-action sensor values, observed comfort setpoints, and action."""
    fields = metadata["observation_field_names"]
    field_indices = {name: index for index, name in enumerate(fields)}
    normalization = metadata["observation_normalization_metadata"]
    temp_suffix = "_zone_air_temperature_sensor"
    zone_ids = sorted(
        name[: -len(temp_suffix)]
        for name in fields
        if name.endswith(temp_suffix)
    )
    if not zone_ids:
        raise ValueError("No zone air-temperature sensor fields found in observation metadata")
    temperatures = []
    lows = []
    highs = []
    for zone_id in zone_ids:
        temp_field = f"{zone_id}_zone_air_temperature_sensor"
        low_field = f"{zone_id}_zone_air_heating_temperature_setpoint_sensor"
        high_field = f"{zone_id}_zone_air_cooling_temperature_setpoint_sensor"
        if temp_field not in field_indices:
            raise ValueError(f"Missing observation field {temp_field}")
        temperatures.append(
            _native_observation_value(
                observation, field_indices[temp_field], "zone_air_temperature_sensor", normalization
            )
        )
        low = (
            _native_observation_value(
                observation, field_indices[low_field],
                "zone_air_heating_temperature_setpoint_sensor", normalization
            )
            if low_field in field_indices else None
        )
        high = (
            _native_observation_value(
                observation, field_indices[high_field],
                "zone_air_cooling_temperature_setpoint_sensor", normalization
            )
            if high_field in field_indices else None
        )
        lows.append(low)
        highs.append(high)
    if len(continuous_action_names) != len(action["continuous_action"]):
        raise ValueError("Continuous action names do not match the action vector")
    if len(discrete_action_names) != len(action["discrete_action"]):
        raise ValueError("Discrete action names do not match the action vector")
    return {
        "step": step,
        "phase": "pre_action_observation",
        "timestamp": timestamp,
        "next_timestamp": "",
        "zone_ids_json": json.dumps(zone_ids, separators=(",", ":")),
        "zone_temperature_sensor_k_json": json.dumps(temperatures, separators=(",", ":")),
        "comfort_low_sensor_k_json": json.dumps(lows, separators=(",", ":")),
        "comfort_high_sensor_k_json": json.dumps(highs, separators=(",", ":")),
        "mean_zone_temperature_sensor_k": float(np.mean(temperatures)),
        "min_zone_temperature_sensor_k": float(np.min(temperatures)),
        "max_zone_temperature_sensor_k": float(np.max(temperatures)),
        "mean_comfort_low_sensor_k": (
            float(np.mean([x for x in lows if x is not None]))
            if any(x is not None for x in lows) else None
        ),
        "mean_comfort_high_sensor_k": (
            float(np.mean([x for x in highs if x is not None]))
            if any(x is not None for x in highs) else None
        ),
        "continuous_action_normalized_json": json.dumps(
            {
                name: float(value)
                for name, value in zip(continuous_action_names, action["continuous_action"])
            },
            separators=(",", ":"),
        ),
        "discrete_action_json": json.dumps(
            {
                name: int(value)
                for name, value in zip(discrete_action_names, action["discrete_action"])
            },
            separators=(",", ":"),
        ),
    }


def reward_row(step: int, timestamp: str, reward: float, response: Any, weights: tuple[float, ...]):
    productivity_weight, energy_weight, carbon_weight = weights
    total_weight = sum(weights)
    if total_weight <= 0:
        raise ValueError(f"Invalid reward weights: {weights}")
    comfort_loss = (
        -float(response.normalized_productivity_regret) * productivity_weight / total_weight
    )
    energy_loss = float(response.normalized_energy_cost) * energy_weight / total_weight
    carbon_loss = float(response.normalized_carbon_emission) * carbon_weight / total_weight
    loss = -float(reward)
    if not np.isclose(comfort_loss + energy_loss + carbon_loss, loss, rtol=1e-5, atol=1e-7):
        raise ValueError(
            "Reward decomposition mismatch: "
            f"components={comfort_loss + energy_loss + carbon_loss}, loss={loss}"
        )
    response_reward = float(response.agent_reward_value)
    if not np.isclose(response_reward, reward, rtol=1e-7, atol=1e-9):
        raise ValueError(f"env.step reward {reward} differs from captured reward {response_reward}")
    return {
        "step": step,
        "timestamp": timestamp,
        "agent_reward": reward,
        "productivity_reward": float(response.productivity_reward),
        "electricity_energy_cost": float(response.electricity_energy_cost),
        "natural_gas_energy_cost": float(response.natural_gas_energy_cost),
        "carbon_emitted": float(response.carbon_emitted),
        "normalized_productivity_regret": float(response.normalized_productivity_regret),
        "normalized_energy_cost": float(response.normalized_energy_cost),
        "normalized_carbon_emission": float(response.normalized_carbon_emission),
        "total_occupancy": float(response.total_occupancy),
        "comfort_loss": comfort_loss,
        "energy_loss": energy_loss,
        "carbon_loss": carbon_loss,
        "loss": loss,
    }


def _write_batch(writer: csv.DictWriter, stream, rows: list[dict[str, Any]]) -> None:
    if rows:
        writer.writerows(rows)
        stream.flush()
        rows.clear()


def run_one(args: argparse.Namespace) -> int:
    from smart_buildings import evaluate as ev

    config_path = args.config.resolve()
    policy_path = args.policy.resolve()
    output = args.output.resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Scenario configuration missing: {config_path}")
    if output.exists() and (
        not output.is_dir()
        or any(path.name not in {"stdout.log", "stderr.log"} for path in output.iterdir())
    ):
        raise FileExistsError(f"Run attempt directory already contains run artifacts: {output}")
    if not 1 <= args.steps <= 8641:
        raise ValueError("--steps must be between 1 and 8641")
    if args.progress_interval < 1:
        raise ValueError("--progress-interval must be positive")

    output.mkdir(parents=True, exist_ok=True)
    config_relative = config_path.relative_to(ROOT).as_posix()
    case = config_path.parent.relative_to(ROOT / "smart_buildings" / "training_scenarios").as_posix()
    job = {
        "run_id": args.run_id,
        "stage": args.stage,
        "method": args.method,
        "case": case,
        "building": config_path.parent.parent.name,
        "weather": config_path.parent.name,
        "role": args.role,
        "config": config_relative,
        "steps": args.steps,
        "random_seed": args.seed,
        "start_timestamp_policy": "Use the timestamp already stored in this scenario config.gin; never override it.",
    }
    plan = {
        "policy_module": policy_path.relative_to(ROOT).as_posix(),
        "random_seed": args.seed,
    }
    environment = json.loads(args.environment_json)
    protocol = make_run_protocol(job, plan, environment)
    protocol["suite_protocol_sha256"] = args.protocol_sha256
    protocol["attempt"] = output.name
    atomic_json(output / "protocol.json", protocol)

    progress_path = output / "progress.json"
    reward_path = output / "reward_components.csv"
    diagnostic_path = output / "diagnostics.csv"
    started = time.perf_counter()
    completed_steps = 0
    environment_seconds = 0.0
    policy_init_seconds = 0.0
    policy_seconds = 0.0
    rollout_seconds = 0.0
    end_reason = "not_started"
    last_reward_timestamp = ""

    def update_progress(status: str, **extra: Any) -> None:
        atomic_json(
            progress_path,
            {
                "method": args.method,
                "scenario": case,
                "status": status,
                "completed_steps": completed_steps,
                "requested_steps": args.steps,
                "elapsed_seconds": time.perf_counter() - started,
                "last_update": utc_now(),
                **extra,
            },
        )

    update_progress("running", phase="environment_creation")
    reward_buffer: list[dict[str, Any]] = []
    diagnostic_buffer: list[dict[str, Any]] = []
    reward_stream = reward_path.open("w", newline="", encoding="utf-8")
    diagnostic_stream = diagnostic_path.open("w", newline="", encoding="utf-8")
    reward_writer = csv.DictWriter(reward_stream, fieldnames=REWARD_FIELDS, extrasaction="raise")
    diagnostic_writer = csv.DictWriter(
        diagnostic_stream, fieldnames=DIAGNOSTIC_FIELDS, extrasaction="raise"
    )
    reward_writer.writeheader()
    diagnostic_writer.writeheader()
    reward_stream.flush()
    diagnostic_stream.flush()
    env = None
    try:
        random.seed(args.seed)
        np.random.seed(args.seed)
        tick = time.perf_counter()
        env = ev.load_hybrid_environment(config_path)
        env.metrics_path = None
        environment_seconds = time.perf_counter() - tick

        metadata = ev.create_building_meta_data(env, config_path.parent)
        metadata["occupancy_normalization_constant"] = env.occupancy_normalization_constant
        from smart_buildings.smart_control.environment.hybrid_action_environment import (
            is_discrete_action,
        )

        action_names = list(getattr(env, "action_names", getattr(env, "_action_names", ())))
        continuous_action_names = [
            name for name in action_names if not is_discrete_action(name)
        ]
        discrete_action_names = [
            name for name in action_names if is_discrete_action(name)
        ]
        tick = time.perf_counter()
        policy = select_method(policy_path, args.method, metadata, env.action_spec())
        policy_init_seconds = time.perf_counter() - tick
        weights = (
            float(env.reward_function._productivity_weight),
            float(env.reward_function._energy_cost_weight),
            float(env.reward_function._carbon_emission_weight),
        )
        configured_start = config_start_timestamp(config_path)
        actual_initial_timestamp = str(env.building.current_timestamp)
        if actual_initial_timestamp[:16] != configured_start[:16]:
            raise RuntimeError(
                "Environment start differs from the config default: "
                f"{actual_initial_timestamp!r} != {configured_start!r}"
            )
        reset_observation, _ = env.reset()
        observation = reset_observation
        reward_capture: dict[str, Any] = {"count": 0, "response": None}
        original_reward = env.get_reward_info_and_response

        def capture_reward_once():
            result = original_reward()
            reward_capture["count"] += 1
            reward_capture["response"] = result[1]
            return result

        env.get_reward_info_and_response = capture_reward_once
        update_progress(
            "running",
            phase="rollout",
            default_start_timestamp=configured_start,
            actual_start_timestamp=actual_initial_timestamp,
        )
        terminated = truncated = False
        for index in range(args.steps):
            step_timestamp = str(env.building.current_timestamp)
            pre_action_diagnostic = None
            inference_started = time.perf_counter()
            raw_action = policy.get_action(observation)
            policy_seconds += time.perf_counter() - inference_started
            action = ev.validate_action(raw_action, env.action_spec())
            pre_action_diagnostic = observation_diagnostics(
                observation,
                metadata,
                action,
                continuous_action_names,
                discrete_action_names,
                index + 1,
                step_timestamp,
            )
            capture_count_before = reward_capture["count"]
            rollout_started = time.perf_counter()
            next_observation, reward, terminated, truncated, _ = env.step(action)
            rollout_seconds += time.perf_counter() - rollout_started
            if reward_capture["count"] != capture_count_before + 1:
                raise RuntimeError(
                    "Expected env.step to compute exactly one reward response; "
                    f"observed {reward_capture['count'] - capture_count_before}"
                )
            response = reward_capture["response"]
            reward_timestamp = str(env.building.current_timestamp)
            pre_action_diagnostic["next_timestamp"] = reward_timestamp
            reward_buffer.append(
                reward_row(index + 1, reward_timestamp, float(reward), response, weights)
            )
            diagnostic_buffer.append(pre_action_diagnostic)
            completed_steps += 1
            observation = next_observation
            last_reward_timestamp = reward_timestamp

            if completed_steps % args.progress_interval == 0:
                _write_batch(reward_writer, reward_stream, reward_buffer)
                _write_batch(diagnostic_writer, diagnostic_stream, diagnostic_buffer)
                update_progress(
                    "running",
                    phase="rollout",
                    last_reward_timestamp=last_reward_timestamp,
                    termination_observed=bool(terminated),
                    truncation_observed=bool(truncated),
                )
                print(f"{args.method} {case}: {completed_steps}/{args.steps}", flush=True)
            if terminated or truncated:
                end_reason = "terminated" if terminated else "truncated"
                break
        else:
            end_reason = "requested_steps_reached"

        _write_batch(reward_writer, reward_stream, reward_buffer)
        _write_batch(diagnostic_writer, diagnostic_stream, diagnostic_buffer)
        complete = completed_steps == args.steps
        if not complete:
            status = "incomplete"
            end_reason = f"{end_reason}_before_requested_steps"
        elif terminated or truncated:
            status = "complete"
            end_reason = f"{end_reason}_at_requested_steps"
        else:
            status = "complete"
        reward_stream.flush()
        diagnostic_stream.flush()
        import pandas as pd

        frame = pd.read_csv(reward_path)
        if len(frame) != completed_steps:
            raise RuntimeError(
                f"Reward rows {len(frame)} do not match completed steps {completed_steps}"
            )
        if completed_steps and frame.isna().any().any():
            raise ValueError("Reward component CSV contains missing values")
        summary = {
            "status": status,
            "method": args.method,
            "scenario": case,
            "steps": completed_steps,
            "requested_steps": args.steps,
            "total_reward": float(frame["agent_reward"].sum()) if completed_steps else None,
            "mean_reward": float(frame["agent_reward"].mean()) if completed_steps else None,
            "loss": float(frame["loss"].mean()) if completed_steps else None,
            "comfort_loss": float(frame["comfort_loss"].mean()) if completed_steps else None,
            "energy_loss": float(frame["energy_loss"].mean()) if completed_steps else None,
            "carbon_loss": float(frame["carbon_loss"].mean()) if completed_steps else None,
            "first_timestamp": str(frame["timestamp"].iloc[0]) if completed_steps else None,
            "last_timestamp": str(frame["timestamp"].iloc[-1]) if completed_steps else None,
            "default_start_timestamp": configured_start,
            "actual_start_timestamp": actual_initial_timestamp,
            "end_reason": end_reason,
            "runtime_seconds": {
                "environment_creation": environment_seconds,
                "policy_initialization": policy_init_seconds,
                "policy_inference_total": policy_seconds,
                "rollout_total": rollout_seconds,
                "whole_run": time.perf_counter() - started,
            },
            "reward_decomposition_validated": True,
            "protocol_sha256": protocol["protocol_sha256"],
            "kaggle_score": None,
        }
        atomic_json(output / "summary.json", summary)
        update_progress(
            status,
            phase="finished",
            end_reason=end_reason,
            last_reward_timestamp=last_reward_timestamp,
        )
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return 0 if complete else 2
    except Exception as exc:
        _write_batch(reward_writer, reward_stream, reward_buffer)
        _write_batch(diagnostic_writer, diagnostic_stream, diagnostic_buffer)
        error = {
            "status": "error",
            "method": args.method,
            "scenario": case,
            "completed_steps": completed_steps,
            "requested_steps": args.steps,
            "error": repr(exc),
            "runtime_seconds": {
                "environment_creation": environment_seconds,
                "policy_initialization": policy_init_seconds,
                "policy_inference_total": policy_seconds,
                "rollout_total": rollout_seconds,
                "whole_run": time.perf_counter() - started,
            },
            "protocol_sha256": protocol["protocol_sha256"],
        }
        atomic_json(output / "summary.json", error)
        update_progress("error", phase="finished", error=repr(exc))
        raise
    finally:
        if env is not None:
            env.close()
        reward_stream.close()
        diagnostic_stream.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=POLICY_PATH)
    parser.add_argument("--method", required=True, help="Exact registered TransferPolicy method")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--progress-interval", type=int, default=72)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stage", choices=("A", "B"), required=True)
    parser.add_argument("--role", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--environment-json", required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    return run_one(args)


if __name__ == "__main__":
    raise SystemExit(main())

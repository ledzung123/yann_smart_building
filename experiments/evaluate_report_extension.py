"""Run exactly one baseline or joint-economizer extension rollout."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import random
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate_submitted import (  # noqa: E402
    DIAGNOSTIC_FIELDS,
    REWARD_FIELDS,
    _write_batch,
    atomic_json,
    observation_diagnostics,
    reward_row,
)
from report_ablation import JointMapMonitor  # noqa: E402

JOINT_DIAGNOSTIC_FIELDS = (
    "step",
    "timestamp",
    "variant",
    "plant_mapper_calls",
    "joint_map_calls",
    "economizer_eligible_ahu_count",
    "joint_optimizer_ahu_candidates",
    "joint_candidate_evaluations",
    "joint_selected_ahu_count",
    "joint_fallback_ahu_count",
    "joint_map_action_changed_continuous_dimensions",
    "joint_map_action_changed_discrete_dimensions",
    "joint_mapper_errors",
    "mapper_logic_seconds",
    "inference_instrumentation_seconds",
    "counterfactual_diagnostic_seconds",
)


def _validate_action(raw_action: Any, action_spec: Any, ev: Any) -> dict[str, np.ndarray]:
    if not isinstance(raw_action, dict):
        raise TypeError("Policy action must be a dict with continuous_action and discrete_action")
    if "continuous_action" not in raw_action or "discrete_action" not in raw_action:
        raise ValueError("Policy action is missing continuous_action or discrete_action")
    raw_continuous = np.asarray(raw_action["continuous_action"], dtype=np.float64)
    raw_discrete = np.asarray(raw_action["discrete_action"], dtype=np.float64)
    if not np.isfinite(raw_continuous).all() or not np.isfinite(raw_discrete).all():
        raise ValueError("Policy emitted a non-finite action")
    if not np.equal(raw_discrete, np.rint(raw_discrete)).all():
        raise ValueError("Discrete action contains non-integral values")
    if not np.isin(raw_discrete, (0, 1)).all():
        raise ValueError("Discrete action contains values outside the binary HVAC action contract")
    action = ev.validate_action(raw_action, action_spec)
    continuous_spec = action_spec["continuous_action"]
    low = np.asarray(continuous_spec.low, dtype=np.float32)
    high = np.asarray(continuous_spec.high, dtype=np.float32)
    if not np.isfinite(action["continuous_action"]).all():
        raise ValueError("Validated continuous action contains non-finite values")
    if np.any(action["continuous_action"] < low) or np.any(action["continuous_action"] > high):
        raise ValueError("Continuous action is outside the simulator action space")
    return action


def construct_policy(method: str, stage: str, metadata: dict[str, Any], action_spec: Any, ev: Any):
    allowed_methods = {
        "C1": {"bang_bang", "fixed_setpoint", "pid", "pid_water", "all_off"},
        "C2": {"joint_economizer"},
    }
    if stage not in allowed_methods or method not in allowed_methods[stage]:
        raise ValueError(f"Method {method!r} is not allowed in stage {stage!r}")
    try:
        policy_class = ev.POLICY_MAP[method]
    except KeyError as exc:
        raise ValueError(f"Method {method!r} is not registered in POLICY_MAP") from exc
    policy = policy_class(metadata, action_spec)
    actual_method = ev.get_policy_name(policy, method)
    if actual_method != method:
        raise RuntimeError(f"Registry constructed {actual_method!r}, requested {method!r}")
    return policy


def _write_header(path: Path, fields: tuple[str, ...]) -> tuple[Any, csv.DictWriter]:
    stream = path.open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
    writer.writeheader()
    stream.flush()
    return stream, writer


def _read_protocol(path: Path, args: argparse.Namespace, config_path: Path) -> dict[str, Any]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "run_id": args.run_id,
        "stage": args.stage,
        "method": args.method,
        "scenario": args.scenario,
        "steps": args.steps,
        "random_seed": args.seed,
        "variant": args.variant or None,
    }
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise ValueError(
                f"Worker arguments do not match frozen protocol for {key}: "
                f"{protocol.get(key)!r} != {value!r}"
            )
    signature = protocol.get("protocol_sha256")
    unsigned = {key: value for key, value in protocol.items() if key != "protocol_sha256"}
    from hashlib import sha256

    canonical = json.dumps(unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if signature != sha256(canonical.encode("utf-8")).hexdigest():
        raise ValueError("Frozen protocol signature does not match protocol contents")
    try:
        relative_config = config_path.relative_to(ROOT).as_posix()
    except ValueError as exc:
        raise ValueError("Scenario config must be inside the project root") from exc
    if protocol.get("config") != relative_config:
        raise ValueError("Worker config path differs from the frozen protocol")
    method_source = ROOT / protocol["policy_source"]
    if not method_source.is_file() or hashlib.sha256(method_source.read_bytes()).hexdigest() != protocol.get(
        "method_sha256"
    ):
        raise ValueError("Policy source hash differs from the frozen protocol")
    for relative, expected_hash in protocol.get("source_sha256", {}).items():
        source = (ROOT / relative).resolve()
        if ROOT not in source.parents or not source.is_file():
            raise ValueError(f"Protocol source path is missing or outside the project: {relative}")
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"Source hash differs from the frozen protocol: {relative}")
    from report_common import referenced_config_assets

    if referenced_config_assets(config_path, ROOT) != protocol.get("config_dependencies"):
        raise ValueError("Scenario config or its file-backed dependencies differ from the protocol")
    packages = protocol.get("environment", {}).get("packages", {})
    for name, expected_version in packages.items():
        try:
            actual_version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual_version = None
        if actual_version != expected_version:
            raise ValueError(f"Package version differs from protocol for {name}: {actual_version}")
    environment = protocol.get("environment", {})
    current_environment = {
        "python": sys.version,
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "host": platform.node(),
    }
    for key, value in current_environment.items():
        if environment.get(key) != value:
            raise ValueError(f"Execution environment differs from protocol for {key}")
    return protocol


def _assert_output_is_fresh(output: Path) -> None:
    allowed = {"protocol.json", "stdout.log", "stderr.log"}
    if output.exists():
        if not output.is_dir():
            raise FileExistsError(f"Attempt output is not a directory: {output}")
        unexpected = sorted(path.name for path in output.iterdir() if path.name not in allowed)
        if unexpected:
            raise FileExistsError(f"Refusing to overwrite existing attempt artifacts: {unexpected}")
    output.mkdir(parents=True, exist_ok=True)


def _close_environment(env: Any, runtime: dict[str, float]) -> None:
    if env is None:
        return
    started = time.perf_counter()
    env.close()
    runtime["environment_close"] = runtime.get("environment_close", 0.0) + (
        time.perf_counter() - started
    )


def run_one(args: argparse.Namespace) -> int:
    from smart_buildings import evaluate as ev

    config_path = args.config.resolve()
    output = args.output.resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Scenario configuration missing: {config_path}")
    if not 72 <= args.progress_interval <= 144:
        raise ValueError("--progress-interval must be between 72 and 144")
    if not 1 <= args.steps <= 8641:
        raise ValueError("--steps must be in [1, 8641]")
    _assert_output_is_fresh(output)
    protocol: dict[str, Any] = {}

    progress_path = output / "progress.json"
    reward_path = output / "reward_components.csv"
    diagnostic_path = output / "diagnostics.csv"
    joint_diagnostic_path = output / "joint_mapper_diagnostics.csv"
    reward_stream = diagnostic_stream = joint_stream = None
    reward_writer = diagnostic_writer = joint_writer = None
    env = None
    monitor = None
    started = time.perf_counter()
    completed_steps = 0
    configured_start = ""
    actual_start = ""
    last_reward_timestamp = ""
    end_reason = "not_started"
    reward_capture: dict[str, Any] = {"count": 0, "response": None}
    runtime = {
        "environment_creation": 0.0,
        "metadata_creation": 0.0,
        "policy_initialization": 0.0,
        "policy_inference_total": 0.0,
        "policy_inference_raw_with_diagnostic_instrumentation": 0.0,
        "env_step_total": 0.0,
        "policy_monitor_instrumentation": 0.0,
        "joint_counterfactual_diagnostic": 0.0,
        "whole_run": 0.0,
    }
    reward_buffer: list[dict[str, Any]] = []
    diagnostic_buffer: list[dict[str, Any]] = []
    joint_buffer: list[dict[str, Any]] = []
    reward_sums = {
        "agent_reward": 0.0,
        "comfort_loss": 0.0,
        "energy_loss": 0.0,
        "carbon_loss": 0.0,
    }

    def update_progress(status: str, **extra: Any) -> None:
        atomic_json(
            progress_path,
            {
                "method": args.method,
                "variant": args.variant or None,
                "scenario": args.scenario,
                "status": status,
                "completed_steps": completed_steps,
                "requested_steps": args.steps,
                "elapsed_seconds": time.perf_counter() - started,
                "last_update": datetime.now(timezone.utc).isoformat(),
                **extra,
            },
        )

    def flush_buffers() -> None:
        if reward_writer is not None and reward_stream is not None:
            _write_batch(reward_writer, reward_stream, reward_buffer)
        if diagnostic_writer is not None and diagnostic_stream is not None:
            _write_batch(diagnostic_writer, diagnostic_stream, diagnostic_buffer)
        if joint_writer is not None and joint_stream is not None:
            _write_batch(joint_writer, joint_stream, joint_buffer)

    def close_environment() -> None:
        nonlocal env
        closing_env = env
        env = None
        _close_environment(closing_env, runtime)

    update_progress("running", phase="protocol_verification")
    try:
        protocol = _read_protocol(args.protocol.resolve(), args, config_path)
        reward_stream, reward_writer = _write_header(reward_path, REWARD_FIELDS)
        diagnostic_stream, diagnostic_writer = _write_header(diagnostic_path, DIAGNOSTIC_FIELDS)
        joint_stream, joint_writer = _write_header(joint_diagnostic_path, JOINT_DIAGNOSTIC_FIELDS)

        random.seed(args.seed)
        np.random.seed(args.seed)
        created = time.perf_counter()
        env = ev.load_hybrid_environment(config_path)
        env.metrics_path = None
        runtime["environment_creation"] = time.perf_counter() - created

        metadata_started = time.perf_counter()
        metadata = ev.create_building_meta_data(env, config_path.parent)
        metadata["occupancy_normalization_constant"] = env.occupancy_normalization_constant
        runtime["metadata_creation"] = time.perf_counter() - metadata_started
        action_spec = env.action_spec()

        if args.stage == "C1":
            if args.variant:
                raise ValueError("C1 runs do not accept a variant")
        elif args.stage == "C2":
            if args.method != "joint_economizer" or args.variant not in {"joint_on", "joint_off"}:
                raise ValueError("C2 requires joint_economizer with variant joint_on or joint_off")
        else:
            raise ValueError(f"Unsupported extension stage: {args.stage}")

        initialized = time.perf_counter()
        policy = construct_policy(args.method, args.stage, metadata, action_spec, ev)
        runtime["policy_initialization"] = time.perf_counter() - initialized
        if args.stage == "C2":
            monitor = JointMapMonitor(policy, args.variant)

        configured_start = protocol["default_start_timestamp"]
        initial_timestamp = str(env.building.current_timestamp)
        actual_start = initial_timestamp
        if initial_timestamp[:16] != configured_start[:16]:
            raise RuntimeError(
                f"Environment start differs from the config default: "
                f"{initial_timestamp!r} != {configured_start!r}"
            )
        observation, _ = env.reset()
        original_reward = env.get_reward_info_and_response

        def capture_reward_once():
            result = original_reward()
            reward_capture["count"] += 1
            reward_capture["response"] = result[1]
            return result

        env.get_reward_info_and_response = capture_reward_once
        action_names = list(getattr(env, "action_names", getattr(env, "_action_names", ())))
        from smart_buildings.smart_control.environment.hybrid_action_environment import (
            is_discrete_action,
        )

        continuous_names = [name for name in action_names if not is_discrete_action(name)]
        discrete_names = [name for name in action_names if is_discrete_action(name)]
        weights = (
            float(env.reward_function._productivity_weight),
            float(env.reward_function._energy_cost_weight),
            float(env.reward_function._carbon_emission_weight),
        )
        update_progress(
            "running",
            phase="rollout",
            default_start_timestamp=configured_start,
            actual_start_timestamp=actual_start,
        )

        terminated = truncated = False
        for index in range(args.steps):
            step_timestamp = str(env.building.current_timestamp)
            monitor_before = monitor.totals_snapshot() if monitor is not None else None
            inference_started = time.perf_counter()
            raw_action = policy.get_action(observation)
            inference_elapsed = time.perf_counter() - inference_started
            joint_row: dict[str, Any] | None = None
            if monitor is not None:
                joint_row = monitor.finish_step()
                monitor_after = monitor.totals_snapshot()
                instrumentation_elapsed = (
                    monitor_after["inference_instrumentation_seconds"]
                    - monitor_before["inference_instrumentation_seconds"]
                )
                counterfactual_elapsed = (
                    monitor_after["counterfactual_diagnostic_seconds"]
                    - monitor_before["counterfactual_diagnostic_seconds"]
                )
                mapper_elapsed = (
                    monitor_after["mapper_logic_seconds"] - monitor_before["mapper_logic_seconds"]
                )
                runtime["policy_inference_raw_with_diagnostic_instrumentation"] += inference_elapsed
                runtime["policy_monitor_instrumentation"] += instrumentation_elapsed
                runtime["joint_counterfactual_diagnostic"] += counterfactual_elapsed
                runtime["policy_inference_total"] += max(0.0, inference_elapsed - instrumentation_elapsed)
                joint_row.update(
                    {
                        "step": index + 1,
                        "timestamp": step_timestamp,
                        "variant": args.variant,
                        "mapper_logic_seconds": mapper_elapsed,
                        "inference_instrumentation_seconds": instrumentation_elapsed,
                        "counterfactual_diagnostic_seconds": counterfactual_elapsed,
                    }
                )
            else:
                runtime["policy_inference_total"] += inference_elapsed
                joint_row = {
                    "step": index + 1,
                    "timestamp": step_timestamp,
                    "variant": "not_applicable",
                    **{field: 0 for field in JOINT_DIAGNOSTIC_FIELDS[3:13]},
                    "mapper_logic_seconds": 0.0,
                    "inference_instrumentation_seconds": 0.0,
                    "counterfactual_diagnostic_seconds": 0.0,
                }
            action = _validate_action(raw_action, action_spec, ev)
            pre_action_diagnostic = observation_diagnostics(
                observation,
                metadata,
                action,
                continuous_names,
                discrete_names,
                index + 1,
                step_timestamp,
            )
            reward_calls_before = reward_capture["count"]
            env_step_started = time.perf_counter()
            next_observation, reward, terminated, truncated, _ = env.step(action)
            runtime["env_step_total"] += time.perf_counter() - env_step_started
            if reward_capture["count"] != reward_calls_before + 1:
                raise RuntimeError(
                    "Expected env.step to compute exactly one reward response; observed "
                    f"{reward_capture['count'] - reward_calls_before}"
                )
            response = reward_capture["response"]
            if response is None:
                raise RuntimeError("env.step did not provide its reward response")
            reward_timestamp = str(env.building.current_timestamp)
            pre_action_diagnostic["next_timestamp"] = reward_timestamp
            reward_data = reward_row(
                index + 1, reward_timestamp, float(reward), response, weights
            )
            reward_buffer.append(reward_data)
            diagnostic_buffer.append(pre_action_diagnostic)
            if monitor is not None:
                joint_buffer.append(joint_row)
            reward_sums["agent_reward"] += reward_data["agent_reward"]
            reward_sums["comfort_loss"] += reward_data["comfort_loss"]
            reward_sums["energy_loss"] += reward_data["energy_loss"]
            reward_sums["carbon_loss"] += reward_data["carbon_loss"]
            completed_steps += 1
            observation = next_observation
            last_reward_timestamp = reward_timestamp

            if completed_steps % args.progress_interval == 0:
                flush_buffers()
                update_progress(
                    "running",
                    phase="rollout",
                    last_reward_timestamp=last_reward_timestamp,
                    termination_observed=bool(terminated),
                    truncation_observed=bool(truncated),
                )
                print(
                    f"{args.run_id}: {completed_steps}/{args.steps}",
                    flush=True,
                )
            if terminated or truncated:
                end_reason = "terminated" if terminated else "truncated"
                break
        else:
            end_reason = "requested_steps_reached"

        if completed_steps == args.steps and (terminated or truncated):
            end_reason = f"{end_reason}_at_requested_steps"
        elif completed_steps < args.steps and (terminated or truncated):
            end_reason = f"{end_reason}_before_requested_steps"
        complete = completed_steps == args.steps and end_reason in {
            "requested_steps_reached",
            "terminated_at_requested_steps",
            "truncated_at_requested_steps",
        }
        status = "complete" if complete else "incomplete"
        flush_buffers()
        if len(reward_buffer) or len(diagnostic_buffer) or len(joint_buffer):
            raise RuntimeError("Buffered output was not fully flushed")
        close_environment()
        runtime["whole_run"] = time.perf_counter() - started
        summary = {
            "status": status,
            "run_id": args.run_id,
            "stage": args.stage,
            "method": args.method,
            "variant": args.variant or None,
            "scenario": args.scenario,
            "steps": completed_steps,
            "requested_steps": args.steps,
            "total_reward": reward_sums["agent_reward"],
            "mean_reward": reward_sums["agent_reward"] / completed_steps if completed_steps else None,
            "loss": -reward_sums["agent_reward"] / completed_steps if completed_steps else None,
            "comfort_loss": reward_sums["comfort_loss"] / completed_steps if completed_steps else None,
            "energy_loss": reward_sums["energy_loss"] / completed_steps if completed_steps else None,
            "carbon_loss": reward_sums["carbon_loss"] / completed_steps if completed_steps else None,
            "first_timestamp": (
                (datetime.fromisoformat(configured_start) + timedelta(minutes=5)).strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
                if completed_steps else None
            ),
            "last_timestamp": last_reward_timestamp or None,
            "default_start_timestamp": configured_start,
            "actual_start_timestamp": actual_start,
            "end_reason": end_reason,
            "runtime_seconds": runtime,
            "reward_decomposition_validated": True,
            "protocol_sha256": protocol["protocol_sha256"],
            "suite_id": protocol["suite_id"],
            "kaggle_score": None,
            "joint_mapper_totals": monitor.totals_snapshot() if monitor is not None else None,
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
        flush_buffers()
        try:
            close_environment()
        except Exception as close_exc:
            exc.add_note(f"environment close also failed: {close_exc!r}")
        runtime["whole_run"] = time.perf_counter() - started
        error = {
            "status": "error",
            "run_id": args.run_id,
            "stage": args.stage,
            "method": args.method,
            "variant": args.variant or None,
            "scenario": args.scenario,
            "completed_steps": completed_steps,
            "requested_steps": args.steps,
            "error": repr(exc),
            "runtime_seconds": runtime,
            "joint_mapper_totals": monitor.totals_snapshot() if monitor is not None else None,
            "protocol_sha256": protocol.get("protocol_sha256"),
            "suite_id": protocol.get("suite_id"),
        }
        atomic_json(output / "summary.json", error)
        update_progress("error", phase="finished", error=repr(exc))
        raise
    finally:
        if env is not None:
            close_environment()
        for stream in (reward_stream, diagnostic_stream, joint_stream):
            if stream is not None:
                stream.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stage", choices=("C1", "C2"), required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--variant", default="")
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--progress-interval", type=int, default=72)
    return run_one(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())

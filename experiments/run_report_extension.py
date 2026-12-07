"""Run the fixed C1/C2 report-extension matrix sequentially with strict resume checks."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from report_common import referenced_config_assets  # noqa: E402

PLAN_PATH = ROOT / "experiments" / "report_extension_plan.json"
WORKER_PATH = ROOT / "experiments" / "evaluate_report_extension.py"
ANALYZER_PATH = ROOT / "experiments" / "analyze_report_evidence.py"
ABLATION_PATH = ROOT / "experiments" / "report_ablation.py"
OLD_EVALUATOR_PATH = ROOT / "experiments" / "evaluate_submitted.py"
PLAN_BASELINE_SET = ("bang_bang", "fixed_setpoint", "pid", "pid_water")
BASELINE_MANIFEST = {
    "bang_bang": {
        "source": "smart_buildings/baselines/bang_bang.py",
        "role": "official_starter_baseline",
    },
    "fixed_setpoint": {
        "source": "smart_buildings/baselines/fixed_setpoint.py",
        "role": "official_starter_baseline",
    },
    "pid": {
        "source": "smart_buildings/baselines/pid.py",
        "role": "official_starter_baseline",
    },
    "pid_water": {
        "source": "smart_buildings/baselines/pid_plus.py",
        "role": "official_starter_baseline",
    },
    "all_off": {
        "source": "smart_buildings/baselines/all_off.py",
        "role": "runnable_reference_not_official_baseline",
    },
}
SIMULATION_SOURCES = (
    "smart_buildings/baselines/transfer_policy.py",
    "smart_buildings/evaluate.py",
    "smart_buildings/smart_control/environment/environment.py",
    "smart_buildings/smart_control/environment/hybrid_action_environment.py",
    "smart_buildings/smart_control/reward/base_setpoint_energy_carbon_reward.py",
    "smart_buildings/smart_control/reward/setpoint_energy_carbon_regret.py",
    "smart_buildings/smart_control/simulator/randomized_arrival_departure_occupancy.py",
    "smart_buildings/smart_control/simulator/stochastic_convection_simulator.py",
    "smart_buildings/smart_control/utils/scenario_generator.py",
    "experiments/evaluate_submitted.py",
    "experiments/report_common.py",
    "experiments/evaluate_report_extension.py",
    "experiments/report_ablation.py",
    "experiments/run_report_extension.py",
)
PACKAGE_NAMES = (
    "gin-config",
    "gymnasium",
    "matplotlib",
    "numpy",
    "pandas",
    "protobuf",
    "scipy",
)
REWARD_NUMERIC_FIELDS = (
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
REWARD_COLUMNS = (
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
DIAGNOSTIC_COLUMNS = (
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
JOINT_DIAGNOSTIC_COLUMNS = (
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_plan(path: Path = PLAN_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _run_id(stage: str, method: str, variant: str | None, scenario: str) -> str:
    label = variant if variant else method
    return f"{stage}__{label}__{scenario.replace('/', '__')}"


def expand_jobs(plan: dict[str, Any]) -> list[dict[str, Any]]:
    jobs = []
    c1 = plan["stages"]["C1"]
    for scenario in c1["scenarios"]:
        case = scenario["case"]
        for method in c1["methods"]:
            jobs.append(
                {
                    "run_id": _run_id("C1", method, None, case),
                    "stage": "C1",
                    "method": method,
                    "variant": None,
                    "scenario": case,
                    "role": scenario["role"],
                    "steps": int(c1["steps"]),
                    "random_seed": int(plan["random_seed"]),
                    "config": f"smart_buildings/training_scenarios/{case}/config.gin",
                }
            )
    c2 = plan["stages"]["C2"]
    for scenario in c2["scenarios"]:
        case = scenario["case"]
        for variant in c2["variants"]:
            name = variant["variant"]
            jobs.append(
                {
                    "run_id": _run_id("C2", c2["method"], name, case),
                    "stage": "C2",
                    "method": c2["method"],
                    "variant": name,
                    "joint_economizer_enabled": bool(variant["joint_economizer_enabled"]),
                    "scenario": case,
                    "role": scenario["role"],
                    "steps": int(c2["steps"]),
                    "random_seed": int(plan["random_seed"]),
                    "config": f"smart_buildings/training_scenarios/{case}/config.gin",
                }
            )
    return jobs


def validate_plan(plan: dict[str, Any], root: Path = ROOT) -> list[str]:
    if plan.get("schema_version") != 1:
        raise ValueError(f"Unsupported extension plan schema: {plan.get('schema_version')!r}")
    c1 = plan["stages"]["C1"]
    c2 = plan["stages"]["C2"]
    c3 = plan["stages"]["C3"]
    if not c1.get("enabled") or (len(c1["methods"]), len(c1["scenarios"]), int(c1["steps"])) != (5, 4, 864):
        raise ValueError("C1 must be enabled as the specified 5 x 4 x 864 matrix")
    if tuple(c1["official_baseline_set"]) != PLAN_BASELINE_SET:
        raise ValueError("The four official starter baselines differ from the frozen specification")
    if c1.get("additional_runnable_reference") != "all_off":
        raise ValueError("all_off must remain a separate runnable reference")
    if not c2.get("enabled") or (
        c2.get("method"),
        len(c2["variants"]),
        len(c2["scenarios"]),
        int(c2["steps"]),
    ) != ("joint_economizer", 2, 2, 864):
        raise ValueError("C2 must be the specified joint_on/joint_off 2 x 2 x 864 matrix")
    if c3.get("enabled"):
        raise ValueError("C3 is optional and is disabled by default; do not run without user approval")
    jobs = expand_jobs(plan)
    expected_ids = [job["run_id"] for job in jobs]
    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError("Extension plan contains duplicate run IDs")
    if len(jobs) != int(plan["expected_total_runs"]) or len(jobs) != 24:
        raise ValueError(f"Extension plan expands to {len(jobs)} runs, expected 24")
    steps = sum(job["steps"] for job in jobs)
    if steps != int(plan["expected_total_steps"]) or steps != 20736:
        raise ValueError(f"Extension plan expands to {steps} steps, expected 20736")
    if int(c1["expected_runs"]) != 20 or int(c1["expected_steps"]) != 17280:
        raise ValueError("C1 plan budget is not 20 runs / 17,280 steps")
    if int(c2["expected_runs"]) != 4 or int(c2["expected_steps"]) != 3456:
        raise ValueError("C2 plan budget is not 4 runs / 3,456 steps")
    if int(c3["expected_runs"]) != 20 or int(c3["expected_steps"]) != 40320:
        raise ValueError("Disabled C3 metadata does not match the optional plan")
    from smart_buildings.evaluate import POLICY_MAP

    required_methods = set(c1["methods"]) | {c2["method"]}
    if not required_methods.issubset(POLICY_MAP):
        raise ValueError(f"Missing registered policy classes: {sorted(required_methods - set(POLICY_MAP))}")
    errors = []
    output_root = (root / plan["output_root"]).resolve()
    old_root = (root / plan["existing_suite_root"]).resolve()
    if output_root == old_root or old_root in output_root.parents or output_root in old_root.parents:
        errors.append("Extension output root must be separate from the immutable historical suite")
    for job in jobs:
        config = root / job["config"]
        if not config.is_file():
            errors.append(f"Missing scenario config: {job['config']}")
            continue
        for asset in referenced_config_assets(config, root):
            if not (root / asset["path"]).is_file():
                errors.append(f"Missing config dependency: {asset['path']}")
    if tuple(v["variant"] for v in c2["variants"]) != ("joint_on", "joint_off"):
        errors.append("C2 variants must be ordered joint_on then joint_off")
    if tuple(bool(v["joint_economizer_enabled"]) for v in c2["variants"]) != (True, False):
        errors.append("C2 variant flags must turn only joint economizer on and off")
    if set(c1["methods"]) != set(BASELINE_MANIFEST):
        errors.append("C1 method registry differs from the five baseline manifest entries")
    for entry in SIMULATION_SOURCES:
        if not (root / entry).is_file():
            errors.append(f"Required source missing: {entry}")
    for entry in BASELINE_MANIFEST.values():
        if not (root / entry["source"]).is_file():
            errors.append(f"Baseline source missing: {entry['source']}")
    return errors


def _package_versions() -> dict[str, str | None]:
    versions = {}
    for name in PACKAGE_NAMES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _source_hashes(root: Path = ROOT) -> dict[str, str]:
    paths = set(SIMULATION_SOURCES)
    paths.update(item["source"] for item in BASELINE_MANIFEST.values())
    paths.update(("experiments/report_extension_plan.json",))
    return {name: sha256_file(root / name) for name in sorted(paths)}


def environment_fingerprint(root: Path = ROOT) -> dict[str, Any]:
    return {
        "python": sys.version,
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "host": platform.node(),
        "packages": _package_versions(),
        "source_sha256": _source_hashes(root),
    }


def _config_seeds(config_path: Path, process_seed: int) -> dict[str, Any]:
    text = config_path.read_text(encoding="utf-8")
    match = re.search(
        r"^\s*StochasticConvectionSimulator\.seed\s*=\s*(\d+|None)\s*$",
        text,
        re.MULTILINE,
    )
    if not match:
        raise ValueError(f"Could not identify StochasticConvectionSimulator.seed in {config_path}")
    return {
        "python_and_numpy_process_seed": process_seed,
        "stochastic_convection_seed": None if match.group(1) == "None" else int(match.group(1)),
        "occupancy_seed": 17321,
        "occupancy_seed_source": "RandomizedArrivalDepartureOccupancy constructor default",
    }


def _method_source(method: str, stage: str) -> str:
    if stage == "C2":
        return "smart_buildings/baselines/transfer_policy.py"
    return BASELINE_MANIFEST[method]["source"]


def make_protocol(
    job: dict[str, Any],
    plan: dict[str, Any],
    plan_sha256: str,
    suite_id: str,
    environment: dict[str, Any],
    root: Path = ROOT,
) -> dict[str, Any]:
    config_path = root / job["config"]
    start = datetime.fromisoformat(_config_start_timestamp(config_path))
    method_source = _method_source(job["method"], job["stage"])
    baseline_hashes = {
        name: {
            "role": spec["role"],
            "source": spec["source"],
            "sha256": sha256_file(root / spec["source"]),
        }
        for name, spec in sorted(BASELINE_MANIFEST.items())
    }
    protocol = {
        **job,
        "protocol_version": 1,
        "suite_id": suite_id,
        "extension_plan_sha256": plan_sha256,
        "policy_source": method_source,
        "method_sha256": sha256_file(root / method_source),
        "baseline_manifest": baseline_hashes,
        "source_sha256": _source_hashes(root),
        "config_dependencies": referenced_config_assets(config_path, root),
        "default_start_timestamp": start.strftime("%Y-%m-%d %H:%M"),
        "expected_first_reward_timestamp": (start + timedelta(minutes=5)).strftime("%Y-%m-%d %H:%M:%S"),
        "expected_last_reward_timestamp": (
            start + timedelta(minutes=5 * int(job["steps"]))
        ).strftime("%Y-%m-%d %H:%M:%S"),
        "random_seeds": _config_seeds(config_path, int(job["random_seed"])),
        "environment": environment,
        "resume_semantics": "A complete compatible rollout may be reused; interrupted simulator state is never resumed.",
    }
    protocol["protocol_sha256"] = sha256_json(protocol)
    return protocol


def _config_start_timestamp(config_path: Path) -> str:
    text = config_path.read_text(encoding="utf-8")
    match = re.search(r"^\s*start_timestamp\s*=\s*['\"]([^'\"]+)['\"]", text, re.MULTILINE)
    if not match:
        raise ValueError(f"Could not identify default start_timestamp in {config_path}")
    return match.group(1)


def _read_csv(path: Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or any(field not in reader.fieldnames for field in required):
            raise ValueError(f"Missing CSV header fields in {path}")
        return list(reader)


def _verify_attempt(
    attempt: Path,
    job: dict[str, Any],
    expected_protocol: dict[str, Any],
) -> bool:
    try:
        required_files = (
            "protocol.json",
            "progress.json",
            "summary.json",
            "reward_components.csv",
            "diagnostics.csv",
            "joint_mapper_diagnostics.csv",
            "stdout.log",
            "stderr.log",
            "run_integrity.json",
        )
        if any(not (attempt / name).is_file() for name in required_files):
            return False
        protocol = json.loads((attempt / "protocol.json").read_text(encoding="utf-8"))
        signature = protocol.get("protocol_sha256")
        unsigned = {key: value for key, value in protocol.items() if key != "protocol_sha256"}
        if signature != sha256_json(unsigned) or signature != expected_protocol["protocol_sha256"]:
            return False
        summary = json.loads((attempt / "summary.json").read_text(encoding="utf-8"))
        progress = json.loads((attempt / "progress.json").read_text(encoding="utf-8"))
        if (
            summary.get("status") != "complete"
            or progress.get("status") != "complete"
            or int(summary.get("steps", -1)) != int(job["steps"])
            or int(summary.get("requested_steps", -1)) != int(job["steps"])
            or int(progress.get("completed_steps", -1)) != int(job["steps"])
            or summary.get("method") != job["method"]
            or summary.get("variant") != job["variant"]
            or summary.get("scenario") != job["scenario"]
            or summary.get("protocol_sha256") != signature
            or summary.get("suite_id") != expected_protocol["suite_id"]
            or summary.get("end_reason") not in {
                "requested_steps_reached",
                "terminated_at_requested_steps",
                "truncated_at_requested_steps",
            }
        ):
            return False
        reward = _read_csv(attempt / "reward_components.csv", REWARD_COLUMNS)
        diagnostics = _read_csv(attempt / "diagnostics.csv", DIAGNOSTIC_COLUMNS)
        joint = _read_csv(attempt / "joint_mapper_diagnostics.csv", JOINT_DIAGNOSTIC_COLUMNS)
        if len(reward) != job["steps"] or len(diagnostics) != job["steps"]:
            return False
        if job["stage"] == "C2":
            if len(joint) != job["steps"]:
                return False
        elif joint:
            return False
        start = datetime.fromisoformat(expected_protocol["default_start_timestamp"])
        reward_sums = {name: 0.0 for name in ("agent_reward", "comfort_loss", "energy_loss", "carbon_loss")}
        for index, row in enumerate(reward, start=1):
            expected_time = (start + timedelta(minutes=5 * index)).strftime("%Y-%m-%d %H:%M:%S")
            expected_pre_action_time = (
                start + timedelta(minutes=5 * (index - 1))
            ).strftime("%Y-%m-%d %H:%M:%S")
            diag = diagnostics[index - 1]
            if (
                int(row["step"]) != index
                or int(diag["step"]) != index
                or row["timestamp"] != expected_time
                or diag["timestamp"] != expected_pre_action_time
                or diag["next_timestamp"] != expected_time
                or diag["phase"] != "pre_action_observation"
            ):
                return False
            for field in (
                "zone_ids_json",
                "zone_temperature_sensor_k_json",
                "comfort_low_sensor_k_json",
                "comfort_high_sensor_k_json",
                "continuous_action_normalized_json",
                "discrete_action_json",
            ):
                if not diag[field]:
                    return False
            zones = json.loads(diag["zone_ids_json"])
            temperatures = json.loads(diag["zone_temperature_sensor_k_json"])
            lows = json.loads(diag["comfort_low_sensor_k_json"])
            highs = json.loads(diag["comfort_high_sensor_k_json"])
            if not zones or not (len(zones) == len(temperatures) == len(lows) == len(highs)):
                return False
            if any(
                item is None or not np.isfinite(float(item))
                for values in (temperatures, lows, highs)
                for item in values
            ):
                return False
            continuous = json.loads(diag["continuous_action_normalized_json"])
            discrete = json.loads(diag["discrete_action_json"])
            if not continuous or not discrete:
                return False
            if any(not np.isfinite(float(value)) for value in continuous.values()):
                return False
            if any(int(value) not in (0, 1) for value in discrete.values()):
                return False
            values = {name: float(row[name]) for name in REWARD_NUMERIC_FIELDS}
            if not all(np.isfinite(value) for value in values.values()):
                return False
            if not np.isclose(values["loss"], -values["agent_reward"], rtol=1e-7, atol=1e-9):
                return False
            if not np.isclose(
                values["comfort_loss"] + values["energy_loss"] + values["carbon_loss"],
                values["loss"],
                rtol=1e-5,
                atol=1e-7,
            ):
                return False
            for name in reward_sums:
                reward_sums[name] += values[name]
            if job["stage"] == "C2":
                joint_row = joint[index - 1]
                if (
                    int(joint_row["step"]) != index
                    or joint_row["variant"] != job["variant"]
                    or int(joint_row["plant_mapper_calls"]) != 1
                    or int(joint_row["joint_map_calls"]) != int(job["variant"] == "joint_on")
                ):
                    return False
                if any(
                    not np.isfinite(float(joint_row[name]))
                    for name in JOINT_DIAGNOSTIC_COLUMNS[3:]
                ):
                    return False
        mean_reward = reward_sums["agent_reward"] / job["steps"]
        if not np.isclose(float(summary["mean_reward"]), mean_reward, rtol=1e-7, atol=1e-9):
            return False
        if not np.isclose(float(summary["loss"]), -mean_reward, rtol=1e-7, atol=1e-9):
            return False
        for key in ("comfort_loss", "energy_loss", "carbon_loss"):
            if not np.isclose(
                float(summary[key]), reward_sums[key] / job["steps"], rtol=1e-7, atol=1e-9
            ):
                return False
        integrity = json.loads((attempt / "run_integrity.json").read_text(encoding="utf-8"))
        expected_artifacts = set(required_files) - {"run_integrity.json"}
        artifact_hashes = integrity.get("artifact_sha256", {})
        if set(artifact_hashes) != expected_artifacts:
            return False
        for name, digest in artifact_hashes.items():
            if not (attempt / name).is_file() or sha256_file(attempt / name) != digest:
                return False
        return True
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def matching_completed_attempts(
    output_root: Path,
    job: dict[str, Any],
    protocol: dict[str, Any],
) -> list[Path]:
    run_root = output_root / "runs" / job["run_id"]
    if not run_root.is_dir():
        return []
    attempts = sorted(
        (path for path in run_root.iterdir() if path.is_dir() and path.name.startswith("attempt-")),
        key=lambda path: path.name,
    )
    return [path for path in attempts if _verify_attempt(path, job, protocol)]


def _next_attempt_dir(output_root: Path, run_id: str) -> Path:
    run_root = output_root / "runs" / run_id
    run_root.mkdir(parents=True, exist_ok=True)
    numbers = []
    for child in run_root.iterdir():
        match = re.fullmatch(r"attempt-(\d{3,})", child.name)
        if match and child.is_dir():
            numbers.append(int(match.group(1)))
    number = max(numbers, default=0) + 1
    return run_root / f"attempt-{number:03d}"


def _write_integrity(attempt: Path) -> None:
    names = (
        "protocol.json",
        "progress.json",
        "summary.json",
        "reward_components.csv",
        "diagnostics.csv",
        "joint_mapper_diagnostics.csv",
        "stdout.log",
        "stderr.log",
    )
    hashes = {
        name: sha256_file(attempt / name)
        for name in names
        if (attempt / name).is_file()
    }
    atomic_json(attempt / "run_integrity.json", {"artifact_sha256": hashes})


def _ensure_frozen_files(
    output_root: Path,
    plan_path: Path,
    plan_sha256: str,
    environment: dict[str, Any],
) -> str:
    output_root.mkdir(parents=True, exist_ok=True)
    frozen_path = output_root / "plan_frozen.json"
    if frozen_path.exists():
        if sha256_file(frozen_path) != plan_sha256:
            raise RuntimeError("Frozen extension plan differs from the source plan; refusing to overwrite it")
    else:
        temporary = frozen_path.with_suffix(".json.tmp")
        temporary.write_bytes(plan_path.read_bytes())
        temporary.replace(frozen_path)
    environment_path = output_root / "environment.json"
    environment_envelope = {
        **environment,
        "environment_sha256": sha256_json(environment),
        "extension_plan_sha256": plan_sha256,
    }
    if environment_path.exists():
        existing = json.loads(environment_path.read_text(encoding="utf-8"))
        if (
            existing.get("environment_sha256") != environment_envelope["environment_sha256"]
            or existing.get("extension_plan_sha256") != plan_sha256
        ):
            raise RuntimeError("Current runtime/source fingerprint differs from the frozen extension environment")
    else:
        atomic_json(environment_path, environment_envelope)
    return environment_envelope["environment_sha256"]


def _make_lock(lock_path: Path) -> int:
    try:
        descriptor = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(
            f"Another suite writer may be active; inspect/remove only this stale lock after verification: {lock_path}"
        ) from exc
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(json.dumps({"pid": os.getpid(), "started_at": datetime.now(timezone.utc).isoformat()}))
        stream.flush()
        os.fsync(stream.fileno())
    return os.getpid()


def _create_parity_sequence(seed: int, suite_id: str) -> dict[str, Any]:
    from evaluate_report_extension import _validate_action
    from report_ablation import (
        JointMapMonitor,
        make_stateful_parity_sequence,
        make_joint_off,
        verify_joint_on_parity,
        joint_on_provenance,
    )
    from smart_buildings import evaluate as ev

    plan = load_plan()
    c2 = plan["stages"]["C2"]
    details = []
    for scenario in c2["scenarios"]:
        config = ROOT / f"smart_buildings/training_scenarios/{scenario['case']}/config.gin"
        random.seed(seed)
        np.random.seed(seed)
        env = ev.load_hybrid_environment(config)
        env.metrics_path = None
        try:
            metadata = ev.create_building_meta_data(env, config.parent)
            metadata["occupancy_normalization_constant"] = env.occupancy_normalization_constant
            action_spec = env.action_spec()
            observation, _ = env.reset()
            sequence = make_stateful_parity_sequence(observation, metadata)
            parity = verify_joint_on_parity(
                ev.POLICY_MAP["joint_economizer"],
                metadata,
                action_spec,
                sequence,
                lambda action, spec: _validate_action(action, spec, ev),
            )
            off_policy = ev.POLICY_MAP["joint_economizer"](metadata, action_spec)
            on_provenance = joint_on_provenance(off_policy)
            plant = off_policy._controller._controller.core.plant
            before_keys = set(plant.__dict__)
            off_provenance = make_joint_off(off_policy)
            changed_keys = set(plant.__dict__) - before_keys
            if changed_keys != {"map_intervals"}:
                raise AssertionError(f"joint_off changed unexpected plant state: {sorted(changed_keys)}")
            if off_provenance["parent_class"] != "FlowMixPlant":
                raise AssertionError("joint_off did not retain the FlowMixPlant mapper")
            variant_checks = {}
            for variant in ("joint_on", "joint_off"):
                monitored_policy = ev.POLICY_MAP["joint_economizer"](metadata, action_spec)
                monitor = JointMapMonitor(monitored_policy, variant)
                per_step = []
                try:
                    for state in sequence:
                        action = _validate_action(monitored_policy.get_action(state.copy()), action_spec, ev)
                        if not np.isfinite(action["continuous_action"]).all() or not np.isfinite(
                            action["discrete_action"]
                        ).all():
                            raise ValueError(f"{variant} preflight produced a non-finite action")
                        per_step.append(monitor.finish_step())
                    expected_joint_calls = int(variant == "joint_on")
                    if any(
                        row["plant_mapper_calls"] != 1
                        or row["joint_map_calls"] != expected_joint_calls
                        for row in per_step
                    ):
                        raise AssertionError(f"{variant} mapper-call diagnostics are inconsistent")
                    variant_checks[variant] = {
                        "steps_checked": len(per_step),
                        "monitor_totals": monitor.totals_snapshot(),
                        "selected_mapper": monitor.provenance,
                    }
                finally:
                    monitor.restore()
            details.append(
                {
                    "scenario": scenario["case"],
                    "config_sha256": sha256_file(config),
                    "parity": parity,
                    "joint_on_provenance": on_provenance,
                    "joint_off_provenance": off_provenance,
                    "changed_instance_attributes": sorted(changed_keys),
                    "environment_steps": 0,
                    "reward_calls": 0,
                    "monitor_preflight": variant_checks,
                }
            )
        finally:
            env.close()
    return {
        "status": "passed",
        "suite_id": suite_id,
        "simulator_steps": 0,
        "scenarios": details,
    }


def _verify_baseline_registry_constructors(seed: int) -> dict[str, Any]:
    from evaluate_report_extension import construct_policy
    from smart_buildings import evaluate as ev

    config = ROOT / "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin"
    random.seed(seed)
    np.random.seed(seed)
    env = ev.load_hybrid_environment(config)
    env.metrics_path = None
    try:
        metadata = ev.create_building_meta_data(env, config.parent)
        metadata["occupancy_normalization_constant"] = env.occupancy_normalization_constant
        action_spec = env.action_spec()
        constructed = {}
        for method in BASELINE_MANIFEST:
            policy = construct_policy(method, "C1", metadata, action_spec, ev)
            constructed[method] = {
                "class": f"{type(policy).__module__}.{type(policy).__qualname__}",
                "registered_name": ev.get_policy_name(policy, method),
                "role": BASELINE_MANIFEST[method]["role"],
            }
        return {
            "status": "passed",
            "scenario": "building_train_1/fairbanks_1",
            "methods": constructed,
            "environment_steps": 0,
            "policy_actions": 0,
            "reward_calls": 0,
        }
    finally:
        env.close()


def _attempt_is_complete_after_process(attempt: Path, job: dict[str, Any], protocol: dict[str, Any]) -> bool:
    _write_integrity(attempt)
    return _verify_attempt(attempt, job, protocol)


def run_suite(args: argparse.Namespace) -> int:
    plan_path = args.plan.resolve()
    plan = load_plan(plan_path)
    errors = validate_plan(plan)
    if errors:
        raise ValueError("Extension plan validation failed:\n- " + "\n- ".join(errors))
    jobs = expand_jobs(plan)
    stage_jobs = jobs if args.stage is None else [job for job in jobs if job["stage"] == args.stage]
    if args.preflight_only:
        if args.check_only:
            raise ValueError("--preflight-only and --check-only cannot be combined")
        output_root = (ROOT / plan["output_root"]).resolve()
        plan_sha = sha256_file(plan_path)
        environment = environment_fingerprint()
        environment_sha = sha256_json(environment)
        suite_id = sha256_json({"plan_sha256": plan_sha, "environment_sha256": environment_sha})
        preflight_path = output_root / f"joint_ablation_preflight_{environment_sha[:12]}.json"
        if preflight_path.exists():
            existing = json.loads(preflight_path.read_text(encoding="utf-8"))
            if (
                existing.get("extension_plan_sha256") != plan_sha
                or existing.get("environment_sha256") != environment_sha
                or existing.get("status") != "passed"
            ):
                raise RuntimeError("Existing joint-ablation preflight is incompatible; refusing to overwrite")
            print(f"Joint-ablation preflight already passed: {preflight_path}")
            return 0
        preflight = _create_parity_sequence(plan["random_seed"], suite_id)
        preflight["baseline_registry"] = _verify_baseline_registry_constructors(plan["random_seed"])
        preflight["extension_plan_sha256"] = plan_sha
        preflight["environment_sha256"] = environment_sha
        atomic_json(preflight_path, preflight)
        print(json.dumps(preflight, indent=2))
        return 0
    if args.check_only:
        environment = environment_fingerprint()
        output_root = (ROOT / plan["output_root"]).resolve()
        old_root = (ROOT / plan["existing_suite_root"]).resolve()
        existing_attempts = sum(
            1
            for job in jobs
            for _ in (output_root / "runs" / job["run_id"]).glob("attempt-*")
        ) if output_root.is_dir() else 0
        print(json.dumps(
            {
                "check_only": True,
                "simulator_steps": 0,
                "output_root": str(output_root),
                "existing_suite_root_preserved": str(old_root),
                "plan_sha256": sha256_file(plan_path),
                "source_sha256": environment["source_sha256"],
                "baseline_manifest": {
                    name: {
                        "role": spec["role"],
                        "source": spec["source"],
                        "sha256": sha256_file(ROOT / spec["source"]),
                    }
                    for name, spec in BASELINE_MANIFEST.items()
                },
                "stages": {
                    name: {
                        "enabled": value["enabled"],
                        "runs": value["expected_runs"],
                        "steps": value["expected_steps"],
                    }
                    for name, value in plan["stages"].items()
                },
                "planned_runs": len(jobs),
                "planned_steps": sum(job["steps"] for job in jobs),
                "selected_stage": args.stage,
                "selected_stage_runs": len(stage_jobs),
                "existing_attempt_directories_preserved": existing_attempts,
            },
            indent=2,
        ))
        return 0
    if args.stage is None:
        raise ValueError("--stage C1 or --stage C2 is required unless --check-only is used")
    if args.stage == "C3":
        raise ValueError("C3 is disabled; it requires a separate explicit user decision")
    if args.max_runs is not None and args.max_runs < 1:
        raise ValueError("--max-runs must be positive")

    output_root = (ROOT / plan["output_root"]).resolve()
    plan_sha = sha256_file(plan_path)
    environment = environment_fingerprint()
    environment_sha = _ensure_frozen_files(output_root, plan_path, plan_sha, environment)
    suite_id = sha256_json({"plan_sha256": plan_sha, "environment_sha256": environment_sha})
    expected_protocols = {
        job["run_id"]: make_protocol(job, plan, plan_sha, suite_id, environment)
        for job in jobs
    }

    lock_path = output_root / ".run_report_extension.lock"
    lock_pid = _make_lock(lock_path)
    stop_file = (
        args.stop_file.resolve()
        if args.stop_file is not None
        else output_root / "STOP_AFTER_CURRENT_RUN"
    )
    stop_requested = {"value": False}

    def request_stop(_signum, _frame):
        stop_requested["value"] = True
        print("Stop requested; waiting for the current run to finish.", flush=True)

    previous_handler = signal.signal(signal.SIGINT, request_stop)
    current_run: str | None = None
    status = "running"
    completed_this_invocation = 0
    failed_run: str | None = None
    try:
        if args.stage == "C2":
            pending_before_preflight = [
                job for job in stage_jobs
                if not (
                    args.resume
                    and matching_completed_attempts(
                        output_root, job, expected_protocols[job["run_id"]]
                    )
                )
            ]
            if pending_before_preflight:
                preflight_path = output_root / f"joint_ablation_preflight_{environment_sha[:12]}.json"
                if preflight_path.exists():
                    existing = json.loads(preflight_path.read_text(encoding="utf-8"))
                    if (
                        existing.get("extension_plan_sha256") != plan_sha
                        or existing.get("environment_sha256") != environment_sha
                        or existing.get("status") != "passed"
                    ):
                        raise RuntimeError("Existing joint-ablation preflight is incompatible; refusing to overwrite")
                else:
                    preflight = _create_parity_sequence(plan["random_seed"], suite_id)
                    preflight["baseline_registry"] = _verify_baseline_registry_constructors(
                        plan["random_seed"]
                    )
                    preflight["extension_plan_sha256"] = plan_sha
                    preflight["environment_sha256"] = environment_sha
                    atomic_json(preflight_path, preflight)

        pending = []
        for job in stage_jobs:
            if args.resume and matching_completed_attempts(
                output_root,
                job,
                expected_protocols[job["run_id"]],
            ):
                print(f"RESUME skip complete protocol: {job['run_id']}", flush=True)
            else:
                pending.append(job)
        if args.max_runs is not None:
            pending = pending[: args.max_runs]

        for job in pending:
            if stop_requested["value"] or stop_file.exists():
                status = "stopped_before_next_run"
                break
            current_run = job["run_id"]
            attempt = _next_attempt_dir(output_root, current_run)
            attempt.mkdir(parents=False, exist_ok=False)
            protocol = expected_protocols[current_run]
            atomic_json(attempt / "protocol.json", protocol)
            command = [
                sys.executable,
                str(WORKER_PATH),
                "--protocol",
                str(attempt / "protocol.json"),
                "--config",
                str(ROOT / job["config"]),
                "--output",
                str(attempt),
                "--run-id",
                job["run_id"],
                "--stage",
                job["stage"],
                "--method",
                job["method"],
                "--scenario",
                job["scenario"],
                "--steps",
                str(job["steps"]),
                "--seed",
                str(job["random_seed"]),
                "--progress-interval",
                str(plan["progress_interval_steps"]),
            ]
            if job["variant"]:
                command.extend(("--variant", job["variant"]))
            creationflags = 0
            if os.name == "nt":
                creationflags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
            with (attempt / "stdout.log").open("wb") as stdout_stream, (
                attempt / "stderr.log"
            ).open("wb") as stderr_stream:
                process = subprocess.Popen(
                    command,
                    cwd=str(ROOT),
                    stdout=stdout_stream,
                    stderr=stderr_stream,
                    creationflags=creationflags,
                )
                while process.poll() is None:
                    time.sleep(0.5)
                    if stop_file.exists():
                        stop_requested["value"] = True
                return_code = process.returncode
            completed_this_invocation += 1
            if return_code == 0 and _attempt_is_complete_after_process(
                attempt, job, protocol
            ):
                print(
                    f"COMPLETE {current_run}: {job['steps']} steps "
                    f"({attempt.relative_to(output_root)})",
                    flush=True,
                )
            else:
                failed_run = current_run
                if not (attempt / "summary.json").is_file():
                    atomic_json(
                        attempt / "summary.json",
                        {
                            "status": "error",
                            "run_id": current_run,
                            "method": job["method"],
                            "variant": job["variant"],
                            "scenario": job["scenario"],
                            "completed_steps": 0,
                            "requested_steps": job["steps"],
                            "error": f"worker exited with code {return_code} before writing summary",
                            "protocol_sha256": protocol["protocol_sha256"],
                            "suite_id": suite_id,
                        },
                    )
                if not (attempt / "progress.json").is_file():
                    atomic_json(
                        attempt / "progress.json",
                        {
                            "method": job["method"],
                            "variant": job["variant"],
                            "scenario": job["scenario"],
                            "status": "error",
                            "completed_steps": 0,
                            "requested_steps": job["steps"],
                            "last_update": datetime.now(timezone.utc).isoformat(),
                            "error": f"worker exited with code {return_code}",
                        },
                    )
                _write_integrity(attempt)
                status = "error"
                print(
                    f"ERROR {current_run}: worker exit {return_code}; stopping suite.",
                    flush=True,
                )
                break
            current_run = None
            if stop_requested["value"] or stop_file.exists():
                status = "stopped_after_current_run"
                break
        else:
            status = "stage_complete"

        complete_run_ids = []
        complete_steps = 0
        for job in jobs:
            valid = matching_completed_attempts(
                output_root,
                job,
                expected_protocols[job["run_id"]],
            )
            if valid:
                complete_run_ids.append(job["run_id"])
                complete_steps += job["steps"]
        if len(complete_run_ids) == len(jobs):
            status = "complete"
        elif status == "stage_complete":
            status = "stage_complete"
        suite_status = {
            "status": status,
            "suite_id": suite_id,
            "extension_plan_sha256": plan_sha,
            "environment_sha256": environment_sha,
            "expected_runs": len(jobs),
            "expected_steps": sum(job["steps"] for job in jobs),
            "completed_runs": len(complete_run_ids),
            "completed_steps": complete_steps,
            "completed_run_ids": complete_run_ids,
            "selected_stage": args.stage,
            "selected_stage_runs": len(stage_jobs),
            "runs_completed_this_invocation": completed_this_invocation,
            "failed_run": failed_run,
            "stop_requested_after_current_run": status in {
                "stopped_after_current_run",
                "stopped_before_next_run",
            },
            "stop_file": str(stop_file),
            "simulator_state_resume_supported": False,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        atomic_json(output_root / "suite_status.json", suite_status)
        print(json.dumps(suite_status, indent=2), flush=True)
        return 0 if failed_run is None else 2
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "During a run, create results/report_extension/STOP_AFTER_CURRENT_RUN or press Ctrl+C; "
            "the current subprocess is allowed to finish before the suite stops."
        ),
    )
    parser.add_argument("--plan", type=Path, default=PLAN_PATH)
    parser.add_argument("--stage", choices=("C1", "C2", "C3"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-runs", type=int)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Verify C2 registry parity and joint-off isolation without stepping the simulator",
    )
    parser.add_argument("--stop-file", type=Path)
    args = parser.parse_args()
    return run_suite(args)


if __name__ == "__main__":
    raise SystemExit(main())

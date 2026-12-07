"""Shared, deterministic protocol helpers for the report evaluation suite."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import re
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "smart_buildings" / "baselines" / "transfer_policy.py"
PLAN_PATH = Path(__file__).resolve().parent / "report_plan.json"
POLICY_SOURCES = (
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
    "experiments/notebook_tools.py",
    "experiments/report_common.py",
    "experiments/run_report_suite.py",
)
PACKAGE_NAMES = (
    "numpy",
    "pandas",
    "gin-config",
    "gymnasium",
    "matplotlib",
    "scipy",
    "protobuf",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_plan(path: Path = PLAN_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_id(stage: str, method: str, case: str) -> str:
    return f"{stage}__{method}__{case.replace('/', '__')}"


def expand_jobs(plan: dict[str, Any]) -> list[dict[str, Any]]:
    jobs = []
    for stage_name in ("A", "B"):
        stage = plan["stages"][stage_name]
        for scenario in stage["scenarios"]:
            case = scenario["case"]
            building, weather = case.split("/", 1)
            for method in stage["methods"]:
                jobs.append(
                    {
                        "run_id": run_id(stage_name, method, case),
                        "stage": stage_name,
                        "method": method,
                        "case": case,
                        "building": building,
                        "weather": weather,
                        "role": scenario["role"],
                        "config": f"smart_buildings/training_scenarios/{case}/config.gin",
                        "steps": int(stage["steps"]),
                        "random_seed": int(plan["random_seed"]),
                        "start_timestamp_policy": plan["start_timestamp_policy"],
                    }
                )
    return jobs


def validate_plan(plan: dict[str, Any], root: Path = ROOT) -> list[str]:
    """Validate the frozen matrix, registered method names, and all input files."""
    if plan.get("schema_version") != 1:
        raise ValueError(f"Unsupported report plan schema: {plan.get('schema_version')!r}")
    expected_a = (8, 4, 864)
    expected_b = (3, 4, 2016)
    for stage_name, expected in (("A", expected_a), ("B", expected_b)):
        stage = plan["stages"][stage_name]
        actual = (len(stage["methods"]), len(stage["scenarios"]), int(stage["steps"]))
        if actual != expected:
            raise ValueError(f"Stage {stage_name} matrix {actual} does not match {expected}")
    jobs = expand_jobs(plan)
    if len(jobs) != int(plan["expected_total_runs"]):
        raise ValueError(f"Expected {plan['expected_total_runs']} runs; plan expands to {len(jobs)}")
    total_steps = sum(job["steps"] for job in jobs)
    if total_steps != int(plan["expected_total_steps"]):
        raise ValueError(
            f"Expected {plan['expected_total_steps']} steps; plan expands to {total_steps}"
        )
    ids = [job["run_id"] for job in jobs]
    if len(ids) != len(set(ids)):
        raise ValueError("Plan contains duplicate run IDs")
    benchmarks = list(plan["benchmark_run_ids"])
    if len(benchmarks) != 4 or len(set(benchmarks)) != 4:
        raise ValueError("Benchmark stage must identify four unique runs")
    if not set(benchmarks).issubset(ids):
        raise ValueError("Benchmark run IDs must refer to stage A jobs")
    if plan["baseline_method"] not in plan["stages"]["A"]["methods"]:
        raise ValueError("Baseline method must be included in stage A")

    sys.path.insert(0, str(root))
    from smart_buildings.baselines.transfer_policy import METHODS

    errors = []
    requested_methods = {
        method
        for stage in plan["stages"].values()
        for method in stage["methods"]
    }
    unknown = sorted(requested_methods - set(METHODS))
    if unknown:
        raise ValueError(f"Unregistered policy methods: {unknown}")
    for job in jobs:
        config = root / job["config"]
        if not config.is_file():
            errors.append(f"Missing scenario config: {job['config']}")
            continue
        assets = referenced_config_assets(config, root)
        for asset in assets:
            if not (root / asset["path"]).is_file():
                errors.append(f"Missing config dependency {asset['path']} ({job['case']})")
    policy_path = root / plan["policy_module"]
    if not policy_path.is_file():
        errors.append(f"Missing policy module: {plan['policy_module']}")
    return errors


def referenced_config_assets(config_path: Path, root: Path = ROOT) -> list[dict[str, str]]:
    """Hash the scenario config and the file-backed inputs it explicitly names."""
    text = config_path.read_text(encoding="utf-8")
    assets = [{"path": config_path.resolve().relative_to(root.resolve()).as_posix(),
               "sha256": sha256_file(config_path)}]
    references = {}
    for name in ("weather_csv_path", "floor_plan_filepath", "zone_map_filepath"):
        match = re.search(
            rf"^\s*{re.escape(name)}\s*=\s*['\"]([^'\"]+)['\"]",
            text,
            flags=re.MULTILINE,
        )
        if match:
            references[name] = match.group(1).replace("\\", "/")
    for name, relative_path in sorted(references.items()):
        path = (root / relative_path).resolve()
        try:
            relative = path.relative_to(root.resolve()).as_posix()
        except ValueError as exc:
            raise ValueError(f"Config dependency escapes workspace: {relative_path}") from exc
        assets.append({"path": relative, "sha256": sha256_file(path)})
    return assets


def environment_fingerprint(root: Path = ROOT) -> dict[str, Any]:
    source_hashes = {}
    for relative in POLICY_SOURCES:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Required report-suite source missing: {relative}")
        source_hashes[relative] = sha256_file(path)
    packages = {}
    for name in PACKAGE_NAMES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": sys.version,
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "packages": packages,
        "source_sha256": source_hashes,
    }


def config_start_timestamp(config_path: Path) -> str:
    text = config_path.read_text(encoding="utf-8")
    match = re.search(r"^\s*start_timestamp\s*=\s*['\"]([^'\"]+)['\"]", text, re.MULTILINE)
    if not match:
        raise ValueError(f"Could not identify default start_timestamp in {config_path}")
    return match.group(1)


def config_random_seeds(config_path: Path) -> dict[str, int | None]:
    text = config_path.read_text(encoding="utf-8")
    match = re.search(
        r"^\s*StochasticConvectionSimulator\.seed\s*=\s*(\d+|None)\s*$",
        text,
        re.MULTILINE,
    )
    if not match:
        raise ValueError(f"Could not identify stochastic-convection seed in {config_path}")
    convection_seed = None if match.group(1) == "None" else int(match.group(1))
    return {
        "python_and_numpy_process_seed": int(load_plan()["random_seed"]),
        "stochastic_convection_seed": convection_seed,
        "occupancy_seed": 17321,
        "occupancy_seed_source": "RandomizedArrivalDepartureOccupancy constructor default",
    }


def make_run_protocol(
    job: dict[str, Any],
    plan: dict[str, Any],
    environment: dict[str, Any],
    root: Path = ROOT,
) -> dict[str, Any]:
    config_path = root / job["config"]
    policy_path = root / plan["policy_module"]
    protocol = {
        **job,
        "policy_module": plan["policy_module"],
        "method_sha256": sha256_file(policy_path),
        "config_dependencies": referenced_config_assets(config_path, root),
        "default_start_timestamp": config_start_timestamp(config_path),
        "random_seeds": config_random_seeds(config_path),
        "environment": environment,
    }
    protocol["protocol_sha256"] = sha256_json(protocol)
    return protocol


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + "\n"

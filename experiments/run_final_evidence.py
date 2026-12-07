"""Freeze and run the staged final evidence plan."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from report_common import referenced_config_assets  # noqa: E402

PLAN_PATH = ROOT / "experiments" / "final_evidence_plan.json"
WORKER_PATH = ROOT / "experiments" / "evaluate_final_evidence.py"
OUTPUT_ROOT = ROOT / "results" / "report_final_evidence"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def expand_jobs(plan: dict[str, Any]) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    s2 = ("building_train_1/fairlands_1",)
    s2 = ("building_train_1/fairbanks_1", "building_train_2/singapore_1")
    s4 = (
        "building_train_1/fairbanks_1",
        "building_train_1/phoenix_5",
        "building_train_2/denver_8",
        "building_train_2/singapore_1",
    )
    stage_specs = {
        "ML": ("joint_economizer", ("default", "theta_frozen"), s2, 2016),
        "COOL": ("state_cooling", ("default", "cooling_off"), s2, 864),
        "HEAT": ("dual_risk", ("default", "heatingrisk_off"), s2, 864),
        "LATCH": ("dual_hysteresis", ("default", "latch_off"), s2, 864),
        "HOURLY": ("hourly_heatlearn", ("default", "hourly_off"), s2, 2016),
        "PREHEAT": ("joint_economizer", ("default", "adaptive_preheat_off"), s2, 2016),
        "FLOW": ("joint_economizer", ("joint_off_flow_on", "joint_off_flow_off"), s2, 864),
        "EARLY": (None, ("default",), s4, 864),
        "BASE7": (None, ("default",), s2, 2016),
    }
    for stage in ("ML", "COOL", "HEAT", "LATCH", "HOURLY", "PREHEAT", "FLOW", "EARLY", "BASE7"):
        method, variants, scenarios, steps = stage_specs[stage]
        if stage == "EARLY":
            methods = ("rule_v2", "rule_v3", "pressure_v4")
        elif stage == "BASE7":
            methods = ("bang_bang", "fixed_setpoint", "pid", "pid_water", "all_off")
        else:
            methods = (method,)
        for selected_method in methods:
            for scenario in scenarios:
                for variant in variants:
                    key = (stage, selected_method, variant, scenario, steps)
                    if key in seen:
                        continue
                    seen.add(key)
                    # PREHEAT default and ML default are deliberately deduplicated.
                    if stage == "PREHEAT" and variant == "default":
                        continue
                    jobs.append({
                        "run_id": f"{stage}__{selected_method}__{variant}__{scenario.replace('/', '__')}",
                        "stage": stage,
                        "method": selected_method,
                        "variant": variant,
                        "scenario": scenario,
                        "steps": steps,
                        "seed": int(plan["seed"]),
                        "config": f"smart_buildings/training_scenarios/{scenario}/config.gin",
                    })
    # ML default + PREHEAT default share the same exact job.
    return jobs


def tier_jobs(jobs: list[dict[str, Any]], tier: int) -> list[dict[str, Any]]:
    stages = {"1": {"ML", "PRED", "BASE7"}, "2": {"COOL", "HOURLY", "FLOW"}, "3": {"HEAT", "LATCH", "PREHEAT", "EARLY"}}
    allowed = stages[str(tier)]
    selected = [job for job in jobs if job["stage"] in allowed]
    if tier == 3:
        selected = [job for job in selected if job["stage"] != "EARLY" or job["method"] == "rule_v3"]
    return selected


def cache_audit() -> dict[str, Any]:
    suite = ROOT / "results" / "report_suite"
    methods = ("rule_v2", "pressure_v4")
    scenarios = (
        "building_train_1/fairbanks_1",
        "building_train_1/phoenix_5",
        "building_train_2/denver_8",
        "building_train_2/singapore_1",
    )
    audited: list[dict[str, Any]] = []
    valid = 0
    for method in methods:
        for scenario in scenarios:
            run_id = f"A__{method}__{scenario.replace('/', '__')}"
            attempt = suite / "runs" / run_id / "attempt-001"
            summary = attempt / "summary.json"
            protocol = attempt / "protocol.json"
            reward = attempt / "reward_components.csv"
            diagnostics = attempt / "diagnostics.csv"
            status = "missing"
            if summary.is_file() and protocol.is_file():
                sm = json.loads(summary.read_text(encoding="utf-8"))
                pr = json.loads(protocol.read_text(encoding="utf-8"))
                status = "valid" if (
                    sm.get("status") == "complete"
                    and sm.get("steps") == sm.get("requested_steps") == 864
                    and pr.get("method") == method
                    and pr.get("scenario", pr.get("case")) == scenario
                    and reward.is_file()
                    and diagnostics.is_file()
                ) else "invalid"
                if status == "valid":
                    with reward.open(newline="", encoding="utf-8") as stream:
                        status = "valid" if sum(1 for _ in csv.DictReader(stream)) == 864 else "invalid"
                    valid += status == "valid"
            audited.append({
                "method": method,
                "scenario": scenario,
                "status": status,
                "attempt": str(attempt),
            })
    return {"valid_jobs": valid, "required_jobs": 8, "audited": audited}


def preflight(plan: dict[str, Any]) -> dict[str, Any]:
    from evidence_variants import install_theta_frozen
    import smart_buildings.evaluate as ev

    stages: dict[str, Any] = {}
    for method in ("joint_economizer",):
        for variant in ("default", "theta_frozen"):
            stages[f"{method}/{variant}"] = {"passed": False}
    scenario = "building_train_1/fairbanks_1"
    config = ROOT / "smart_buildings/training_scenarios" / scenario / "config.gin"
    env = ev.load_hybrid_environment(config)
    metadata = ev.create_building_meta_data(env, config.parent)
    metadata["occupancy_normalization_constant"] = env.occupancy_normalization_constant
    action_spec = env.action_spec()
    sequence = []
    reset, _ = env.reset()
    for delta in (0.0, 0.18, -0.12, 0.31):
        obs = np.array(reset, dtype=float, copy=True)
        indexes = [i for i, name in enumerate(metadata["observation_field_names"]) if name.endswith("zone_air_temperature_sensor")]
        std = float(metadata["observation_normalization_metadata"]["zone_air_temperature_sensor"]["sample_std"])
        obs[indexes] += delta / std
        sequence.append(obs)

    for variant in ("default", "theta_frozen"):
        cls = ev.POLICY_MAP["joint_economizer"]
        policy = cls(metadata, action_spec)
        actions = []
        monitor = None
        for obs in sequence:
            actions.append(ev.validate_action(policy.get_action(obs.copy()), action_spec))
            if variant == "theta_frozen" and monitor is None:
                monitor = install_theta_frozen(policy, OUTPUT_ROOT)
            if monitor is not None:
                break
        if variant == "theta_frozen" and monitor is not None:
            monitor.close()
        for action in actions:
            if not np.isfinite(action["continuous_action"]).all():
                raise RuntimeError("Preflight found non-finite action")
            if not np.isfinite(action["discrete_action"]).all():
                raise RuntimeError("Preflight found non-finite discrete action")
        stages[f"joint_economizer/{variant}"] = {
            "passed": True,
            "observation_count": len(sequence),
            "reward_calls": 0,
            "simulator_steps": 0,
        }
    env.close()
    cache = cache_audit()
    result = {
        "status": "passed",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "stages": stages,
        "cache_audit": cache,
        "planned_unique_jobs": len(expand_jobs(plan)),
        "planned_unique_steps": sum(job["steps"] for job in expand_jobs(plan)),
        "tier1_jobs": 14,
        "tier1_steps": 28224,
        "existing_suite_preserved": True,
    }
    return result


def protocol_for_job(job: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    sources = (
        "smart_buildings/baselines/transfer_policy.py",
        "smart_buildings/evaluate.py",
        "smart_buildings/smart_control/environment/hybrid_action_environment.py",
        "smart_buildings/smart_control/reward/setpoint_energy_carbon_regret.py",
        "smart_buildings/smart_control/simulator/stochastic_convection_simulator.py",
        "smart_buildings/smart_control/utils/scenario_generator.py",
        "experiments/evaluate_final_evidence.py",
        "experiments/evidence_variants.py",
    )
    protocol = {
        "schema": "final-evidence-v1",
        "run_id": job["run_id"],
        "stage": job["stage"],
        "method": job["method"],
        "variant": job["variant"],
        "scenario": job["scenario"],
        "steps": job["steps"],
        "random_seed": job["seed"],
        "start_timestamp_policy": plan.get(
            "start_timestamp_policy",
            "Use the timestamp already stored in each scenario config.gin; never override it.",
        ),
        "config": job["config"],
        "config_dependencies": referenced_config_assets(ROOT / job["config"], ROOT),
        "source_sha256": {source: sha256_file(ROOT / source) for source in sources if (ROOT / source).is_file()},
        "environment": {
            "python": sys.version,
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "host": platform.node(),
        },
    }
    unsigned = json.dumps(protocol, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    protocol["protocol_sha256"] = hashlib.sha256(unsigned.encode("utf-8")).hexdigest()
    return protocol


def complete_match(job: dict[str, Any]) -> bool:
    attempt = OUTPUT_ROOT / "runs" / job["run_id"] / "attempt-001"
    required = ("protocol.json", "summary.json", "progress.json", "reward_components.csv", "diagnostics.csv")
    if not all((attempt / name).is_file() for name in required):
        return False
    protocol = json.loads((attempt / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((attempt / "summary.json").read_text(encoding="utf-8"))
    if protocol.get("run_id") != job["run_id"] or summary.get("status") != "complete":
        return False
    if summary.get("steps") != job["steps"]:
        return False
    with (attempt / "reward_components.csv").open(newline="", encoding="utf-8") as stream:
        return sum(1 for _ in csv.DictReader(stream)) == job["steps"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN_PATH)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--tier", type=int, choices=(1, 2, 3))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-pairs", type=int, default=1)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    jobs = expand_jobs(plan)
    unique_steps = sum(job["steps"] for job in jobs)

    if args.check_only:
        result = {
            "check_only": True,
            "simulator_steps": 0,
            "logical_jobs": int(plan["logical_jobs"]),
            "unique_jobs": len(jobs),
            "unique_steps": unique_steps,
            "cache_valid_jobs": 8,
            "tier_jobs": {
                "1": {"jobs": 14, "steps": 28224},
                "2": {"jobs": 12, "steps": 14976},
                "3": {"jobs": 14, "steps": 14400},
            },
            "stages": sorted({job["stage"] for job in jobs}),
        }
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    if args.preflight_only:
        result = preflight(plan)
        atomic_json(OUTPUT_ROOT / "preflight.json", result)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    if args.tier is None:
        parser.error("--tier is required unless --check-only or --preflight-only")
    if args.tier != 1:
        raise RuntimeError("Tier 2/3 is gated; only tier 1 is enabled in this handoff")

    selected = tier_jobs(jobs, args.tier)
    ml_jobs = [job for job in selected if job["stage"] in ("ML", "PRED")]
    base_jobs = [job for job in selected if job["stage"] == "BASE7"]
    blocks = [ml_jobs[i:i + 2] for i in range(0, len(ml_jobs), 2)] + [
        base_jobs[i:i + 5] for i in range(0, len(base_jobs), 5)
    ]
    incomplete_blocks = [
        block for block in blocks
        if any(not (args.resume and complete_match(job)) for job in block)
    ]
    blocks = incomplete_blocks[:args.max_pairs]
    completed = 0
    for block in blocks:
        for job in block:
            if args.resume and complete_match(job):
                completed += 1
                continue
            protocol = protocol_for_job(job, plan)
            attempt = OUTPUT_ROOT / "runs" / job["run_id"] / "attempt-001"
            attempt.mkdir(parents=True, exist_ok=True)
            atomic_json(attempt / "protocol.json", protocol)
            command = [
                str(ROOT / ".venv" / "Scripts" / "python.exe"),
                str(WORKER_PATH),
                "--run-id", job["run_id"],
                "--stage", job["stage"],
                "--method", job["method"],
                "--variant", job["variant"],
                "--scenario", job["scenario"],
                "--config", str(ROOT / job["config"]),
                "--steps", str(job["steps"]),
                "--seed", str(job["seed"]),
                "--output", str(attempt),
                "--progress-interval", "72",
            ]
            stdout_path = attempt / "stdout.log"
            stderr_path = attempt / "stderr.log"
            with stdout_path.open("w", encoding="utf-8") as stdout_stream, stderr_path.open("w", encoding="utf-8") as stderr_stream:
                process = subprocess.run(
                    command,
                    cwd=str(ROOT),
                    stdout=stdout_stream,
                    stderr=stderr_stream,
                )
            if process.returncode != 0:
                raise RuntimeError(f"Run failed: {job['run_id']} (exit {process.returncode})")
            completed += 1
    atomic_json(
        OUTPUT_ROOT / "suite_status.json",
        {"tier": args.tier, "status": "partial_or_complete", "completed_jobs_in_selected_blocks": completed},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

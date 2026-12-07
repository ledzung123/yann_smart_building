"""Run the corrected 24-job T2 strengthening matrix."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from report_common import referenced_config_assets  # noqa: E402

PLAN_PATH = ROOT / "experiments" / "strengthening_corrected_plan.json"
OUTPUT_ROOT = ROOT / "results" / "report_strengthening_corrected"
WORKER_PATH = ROOT / "experiments" / "evaluate_strengthening.py"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def expand_jobs(plan: dict[str, Any]) -> list[dict[str, Any]]:
    jobs = []
    for scenario in plan["scenarios"]:
        for variant in plan["variants"]:
            building, weather = scenario.split("/", 1)
            run_id = (
                f"T2__joint_economizer__{variant}__{building}__{weather}"
                f"__occ17321__n864__correction-20261206"
            )
            jobs.append({
                "run_id": run_id,
                "stage": "T2",
                "method": plan["method"],
                "variant": variant,
                "scenario": scenario,
                "steps": int(plan["steps"]),
                "process_seed": int(plan["seed"]),
                "occupancy_seed": int(plan["occupancy_seed"]),
                "config": f"smart_buildings/training_scenarios/{scenario}/config.gin",
                "revision": plan["revision"],
            })
    return jobs


def protocol_for_job(job: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    config = ROOT / job["config"]
    sources = (
        "smart_buildings/baselines/transfer_policy.py",
        "smart_buildings/evaluate.py",
        "smart_buildings/smart_control/environment/hybrid_action_environment.py",
        "smart_buildings/smart_control/reward/setpoint_energy_carbon_regret.py",
        "smart_buildings/smart_control/simulator/randomized_arrival_departure_occupancy.py",
        "smart_buildings/smart_control/simulator/stochastic_convection_simulator.py",
        "smart_buildings/smart_control/utils/scenario_generator.py",
        "experiments/evaluate_strengthening.py",
        "experiments/strengthening_variants.py",
        "experiments/strengthening_corrected_plan.json",
    )
    protocol = {
        "schema": "strengthening-corrected-v1",
        "revision": job["revision"],
        "run_id": job["run_id"],
        "stage": job["stage"],
        "method": job["method"],
        "variant": job["variant"],
        "scenario": job["scenario"],
        "config": job["config"],
        "config_dependencies": referenced_config_assets(config, ROOT),
        "steps": job["steps"],
        "process_seed": job["process_seed"],
        "requested_occupancy_seed": job["occupancy_seed"],
        "effective_occupancy_seed": job["occupancy_seed"],
        "effective_convection_seed": None,
        "start_timestamp_policy": "Use timestamp stored in config.gin.",
        "source_sha256": {
            source: sha256_file(ROOT / source)
            for source in sources
            if (ROOT / source).is_file()
        },
        "variant_manifest": plan["variant_manifest"][job["variant"]],
        "tolerance": plan["tolerance"],
    }
    unsigned = json.dumps(protocol, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    protocol["protocol_sha256"] = hashlib.sha256(unsigned.encode("utf-8")).hexdigest()
    return protocol


def complete_match(job: dict[str, Any], output_root: Path) -> bool:
    run_dir = output_root / "runs" / job["run_id"]
    for attempt in reversed(sorted(run_dir.glob("attempt-*"))) if run_dir.exists() else []:
        required = (
            "protocol.json", "summary.json", "progress.json",
            "reward_components.csv", "diagnostics.csv", "action_trace.csv",
            "mechanism_diagnostics.csv", "stdout.log", "stderr.log",
        )
        if not all((attempt / name).is_file() for name in required):
            continue
        protocol = json.loads((attempt / "protocol.json").read_text(encoding="utf-8"))
        summary = json.loads((attempt / "summary.json").read_text(encoding="utf-8"))
        if (
            protocol.get("revision") == job["revision"]
            and protocol.get("run_id") == job["run_id"]
            and protocol.get("variant") == job["variant"]
            and summary.get("status") == "complete"
            and summary.get("steps") == job["steps"]
        ):
            with (attempt / "reward_components.csv").open(newline="", encoding="utf-8") as stream:
                reward_count = sum(1 for _ in csv.DictReader(stream))
            with (attempt / "action_trace.csv").open(newline="", encoding="utf-8") as stream:
                action_count = sum(1 for _ in csv.DictReader(stream))
            if reward_count == job["steps"] and action_count == job["steps"]:
                return True
    return False


def next_attempt(output_root: Path, job: dict[str, Any]) -> Path:
    run_dir = output_root / "runs" / job["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    numbers = []
    for path in run_dir.glob("attempt-*"):
        suffix = path.name.replace("attempt-", "")
        if suffix.isdigit():
            numbers.append(int(suffix))
    number = max(numbers, default=0) + 1
    attempt = run_dir / f"attempt-{number:03d}"
    attempt.mkdir(parents=False, exist_ok=False)
    return attempt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN_PATH)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--revision")
    parser.add_argument("--audit-t1-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stages", nargs="+", choices=("T2",), default=["T2"])
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--resume", action="store_true")
    namespace = parser.parse_args()
    plan = json.loads(namespace.plan.read_text(encoding="utf-8"))
    output_root = namespace.output_root.resolve()
    if namespace.revision and namespace.revision != plan["revision"]:
        raise RuntimeError("Revision does not match corrected plan")

    jobs = expand_jobs(plan)
    output_root.mkdir(parents=True, exist_ok=True)

    if namespace.audit_t1_only:
        print(json.dumps({
            "audit_t1_only": True,
            "simulator_steps": 0,
            "t1_rerun_jobs": 0,
            "reason": "T1 provenance audit is recorded separately; no T1 rollout started",
        }, indent=2))
        return 0

    if namespace.preflight_only:
        print(json.dumps({
            "preflight_only": True,
            "simulator_steps": 0,
            "logical_jobs": len(jobs),
            "logical_steps": sum(job["steps"] for job in jobs),
            "output_root": str(output_root),
        }, indent=2))
        return 0

    if namespace.dry_run:
        print(json.dumps({
            "dry_run": True,
            "simulator_steps": 0,
            "logical_jobs": len(jobs),
            "logical_steps": sum(job["steps"] for job in jobs),
            "new_jobs": len(jobs),
            "new_steps": sum(job["steps"] for job in jobs),
        }, indent=2))
        return 0

    pending = []
    reused = 0
    for job in jobs:
        if namespace.resume and complete_match(job, output_root):
            reused += 1
        else:
            pending.append(job)

    results = []
    for job in pending:
        marker = output_root / "STOP_AFTER_CURRENT"
        if marker.exists():
            atomic_json(output_root / "suite_status.json", {
                "status": "paused",
                "newly_executed": len(results),
                "reused": reused,
                "pending": [item["run_id"] for item in pending[len(results):]],
                "timestamp": utc_now(),
            })
            break
        attempt = next_attempt(output_root, job)
        protocol = protocol_for_job(job, plan)
        atomic_json(attempt / "protocol.json", protocol)
        command = [
            str(ROOT / ".venv" / "Scripts" / "python.exe"),
            str(WORKER_PATH),
            "--run-id", job["run_id"],
            "--stage", "T2",
            "--method", job["method"],
            "--variant", job["variant"],
            "--scenario", job["scenario"],
            "--config", str(ROOT / job["config"]),
            "--steps", str(job["steps"]),
            "--process-seed", str(job["process_seed"]),
            "--occupancy-seed", str(job["occupancy_seed"]),
            "--output", str(attempt),
            "--progress-interval", "72",
        ]
        with (attempt / "stdout.log").open("w", encoding="utf-8") as stdout_stream, (
            attempt / "stderr.log"
        ).open("w", encoding="utf-8") as stderr_stream:
            process = subprocess.run(
                command,
                cwd=str(ROOT),
                stdout=stdout_stream,
                stderr=stderr_stream,
            )
        if process.returncode != 0:
            results.append({"run_id": job["run_id"], "status": "error"})
            break
        summary_path = attempt / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
        results.append({"run_id": job["run_id"], "status": summary.get("status", "error")})

    completed_new = sum(result["status"] == "complete" for result in results)
    atomic_json(output_root / "suite_status.json", {
        "status": "complete" if len(results) == len(pending) and completed_new == len(pending) else "paused_or_error",
        "logical_complete": len(results) == len(pending) and completed_new == len(pending),
        "newly_executed": completed_new,
        "reused": reused,
        "logical_jobs": len(jobs),
        "logical_steps": sum(job["steps"] for job in jobs),
        "pending_runs": [
            job["run_id"] for job in pending
            if not any(result["run_id"] == job["run_id"] and result["status"] == "complete" for result in results)
        ],
        "timestamp": utc_now(),
    })
    print(json.dumps({
        "logical_jobs": len(jobs),
        "newly_executed": completed_new,
        "reused": reused,
        "pending": len(pending) - completed_new,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

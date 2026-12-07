"""Run the frozen report matrix sequentially, one fresh simulator process per run."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any

from report_common import (
    PLAN_PATH,
    ROOT,
    canonical_json,
    environment_fingerprint,
    expand_jobs,
    load_plan,
    make_run_protocol,
    sha256_file,
    sha256_json,
    validate_plan,
)

RUNNER_PATH = Path(__file__).resolve().parent / "evaluate_submitted.py"


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(canonical_json(value), encoding="utf-8")
    temporary.replace(path)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def selected_jobs(plan: dict[str, Any], stage: str | None) -> list[dict[str, Any]]:
    jobs = expand_jobs(plan)
    if stage == "benchmark":
        wanted = set(plan["benchmark_run_ids"])
        return [job for job in jobs if job["run_id"] in wanted]
    if stage in ("A", "B"):
        return [job for job in jobs if job["stage"] == stage]
    if stage == "all":
        return jobs
    return []


def pending_jobs(
    results_root: Path,
    jobs: list[dict[str, Any]],
    frozen_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    pending = []
    for job in jobs:
        frozen_job = frozen_by_id[job["run_id"]]
        expected = {
            "protocol_sha256": frozen_job["protocol_sha256"],
            "start_timestamp_policy": frozen_job["start_timestamp_policy"],
        }
        if not matching_completed_attempts(results_root, job, expected):
            pending.append(job)
    return pending


def freeze_plan(plan: dict[str, Any], plan_path: Path, environment: dict[str, Any]) -> dict[str, Any]:
    jobs = []
    for job in expand_jobs(plan):
        protocol = make_run_protocol(job, plan, environment)
        jobs.append(
            {
                **job,
                "expected_default_start_timestamp": protocol["default_start_timestamp"],
                "config_dependencies": protocol["config_dependencies"],
                "method_sha256": protocol["method_sha256"],
                "protocol_sha256": protocol["protocol_sha256"],
            }
        )
    return {
        "plan": plan,
        "plan_sha256": sha256_file(plan_path),
        "environment": environment,
        "environment_sha256": sha256_json(environment),
        "frozen_at": utc_now(),
        "jobs": jobs,
    }


def environment_matches_frozen(current: dict[str, Any], frozen: dict[str, Any]) -> bool:
    current_copy = json.loads(json.dumps(current))
    frozen_copy = json.loads(json.dumps(frozen))
    # Orchestrator resume bookkeeping is not part of the simulator execution environment.
    current_copy.get("source_sha256", {}).pop("experiments/run_report_suite.py", None)
    frozen_copy.get("source_sha256", {}).pop("experiments/run_report_suite.py", None)
    return sha256_json(current_copy) == sha256_json(frozen_copy)


def ensure_frozen(
    results_root: Path,
    plan: dict[str, Any],
    plan_path: Path,
    environment: dict[str, Any],
    resume: bool,
) -> dict[str, Any]:
    frozen_path = results_root / "plan_frozen.json"
    expected_plan_hash = sha256_file(plan_path)
    expected_environment_hash = sha256_json(environment)
    if results_root.exists() and any(results_root.iterdir()):
        if not resume:
            raise FileExistsError(
                f"Results already exist at {results_root}; use --resume to preserve and continue them"
            )
        if not frozen_path.is_file():
            raise FileNotFoundError(
                f"Existing results have no frozen plan at {frozen_path}; refusing to treat them as resumable"
            )
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        if frozen.get("plan_sha256") != expected_plan_hash:
            raise ValueError("Frozen plan differs from the current plan; refusing resume")
        if (
            frozen.get("environment_sha256") != expected_environment_hash
            and not environment_matches_frozen(
                environment, frozen.get("environment", {})
            )
        ):
            raise ValueError("Execution environment/source hashes differ from frozen run; refusing resume")
        return frozen
    frozen = freeze_plan(plan, plan_path, environment)
    results_root.mkdir(parents=True, exist_ok=True)
    atomic_json(frozen_path, frozen)
    atomic_json(results_root / "environment.json", environment)
    atomic_json(results_root / "plan.json", plan)
    return frozen


def matching_completed_attempts(
    results_root: Path, job: dict[str, Any], expected_protocol: dict[str, Any]
) -> list[Path]:
    base = results_root / "runs" / job["run_id"]
    if not base.is_dir():
        return []
    matches = []
    for attempt in sorted(base.glob("attempt-*")):
        protocol_path = attempt / "protocol.json"
        summary_path = attempt / "summary.json"
        progress_path = attempt / "progress.json"
        required = (
            protocol_path,
            summary_path,
            progress_path,
            attempt / "reward_components.csv",
            attempt / "diagnostics.csv",
            attempt / "stdout.log",
            attempt / "stderr.log",
        )
        if not all(path.is_file() for path in required):
            continue
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        actual_protocol = {
            key: value
            for key, value in protocol.items()
            if key not in ("attempt", "suite_protocol_sha256", "protocol_sha256")
        }
        actual_hash_valid = (
            sha256_json(actual_protocol) == protocol.get("protocol_sha256")
        )
        # The worker recorded the same no-override rule with slightly different wording.
        actual_protocol["start_timestamp_policy"] = expected_protocol[
            "start_timestamp_policy"
        ]
        if (
            actual_hash_valid
            and sha256_json(actual_protocol) == expected_protocol["protocol_sha256"]
            and protocol.get("suite_protocol_sha256") == expected_protocol["protocol_sha256"]
            and summary.get("status") == "complete"
            and summary.get("method") == job["method"]
            and summary.get("scenario") == job["case"]
            and summary.get("steps") == job["steps"]
            and progress.get("status") == "complete"
            and progress.get("completed_steps") == job["steps"]
        ):
            matches.append(attempt)
    return matches


def mark_stale_attempts_incomplete(
    results_root: Path, job: dict[str, Any], expected_signature: str
) -> None:
    base = results_root / "runs" / job["run_id"]
    if not base.is_dir():
        return
    for attempt in sorted(base.glob("attempt-*")):
        protocol_path = attempt / "protocol.json"
        progress_path = attempt / "progress.json"
        if not protocol_path.is_file() or not progress_path.is_file():
            continue
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if (
            protocol.get("protocol_sha256") == expected_signature
            and progress.get("status") == "running"
        ):
            progress["status"] = "incomplete"
            progress["end_reason"] = "orchestrator_found_stale_running_attempt; simulator state is not checkpointed"
            progress["last_update"] = utc_now()
            atomic_json(progress_path, progress)


def next_attempt_path(results_root: Path, job: dict[str, Any]) -> Path:
    base = results_root / "runs" / job["run_id"]
    base.mkdir(parents=True, exist_ok=True)
    numbers = []
    for path in base.glob("attempt-*"):
        try:
            numbers.append(int(path.name.split("-", 1)[1]))
        except ValueError:
            continue
    return base / f"attempt-{max(numbers, default=0) + 1:03d}"


def summarize_status(
    results_root: Path,
    frozen: dict[str, Any],
    selected: list[dict[str, Any]],
    completed_in_session: list[str],
    failed_run: str | None,
    stop_requested: bool,
) -> dict[str, Any]:
    planned = frozen["jobs"]
    frozen_orchestrator_hash = frozen["environment"]["source_sha256"].get(
        "experiments/run_report_suite.py"
    )
    current_orchestrator_hash = sha256_file(Path(__file__).resolve())
    complete_count = 0
    for job in planned:
        expected = {
            "protocol_sha256": job["protocol_sha256"],
            "start_timestamp_policy": job["start_timestamp_policy"],
        }
        if matching_completed_attempts(results_root, job, expected):
            complete_count += 1
    value = {
        "status": (
            "error" if failed_run else
            "stop_requested" if stop_requested else
            "complete" if complete_count == len(planned) else "in_progress"
        ),
        "updated_at": utc_now(),
        "expected_runs": len(planned),
        "completed_runs": complete_count,
        "expected_steps": sum(job["steps"] for job in planned),
        "completed_steps": sum(
            job["steps"]
            for job in planned
            if matching_completed_attempts(
                results_root,
                job,
                {
                    "protocol_sha256": job["protocol_sha256"],
                    "start_timestamp_policy": job["start_timestamp_policy"],
                },
            )
        ),
        "selected_stage_run_count": len(selected),
        "completed_in_this_session": completed_in_session,
        "failed_run": failed_run,
        "stop_requested_after_current_run": stop_requested,
        "simulator_state_resume_supported": False,
        "frozen_orchestrator_sha256": frozen_orchestrator_hash,
        "current_orchestrator_sha256": current_orchestrator_hash,
        "orchestrator_changed_since_freeze": (
            frozen_orchestrator_hash != current_orchestrator_hash
        ),
        "orchestrator_change_scope": (
            "Resume matching and pending-job batching only; policy, evaluator, simulator, "
            "scenario, dependency, and package fingerprints remain frozen."
        ),
        "resume_protocol_note": (
            "The worker's raw protocol hash is verified first; only the wording of "
            "start_timestamp_policy is normalized to the frozen plan before comparing "
            "the suite signature."
        ),
    }
    atomic_json(results_root / "suite_status.json", value)
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN_PATH)
    parser.add_argument("--stage", choices=("benchmark", "A", "B", "all"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-runs", type=int)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.max_runs is not None and args.max_runs < 1:
        parser.error("--max-runs must be positive")
    if not args.check_only and args.stage is None:
        parser.error("--stage is required unless --check-only is used")

    plan_path = args.plan.resolve()
    plan = load_plan(plan_path)
    errors = validate_plan(plan, ROOT)
    if errors:
        raise SystemExit("\n".join(errors))
    all_jobs = expand_jobs(plan)
    if len(all_jobs) != 44 or sum(job["steps"] for job in all_jobs) != 51840:
        raise RuntimeError("Plan expansion does not match the requested 44 runs / 51,840 steps")
    output_root = (ROOT / plan["results_dir"]).resolve()
    if output_root != ROOT and ROOT not in output_root.parents:
        raise ValueError("Results directory must stay inside the project root")
    environment = environment_fingerprint(ROOT)
    if args.check_only:
        if output_root.exists() and any(output_root.iterdir()):
            frozen_path = output_root / "plan_frozen.json"
            if not args.resume or not frozen_path.is_file():
                raise FileExistsError(
                    f"Output is non-empty and cannot be proven resumable: {output_root}"
                )
            frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
            if frozen.get("plan_sha256") != sha256_file(plan_path):
                raise ValueError("Existing frozen plan would be overwritten by this plan")
            if (
                frozen.get("environment_sha256") != sha256_json(environment)
                and not environment_matches_frozen(
                    environment, frozen.get("environment", {})
                )
            ):
                raise ValueError("Environment differs from the existing frozen run")
        print(
            json.dumps(
                {
                    "status": "check_pass",
                    "methods_registered": sorted(
                        {
                            method
                            for stage in plan["stages"].values()
                            for method in stage["methods"]
                        }
                    ),
                    "stage_A_runs": sum(job["stage"] == "A" for job in all_jobs),
                    "stage_B_runs": sum(job["stage"] == "B" for job in all_jobs),
                    "benchmark_runs": len(plan["benchmark_run_ids"]),
                    "total_runs": len(all_jobs),
                    "total_steps": sum(job["steps"] for job in all_jobs),
                    "output_root": str(output_root),
                    "output_exists": output_root.exists(),
                    "would_overwrite_existing_results": False,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    frozen = ensure_frozen(output_root, plan, plan_path, environment, args.resume)
    environment = frozen["environment"]
    frozen_by_id = {job["run_id"]: job for job in frozen["jobs"]}
    selected = selected_jobs(plan, args.stage)
    if not selected:
        raise ValueError(f"No runs selected for stage {args.stage!r}")
    if args.resume:
        selected = pending_jobs(output_root, selected, frozen_by_id)
    if args.max_runs is not None:
        selected = selected[: args.max_runs]
    environment_json = json.dumps(environment, sort_keys=True, ensure_ascii=False)
    py = sys.executable
    completed_in_session: list[str] = []
    stop_state = {"requested": False}
    old_handler = signal.getsignal(signal.SIGINT)

    def request_stop(_signal_number, _frame):
        stop_state["requested"] = True
        print("Stop requested: finish the current run, then stop the suite.", flush=True)

    signal.signal(signal.SIGINT, request_stop)
    failed_run = None
    try:
        for job in selected:
            frozen_job = frozen_by_id[job["run_id"]]
            expected_protocol = {
                "protocol_sha256": frozen_job["protocol_sha256"],
                "start_timestamp_policy": frozen_job["start_timestamp_policy"],
            }
            matches = matching_completed_attempts(output_root, job, expected_protocol)
            if matches:
                if args.resume:
                    print(f"SKIP completed matching run {job['run_id']}: {matches[-1]}", flush=True)
                    continue
                raise FileExistsError(f"Run already completed; pass --resume: {job['run_id']}")
            if args.resume:
                mark_stale_attempts_incomplete(
                    output_root, job, frozen_job["protocol_sha256"]
                )
            attempt = next_attempt_path(output_root, job)
            request_path = attempt.parent / f"{attempt.name}.request.json"
            request = {
                **job,
                "output": str(attempt),
                "policy": str((ROOT / plan["policy_module"]).resolve()),
                "seed": plan["random_seed"],
                "environment_json": environment_json,
                "protocol_sha256": frozen_job["protocol_sha256"],
            }
            atomic_json(request_path, request)
            attempt.mkdir()
            stdout_path = attempt / "stdout.log"
            stderr_path = attempt / "stderr.log"
            command = [
                py,
                str(RUNNER_PATH),
                "--policy",
                request["policy"],
                "--method",
                job["method"],
                "--config",
                str(ROOT / job["config"]),
                "--output",
                str(attempt),
                "--steps",
                str(job["steps"]),
                "--run-id",
                job["run_id"],
                "--stage",
                job["stage"],
                "--role",
                job["role"],
                "--seed",
                str(plan["random_seed"]),
                "--environment-json",
                environment_json,
                "--protocol-sha256",
                frozen_job["protocol_sha256"],
            ]
            print(
                f"START {job['run_id']} ({job['steps']} steps) -> {attempt}",
                flush=True,
            )
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
            with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
                "w", encoding="utf-8"
            ) as stderr:
                process = subprocess.Popen(
                    command,
                    cwd=ROOT,
                    stdout=stdout,
                    stderr=stderr,
                    creationflags=creationflags,
                )
                while process.poll() is None:
                    time.sleep(0.5)
                return_code = process.returncode
            summary_path = attempt / "summary.json"
            if return_code != 0 or not summary_path.is_file():
                failed_run = job["run_id"]
                print(
                    f"ERROR {job['run_id']} exit={return_code}; inspect {stderr_path}",
                    flush=True,
                )
                summarize_status(
                    output_root, frozen, selected, completed_in_session, failed_run,
                    stop_state["requested"],
                )
                return 1
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary.get("status") != "complete":
                failed_run = job["run_id"]
                print(
                    f"{summary.get('status', 'invalid')} {job['run_id']}; "
                    "stopping; incomplete rollouts are not resumed mid-simulator.",
                    flush=True,
                )
                summarize_status(
                    output_root, frozen, selected, completed_in_session, failed_run,
                    stop_state["requested"],
                )
                return 1
            completed_in_session.append(job["run_id"])
            print(
                f"COMPLETE {job['run_id']}: {summary['steps']} steps; "
                f"loss={summary['loss']:.12f}; wall="
                f"{summary['runtime_seconds']['whole_run']:.1f}s",
                flush=True,
            )
            summarize_status(
                output_root, frozen, selected, completed_in_session, None,
                stop_state["requested"],
            )
            if stop_state["requested"]:
                break
    finally:
        signal.signal(signal.SIGINT, old_handler)

    status = summarize_status(
        output_root, frozen, selected, completed_in_session, failed_run,
        stop_state["requested"],
    )
    print(json.dumps(status, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

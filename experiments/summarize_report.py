"""Summarize report-suite evidence without modifying source run data."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from report_common import ROOT, expand_jobs, load_plan, sha256_json

NUMERIC_REWARD_FIELDS = (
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
COMPONENTS = ("comfort_loss", "energy_loss", "carbon_loss")
SUMMARY_FIELDS = (
    "run_id",
    "stage",
    "building",
    "weather",
    "role",
    "status",
    "method",
    "scenario",
    "steps",
    "requested_steps",
    "random_seed",
    "total_reward",
    "mean_reward",
    "loss",
    *COMPONENTS,
    "first_timestamp",
    "last_timestamp",
    "default_start_timestamp",
    "actual_start_timestamp",
    "end_reason",
    "environment_creation_seconds",
    "policy_initialization_seconds",
    "policy_inference_seconds",
    "rollout_seconds",
    "whole_run_seconds",
    "attempt_path",
    "error",
)


def read_csv_checked(path: Path, fields: tuple[str, ...], steps: int) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing evidence file: {path.name}")
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not set(fields).issubset(reader.fieldnames):
            raise ValueError(f"{path.name} is missing required columns")
        rows = list(reader)
    if len(rows) != steps:
        raise ValueError(f"{path.name} has {len(rows)} rows; expected {steps}")
    for index, row in enumerate(rows, start=1):
        if row.get("step") != str(index):
            raise ValueError(f"{path.name} has missing or out-of-order step {index}")
    return rows


def validate_run_data(attempt: Path, summary: dict[str, Any], job: dict[str, Any]) -> None:
    if summary.get("status") != "complete":
        raise ValueError(f"Run summary status is {summary.get('status')!r}")
    if summary.get("method") != job["method"] or summary.get("scenario") != job["case"]:
        raise ValueError("Summary method/scenario does not match planned run")
    if summary.get("steps") != job["steps"] or summary.get("requested_steps") != job["steps"]:
        raise ValueError("Summary step count does not match plan")
    if summary.get("reward_decomposition_validated") is not True:
        raise ValueError("Reward decomposition was not validated")
    rewards = read_csv_checked(
        attempt / "reward_components.csv", ("step", *NUMERIC_REWARD_FIELDS), job["steps"]
    )
    for row in rewards:
        for field in NUMERIC_REWARD_FIELDS:
            try:
                number = float(row[field])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Missing/non-numeric {field} at step {row['step']}") from exc
            if not math.isfinite(number):
                raise ValueError(f"Non-finite {field} at step {row['step']}")
    diagnostics = read_csv_checked(
        attempt / "diagnostics.csv",
        (
            "step",
            "phase",
            "timestamp",
            "zone_temperature_sensor_k_json",
            "comfort_low_sensor_k_json",
            "comfort_high_sensor_k_json",
            "continuous_action_normalized_json",
            "discrete_action_json",
        ),
        job["steps"],
    )
    for row in diagnostics:
        if row["phase"] != "pre_action_observation":
            raise ValueError(f"Unexpected diagnostic phase at step {row['step']}")
        for field in (
            "zone_temperature_sensor_k_json",
            "comfort_low_sensor_k_json",
            "comfort_high_sensor_k_json",
            "continuous_action_normalized_json",
            "discrete_action_json",
        ):
            try:
                json.loads(row[field])
            except (TypeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid {field} at step {row['step']}") from exc


def latest_attempt(
    base: Path, expected_signature: str, expected_start_policy: str
) -> Path | None:
    if not base.is_dir():
        return None
    for attempt in sorted(base.glob("attempt-*"), reverse=True):
        protocol_path = attempt / "protocol.json"
        if not protocol_path.is_file():
            continue
        try:
            protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        actual_protocol = {
            key: value
            for key, value in protocol.items()
            if key not in ("attempt", "suite_protocol_sha256", "protocol_sha256")
        }
        if protocol.get("protocol_sha256") != sha256_json(actual_protocol):
            continue
        actual_protocol["start_timestamp_policy"] = expected_start_policy
        if (
            sha256_json(actual_protocol) == expected_signature
            and protocol.get("suite_protocol_sha256") == expected_signature
        ):
            return attempt
    return None


def collect_runs(results_root: Path, plan: dict[str, Any]) -> list[dict[str, Any]]:
    frozen_path = results_root / "plan_frozen.json"
    if not frozen_path.is_file():
        raise FileNotFoundError(f"Frozen plan not found: {frozen_path}")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    frozen_jobs = {job["run_id"]: job for job in frozen["jobs"]}
    results = []
    for job in expand_jobs(plan):
        frozen_job = frozen_jobs.get(job["run_id"])
        if frozen_job is None:
            raise ValueError(f"Frozen plan is missing planned run {job['run_id']}")
        attempt = latest_attempt(
            results_root / "runs" / job["run_id"],
            frozen_job["protocol_sha256"],
            frozen_job["start_timestamp_policy"],
        )
        row: dict[str, Any] = {
            "run_id": job["run_id"],
            "stage": job["stage"],
            "method": job["method"],
            "scenario": job["case"],
            "building": job["building"],
            "weather": job["weather"],
            "role": job["role"],
            "requested_steps": job["steps"],
            "random_seed": job["random_seed"],
            "status": "missing",
            "attempt_path": str(attempt) if attempt else "",
            "error": "",
        }
        if attempt is None:
            row["error"] = "No attempt matches the frozen protocol"
            results.append(row)
            continue
        progress_path = attempt / "progress.json"
        summary_path = attempt / "summary.json"
        progress = {}
        summary = {}
        if progress_path.is_file():
            try:
                progress = json.loads(progress_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                row["error"] = f"Invalid progress.json: {exc}"
        if summary_path.is_file():
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                row["error"] = f"Invalid summary.json: {exc}"
        row["status"] = summary.get("status", progress.get("status", "incomplete"))
        row["steps"] = summary.get("steps", progress.get("completed_steps", 0))
        if summary:
            runtime = summary.get("runtime_seconds", {})
            row.update(
                {
                    "total_reward": summary.get("total_reward"),
                    "mean_reward": summary.get("mean_reward"),
                    "loss": summary.get("loss"),
                    **{name: summary.get(name) for name in COMPONENTS},
                    "first_timestamp": summary.get("first_timestamp"),
                    "last_timestamp": summary.get("last_timestamp"),
                    "default_start_timestamp": summary.get("default_start_timestamp"),
                    "actual_start_timestamp": summary.get("actual_start_timestamp"),
                    "end_reason": summary.get("end_reason"),
                    "environment_creation_seconds": runtime.get("environment_creation"),
                    "policy_initialization_seconds": runtime.get("policy_initialization"),
                    "policy_inference_seconds": runtime.get("policy_inference_total"),
                    "rollout_seconds": runtime.get("rollout_total"),
                    "whole_run_seconds": runtime.get("whole_run"),
                    "error": summary.get("error", row["error"]),
                }
            )
        if row["status"] == "complete":
            try:
                validate_run_data(attempt, summary, job)
                row["steps"] = job["steps"]
            except (OSError, ValueError, csv.Error) as exc:
                row["status"] = "invalid_data"
                row["error"] = str(exc)
        results.append(row)
    return results


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_comparisons(
    runs: list[dict[str, Any]], baseline: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_key = {(row["stage"], row["scenario"], row["method"]): row for row in runs}
    pairs = []
    for row in runs:
        candidate = row["method"]
        reference = by_key.get((row["stage"], row["scenario"], baseline))
        paired = (
            row["status"] == "complete"
            and reference is not None
            and reference["status"] == "complete"
            and row.get("loss") is not None
            and reference.get("loss") not in (None, 0)
        )
        relative = (
            100.0 * (float(row["loss"]) / float(reference["loss"]) - 1.0)
            if paired else None
        )
        runtime_paired = (
            row["status"] == "complete"
            and reference is not None
            and reference["status"] == "complete"
            and row.get("rollout_seconds") is not None
            and reference.get("rollout_seconds") not in (None, 0)
        )
        runtime_change = (
            100.0 * (
                float(row["rollout_seconds"]) / float(reference["rollout_seconds"]) - 1.0
            )
            if runtime_paired else None
        )
        def percent_change(field: str) -> float | None:
            candidate_value = row.get(field)
            baseline_value = reference.get(field) if reference else None
            if (
                row["status"] != "complete"
                or reference is None
                or reference["status"] != "complete"
                or candidate_value is None
                or baseline_value in (None, 0)
            ):
                return None
            return 100.0 * (float(candidate_value) / float(baseline_value) - 1.0)

        pairs.append(
            {
                "stage": row["stage"],
                "scenario": row["scenario"],
                "method": candidate,
                "baseline_method": baseline,
                "status": "complete" if paired else "comparison_unavailable",
                "candidate_loss": row.get("loss"),
                "baseline_loss": reference.get("loss") if reference else None,
                "relative_loss_change_percent": relative,
                "candidate_rollout_seconds": row.get("rollout_seconds"),
                "baseline_rollout_seconds": reference.get("rollout_seconds") if reference else None,
                "relative_rollout_time_change_percent": runtime_change,
                "candidate_policy_inference_seconds": row.get("policy_inference_seconds"),
                "baseline_policy_inference_seconds": (
                    reference.get("policy_inference_seconds") if reference else None
                ),
                "relative_policy_inference_change_percent": percent_change(
                    "policy_inference_seconds"
                ),
                "candidate_whole_run_seconds": row.get("whole_run_seconds"),
                "baseline_whole_run_seconds": (
                    reference.get("whole_run_seconds") if reference else None
                ),
                "relative_whole_run_time_change_percent": percent_change(
                    "whole_run_seconds"
                ),
                **{
                    f"candidate_{component}": row.get(component)
                    for component in COMPONENTS
                },
                **{
                    f"baseline_{component}": (
                        reference.get(component) if reference else None
                    )
                    for component in COMPONENTS
                },
                **{
                    f"delta_{component}": (
                        float(row[component]) - float(reference[component])
                        if paired
                        and row.get(component) is not None
                        and reference.get(component) is not None
                        else None
                    )
                    for component in COMPONENTS
                },
                "candidate_steps": row.get("steps", 0),
                "baseline_steps": reference.get("steps", 0) if reference else 0,
            }
        )
    summaries = []
    keys = sorted({(row["stage"], row["method"]) for row in runs})
    for stage, method in keys:
        method_rows = [
            row for row in runs
            if row["stage"] == stage and row["method"] == method
        ]
        complete_rows = [row for row in method_rows if row["status"] == "complete"]
        pair_rows = [
            pair for pair in pairs
            if pair["stage"] == stage
            and pair["method"] == method
            and pair["status"] == "complete"
        ]
        runtime_pairs = [
            pair for pair in pairs
            if pair["stage"] == stage
            and pair["method"] == method
            and pair["relative_rollout_time_change_percent"] is not None
        ]
        policy_runtime_pairs = [
            pair for pair in pairs
            if pair["stage"] == stage
            and pair["method"] == method
            and pair["relative_policy_inference_change_percent"] is not None
        ]
        whole_runtime_pairs = [
            pair for pair in pairs
            if pair["stage"] == stage
            and pair["method"] == method
            and pair["relative_whole_run_time_change_percent"] is not None
        ]
        changes = [float(item["relative_loss_change_percent"]) for item in pair_rows]
        row: dict[str, Any] = {
            "stage": stage,
            "method": method,
            "planned_scenarios": len(method_rows),
            "complete_scenarios": len(complete_rows),
            "mean_loss": (
                sum(float(item["loss"]) for item in complete_rows) / len(complete_rows)
                if complete_rows else None
            ),
            "mean_relative_loss_change_percent": (
                sum(float(item["relative_loss_change_percent"]) for item in pair_rows)
                / len(pair_rows)
                if pair_rows else None
            ),
            "paired_scenarios": len(pair_rows),
            "improved_scenarios": sum(change < 0 for change in changes),
            "equal_scenarios": sum(change == 0 for change in changes),
            "worse_scenarios": sum(change > 0 for change in changes),
            "worst_relative_loss_change_percent": (
                max(changes)
                if pair_rows else None
            ),
            "mean_rollout_seconds": (
                sum(float(item["rollout_seconds"]) for item in complete_rows if item.get("rollout_seconds") is not None)
                / max(sum(item.get("rollout_seconds") is not None for item in complete_rows), 1)
                if complete_rows else None
            ),
            "mean_relative_rollout_time_change_percent": (
                sum(float(item["relative_rollout_time_change_percent"]) for item in runtime_pairs)
                / len(runtime_pairs)
                if runtime_pairs else None
            ),
            "mean_policy_inference_seconds": (
                sum(float(item["policy_inference_seconds"]) for item in complete_rows if item.get("policy_inference_seconds") is not None)
                / max(sum(item.get("policy_inference_seconds") is not None for item in complete_rows), 1)
                if complete_rows else None
            ),
            "mean_relative_policy_inference_change_percent": (
                sum(float(item["relative_policy_inference_change_percent"]) for item in policy_runtime_pairs)
                / len(policy_runtime_pairs)
                if policy_runtime_pairs else None
            ),
            "mean_whole_run_seconds": (
                sum(float(item["whole_run_seconds"]) for item in complete_rows if item.get("whole_run_seconds") is not None)
                / max(sum(item.get("whole_run_seconds") is not None for item in complete_rows), 1)
                if complete_rows else None
            ),
            "mean_relative_whole_run_time_change_percent": (
                sum(float(item["relative_whole_run_time_change_percent"]) for item in whole_runtime_pairs)
                / len(whole_runtime_pairs)
                if whole_runtime_pairs else None
            ),
        }
        for component in COMPONENTS:
            values = [float(item[component]) for item in complete_rows if item.get(component) is not None]
            row[f"mean_{component}"] = sum(values) / len(values) if values else None
            deltas = [
                float(item[f"delta_{component}"])
                for item in pair_rows
                if item.get(f"delta_{component}") is not None
            ]
            row[f"mean_delta_{component}"] = (
                sum(deltas) / len(deltas) if deltas else None
            )
        summaries.append(row)
    return pairs, summaries


def summarize_tail_window(results_root: Path, runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tail = []
    for run in runs:
        if run["stage"] != "A" or run["status"] != "complete":
            continue
        path = Path(run["attempt_path"]) / "reward_components.csv"
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        last = rows[-576:]
        if len(last) != 576:
            raise ValueError(f"Cannot compute 576-step tail for {run['run_id']}")
        tail.append(
            {
                "stage": "A_tail_576",
                "run_id": run["run_id"],
                "method": run["method"],
                "scenario": run["scenario"],
                "steps": len(last),
                "total_reward": sum(float(item["agent_reward"]) for item in last),
                "mean_reward": sum(float(item["agent_reward"]) for item in last) / len(last),
                "loss": sum(float(item["loss"]) for item in last) / len(last),
                **{
                    f"mean_{component}": sum(float(item[component]) for item in last) / len(last)
                    for component in COMPONENTS
                },
            }
        )
    return tail


def compare_tail_window(
    tail: list[dict[str, Any]], baseline_method: str
) -> list[dict[str, Any]]:
    by_key = {(row["scenario"], row["method"]): row for row in tail}
    pairs = []
    for row in tail:
        baseline = by_key.get((row["scenario"], baseline_method))
        available = baseline is not None and baseline["loss"] != 0
        pairs.append(
            {
                "stage": "A_tail_576",
                "scenario": row["scenario"],
                "method": row["method"],
                "baseline_method": baseline_method,
                "status": "complete" if available else "comparison_unavailable",
                "candidate_loss": row["loss"],
                "baseline_loss": baseline["loss"] if baseline else None,
                "relative_loss_change_percent": (
                    100.0 * (float(row["loss"]) / float(baseline["loss"]) - 1.0)
                    if available else None
                ),
            }
        )
    return pairs


def make_figures(results_root: Path, runs: list[dict[str, Any]], pairs: list[dict[str, Any]]) -> None:
    figures = results_root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    completed = [row for row in runs if row["status"] == "complete"]
    stage_a = [row for row in completed if row["stage"] == "A"]
    cases = sorted({row["scenario"] for row in stage_a})
    methods = sorted({row["method"] for row in stage_a})

    fig, axis = plt.subplots(figsize=(12, 5))
    width = 0.8 / max(len(methods), 1)
    for index, method in enumerate(methods):
        values = []
        for case in cases:
            match = next(
                (r for r in stage_a if r["method"] == method and r["scenario"] == case), None
            )
            values.append(float(match["loss"]) if match is not None else float("nan"))
        positions = [case_index - 0.4 + width / 2 + index * width for case_index in range(len(cases))]
        axis.bar(positions, values, width=width, label=method)
    axis.set_xticks(range(len(cases)), [case.replace("building_train_", "b") for case in cases], rotation=15)
    axis.set_ylabel("Mean loss (-mean reward; lower is better)")
    axis.set_title("Stage A loss by scenario (incomplete runs omitted and listed in tables)")
    axis.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(figures / "loss_by_scenario.png", dpi=160)
    plt.close(fig)

    component_means = []
    for stage in ("A", "B"):
        stage_rows = [row for row in completed if row["stage"] == stage]
        component_means.append(
            [
                sum(float(row[name]) for row in stage_rows if row.get(name) is not None)
                / max(sum(row.get(name) is not None for row in stage_rows), 1)
                for name in COMPONENTS
            ]
        )
    fig, axis = plt.subplots(figsize=(7, 4))
    x = range(2)
    width = 0.24
    for index, component in enumerate(COMPONENTS):
        axis.bar(
            [value + (index - 1) * width for value in x],
            [row[index] for row in component_means],
            width=width,
            label=component.replace("_loss", ""),
        )
    axis.set_xticks(list(x), ["Stage A", "Stage B"])
    axis.set_ylabel("Mean per-step loss component")
    axis.set_title("Loss components (completed runs only)")
    axis.legend()
    fig.tight_layout()
    fig.savefig(figures / "loss_components.png", dpi=160)
    plt.close(fig)

    trace_methods = ("thermal_interval_tuned", "hourly_heatlearn", "joint_economizer")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for axis, case in zip(axes.flat, cases):
        for method in trace_methods:
            match = next(
                (r for r in stage_a if r["method"] == method and r["scenario"] == case), None
            )
            if match is None:
                continue
            with (Path(match["attempt_path"]) / "diagnostics.csv").open(
                newline="", encoding="utf-8"
            ) as stream:
                rows = list(csv.DictReader(stream))
            means = []
            lows = []
            highs = []
            for item in rows:
                temps = json.loads(item["zone_temperature_sensor_k_json"])
                low_values = [value for value in json.loads(item["comfort_low_sensor_k_json"]) if value is not None]
                high_values = [value for value in json.loads(item["comfort_high_sensor_k_json"]) if value is not None]
                means.append(sum(temps) / len(temps) if temps else float("nan"))
                lows.append(sum(low_values) / len(low_values) if low_values else float("nan"))
                highs.append(sum(high_values) / len(high_values) if high_values else float("nan"))
            steps = range(1, len(means) + 1)
            axis.plot(steps, means, label=f"{method}: mean sensor")
            axis.plot(
                steps,
                lows,
                linestyle=":",
                alpha=0.6,
                label="mean observed heating setpoint" if method == trace_methods[0] else None,
            )
            axis.plot(
                steps,
                highs,
                linestyle=":",
                alpha=0.6,
                label="mean observed cooling setpoint" if method == trace_methods[0] else None,
            )
        axis.set_title(case.replace("building_train_", "b"))
        axis.set_ylabel("Pre-action zone temperature sensor (K)")
        axis.set_xlabel("Step")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("Stage A: sensor temperature and observed setpoint traces (not true simulator state)")
    fig.tight_layout()
    fig.savefig(figures / "temperature_traces.png", dpi=160)
    plt.close(fig)


def markdown_report(
    results_root: Path,
    plan: dict[str, Any],
    runs: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
) -> str:
    completed = [row for row in runs if row["status"] == "complete"]
    missing = [row for row in runs if row["status"] != "complete"]
    lines = [
        "# Transfer policy report-suite results",
        "",
        f"- Planned workload: {plan['expected_total_runs']} runs / {plan['expected_total_steps']:,} steps.",
        f"- Complete valid runs: {len(completed)}; missing, incomplete, failed, or invalid: {len(missing)}.",
        "- These are local simulator measurements, not Kaggle scores or evidence across the full competition.",
        "- Stage A is a development-stage comparison, not a pure ablation. Stage B is an extended check with historical exposure, not a fully unseen validation set.",
        "- Temperature traces are pre-action sensor readings and observed comfort setpoint sensors, not hidden true simulator temperatures.",
        "",
        "## Method comparisons",
        "",
        "Relative loss change is calculated within each scenario first, then averaged across paired completed scenarios. Negative is better.",
        "",
        "| Stage | Method | Complete cases | Mean loss | Better / worse cases | Mean relative loss change | Mean rollout / inference / wall-time change | Worst paired case |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in summaries:
        worst = [
            pair for pair in pairs
            if pair["stage"] == row["stage"]
            and pair["method"] == row["method"]
            and pair["status"] == "complete"
        ]
        worst_case = (
            max(worst, key=lambda pair: pair["relative_loss_change_percent"])
            if worst else "n/a"
        )
        def fmt(value):
            return "n/a" if value is None else f"{float(value):.6f}"
        worst_text = (
            f"{worst_case['scenario']} ({fmt(worst_case['relative_loss_change_percent'])}%)"
            if isinstance(worst_case, dict)
            else "n/a"
        )
        lines.append(
            f"| {row['stage']} | {row['method']} | {row['complete_scenarios']}/{row['planned_scenarios']} "
            f"| {fmt(row['mean_loss'])} | {row['improved_scenarios']} / {row['worse_scenarios']} "
            f"| {fmt(row['mean_relative_loss_change_percent'])}% "
            f"| {fmt(row['mean_relative_rollout_time_change_percent'])}% / "
            f"{fmt(row['mean_relative_policy_inference_change_percent'])}% / "
            f"{fmt(row['mean_relative_whole_run_time_change_percent'])}% "
            f"| {worst_text} |"
        )
    lines.extend(["", "## Loss components and runtime", ""])
    for stage in ("A", "B"):
        stage_runs = [row for row in completed if row["stage"] == stage]
        if not stage_runs:
            lines.append(f"- {stage}: no complete runs.")
            continue
        lines.append(f"- {stage}: {len(stage_runs)} completed runs; " + "; ".join(
            f"mean {field}={sum(float(row[field]) for row in stage_runs if row.get(field) is not None) / max(sum(row.get(field) is not None for row in stage_runs), 1):.6f}"
            for field in COMPONENTS
        ) + (
            f"; mean policy inference={sum(float(row['policy_inference_seconds']) for row in stage_runs) / len(stage_runs):.1f}s, "
            f"rollout={sum(float(row['rollout_seconds']) for row in stage_runs) / len(stage_runs):.1f}s, "
            f"whole run={sum(float(row['whole_run_seconds']) for row in stage_runs) / len(stage_runs):.1f}s."
        ))
    lines.extend(["", "Paired component deltas are candidate minus baseline per scenario, then averaged; negative means lower loss:", ""])
    for row in summaries:
        if row["method"] == plan["baseline_method"]:
            continue
        lines.append(
            f"- {row['stage']} / {row['method']}: "
            + ", ".join(
                f"Δ {component.replace('_loss', '')}={float(row[f'mean_delta_{component}']):+.6f}"
                if row.get(f"mean_delta_{component}") is not None
                else f"Δ {component.replace('_loss', '')}=n/a"
                for component in COMPONENTS
            )
            + "."
        )
    lines.extend(["", "## 576-step tail analysis (Stage A)", ""])
    tail_path = results_root / "tables" / "stage_a_tail_576.csv"
    tail_rows = list(csv.DictReader(tail_path.open(encoding="utf-8"))) if tail_path.exists() else []
    if tail_rows:
        lines.append("All Stage A methods are additionally summarized over the final 576 steps; the full 864-step result remains primary. Paired relative changes for this window are in `tables/stage_a_tail_576_comparisons.csv`.")
        tail_comparisons = list(
            csv.DictReader(
                (results_root / "tables" / "stage_a_tail_576_comparisons.csv").open(
                    encoding="utf-8"
                )
            )
        )
        for method in sorted({row["method"] for row in tail_comparisons}):
            method_pairs = [
                row for row in tail_comparisons
                if row["method"] == method and row["status"] == "complete"
            ]
            if method_pairs:
                changes = [float(row["relative_loss_change_percent"]) for row in method_pairs]
                lines.append(
                    f"- {method}: mean relative change {sum(changes) / len(changes):.6f}% "
                    f"over {len(changes)} paired cases; improved {sum(value < 0 for value in changes)}, "
                    f"worse {sum(value > 0 for value in changes)}."
                )
    else:
        lines.append("No complete Stage A run currently supports a 576-step tail summary.")
    if missing:
        lines.extend(["", "## Runs not included in aggregates", ""])
        lines.extend(
            f"- `{row['run_id']}`: status `{row['status']}` — {row.get('error') or 'no complete valid evidence'}."
            for row in missing
        )
    lines.extend(
        [
            "",
            "## Historical evidence",
            "",
            "Only runs under this suite's frozen protocol and with complete, validated per-step reward and diagnostic rows are included. Historical results outside this suite are not merged.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "results" / "report_suite")
    parser.add_argument("--plan", type=Path, default=Path(__file__).resolve().parent / "report_plan.json")
    args = parser.parse_args()
    results_root = args.root.resolve()
    plan = load_plan(args.plan.resolve())
    runs = collect_runs(results_root, plan)
    pairs, summaries = build_comparisons(runs, plan["baseline_method"])
    tables = results_root / "tables"
    write_csv(tables / "all_runs.csv", runs, SUMMARY_FIELDS)
    write_csv(
        tables / "paired_comparisons.csv",
        pairs,
        (
            "stage",
            "scenario",
            "method",
            "baseline_method",
            "status",
            "candidate_loss",
            "baseline_loss",
            "relative_loss_change_percent",
            "candidate_rollout_seconds",
            "baseline_rollout_seconds",
            "relative_rollout_time_change_percent",
            "candidate_policy_inference_seconds",
            "baseline_policy_inference_seconds",
            "relative_policy_inference_change_percent",
            "candidate_whole_run_seconds",
            "baseline_whole_run_seconds",
            "relative_whole_run_time_change_percent",
            *tuple(f"candidate_{component}" for component in COMPONENTS),
            *tuple(f"baseline_{component}" for component in COMPONENTS),
            *tuple(f"delta_{component}" for component in COMPONENTS),
            "candidate_steps",
            "baseline_steps",
        ),
    )
    write_csv(
        tables / "stage_a_summary.csv",
        [row for row in summaries if row["stage"] == "A"],
        tuple(summaries[0].keys()) if summaries else (),
    )
    write_csv(
        tables / "stage_b_summary.csv",
        [row for row in summaries if row["stage"] == "B"],
        tuple(summaries[0].keys()) if summaries else (),
    )
    runtime = [
        {
            "run_id": row["run_id"],
            "stage": row["stage"],
            "method": row["method"],
            "scenario": row["scenario"],
            "status": row["status"],
            "environment_creation_seconds": row.get("environment_creation_seconds"),
            "policy_initialization_seconds": row.get("policy_initialization_seconds"),
            "policy_inference_seconds": row.get("policy_inference_seconds"),
            "rollout_seconds": row.get("rollout_seconds"),
            "whole_run_seconds": row.get("whole_run_seconds"),
        }
        for row in runs
    ]
    write_csv(tables / "runtime.csv", runtime, tuple(runtime[0].keys()) if runtime else ())
    tail = summarize_tail_window(results_root, runs)
    tail_pairs = compare_tail_window(tail, plan["baseline_method"])
    write_csv(
        tables / "stage_a_tail_576.csv",
        tail,
        (
            "stage",
            "run_id",
            "method",
            "scenario",
            "steps",
            "total_reward",
            "mean_reward",
            "loss",
            "mean_comfort_loss",
            "mean_energy_loss",
            "mean_carbon_loss",
        ),
    )
    write_csv(
        tables / "stage_a_tail_576_comparisons.csv",
        tail_pairs,
        (
            "stage",
            "scenario",
            "method",
            "baseline_method",
            "status",
            "candidate_loss",
            "baseline_loss",
            "relative_loss_change_percent",
        ),
    )
    make_figures(results_root, runs, pairs)
    report = markdown_report(results_root, plan, runs, pairs, summaries)
    (results_root / "report.md").write_text(report, encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "summarized",
                "planned_runs": len(runs),
                "complete_runs": sum(row["status"] == "complete" for row in runs),
                "non_complete_runs": sum(row["status"] != "complete" for row in runs),
                "output": str(results_root),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Audit historical report runs and analyze the fixed report-extension evidence."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import re
import statistics
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from report_common import (  # noqa: E402
    config_start_timestamp,
    config_random_seeds,
    expand_jobs,
    load_plan,
    referenced_config_assets,
    sha256_file,
)

EXTENSION_PLAN_PATH = ROOT / "experiments" / "report_extension_plan.json"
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
    "experiments/notebook_tools.py",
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

TRANSITIONS = (
    {
        "from_method": "rule_v2",
        "to_method": "pressure_v4",
        "exact_changes": (
            "Current docs/code describe rule_v2 as direct zone-demand rules. "
            "pressure_v4 is a V3-derived controller whose pressure-only layer "
            "uses max damper with a 200 Pa floor; it does not add dwell. "
            "The pair is not a direct one-factor change."
        ),
        "observed_problem": "Compare measured loss and reward components by scenario; the paired results do not isolate pressure.",
        "hypothesis": "Pressure modulation may reduce fan cost, but reduced pressure can also reduce airflow and comfort.",
        "required_metric": "Paired comfort/energy/carbon loss, native pressure and airflow, AHU switching.",
        "available_evidence": "Four matched 864-step scenario losses/components and pre-action normalized actions; discrete AHU command traces.",
        "missing_evidence": "Native pressure/actual airflow and controlled V3-to-V4-only rollout; pressure action values are normalized commands.",
        "claim_level": "Retrospective multi-factor comparison; no pressure-only causal claim.",
        "next_action": "Use C1 references for context; a pressure-only ablation would require a separately approved plan."
    },
    {
        "from_method": "pressure_v4",
        "to_method": "adaptive_mpc",
        "exact_changes": (
            "pressure_v4 retains a V3-style rule planner with a pressure-only adjustment. "
            "adaptive_mpc uses an online guarded thermal model to search discrete action "
            "candidates and falls back to the tuned controller until excitation/residual gates pass."
        ),
        "observed_problem": "Scenario-paired loss/components describe the outcome, not the contribution of online model selection.",
        "hypothesis": "A guarded action search may improve the comfort/energy tradeoff once the model is sufficiently identified.",
        "required_metric": "Component loss, model readiness/fallback counts, selected candidates and comfort excursions.",
        "available_evidence": "Four matched loss/component pairs and pre-action temperatures/actions.",
        "missing_evidence": "Model readiness, residual/excitation state, candidate/fallback telemetry and an isolated MPC toggle.",
        "claim_level": "Retrospective multi-factor comparison; not an MPC ablation.",
        "next_action": "Report the paired outcomes and explicitly label the mechanism as a hypothesis."
    },
    {
        "from_method": "adaptive_mpc",
        "to_method": "thermal_interval_tuned",
        "exact_changes": (
            "The current docs describe distinct implementations: adaptive_mpc uses a guarded "
            "discrete action search with a tuned fallback; thermal_interval_tuned uses a "
            "grey-box/RLS model and interval-based plant mapper with tuned prior/margins. "
            "This is not a direct code-parent transition."
        ),
        "observed_problem": "The paired loss can show a difference between two controller families but cannot identify which design choice caused it.",
        "hypothesis": "A constrained interval planner may be more robust than a discrete candidate search in these scenarios.",
        "required_metric": "Comfort/energy/carbon losses, fallback/model diagnostics and mapper action traces.",
        "available_evidence": "Four matched loss/component pairs and pre-action sensors/actions.",
        "missing_evidence": "Per-step model state and controlled architecture ablation.",
        "claim_level": "Retrospective controller-family comparison only.",
        "next_action": "Keep the interpretation descriptive; do not infer general superiority."
    },
    {
        "from_method": "thermal_interval_tuned",
        "to_method": "state_cooling",
        "exact_changes": (
            "state_cooling adds state- and forecast-error-dependent cooling-margin adaptation "
            "to the interval-controller family: a bounded Q99 one-sided error risk, readiness "
            "checks, safe-band guard, and per-zone cooling-margin update."
        ),
        "observed_problem": "Components and sensor excursions can reveal whether loss changed, but not whether the adaptive margin was active.",
        "hypothesis": "Reducing excess cooling margin for stable, predictable zones may lower energy without unsafe high-side excursions.",
        "required_metric": "Cooling-margin state, eligibility/intervention counts, high-side sensor excursions, and all reward components.",
        "available_evidence": "Four matched component-loss pairs; zone sensors/bands and normalized actions allow retrospective excursions.",
        "missing_evidence": "Margin/readiness/error-quantile telemetry; no clean same-code on/off comparison in the old suite.",
        "claim_level": "Documented mechanism plus non-causal multi-factor rollout comparison.",
        "next_action": "State the hypothesis; do not treat lower loss or fewer cooling actions as proof of mechanism."
    },
    {
        "from_method": "state_cooling",
        "to_method": "dual_hysteresis",
        "exact_changes": (
            "dual_hysteresis retains cooling-risk logic and adds a separately guarded heating-risk "
            "margin based on one-sided forecast errors, with entry/keep/reset conditions and "
            "cool/heat latches. The latch gates margin adaptation; it is not an AHU dwell timer."
        ),
        "observed_problem": "AHU command transitions are measurable, but policy latch state and margin eligibility are not in historical diagnostics.",
        "hypothesis": "Hysteresis may prevent readiness/margin chattering; it does not necessarily reduce HVAC on/off transitions.",
        "required_metric": "Per-AHU command transitions and duty fraction, latch state, adaptive-margin state, comfort and energy/carbon.",
        "available_evidence": "Per-AHU discrete command transitions/duty, sensor-band excursions, and reward components for each scenario.",
        "missing_evidence": "Internal latch/margin values and same-controller latch-on/off comparison; sensor temperatures are not hidden true temperatures.",
        "claim_level": "Post-hoc descriptive comparison; switch-count differences cannot establish a hysteresis effect.",
        "next_action": "Report computed command transitions with the explicit limitation that they do not prove latch action."
    },
    {
        "from_method": "dual_hysteresis",
        "to_method": "hourly_heatlearn",
        "exact_changes": (
            "hourly_heatlearn adds delayed heat-command feedback and per-zone/per-hour surplus "
            "EMA correction to the heating margin, with sample/readiness/comfort guards. "
            "The two implementations also differ in parameterization; it is not a single-toggle ablation."
        ),
        "observed_problem": "Zone sensor/band traces and reward components show outcomes, not the feedback queue or learned hourly state.",
        "hypothesis": "Hourly surplus feedback may correct persistent over-heating while retaining risk-based protection.",
        "required_metric": "Heating margin before/after correction, eligible sample counts, startup sensor deficit, component losses.",
        "available_evidence": "Paired reward components; sensor deviations from observed bands; normalized zone/plant actions.",
        "missing_evidence": "Delayed queue and hourly EMA/sample state, true occupancy-conditioned comfort penalty attribution, controlled toggle.",
        "claim_level": "Retrospective combined-change comparison; no isolated hourly-feedback claim.",
        "next_action": "Describe measured traces and missing internal state; avoid attributing total delta to hourly learning."
    },
    {
        "from_method": "hourly_heatlearn",
        "to_method": "joint_economizer",
        "exact_changes": (
            "joint_economizer includes changed hourly-learning constants, adaptive preheat sizing, "
            "flow-weighted return-temperature iteration, and a joint SAT/recirculation search "
            "that can recompute pump/valve commands. It is not hourly_heatlearn plus only economizer."
        ),
        "observed_problem": "Old runs contain reward and final actions but no per-step joint-search activation, parent choice, fallback, or mapper errors.",
        "hypothesis": "Flow-aware joint SAT/recirculation choices may reduce proxy/energy cost without increasing modeled comfort violations.",
        "required_metric": "C2 paired loss components, optimization eligibility/candidate counts, selected-versus-parent plans, fallbacks and emitted actions.",
        "available_evidence": "Historical per-scenario reward components, sensor traces and normalized actions; new C2 will add passive mapper diagnostics.",
        "missing_evidence": "Old activation/choice/fallback telemetry; no attribution of historical joint gain to this layer alone.",
        "claim_level": "Historical comparison is multi-factor; only C2 can estimate the isolated joint layer on its two scenarios.",
        "next_action": "Use C2 for the scoped joint-layer claim; keep broader final-policy differences separate."
    },
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: tuple[str, ...] | list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _read_rows(path: Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        missing = [field for field in required if field not in reader.fieldnames]
        if missing:
            raise ValueError(f"CSV missing required columns {missing}: {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"CSV contains no data rows: {path}")
    for index, row in enumerate(rows, start=2):
        blank = [field for field in required if row.get(field) is None or row[field] == ""]
        if blank:
            raise ValueError(f"Missing values {blank} at CSV line {index}: {path}")
    return rows


def _number(row: dict[str, str], field: str, path: Path) -> float:
    try:
        value = float(row[field])
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(f"Invalid numeric {field} in {path}: {row.get(field)!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {field} in {path}: {value!r}")
    return value


def _config_morning_hour(config_path: Path) -> float:
    text = config_path.read_text(encoding="utf-8")
    match = re.search(r"^\s*morning_start_hour\s*=\s*([0-9.]+)\s*$", text, re.MULTILINE)
    if not match:
        raise ValueError(f"Could not identify morning_start_hour in {config_path}")
    return float(match.group(1))


def _diagnostic_metrics(
    rows: list[dict[str, str]],
    scenario_start: str,
    morning_start_hour: float,
    method: str,
) -> dict[str, Any]:
    first = datetime.fromisoformat(scenario_start)
    switch_counts: dict[str, int] = {}
    on_counts: dict[str, int] = {}
    previous: dict[str, int] = {}
    total_zone_steps = below_zone_steps = above_zone_steps = 0
    cold_deficits: list[float] = []
    hot_excursions: list[float] = []
    startup_cold_deficits: list[float] = []
    startup_hot_excursions: list[float] = []
    action_sums: dict[str, list[float]] = {}
    startup_steps = 0

    for index, row in enumerate(rows):
        expected = (first + timedelta(minutes=5 * index)).strftime("%Y-%m-%d %H:%M:%S")
        if row["timestamp"] != expected:
            raise ValueError(f"Diagnostic timestamp mismatch at step {index + 1}: {row['timestamp']} != {expected}")
        if row["phase"] != "pre_action_observation":
            raise ValueError(f"Unexpected diagnostic phase {row['phase']!r}")
        zones = json.loads(row["zone_ids_json"])
        temperatures = json.loads(row["zone_temperature_sensor_k_json"])
        lows = json.loads(row["comfort_low_sensor_k_json"])
        highs = json.loads(row["comfort_high_sensor_k_json"])
        if not (len(zones) == len(temperatures) == len(lows) == len(highs)):
            raise ValueError(f"Zone diagnostic arrays differ in length at step {index + 1}")
        step_time = first + timedelta(minutes=5 * index)
        step_hour = step_time.hour + step_time.minute / 60.0
        is_startup = (
            step_time.weekday() < 5
            and morning_start_hour <= step_hour < morning_start_hour + 3
        )
        if is_startup:
            startup_steps += 1
        for temp, low, high in zip(temperatures, lows, highs):
            if low is None or high is None:
                raise ValueError(f"Missing comfort-band sensor value at step {index + 1}")
            temp_value, low_value, high_value = float(temp), float(low), float(high)
            if not all(math.isfinite(value) for value in (temp_value, low_value, high_value)):
                raise ValueError(f"Non-finite sensor/band diagnostic at step {index + 1}")
            below = max(low_value - temp_value, 0.0)
            above = max(temp_value - high_value, 0.0)
            total_zone_steps += 1
            below_zone_steps += int(below > 0)
            above_zone_steps += int(above > 0)
            cold_deficits.append(below)
            hot_excursions.append(above)
            if is_startup:
                startup_cold_deficits.append(below)
                startup_hot_excursions.append(above)
        actions = json.loads(row["continuous_action_normalized_json"])
        for name, value in actions.items():
            numeric_value = float(value)
            if not math.isfinite(numeric_value):
                raise ValueError(f"Non-finite action diagnostic {name} at step {index + 1}")
            action_sums.setdefault(name, []).append(numeric_value)
        discrete = json.loads(row["discrete_action_json"])
        for name, raw_value in discrete.items():
            if "ahu_" not in name or "run_command" not in name:
                continue
            value = int(raw_value)
            if value not in (0, 1):
                raise ValueError(f"Invalid AHU run command {value} for {name}")
            on_counts[name] = on_counts.get(name, 0) + value
            if name in previous:
                switch_counts[name] = switch_counts.get(name, 0) + int(previous[name] != value)
            else:
                switch_counts[name] = 0
            previous[name] = value

    means = {
        name: statistics.fmean(values)
        for name, values in action_sums.items()
        if values
    }
    return {
        "method": method,
        "diagnostic_steps": len(rows),
        "ahu_switches_total": sum(switch_counts.values()),
        "ahu_switches_by_device_json": json.dumps(switch_counts, sort_keys=True, separators=(",", ":")),
        "ahu_on_fraction_mean": (
            statistics.fmean(on_counts[name] / len(rows) for name in on_counts)
            if on_counts else None
        ),
        "sensor_zone_step_fraction_below_band": below_zone_steps / total_zone_steps if total_zone_steps else None,
        "sensor_mean_cold_deficit_k": statistics.fmean(cold_deficits) if cold_deficits else None,
        "sensor_mean_hot_excursion_k": statistics.fmean(hot_excursions) if hot_excursions else None,
        "startup_window": (
            "Weekdays only; config morning_start_hour through morning_start_hour + 3h; "
            "pre-action sensors; no occupancy inference"
        ),
        "startup_steps": startup_steps,
        "startup_sensor_zone_step_fraction_below_band": (
            sum(value > 0 for value in startup_cold_deficits) / len(startup_cold_deficits)
            if startup_cold_deficits else None
        ),
        "startup_sensor_mean_cold_deficit_k": (
            statistics.fmean(startup_cold_deficits) if startup_cold_deficits else None
        ),
        "startup_sensor_mean_hot_excursion_k": (
            statistics.fmean(startup_hot_excursions) if startup_hot_excursions else None
        ),
        "normalized_action_means_json": json.dumps(means, sort_keys=True, separators=(",", ":")),
        "interpretation_note": (
            "Temperatures are reported zone sensors versus observed setpoint bands, not hidden true temperatures "
            "or occupancy-conditioned comfort; action values are normalized commands, not measured pressure/flow."
        ),
    }


def _attempts_for(run_dir: Path) -> list[Path]:
    if not run_dir.is_dir():
        return []
    return sorted(
        (path for path in run_dir.iterdir() if path.is_dir() and path.name.startswith("attempt-")),
        key=lambda path: path.name,
    )


def audit_existing_suite(existing: Path, root: Path = ROOT) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    frozen_plan_path = existing / "plan_frozen.json"
    status_path = existing / "suite_status.json"
    frozen = _read_json(frozen_plan_path)
    old_environment = frozen["environment"]
    suite_status = _read_json(status_path)
    jobs = frozen["jobs"]
    source_plan = load_plan()
    expected_jobs = {job["run_id"] for job in expand_jobs(source_plan)}
    frozen_jobs = {job["run_id"] for job in jobs}
    if frozen_jobs != expected_jobs:
        raise ValueError("Frozen report-suite run IDs differ from the original fixed plan")
    current_source_hashes = {
        relative: sha256_file(root / relative)
        for relative in SIMULATION_SOURCES
        if (root / relative).is_file()
    }
    current_package_versions: dict[str, str | None] = {}
    try:
        import importlib.metadata

        for name in ("gin-config", "gymnasium", "matplotlib", "numpy", "pandas", "protobuf", "scipy"):
            try:
                current_package_versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                current_package_versions[name] = None
    except ImportError:
        current_package_versions = {}

    run_records: dict[str, dict[str, Any]] = {}
    diagnostics_aggregates: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    run_audits: list[dict[str, Any]] = []
    for job in jobs:
        run_dir = existing / "runs" / job["run_id"]
        attempts = _attempts_for(run_dir)
        selected: Path | None = None
        selected_protocol: dict[str, Any] | None = None
        selected_summary: dict[str, Any] | None = None
        for attempt in reversed(attempts):
            try:
                candidate_summary = _read_json(attempt / "summary.json")
                candidate_protocol = _read_json(attempt / "protocol.json")
            except (OSError, json.JSONDecodeError):
                continue
            if candidate_summary.get("status") == "complete":
                selected, selected_protocol, selected_summary = attempt, candidate_protocol, candidate_summary
                break
        record: dict[str, Any] = {
            "run_id": job["run_id"],
            "stage": job["stage"],
            "method": job["method"],
            "scenario": job["case"],
            "requested_steps": job["steps"],
            "status": "missing",
            "attempt_count": len(attempts),
            "attempt_path": str(selected.relative_to(existing)) if selected else None,
            "errors": [],
        }
        try:
            if selected is None or selected_protocol is None or selected_summary is None:
                raise ValueError("No complete attempt found")
            attempt = selected
            protocol = selected_protocol
            summary = selected_summary
            progress = _read_json(attempt / "progress.json")
            reward_path = attempt / "reward_components.csv"
            diagnostic_path = attempt / "diagnostics.csv"
            required_artifacts = (
                "progress.json",
                "reward_components.csv",
                "diagnostics.csv",
                "stdout.log",
                "stderr.log",
            )
            missing_artifacts = [name for name in required_artifacts if not (attempt / name).is_file()]
            if missing_artifacts:
                raise ValueError(f"Missing run artifacts: {missing_artifacts}")
            if (
                summary.get("end_reason") != "requested_steps_reached"
                or summary.get("status") != "complete"
            ):
                raise ValueError("Run did not reach the requested step count for the recorded end reason")
            reward_rows = _read_rows(reward_path, REWARD_FIELDS)
            diagnostic_rows = _read_rows(diagnostic_path, DIAGNOSTIC_FIELDS)
            requested = int(job["steps"])
            if (
                int(summary.get("steps", -1)) != requested
                or int(summary.get("requested_steps", -1)) != requested
                or progress.get("status") != "complete"
                or int(progress.get("completed_steps", -1)) != requested
                or protocol.get("method") != job["method"]
                or protocol.get("case") != job["case"]
                or int(protocol.get("steps", -1)) != requested
                or summary.get("method") != job["method"]
                or summary.get("scenario") != job["case"]
            ):
                raise ValueError("Run summary/progress do not certify all requested steps as complete")
            if len(reward_rows) != requested or len(diagnostic_rows) != requested:
                raise ValueError(
                    f"Expected {requested} reward/diagnostic rows; found {len(reward_rows)}/{len(diagnostic_rows)}"
                )
            for index, reward_row in enumerate(reward_rows, start=1):
                if int(reward_row["step"]) != index or int(diagnostic_rows[index - 1]["step"]) != index:
                    raise ValueError(f"Missing or out-of-order step at row {index}")
                values = {field: _number(reward_row, field, reward_path) for field in REWARD_FIELDS[2:]}
                if not math.isclose(values["loss"], -values["agent_reward"], rel_tol=1e-7, abs_tol=1e-9):
                    raise ValueError(f"Loss sign mismatch at step {index}")
                if not math.isclose(
                    values["comfort_loss"] + values["energy_loss"] + values["carbon_loss"],
                    values["loss"],
                    rel_tol=1e-5,
                    abs_tol=1e-7,
                ):
                    raise ValueError(f"Reward decomposition mismatch at step {index}")
                expected_reward_timestamp = (
                    datetime.fromisoformat(config_start_timestamp(root / job["config"]))
                    + timedelta(minutes=5 * index)
                ).strftime("%Y-%m-%d %H:%M:%S")
                if reward_row["timestamp"] != expected_reward_timestamp:
                    raise ValueError(f"Reward timestamp mismatch at step {index}")
                if diagnostic_rows[index - 1]["next_timestamp"] != reward_row["timestamp"]:
                    raise ValueError(f"Diagnostic next_timestamp mismatch at step {index}")
            totals = {
                "total_reward": math.fsum(_number(row, "agent_reward", reward_path) for row in reward_rows),
                "mean_reward": statistics.fmean(_number(row, "agent_reward", reward_path) for row in reward_rows),
                "loss": statistics.fmean(_number(row, "loss", reward_path) for row in reward_rows),
                "comfort_loss": statistics.fmean(_number(row, "comfort_loss", reward_path) for row in reward_rows),
                "energy_loss": statistics.fmean(_number(row, "energy_loss", reward_path) for row in reward_rows),
                "carbon_loss": statistics.fmean(_number(row, "carbon_loss", reward_path) for row in reward_rows),
            }
            for key, actual in totals.items():
                if not math.isclose(float(summary[key]), actual, rel_tol=1e-7, abs_tol=1e-9):
                    raise ValueError(f"summary {key} mismatch: {summary[key]} != {actual}")
            config_path = root / job["config"]
            assets_current = referenced_config_assets(config_path, root)
            assets_old = job.get("config_dependencies", [])
            assets_compatible = assets_current == assets_old
            source_old = protocol.get("environment", {}).get("source_sha256", {})
            source_diff = {
                name: {"frozen": source_old.get(name), "current": current_source_hashes.get(name)}
                for name in SIMULATION_SOURCES
                if source_old.get(name) != current_source_hashes.get(name)
            }
            package_old = protocol.get("environment", {}).get("packages", {})
            package_diff = {
                name: {"frozen": package_old.get(name), "current": current_package_versions.get(name)}
                for name in current_package_versions
                if package_old.get(name) != current_package_versions.get(name)
            }
            runtime_old = protocol.get("environment", {})
            runtime_current = {
                "implementation": platform.python_implementation(),
                "python": sys.version,
                "platform": platform.platform(),
            }
            runtime_diff = {
                name: {"frozen": runtime_old.get(name), "current": value}
                for name, value in runtime_current.items()
                if runtime_old.get(name) != value
            }
            frozen_environment_match = runtime_old == old_environment
            start_ok = protocol.get("default_start_timestamp") == config_start_timestamp(config_path)
            seed_ok = (
                protocol.get("random_seed") == job["random_seed"]
                and protocol.get("random_seeds") == config_random_seeds(config_path)
            )
            summary_start_ok = str(summary.get("actual_start_timestamp", ""))[:16] == config_start_timestamp(config_path)[:16]
            method_hash_ok = (
                protocol.get("method_sha256") == sha256_file(root / "smart_buildings" / "baselines" / "transfer_policy.py")
                and protocol.get("suite_protocol_sha256") == job.get("protocol_sha256")
            )
            record.update(
                {
                    "status": "complete",
                    **totals,
                    "actual_steps": len(reward_rows),
                    "reward_rows": len(reward_rows),
                    "diagnostic_rows": len(diagnostic_rows),
                    "finite_reward_numeric_cells": len(reward_rows) * len(REWARD_FIELDS[2:]),
                    "decomposition_rows_verified": len(reward_rows),
                    "reward_sha256": sha256_file(reward_path),
                    "diagnostics_sha256": sha256_file(diagnostic_path),
                    "protocol_sha256": protocol.get("protocol_sha256"),
                    "suite_protocol_sha256": protocol.get("suite_protocol_sha256"),
                    "policy_sha256": protocol.get("method_sha256"),
                    "config_dependencies_match_current": assets_compatible,
                    "simulation_source_differences": source_diff,
                    "package_differences": package_diff,
                    "runtime_differences": runtime_diff,
                    "protocol_environment_matches_frozen": frozen_environment_match,
                    "start_timestamp_match": start_ok and summary_start_ok,
                    "seed_match": seed_ok,
                    "policy_hash_match": method_hash_ok,
                }
            )
            if not assets_compatible:
                raise ValueError("Current config dependency hashes differ from the run protocol")
            if source_diff:
                raise ValueError(f"Simulation source hashes differ: {source_diff}")
            if package_diff:
                raise ValueError(f"Environment package versions differ: {package_diff}")
            if runtime_diff or not frozen_environment_match:
                raise ValueError(f"Runtime fingerprint differs from frozen environment: {runtime_diff}")
            if not (start_ok and summary_start_ok and seed_ok and method_hash_ok):
                raise ValueError("Start timestamp, seed, or policy source hash mismatch")
            record["protocol_compatible"] = True
            run_records[job["run_id"]] = {
                **job,
                **totals,
                "status": "complete",
                "attempt": selected,
                "suite_id": protocol.get("suite_protocol_sha256"),
                "method_sha256": protocol.get("method_sha256"),
                "protocol": protocol,
            }
            diagnostics_aggregates.append(
                {
                    **_diagnostic_metrics(
                        diagnostic_rows,
                        config_start_timestamp(config_path),
                        _config_morning_hour(config_path),
                        job["method"],
                    ),
                    "stage": job["stage"],
                    "scenario": job["case"],
                    "run_id": job["run_id"],
                    "suite_id": protocol.get("suite_protocol_sha256"),
                }
            )
        except Exception as exc:
            record["status"] = "invalid"
            record["errors"].append(str(exc))
            errors.append({"run_id": job["run_id"], "error": str(exc)})
        run_audits.append(record)

    stage_a = [row for row in run_audits if row["stage"] == "A"]
    compatible_a = len(stage_a) == 32 and all(
        row["status"] == "complete" and row.get("protocol_compatible") for row in stage_a
    )
    audit = {
        "audit_version": 1,
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "existing_suite_root": str(existing),
        "frozen_plan_sha256": sha256_file(frozen_plan_path),
        "suite_status": suite_status,
        "expected": {
            "runs": int(source_plan["expected_total_runs"]),
            "steps": int(source_plan["expected_total_steps"]),
            "stage_a_runs": 32,
            "stage_a_steps": 27648,
        },
        "observed": {
            "attempted_run_ids": len(run_audits),
            "complete_compatible_runs": sum(row["status"] == "complete" for row in run_audits),
            "complete_compatible_steps": sum(
                int(row.get("actual_steps", 0)) for row in run_audits if row["status"] == "complete"
            ),
            "valid_stage_a_runs": sum(row["stage"] == "A" and row["status"] == "complete" for row in run_audits),
            "valid_stage_a_steps": sum(
                int(row.get("actual_steps", 0))
                for row in run_audits if row["stage"] == "A" and row["status"] == "complete"
            ),
        },
        "compatibility": {
            "stage_a_can_pair_with_c1": compatible_a,
            "comparison_semantics": (
                "The old run and extension evaluator have different script hashes. Pairing is allowed only "
                "because the extension is required to reuse the old single-reward capture/decomposition and "
                "pre-action diagnostic helpers, and this audit verifies the simulation, policy, config, assets, "
                "packages, seed and timestamps. The extension runner records its own current hashes; it does not "
                "rewrite historical hashes."
            ),
            "bookkeeping_only_orchestrator_change_recorded": bool(
                suite_status.get("orchestrator_changed_since_freeze")
                and suite_status.get("orchestrator_change_scope")
            ),
        },
        "current_simulation_source_sha256": current_source_hashes,
        "current_packages": current_package_versions,
        "runs": run_audits,
        "errors": errors,
        "old_data_was_modified": False,
        "no_reward_or_occupancy_recomputation": True,
    }
    return audit, run_records, diagnostics_aggregates


def build_transition_comparisons(
    run_records: dict[str, dict[str, Any]],
    plan: dict[str, Any],
) -> list[dict[str, Any]]:
    jobs = {job["run_id"]: job for job in expand_jobs(plan)}
    by_method_case = {
        (job["method"], job["case"]): run_records[job["run_id"]]
        for job in jobs.values()
        if job["stage"] == "A" and job["run_id"] in run_records
    }
    rows = []
    for transition in TRANSITIONS:
        for scenario in plan["stages"]["A"]["scenarios"]:
            case = scenario["case"]
            before = by_method_case.get((transition["from_method"], case))
            after = by_method_case.get((transition["to_method"], case))
            if before is None or after is None:
                rows.append(
                    {
                        "from_method": transition["from_method"],
                        "to_method": transition["to_method"],
                        "scenario": case,
                        "status": "comparison_unavailable",
                    }
                )
                continue
            delta = {
                key: float(after[key]) - float(before[key])
                for key in ("loss", "comfort_loss", "energy_loss", "carbon_loss")
            }
            loss_before = float(before["loss"])
            relative = 100.0 * (float(after["loss"]) / loss_before - 1.0) if abs(loss_before) > 1e-12 else None
            rows.append(
                {
                    "from_method": transition["from_method"],
                    "to_method": transition["to_method"],
                    "scenario": case,
                    "status": "paired_historical_run",
                    "from_loss": before["loss"],
                    "to_loss": after["loss"],
                    "delta_loss": delta["loss"],
                    "relative_loss_change_percent": relative,
                    "from_comfort_loss": before["comfort_loss"],
                    "to_comfort_loss": after["comfort_loss"],
                    "delta_comfort_loss": delta["comfort_loss"],
                    "from_energy_loss": before["energy_loss"],
                    "to_energy_loss": after["energy_loss"],
                    "delta_energy_loss": delta["energy_loss"],
                    "from_carbon_loss": before["carbon_loss"],
                    "to_carbon_loss": after["carbon_loss"],
                    "delta_carbon_loss": delta["carbon_loss"],
                    "claim_level": "Historical Stage A development comparison; not a single-factor ablation.",
                }
            )
    return rows


def build_transition_evidence(run_records: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    plan = load_plan()
    comparisons = build_transition_comparisons(run_records, plan)
    rows = []
    for transition in TRANSITIONS:
        pairs = [
            row for row in comparisons
            if row["from_method"] == transition["from_method"]
            and row["to_method"] == transition["to_method"]
            and row["status"] == "paired_historical_run"
        ]
        observed = transition["observed_problem"]
        if pairs:
            relative = [float(row["relative_loss_change_percent"]) for row in pairs]
            component_deltas = {
                name: statistics.fmean(float(row[f"delta_{name}_loss"]) for row in pairs)
                for name in ("comfort", "energy", "carbon")
            }
            observed = (
                f"Post-hoc Stage A result: mean paired loss delta {statistics.fmean(float(r['delta_loss']) for r in pairs):.8g}; "
                f"mean per-scenario relative change {statistics.fmean(relative):.3f}% "
                f"(range {min(relative):.3f}% to {max(relative):.3f}%; "
                f"loss lower in {sum(value < 0 for value in relative)}/{len(relative)} scenarios). "
                f"Mean component deltas (comfort/energy/carbon) "
                f"{component_deltas['comfort']:.8g}/{component_deltas['energy']:.8g}/{component_deltas['carbon']:.8g}. "
                "This is descriptive evidence, not a causal mechanism test."
            )
        rows.append(
            {
                **transition,
                "observed_problem": observed,
                "evidence_window": "Historical suite Stage A; 864 steps per scenario, four scenarios.",
            }
        )
    return rows


EXTENSION_REWARD_NUMERIC = (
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
C1_BASELINE_METHODS = ("bang_bang", "fixed_setpoint", "pid", "pid_water", "all_off")
C1_OFFICIAL_BASELINE_METHODS = ("bang_bang", "fixed_setpoint", "pid", "pid_water")


def _read_csv_allow_empty(path: Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        missing = [field for field in required if field not in reader.fieldnames]
        if missing:
            raise ValueError(f"CSV missing required columns {missing}: {path}")
        return list(reader)


def _extension_attempt_valid(
    attempt: Path,
    job: dict[str, Any],
    plan: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol = _read_json(attempt / "protocol.json")
    signature = protocol.get("protocol_sha256")
    unsigned = {key: value for key, value in protocol.items() if key != "protocol_sha256"}
    if signature != hashlib.sha256(
        json.dumps(unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest():
        raise ValueError("protocol signature does not match contents")
    if (
        protocol.get("run_id") != job["run_id"]
        or protocol.get("stage") != job["stage"]
        or protocol.get("method") != job["method"]
        or protocol.get("variant") != job["variant"]
        or protocol.get("scenario") != job["scenario"]
        or int(protocol.get("steps", -1)) != job["steps"]
        or int(protocol.get("random_seed", -1)) != int(plan["random_seed"])
        or protocol.get("extension_plan_sha256") != sha256_file(EXTENSION_PLAN_PATH)
    ):
        raise ValueError("protocol does not match the fixed extension plan")
    environment = protocol.get("environment", {})
    environment_sha = hashlib.sha256(
        json.dumps(environment, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    expected_suite_id = hashlib.sha256(
        json.dumps(
            {
                "plan_sha256": protocol["extension_plan_sha256"],
                "environment_sha256": environment_sha,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()
    if protocol.get("suite_id") != expected_suite_id:
        raise ValueError("suite ID is inconsistent with frozen plan and environment fingerprint")
    if protocol.get("source_sha256", {}).get(protocol.get("policy_source")) != protocol.get("method_sha256"):
        raise ValueError("policy hash differs from recorded source hash map")
    expected_baselines = {
        "bang_bang": ("smart_buildings/baselines/bang_bang.py", "official_starter_baseline"),
        "fixed_setpoint": ("smart_buildings/baselines/fixed_setpoint.py", "official_starter_baseline"),
        "pid": ("smart_buildings/baselines/pid.py", "official_starter_baseline"),
        "pid_water": ("smart_buildings/baselines/pid_plus.py", "official_starter_baseline"),
        "all_off": ("smart_buildings/baselines/all_off.py", "runnable_reference_not_official_baseline"),
    }
    if set(protocol.get("baseline_manifest", {})) != set(expected_baselines):
        raise ValueError("baseline source manifest is incomplete")
    for name, (source, role) in expected_baselines.items():
        manifest = protocol["baseline_manifest"][name]
        if (
            manifest.get("source") != source
            or manifest.get("role") != role
            or manifest.get("sha256") != protocol.get("source_sha256", {}).get(source)
        ):
            raise ValueError(f"baseline source manifest mismatch for {name}")
    config_path = ROOT / f"smart_buildings/training_scenarios/{job['scenario']}/config.gin"
    if protocol.get("config_dependencies") != referenced_config_assets(config_path, ROOT):
        raise ValueError("config/weather/map hashes differ from the current scenario inputs")
    if protocol.get("default_start_timestamp") != config_start_timestamp(config_path):
        raise ValueError("protocol does not use the scenario's configured start timestamp")
    if protocol.get("random_seeds") != config_random_seeds(config_path):
        raise ValueError("protocol seed metadata differs from the frozen scenario and suite seed")
    if job["stage"] == "C2":
        expected_enabled = job["variant"] == "joint_on"
        if protocol.get("joint_economizer_enabled") is not expected_enabled:
            raise ValueError("joint ablation flag does not match the C2 variant")
    summary = _read_json(attempt / "summary.json")
    progress = _read_json(attempt / "progress.json")
    if (
        summary.get("status") != "complete"
        or progress.get("status") != "complete"
        or int(summary.get("steps", -1)) != job["steps"]
        or int(summary.get("requested_steps", -1)) != job["steps"]
        or int(progress.get("completed_steps", -1)) != job["steps"]
        or summary.get("method") != job["method"]
        or summary.get("variant") != job["variant"]
        or summary.get("scenario") != job["scenario"]
        or summary.get("protocol_sha256") != signature
        or summary.get("suite_id") != protocol.get("suite_id")
        or summary.get("end_reason") not in {
            "requested_steps_reached",
            "terminated_at_requested_steps",
            "truncated_at_requested_steps",
        }
    ):
        raise ValueError("summary/progress do not certify a complete requested rollout")
    if str(summary.get("actual_start_timestamp", ""))[:16] != protocol["default_start_timestamp"][:16]:
        raise ValueError("actual simulator start differs from the configured start timestamp")

    artifact_names = (
        "protocol.json",
        "progress.json",
        "summary.json",
        "reward_components.csv",
        "diagnostics.csv",
        "joint_mapper_diagnostics.csv",
        "stdout.log",
        "stderr.log",
    )
    integrity = _read_json(attempt / "run_integrity.json")
    hashes = integrity.get("artifact_sha256", {})
    if set(hashes) != set(artifact_names):
        raise ValueError("artifact integrity manifest is incomplete or contains unexpected artifacts")
    for name in artifact_names:
        if not (attempt / name).is_file() or sha256_file(attempt / name) != hashes[name]:
            raise ValueError(f"artifact checksum mismatch: {name}")

    rewards = _read_rows(attempt / "reward_components.csv", REWARD_FIELDS)
    diagnostics = _read_rows(attempt / "diagnostics.csv", DIAGNOSTIC_FIELDS)
    joint = _read_csv_allow_empty(attempt / "joint_mapper_diagnostics.csv", JOINT_DIAGNOSTIC_FIELDS)
    if len(rewards) != job["steps"] or len(diagnostics) != job["steps"]:
        raise ValueError("reward/diagnostic rows do not match requested steps")
    if (job["stage"] == "C2" and len(joint) != job["steps"]) or (
        job["stage"] == "C1" and joint
    ):
        raise ValueError("joint mapper diagnostics have an unexpected row count")

    start = datetime.fromisoformat(protocol["default_start_timestamp"])
    reward_sums = {name: 0.0 for name in ("agent_reward", "comfort_loss", "energy_loss", "carbon_loss")}
    for index, row in enumerate(rewards, start=1):
        diagnostic = diagnostics[index - 1]
        pre_action_time = (start + timedelta(minutes=5 * (index - 1))).strftime("%Y-%m-%d %H:%M:%S")
        reward_time = (start + timedelta(minutes=5 * index)).strftime("%Y-%m-%d %H:%M:%S")
        if (
            int(row["step"]) != index
            or int(diagnostic["step"]) != index
            or diagnostic["phase"] != "pre_action_observation"
            or diagnostic["timestamp"] != pre_action_time
            or diagnostic["next_timestamp"] != reward_time
            or row["timestamp"] != reward_time
        ):
            raise ValueError(f"step/timestamp mismatch at row {index}")
        numbers = {name: _number(row, name, attempt / "reward_components.csv") for name in EXTENSION_REWARD_NUMERIC}
        if not math.isclose(numbers["loss"], -numbers["agent_reward"], rel_tol=1e-7, abs_tol=1e-9):
            raise ValueError(f"reward/loss sign mismatch at step {index}")
        if not math.isclose(
            numbers["comfort_loss"] + numbers["energy_loss"] + numbers["carbon_loss"],
            numbers["loss"],
            rel_tol=1e-5,
            abs_tol=1e-7,
        ):
            raise ValueError(f"reward decomposition mismatch at step {index}")
        for field in (
            "zone_ids_json",
            "zone_temperature_sensor_k_json",
            "comfort_low_sensor_k_json",
            "comfort_high_sensor_k_json",
            "continuous_action_normalized_json",
            "discrete_action_json",
        ):
            if not diagnostic[field]:
                raise ValueError(f"missing diagnostic value {field} at step {index}")
        zones = json.loads(diagnostic["zone_ids_json"])
        temperatures = json.loads(diagnostic["zone_temperature_sensor_k_json"])
        lows = json.loads(diagnostic["comfort_low_sensor_k_json"])
        highs = json.loads(diagnostic["comfort_high_sensor_k_json"])
        if not (len(zones) == len(temperatures) == len(lows) == len(highs)) or not zones:
            raise ValueError(f"sensor/band arrays differ or are empty at step {index}")
        for values in (temperatures, lows, highs):
            if any(value is None or not math.isfinite(float(value)) for value in values):
                raise ValueError(f"non-finite or missing sensor/band value at step {index}")
        continuous = json.loads(diagnostic["continuous_action_normalized_json"])
        discrete = json.loads(diagnostic["discrete_action_json"])
        if not continuous or not discrete:
            raise ValueError(f"empty action diagnostics at step {index}")
        if any(not math.isfinite(float(value)) for value in continuous.values()):
            raise ValueError(f"non-finite continuous action at step {index}")
        if any(int(value) not in (0, 1) for value in discrete.values()):
            raise ValueError(f"invalid discrete action at step {index}")
        for key in reward_sums:
            reward_sums[key] += numbers[key]
        if job["stage"] == "C2":
            mapper = joint[index - 1]
            expected_joint_calls = int(job["variant"] == "joint_on")
            if (
                int(mapper["step"]) != index
                or mapper["variant"] != job["variant"]
                or int(mapper["plant_mapper_calls"]) != 1
                or int(mapper["joint_map_calls"]) != expected_joint_calls
            ):
                raise ValueError(f"joint mapper call diagnostics mismatch at step {index}")
            for name in JOINT_DIAGNOSTIC_FIELDS[3:]:
                if name in {"variant"}:
                    continue
                if not math.isfinite(float(mapper[name])):
                    raise ValueError(f"non-finite joint mapper diagnostic {name} at step {index}")

    for name, total in reward_sums.items():
        summary_name = "total_reward" if name == "agent_reward" else name
        expected = total if name == "agent_reward" else total / job["steps"]
        if not math.isclose(float(summary[summary_name]), expected, rel_tol=1e-7, abs_tol=1e-9):
            raise ValueError(f"summary {summary_name} does not match raw reward rows")
    mean_reward = reward_sums["agent_reward"] / job["steps"]
    if not math.isclose(float(summary["mean_reward"]), mean_reward, rel_tol=1e-7, abs_tol=1e-9):
        raise ValueError("summary mean_reward does not match raw reward rows")
    if not math.isclose(float(summary["loss"]), -mean_reward, rel_tol=1e-7, abs_tol=1e-9):
        raise ValueError("summary loss does not match raw reward rows")
    return protocol, summary, progress


def audit_extension_runs(
    extension: Path,
    plan: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    jobs = []
    for scenario in plan["stages"]["C1"]["scenarios"]:
        for method in plan["stages"]["C1"]["methods"]:
            case = scenario["case"]
            jobs.append(
                {
                    "run_id": f"C1__{method}__{case.replace('/', '__')}",
                    "stage": "C1",
                    "method": method,
                    "variant": None,
                    "scenario": case,
                    "steps": int(plan["stages"]["C1"]["steps"]),
                    "role": scenario["role"],
                }
            )
    for scenario in plan["stages"]["C2"]["scenarios"]:
        for variant in plan["stages"]["C2"]["variants"]:
            case = scenario["case"]
            jobs.append(
                {
                    "run_id": f"C2__{variant['variant']}__{case.replace('/', '__')}",
                    "stage": "C2",
                    "method": plan["stages"]["C2"]["method"],
                    "variant": variant["variant"],
                    "scenario": case,
                    "steps": int(plan["stages"]["C2"]["steps"]),
                    "role": scenario["role"],
                }
            )
    records: dict[str, dict[str, Any]] = {}
    audit_rows = []
    errors = []
    for job in jobs:
        run_dir = extension / "runs" / job["run_id"]
        attempts = _attempts_for(run_dir)
        selected = None
        selected_protocol = None
        selected_summary = None
        attempt_errors = []
        for attempt in reversed(attempts):
            try:
                protocol, summary, _ = _extension_attempt_valid(attempt, job, plan)
                selected, selected_protocol, selected_summary = attempt, protocol, summary
                break
            except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                attempt_errors.append(f"{attempt.name}: {exc}")
        record = {
            "run_id": job["run_id"],
            "stage": job["stage"],
            "method": job["method"],
            "variant": job["variant"],
            "scenario": job["scenario"],
            "requested_steps": job["steps"],
            "attempt_count": len(attempts),
            "status": "missing",
            "attempt_path": str(selected.relative_to(extension)) if selected else None,
            "attempt_errors": attempt_errors,
        }
        if selected is not None and selected_protocol is not None and selected_summary is not None:
            p = selected_protocol
            summary = selected_summary
            current_config = ROOT / f"smart_buildings/training_scenarios/{job['scenario']}/config.gin"
            config_match = p.get("config_dependencies") == referenced_config_assets(current_config, ROOT)
            start_match = p.get("default_start_timestamp") == config_start_timestamp(current_config)
            seed_match = p.get("random_seed") == plan["random_seed"] and p.get("random_seeds", {}).get(
                "python_and_numpy_process_seed"
            ) == plan["random_seed"]
            role = (
                "official_starter_baseline"
                if job["method"] in C1_OFFICIAL_BASELINE_METHODS
                else "runnable_reference_not_official_baseline"
                if job["method"] == "all_off"
                else "current_policy"
            )
            record.update(
                {
                    "status": "complete",
                    "suite_id": p.get("suite_id"),
                    "protocol_sha256": p.get("protocol_sha256"),
                    "method_sha256": p.get("method_sha256"),
                    "config_dependencies": p.get("config_dependencies"),
                    "config_match_current": config_match,
                    "start_timestamp_match": start_match,
                    "seed_match": seed_match,
                    "baseline_role": role,
                    "steps": summary["steps"],
                    "loss": summary["loss"],
                    "mean_reward": summary["mean_reward"],
                    "total_reward": summary["total_reward"],
                    "comfort_loss": summary["comfort_loss"],
                    "energy_loss": summary["energy_loss"],
                    "carbon_loss": summary["carbon_loss"],
                    "runtime_seconds": summary.get("runtime_seconds"),
                    "joint_mapper_totals": summary.get("joint_mapper_totals"),
                }
            )
            records[job["run_id"]] = {
                **job,
                **record,
                "attempt": selected,
                "protocol": p,
                "summary": summary,
            }
            if not (config_match and start_match and seed_match):
                record["compatibility_status"] = "run provenance valid; current config/start/seed differs"
        else:
            record["attempt_errors"] = attempt_errors
            if attempt_errors:
                record["status"] = "invalid"
                errors.extend(
                    {"run_id": job["run_id"], "error": detail}
                    for detail in attempt_errors
                )
        audit_rows.append(record)

    complete = [row for row in audit_rows if row["status"] == "complete"]
    suite_ids = sorted({row["suite_id"] for row in complete})
    audit = {
        "extension_root": str(extension),
        "expected": {
            "runs": int(plan["expected_total_runs"]),
            "steps": int(plan["expected_total_steps"]),
            "C1_runs": int(plan["stages"]["C1"]["expected_runs"]),
            "C1_steps": int(plan["stages"]["C1"]["expected_steps"]),
            "C2_runs": int(plan["stages"]["C2"]["expected_runs"]),
            "C2_steps": int(plan["stages"]["C2"]["expected_steps"]),
        },
        "observed": {
            "attempted_run_ids": len(audit_rows),
            "complete_runs": len(complete),
            "complete_steps": sum(int(row["steps"]) for row in complete),
            "C1_complete_runs": sum(row["stage"] == "C1" for row in complete),
            "C1_complete_steps": sum(int(row["steps"]) for row in complete if row["stage"] == "C1"),
            "C2_complete_runs": sum(row["stage"] == "C2" for row in complete),
            "C2_complete_steps": sum(int(row["steps"]) for row in complete if row["stage"] == "C2"),
        },
        "suite_ids": suite_ids,
        "runs": audit_rows,
        "errors": errors,
        "raw_results_modified": False,
        "interrupted_simulator_state_resumed": False,
    }
    return audit, records


def _relative_loss(candidate: float, reference: float) -> float | None:
    if abs(reference) <= 1e-12:
        return None
    return 100.0 * (candidate / reference - 1.0)


def build_baseline_comparisons(
    historical: dict[str, dict[str, Any]],
    extension: dict[str, dict[str, Any]],
    old_plan: dict[str, Any],
    extension_plan: dict[str, Any],
    history_compatible: bool,
    secondary_metrics: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    for scenario in extension_plan["stages"]["C1"]["scenarios"]:
        case = scenario["case"]
        for current_method in old_plan["stages"]["A"]["methods"]:
            old_job = next(
                job for job in expand_jobs(old_plan)
                if job["stage"] == "A" and job["method"] == current_method and job["case"] == case
            )
            old_result = historical.get(old_job["run_id"]) if history_compatible else None
            old_secondary = secondary_metrics.get(old_job["run_id"])
            for baseline in C1_BASELINE_METHODS:
                new_id = f"C1__{baseline}__{case.replace('/', '__')}"
                new_result = extension.get(new_id)
                new_secondary = secondary_metrics.get(new_id)
                status = "paired"
                if old_result is None:
                    status = (
                        "cross_suite_compatibility_not_confirmed"
                        if not history_compatible
                        else "historical_run_unavailable_or_incompatible"
                    )
                elif new_result is None:
                    status = "C1_run_not_complete_or_invalid"
                row: dict[str, Any] = {
                    "scenario": case,
                    "current_method": current_method,
                    "reference_method": baseline,
                    "reference_role": (
                        "official_starter_baseline"
                        if baseline in C1_OFFICIAL_BASELINE_METHODS
                        else "runnable_reference_not_official_baseline"
                    ),
                    "status": status,
                    "steps": 864 if status == "paired" else None,
                    "seed": extension_plan["random_seed"],
                    "suite_id_historical": old_result.get("suite_id") if old_result else None,
                    "suite_id_extension": new_result.get("suite_id") if new_result else None,
                    "historical_attempt": (
                        str(old_result["attempt"]) if old_result else None
                    ),
                    "reference_attempt": (
                        str(new_result["attempt"]) if new_result else None
                    ),
                    "current_loss": old_result.get("loss") if old_result else None,
                    "reference_loss": new_result.get("loss") if new_result else None,
                    "current_loss_576": old_secondary.get("loss") if old_secondary else None,
                    "reference_loss_576": new_secondary.get("loss") if new_secondary else None,
                    "absolute_loss_delta_candidate_minus_reference": None,
                    "relative_loss_change_percent": None,
                    "absolute_loss_delta_candidate_minus_reference_576": None,
                    "relative_loss_change_percent_576": None,
                    "comfort_loss_delta": None,
                    "energy_loss_delta": None,
                    "carbon_loss_delta": None,
                    "claim_scope": "Historical Stage A vs new C1 reference; not a single-factor ablation.",
                }
                if old_result is not None and new_result is not None:
                    row.update(
                        {
                            "absolute_loss_delta_candidate_minus_reference": old_result["loss"] - new_result["loss"],
                            "relative_loss_change_percent": _relative_loss(old_result["loss"], new_result["loss"]),
                            "comfort_loss_delta": old_result["comfort_loss"] - new_result["comfort_loss"],
                            "energy_loss_delta": old_result["energy_loss"] - new_result["energy_loss"],
                            "carbon_loss_delta": old_result["carbon_loss"] - new_result["carbon_loss"],
                        }
                    )
                if old_secondary is not None and new_secondary is not None:
                    row.update(
                        {
                            "absolute_loss_delta_candidate_minus_reference_576": (
                                old_secondary["loss"] - new_secondary["loss"]
                            ),
                            "relative_loss_change_percent_576": _relative_loss(
                                old_secondary["loss"], new_secondary["loss"]
                            ),
                        }
                    )
                rows.append(row)

    ranking_rows = []
    scenario_rank_values: dict[str, list[float]] = {name: [] for name in C1_OFFICIAL_BASELINE_METHODS}
    for scenario in extension_plan["stages"]["C1"]["scenarios"]:
        case = scenario["case"]
        available = []
        for method in C1_BASELINE_METHODS:
            run = extension.get(f"C1__{method}__{case.replace('/', '__')}")
            if run is not None:
                available.append((method, float(run["loss"])))
        for method, loss in available:
            peers = sorted(value for name, value in available if name in C1_OFFICIAL_BASELINE_METHODS)
            if method in C1_OFFICIAL_BASELINE_METHODS and peers:
                less = sum(value < loss for value in peers)
                equal = sum(value == loss for value in peers)
                rank = less + (equal + 1) / 2
                scenario_rank_values[method].append(rank)
            else:
                rank = None
            ranking_rows.append(
                {
                    "scenario": case,
                    "method": method,
                    "role": (
                        "official_starter_baseline"
                        if method in C1_OFFICIAL_BASELINE_METHODS
                        else "runnable_reference_not_official_baseline"
                    ),
                    "loss": loss,
                    "rank_among_four_official_baselines": rank,
                    "ranking_note": "Lower loss ranks better; all_off excluded from official-baseline rank.",
                }
            )
    for method, values in scenario_rank_values.items():
        ranking_rows.append(
            {
                "scenario": "ALL_A_SCENARIOS",
                "method": method,
                "role": "official_starter_baseline",
                "loss": None,
                "rank_among_four_official_baselines": statistics.fmean(values) if values else None,
                "ranking_note": f"Mean official-baseline loss rank across {len(values)}/4 scenarios.",
            }
        )
    return rows, ranking_rows


def build_ablation_comparisons(
    extension: dict[str, dict[str, Any]],
    extension_plan: dict[str, Any],
    secondary_metrics: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for scenario in extension_plan["stages"]["C2"]["scenarios"]:
        case = scenario["case"]
        on = extension.get(f"C2__joint_on__{case.replace('/', '__')}")
        off = extension.get(f"C2__joint_off__{case.replace('/', '__')}")
        row: dict[str, Any] = {
            "scenario": case,
            "steps": 864,
            "status": "paired" if on is not None and off is not None else "C2_pair_not_complete",
            "suite_id_joint_on": on.get("suite_id") if on else None,
            "suite_id_joint_off": off.get("suite_id") if off else None,
            "joint_on_attempt": str(on["attempt"]) if on else None,
            "joint_off_attempt": str(off["attempt"]) if off else None,
            "joint_on_loss": on.get("loss") if on else None,
            "joint_off_loss": off.get("loss") if off else None,
            "joint_on_loss_576": secondary_metrics.get(
                f"C2__joint_on__{case.replace('/', '__')}", {}
            ).get("loss"),
            "joint_off_loss_576": secondary_metrics.get(
                f"C2__joint_off__{case.replace('/', '__')}", {}
            ).get("loss"),
            "loss_delta_off_minus_on": None,
            "loss_delta_off_minus_on_576": None,
            "relative_loss_change_off_vs_on_percent": None,
            "relative_loss_change_off_vs_on_576_percent": None,
            "comfort_loss_delta_off_minus_on": None,
            "energy_loss_delta_off_minus_on": None,
            "carbon_loss_delta_off_minus_on": None,
            "joint_on_mapper_totals_json": None,
            "joint_off_mapper_totals_json": None,
            "claim_scope": "Only the JointEconomizerPlant mapper toggle; other final-policy behavior held fixed.",
        }
        if on is not None and off is not None:
            if on["suite_id"] != off["suite_id"]:
                row["status"] = "protocol_incompatible_suite_ids"
            else:
                row.update(
                    {
                        "loss_delta_off_minus_on": off["loss"] - on["loss"],
                        "relative_loss_change_off_vs_on_percent": _relative_loss(off["loss"], on["loss"]),
                        "comfort_loss_delta_off_minus_on": off["comfort_loss"] - on["comfort_loss"],
                        "energy_loss_delta_off_minus_on": off["energy_loss"] - on["energy_loss"],
                        "carbon_loss_delta_off_minus_on": off["carbon_loss"] - on["carbon_loss"],
                        "joint_on_mapper_totals_json": json.dumps(on["joint_mapper_totals"], sort_keys=True),
                        "joint_off_mapper_totals_json": json.dumps(off["joint_mapper_totals"], sort_keys=True),
                    }
                )
        secondary_on = secondary_metrics.get(f"C2__joint_on__{case.replace('/', '__')}")
        secondary_off = secondary_metrics.get(f"C2__joint_off__{case.replace('/', '__')}")
        if secondary_on is not None and secondary_off is not None:
            row["loss_delta_off_minus_on_576"] = secondary_off["loss"] - secondary_on["loss"]
            row["relative_loss_change_off_vs_on_576_percent"] = _relative_loss(
                secondary_off["loss"], secondary_on["loss"]
            )
        for method in C1_BASELINE_METHODS:
            ref = extension.get(f"C1__{method}__{case.replace('/', '__')}")
            row[f"c1_{method}_loss"] = ref["loss"] if ref else None
            row[f"c1_{method}_loss_576"] = secondary_metrics.get(
                f"C1__{method}__{case.replace('/', '__')}", {}
            ).get("loss")
            row[f"c1_{method}_attempt"] = str(ref["attempt"]) if ref else None
        rows.append(row)
    return rows


def build_secondary_window_rows(
    historical: dict[str, dict[str, Any]],
    extension: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    rows = []
    metrics_by_id: dict[str, dict[str, Any]] = {}
    all_runs = [
        ("historical_report_suite", run_id, run)
        for run_id, run in historical.items()
        if int(run["steps"]) == 864
    ] + [
        ("report_extension", run_id, run)
        for run_id, run in extension.items()
        if int(run["steps"]) == 864
    ]
    for suite_type, run_id, run in all_runs:
        rows_raw = _read_rows(run["attempt"] / "reward_components.csv", REWARD_FIELDS)
        if len(rows_raw) != 864:
            raise ValueError(f"Cannot calculate fixed 576-step window for {run_id}: {len(rows_raw)} rows")
        window = rows_raw[288:864]
        if len(window) != 576 or int(window[0]["step"]) != 289 or int(window[-1]["step"]) != 864:
            raise ValueError(f"Secondary window bounds mismatch for {run_id}")
        metrics = {
            "steps": len(window),
            "start_step": 289,
            "end_step": 864,
            "mean_reward": statistics.fmean(_number(row, "agent_reward", run["attempt"] / "reward_components.csv") for row in window),
            "loss": statistics.fmean(_number(row, "loss", run["attempt"] / "reward_components.csv") for row in window),
            "comfort_loss": statistics.fmean(_number(row, "comfort_loss", run["attempt"] / "reward_components.csv") for row in window),
            "energy_loss": statistics.fmean(_number(row, "energy_loss", run["attempt"] / "reward_components.csv") for row in window),
            "carbon_loss": statistics.fmean(_number(row, "carbon_loss", run["attempt"] / "reward_components.csv") for row in window),
        }
        metrics_by_id[run_id] = metrics
        protocol = run.get("protocol", {})
        rows.append(
            {
                "suite_type": suite_type,
                "suite_id": run.get("suite_id"),
                "run_id": run_id,
                "stage": run["stage"],
                "method": run["method"],
                "variant": run.get("variant"),
                "scenario": run.get("case", run.get("scenario")),
                "window_start_step": metrics["start_step"],
                "window_end_step": metrics["end_step"],
                "steps": metrics["steps"],
                "mean_reward": metrics["mean_reward"],
                "loss": metrics["loss"],
                "comfort_loss": metrics["comfort_loss"],
                "energy_loss": metrics["energy_loss"],
                "carbon_loss": metrics["carbon_loss"],
                "method_sha256": run.get("method_sha256"),
                "config_dependencies": json.dumps(
                    protocol.get("config_dependencies", []), sort_keys=True, separators=(",", ":")
                ),
                "attempt_path": str(run["attempt"]),
                "interpretation": "Secondary only; primary result remains the full 864-step episode.",
            }
        )
    return rows, metrics_by_id


def build_runtime_rows(
    historical: dict[str, dict[str, Any]],
    extension: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for run_id, run in historical.items():
        attempt = run["attempt"]
        summary = _read_json(attempt / "summary.json")
        runtime = summary.get("runtime_seconds", {})
        rows.append(
            {
                "suite_type": "historical_report_suite",
                "raw_root": "results/report_suite",
                "suite_id": run.get("suite_id"),
                "run_id": run_id,
                "method": run["method"],
                "variant": None,
                "scenario": run["case"],
                "steps": run["steps"],
                "environment_creation_seconds": runtime.get("environment_creation"),
                "metadata_creation_seconds": runtime.get("metadata_creation"),
                "policy_initialization_seconds": runtime.get("policy_initialization"),
                "policy_inference_seconds": runtime.get("policy_inference_total"),
                "env_step_seconds": runtime.get("env_step_total"),
                "monitor_instrumentation_seconds": runtime.get("policy_monitor_instrumentation"),
                "counterfactual_diagnostic_seconds": runtime.get("joint_counterfactual_diagnostic"),
                "whole_run_seconds": runtime.get("whole_run"),
                "runtime_source": "recorded historical summary",
            }
        )
    for run_id, run in extension.items():
        runtime = run.get("runtime_seconds") or {}
        rows.append(
            {
                "suite_type": "report_extension",
                "raw_root": "results/report_extension",
                "suite_id": run.get("suite_id"),
                "run_id": run_id,
                "method": run["method"],
                "variant": run.get("variant"),
                "scenario": run["scenario"],
                "steps": run["steps"],
                "environment_creation_seconds": runtime.get("environment_creation"),
                "metadata_creation_seconds": runtime.get("metadata_creation"),
                "policy_initialization_seconds": runtime.get("policy_initialization"),
                "policy_inference_seconds": runtime.get("policy_inference_total"),
                "env_step_seconds": runtime.get("env_step_total"),
                "monitor_instrumentation_seconds": runtime.get("policy_monitor_instrumentation"),
                "counterfactual_diagnostic_seconds": runtime.get("joint_counterfactual_diagnostic"),
                "whole_run_seconds": runtime.get("whole_run"),
                "runtime_source": "recorded extension summary; joint diagnostics add measured overhead",
            }
        )
    return rows


def build_all_run_rows(
    old_audit: dict[str, Any],
    old_records: dict[str, dict[str, Any]],
    extension_audit: dict[str, Any],
    extension_records: dict[str, dict[str, Any]],
    secondary_metrics: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for record in old_audit["runs"]:
        completed = old_records.get(record["run_id"])
        rows.append(
            {
                "suite_type": "historical_report_suite",
                "raw_root": "results/report_suite",
                "suite_id": completed.get("suite_id") if completed else None,
                "run_id": record["run_id"],
                "stage": record["stage"],
                "method": record["method"],
                "variant": None,
                "scenario": record["scenario"],
                "status": record["status"],
                "steps": record.get("actual_steps"),
                "requested_steps": record["requested_steps"],
                "seed": completed.get("random_seed") if completed else None,
                "loss": completed.get("loss") if completed else None,
                "comfort_loss": completed.get("comfort_loss") if completed else None,
                "energy_loss": completed.get("energy_loss") if completed else None,
                "carbon_loss": completed.get("carbon_loss") if completed else None,
                "loss_576": secondary_metrics.get(record["run_id"], {}).get("loss"),
                "comfort_loss_576": secondary_metrics.get(record["run_id"], {}).get("comfort_loss"),
                "energy_loss_576": secondary_metrics.get(record["run_id"], {}).get("energy_loss"),
                "carbon_loss_576": secondary_metrics.get(record["run_id"], {}).get("carbon_loss"),
                "method_sha256": record.get("policy_sha256"),
                "attempt_path": record.get("attempt_path"),
                "claim_level": "Historical evidence; separate from newly generated extension results.",
            }
        )
    for record in extension_audit["runs"]:
        completed = extension_records.get(record["run_id"])
        rows.append(
            {
                "suite_type": "report_extension",
                "raw_root": "results/report_extension",
                "suite_id": record.get("suite_id"),
                "run_id": record["run_id"],
                "stage": record["stage"],
                "method": record["method"],
                "variant": record.get("variant"),
                "scenario": record["scenario"],
                "status": record["status"],
                "steps": record.get("steps"),
                "requested_steps": record["requested_steps"],
                "seed": (
                    record["protocol"].get("random_seed")
                    if record.get("protocol") else None
                ),
                "loss": record.get("loss"),
                "comfort_loss": record.get("comfort_loss"),
                "energy_loss": record.get("energy_loss"),
                "carbon_loss": record.get("carbon_loss"),
                "loss_576": secondary_metrics.get(record["run_id"], {}).get("loss"),
                "comfort_loss_576": secondary_metrics.get(record["run_id"], {}).get("comfort_loss"),
                "energy_loss_576": secondary_metrics.get(record["run_id"], {}).get("energy_loss"),
                "carbon_loss_576": secondary_metrics.get(record["run_id"], {}).get("carbon_loss"),
                "method_sha256": record.get("method_sha256"),
                "attempt_path": record.get("attempt_path"),
                "claim_level": (
                    "Paired C2 single-layer ablation"
                    if record["stage"] == "C2"
                    else "New C1 starter reference"
                ),
            }
        )
    return rows


def _write_loss_figures(
    output: Path,
    historical: dict[str, dict[str, Any]],
    extension: dict[str, dict[str, Any]],
    extension_plan: dict[str, Any],
    ranking_rows: list[dict[str, Any]],
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    old_methods = list(load_plan()["stages"]["A"]["methods"])
    scenarios = [item["case"] for item in extension_plan["stages"]["C1"]["scenarios"]]
    method_order = old_methods + list(C1_BASELINE_METHODS)
    loss_lookup = {}
    component_lookup = {}
    for scenario in scenarios:
        for method in old_methods:
            run = next(
                (
                    item for item in historical.values()
                    if item["stage"] == "A" and item["method"] == method and item["case"] == scenario
                ),
                None,
            )
            if run:
                loss_lookup[(scenario, method)] = float(run["loss"])
                component_lookup[(scenario, method)] = tuple(
                    float(run[key]) for key in ("comfort_loss", "energy_loss", "carbon_loss")
                )
        for method in C1_BASELINE_METHODS:
            run = extension.get(f"C1__{method}__{scenario.replace('/', '__')}")
            if run:
                loss_lookup[(scenario, method)] = float(run["loss"])
                component_lookup[(scenario, method)] = tuple(
                    float(run[key]) for key in ("comfort_loss", "energy_loss", "carbon_loss")
                )

    fig, axes = plt.subplots(2, 2, figsize=(18, 11), constrained_layout=True)
    colors = ["#4472C4" if method in old_methods else "#ED7D31" for method in method_order]
    for ax, scenario in zip(axes.flat, scenarios):
        labels = [method for method in method_order if (scenario, method) in loss_lookup]
        vals = [loss_lookup[(scenario, method)] for method in labels]
        bars = ax.bar(range(len(labels)), vals, color=[colors[method_order.index(x)] for x in labels])
        for bar, method in zip(bars, labels):
            if method == "all_off":
                bar.set_hatch("//")
        ax.set_title(scenario)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=8)
        ax.set_ylabel("Loss = -mean reward (lower is better)")
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Historical Stage A methods (blue) and new C1 references (orange)")
    fig.savefig(figures / "loss_by_scenario.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(18, 11), constrained_layout=True)
    component_names = ("comfort", "energy", "carbon")
    for ax, scenario in zip(axes.flat, scenarios):
        labels = [method for method in method_order if (scenario, method) in component_lookup]
        x = np.arange(len(labels))
        width = 0.24
        for index, component in enumerate(component_names):
            values = [component_lookup[(scenario, method)][index] for method in labels]
            ax.bar(x + (index - 1) * width, values, width, label=component.title())
        ax.set_title(scenario)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=8)
        ax.set_ylabel("Mean loss component")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Mean reward-loss components; all values are loss contributions")
    fig.savefig(figures / "loss_components.png", dpi=150)
    plt.close(fig)

    ranking = [
        row for row in ranking_rows
        if row["scenario"] == "ALL_A_SCENARIOS" and row["rank_among_four_official_baselines"] is not None
    ]
    best_rank = min(
        ranking,
        key=lambda row: float(row["rank_among_four_official_baselines"]),
    ) if ranking else None
    strongest = (
        best_rank["method"]
        if best_rank and "4/4 scenarios." in best_rank["ranking_note"]
        else None
    )
    methods = ["thermal_interval_tuned", "hourly_heatlearn", "joint_economizer"]
    if strongest and strongest not in methods:
        methods.append(strongest)
    selected_scenarios = scenarios[:2]
    fig, axes = plt.subplots(len(selected_scenarios), 1, figsize=(15, 9), squeeze=False, constrained_layout=True)
    for ax, scenario in zip(axes[:, 0], selected_scenarios):
        for method in methods:
            run_id = (
                f"C1__{method}__{scenario.replace('/', '__')}"
                if method in C1_BASELINE_METHODS
                else f"A__{method}__{scenario.replace('/', '__')}"
            )
            run = extension.get(run_id) if method in C1_BASELINE_METHODS else next(
                (item for item in historical.values()
                 if item["stage"] == "A" and item["method"] == method and item["case"] == scenario),
                None,
            )
            if not run:
                continue
            attempt = run["attempt"]
            diag_path = attempt / "diagnostics.csv"
            diag = _read_rows(diag_path, DIAGNOSTIC_FIELDS)
            times = np.arange(len(diag)) * 5 / 60
            means = []
            lows = []
            highs = []
            for row in diag:
                temps = [float(value) for value in json.loads(row["zone_temperature_sensor_k_json"])]
                low = [float(value) for value in json.loads(row["comfort_low_sensor_k_json"]) if value is not None]
                high = [float(value) for value in json.loads(row["comfort_high_sensor_k_json"]) if value is not None]
                means.append(statistics.fmean(temps))
                lows.append(statistics.fmean(low) if low else math.nan)
                highs.append(statistics.fmean(high) if high else math.nan)
            ax.plot(times, means, label=f"{method} sensor mean", linewidth=1)
            if method == "joint_economizer":
                ax.plot(times, lows, color="gray", alpha=0.5, linestyle="--", label="mean observed comfort band")
                ax.plot(times, highs, color="gray", alpha=0.5, linestyle="--")
        ax.set_title(f"Fixed trace selection: {scenario}")
        ax.set_xlabel("Hours from configured episode start")
        ax.set_ylabel("Zone temperature sensor (K)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(
        "Pre-action sensor traces; first two predeclared C1 scenarios. "
        "Reference controller selected by mean rank over all four scenarios."
    )
    fig.savefig(figures / "temperature_traces.png", dpi=150)
    plt.close(fig)
    return [
        str(figures / "loss_by_scenario.png"),
        str(figures / "loss_components.png"),
        str(figures / "temperature_traces.png"),
    ]


def _write_action_and_joint_figures(
    output: Path,
    historical: dict[str, dict[str, Any]],
    extension: dict[str, dict[str, Any]],
    extension_plan: dict[str, Any],
    ranking_rows: list[dict[str, Any]],
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    scenarios = [item["case"] for item in extension_plan["stages"]["C1"]["scenarios"]][:2]
    official_ranks = [
        row for row in ranking_rows
        if row["scenario"] == "ALL_A_SCENARIOS"
        and row["method"] in C1_OFFICIAL_BASELINE_METHODS
        and row["rank_among_four_official_baselines"] is not None
        and "4/4 scenarios." in row["ranking_note"]
    ]
    strongest = (
        min(official_ranks, key=lambda row: float(row["rank_among_four_official_baselines"]))["method"]
        if official_ranks else None
    )
    trace_methods = ["thermal_interval_tuned", "hourly_heatlearn", "joint_economizer"]
    if strongest and strongest not in trace_methods:
        trace_methods.append(strongest)
    fig, axes = plt.subplots(len(scenarios), 1, figsize=(15, 8), squeeze=False, constrained_layout=True)
    for ax, scenario in zip(axes[:, 0], scenarios):
        for method in trace_methods:
            if method in C1_BASELINE_METHODS:
                run = extension.get(f"C1__{method}__{scenario.replace('/', '__')}")
            else:
                run = next(
                    (
                        item for item in historical.values()
                        if item["stage"] == "A" and item["method"] == method and item["case"] == scenario
                    ),
                    None,
                )
            if run is None:
                continue
            diagnostics = _read_rows(run["attempt"] / "diagnostics.csv", DIAGNOSTIC_FIELDS)
            per_step = []
            for row in diagnostics:
                actions = json.loads(row["discrete_action_json"])
                ahu_commands = [
                    int(value)
                    for name, value in actions.items()
                    if "ahu_" in name and "run_command" in name
                ]
                per_step.append(statistics.fmean(ahu_commands) if ahu_commands else math.nan)
            ax.plot(np.arange(len(per_step)) * 5 / 60, per_step, linewidth=1, label=method)
        ax.set_title(scenario)
        ax.set_xlabel("Hours from configured episode start")
        ax.set_ylabel("Fraction of AHU run commands on")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(
        "Pre-action discrete AHU command traces; first two predeclared scenarios. "
        "These commands do not reveal internal latch state."
    )
    fig.savefig(figures / "action_traces.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(scenarios), figsize=(15, 5), squeeze=False, constrained_layout=True)
    for ax, scenario in zip(axes[0], scenarios):
        labels = []
        candidates = []
        selected = []
        fallback = []
        changed = []
        for variant in ("joint_on", "joint_off"):
            run = extension.get(f"C2__{variant}__{scenario.replace('/', '__')}")
            if run is None:
                continue
            totals = run.get("joint_mapper_totals") or {}
            labels.append(variant)
            candidates.append(float(totals.get("joint_optimizer_ahu_candidates", 0)))
            selected.append(float(totals.get("joint_selected_ahu_count", 0)))
            fallback.append(float(totals.get("joint_fallback_ahu_count", 0)))
            changed.append(
                float(totals.get("joint_map_action_changed_continuous_dimensions", 0))
                + float(totals.get("joint_map_action_changed_discrete_dimensions", 0))
            )
        x = np.arange(len(labels))
        width = 0.2
        for offset, values, label in (
            (-1.5, candidates, "optimizer-eligible AHU candidates"),
            (-0.5, selected, "selected joint changes"),
            (0.5, fallback, "eligible but not selected"),
            (1.5, changed, "encoded action dimensions changed"),
        ):
            ax.bar(x + offset * width, values, width, label=label)
        ax.set_title(scenario)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Cumulative count over 864 steps")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=7)
    fig.suptitle(
        "Passive C2 mapper diagnostics. A zero count is a valid result; "
        "instrumentation overhead is reported separately."
    )
    fig.savefig(figures / "joint_mapper_diagnostics.png", dpi=150)
    plt.close(fig)
    return [
        str(figures / "action_traces.png"),
        str(figures / "joint_mapper_diagnostics.png"),
    ]


def _write_report(
    output: Path,
    historical_audit: dict[str, Any],
    historical: dict[str, dict[str, Any]],
    extension_audit: dict[str, Any],
    extension: dict[str, dict[str, Any]],
    rankings: list[dict[str, Any]],
    ablations: list[dict[str, Any]],
) -> None:
    official = [
        row for row in rankings
        if row["scenario"] == "ALL_A_SCENARIOS"
        and row["method"] in C1_OFFICIAL_BASELINE_METHODS
        and row["rank_among_four_official_baselines"] is not None
        and "4/4 scenarios." in row["ranking_note"]
    ]
    strongest_method = (
        min(official, key=lambda row: float(row["rank_among_four_official_baselines"]))["method"]
        if official else None
    )
    final_comparisons = []
    if strongest_method and historical_audit["compatibility"]["stage_a_can_pair_with_c1"]:
        for scenario in ("building_train_1/fairbanks_1", "building_train_1/phoenix_5",
                         "building_train_2/denver_8", "building_train_2/singapore_1"):
            old = next(
                (
                    run for run in historical.values()
                    if run["stage"] == "A" and run["method"] == "joint_economizer" and run["case"] == scenario
                ),
                None,
            )
            ref = extension.get(f"C1__{strongest_method}__{scenario.replace('/', '__')}")
            if old and ref:
                final_comparisons.append(
                    {
                        "scenario": scenario,
                        "relative": _relative_loss(float(old["loss"]), float(ref["loss"])),
                        "loss_delta": float(old["loss"]) - float(ref["loss"]),
                        "comfort_delta": float(old["comfort_loss"]) - float(ref["comfort_loss"]),
                        "energy_delta": float(old["energy_loss"]) - float(ref["energy_loss"]),
                        "carbon_delta": float(old["carbon_loss"]) - float(ref["carbon_loss"]),
                    }
                )

    runtime_comparison = None
    c2_runtime_deltas = []
    if strongest_method and len(final_comparisons) == 4:
        final_times = []
        reference_times = []
        for comparison in final_comparisons:
            scenario = comparison["scenario"]
            old = next(
                run for run in historical.values()
                if run["stage"] == "A" and run["method"] == "joint_economizer" and run["case"] == scenario
            )
            ref = extension[f"C1__{strongest_method}__{scenario.replace('/', '__')}"]
            old_summary = _read_json(old["attempt"] / "summary.json")
            final_times.append(float(old_summary["runtime_seconds"]["whole_run"]))
            reference_times.append(float(ref["runtime_seconds"]["whole_run"]))
        final_mean = statistics.fmean(final_times)
        reference_mean = statistics.fmean(reference_times)
        runtime_comparison = {
            "final_mean": final_mean,
            "reference_mean": reference_mean,
            "delta": final_mean - reference_mean,
            "relative": 100.0 * (final_mean / reference_mean - 1.0) if reference_mean else None,
        }
    for row in ablations:
        if row["status"] != "paired":
            continue
        scenario = row["scenario"]
        on = extension.get(f"C2__joint_on__{scenario.replace('/', '__')}")
        off = extension.get(f"C2__joint_off__{scenario.replace('/', '__')}")
        if on and off:
            c2_runtime_deltas.append(
                float(on["runtime_seconds"]["whole_run"])
                - float(off["runtime_seconds"]["whole_run"])
            )

    complete_ablations = [row for row in ablations if row["status"] == "paired"]
    activation = {
        "eligible": 0,
        "selected": 0,
        "fallback": 0,
        "candidate_evaluations": 0,
        "action_changes": 0,
    }
    for row in complete_ablations:
        totals = json.loads(row["joint_on_mapper_totals_json"] or "{}")
        activation["eligible"] += int(totals.get("joint_optimizer_ahu_candidates", 0))
        activation["selected"] += int(totals.get("joint_selected_ahu_count", 0))
        activation["fallback"] += int(totals.get("joint_fallback_ahu_count", 0))
        activation["candidate_evaluations"] += int(totals.get("joint_candidate_evaluations", 0))
        activation["action_changes"] += int(
            totals.get("joint_map_action_changed_continuous_dimensions", 0)
        ) + int(totals.get("joint_map_action_changed_discrete_dimensions", 0))

    lines = [
        "# Report extension: evidence audit and fixed C1/C2 runs",
        "",
        "## Scope and evidence status",
        "",
        f"- Historical suite: {historical_audit['observed']['complete_compatible_runs']}/44 compatible runs "
        f"({historical_audit['observed']['complete_compatible_steps']:,} steps).",
        f"- New extension: {extension_audit['observed']['complete_runs']}/24 complete runs "
        f"({extension_audit['observed']['complete_steps']:,} steps).",
        f"- C1: {extension_audit['observed']['C1_complete_runs']}/20 runs; "
        f"{extension_audit['observed']['C1_complete_steps']:,}/17,280 steps.",
        f"- C2: {extension_audit['observed']['C2_complete_runs']}/4 runs; "
        f"{extension_audit['observed']['C2_complete_steps']:,}/3,456 steps.",
        "- Optional C3 was not run.",
        "- These short local rollouts are not Kaggle scores or evidence for the full 30-day competition.",
        "- Raw historical results remain separate from new extension attempts; incomplete/error attempts are excluded from means.",
        "",
        "## Reference-controller comparison",
        "",
    ]
    if strongest_method and final_comparisons:
        wins = sum(item["loss_delta"] < 0 for item in final_comparisons)
        relative_values = [item["relative"] for item in final_comparisons if item["relative"] is not None]
        worst = max(final_comparisons, key=lambda item: item["relative"] if item["relative"] is not None else -math.inf)
        lines.extend(
            [
                f"- Strongest official C1 starter baseline by mean four-scenario loss rank: `{strongest_method}`.",
                f"- Historical final method `joint_economizer` had lower loss than that reference in "
                f"{wins}/{len(final_comparisons)} matched Stage A scenarios.",
                f"- Mean per-scenario relative loss change: "
                f"{statistics.fmean(relative_values):.3f}% across {len(relative_values)} matched scenarios "
                "(negative favors the final method).",
                f"- Worst matched scenario: `{worst['scenario']}` "
                f"(relative change {worst['relative'] if worst['relative'] is not None else 'N/A'}%).",
                "- The comparison pairs historical Stage A runs with new C1 runs only after the recorded "
                "config, assets, seed, timestamps, policy, environment and evaluator-semantics audit.",
                "- `all_off` is reported as a runnable reference, not as one of the four official starter baselines.",
            ]
        )
    else:
        lines.append(
            "- This comparison is pending complete compatible C1 results, a complete four-scenario ranking, "
            "and/or confirmation of cross-suite compatibility."
        )
    lines.extend(["", "## Joint-economizer ablation", ""])
    if complete_ablations:
        for row in complete_ablations:
            on = row["joint_on_loss"]
            off = row["joint_off_loss"]
            delta = row["loss_delta_off_minus_on"]
            lines.append(
                f"- `{row['scenario']}`: joint_on loss {on:.8g}; joint_off loss {off:.8g}; "
                f"off − on = {delta:.8g} "
                f"({row['relative_loss_change_off_vs_on_percent'] if row['relative_loss_change_off_vs_on_percent'] is not None else 'N/A'}%)."
            )
        lines.append(
            "- This paired toggle isolates only the `JointEconomizerPlant` mapper. "
            "The `FlowMixPlant` parent and other final-policy logic remain active."
        )
        lines.append(
            "- Activation/candidate/action-change counts are diagnostics of the two C2 scenarios only; "
            "zero activation does not prove general usefulness. Across the completed C2 cases, the joint mapper "
            f"considered {activation['eligible']} eligible AHU cases and {activation['candidate_evaluations']} "
            f"candidate evaluations, selected {activation['selected']} joint changes, and changed "
            f"{activation['action_changes']} encoded action dimensions; {activation['fallback']} eligible cases "
            "fell back to the FlowMix plan."
        )
    else:
        lines.append("- C2 paired results are pending; no mechanism conclusion is made.")
    lines.extend(
        [
            "",
            "## Reward components, actions, and interpretation",
            "",
            "- Loss is `-mean(agent_reward)`; lower is better. Component loss is comfort + energy + carbon "
            "under the reward's actual weights.",
            "- Historical transition results are post-hoc descriptions, not reconstructed research chronology "
            "or one-factor ablations.",
            "- Temperatures are pre-action zone sensors compared with observed comfort-setpoint bands; they are "
            "not hidden true temperatures and do not infer occupancy-conditioned comfort.",
            "- Stored HVAC commands are normalized controller actions, not measured pressure or airflow.",
            "- AHU command transitions do not establish internal hysteresis/latch behavior.",
            "",
            "## Runtime",
            "",
            "- Runtime values are measured per run and separated into environment creation, metadata, "
            "policy initialization/inference, `env.step`, diagnostics, and whole-run wall time.",
            "- Joint-on timing includes passive instrumentation and parent-mapper counterfactual diagnostics; "
            "the separate columns identify this overhead.",
            "- A fixed seed and one short rollout per cell do not support confidence intervals, significance "
            "claims, or a general speed claim.",
            "",
            "## Tables and figures",
            "",
            "- [all_runs.csv](./tables/all_runs.csv)",
            "- [baseline_comparisons.csv](./tables/baseline_comparisons.csv)",
            "- [baseline_ranking.csv](./tables/baseline_ranking.csv)",
            "- [ablation_comparisons.csv](./tables/ablation_comparisons.csv)",
            "- [runtime.csv](./tables/runtime.csv)",
            "- [transition_evidence.csv](./transition_evidence.csv)",
            "- [transition_comparisons.csv](./transition_comparisons.csv)",
            "- [historical_diagnostics.csv](./historical_diagnostics.csv)",
            "- [loss_by_scenario.png](./figures/loss_by_scenario.png)",
            "- [loss_components.png](./figures/loss_components.png)",
            "- [temperature_traces.png](./figures/temperature_traces.png)",
            "- [action_traces.png](./figures/action_traces.png)",
            "- [joint_mapper_diagnostics.png](./figures/joint_mapper_diagnostics.png)",
            "",
            "Trace selection is fixed in code: the first two C1 scenarios, all requested historical methods, "
            "the paired final variants, and the strongest official baseline by mean rank across all four A scenarios. "
            "No trace is selected based on its visual appearance.",
            "",
        ]
    )
    if runtime_comparison is not None:
        relative = (
            f"{runtime_comparison['relative']:.2f}%"
            if runtime_comparison["relative"] is not None
            else "N/A"
        )
        lines.insert(
            lines.index("## Runtime") + 2,
            f"- Descriptive four-scenario whole-run means: historical `joint_economizer` "
            f"{runtime_comparison['final_mean']:.2f}s vs `{strongest_method}` C1 "
            f"{runtime_comparison['reference_mean']:.2f}s "
            f"(difference {runtime_comparison['delta']:+.2f}s; {relative}). "
            "This is not a statistical speed claim.",
        )
    if c2_runtime_deltas:
        lines.insert(
            lines.index("## Runtime") + 3,
            f"- C2 joint_on minus joint_off whole-run differences by scenario: "
            f"{', '.join(f'{value:+.2f}s' for value in c2_runtime_deltas)}. "
            "The joint_on path includes measured counterfactual diagnostic overhead.",
        )
    lines.insert(
        lines.index("## Tables and figures") - 1,
        "- Secondary analysis uses steps 289-864 (576 steps) for every complete 864-step A/C1/C2 run; "
        "the primary comparison always retains the full 864 steps.",
    )
    lines.insert(
        lines.index("## Tables and figures") + 1,
        "- [secondary_window_576.csv](./tables/secondary_window_576.csv)",
    )
    lines.extend(
        [
            "",
            "## Raw provenance",
            "",
            "- [Historical raw attempts](../report_suite/runs/)",
            "- [Extension raw attempts](./runs/)",
            "- [Frozen extension plan](./plan_frozen.json)",
            "- [Recorded extension environment](./environment.json)",
            "- [Joint ablation no-step preflight](./joint_ablation_preflight_387af35e73ed.json)",
            "",
        ]
    )
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing", type=Path, default=ROOT / "results" / "report_suite")
    parser.add_argument("--extension", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "report_extension")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()

    existing = args.existing.resolve()
    output = args.output.resolve()
    extension_root = args.extension.resolve() if args.extension is not None else output
    if not existing.is_dir():
        raise FileNotFoundError(f"Historical suite directory missing: {existing}")
    if args.extension is not None and not extension_root.is_dir():
        raise FileNotFoundError(f"Extension run directory missing: {extension_root}")
    if output == existing or output in existing.parents or existing in output.parents:
        raise ValueError("Analysis output must remain separate from immutable historical results")

    extension_plan = _read_json(EXTENSION_PLAN_PATH)
    output.mkdir(parents=True, exist_ok=True)
    frozen_copy = output / "plan_frozen.json"
    if frozen_copy.exists():
        if sha256_file(frozen_copy) != sha256_file(EXTENSION_PLAN_PATH):
            raise RuntimeError("Frozen extension plan differs from source; refusing to overwrite it")
    else:
        frozen_copy.write_bytes(EXTENSION_PLAN_PATH.read_bytes())

    historical_audit, historical_records, historical_diagnostics = audit_existing_suite(existing)
    extension_audit, extension_records = audit_extension_runs(extension_root, extension_plan)
    audit = {
        **historical_audit,
        "extension_plan_sha256": sha256_file(EXTENSION_PLAN_PATH),
        "extension_plan_frozen_sha256": sha256_file(frozen_copy),
        "extension_audit": extension_audit,
        "extension_runs_complete": extension_audit["observed"]["complete_runs"],
        "extension_steps_complete": extension_audit["observed"]["complete_steps"],
    }
    _atomic_json(output / "audit.json", audit)

    evidence_rows = build_transition_evidence(historical_records)
    evidence_fields = (
        "from_method",
        "to_method",
        "exact_changes",
        "observed_problem",
        "hypothesis",
        "required_metric",
        "available_evidence",
        "missing_evidence",
        "claim_level",
        "next_action",
        "evidence_window",
    )
    _write_csv(output / "transition_evidence.csv", evidence_rows, evidence_fields)

    old_plan = load_plan()
    transition_rows = build_transition_comparisons(historical_records, old_plan)
    transition_fields = (
        "from_method",
        "to_method",
        "scenario",
        "status",
        "from_loss",
        "to_loss",
        "delta_loss",
        "relative_loss_change_percent",
        "from_comfort_loss",
        "to_comfort_loss",
        "delta_comfort_loss",
        "from_energy_loss",
        "to_energy_loss",
        "delta_energy_loss",
        "from_carbon_loss",
        "to_carbon_loss",
        "delta_carbon_loss",
        "claim_level",
    )
    _write_csv(output / "transition_comparisons.csv", transition_rows, transition_fields)
    diagnostic_fields = (
        "run_id",
        "stage",
        "method",
        "scenario",
        "suite_id",
        "diagnostic_steps",
        "ahu_switches_total",
        "ahu_switches_by_device_json",
        "ahu_on_fraction_mean",
        "sensor_zone_step_fraction_below_band",
        "sensor_mean_cold_deficit_k",
        "sensor_mean_hot_excursion_k",
        "startup_window",
        "startup_steps",
        "startup_sensor_zone_step_fraction_below_band",
        "startup_sensor_mean_cold_deficit_k",
        "startup_sensor_mean_hot_excursion_k",
        "normalized_action_means_json",
        "interpretation_note",
    )
    _write_csv(output / "historical_diagnostics.csv", historical_diagnostics, diagnostic_fields)

    tables = output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    secondary_rows, secondary_metrics = build_secondary_window_rows(
        historical_records, extension_records
    )
    baseline_rows, ranking_rows = build_baseline_comparisons(
        historical_records,
        extension_records,
        old_plan,
        extension_plan,
        historical_audit["compatibility"]["stage_a_can_pair_with_c1"],
        secondary_metrics,
    )
    ablation_rows = build_ablation_comparisons(
        extension_records, extension_plan, secondary_metrics
    )
    runtime_rows = build_runtime_rows(historical_records, extension_records)
    all_run_rows = build_all_run_rows(
        historical_audit,
        historical_records,
        extension_audit,
        extension_records,
        secondary_metrics,
    )
    _write_csv(
        tables / "secondary_window_576.csv",
        secondary_rows,
        (
            "suite_type", "suite_id", "run_id", "stage", "method", "variant", "scenario",
            "window_start_step", "window_end_step", "steps", "mean_reward", "loss",
            "comfort_loss", "energy_loss", "carbon_loss", "method_sha256",
            "config_dependencies", "attempt_path", "interpretation",
        ),
    )
    _write_csv(
        tables / "baseline_comparisons.csv",
        baseline_rows,
        (
            "scenario", "current_method", "reference_method", "reference_role", "status",
            "steps", "seed", "suite_id_historical", "suite_id_extension",
            "historical_attempt", "reference_attempt", "current_loss", "reference_loss",
            "current_loss_576", "reference_loss_576",
            "absolute_loss_delta_candidate_minus_reference", "relative_loss_change_percent",
            "absolute_loss_delta_candidate_minus_reference_576", "relative_loss_change_percent_576",
            "comfort_loss_delta", "energy_loss_delta", "carbon_loss_delta", "claim_scope",
        ),
    )
    _write_csv(
        tables / "baseline_ranking.csv",
        ranking_rows,
        (
            "scenario", "method", "role", "loss",
            "rank_among_four_official_baselines", "ranking_note",
        ),
    )
    _write_csv(
        tables / "ablation_comparisons.csv",
        ablation_rows,
        (
            "scenario", "steps", "status", "suite_id_joint_on", "suite_id_joint_off",
            "joint_on_attempt", "joint_off_attempt", "joint_on_loss", "joint_off_loss",
            "joint_on_loss_576", "joint_off_loss_576", "loss_delta_off_minus_on",
            "loss_delta_off_minus_on_576", "relative_loss_change_off_vs_on_percent",
            "relative_loss_change_off_vs_on_576_percent", "comfort_loss_delta_off_minus_on",
            "energy_loss_delta_off_minus_on", "carbon_loss_delta_off_minus_on",
            "joint_on_mapper_totals_json", "joint_off_mapper_totals_json",
            "c1_bang_bang_loss", "c1_fixed_setpoint_loss", "c1_pid_loss",
            "c1_pid_water_loss", "c1_all_off_loss",
            "c1_bang_bang_loss_576", "c1_fixed_setpoint_loss_576", "c1_pid_loss_576",
            "c1_pid_water_loss_576", "c1_all_off_loss_576",
            "c1_bang_bang_attempt", "c1_fixed_setpoint_attempt", "c1_pid_attempt",
            "c1_pid_water_attempt", "c1_all_off_attempt", "claim_scope",
        ),
    )
    _write_csv(
        tables / "runtime.csv",
        runtime_rows,
        (
            "suite_type", "raw_root", "suite_id", "run_id", "method", "variant", "scenario", "steps",
            "environment_creation_seconds", "metadata_creation_seconds",
            "policy_initialization_seconds", "policy_inference_seconds", "env_step_seconds",
            "monitor_instrumentation_seconds", "counterfactual_diagnostic_seconds",
            "whole_run_seconds", "runtime_source",
        ),
    )
    _write_csv(
        tables / "all_runs.csv",
        all_run_rows,
        (
            "suite_type", "raw_root", "suite_id", "run_id", "stage", "method", "variant", "scenario",
            "status", "steps", "requested_steps", "seed", "loss", "comfort_loss",
            "energy_loss", "carbon_loss", "loss_576", "comfort_loss_576",
            "energy_loss_576", "carbon_loss_576", "method_sha256", "attempt_path", "claim_level",
        ),
    )
    figure_paths = _write_loss_figures(
        output, historical_records, extension_records, extension_plan, ranking_rows
    )
    figure_paths.extend(
        _write_action_and_joint_figures(
            output, historical_records, extension_records, extension_plan, ranking_rows
        )
    )
    _write_report(
        output,
        historical_audit,
        historical_records,
        extension_audit,
        extension_records,
        ranking_rows,
        ablation_rows,
    )
    print(json.dumps({
        "audit_status": "passed" if not historical_audit["errors"] else "failed",
        "compatible_historical_runs": historical_audit["observed"]["complete_compatible_runs"],
        "compatible_historical_steps": historical_audit["observed"]["complete_compatible_steps"],
        "compatible_stage_a_runs": historical_audit["observed"]["valid_stage_a_runs"],
        "compatible_stage_a_steps": historical_audit["observed"]["valid_stage_a_steps"],
        "extension_complete_runs": extension_audit["observed"]["complete_runs"],
        "extension_complete_steps": extension_audit["observed"]["complete_steps"],
        "historical_errors": len(historical_audit["errors"]),
        "extension_invalid_attempts": len(extension_audit["errors"]),
        "audit_only": bool(args.audit_only),
        "outputs": [
            str(output / "audit.json"),
            str(output / "transition_evidence.csv"),
            str(output / "transition_comparisons.csv"),
            str(output / "historical_diagnostics.csv"),
            str(tables / "all_runs.csv"),
            str(tables / "baseline_comparisons.csv"),
            str(tables / "baseline_ranking.csv"),
            str(tables / "ablation_comparisons.csv"),
            str(tables / "runtime.csv"),
            str(tables / "secondary_window_576.csv"),
            *figure_paths,
            str(output / "report.md"),
        ],
        "extension_plan_stages_enabled": [
            name for name, stage in extension_plan["stages"].items() if stage.get("enabled")
        ],
    }, indent=2))
    return 0 if not historical_audit["errors"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

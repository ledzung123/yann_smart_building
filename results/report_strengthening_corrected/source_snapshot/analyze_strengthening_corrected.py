"""Audit and summarize corrected T2 strengthening attempts."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


def read_attempt(attempt: Path) -> dict[str, Any] | None:
    required = (
        "protocol.json", "summary.json", "progress.json",
        "reward_components.csv", "diagnostics.csv", "action_trace.csv",
        "mechanism_diagnostics.csv",
    )
    if not all((attempt / name).is_file() for name in required):
        return None
    protocol = json.loads((attempt / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((attempt / "summary.json").read_text(encoding="utf-8"))
    if summary.get("status") != "complete":
        return None
    steps = int(summary["steps"])
    with (attempt / "reward_components.csv").open(newline="", encoding="utf-8") as stream:
        rewards = list(csv.DictReader(stream))
    with (attempt / "action_trace.csv").open(newline="", encoding="utf-8") as stream:
        actions = list(csv.DictReader(stream))
    with (attempt / "mechanism_diagnostics.csv").open(newline="", encoding="utf-8") as stream:
        mechanisms = list(csv.DictReader(stream))
    if len(rewards) != steps or len(actions) != steps:
        return None
    finite = True
    previous_timestamp = None
    for row in rewards:
        values = [
            float(row[name]) for name in (
                "agent_reward", "comfort_loss", "energy_loss", "carbon_loss", "loss"
            )
        ]
        if not all(math.isfinite(value) for value in values):
            finite = False
        if abs(sum(values[1:4]) - values[4]) > 1e-6:
            return None
        if abs(values[0] + values[4]) > 1e-6:
            return None
        timestamp = row["timestamp"]
        if previous_timestamp is not None and timestamp < previous_timestamp:
            return None
        previous_timestamp = timestamp
    if not finite:
        return None

    eligible_zone_steps = sum(
        1 for row in mechanisms if row["eligibility"].lower() == "true"
    )
    changed_target_zone_steps = sum(
        1 for row in mechanisms if int(row["changed_zone_steps"]) > 0
    )
    action_changes = None
    return {
        "run_id": protocol["run_id"],
        "revision": protocol["revision"],
        "stage": protocol["stage"],
        "method": protocol["method"],
        "variant": protocol["variant"],
        "scenario": protocol["scenario"],
        "steps": steps,
        "loss": float(summary["loss"]),
        "comfort_loss": float(summary["comfort_loss"]),
        "energy_loss": float(summary["energy_loss"]),
        "carbon_loss": float(summary["carbon_loss"]),
        "effective_occupancy_seed": summary["effective_occupancy_seed"],
        "effective_convection_seed": summary["effective_convection_seed"],
        "whole_run_seconds": float(summary["runtime_seconds"]["whole_run"]),
        "eligible_zone_steps": eligible_zone_steps,
        "changed_target_zone_steps": changed_target_zone_steps,
        "changed_action_steps": action_changes,
        "action_comparison_kind": "paired_trajectory",
        "attempt": str(attempt),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("D:/smart-building/starter-kit/results/report_strengthening_corrected"))
    args = parser.parse_args()
    root = args.root.resolve()
    runs = root / "runs"
    audited = []
    errors = []
    for run_dir in sorted(runs.iterdir()) if runs.is_dir() else []:
        latest = None
        for attempt in sorted(run_dir.glob("attempt-*"), reverse=True):
            summary_path = attempt / "summary.json"
            if summary_path.is_file():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                if summary.get("status") == "error":
                    errors.append(str(summary_path))
                    continue
            record = read_attempt(attempt)
            if record is not None:
                latest = record
                break
        if latest is not None:
            audited.append(latest)

    tables = root / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(audited).to_csv(tables / "all_runs.csv", index=False)

    pairs = []
    by_key = {(row["scenario"], row["variant"]): row for row in audited}
    for scenario in sorted({row["scenario"] for row in audited}):
        default_row = by_key.get((scenario, "default"))
        if default_row is None:
            continue
        for variant in (
            "hourly_off", "latch_off", "adaptive_preheat_off",
            "cooling_adaptation_off", "heating_adaptation_off",
        ):
            off_row = by_key.get((scenario, variant))
            if off_row is None:
                continue
            changed_action_steps = None
            default_action_path = Path(default_row["attempt"]) / "action_trace.csv"
            off_action_path = Path(off_row["attempt"]) / "action_trace.csv"
            if default_action_path.is_file() and off_action_path.is_file():
                with default_action_path.open(newline="", encoding="utf-8") as stream:
                    default_actions = list(csv.DictReader(stream))
                with off_action_path.open(newline="", encoding="utf-8") as stream:
                    off_actions = list(csv.DictReader(stream))
                changed_action_steps = 0
                if len(default_actions) == len(off_actions):
                    numeric_fields = [
                        field for field in default_actions[0]
                        if field not in ("step", "timestamp")
                    ]
                    for default_action, off_action in zip(default_actions, off_actions):
                        changed = any(
                            abs(float(default_action[field]) - float(off_action[field])) > 1e-6
                            for field in numeric_fields
                        )
                        changed_action_steps += int(changed)
                else:
                    changed_action_steps = None
            relative = (
                100 * (default_row["loss"] / off_row["loss"] - 1)
                if off_row["loss"] != 0
                else None
            )
            pairs.append({
                "variant": variant,
                "scenario": scenario,
                "candidate": "default",
                "reference": "off",
                "default_loss": default_row["loss"],
                "off_loss": off_row["loss"],
                "loss_delta_candidate_minus_reference": default_row["loss"] - off_row["loss"],
                "relative_percent_candidate_vs_off": relative,
                "comfort_delta_candidate_minus_reference": default_row["comfort_loss"] - off_row["comfort_loss"],
                "energy_delta_candidate_minus_reference": default_row["energy_loss"] - off_row["energy_loss"],
                "carbon_delta_candidate_minus_reference": default_row["carbon_loss"] - off_row["carbon_loss"],
                "eligible_zone_steps_off": off_row["eligible_zone_steps"],
                "changed_target_zone_steps_off": off_row["changed_target_zone_steps"],
                "changed_action_steps_off": changed_action_steps,
                "action_comparison_kind": "paired_trajectory",
            })
    pd.DataFrame(pairs).to_csv(tables / "ablation_pairs.csv", index=False)

    summary_rows = []
    for variant in (
        "hourly_off", "latch_off", "adaptive_preheat_off",
        "cooling_adaptation_off", "heating_adaptation_off",
    ):
        subset = [row for row in pairs if row["variant"] == variant]
        values = [
            row["relative_percent_candidate_vs_off"]
            for row in subset
            if row["relative_percent_candidate_vs_off"] is not None
        ]
        summary_rows.append({
            "variant": variant,
            "n_valid": len(subset),
            "mean_paired_relative_percent": sum(values) / len(values) if values else None,
            "mean_default_loss": (
                sum(row["default_loss"] for row in subset) / len(subset) if subset else None
            ),
            "mean_off_loss": sum(row["off_loss"] for row in subset) / len(subset) if subset else None,
            "worst_scenario": (
                max(subset, key=lambda row: row["relative_percent_candidate_vs_off"])["scenario"]
                if subset and all(row["relative_percent_candidate_vs_off"] is not None for row in subset)
                else None
            ),
        })
    pd.DataFrame(summary_rows).to_csv(tables / "ablation_summary.csv", index=False)

    runtime_rows = [{
        "run_id": row["run_id"],
        "variant": row["variant"],
        "scenario": row["scenario"],
        "whole_run_seconds": row["whole_run_seconds"],
    } for row in audited]
    pd.DataFrame(runtime_rows).to_csv(tables / "runtime.csv", index=False)

    integrity = {
        "status": "computed",
        "complete_audited_runs": len(audited),
        "ablation_pairs": len(pairs),
        "preserved_error_attempts": len(errors),
        "missing_scenarios": [],
        "missing_variants": [],
    }
    expected_scenarios = {
        "building_train_1/fairbanks_1",
        "building_train_1/phoenix_5",
        "building_train_2/denver_8",
        "building_train_2/singapore_1",
    }
    expected_variants = {
        "default", "hourly_off", "latch_off", "adaptive_preheat_off",
        "cooling_adaptation_off", "heating_adaptation_off",
    }
    for scenario in expected_scenarios:
        if not any(row["scenario"] == scenario for row in audited):
            integrity["missing_scenarios"].append(scenario)
    for variant in expected_variants:
        if not any(row["variant"] == variant for row in audited):
            integrity["missing_variants"].append(variant)
    (root / "integrity_review.json").write_text(
        json.dumps(integrity, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (root / "missing_evidence.json").write_text(
        json.dumps({
            "missing_scenarios": integrity["missing_scenarios"],
            "missing_variants": integrity["missing_variants"],
            "stages_not_run": ["T3", "T4a", "T4b"],
            "error_attempts": errors,
        }, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    report = [
        "# Corrected T2 strengthening evidence",
        "",
        f"- Audited complete runs: {len(audited)}",
        f"- Corrected ablation pairs: {len(pairs)}",
        f"- Preserved error attempts: {len(errors)}",
        "- T1, T3, T4a and T4b were not rerun.",
        "",
        "## Interpretation",
        "- This report only includes complete reward/action/mechanism artifacts.",
        "- `changed_action_steps` is not filled numerically until paired action traces are compared.",
        "- Negative candidate-minus-reference loss delta means default is better.",
        "- No claim is made unless a mechanism fixture and rollout show activation.",
        "",
        "## Tables",
        "- [all_runs.csv](./tables/all_runs.csv)",
        "- [ablation_pairs.csv](./tables/ablation_pairs.csv)",
        "- [ablation_summary.csv](./tables/ablation_summary.csv)",
        "- [runtime.csv](./tables/runtime.csv)",
    ]
    (root / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(integrity, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

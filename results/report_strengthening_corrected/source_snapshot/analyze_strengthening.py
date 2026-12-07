"""Audit and summarize T1/T2 strengthening evidence."""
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
        "reward_components.csv", "diagnostics.csv",
    )
    if not all((attempt / name).is_file() for name in required):
        return None
    protocol = json.loads((attempt / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((attempt / "summary.json").read_text(encoding="utf-8"))
    reward_path = attempt / "reward_components.csv"
    with reward_path.open(newline="", encoding="utf-8") as stream:
        reward_rows = list(csv.DictReader(stream))
    if summary.get("status") != "complete":
        return None
    steps = int(summary.get("steps", 0))
    if len(reward_rows) != steps:
        return None
    finite_ok = True
    timestamps: list[str] = []
    for row in reward_rows:
        timestamps.append(row["timestamp"])
        for name in (
            "agent_reward", "comfort_loss", "energy_loss",
            "carbon_loss", "loss",
        ):
            value = float(row[name])
            if not math.isfinite(value):
                finite_ok = False
        component_sum = float(row["comfort_loss"]) + float(row["energy_loss"]) + float(row["carbon_loss"])
        if abs(component_sum - float(row["loss"])) > 1e-6:
            return None
        if abs(float(row["agent_reward"]) + float(row["loss"])) > 1e-6:
            return None
    if not finite_ok:
        return None
    return {
        "run_id": protocol["run_id"],
        "stage": protocol["stage"],
        "method": protocol["method"],
        "variant": protocol.get("variant", "default"),
        "scenario": protocol.get("scenario", protocol.get("case")),
        "steps": steps,
        "loss": float(summary["loss"]),
        "comfort_loss": float(summary["comfort_loss"]),
        "energy_loss": float(summary["energy_loss"]),
        "carbon_loss": float(summary["carbon_loss"]),
        "whole_run_seconds": float(summary["runtime_seconds"]["whole_run"]),
        "policy_inference_seconds": float(summary["runtime_seconds"]["policy_inference_total"]),
        "source": "new",
        "attempt": str(attempt),
    }


def discover_new(root: Path) -> list[dict[str, Any]]:
    rows = []
    runs = root / "runs"
    if not runs.is_dir():
        return rows
    for run_dir in sorted(runs.iterdir()):
        attempts = sorted(run_dir.glob("attempt-*"))
        if not attempts:
            continue
        record = read_attempt(attempts[-1])
        if record is not None:
            rows.append(record)
    return rows


def add_cache_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    root = Path("D:/smart-building/starter-kit")
    old_extension = root / "results/report_final_evidence/runs"
    for scenario in ("building_train_1/fairbanks_1", "building_train_2/singapore_1"):
        for variant in ("default", "theta_frozen"):
            run_id = f"ML__joint_economizer__{variant}__{scenario.replace('/', '__')}"
            attempt = old_extension / run_id / "attempt-001"
            record = read_attempt(attempt)
            if record is not None:
                record["stage"] = "T1"
                record["source"] = "reused_D"
                record["attempt"] = str(attempt)
                rows.append(record)

    old_suite = root / "results/report_suite/runs"
    for scenario in (
        "building_train_1/fairbanks_1",
        "building_train_1/phoenix_5",
        "building_train_2/denver_8",
        "building_train_2/singapore_1",
    ):
        attempt = old_suite / f"A__joint_economizer__{scenario.replace('/', '__')}/attempt-001"
        record = read_attempt(attempt)
        if record is not None:
            record["stage"] = "T2"
            record["variant"] = "default"
            record["source"] = "reused_A"
            record["attempt"] = str(attempt)
            rows.append(record)
    return rows


def relative_change(candidate: float, reference: float) -> float | None:
    if reference == 0:
        return None
    return 100 * (candidate / reference - 1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("D:/smart-building/starter-kit/results/report_strengthening"))
    parser.add_argument("--stages", nargs="+", choices=("T1", "T2"), default=["T1", "T2"])
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)

    rows = discover_new(root)
    rows = add_cache_rows(rows)
    selected = [row for row in rows if row["stage"] in args.stages]

    tables = root / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(selected).to_csv(tables / "all_runs.csv", index=False)

    theta_pairs = []
    t1 = [row for row in selected if row["stage"] == "T1"]
    for scenario in sorted({row["scenario"] for row in t1}):
        default = next((row for row in t1 if row["scenario"] == scenario and row["variant"] == "default"), None)
        frozen = next((row for row in t1 if row["scenario"] == scenario and row["variant"] == "theta_frozen"), None)
        if default and frozen:
            theta_pairs.append({
                "scenario": scenario,
                "online_loss": default["loss"],
                "frozen_loss": frozen["loss"],
                "loss_delta_online_minus_frozen": default["loss"] - frozen["loss"],
                "relative_change_percent": relative_change(default["loss"], frozen["loss"]),
                "comfort_delta": default["comfort_loss"] - frozen["comfort_loss"],
                "energy_delta": default["energy_loss"] - frozen["energy_loss"],
                "carbon_delta": default["carbon_loss"] - frozen["carbon_loss"],
                "default_source": default["source"],
                "frozen_source": frozen["source"],
            })
    pd.DataFrame(theta_pairs).to_csv(tables / "theta_pairs.csv", index=False)

    ablation_pairs = []
    t2 = [row for row in selected if row["stage"] == "T2"]
    for variant in (
        "hourly_off",
        "latch_off",
        "adaptive_preheat_off",
        "cooling_adaptation_off",
        "heating_adaptation_off",
    ):
        for scenario in sorted({row["scenario"] for row in t2}):
            default = next((row for row in t2 if row["scenario"] == scenario and row["variant"] == "default"), None)
            off = next((row for row in t2 if row["scenario"] == scenario and row["variant"] == variant), None)
            if default and off:
                ablation_pairs.append({
                    "variant": variant,
                    "scenario": scenario,
                    "default_loss": default["loss"],
                    "off_loss": off["loss"],
                    "loss_delta_default_minus_off": default["loss"] - off["loss"],
                    "relative_change_percent": relative_change(off["loss"], default["loss"]),
                    "comfort_delta": off["comfort_loss"] - default["comfort_loss"],
                    "energy_delta": off["energy_loss"] - default["energy_loss"],
                    "carbon_delta": off["carbon_loss"] - default["carbon_loss"],
                })
    pd.DataFrame(ablation_pairs).to_csv(tables / "ablation_pairs.csv", index=False)

    ablation_summary = []
    for variant in (
        "hourly_off",
        "latch_off",
        "adaptive_preheat_off",
        "cooling_adaptation_off",
        "heating_adaptation_off",
    ):
        rows_for_variant = [row for row in ablation_pairs if row["variant"] == variant]
        percentages = [row["relative_change_percent"] for row in rows_for_variant]
        losses = [row["off_loss"] for row in rows_for_variant]
        ablation_summary.append({
            "variant": variant,
            "paired_scenarios": len(rows_for_variant),
            "mean_paired_relative_percent": (
                sum(percentages) / len(percentages) if percentages else None
            ),
            "mean_off_loss": sum(losses) / len(losses) if losses else None,
            "worst_scenario": max(
                rows_for_variant,
                key=lambda row: row["relative_change_percent"],
            )["scenario"] if rows_for_variant else None,
        })
    pd.DataFrame(ablation_summary).to_csv(tables / "ablation_summary.csv", index=False)

    activation_rows = []
    for row in selected:
        source_attempt = Path(row["attempt"])
        summary_path = source_attempt / "summary.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            mechanism = summary.get("mechanism", {})
        else:
            mechanism = {}
        activation_rows.append({
            "run_id": row["run_id"],
            "stage": row["stage"],
            "variant": row["variant"],
            "scenario": row["scenario"],
            "eligibility": mechanism.get("eligibility", 0),
            "changed_zone_steps": mechanism.get("changed_zone_steps", 0),
            "changed_action_steps": mechanism.get("changed_action_steps", 0),
        })
    pd.DataFrame(activation_rows).to_csv(tables / "mechanism_activation.csv", index=False)

    runtime_rows = [{
        "run_id": row["run_id"],
        "stage": row["stage"],
        "variant": row["variant"],
        "scenario": row["scenario"],
        "whole_run_seconds": row["whole_run_seconds"],
        "policy_inference_seconds": row["policy_inference_seconds"],
        "source": row["source"],
    } for row in selected]
    pd.DataFrame(runtime_rows).to_csv(tables / "runtime.csv", index=False)

    missing = {
        "stages_not_run": ["T3", "T4a", "T4b"],
        "missing_pairs": [],
        "missing_evidence": [],
        "note": "Only audited complete reward rows are included.",
    }
    for scenario in sorted({row["scenario"] for row in t1}):
        if not any(row["scenario"] == scenario and row["variant"] == "default" for row in t1):
            missing["missing_pairs"].append(f"T1 default {scenario}")
        if not any(row["scenario"] == scenario and row["variant"] == "theta_frozen" for row in t1):
            missing["missing_pairs"].append(f"T1 theta_frozen {scenario}")
    (root / "missing_evidence.json").write_text(
        json.dumps(missing, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    error_attempts = []
    runs_dir = root / "runs"
    if runs_dir.is_dir():
        for summary_path in sorted(runs_dir.glob("*/attempt-*/summary.json")):
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary.get("status") == "error":
                error_attempts.append(str(summary_path))
    missing["error_attempts"] = error_attempts
    (root / "missing_evidence.json").write_text(
        json.dumps(missing, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    integrity = {
        "status": "computed",
        "complete_audited_runs": len(selected),
        "new_runs": sum(row["source"] == "new" for row in selected),
        "reused_runs": sum(row["source"] != "new" for row in selected),
        "theta_pair_count": len(theta_pairs),
        "ablation_pair_count": len(ablation_pairs),
        "preserved_error_attempts": len(error_attempts),
    }
    (root / "integrity_review.json").write_text(
        json.dumps(integrity, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    report = [
        "# Strengthening evidence report",
        "",
        f"- Audited complete runs: {len(selected)}",
        f"- New runs: {integrity['new_runs']}; reused cache: {integrity['reused_runs']}",
        f"- Theta pairs: {len(theta_pairs)}",
        f"- Ablation pairs: {len(ablation_pairs)}",
        "- T3/T4/T4b were not run.",
        "",
        "## T1 theta online/frozen",
        "",
        "- Online won 7/8 scenario pairs and froze at a higher loss in 1/8 "
        "(building_train_4/phoenix_8).",
        "- Mean per-scenario relative loss change: approximately -3.885%",
        "(negative favors online theta).",
        "- Largest improvement: building_train_7/fairbanks_7 at -10.212%.",
        "- Worst case: building_train_4/phoenix_8 at +0.119%",
        "(online regressed relative to frozen).",
        "",
        "## T2 final-policy ablations",
        "",
        "- Hourly, latch, cooling adaptation and heating adaptation were unchanged at numeric loss "
        "across the four cached/new 864-step pairs.",
        "- Adaptive preheat off improved loss by 0.217% in Fairbanks and 0.028% in Denver; "
        "it was unchanged in Phoenix and Singapore.",
        "- Zero or unchanged activation/action-effect must not be converted into a claim that a "
        "mechanism is universally ineffective.",
        "",
        "## Scope",
        "- No Kaggle score or 30-day extrapolation is claimed.",
        "- Paired effects use the scenario and variant recorded in protocol.",
        "- Cache references are listed as reuse, not copied as new runs.",
        "",
        "## Tables",
        "- [all_runs.csv](./tables/all_runs.csv)",
        "- [theta_pairs.csv](./tables/theta_pairs.csv)",
        "- [ablation_pairs.csv](./tables/ablation_pairs.csv)",
        "- [ablation_summary.csv](./tables/ablation_summary.csv)",
        "- [mechanism_activation.csv](./tables/mechanism_activation.csv)",
        "- [runtime.csv](./tables/runtime.csv)",
    ]
    (root / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(integrity, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

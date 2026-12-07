"""Replay persistence, prior and online RLS forecasts from common rollout traces."""
from __future__ import annotations

import argparse
import csv
import json
import math
import io
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def metrics(labels: np.ndarray, forecasts: np.ndarray) -> dict[str, float | int]:
    residual = labels - forecasts
    residual = residual[np.isfinite(residual)]
    if residual.size == 0:
        return {"count": 0, "mae": math.nan, "rmse": math.nan, "bias": math.nan}
    return {
        "count": int(residual.size),
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(residual * residual))),
        "bias": float(np.mean(residual)),
    }


def read_trace(path: Path) -> list[dict[str, str]]:
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))
    root = path.parents[3]
    archive = root / "raw-evidence.zip"
    if not archive.exists():
        raise FileNotFoundError(path)
    with zipfile.ZipFile(archive) as zipped:
        with zipped.open(path.relative_to(root).as_posix()) as raw:
            return list(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig")))


def replay(root: Path) -> dict[str, Any]:
    runs = root / "runs"
    scenarios = [
        "building_train_1/fairbanks_1",
        "building_train_2/singapore_1",
    ]
    per_scenario = []
    learning_rows = []
    for scenario in scenarios:
        run_id = f"ML__joint_economizer__default__{scenario.replace('/', '__')}"
        trace = read_trace(runs / run_id / "attempt-001" / "learning_trace.csv")
        if not trace:
            continue
        labels = []
        structural = []
        prior = []
        online = []
        for row in trace:
            if row["valid"].lower() not in ("true", "1"):
                continue
            try:
                label = float(json.loads(row["measured_delta_json"]))
                phi = np.asarray(json.loads(row["phi_json"]), dtype=float)
                theta_prior = np.asarray(json.loads(row["prior_snapshot_json"]), dtype=float)
                theta_before = np.asarray(json.loads(row["theta_before_json"]), dtype=float)
                theta_after = np.asarray(json.loads(row["theta_after_json"]), dtype=float)
                structural_forecast = float(json.loads(row["structural_forecast_json"]))
            except (ValueError, json.JSONDecodeError, IndexError, KeyError):
                continue
            labels.append(label)
            structural.append(structural_forecast)
            prior.append(float(theta_prior @ phi))
            online.append(float(theta_before @ phi))
        labels_array = np.asarray(labels)
        persistence = np.zeros_like(labels_array)
        result = {
            "scenario": scenario,
            "persistence": metrics(labels_array, persistence),
            "frozen_prior": metrics(labels_array, np.asarray(prior)),
            "online_rls": metrics(labels_array, np.asarray(online)),
            "structural_pre_update": metrics(labels_array, np.asarray(structural)),
        }
        per_scenario.append(result)

        for block_index in range(7):
            block_rows = trace[
                max(0, len(trace) * block_index // 7):
                max(0, len(trace) * (block_index + 1) // 7)
            ]
            b_labels = []
            b_persistence = []
            b_prior = []
            b_online = []
            for row in block_rows:
                if row["valid"].lower() not in ("true", "1"):
                    continue
                label = float(json.loads(row["measured_delta_json"]))
                phi = np.asarray(json.loads(row["phi_json"]), dtype=float)
                b_labels.append(label)
                b_persistence.append(0.0)
                b_prior.append(float(np.asarray(json.loads(row["prior_snapshot_json"]), dtype=float) @ phi))
                b_online.append(float(np.asarray(json.loads(row["theta_before_json"]), dtype=float) @ phi))
            arr = np.asarray(b_labels)
            learning_rows.append({
                "scenario": scenario,
                "block": block_index + 1,
                "denominator": int(arr.size),
                "persistence_mae": metrics(arr, np.asarray(b_persistence))["mae"],
                "frozen_prior_mae": metrics(arr, np.asarray(b_prior))["mae"],
                "online_rls_mae": metrics(arr, np.asarray(b_online))["mae"],
            })
    return {"prediction_common_trace.csv": per_scenario, "learning_curve.csv": learning_rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/report_final_evidence"))
    parser.add_argument("--output", type=Path, help="Separate rebuilt-table destination")
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    data = replay(root)

    tables = args.output.resolve() if args.output else root / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    flat_prediction_rows = []
    for row in data["prediction_common_trace.csv"]:
        flat = {"scenario": row["scenario"]}
        for predictor in ("persistence", "frozen_prior", "online_rls", "structural_pre_update"):
            metrics_value = row[predictor]
            for metric_name in ("count", "mae", "rmse", "bias"):
                flat[f"{predictor}_{metric_name}"] = metrics_value[metric_name]
        flat_prediction_rows.append(flat)
    pd.DataFrame(flat_prediction_rows).to_csv(
        tables / "prediction_common_trace.csv", index=False
    )
    pd.DataFrame(data["learning_curve.csv"]).to_csv(
        tables / "learning_curve.csv", index=False
    )
    print(json.dumps(data, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

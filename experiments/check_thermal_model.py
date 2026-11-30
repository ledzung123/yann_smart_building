"""Offline feasibility check, NOT a policy or leaderboard evaluation.

Run from repository root: .venv/Scripts/python.exe experiments/check_thermal_model.py
Reuses two development traces; never loads an environment or validation data.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["bias", "outdoor_minus_zone_div10", "slow_minus_zone",
            "building_mean_minus_zone", "heat_kw", "previous_delta_k"]
TRAIN_STEPS = 432
FORGETTING = 0.995
RIDGE = 1.0


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def errors(actual, predicted):
    residual = np.asarray(actual) - np.asarray(predicted)
    return {"mae_k": float(np.abs(residual).mean()),
            "rmse_k": float(np.sqrt(np.mean(residual ** 2))),
            "p95_abs_k": float(np.quantile(np.abs(residual), 0.95))}


def fit_predict(x, y, split):
    """Frozen and prequential RLS; predict before observing each test label."""
    # Row zero has no preceding weather observation; exclude it from fitting.
    train_x, train_y = x[1:split], y[1:split]
    a = train_x.T @ train_x + RIDGE * np.eye(x.shape[1])
    theta = np.linalg.solve(a, train_x.T @ train_y)
    frozen_theta = theta.copy()
    covariance = np.linalg.solve(a, np.eye(x.shape[1]))
    frozen, online, heat_gains = [], [], []
    for features, target in zip(x[split:], y[split:]):
        frozen.append(float(features @ frozen_theta))
        estimate = float(features @ theta)
        online.append(estimate)
        heat_gains.append(float(theta[4]))
        px = covariance @ features
        gain = px / (FORGETTING + features @ px)
        theta += gain * (target - estimate)
        covariance = (covariance - np.outer(gain, px)) / FORGETTING
        covariance = (covariance + covariance.T) / 2
    return np.array(frozen), np.array(online), frozen_theta, np.array(heat_gains)


def analyze(case):
    directory = ROOT / "results/v4_trace" / case
    paths = [directory / "zone_trace.csv", directory / "status.json",
             directory / "summary.json",
             directory / "transfer_v4_pressure/timeseries.csv",
             directory / "transfer_v4_pressure/ahu_log.csv"]
    hashes = {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p) for p in paths}
    status = json.loads(paths[1].read_text())
    assert status["status"] == "complete" and status["steps"] == 720
    provenance = json.loads(paths[2].read_text())
    checked_sources = 0
    for relative, expected in provenance["source_hashes"].items():
        source = Path(relative.replace("\\", "/"))
        if "smart_control" in source.parts or source.name in (
                "transfer_policy.py", "transfer_policy_v3.py", "transfer_policy_v4.py"):
            assert digest(ROOT / source) == expected, f"Trace physics/policy changed: {source}"
            checked_sources += 1
    trace = pd.read_csv(paths[0])
    assert not trace.duplicated(["step", "zone_id"]).any()
    zone_ids = sorted(trace.zone_id.unique(), key=lambda z: int(z.split("_")[-1]))
    piv = lambda col: trace.pivot(index="step", columns="zone_id", values=col)[zone_ids].to_numpy(float)
    t, target = piv("zone_temp_k"), piv("reward_zone_temp_k")
    assert t.shape == target.shape == (720, len(zone_ids))
    assert np.isfinite(trace.select_dtypes(include="number").to_numpy()).all()
    # Post-step room temperature becomes next step's VAV sensing temperature.
    alignment_max = float(np.max(np.abs(target[:-1] - t[1:])))
    # Reward protobuf temperature is float32, while the VAV sensor is float64.
    np.testing.assert_allclose(target[:-1], t[1:], atol=2e-5, rtol=0)
    sensor_ts = pd.to_datetime(trace.groupby("step").sensor_timestamp.first())
    reward_ts = pd.to_datetime(trace.groupby("step").reward_timestamp.first())
    assert ((reward_ts - sensor_ts).dt.total_seconds() == 300).all()
    assert (sensor_ts.diff().iloc[1:].dt.total_seconds() == 300).all()
    timeseries = pd.read_csv(paths[3])
    # Tracker columns follow VAV insertion order, not numeric room order.
    order = trace.loc[trace.step == 1, "zone_id"].tolist()
    logged = timeseries[[f"zone_{i}_temp" for i in range(len(order))]].to_numpy()
    np.testing.assert_allclose(logged, t[:, [zone_ids.index(z) for z in order]], atol=1e-9, rtol=0)
    weather = pd.read_csv(paths[4]).outside_air.to_numpy(float)
    # Use only the previous logged weather sample, never future weather.
    outside = np.r_[0.0, weather[:-1]]  # Placeholder row excluded from fitting.
    delta = np.vstack([np.zeros(t.shape[1]), np.diff(t, axis=0)])
    slow = np.empty_like(t)
    slow[0] = t[0]
    for i in range(1, len(t)):
        slow[i] = slow[i - 1] + (t[i - 1] - slow[i - 1]) / 36.0
    mean = t.mean(axis=1)
    heat = piv("net_heat_at_sensed_temp_w") / 1000.0
    # Trace heat is a privileged plant diagnostic, NOT a policy observation.
    # It is settled at the old room temperature; implicit solver coupling and
    # unknown wall/people gains are deliberately left for model residuals.
    rows, collected = [], {k: [] for k in (
        "persistence", "trend", "plant_frozen", "plant_online", "no_heat_online")}
    actuals = []
    for j, zone in enumerate(zone_ids):
        x = np.column_stack([np.ones(len(t)), (outside - t[:, j]) / 10,
                             slow[:, j] - t[:, j], mean - t[:, j], heat[:, j], delta[:, j]])
        y = target[:, j] - t[:, j]
        frozen, online, theta, gains = fit_predict(x, y, TRAIN_STEPS)
        # Diagnostic ablation: same learner, remove delivered heat. No tuning.
        no_heat_x = x.copy()
        no_heat_x[:, 4] = 0
        _, no_heat_online, _, _ = fit_predict(no_heat_x, y, TRAIN_STEPS)
        actual = target[TRAIN_STEPS:, j]
        predictions = {"persistence": t[TRAIN_STEPS:, j],
                       "trend": t[TRAIN_STEPS:, j] + delta[TRAIN_STEPS:, j],
                       "plant_frozen": t[TRAIN_STEPS:, j] + frozen,
                       "plant_online": t[TRAIN_STEPS:, j] + online,
                       "no_heat_online": t[TRAIN_STEPS:, j] + no_heat_online}
        item = {"case": case, "zone": zone, "train_heat_kw_std": float(heat[:TRAIN_STEPS, j].std()),
                "train_design_condition": float(np.linalg.cond(x[1:TRAIN_STEPS])),
                "frozen_heat_gain_k_per_kw": float(theta[4]),
                "online_positive_heat_gain_fraction": float((gains > 0).mean())}
        for name, predicted in predictions.items():
            item.update({f"{name}_{k}": v for k, v in errors(actual, predicted).items()})
            collected[name].extend(predicted)
        actuals.extend(actual)
        rows.append(item)
    metrics = {name: errors(actuals, predicted) for name, predicted in collected.items()}
    # This separately quantifies what a controller loses by trusting its stale
    # sensor. It is not included as a competing action-aware model result.
    delayed = t[TRAIN_STEPS - 1:-1]
    lag = {"stale_sensor_vs_current_state": errors(t[TRAIN_STEPS:], delayed),
           "linear_extrapolation_vs_current_state": errors(t[TRAIN_STEPS:], delayed + delta[TRAIN_STEPS - 1:-1])}
    decision = {"online_beats_persistence": metrics["plant_online"]["mae_k"] < metrics["persistence"]["mae_k"],
                "online_beats_trend": metrics["plant_online"]["mae_k"] < metrics["trend"]["mae_k"],
                "fraction_zones_online_beats_trend": float(np.mean([r["plant_online_mae_k"] < r["trend_mae_k"] for r in rows])),
                "fraction_zones_positive_frozen_heat_gain": float(np.mean([r["frozen_heat_gain_k_per_kw"] > 0 for r in rows]))}
    for relative, expected in hashes.items():
        assert digest(ROOT / relative) == expected
    return {"case": case, "zones": len(zone_ids), "steps": len(t), "train_steps": TRAIN_STEPS,
            "effective_train_rows_per_zone": TRAIN_STEPS - 1,
            "physics_and_reference_policy_hashes_checked": checked_sources,
            "test_steps": len(t) - TRAIN_STEPS, "alignment_max_k": alignment_max,
            "metrics": metrics, "sensor_delay": lag, "checks": decision,
            "source_hashes": hashes}, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/adaptive_mpc/step1")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Use a fresh output directory; existing results are preserved")
    started = time.perf_counter()
    split = json.loads((ROOT / "experiments/evaluation_split.json").read_text())
    assert "building_train_1" in split["development_buildings"]
    results, zone_rows = [], []
    for case in ("fairbanks_1", "phoenix_5"):
        result, rows = analyze(case)
        results.append(result)
        zone_rows.extend(rows)
    summary = {"status": "complete", "scope": "offline development feasibility, privileged heat/state; NOT deployable policy or score improvement",
               "protocol": {"features": FEATURES, "ridge": RIDGE, "forgetting": FORGETTING,
                            "train_steps": TRAIN_STEPS, "test_steps": 288,
                            "split": "chronological within each existing 720-step trace; no shuffle, no parameter search",
                            "online": "predict before label, then update RLS; test labels only update later predictions",
                            "gate": "report comparison with persistence AND trend, zone regressions, heat gain signs; no controller readiness inferred"},
               "script_sha256": digest(Path(__file__)), "cases": results,
               "elapsed_seconds": time.perf_counter() - started}
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    pd.DataFrame(zone_rows).to_csv(args.output_dir / "per_zone.csv", index=False)
    print(json.dumps({"elapsed_seconds": summary["elapsed_seconds"], "cases": [
        {k: r[k] for k in ("case", "zones", "metrics", "checks", "sensor_delay")} for r in results]}, indent=2))


if __name__ == "__main__":
    main()

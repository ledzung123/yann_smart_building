"""Replay unchanged V4; estimator only receives public observation/actions.

Ground truth is read separately from cached traces for scoring, never passed to
the estimator. Save public interface arrays so later checks need no simulator.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.check_thermal_model import digest, errors
from smart_buildings.baselines.adaptive_thermal_model import AdaptiveThermalModel


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def replay(metadata, observations, continuous, discrete):
    model = AdaptiveThermalModel(metadata)
    rows = []
    latency = []
    for obs, cont, disc in zip(observations, continuous, discrete):
        started = time.perf_counter()
        current = model.observe(obs)
        action = {"continuous_action": cont, "discrete_action": disc}
        predicted, diagnostics = model.preview(action)
        rows.append({"current": current, "next": predicted,
                     "sensor": model.sensed.copy(), "trend": model.delta.copy(),
                     **diagnostics})
        model.commit(action)
        latency.append(time.perf_counter() - started)
    return model, rows, latency


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["fairbanks_1", "phoenix_5"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replay-from", type=Path)
    parser.add_argument("--recover-capture", action="store_true",
                        help="Reuse 720-step capture whose estimator failed after saving arrays")
    parser.add_argument("--max-wall-seconds", type=float, default=420)
    args = parser.parse_args()
    out = args.output_dir
    if out.exists():
        parser.error("Use a new output directory")
    directory = ROOT / "results/v4_trace" / args.case
    trace_path = directory / "zone_trace.csv"
    reference_path = directory / "transfer_v4_pressure/timeseries.csv"
    trace_summary = json.loads((directory / "summary.json").read_text())
    guarded = {}
    for relative, expected in trace_summary["source_hashes"].items():
        path = Path(relative.replace("\\", "/"))
        if "smart_control" in path.parts or path.name in ("transfer_policy.py", "transfer_policy_v3.py", "transfer_policy_v4.py"):
            assert digest(ROOT / path) == expected, f"Reference physics/policy mismatch: {relative}"
            guarded[str(path)] = expected
    trace = pd.read_csv(trace_path)
    out.mkdir(parents=True)
    started = time.perf_counter()
    write(out / "status.json", {"status": "running", "steps": 0})
    observations, continuous, discrete = [], [], []
    try:
        if args.replay_from:
            if args.recover_capture:
                saved = json.loads((args.replay_from / "status.json").read_text())
                assert saved["status"] == "failed" and saved["steps"] == 720
                assert saved["error"] == "KeyError('ahu_1_outside_air_temperature_sensor')"
                assert args.replay_from.name == args.case
                reference_match = None  # Original failed run did not persist its maximum.
            else:
                saved = json.loads((args.replay_from / "summary.json").read_text())
                assert saved["case"] == args.case and saved["steps"] == 720
                assert digest(args.replay_from / "public_interface.npz") == saved["public_interface_sha256"]
                assert digest(args.replay_from / "metadata.json") == saved["metadata_sha256"]
                reference_match = saved["max_reference_difference"]
            metadata = json.loads((args.replay_from / "metadata.json").read_text())
            arrays = np.load(args.replay_from / "public_interface.npz", allow_pickle=False)
            observations, continuous, discrete = arrays["observations"], arrays["continuous"], arrays["discrete"]
        else:
            from smart_buildings import evaluate as ev
            config = ROOT / "smart_buildings/training_scenarios/building_train_1" / args.case / "config.gin"
            env = ev.load_hybrid_environment(config)
            env.metrics_path = None
            env._occupancy_normalization_constant = 125.0
            try:
                tracker = ev.SimulationTracker(env, capture_snapshots=False)
                metadata = ev.create_building_meta_data(env, config.parent)
                # Save only the public fields actually needed by the estimator.
                keys = ("observation_field_names", "observation_normalization_metadata",
                        "action_normalization_metadata", "ahu_zone_assignments",
                        "zone_action_indices", "temp_indices", "pressure_indices",
                        "recirculation_indices", "water_indices")
                public_meta = {k: metadata[k] for k in keys}
                policy = ev.POLICY_MAP["transfer_v4_pressure"](metadata, env.action_spec())
                reference = pd.read_csv(reference_path)
                tracker.reset()
                reference_match = 0.0
                for k in range(720):
                    if time.perf_counter() - started > args.max_wall_seconds:
                        raise TimeoutError("Bounded replay budget reached")
                    obs = tracker.last_obs.copy()
                    action = ev.validate_action(policy.get_action(obs), env.action_spec())
                    observations.append(obs)
                    continuous.append(action["continuous_action"].copy())
                    discrete.append(action["discrete_action"].copy())
                    _, _, terminated, truncated, _ = tracker.step(action)
                    ref = reference.iloc[k]
                    assert tracker.timestamps[-1].isoformat() == ref.timestamp
                    expected = ref[[f"zone_{i}_temp" for i in range(len(tracker.zone_ids))]].to_numpy(float)
                    np.testing.assert_allclose(tracker.zone_temps[-1], expected, atol=1e-10, rtol=0)
                    np.testing.assert_allclose(tracker.rewards[-1], ref.reward, atol=1e-10, rtol=0)
                    assert tracker.occupancy[-1] == ref.occupancy
                    reference_match = max(reference_match, abs(tracker.rewards[-1] - ref.reward),
                                          float(np.max(np.abs(np.array(tracker.zone_temps[-1]) - expected))))
                    if (k + 1) % 144 == 0:
                        write(out / "status.json", {"status": "collecting_public_interface", "steps": k + 1,
                                                   "elapsed_seconds": time.perf_counter() - started})
                        print(f"{args.case}: {k + 1}/720; unchanged V4 matches", flush=True)
                    if terminated or truncated:
                        raise ValueError("Unexpected early termination")
                metadata = public_meta
            finally:
                env.close()
        assert len(observations) == len(continuous) == len(discrete) == 720
        np.savez_compressed(out / "public_interface.npz", observations=observations,
                            continuous=continuous, discrete=discrete)
        write(out / "metadata.json", metadata)
        model, rows, latency = replay(metadata, observations, continuous, discrete)
        def actual(column):
            return trace.pivot(index="step", columns="zone_id", values=column)[model.zones].to_numpy(float)
        t, future = actual("zone_temp_k"), actual("reward_zone_temp_k")
        sensor = np.array([r["sensor"] for r in rows])
        # At decision k, latest public sensor is the preceding step's start T.
        np.testing.assert_allclose(sensor[1:], t[:-1], atol=2e-5, rtol=0)
        state = np.array([r["current"] for r in rows])
        predicted = np.array([r["next"] for r in rows])
        trend = np.array([r["trend"] for r in rows])
        flow = np.array([r["flow_m3_s"] for r in rows])
        supply = np.array([r["supply_k"] for r in rows])
        reheat = np.array([r["reheat_proxy_kw"] for r in rows])
        sl = slice(432, None)
        metrics = {"state_stale_sensor": errors(t[sl], sensor[sl]),
                   "state_trend": errors(t[sl], (sensor + trend)[sl]),
                   "state_model": errors(t[sl], state[sl]),
                   "next_stale_sensor": errors(future[sl], sensor[sl]),
                   "next_trend": errors(future[sl], (sensor + 2 * trend)[sl]),
                   "next_model": errors(future[sl], predicted[sl]),
                   "airflow_m3_s": errors(actual("airflow_m3_s")[sl], flow[sl]),
                   "supply_k": errors(actual("coil_air_in_k")[sl], supply[sl]),
                   "reheat_proxy_kw": errors(actual("coil_heat_w")[sl] / 1000, reheat[sl])}
        per_zone = []
        for j, zone in enumerate(model.zones):
            per_zone.append({"zone": zone, "state_mae_k": errors(t[sl, j], state[sl, j])["mae_k"],
                             "next_mae_k": errors(future[sl, j], predicted[sl, j])["mae_k"],
                             "air_gain": model.theta[j, 4], "reheat_gain": model.theta[j, 5]})
        for relative, expected in guarded.items():
            assert digest(ROOT / relative) == expected
        summary = {"status": "complete", "case": args.case, "steps": 720,
                   "scope": "causal observation-only estimator on unchanged V4 trajectory; no closed-loop new policy",
                   "scoring_steps": [433, 720], "cold_start": "generic prior; no offline fit; labels delayed by actual observation delivery",
                   "metrics": metrics, "max_reference_difference": reference_match,
                   "recovered_capture": args.recover_capture,
                   "replayed_from": str(args.replay_from) if args.replay_from else None,
                   "capture_note": "Initial capture passed all 720 reference checks before prefix decoding failed; saved arrays recovered and sensor alignment checked again." if args.recover_capture else "See reference checks and hashes",
                   "source_hashes": {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p) for p in
                                     (Path(__file__), ROOT / "smart_buildings/baselines/adaptive_thermal_model.py")},
                   "reference_hashes": {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p) for p in (trace_path, reference_path)},
                   "physics_and_reference_policy_hashes": guarded,
                   "public_interface_sha256": digest(out / "public_interface.npz"),
                   "metadata_sha256": digest(out / "metadata.json"),
                   "mean_estimator_ms": float(np.mean(latency) * 1000),
                   "p95_estimator_ms": float(np.quantile(latency, .95) * 1000),
                   "elapsed_seconds": time.perf_counter() - started}
        write(out / "summary.json", summary)
        pd.DataFrame(per_zone).to_csv(out / "per_zone.csv", index=False)
        np.savez_compressed(out / "predictions.npz", current=state, next=predicted,
                            sensor=sensor, true_current=t, true_next=future)
        write(out / "status.json", {"status": "complete", "steps": 720})
        print(json.dumps(summary, indent=2), flush=True)
    except Exception as exc:
        write(out / "status.json", {"status": "failed", "error": repr(exc), "steps": len(observations)})
        raise


if __name__ == "__main__":
    main()

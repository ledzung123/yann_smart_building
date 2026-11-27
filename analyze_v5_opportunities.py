"""Diagnose saved V4 development logs for V5; never step the simulator."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from smart_buildings import evaluate as ev

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results/v4_ablation_pressure"
OUTPUT = ROOT / "results/v5_design"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(scenario, results=RESULTS, policy="transfer_v4_pressure"):
    folder = results / scenario / policy
    files = [folder / f for f in ("timeseries.csv", "reward_components.csv", "ahu_log.csv",
                                  "summary.json", "manifest.json", "progress.json")]
    before = {str(p.relative_to(ROOT)): sha(p) for p in files}
    manifest = json.loads((folder / "manifest.json").read_text())
    for name, expected in manifest["source_hashes"].items():
        name = name.replace("\\", "/")
        if (name.startswith("smart_buildings/smart_control/") or name.endswith("config.gin")
                or name.startswith("smart_buildings/baselines/transfer_policy") and name.endswith(".py")
                and not name.endswith("_test.py")):
            assert sha(ROOT / name) == expected, name
    assert json.loads((folder / "progress.json").read_text())["status"] == "complete"
    times, reward, ahus = (pd.read_csv(folder / name) for name in
                            ("timeseries.csv", "reward_components.csv", "ahu_log.csv"))
    summary = json.loads((folder / "summary.json").read_text())
    assert len(times) == len(reward) == len(ahus) == summary["total_steps"] == 2016
    for table in (reward, ahus):
        pd.testing.assert_series_equal(pd.to_datetime(times.timestamp), pd.to_datetime(table.timestamp))
    np.testing.assert_array_equal(times.occupancy, reward.total_occupancy)
    config_dir = ROOT / "smart_buildings/training_scenarios" / scenario
    env = ev.load_hybrid_environment(config_dir / "config.gin")
    env.metrics_path = None
    obs, _ = env.reset()  # Inspect the actual observation; no env.step calls.
    meta = ev.create_building_meta_data(env, config_dir)
    fields = meta["observation_field_names"]
    schedule = env.building.simulator._hvac.schedule
    dt = pd.Timedelta(seconds=env.building.simulator._time_step_sec)
    stamps = pd.to_datetime(times.timestamp) - dt
    assert (pd.Series(stamps).diff().dropna() == dt).all()
    now = np.array([schedule.is_comfort_mode(t) for t in stamps])
    soon = np.array([schedule.is_comfort_mode(t + pd.Timedelta(hours=1)) for t in stamps])
    windows = np.array([schedule.get_temperature_window(t) for t in stamps])
    first_hour = np.zeros(len(times), dtype=bool)
    transitions = np.flatnonzero(now & ~np.r_[False, now[:-1]])
    for start in transitions:
        # Exclude a partial comfort interval already underway at horizon start.
        if start > 0:
            first_hour |= now & ((stamps - stamps[start]) >= pd.Timedelta(0)) & (
                (stamps - stamps[start]) < pd.Timedelta(hours=1))
    occupied = times.occupancy.to_numpy() > 0
    temps = times[[f"zone_{i}_temp" for i in range(len(env.building.simulator._hvac.vavs))]].to_numpy()
    cold = np.maximum(windows[:, :1] - temps, 0)
    hot = np.maximum(temps - windows[:, 1:], 0)
    deviation = np.maximum(cold, hot)
    losses = np.column_stack((
        -summary["productivity_weight"] * reward.normalized_productivity_regret,
        summary["energy_weight"] * reward.normalized_energy_cost,
        summary["carbon_weight"] * reward.normalized_carbon_emission))
    np.testing.assert_allclose(losses.sum(axis=1), -times.reward, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(losses.sum(), -summary["total_reward"], rtol=1e-5)
    run = ahus.filter(like="ahu_run_cmds_").to_numpy()
    phases = {"precomfort_60min": ~now & soon, "comfort_first_hour": first_hour,
              "comfort_rest": now & ~first_hour, "eco_other": ~now & ~soon}
    assert np.stack(list(phases.values())).sum(axis=0).min() == 1
    assert np.stack(list(phases.values())).sum(axis=0).max() == 1
    groups = dict(phases, occupied=occupied, empty=~occupied,
                  occupied_outside_comfort=occupied & ~now,
                  occupied_with_sensor_deviation_ge_3k=occupied & (deviation.max(axis=1) >= 3))
    rows = []
    for name, mask in groups.items():
        c, e, k = losses[mask].sum(axis=0)
        rows.append(dict(scenario=scenario, group=name, steps=int(mask.sum()),
                         occupied_steps=int((mask & occupied).sum()), comfort_loss=float(c),
                         energy_loss=float(e), carbon_loss=float(k), total_loss=float(c + e + k),
                         ahu_on_fraction=float(run[mask].mean()) if mask.any() else None,
                         mean_sensor_deviation_k=float(deviation[mask].mean()) if mask.any() else None))
    audit = dict(scenario=scenario, morning_start_hour=meta["morning_start_hour"],
                 evening_start_hour=meta["evening_start_hour"], time_zone=str(meta["time_zone"]),
                 comfort_temp_window=meta["comfort_temp_window"], eco_temp_window=meta["eco_temp_window"],
                 observable_flags={name: dict(index=fields.index(name), initial_value=float(obs[fields.index(name)]))
                                   for name in ("comfort_mode_now", "comfort_mode_soon", "num_occupants")},
                 time_fields=[f for f in fields if f.startswith(("hod_", "dow_"))],
                 occupancy_normalizer_in_metadata="occupancy_normalization_constant" in meta,
                 comfort_starts=int((transitions > 0).sum()),
                 occupied_cold_zone_sample_fraction=float((cold[occupied] > 0).mean()),
                 occupied_hot_zone_sample_fraction=float((hot[occupied] > 0).mean()),
                 occupied_severe_zone_sample_fraction=float((deviation[occupied] >= 3).mean()),
                 max_occupied_sensor_deviation_k=float(deviation[occupied].max()),
                 empty_total_loss_share_pct=float(100 * losses[~occupied].sum() / losses.sum()),
                 comfort_rest_loss_share_pct=float(100 * losses[phases["comfort_rest"], 0].sum() / losses[:, 0].sum()),
                 comfort_first_hour_loss_share_pct=float(100 * losses[first_hour, 0].sum() / losses[:, 0].sum()),
                 source_files=before)
    assert before == {str(p.relative_to(ROOT)): sha(p) for p in files}
    env.close()
    return rows, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--policy", choices=("transfer_v4_pressure", "transfer_v5", "transfer_v5_no_margin"), default="transfer_v4_pressure")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.results_dir = args.results_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    plan = json.loads((ROOT / "experiments/evaluation_split.json").read_text())
    rows, audits = [], []
    for scenario in plan["screening"]["scenarios"]:
        assert scenario.split("/")[0] in plan["development_buildings"]
        data, audit = analyze(scenario, args.results_dir, args.policy)
        rows.extend(data)
        audits.append(audit)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(args.output_dir / "phase_diagnostics.csv", index=False)
    report = dict(policy=args.policy, simulation_steps_run=0, scope="Frozen development scenarios only",
                  analyzer_sha256=sha(Path(__file__)), scenarios=audits,
                  caveats=["Sensor temperatures correspond to logged timestamp minus one timestep; reward belongs to the logged step.",
                           "Group loss uses real reward components; sensor deviation is a building-occupancy proxy, not per-zone comfort attribution.",
                           "Rows overlap across group families; only the four phase rows form a partition.",
                           "Logged occupancy is reward occupancy, not a guaranteed reconstruction of policy num_occupants."])
    (args.output_dir / "input_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(table.to_string(index=False))
    print(json.dumps({a["scenario"]: {k: v for k, v in a.items() if k not in ("source_files", "time_fields")}
                      for a in audits}, indent=2))


if __name__ == "__main__":
    main()

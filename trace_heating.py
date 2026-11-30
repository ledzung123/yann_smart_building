"""Trace an unchanged reference policy at its coil/solver boundary on development data.

python trace_heating.py --steps 720 --max-wall-seconds 300
All reward/occupancy reads are passive intercepts of existing calls.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from smart_buildings import evaluate as ev
from smart_buildings.smart_control.simulator import constants
from evaluate_transfer_suite import write_json

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="building_train_1/fairbanks_1")
    parser.add_argument("--steps", type=int, default=720)
    parser.add_argument("--policy", choices=("transfer", "transfer_v4_pressure"), default="transfer")
    parser.add_argument("--reference-results", type=Path, default=ROOT / "results/full_v1_v2")
    parser.add_argument("--max-wall-seconds", type=float, default=300)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/heating_trace")
    args = parser.parse_args()
    plan = json.loads((ROOT / "experiments/evaluation_split.json").read_text())
    if args.scenario.split("/")[0] not in plan["development_buildings"]:
        parser.error("Detailed diagnosis is restricted to development buildings")
    if not 1 <= args.steps <= 2016 or args.max_wall_seconds <= 0:
        parser.error("Use 1..2016 steps and a positive wall-time budget")
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error("Use a fresh output directory; do not overwrite a trace")
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    policy_file = ROOT / "smart_buildings/baselines/transfer_policy.py"
    policy_hash = sha(policy_file)
    config = ROOT / "smart_buildings/training_scenarios" / args.scenario / "config.gin"
    reference_dir = args.reference_results.resolve() / args.scenario / args.policy
    reference_path = reference_dir / "timeseries.csv"
    guarded = {config, policy_file, Path(__file__).resolve(),
               ROOT / "smart_buildings/evaluate.py"}
    if args.policy == "transfer_v4_pressure":
        manifest = json.loads((reference_dir / "manifest.json").read_text())
        for relative, expected_hash in manifest["source_hashes"].items():
            relative_path = Path(relative.replace("\\", "/"))
            if ("smart_control" in relative_path.parts or
                    relative_path.name in ("transfer_policy.py", "transfer_policy_v3.py", "transfer_policy_v4.py")):
                source = ROOT / relative_path
                if sha(source) != expected_hash:
                    raise ValueError(f"Reference source mismatch: {relative}")
                guarded.add(source)
    source_hashes = {str(p.relative_to(ROOT)): sha(p) for p in guarded}
    reference = pd.read_csv(reference_path, nrows=args.steps)
    if len(reference) != args.steps:
        raise ValueError("Reference rollout is too short")
    env = ev.load_hybrid_environment(config)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    sim = env.building.simulator
    hvac = sim._hvac
    tracker = ev.SimulationTracker(env, capture_snapshots=False)
    meta = ev.create_building_meta_data(env, config.parent)
    policy = ev.POLICY_MAP[args.policy](meta, env.action_spec())
    latest, coils, captured = {}, {}, []
    original_reward = env.get_reward_info_and_response

    def observe_reward():
        info, response = original_reward()
        latest["info"], latest["response"] = info, response
        return info, response

    env.get_reward_info_and_response = observe_reward

    def wrap_coil(vav_id, original):
        def measured(supply_air_temp, input_water_temp):
            value = original(supply_air_temp, input_water_temp)
            coils[vav_id] = (supply_air_temp, input_water_temp, value)
            return value
        return measured

    for vav_id, vav in hvac.vavs.items():
        vav.compute_reheat_energy_rate = wrap_coil(vav_id, vav.compute_reheat_energy_rate)
    original_solver = sim.finite_differences_timestep

    def observe_solver(*positional, **keywords):
        # Called after the simulator updates settings, caps airflow, calculates
        # true per-AHU supply, and computes each coil's heat, before integration.
        for vav_id, vav in hvac.vavs.items():
            inlet, water, reheat = coils[vav_id]
            zone = hvac._vav_id_to_zones[vav_id][0]
            flow = vav.flow_rate_demand
            air_capacity = flow * constants.AIR_DENSITY * constants.AIR_HEAT_CAPACITY
            water_capacity = (vav._reheat_flow_rate() * constants.WATER_DENSITY
                              * constants.WATER_HEAT_CAPACITY)
            raw_effect = min(1.0, water_capacity / air_capacity) if air_capacity > 0 else 0.0
            raw_discharge = inlet + raw_effect * (water - inlet)
            discharge = inlet + reheat / air_capacity if air_capacity > 0 else inlet
            low, high = hvac.schedule.get_temperature_window(sim._current_timestamp)
            ahu = vav.air_handler
            captured.append({"step": len(tracker.rewards) + 1,
                "sensor_timestamp": sim._current_timestamp.isoformat(),
                "zone_id": zone, "vav_id": vav_id, "ahu_id": ahu.device_id(),
                "zone_temp_k": vav.zone_air_temperature, "heating_setpoint_k": low,
                "cooling_setpoint_k": high, "damper_command": vav.damper_command,
                "damper_actual": vav.damper_setting, "reheat_command": vav.reheat_valve_command,
                "reheat_actual": vav.reheat_valve_setting, "airflow_m3_s": flow,
                "unrestricted_airflow_m3_s": vav.unrestricted_flow_rate_demand,
                "airflow_allocation_ratio": vav._supply_air_flow_ratio,
                "ahu_pressure_pa": ahu.supply_air_static_pressure_sensor,
                "ahu_run": int(ahu.run_command), "ahu_air_target_k": ahu.supply_air_temperature_setpoint,
                "ahu_recirculation": ahu._recirculation,
                "coil_air_in_k": inlet, "coil_air_out_k": discharge,
                "coil_discharge_limit_k": vav._max_discharge_air_temperature,
                "uncapped_discharge_k": raw_discharge,
                "discharge_limit_binding": bool(raw_discharge > vav._max_discharge_air_temperature + 1e-6),
                "water_in_k": water, "water_target_k": hvac.hot_water_system.supply_water_temperature_setpoint,
                "pump_pressure_bar": hvac.hot_water_system.differential_pressure_setpoint,
                "waterflow_m3_s": vav._reheat_flow_rate(), "coil_heat_w": reheat,
                "air_heat_at_sensed_temp_w": air_capacity * (inlet - vav.zone_air_temperature),
                "net_heat_at_sensed_temp_w": air_capacity * (inlet - vav.zone_air_temperature) + reheat})
        return original_solver(*positional, **keywords)

    sim.finite_differences_timestep = observe_solver
    tracker.reset()
    trace_path = out / "zone_trace.csv"
    max_diff = 0.0
    writer = None
    budget_exceeded = False
    try:
        with trace_path.open("w", newline="", encoding="utf-8") as stream:
            for step in range(args.steps):
                if time.perf_counter() - started > args.max_wall_seconds:
                    budget_exceeded = True
                    break
                coils.clear()
                captured.clear()
                action = ev.validate_action(policy.get_action(tracker.last_obs), env.action_spec())
                _, _, terminated, truncated, _ = tracker.step(action)
                if len(captured) != len(hvac.vavs):
                    raise ValueError("Expected one captured coil/solver sample per zone and step")
                expected = reference.iloc[step]
                assert tracker.timestamps[-1].isoformat() == expected.timestamp
                expected_temps = expected[[f"zone_{i}_temp" for i in range(len(hvac.vavs))]].to_numpy(dtype=float)
                np.testing.assert_allclose(tracker.zone_temps[-1], expected_temps, atol=1e-10, rtol=0)
                np.testing.assert_allclose(tracker.rewards[-1], expected.reward, atol=1e-10, rtol=0)
                np.testing.assert_allclose(tracker.occupancy[-1], expected.occupancy, atol=0, rtol=0)
                max_diff = max(max_diff, abs(tracker.rewards[-1] - expected.reward),
                               float(np.max(np.abs(np.asarray(tracker.zone_temps[-1]) - expected_temps))))
                reward_info = latest["info"]
                for row in captured:
                    z = reward_info.zone_reward_infos[row["zone_id"]]
                    row.update(reward_timestamp=tracker.timestamps[-1].isoformat(),
                               reward_zone_occupancy=z.average_occupancy,
                               reward_zone_temp_k=z.zone_air_temperature)
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                if (step + 1) % 144 == 0 or step == 0 or step + 1 == args.steps:
                    stream.flush()
                    write_json(out / "status.json", {"status": "running", "steps": step + 1,
                        "expected_steps": args.steps, "elapsed_seconds": time.perf_counter() - started})
                    print(f"Trace {step + 1}/{args.steps}; reference matches", flush=True)
                if terminated or truncated:
                    break
        ev.save_data(tracker, out, args.policy)
        table = pd.read_csv(trace_path)
        occupied = table.reward_zone_occupancy > 0
        cold = table.zone_temp_k < table.heating_setpoint_k
        chosen = table.loc[occupied & cold]
        hot = table.loc[occupied & (table.zone_temp_k > table.cooling_setpoint_k)]
        summary = {"scenario": args.scenario, "policy": args.policy, "steps": len(tracker.rewards),
            "requested_steps": args.steps, "budget_exceeded": budget_exceeded,
            "wall_seconds": time.perf_counter() - started,
            "occupied_building_steps": int(sum(x > 0 for x in tracker.occupancy)),
            "cold_occupied_zone_samples": len(chosen),
            "hot_occupied_zone_samples": len(hot),
            "source_hashes": source_hashes,
            "max_reference_difference": max_diff,
            "policy_sha256": policy_hash, "trace_script_sha256": sha(Path(__file__)),
            "reference_sha256": sha(reference_path),
            "time_alignment": "Sensor/coil values are pre-solver; occupancy and reward temperature are from the existing post-step reward call.",
            "net_heat_caveat": "Net heat uses start-of-step sensed temperature; the implicit solver settles actual air heat against end-of-step temperature."}
        if not chosen.empty:
            summary.update({
                "cold_occupied_damper_full_fraction": float((chosen.damper_actual >= 0.999).mean()),
                "cold_occupied_reheat_full_fraction": float((chosen.reheat_actual >= 0.999).mean()),
                "cold_occupied_discharge_cap_fraction": float(chosen.discharge_limit_binding.mean()),
                "cold_occupied_airflow_capped_fraction": float((chosen.airflow_allocation_ratio < 0.999).mean()),
                "cold_occupied_mean_discharge_c": float(chosen.coil_air_out_k.mean() - 273.15),
                "cold_occupied_mean_air_in_c": float(chosen.coil_air_in_k.mean() - 273.15),
                "cold_occupied_mean_water_c": float(chosen.water_in_k.mean() - 273.15),
                "cold_occupied_mean_water_target_c": float(chosen.water_target_k.mean() - 273.15),
                "cold_occupied_mean_airflow_m3_s": float(chosen.airflow_m3_s.mean()),
                "cold_occupied_mean_heat_w": float(chosen.net_heat_at_sensed_temp_w.mean()),
                "cold_occupied_negative_heat_fraction": float((chosen.net_heat_at_sensed_temp_w < 0).mean()),
                "cold_occupied_water_below_target_2k_fraction": float((chosen.water_target_k - chosen.water_in_k > 2).mean()),
                "cold_occupied_mean_pressure_pa": float(chosen.ahu_pressure_pa.mean()),
                "cold_occupied_mean_pump_bar": float(chosen.pump_pressure_bar.mean())})
        if not hot.empty:
            summary.update({
                "hot_occupied_mean_air_in_c": float(hot.coil_air_in_k.mean() - 273.15),
                "hot_occupied_mean_airflow_m3_s": float(hot.airflow_m3_s.mean()),
                "hot_occupied_mean_heat_w": float(hot.net_heat_at_sensed_temp_w.mean()),
                "hot_occupied_positive_heat_fraction": float((hot.net_heat_at_sensed_temp_w > 0).mean()),
                "hot_occupied_airflow_capped_fraction": float((hot.airflow_allocation_ratio < 0.999).mean()),
                "hot_occupied_damper_full_fraction": float((hot.damper_actual >= 0.999).mean())})
        for relative, expected_hash in source_hashes.items():
            assert sha(ROOT / relative) == expected_hash, f"Source changed during trace: {relative}"
        write_json(out / "summary.json", summary)
        write_json(out / "status.json", {"status": "complete" if len(tracker.rewards) == args.steps else "partial",
            "steps": len(tracker.rewards), "expected_steps": args.steps,
            "elapsed_seconds": summary["wall_seconds"], "reference_matches": True})
        print(json.dumps(summary, indent=2), flush=True)
    except Exception as error:
        write_json(out / "status.json", {"status": "failed", "error": str(error),
                                          "steps": len(tracker.rewards)})
        raise
    finally:
        env.close()


if __name__ == "__main__":
    main()

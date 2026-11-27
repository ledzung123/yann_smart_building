"""Resumable V1/V2 evaluation with passive zone diagnostics and source hashes.

python evaluate_transfer_suite.py --results-dir results/full_v1_v2 --workers 2
Completion is per rollout, not a checkpoint of simulator state within a rollout.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
POLICIES = ("transfer_v1", "transfer")


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def complete(folder, steps, signature):
    marker = folder / "complete.json"
    if not marker.exists():
        return False
    data = json.loads(marker.read_text(encoding="utf-8"))
    return (data.get("steps") == steps and data.get("signature") == signature
            and all((folder / name).exists() for name in
                    ("summary.json", "timeseries.csv", "reward_components.csv",
                     "ahu_log.csv", "zone_diagnostics.csv")))


def run_worker(args):
    # Each rollout gets its own process: Gin and RNG state cannot leak across jobs.
    import numpy as np
    import pandas as pd
    from smart_buildings import evaluate as ev

    config = ROOT / args.worker_config
    scenario = args.results_dir / config.parent.parent.name / config.parent.name
    folder = scenario / args.worker_policy
    folder.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    env = ev.load_hybrid_environment(config)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    tracker = ev.SimulationTracker(env, capture_snapshots=False)
    metadata = ev.create_building_meta_data(env, config.parent)
    policy = ev.initialize_policy(ev.POLICY_MAP[args.worker_policy], metadata, env.action_spec())

    # Observe calls the tracker/environment already make. Never request reward
    # info again: occupancy queries can otherwise consume random draws.
    latest = {}
    original = env.get_reward_info_and_response

    def observe_reward():
        info, response = original()
        latest["info"], latest["response"] = info, response
        return info, response

    env.get_reward_info_and_response = observe_reward
    tracker.reset()
    zones = {}
    policy_seconds = simulation_seconds = 0.0
    reward_fn = env.reward_function
    weight_sum = tracker.productivity_weight + tracker.energy_weight + tracker.carbon_weight
    for step in range(args.steps):
        tick = time.perf_counter()
        action = ev.validate_action(ev.get_policy_action(policy, tracker.last_obs), env.action_spec())
        policy_seconds += time.perf_counter() - tick
        tick = time.perf_counter()
        _, _, terminated, truncated, _ = tracker.step(action)
        simulation_seconds += time.perf_counter() - tick
        info, response = latest["info"], latest["response"]
        dt = reward_fn._get_delta_time_sec(info)
        total_people = sum(z.average_occupancy for z in info.zone_reward_infos.values())
        denominator = ((reward_fn._max_productivity_personhour_usd
                        - reward_fn._min_productivity_personhour_usd)
                       * total_people * dt / 3600)
        comfort_sum = 0.0
        for zid, z in info.zone_reward_infos.items():
            row = zones.setdefault(zid, {"zone_id": zid, "steps": 0, "temperature_sum_k": 0.0,
                "min_temperature_k": float("inf"), "max_temperature_k": -float("inf"),
                "occupied_steps": 0, "person_minutes": 0.0,
                "outside_band_person_minutes": 0.0, "deviation_person_k_minutes": 0.0,
                "max_deviation_k": 0.0, "comfort_loss": 0.0})
            temp = z.zone_air_temperature
            deviation = max(z.heating_setpoint_temperature - temp,
                            temp - z.cooling_setpoint_temperature, 0.0)
            productivity = reward_fn._get_zone_productivity_reward(
                z.heating_setpoint_temperature, z.cooling_setpoint_temperature,
                temp, dt, z.average_occupancy)
            maximum = reward_fn._max_productivity_personhour_usd * z.average_occupancy * dt / 3600
            contribution = ((maximum - productivity) / denominator
                            * tracker.productivity_weight / weight_sum if denominator > 0 else 0.0)
            comfort_sum += contribution
            row["steps"] += 1
            row["temperature_sum_k"] += temp
            row["min_temperature_k"] = min(row["min_temperature_k"], temp)
            row["max_temperature_k"] = max(row["max_temperature_k"], temp)
            row["occupied_steps"] += int(z.average_occupancy > 0)
            minutes = z.average_occupancy * dt / 60
            row["person_minutes"] += minutes
            row["outside_band_person_minutes"] += minutes * (deviation > 0)
            row["deviation_person_k_minutes"] += minutes * deviation
            row["max_deviation_k"] = max(row["max_deviation_k"], deviation)
            row["comfort_loss"] += contribution
        expected = -response.normalized_productivity_regret * tracker.productivity_weight / weight_sum
        if not np.isclose(comfort_sum, expected, rtol=1e-6, atol=1e-7):
            raise ValueError(f"Zone comfort decomposition mismatch at step {step}: {comfort_sum} vs {expected}")
        if (step + 1) % 144 == 0 or step == 0 or terminated or truncated or step + 1 == args.steps:
            write_json(folder / "progress.json", {"status": "running", "pid": os.getpid(),
                "steps_done": step + 1, "steps_expected": args.steps, "updated_utc": now(),
                "elapsed_seconds": time.perf_counter() - started,
                "reward_so_far": float(sum(tracker.rewards))})
            print(f"{args.worker_policy} {config.parent.parent.name}/{config.parent.name}: "
                  f"{step + 1}/{args.steps}", flush=True)
        if terminated or truncated:
            break
    if len(tracker.rewards) != args.steps:
        raise ValueError(f"Short episode: {len(tracker.rewards)}/{args.steps}")
    summary = ev.save_data(tracker, scenario, args.worker_policy)
    for row in zones.values():
        row["mean_temperature_c"] = row.pop("temperature_sum_k") / row["steps"] - 273.15
        row["outside_band_occupancy_fraction"] = (row["outside_band_person_minutes"]
                                                  / row["person_minutes"] if row["person_minutes"] else None)
    pd.DataFrame(zones.values()).sort_values("comfort_loss", ascending=False).to_csv(
        folder / "zone_diagnostics.csv", index=False)
    series = pd.read_csv(folder / "timeseries.csv", usecols=["timestamp", "occupancy"])
    summary.update({"seconds_per_step": simulation_seconds / args.steps,
        "policy_and_validation_seconds_per_step": policy_seconds / args.steps,
        "wall_seconds": time.perf_counter() - started,
        "zone_comfort_loss": sum(z["comfort_loss"] for z in zones.values()),
        "signature": args.signature,
        "timestamp_occupancy_sha256": hashlib.sha256(series.to_csv(index=False).encode()).hexdigest()})
    write_json(folder / "summary.json", summary)
    write_json(folder / "complete.json", {"steps": args.steps, "signature": args.signature,
                                          "finished_utc": now()})
    write_json(folder / "progress.json", {"status": "complete", "steps_done": args.steps,
                                          "updated_utc": now(), "wall_seconds": summary["wall_seconds"]})


def report(root, manifest):
    import numpy as np
    import pandas as pd

    rows, zone_tables = [], []
    for job in manifest["jobs"]:
        folder = root / job["scenario"] / job["policy"]
        if not complete(folder, manifest["steps"], manifest["signature"]):
            continue
        s = json.loads((folder / "summary.json").read_text())
        rc = pd.read_csv(folder / "reward_components.csv")
        times = pd.read_csv(folder / "timeseries.csv")
        if len(times) != manifest["steps"] or len(rc) != manifest["steps"]:
            raise ValueError(f"Invalid result length: {folder}")
        for column in ("timestamp",):
            if not times[column].equals(rc[column]):
                raise ValueError(f"Timestamp mismatch: {folder}")
        weights = s["productivity_weight"] + s["energy_weight"] + s["carbon_weight"]
        comfort = -s["productivity_weight"] * rc.normalized_productivity_regret.sum() / weights
        energy = s["energy_weight"] * rc.normalized_energy_cost.sum() / weights
        carbon = s["carbon_weight"] * rc.normalized_carbon_emission.sum() / weights
        np.testing.assert_allclose(comfort + energy + carbon, -s["total_reward"], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(comfort, s["zone_comfort_loss"], rtol=1e-5, atol=1e-5)
        rows.append({"scenario": job["scenario"], "policy": job["policy"], "steps": s["total_steps"],
            "total_reward": s["total_reward"], "mean_loss": -s["total_reward"] / s["total_steps"],
            "comfort_loss": comfort, "energy_loss": energy, "carbon_loss": carbon,
            "energy_cost_usd": float((rc.electricity_energy_cost + rc.natural_gas_energy_cost).sum()),
            "carbon_kg": float(rc.carbon_emitted.sum()),
            "policy_and_validation_seconds_per_step": s["policy_and_validation_seconds_per_step"],
            "wall_seconds": s["wall_seconds"],
            "timestamp_occupancy_sha256": s["timestamp_occupancy_sha256"]})
        z = pd.read_csv(folder / "zone_diagnostics.csv")
        z.insert(0, "policy", job["policy"])
        z.insert(0, "scenario", job["scenario"])
        zone_tables.append(z)
    table = pd.DataFrame(rows)
    pairs = []
    if rows:
        table.to_csv(root / "scenario_metrics.csv", index=False)
        pd.concat(zone_tables).to_csv(root / "zone_metrics.csv", index=False)
        for scenario, group in table.groupby("scenario"):
            indexed = group.set_index("policy")
            if not all(p in indexed.index for p in POLICIES):
                continue
            a, b = (indexed.loc[p] for p in POLICIES)
            if a.timestamp_occupancy_sha256 != b.timestamp_occupancy_sha256:
                raise ValueError(f"V1/V2 occupancy or timestamps differ: {scenario}")
            pairs.append({"scenario": scenario, "v1_mean_loss": a.mean_loss,
                "v2_mean_loss": b.mean_loss, "v2_minus_v1": b.mean_loss - a.mean_loss,
                "comfort_delta": b.comfort_loss - a.comfort_loss,
                "energy_delta": b.energy_loss - a.energy_loss,
                "carbon_delta": b.carbon_loss - a.carbon_loss})
        if pairs:
            pd.DataFrame(pairs).sort_values("v2_minus_v1").to_csv(root / "paired_comparison.csv", index=False)
    totals = {}
    for p in POLICIES:
        selected = [r for r in rows if r["policy"] == p]
        totals[p] = {"completed_scenarios": len(selected),
            "mean_loss_on_completed_scenarios": (sum(r["mean_loss"] for r in selected) / len(selected)
                                                   if selected else None),
            "full_train_local_score": (sum(r["mean_loss"] for r in selected) / 30
                                        if len(selected) == 30 and manifest["steps"] == 8640 else None)}
    status = {"updated_utc": now(), "completed_rollouts": len(rows),
        "expected_rollouts": len(manifest["jobs"]), "paired_scenarios": len(pairs),
        "status": "complete" if len(rows) == len(manifest["jobs"]) else "in_progress",
        "steps_per_rollout": manifest["steps"], "policies": totals}
    write_json(root / "suite_status.json", status)
    text = ["# Báo cáo bước 3: đánh giá TransferPolicy V1/V2", "",
        f"Cập nhật UTC: {status['updated_utc']}", "",
        f"Trạng thái: **{status['status']}**. Hoàn tất {len(rows)}/{len(manifest['jobs'])} lượt; "
        f"{len(pairs)} scenario đã có đủ cặp V1/V2. Mỗi lượt: {manifest['steps']} bước.", "",
        "Điểm trên tập con chưa hoàn tất chỉ dùng theo dõi, không phải kết luận đủ tập train.", "",
        "| Policy | Scenario hoàn tất | Mean loss trên phần đã xong | Điểm local đủ 30 scenario × 8640 bước |",
        "| --- | ---: | ---: | ---: |"]
    for p, values in totals.items():
        text.append(f"| {p} | {values['completed_scenarios']} | "
                    f"{values['mean_loss_on_completed_scenarios']} | {values['full_train_local_score']} |")
    text.extend(["", "Xem scenario_metrics.csv, paired_comparison.csv và zone_metrics.csv trong thư mục kết quả.",
        "Delta âm trong paired_comparison nghĩa là V2 giảm loss so với V1.",
        "Comfort được phân rã theo zone từ đúng reward info đã được evaluator sử dụng; "
        "energy/carbon giữ ở cấp tòa nhà, không tự chia cho phòng.", ""])
    (root / "report.md").write_text("\n".join(text), encoding="utf-8")
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--buildings", nargs="*")
    parser.add_argument("--weathers", nargs="*")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--worker-config")
    parser.add_argument("--worker-policy", choices=POLICIES)
    parser.add_argument("--signature")
    args = parser.parse_args()
    args.results_dir = args.results_dir.resolve()
    if args.steps < 1 or args.workers < 1:
        parser.error("steps and workers must be positive")
    if args.worker_config:
        run_worker(args)
        return
    manifest_path = args.results_dir / "run_manifest.json"
    if args.report_only:
        print(json.dumps(report(args.results_dir, json.loads(manifest_path.read_text())), indent=2))
        return
    configs = sorted((ROOT / "smart_buildings/training_scenarios").glob("*/*/config.gin"))
    configs = [p for p in configs if (not args.buildings or p.parent.parent.name in args.buildings)
               and (not args.weathers or p.parent.name in args.weathers)]
    if not configs:
        parser.error("No scenarios matched")
    sources = sorted((ROOT / "smart_buildings").rglob("*.py")) + [Path(__file__).resolve()]
    signature_data = {"steps": args.steps, "python": sys.version,
        "source_hashes": {str(p.relative_to(ROOT)): digest(p) for p in sources},
        "config_hashes": {str(p.relative_to(ROOT)): digest(p) for p in configs},
        "dependencies": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}}
    signature = hashlib.sha256(json.dumps(signature_data, sort_keys=True).encode()).hexdigest()
    jobs = [{"scenario": f"{p.parent.parent.name}/{p.parent.name}", "config": str(p.relative_to(ROOT)),
             "policy": policy} for p in configs for policy in POLICIES]
    manifest = {**signature_data, "signature": signature, "created_utc": now(), "jobs": jobs,
        "note": "Input weather/building data must remain unchanged. Source/config hashes are recorded."}
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old["signature"] != signature:
            raise ValueError("Source/config/dependencies/horizon changed; use a fresh results directory")
        manifest = old
    else:
        write_json(manifest_path, manifest)

    def launch(job):
        folder = args.results_dir / job["scenario"] / job["policy"]
        if complete(folder, args.steps, signature):
            return job, 0
        folder.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--results-dir", str(args.results_dir),
            "--steps", str(args.steps), "--worker-config", job["config"],
            "--worker-policy", job["policy"], "--signature", signature]
        environment = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        write_json(folder / "progress.json", {"status": "starting", "steps_done": 0, "updated_utc": now()})
        with (folder / "run.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=environment)
        if result.returncode:
            write_json(folder / "progress.json", {"status": "failed", "exit_code": result.returncode,
                                                  "updated_utc": now()})
        return job, result.returncode

    failures = []
    print(f"Starting {len(jobs)} rollouts, {args.steps} steps each, workers={args.workers}", flush=True)
    report(args.results_dir, manifest)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(launch, job) for job in jobs]
        for future in as_completed(futures):
            job, code = future.result()
            if code:
                failures.append(job)
            status = report(args.results_dir, manifest)
            print(f"{job['scenario']} {job['policy']}: exit={code}; "
                  f"completed={status['completed_rollouts']}/{len(jobs)}", flush=True)
    write_json(args.results_dir / "failures.json", failures)
    if failures:
        raise SystemExit(f"{len(failures)} rollouts failed; inspect individual run.log files")


if __name__ == "__main__":
    main()

"""Bounded development screening; reuse cached V2 or V3 as baseline.

Run each case in a separate process, then compare without another simulation:
  python screen_policy.py --scenario building_train_1/fairbanks_1
  python screen_policy.py --scenario building_train_1/phoenix_5
  python screen_policy.py --compare-only
V4 comparison (supply the same baseline options for each run and comparison):
  --policy transfer_v4 --baseline-policy transfer_v3
  --baseline-results results/v3_heating_airflow_05 --output-dir results/v4_ahu_screen
Use a fresh --output-dir for every experiment. Validation requires the explicit
--stage validation flag; --stage confirmation runs the frozen building 4 cases.
V4 pressure-only may also use validation/confirmation with an explicit cached V3 baseline
and a fresh output directory. These stages never tune policy parameters.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from smart_buildings import evaluate as ev

ROOT = Path(__file__).resolve().parent


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def hashes(paths):
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def stage_scenarios(args, plan):
    if args.stage == "screening":
        scenarios = plan["screening"]["scenarios"]
    else:
        key = "first_gate" if args.stage == "validation" else "confirmation_scenarios"
        scenarios = plan["validation"][key]
    if args.compare_scenarios:
        if not set(args.compare_scenarios).issubset(scenarios):
            raise ValueError("Comparison subset must stay within the frozen stage")
        return list(dict.fromkeys(args.compare_scenarios))
    return scenarios


def compare(args, plan):
    rows = []
    scenarios = stage_scenarios(args, plan)
    baseline_root = (args.baseline_results or
                     (ROOT / plan["screening"]["baseline_results"]
                      if args.stage == "screening" else args.output_dir))
    for scenario in scenarios:
        reference = None
        reference_manifest = None
        for policy, root in ((args.baseline_policy, baseline_root),
                             (args.policy, args.output_dir)):
            folder = root / scenario / policy
            summary = json.loads((folder / "summary.json").read_text())
            times = pd.read_csv(folder / "timeseries.csv", nrows=args.steps)
            components = pd.read_csv(folder / "reward_components.csv", nrows=args.steps)
            if len(times) != args.steps or len(components) != args.steps:
                raise ValueError(f"Incomplete prefix: {folder}")
            if policy != args.baseline_policy or args.stage != "screening":
                progress = json.loads((folder / "progress.json").read_text())
                if progress["status"] != "complete" or summary["total_steps"] != args.steps:
                    raise ValueError(f"Candidate not complete: {folder}")
                manifest = json.loads((folder / "manifest.json").read_text())
                if args.stage != "screening":
                    if manifest.get("stage") != args.stage:
                        raise ValueError(f"Wrong evaluation stage: {folder}")
                    if (args.baseline_results is None and reference_manifest is not None
                            and manifest["source_hashes"] != reference_manifest):
                        raise ValueError(f"Sources/config differ between paired runs: {folder}")
                    reference_manifest = manifest["source_hashes"]
            if reference is not None:
                pd.testing.assert_series_equal(times.timestamp, reference.timestamp)
                np.testing.assert_array_equal(times.occupancy, reference.occupancy)
            reference = times
            if not (times.occupancy > 0).any():
                raise ValueError("No occupied steps in screening")
            comfort = -summary["productivity_weight"] * components.normalized_productivity_regret.sum()
            energy = summary["energy_weight"] * components.normalized_energy_cost.sum()
            carbon = summary["carbon_weight"] * components.normalized_carbon_emission.sum()
            loss = -times.reward.sum()
            np.testing.assert_allclose(loss, comfort + energy + carbon, rtol=1e-4, atol=1e-4)
            ahus = pd.read_csv(folder / "ahu_log.csv", nrows=args.steps)
            if len(ahus) != args.steps:
                raise ValueError(f"Incomplete AHU log: {folder}")
            switches = int(ahus.filter(like="ahu_run_cmds_").diff().abs().fillna(0).to_numpy().sum())
            rows.append(dict(scenario=scenario, policy=policy, steps=args.steps,
                             occupied_steps=int((times.occupancy > 0).sum()),
                             mean_loss=float(loss / args.steps), comfort_loss=float(comfort),
                             energy_loss=float(energy), carbon_loss=float(carbon), ahu_switches=switches))
        if args.stage == "screening" or args.baseline_results is not None:
            baseline_manifest_path = baseline_root / scenario / args.baseline_policy / "manifest.json"
            if args.baseline_results is not None and not baseline_manifest_path.exists():
                raise ValueError(f"Cached baseline manifest missing: {baseline_manifest_path}")
            if baseline_manifest_path.exists():
                cached = json.loads(baseline_manifest_path.read_text())["source_hashes"]
                candidate = json.loads((args.output_dir / scenario / args.policy / "manifest.json").read_text())["source_hashes"]
                candidate = {k.replace("\\", "/"): v for k, v in candidate.items()}
                for key, expected in cached.items():
                    path = key.replace("\\", "/")
                    if (path.startswith("smart_buildings/smart_control/") or path.endswith("config.gin")
                        or path in ("smart_buildings/baselines/transfer_policy.py",
                                    "smart_buildings/baselines/transfer_policy_v3.py",
                                    "smart_buildings/baselines/transfer_policy_v4.py")):
                        if candidate.get(path) != expected:
                            raise ValueError(f"Cached baseline physics/policy/config mismatch: {path}")
    table = pd.DataFrame(rows)
    table.to_csv(args.output_dir / "comparison.csv", index=False)
    write(args.output_dir / "comparison.json", rows)
    print(table.to_string(index=False), flush=True)


def run(args, plan):
    scenarios = stage_scenarios(args, plan)
    if args.scenario not in scenarios:
        raise ValueError(f"Scenario not allowed for frozen {args.stage} stage")
    folder = args.output_dir / args.scenario / args.policy
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise ValueError("Use a fresh output directory; existing runs are never overwritten")
    config = ROOT / "smart_buildings/training_scenarios" / args.scenario / "config.gin"
    sources = list((ROOT / "smart_buildings").rglob("*.py"))
    sources += [ROOT / "screen_policy.py", ROOT / "experiments/evaluation_split.json", config]
    provenance = hashes(sources)
    write(folder / "manifest.json", dict(policy=args.policy, scenario=args.scenario, stage=args.stage,
                                         baseline_policy=args.baseline_policy,
                                         baseline_results=str(args.baseline_results) if args.baseline_results else None,
                                         steps=args.steps, max_wall_seconds=args.max_wall_seconds,
                                         source_hashes=provenance))
    started = time.perf_counter()
    write(folder / "progress.json", dict(status="initializing", steps=0, target=args.steps))
    try:
        env = ev.load_hybrid_environment(config)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        tracker = ev.SimulationTracker(env, capture_snapshots=False)
        meta = ev.create_building_meta_data(env, config.parent)
        policy = ev.POLICY_MAP[args.policy](meta, env.action_spec())
        tracker.reset()
        obs = tracker.last_obs
        policy_seconds = 0.0
        for step in range(1, args.steps + 1):
            if time.perf_counter() - started > args.max_wall_seconds:
                raise TimeoutError("Screening wall-time budget exceeded; no complete result saved")
            tick = time.perf_counter()
            raw = policy.get_action(obs)
            policy_seconds += time.perf_counter() - tick
            action = ev.validate_action(raw, env.action_spec())
            if not np.isfinite(action["continuous_action"]).all():
                raise ValueError("Non-finite action")
            obs, _, terminated, truncated, _ = tracker.step(action)
            if step == 24 or step % 144 == 0 or step == args.steps:
                progress = dict(status="running", steps=step, target=args.steps,
                                elapsed_seconds=time.perf_counter() - started)
                write(folder / "progress.json", progress)
                print(json.dumps(progress), flush=True)
            if (terminated or truncated) and step < args.steps:
                raise ValueError("Episode ended before requested horizon")
        summary = ev.save_data(tracker, folder.parent, args.policy)
        summary.update(wall_seconds=time.perf_counter() - started,
                       policy_seconds=policy_seconds, policy_ms_per_action=1000 * policy_seconds / args.steps)
        if hashes(sources) != provenance:
            raise ValueError("Source changed during run")
        write(folder / "summary.json", summary)
        write(folder / "progress.json", dict(status="complete", steps=args.steps,
                                               target=args.steps, **{k: summary[k] for k in
                                               ("wall_seconds", "policy_seconds", "policy_ms_per_action")}))
        print(json.dumps(summary), flush=True)
    except Exception as exc:
        write(folder / "progress.json", dict(status="failed", error=repr(exc)))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("screening", "validation", "confirmation"), default="screening")
    parser.add_argument("--scenario", default="building_train_1/fairbanks_1")
    parser.add_argument("--policy", default="transfer_v3", choices=sorted(ev.POLICY_MAP))
    parser.add_argument("--steps", type=int, default=2016)
    parser.add_argument("--max-wall-seconds", type=float, default=1800)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument("--compare-scenarios", nargs="+", help="Compare a subset of the frozen stage without running it")
    parser.add_argument("--baseline-policy", choices=("transfer", "transfer_v3", "transfer_v4_pressure"), default="transfer")
    parser.add_argument("--baseline-results", type=Path)
    args = parser.parse_args()
    if args.compare_scenarios and not args.compare_only:
        parser.error("--compare-scenarios is only for --compare-only")
    if not 1 <= args.steps <= 2016 or args.max_wall_seconds <= 0:
        parser.error("Use 1..2016 steps and a positive time budget")
    if args.stage == "screening" and args.policy == "transfer":
        parser.error("Screening reuses V2; select a candidate policy")
    if args.policy.startswith("transfer_v5") and (args.stage != "screening" or
            args.baseline_policy != "transfer_v4_pressure" or args.baseline_results is None or args.output_dir is None):
        parser.error("V5 currently requires screening, cached V4 pressure baseline and an explicit output directory")
    pressure_validation = args.stage in ("validation", "confirmation") and args.policy == "transfer_v4_pressure"
    if args.stage != "screening" and args.policy not in ("transfer", "transfer_v3") and not pressure_validation:
        parser.error("Validation/confirmation is frozen to V2/V3")
    if args.compare_only and args.policy == args.baseline_policy:
        parser.error("Candidate and baseline must differ")
    if pressure_validation and (args.baseline_policy != "transfer_v3" or args.baseline_results is None
                                or args.output_dir is None):
        parser.error("V4 pressure validation/confirmation requires cached V3 and an explicit fresh output directory")
    if args.stage != "screening" and not pressure_validation and (args.baseline_policy != "transfer" or args.baseline_results is not None):
        parser.error("Existing validation/confirmation gates retain their V2 baseline")
    if args.stage == "screening" and args.baseline_policy == "transfer_v3" and args.baseline_results is None:
        parser.error("Specify the cached V3 baseline directory")
    if args.output_dir is None:
        args.output_dir = ROOT / {
            "screening": ("results/v4_ahu_screen" if args.policy == "transfer_v4"
                          else "results/v3_heating_airflow_05"),
            "validation": "results/v3_validation_building7",
            "confirmation": "results/v3_confirmation_building4",
        }[args.stage]
    args.output_dir = args.output_dir.resolve()
    plan = json.loads((ROOT / "experiments/evaluation_split.json").read_text())
    if args.compare_only:
        compare(args, plan)
    else:
        run(args, plan)


if __name__ == "__main__":
    main()

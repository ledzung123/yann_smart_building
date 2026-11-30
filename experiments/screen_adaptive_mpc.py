"""Bounded, gated closed-loop checks against frozen cached references."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.check_thermal_model import digest
from smart_buildings.baselines.adaptive_mpc_policy import AdaptiveMPCPolicy, V5_PARAMETERS
from smart_buildings.baselines.transfer_policy_v5 import TransferPolicyV5Tuned
from smart_buildings.baselines.paper_v1r_policy import PaperV1RPolicy
from smart_buildings.baselines.paper_v1r_coupled import PaperV1RCoupledPolicy
from smart_buildings.baselines.paper_v1r_conditional import PaperV1RConditionalPolicy
from smart_buildings.baselines.paper_v1r_adaptive_margin import PaperV1RAdaptiveMarginPolicy, PARAMETERS as MARGIN_PARAMETERS
from smart_buildings.baselines.paper_v1r_sat_refined import PaperV1RRefinedSATPolicy, PARAMETERS as SAT_PARAMETERS


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def loss_metrics(rewards, components):
    # The official normalized productivity REGRET is non-positive.
    result = {"mean_loss": float(-np.mean(rewards)),
              "comfort": float(-components.normalized_productivity_regret.mean()),
              "energy": float(components.normalized_energy_cost.mean()),
              "carbon": float(components.normalized_carbon_emission.mean())}
    np.testing.assert_allclose(result["mean_loss"], .6 * result["comfort"] +
                               .2 * result["energy"] + .2 * result["carbon"], atol=1e-7, rtol=1e-5)
    return result


def check_frozen_prototype(record_path):
    record = json.loads(record_path.read_text(encoding="utf-8-sig"))
    if record.get("status") != "complete" or record.get("gate_passed") is not True:
        raise ValueError("Require completed, passed 720-step development screening")
    protocol = json.loads((record_path.parent / "fairbanks_1/protocol.json").read_text())
    frozen = {key.replace("\\", "/"): value for key, value in protocol["source_hashes"].items()}
    # Runner changes extend measurement only. Controller and fallback stay fixed.
    for relative in ("smart_buildings/baselines/adaptive_thermal_model.py",
                     "smart_buildings/baselines/adaptive_mpc_policy.py",
                     "smart_buildings/baselines/transfer_policy.py",
                     "smart_buildings/baselines/transfer_policy_v3.py",
                     "smart_buildings/baselines/transfer_policy_v4.py",
                     "smart_buildings/baselines/transfer_policy_v5.py"):
        if digest(ROOT / relative) != frozen[relative]:
            raise ValueError(f"Frozen controller/fallback changed: {relative}")
    return digest(record_path)


def check_paper_validation(scenario, steps, baseline_only, baseline_dir, plan, stage="validation"):
    """Freeze v1r after development; require reviewed validation for confirmation."""
    key = "first_gate" if stage == "validation" else "confirmation_scenarios"
    if (scenario not in plan["validation"][key] or
            steps != plan["validation"]["steps"] or baseline_only or baseline_dir is None):
        raise ValueError("Paper validation requires planned case, 2016 steps and cached MPC")
    paths = [ROOT / "results/paper_v1r/step5_long/comparison.json",
             ROOT / "results/paper_v1r/step6_building2/comparison.json"]
    if stage == "confirmation":
        paths.append(ROOT / "results/paper_v1r/step7_validation_building7/comparison.json")
    guarded = {}
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        if (report.get("status") != "complete" or
                not all(report.get(k) is True for k in ("gate_passed", "source_hashes_match"))):
            raise ValueError("Paper validation blocked: development gates incomplete")
        if path.parent.name != "step5_long" and report.get("candidate_unchanged_since_step5") is not True:
            raise ValueError("Paper validation blocked: candidate changed after development")
        if (path.parent.name == "step7_validation_building7" and
                report.get("decision") != "proceed_to_frozen_building4_confirmation"):
            raise ValueError("Paper confirmation blocked: building 7 decision not approved")
        guarded[str(path.relative_to(ROOT))] = digest(path)
    protocols = ("results/paper_v1r/step5_long/fairbanks_1/protocol.json",
                     "results/paper_v1r/step5_long/phoenix_5/protocol.json",
                     "results/paper_v1r/step6_building2/fairbanks_2/protocol.json",
                     "results/paper_v1r/step6_building2/phoenix_6/protocol.json")
    if stage == "confirmation":
        protocols += ("results/paper_v1r/step7_validation_building7/fairbanks_7/protocol.json",
                      "results/paper_v1r/step7_validation_building7/phoenix_3/protocol.json")
    for relative in protocols:
        protocol = json.loads((ROOT / relative).read_text(encoding="utf-8-sig"))
        for name in ("model", "control", "policy"):
            source = f"smart_buildings/baselines/paper_v1r_{name}.py"
            if digest(ROOT / source) != protocol["source_hashes"][source]:
                raise ValueError(f"Paper validation blocked: frozen candidate changed: {source}")
        guarded[relative] = digest(ROOT / relative)
    return guarded


def check_conditional_validation(stage, scenario, steps, baseline_only, baseline_dir):
    """Cold validation first, then hot only after the frozen cold decision passes."""
    cases = {"building_train_7/fairbanks_7": "fairbanks_7", "building_train_7/phoenix_3": "phoenix_3"}
    if stage != "validation" or scenario not in cases or steps != 2016 or baseline_only or baseline_dir is None:
        raise ValueError("Conditional validation requires fixed building7 case, 2016 steps and cached v1r")
    expected_baseline = ROOT / "results/paper_v1r/step7_validation_building7" / cases[scenario]
    if baseline_dir.resolve() != expected_baseline.resolve():
        raise ValueError("Conditional validation requires the exact cached v1r baseline")
    path = ROOT / "results/paper_v1r/conditional_development/comparison.json"
    report = json.loads(path.read_text())
    if (report.get("status") != "complete" or report.get("long_single_case_loss_improvement") is not True or
            report.get("parameters_changed_after_short_screen") is not False or
            report.get("decision") != "small_gain_on_one_long_case_only_not_validated_keep_original_submission"):
        raise ValueError("Conditional development review missing")
    guarded = {str(path.relative_to(ROOT)): digest(path)}
    frozen = report["candidate_source_hashes"]
    for source, expected in frozen.items():
        if digest(ROOT / source) != expected:
            raise ValueError(f"Conditional candidate changed after development: {source}")
        guarded[source] = expected
    long_case = next(c for c in report["cases"] if c["steps"] == 2016)
    for name, key in (("summary.json", "summary_sha256"), ("protocol.json", "protocol_sha256")):
        source = ROOT / long_case["folder"] / name
        if digest(source) != long_case[key]:
            raise ValueError("Conditional long development evidence changed")
        guarded[str(source.relative_to(ROOT))] = digest(source)
    if cases[scenario] == "phoenix_3":
        decision_path = ROOT / "results/paper_v1r/conditional_validation_building7/fairbanks_7/decision.json"
        decision = json.loads(decision_path.read_text())
        if (decision.get("gate_passed") is not True or
                decision.get("candidate_source_hashes") != frozen or
                decision.get("decision") != "proceed_to_fixed_hot_validation"):
            raise ValueError("Conditional hot validation blocked: cold case must improve first")
        summary = decision_path.parent / "summary.json"
        if digest(summary) != decision["summary_sha256"]:
            raise ValueError("Conditional cold validation evidence changed")
        guarded[str(decision_path.relative_to(ROOT))] = digest(decision_path)
        guarded[str(summary.relative_to(ROOT))] = digest(summary)
    return guarded


def check_validation(stage, scenario, steps, variant, baseline_only, baseline_dir, plan):
    """Open only the preregistered validation/confirmation cases after prior gates."""
    if variant == "paper_v1r_sat_refined" and (stage != "development" or steps != 720):
        raise ValueError("SAT refinement requires 720-step development; review gain before validation")
    if variant == "paper_v1r_adaptive_margin" and (stage != "development" or steps != 720):
        raise ValueError("Adaptive margin requires 720-step development; review >=1% mean gain and <=1% worst regression before validation")
    if variant == "paper_v1r_conditional" and stage != "development":
        return check_conditional_validation(stage, scenario, steps, baseline_only, baseline_dir)
    if variant == "paper_v1r_coupled" and stage != "development":
        raise ValueError("Coupled extension is development-only until its gate is reviewed")
    if variant == "paper_v1r" and stage in ("validation", "confirmation"):
        return check_paper_validation(scenario, steps, baseline_only, baseline_dir, plan, stage)
    if stage not in ("validation", "confirmation"):
        allowed = plan["screening"]["scenarios"] + plan["screening"]["additional_development_cases"]
        if scenario not in allowed:
            raise ValueError("Scenario must be in the frozen development plan")
        return {}
    allowed = plan["validation"]["first_gate" if stage == "validation" else "confirmation_scenarios"]
    if (scenario not in allowed or steps != plan["validation"]["steps"]
            or variant != "reference" or baseline_only or baseline_dir is None):
        raise ValueError("Validation/confirmation requires planned case, 2016 steps, frozen reference and cached V5")
    paths = [ROOT / "results/adaptive_mpc/step3_summary.json",
             ROOT / "results/adaptive_mpc/step4_margin_screen/comparison.json"]
    development, ablation = [json.loads(p.read_text(encoding="utf-8-sig")) for p in paths]
    if (development.get("status") != "complete" or
            not all(development.get(k) is True for k in
                    ("primary_2016_gate_passed", "building2_720_gate_passed", "prototype_unchanged")) or
            ablation.get("status") != "complete" or
            ablation.get("decision") != "discard_variant_keep_reference_and_proceed_to_validation"):
        raise ValueError("Validation blocked: development/ablation decisions incomplete")
    if stage == "confirmation":
        path = ROOT / "results/adaptive_mpc/step5_validation_building7/comparison.json"
        validation = json.loads(path.read_text(encoding="utf-8-sig"))
        if (validation.get("status") != "complete" or
                not all(validation.get(k) is True for k in
                        ("gate_passed", "prototype_unchanged", "source_hashes_match")) or
                validation.get("decision") != "proceed_to_frozen_building4_confirmation"):
            raise ValueError("Confirmation blocked: building 7 validation must pass first")
        paths.append(path)
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["development", "validation", "confirmation"], default="development")
    parser.add_argument("--building", choices=["building_train_1", "building_train_2", "building_train_7", "building_train_4"], default="building_train_1")
    parser.add_argument("--case", choices=["fairbanks_1", "phoenix_5", "fairbanks_2", "phoenix_6", "fairbanks_7", "phoenix_3", "fairbanks_4", "phoenix_8"], required=True)
    parser.add_argument("--steps", type=int, default=720)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-wall-seconds", type=float, default=1200)
    parser.add_argument("--baseline-dir", type=Path, help="Completed V5 directory for additional development building")
    parser.add_argument("--baseline-only", action="store_true", help="Collect missing fixed V5 reference on building 2")
    parser.add_argument("--variant", choices=["reference", "paper_v1r", "paper_v1r_coupled", "paper_v1r_conditional", "paper_v1r_adaptive_margin", "paper_v1r_sat_refined"], default="reference")
    parser.add_argument("--frozen-record", type=Path, default=ROOT / "results/adaptive_mpc/step2b_screen_checked/comparison.json")
    args = parser.parse_args()
    if args.baseline_dir is not None:
        args.baseline_dir = args.baseline_dir.resolve()
    if args.output_dir.exists() or not 1 <= args.steps <= 2016:
        parser.error("Use a fresh directory and 1..2016 steps")
    plan = json.loads((ROOT / "experiments/evaluation_split.json").read_text())
    scenario = f"{args.building}/{args.case}"
    conditional = args.variant == "paper_v1r_conditional"
    adaptive = args.variant == "paper_v1r_adaptive_margin"
    refined = args.variant == "paper_v1r_sat_refined"
    coupled = args.variant in ("paper_v1r_coupled", "paper_v1r_conditional")
    extension_variant = coupled or adaptive or refined
    paper = extension_variant or args.variant == "paper_v1r"
    if paper and (args.baseline_only or args.baseline_dir is None):
        parser.error("Paper reconstruction requires explicit cached MPC baseline")
    stage_hashes = check_validation(args.stage, scenario, args.steps, args.variant,
                                    args.baseline_only, args.baseline_dir, plan)
    if args.baseline_only and (args.building != "building_train_2" or args.baseline_dir):
        parser.error("Only collect a missing building 2 baseline; no --baseline-dir")
    if args.building == "building_train_2" and not args.baseline_only and args.baseline_dir is None:
        parser.error("Building 2 candidate requires an explicit completed V5 baseline")
    frozen_sha = check_frozen_prototype(args.frozen_record)
    search = json.loads((ROOT / "results/v5_parameter_search/search_summary.json").read_text())
    selected = search["selected_for_validation"]
    baseline = (None if args.baseline_only else args.baseline_dir or
                ROOT / selected["case_result_roots"][scenario] / scenario / "transfer_v5_tuned")
    if baseline is None:
        manifest = {"source_hashes": {str(p.relative_to(ROOT)): digest(p)
                    for p in (ROOT / "smart_buildings").rglob("*.py")}}
    else:
        manifest_path = baseline / "manifest.json"
        if not manifest_path.exists():
            manifest_path = baseline / "protocol.json"
            saved = json.loads((baseline / "summary.json").read_text())
            expected_mode = "paper_v1r" if extension_variant else "adaptive_mpc" if paper else "v5_baseline"
            assert saved["mode"] == expected_mode and saved["case"] == scenario
            assert saved["steps"] >= args.steps and saved["status"] == "complete"
        manifest = json.loads(manifest_path.read_text())
        if paper and args.stage in ("validation", "confirmation"):
            saved = json.loads((baseline / "summary.json").read_text())
            assert saved["mode"] == ("paper_v1r" if conditional else "adaptive_mpc") and saved["case"] == scenario
            assert saved["status"] == "complete" and saved["steps"] == args.steps
            assert saved["stage"] == args.stage
            assert manifest["case"] == scenario and manifest["steps"] == args.steps
            assert saved["protocol_sha256"] == digest(baseline / "protocol.json")
            assert json.loads((baseline / "status.json").read_text())["status"] == "complete"
        elif args.stage in ("validation", "confirmation"):
            saved = json.loads((baseline / "summary.json").read_text())
            assert manifest["scenario"] == scenario and manifest["steps"] >= args.steps
            assert manifest["policy"] == "transfer_v5_tuned" and manifest["policy_parameters"] == V5_PARAMETERS
            assert saved["total_steps"] >= args.steps
            assert json.loads((baseline / "progress.json").read_text())["status"] == "complete"
    guarded = dict(stage_hashes)
    if extension_variant:
        assert saved["stage"] == args.stage and args.steps in ((720, 2016) if conditional else (720,))
        assert saved["protocol_sha256"] == digest(baseline / "protocol.json")
        assert json.loads((baseline / "status.json").read_text())["status"] == "complete"
        frozen_path = ROOT / "submission/paper_v1r/manifest.json"
        frozen_paper = json.loads(frozen_path.read_text())
        for relative, expected in frozen_paper["source_hashes"].items():
            assert manifest["source_hashes"][relative] == expected
            assert digest(ROOT / relative) == expected, f"Frozen v1r changed: {relative}"
            guarded[relative] = expected
        for path in (baseline / "protocol.json", baseline / "summary.json", frozen_path):
            guarded[str(path.relative_to(ROOT))] = digest(path)
        extension = "sat_refined" if refined else "adaptive_margin" if adaptive else "coupled"
        relative = f"smart_buildings/baselines/paper_v1r_{extension}.py"
        guarded[relative] = digest(ROOT / relative)
        if conditional:
            relative = "smart_buildings/baselines/paper_v1r_conditional.py"
            guarded[relative] = digest(ROOT / relative)
    for relative, expected in manifest["source_hashes"].items():
        path = Path(relative.replace("\\", "/"))
        if "smart_control" in path.parts or path.name == "config.gin" or path.name in (
                "transfer_policy.py", "transfer_policy_v3.py", "transfer_policy_v4.py", "transfer_policy_v5.py"):
            assert digest(ROOT / path) == expected, f"Reference source changed: {relative}"
            guarded[str(path)] = expected
    for path in (Path(__file__), ROOT / "smart_buildings/baselines/adaptive_thermal_model.py",
                 ROOT / "smart_buildings/baselines/adaptive_mpc_policy.py",
                 ROOT / "experiments/evaluation_split.json"):
        guarded[str(path.relative_to(ROOT))] = digest(path)
    config = ROOT / "smart_buildings/training_scenarios" / scenario / "config.gin"
    if paper:
        for name in ("model", "control", "policy"):
            relative = f"smart_buildings/baselines/paper_v1r_{name}.py"
            guarded[relative] = digest(ROOT / relative)
    guarded[str(config.relative_to(ROOT))] = digest(config)
    reference = ref_components = None
    if baseline is not None:
        reference = pd.read_csv(baseline / "timeseries.csv", nrows=args.steps)
        ref_components = pd.read_csv(baseline / "reward_components.csv", nrows=args.steps)
        assert len(reference) == len(ref_components) == args.steps
        if paper and args.stage in ("validation", "confirmation"):
            cached = loss_metrics(reference.reward.to_numpy(), ref_components)
            for key, value in cached.items():
                np.testing.assert_allclose(value, saved["candidate"][key], atol=1e-12, rtol=1e-9)
    out = args.output_dir
    out.mkdir(parents=True)
    write(out / "protocol.json", {"case": scenario, "steps": args.steps, "stage": args.stage,
          "baseline": str(baseline.relative_to(ROOT)) if baseline is not None else None, "source_hashes": guarded,
          "mode": args.variant if paper else "v5_baseline" if args.baseline_only else "adaptive_mpc",
          "v5_parameters": V5_PARAMETERS, "frozen_screen_sha256": frozen_sha,
          "adaptive_margin_parameters": MARGIN_PARAMETERS if adaptive else None,
          "sat_refinement_parameters": SAT_PARAMETERS if refined else None,
          "gate": ("SAT refinement: two hot development cases x720 first; >=1% pair mean loss improvement and neither >1% worse to open cold checks. Then >=1% four-case mean improvement and neither >1% worse before validation. One configuration, no tuning."
                   if refined else "Adaptive cooling margin: four development cases x720; >=1% mean loss improvement, no case >1% worse; at most two candidate configurations, no validation before review."
                   if adaptive else "Conditional frozen validation: cold loss must strictly improve and comfort not worsen (1e-12 numerical tolerance), else stop; only then hot. Two-case mean must improve, neither case >1% worse. No tuning."
                   if conditional and args.stage == "validation" else f"Conditional development {args.steps} steps/case: mean loss strictly lower than frozen v1r; no case >1% worse. Compare equal horizons only. Report comfort and energy/carbon; no validation before review."
                   if conditional else "Coupled development 720 steps/case: four-case mean loss <=1.02x frozen v1r; every case <=1.05x. Report comfort/energy/carbon and runtime; no validation before review."
                   if coupled else f"Paper v1r {args.steps}-step {args.stage}: lower two-case mean loss than cached MPC; neither case regresses >1%. No tuning; review gate before next stage."
                   if paper else "Building 4 confirmation: lower mean loss than cached V5; neither case regresses >1%. No tuning; only then runtime/offline packaging."
                   if args.stage == "confirmation" else
                   "Validation first gate: lower mean loss than cached V5; neither case regresses >1%. No tuning; only then consider building 4 confirmation."
                   if args.stage == "validation" else "2016-step primary gate: lower mean loss on both cases before additional building 2 screening; building 2 requires both lower, else diagnose before validation. Report all components; no tuning."),
          "scope": f"{args.building} {args.stage}, not Kaggle estimate; buildings 4/7 previously used for V3-V5" if args.stage in ("validation", "confirmation") else "development only, not validation or Kaggle estimate",
          "reference_sha256": digest(baseline / "timeseries.csv") if baseline is not None else None,
          "reference_components_sha256": digest(baseline / "reward_components.csv") if baseline is not None else None})
    from smart_buildings import evaluate as ev
    started = time.perf_counter()
    env = None
    try:
        env = ev.load_hybrid_environment(config)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        metadata = ev.create_building_meta_data(env, config.parent)
        if paper:
            # _occupancy_normalization_constant is an unused legacy attribute;
            # Environment._get_observation reads the PUBLIC attribute instead.
            metadata["occupancy_normalization_constant"] = env.occupancy_normalization_constant
        policy = (TransferPolicyV5Tuned(metadata, env.action_spec(), V5_PARAMETERS) if args.baseline_only
                  else PaperV1RRefinedSATPolicy(metadata, env.action_spec()) if refined
                  else PaperV1RAdaptiveMarginPolicy(metadata, env.action_spec()) if adaptive
                  else PaperV1RConditionalPolicy(metadata, env.action_spec()) if conditional
                  else PaperV1RCoupledPolicy(metadata, env.action_spec()) if coupled
                  else PaperV1RPolicy(metadata, env.action_spec()) if paper
                  else AdaptiveMPCPolicy(metadata, env.action_spec()))
        stats = getattr(policy, "stats", {})
        tracker = ev.SimulationTracker(env, capture_snapshots=False)
        tracker.reset()
        policy_ms, telemetry = [], []
        observations, continuous, discrete = [], [], []
        write(out / "status.json", {"status": "running", "steps": 0})
        for k in range(args.steps):
            if time.perf_counter() - started > args.max_wall_seconds:
                raise TimeoutError("Closed-loop wall budget reached")
            tick = time.perf_counter()
            observations.append(tracker.last_obs.copy())
            action = ev.validate_action(policy.get_action(tracker.last_obs), env.action_spec())
            continuous.append(action["continuous_action"].copy())
            discrete.append(action["discrete_action"].copy())
            assert np.isfinite(action["continuous_action"]).all()
            assert np.all(np.abs(action["continuous_action"]) <= 1)
            assert np.isin(action["discrete_action"], [0, 1]).all()
            policy_ms.append((time.perf_counter() - tick) * 1000)
            _, _, terminated, truncated, _ = tracker.step(action)
            if reference is not None:
                assert pd.Timestamp(tracker.timestamps[-1]) == pd.Timestamp(reference.iloc[k].timestamp)
                assert tracker.occupancy[-1] == reference.iloc[k].occupancy
            telemetry.append({"step": k + 1, **getattr(policy, "last_diagnostics", {}),
                              "optimized_ahu_decisions": stats.get("optimized_ahu_decisions", 0)})
            if (k + 1) % 144 == 0 or k + 1 == args.steps:
                write(out / "status.json", {"status": "running", "steps": k + 1,
                      "elapsed_seconds": time.perf_counter() - started, "policy_stats": stats})
                detail = (f"optimal-start steps={stats['optimal_start_steps']}, flush AHU-steps={stats['flush_ahu_steps']}"
                          if paper else f"optimized AHUs={stats.get('optimized_ahu_decisions', 0)}")
                print(f"{args.case}: {k + 1}/{args.steps}, {detail}", flush=True)
            if terminated or truncated:
                raise ValueError("Unexpected early termination")
        components = pd.DataFrame(tracker.reward_components)
        # Persist raw data before aggregation so reporting errors never discard
        # an otherwise completed rollout.
        components.to_csv(out / "reward_components.csv", index=False)
        pd.DataFrame({"timestamp": tracker.timestamps, "reward": tracker.rewards,
                      "occupancy": tracker.occupancy}).to_csv(out / "timeseries.csv", index=False)
        pd.DataFrame(telemetry).to_csv(out / "telemetry.csv", index=False)
        np.savez_compressed(out / "public_interface.npz", observations=observations,
                            continuous=continuous, discrete=discrete)
        pd.DataFrame(tracker.zone_temps, columns=tracker.zone_ids).to_csv(out / "sensor_temperatures.csv", index=False)
        write(out / "raw_rollout.json", {"steps": args.steps, "policy_stats": stats,
              "mean_policy_ms": float(np.mean(policy_ms)), "wall_seconds": time.perf_counter() - started})
        base_metrics = loss_metrics(reference.reward.to_numpy(), ref_components) if reference is not None else None
        candidate_metrics = loss_metrics(tracker.rewards, components)
        for relative, expected in guarded.items():
            assert digest(ROOT / relative) == expected, f"Source changed during run: {relative}"
        result = {"status": "complete", "case": scenario, "steps": args.steps, "stage": args.stage,
                  "mode": args.variant if paper else "v5_baseline" if args.baseline_only else "adaptive_mpc",
                  "baseline": base_metrics, "candidate": candidate_metrics,
                  "relative_loss_change": candidate_metrics["mean_loss"] / base_metrics["mean_loss"] - 1 if base_metrics else None,
                  "mean_policy_ms": float(np.mean(policy_ms)), "p95_policy_ms": float(np.quantile(policy_ms, .95)),
                  "wall_seconds": time.perf_counter() - started, "policy_stats": stats,
                  "occupancy_normalization_constant": env.occupancy_normalization_constant,
                  "protocol_sha256": digest(out / "protocol.json")}
        write(out / "summary.json", result)
        write(out / "status.json", {"status": "complete", "steps": args.steps})
        print(json.dumps(result, indent=2), flush=True)
    except Exception as exc:
        write(out / "status.json", {"status": "failed", "error": repr(exc)})
        raise
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()

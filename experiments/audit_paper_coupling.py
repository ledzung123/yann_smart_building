"""Audit v1r's H=2 diagonal heat approximation on cached development actions.

No simulator steps, changed actions, offline refits, or validation-set selection.
Environment initialization supplies public metadata only. Replay must exactly
match every saved action before a case can be reported.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from smart_buildings.baselines.paper_v1r_policy import PaperV1RPolicy
from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(values):
    values = np.abs(np.asarray(values).ravel())
    return {"zone_steps": int(values.size), "mean_abs_k": float(values.mean()),
            "median_abs_k": float(np.median(values)),
            "p95_abs_k": float(np.quantile(values, .95)),
            "p99_abs_k": float(np.quantile(values, .99)), "max_abs_k": float(values.max()),
            "fraction_abs_above_0_05k": float(np.mean(values > .05)),
            "fraction_abs_above_0_1k": float(np.mean(values > .1)),
            "fraction_abs_above_0_26k": float(np.mean(values > .26))}


def band_violation(temperature, low, high):
    return np.maximum(low - temperature, 0) + np.maximum(temperature - high, 0)


def replay(cache, frozen):
    protocol_path = cache / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    summary = json.loads((cache / "summary.json").read_text())
    assert summary["status"] == "complete" and summary["mode"] == "paper_v1r"
    assert summary["protocol_sha256"] == digest(protocol_path)
    assert protocol["stage"] == "development", "Never select using validation/confirmation"
    for relative, expected in frozen.items():
        assert protocol["source_hashes"][relative] == expected
        assert digest(ROOT / relative) == expected
    building, weather = protocol["case"].split("/")
    config = ROOT / "smart_buildings/training_scenarios" / building / weather / "config.gin"
    assert protocol["source_hashes"][str(config.relative_to(ROOT))] == digest(config)
    env = load_hybrid_environment(config)
    env.metrics_path = None
    try:
        env.reset()
        metadata = create_building_meta_data(env, config.parent)
        metadata["occupancy_normalization_constant"] = env.occupancy_normalization_constant
        assert metadata["occupancy_normalization_constant"] == 0
        policy = PaperV1RPolicy(metadata, env.action_spec())
    finally:
        env.close()
    captured = {}
    original_finish = policy.core.finish

    def capture(context, plan):
        captured.update(context=context, plan=plan)
        return original_finish(context, plan)

    policy.core.finish = capture
    occupied_errors, active_errors = [], []
    exact_check = 0.
    true_new = inner_new = worse_true = better_true = 0
    inner_extra = true_extra = 0.
    worst = None
    started = time.perf_counter()
    trace_path = cache / "public_interface.npz"
    trace_hash = digest(trace_path)
    with np.load(trace_path, allow_pickle=False) as trace:
        steps = summary["steps"]
        assert all(len(trace[key]) == steps for key in ("observations", "continuous", "discrete"))
        for k, obs in enumerate(trace["observations"]):
            action = policy.get_action(obs)
            for key, saved_key in (("continuous_action", "continuous"), ("discrete_action", "discrete")):
                np.testing.assert_array_equal(action[key], trace[saved_key][k])
            if not policy.last_diagnostics["occupied"]:
                continue
            context, plan = captured["context"], captured["plan"]
            model = policy.core.adapter.model
            current, mass = context["current"], context["planning_mass"]
            outside = float(context["state"]["outside"].mean())
            scheduled = context["scheduled"]
            # Final commanded heat at the current model state, including trims.
            q = plan["capacity"] * (plan["discharge"] - current) / 1000
            free, _ = model.rollout(current, mass, outside, 0., scheduled, 2)
            unit, _ = model.rollout(current, mass, outside, 1., scheduled, 2)
            exact, _ = model.rollout(current, mass, outside, q, scheduled, 2)
            diagonal = free + (unit - free) * q
            error = exact - diagonal
            b, coupling = model.theta[:, 1], model.theta[:, 3]
            formula = coupling * (np.mean(b * q) - q * np.mean(b))
            np.testing.assert_allclose(error, formula, atol=1e-10, rtol=1e-8)
            exact_check = max(exact_check, float(np.max(np.abs(error - formula))))
            # Bias follows the production planner: added once as H*d.
            exact += 2 * model.disturbance
            diagonal += 2 * model.disturbance
            low, high = metadata["comfort_temp_window"]
            before, after = band_violation(diagonal, low, high), band_violation(exact, low, high)
            inner_before = band_violation(diagonal, low + .283, high - .260)
            inner_after = band_violation(exact, low + .283, high - .260)
            true_new += int(np.sum((before <= 1e-8) & (after > .01)))
            inner_new += int(np.sum((inner_before <= 1e-8) & (inner_after > .01)))
            worse_true += int(np.sum(after - before > .01))
            better_true += int(np.sum(before - after > .01))
            true_extra += float(np.maximum(after - before, 0).sum())
            inner_extra += float(np.maximum(inner_after - inner_before, 0).sum())
            occupied_errors.append(error)
            active_errors.extend(error[np.abs(q) > .01].tolist())
            index = int(np.argmax(np.abs(error)))
            if worst is None or abs(error[index]) > abs(worst["signed_error_k"]):
                worst = {"decision_index_zero_based": k, "zone": model.vavs[index],
                         "signed_error_k": float(error[index]), "commanded_heat_kw": float(q[index]),
                         "diagonal_prediction_k": float(diagonal[index]),
                         "coupled_prediction_k": float(exact[index]),
                         "comfort_low_k": low, "comfort_high_k": high}
            if (k + 1) % 144 == 0:
                print(f"Coupling audit {protocol['case']}: {k + 1}/{steps}", flush=True)
    errors = np.concatenate(occupied_errors)
    result = {"case": protocol["case"], "stage": "development", "replayed_steps": steps,
              "exact_cached_action_matches": steps, "occupied_decisions": len(occupied_errors),
              "zones": policy.core.adapter.model.n, "occupied": stats(errors),
              "actively_conditioned_abs_heat_above_0_01kw": stats(active_errors),
              "new_true_band_violations_above_0_01k": true_new,
              "new_interior_band_violations_above_0_01k": inner_new,
              "true_band_violation_worse_above_0_01k": worse_true,
              "true_band_violation_better_above_0_01k": better_true,
              "sum_positive_extra_true_band_violation_k": true_extra,
              "sum_positive_extra_interior_band_violation_k": inner_extra,
              "max_formula_vs_exact_rollout_difference_k": exact_check, "worst_occupied": worst,
              "wall_seconds": time.perf_counter() - started,
              "cache": cache.relative_to(ROOT).as_posix(), "trace_sha256": trace_hash,
              "protocol_sha256": digest(protocol_path)}
    assert digest(trace_path) == trace_hash
    print(json.dumps(result), flush=True)
    return result, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output file")
    manifest = json.loads((ROOT / "submission/paper_v1r/manifest.json").read_text())
    frozen = manifest["source_hashes"]
    cases, errors = [], []
    for relative in ("step5_long/fairbanks_1", "step5_long/phoenix_5",
                     "step6_building2/fairbanks_2", "step6_building2/phoenix_6"):
        case, values = replay(ROOT / "results/paper_v1r" / relative, frozen)
        cases.append(case)
        errors.append(values)
    for relative, expected in frozen.items():
        assert digest(ROOT / relative) == expected
    report = {"status": "complete", "source": "https://arxiv.org/html/2611.33656v1#A2.SS2",
              "source_hashes": frozen, "analysis_sha256": digest(Path(__file__)),
              "simulator_steps": 0, "validation_or_confirmation_used": False,
              "scope": "Frozen online coefficients; final commanded Q held constant for two model steps. Model approximation error only, not measured temperature error or counterfactual reward. Counts of band crossings are predictions, not observed discomfort.",
              "aggregate_occupied_zone_step_weighted": stats(np.concatenate(errors)), "cases": cases}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()

"""Test the packaged policy offline; this does not claim to test Kaggle's RPC gateway."""

import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

from smart_buildings.baselines.transfer_policy import TransferPolicy
from smart_buildings.baselines.transfer_policy_v3 import TransferPolicyV3
from smart_buildings.baselines.transfer_policy_v4 import TransferPolicyV4PressureOnly
from smart_buildings.baselines.bang_bang import BangBangPolicy
from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "submission"


def deny_external_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise RuntimeError(f"Network prohibited during offline packaging test: {event}")


def validate_mpc():
    """Replay tested trajectories, including active MPC, without new long rollouts."""
    from smart_buildings.baselines.adaptive_mpc_policy import AdaptiveMPCPolicy
    from experiments.screen_adaptive_mpc import check_frozen_prototype
    check_frozen_prototype(ROOT / "results/adaptive_mpc/step2b_screen_checked/comparison.json")
    output = OUTPUT / "mpc"
    manifest = json.loads((output / "manifest.json").read_text())
    notebook_path = output / "transfer_mpc.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert manifest["controller_class"] == "AdaptiveMPCPolicy"
    assert hashlib.sha256(notebook_path.read_bytes()).hexdigest() == manifest["notebook_sha256"]
    assert hashlib.sha256((ROOT / "results/adaptive_mpc/step5b_confirmation_building4/comparison.json").read_bytes()).hexdigest() == manifest["confirmation_sha256"]
    for path, expected in manifest["source_hashes"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected, path
    sources = {c["id"]: "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"}
    for name, source in sources.items():
        compile(source, f"<notebook:{name}>", "exec")
    embedded = sources["mpc-controller"]
    assert embedded == (output / "policy_mpc.py").read_text(encoding="utf-8")
    assert hashlib.sha256(embedded.encode()).hexdigest() == manifest["embedded_policy_sha256"]
    tree = ast.parse(embedded)
    assert {n.name for n in tree.body if isinstance(n, ast.ClassDef)} == {
        "TransferPolicy", "TransferPolicyV3", "TransferPolicyV4PressureOnly", "TransferPolicyV5Tuned",
        "AdaptiveThermalModel", "GuardedThermalModel", "AdaptiveMPCPolicy"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
            assert set(modules) <= {"collections.abc", "typing", "numpy"}
    launch = ast.parse(sources["gateway-launch"])
    assert len(launch.body) == 1
    call = launch.body[0].value
    assert ast.unparse(call.func) == "smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run"
    assert [kw.arg for kw in call.keywords] == ["competition_data_folder"]
    class PolicyContract:
        def __init__(self, building_meta_data, action_spec):
            self.contract_initialized = True
    namespace = {"smart_buildings_inference_server": SimpleNamespace(Policy=PolicyContract)}
    exec(compile(embedded, "<embedded MPC>", "exec"), namespace)
    exec(compile(sources["gateway-adapter"], "<adapter contract>", "exec"), namespace)
    packaged = namespace["SubmissionPolicy"]
    cases = [
        ("building_train_1", "phoenix_5", "step3_long/phoenix_5"),
        ("building_train_2", "phoenix_6", "step3_building2_final/phoenix_6"),
        ("building_train_4", "phoenix_8", "step5b_confirmation_building4/phoenix_8"),
    ]
    results = []
    for building, weather, cache_name in cases:
        cache = ROOT / "results/adaptive_mpc" / cache_name
        protocol = json.loads((cache / "protocol.json").read_text())
        cached_summary = json.loads((cache / "summary.json").read_text())
        assert cached_summary["status"] == "complete" and cached_summary["steps"] >= 720
        assert cached_summary["protocol_sha256"] == hashlib.sha256((cache / "protocol.json").read_bytes()).hexdigest()
        frozen = {p.replace("\\", "/"): h for p, h in protocol["source_hashes"].items()}
        for path, expected in manifest["source_hashes"].items():
            assert frozen[path] == expected, path
        path = ROOT / "smart_buildings/training_scenarios" / building / weather
        env = load_hybrid_environment(path / "config.gin")
        env.metrics_path = None
        try:
            obs, _ = env.reset()
            meta, spec = create_building_meta_data(env, path), env.action_spec()
            local, wrapped = AdaptiveMPCPolicy(meta, spec), packaged(meta, spec)
            bang = BangBangPolicy(meta, spec)
            assert wrapped.contract_initialized and wrapped._controller.model.count == 0
            times, bang_times = [], []
            trace_path = cache / "public_interface.npz"
            trace_hash = hashlib.sha256(trace_path.read_bytes()).hexdigest()
            with np.load(trace_path) as trace:
                assert len(trace["observations"]) >= 720
                for k, observation in enumerate(trace["observations"][:720]):
                    expected = local.get_action(observation)
                    start = time.perf_counter_ns()
                    bang.get_action(observation)
                    bang_times.append((time.perf_counter_ns() - start) / 1e6)
                    start = time.perf_counter_ns()
                    actual = wrapped.get_action(observation)
                    times.append((time.perf_counter_ns() - start) / 1e6)
                    validate_action(actual, spec)
                    for key, cache_key in (("continuous_action", "continuous"), ("discrete_action", "discrete")):
                        np.testing.assert_array_equal(expected[key], actual[key])
                        np.testing.assert_array_equal(trace[cache_key][k], actual[key])
                        assert actual[key].dtype == spec[key].dtype and spec[key].contains(actual[key])
                    if (k + 1) % 144 == 0:
                        print(f"Offline replay {building}/{weather}: {k + 1}/720", flush=True)
            stats = dict(wrapped._controller.stats)
            assert stats["optimized_ahu_decisions"] > 0, "Must test active optimizer, not only fallback"
            # A fresh episode must not inherit the replay's fitted coefficients.
            fresh = packaged(meta, spec)
            reference = AdaptiveMPCPolicy(meta, spec)
            assert fresh._controller.model.count == 0
            for _ in range(24):
                expected = reference.get_action(obs)
                actual = fresh.get_action(obs)
                for key in actual:
                    np.testing.assert_array_equal(expected[key], actual[key])
                validate_action(actual, spec)
                obs, _, terminated, truncated, _ = env.step(actual)
                assert np.isfinite(obs).all() and not (terminated or truncated)
            results.append({"scenario": f"{building}/{weather}", "cached_replay_steps": 720,
                "exact_comparisons_to_source_and_saved_actions": 720, "fresh_episode_smoke_steps": 24,
                "observation_shape": list(obs.shape), "continuous_shape": list(spec["continuous_action"].shape),
                "discrete_shape": list(spec["discrete_action"].shape), "replay_policy_stats": stats,
                "mean_packaged_action_ms": float(np.mean(times)), "p95_packaged_action_ms": float(np.quantile(times, .95)),
                "mean_bang_bang_action_ms": float(np.mean(bang_times)),
                "call_time_ratio_vs_bang_bang": float(np.mean(times) / np.mean(bang_times)),
                "cache": str(cache.relative_to(ROOT)), "public_interface_sha256": trace_hash})
            print(f"PASS offline {building}/{weather}: active replay + fresh episode", flush=True)
        finally:
            env.close()
    # Directly exercise the installed audit hook, rather than only declaring it.
    import socket
    try:
        socket.getaddrinfo("example.com", 443)
    except RuntimeError as exc:
        assert "Network prohibited" in str(exc)
    else:
        raise AssertionError("Network guard was not enforced")
    for path, expected in manifest["source_hashes"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected
    report = {"policy_version": "MPC", "status": "complete", "offline_policy_checks": "passed",
        "notebook_sha256": manifest["notebook_sha256"], "source_hashes": manifest["source_hashes"],
        "validator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "external_network_blocked": True, "network_guard_exercised": True,
        "notebook_code_cells_compile": True, "scenarios": results,
        "official_gateway_installed_locally": importlib.util.find_spec("kaggle_evaluation") is not None,
        "gateway_transport_tested": False, "kaggle_execution_verified": False,
        "runtime_scope": "Sequential local controller calls on identical cached observations, including active MPC; not gateway or full-rollout runtime certification.",
        "runtime_limit_certified": False,
        "note": "Official gateway is absent locally. Adapter tested with a contract stand-in; real Kaggle CPU/Internet-off run remains required."}
    (output / "local_validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def validate_paper():
    """Exact cached-action replay plus short fresh episodes, with network denied."""
    from smart_buildings.baselines.paper_v1r_policy import PaperV1RPolicy
    output = OUTPUT / "paper_v1r"
    manifest = json.loads((output / "manifest.json").read_text())
    notebook_path = output / "transfer_paper_v1r.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    confirmation = ROOT / "results/paper_v1r/step8_confirmation_building4/comparison.json"
    assert hashlib.sha256(confirmation.read_bytes()).hexdigest() == manifest["confirmation_sha256"]
    assert hashlib.sha256(notebook_path.read_bytes()).hexdigest() == manifest["notebook_sha256"]
    for relative, expected in manifest["source_hashes"].items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected
    sources = {c["id"]: "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"}
    for name, source in sources.items():
        compile(source, f"<paper notebook:{name}>", "exec")
    embedded = sources["paper_v1r-controller"]
    assert embedded == (output / "policy_paper_v1r.py").read_text(encoding="utf-8")
    assert hashlib.sha256(embedded.encode()).hexdigest() == manifest["embedded_policy_sha256"]
    for node in ast.walk(ast.parse(embedded)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
            assert set(modules) <= {"numpy", "scipy"}
    launch = ast.parse(sources["gateway-launch"])
    assert len(launch.body) == 1
    assert ast.unparse(launch.body[0].value.func) == "smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run"
    assert [kw.arg for kw in launch.body[0].value.keywords] == ["competition_data_folder"]

    class PolicyContract:
        def __init__(self, building_meta_data, action_spec):
            self.contract_initialized = True

    namespace = {"smart_buildings_inference_server": SimpleNamespace(Policy=PolicyContract)}
    exec(compile(embedded, "<standalone v1r>", "exec"), namespace)
    exec(compile(sources["gateway-adapter"], "<v1r adapter contract>", "exec"), namespace)
    packaged = namespace["SubmissionPolicy"]
    results = []
    caches = [("building_train_1", "fairbanks_1", "step5_occupancy_checked/fairbanks_1"),
              ("building_train_2", "phoenix_6", "step6_building2/phoenix_6"),
              ("building_train_7", "phoenix_3", "step7_validation_building7/phoenix_3")]
    for building, weather, relative in caches:
        cache = ROOT / "results/paper_v1r" / relative
        protocol = json.loads((cache / "protocol.json").read_text())
        saved = json.loads((cache / "summary.json").read_text())
        assert saved["status"] == "complete" and saved["steps"] >= 720
        assert hashlib.sha256((cache / "protocol.json").read_bytes()).hexdigest() == saved["protocol_sha256"]
        for path, expected in manifest["source_hashes"].items():
            assert protocol["source_hashes"][path] == expected
        path = ROOT / "smart_buildings/training_scenarios" / building / weather
        env = load_hybrid_environment(path / "config.gin")
        env.metrics_path = None
        try:
            obs, _ = env.reset()
            metadata, spec = create_building_meta_data(env, path), env.action_spec()
            assert env.occupancy_normalization_constant == 0., "Recheck occupancy contract if environment changes"
            # Omit the extra local-runner field intentionally: test the default
            # constructor contract used by the notebook's gateway adapter.
            local, wrapped = PaperV1RPolicy(metadata, spec), packaged(metadata, spec)
            assert wrapped.contract_initialized and wrapped._controller.core.adapter is None
            times = []
            trace_path = cache / "public_interface.npz"
            with np.load(trace_path) as trace:
                for k, observation in enumerate(trace["observations"][:720]):
                    expected = local.get_action(observation)
                    start = time.perf_counter_ns()
                    actual = wrapped.get_action(observation)
                    times.append((time.perf_counter_ns() - start) / 1e6)
                    validate_action(actual, spec)
                    for key, cache_key in (("continuous_action", "continuous"), ("discrete_action", "discrete")):
                        np.testing.assert_array_equal(actual[key], expected[key])
                        np.testing.assert_array_equal(actual[key], trace[cache_key][k])
                        assert actual[key].dtype == spec[key].dtype and spec[key].contains(actual[key])
                    if (k + 1) % 144 == 0:
                        print(f"Paper offline replay {building}/{weather}: {k + 1}/720", flush=True)
            replay_stats = dict(wrapped._controller.stats)
            fresh, original = packaged(metadata, spec), PaperV1RPolicy(metadata, spec)
            assert fresh._controller.core.adapter is None and fresh._controller.decisions == 0
            for _ in range(24):
                expected, actual = original.get_action(obs), fresh.get_action(obs)
                for key in actual:
                    np.testing.assert_array_equal(expected[key], actual[key])
                validate_action(actual, spec)
                obs, _, terminated, truncated, _ = env.step(actual)
                assert np.isfinite(obs).all() and not (terminated or truncated)
            # Explicitly test the supported normalized interface and reject a
            # negative count with no declared normalization before any action.
            index = metadata["observation_field_names"].index("num_occupants")
            normalized = obs.copy()
            normalized[index] = (float(obs[index]) - 125) / 126
            declared = dict(metadata, occupancy_normalization_constant=125.)
            actual = packaged(declared, spec).get_action(normalized)
            expected = PaperV1RPolicy(declared, spec).get_action(normalized)
            for key in actual:
                np.testing.assert_array_equal(actual[key], expected[key])
            invalid = obs.copy()
            invalid[index] = -.99
            try:
                packaged(metadata, spec).get_action(invalid)
            except ValueError as exc:
                assert "occupancy contract mismatch" in str(exc)
            else:
                raise AssertionError("Undeclared negative occupancy was not rejected")
            results.append({"scenario": f"{building}/{weather}", "cached_replay_steps": 720,
                "exact_source_and_saved_action_matches": 720, "fresh_episode_smoke_steps": 24,
                "episode_state_reset_checked": True, "explicit_normalized_occupancy_checked": True,
                "undeclared_negative_occupancy_rejected": True, "actual_environment_occupancy_constant": 0.,
                "observation_shape": list(obs.shape), "continuous_shape": list(spec["continuous_action"].shape),
                "discrete_shape": list(spec["discrete_action"].shape), "replay_policy_stats": replay_stats,
                "mean_packaged_action_ms": float(np.mean(times)), "p95_packaged_action_ms": float(np.quantile(times, .95)),
                "cache": str(cache.relative_to(ROOT)), "public_interface_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest()})
        finally:
            env.close()
    assert sum(r["replay_policy_stats"]["optimal_start_steps"] for r in results) > 0
    assert sum(r["replay_policy_stats"]["flush_ahu_steps"] for r in results) > 0
    import socket
    try:
        socket.getaddrinfo("example.com", 443)
    except RuntimeError as exc:
        assert "Network prohibited" in str(exc)
    else:
        raise AssertionError("Offline network guard failed")
    for relative, expected in manifest["source_hashes"].items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected
    report = {"status": "complete", "policy_version": "PAPER_V1R", "offline_policy_checks": "passed",
              "notebook_sha256": manifest["notebook_sha256"], "source_hashes": manifest["source_hashes"],
              "validator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "external_network_blocked": True, "network_guard_exercised": True,
              "notebook_code_cells_compile": True, "no_project_imports_in_controller": True,
              "scenarios": results, "official_gateway_installed_locally": importlib.util.find_spec("kaggle_evaluation") is not None,
              "gateway_transport_tested": False, "kaggle_execution_verified": False,
              "note": "Adapter checked with a contract stand-in. Local raw occupancy and explicit125 tested; actual Kaggle gateway scale/transport still require CPU Internet-off Run All."}
    (output / "local_validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def benchmark_mpc_rollout(version="mpc"):
    """Bounded sequential wall-clock measurement; not a 30-day certification."""
    output = OUTPUT / version
    manifest = json.loads((output / "manifest.json").read_text())
    offline = json.loads((output / "local_validation.json").read_text())
    assert offline["status"] == "complete" and offline["offline_policy_checks"] == "passed"
    assert offline["notebook_sha256"] == manifest["notebook_sha256"]
    assert hashlib.sha256((output / f"transfer_{version}.ipynb").read_bytes()).hexdigest() == manifest["notebook_sha256"]
    embedded = (output / f"policy_{version}.py").read_text(encoding="utf-8")
    assert hashlib.sha256(embedded.encode()).hexdigest() == manifest["embedded_policy_sha256"]
    for path, expected in manifest["source_hashes"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected
    namespace = {}
    exec(compile(embedded, "<packaged MPC runtime>", "exec"), namespace)
    config = ROOT / "smart_buildings/training_scenarios/building_train_2/phoenix_6/config.gin"
    runs = []
    controller_name = "PaperV1RPolicy" if version == "paper_v1r" else "AdaptiveMPCPolicy"
    for name, controller in (("bang_bang", BangBangPolicy), (f"packaged_{version}", namespace[controller_name])):
        started = time.perf_counter()
        env = load_hybrid_environment(config)
        env.metrics_path = None
        try:
            env._occupancy_normalization_constant = 125.0
            obs, _ = env.reset()
            metadata, spec = create_building_meta_data(env, config.parent), env.action_spec()
            if version == "paper_v1r":
                metadata["occupancy_normalization_constant"] = env.occupancy_normalization_constant
            policy = controller(metadata, spec)
            setup_seconds = time.perf_counter() - started
            loop_started = time.perf_counter()
            policy_seconds = 0.0
            for k in range(288):
                tick = time.perf_counter()
                action = policy.get_action(obs)
                policy_seconds += time.perf_counter() - tick
                validate_action(action, spec)
                obs, _, terminated, truncated, _ = env.step(action)
                assert np.isfinite(obs).all() and not (terminated or truncated)
                if (k + 1) % 144 == 0:
                    print(f"Wall-clock benchmark {name}: {k + 1}/288", flush=True)
            loop_seconds = time.perf_counter() - loop_started
            stats = dict(getattr(policy, "stats", {}))
            if name == "packaged_mpc":
                assert stats.get("optimized_ahu_decisions", 0) > 0
            if name == "packaged_paper_v1r":
                assert stats.get("optimal_start_steps", 0) > 0
            runs.append({"policy": name, "steps": 288, "setup_seconds": setup_seconds,
                         "loop_seconds": loop_seconds, "total_seconds": time.perf_counter() - started,
                         "policy_seconds": policy_seconds, "policy_stats": stats})
        finally:
            env.close()
    ratio = runs[1]["loop_seconds"] / runs[0]["loop_seconds"]
    report = {"status": "complete", "scenario": "building_train_2/phoenix_6", "steps": 288,
              "runs": runs, "loop_ratio_vs_bang_bang": ratio,
              "total_ratio_vs_bang_bang": runs[1]["total_seconds"] / runs[0]["total_seconds"],
              "short_local_ratio_below_10": bool(ratio < 10),
              "official_runtime_certified": False, "kaggle_execution_verified": False,
              "scope": "Sequential same-machine, same-scenario rollouts with fresh environments; 1 simulated day, one run per policy, includes simulator; no RPC, no full 8640-step claim.",
              "notebook_sha256": manifest["notebook_sha256"],
              "offline_report_sha256": hashlib.sha256((output / "local_validation.json").read_bytes()).hexdigest(),
              "validator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "rule_source": "https://papers.creativemachineslab.com/2026%20-%20The%20Smart%20Buildings%20Challenge%20Learning%20Foundation%20Models%20for%20Real-World%20Optimization%20at%20Scale.pdf"}
    (output / "runtime_validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("v2", "v3", "v4", "mpc", "paper_v1r"), default="v2")
    parser.add_argument("--runtime-only", action="store_true", help="Bounded sequential rollout benchmark after offline validation")
    args = parser.parse_args()
    version = args.version
    if args.runtime_only and version not in ("mpc", "paper_v1r"):
        parser.error("--runtime-only requires --version mpc or paper_v1r")
    if version in ("mpc", "paper_v1r"):
        sys.addaudithook(deny_external_network)
        if args.runtime_only:
            benchmark_mpc_rollout(version)
        elif version == "paper_v1r":
            validate_paper()
        else:
            validate_mpc()
        return
    output = OUTPUT if version == "v2" else OUTPUT / version
    controller = {"v2": TransferPolicy, "v3": TransferPolicyV3,
                  "v4": TransferPolicyV4PressureOnly}[version]
    controller_cell = f"{version}-controller"
    sys.addaudithook(deny_external_network)
    notebook_path = output / f"transfer_{version}.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["policy_version"] == version.upper()
    source_path = ROOT / manifest["source_path"]
    assert hashlib.sha256(source_path.read_bytes()).hexdigest() == manifest["source_sha256"]
    for path, expected_hash in manifest.get("source_hashes", {}).items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected_hash, path
    if version in ("v3", "v4"):
        assert "smart_buildings/baselines/transfer_policy_v3.py" in manifest["source_hashes"]
    if version == "v4":
        assert manifest["policy_variant"] == "transfer_v4_pressure"
        assert "smart_buildings/baselines/transfer_policy_v4.py" in manifest["source_hashes"]
    assert hashlib.sha256(notebook_path.read_bytes()).hexdigest() == manifest["notebook_sha256"]
    sources = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"}
    for name, source in sources.items():
        compile(source, f"<notebook:{name}>", "exec")
    assert sources[controller_cell] == (output / f"policy_{version}.py").read_text(encoding="utf-8")
    assert hashlib.sha256(sources[controller_cell].encode()).hexdigest() == manifest["embedded_policy_sha256"]
    if version == "v4":
        classes = {n.name for n in ast.parse(sources[controller_cell]).body if isinstance(n, ast.ClassDef)}
        assert classes == {"TransferPolicy", "TransferPolicyV3", "TransferPolicyV4PressureOnly"}
    launch = ast.parse(sources["gateway-launch"])
    assert len(launch.body) == 1 and isinstance(launch.body[0], ast.Expr)
    assert ast.unparse(launch.body[0].value.func).endswith(".run")
    assert [kw.arg for kw in launch.body[0].value.keywords] == ["competition_data_folder"]

    # This stand-in checks only the constructor/get_action interface. It does
    # NOT implement or validate the organizer's transport, timeouts or scoring.
    class PolicyContract:
        def __init__(self, building_meta_data, action_spec):
            self.contract_initialized = True

    namespace = {"smart_buildings_inference_server": SimpleNamespace(Policy=PolicyContract)}
    exec(compile(sources[controller_cell], "<embedded controller>", "exec"), namespace)
    exec(compile(sources["gateway-adapter"], "<adapter contract only>", "exec"), namespace)
    packaged = namespace["SubmissionPolicy"]
    scenarios = [("building_train_1", "phoenix_5"),
                 (("building_train_8", "fairbanks_8") if version == "v2"
                  else ("building_train_4", "fairbanks_4")),
                 ("building_train_2", "singapore_1")]
    results = []
    for building, weather in scenarios:
        path = ROOT / "smart_buildings/training_scenarios" / building / weather
        env = load_hybrid_environment(path / "config.gin")
        obs, _ = env.reset()
        meta, spec = create_building_meta_data(env, path), env.action_spec()
        original = controller(meta, spec)
        wrapped = packaged(meta, spec)
        reference_policy = BangBangPolicy(meta, spec)
        assert wrapped.contract_initialized
        compared = 0
        packaged_action_times = []
        reference_action_times = []

        def check(observation):
            nonlocal compared
            expected = original.get_action(observation)
            baseline_start = time.perf_counter()
            reference_policy.get_action(observation)
            reference_action_times.append(time.perf_counter() - baseline_start)
            action_start = time.perf_counter()
            actual = wrapped.get_action(observation)
            packaged_action_times.append(time.perf_counter() - action_start)
            validate_action(actual, spec)
            for key in ("continuous_action", "discrete_action"):
                np.testing.assert_array_equal(expected[key], actual[key])
                assert actual[key].dtype == spec[key].dtype
                assert spec[key].contains(actual[key]), key
            compared += 1
            return actual

        # Exercise heating, cooling, idle and conflicting zone demands using
        # the actual building's sensor layout and normalizers.
        names = meta["observation_field_names"]
        norm = meta["observation_normalization_metadata"]["zone_air_temperature_sensor"]
        temp_fields = [(idx, name) for idx, name in enumerate(names)
                       if name.endswith("_zone_air_temperature_sensor")]
        for mode in ("idle", "heating", "cooling", "mixed"):
            probe = obs.copy()
            for count, (idx, name) in enumerate(temp_fields):
                prefix = name.removesuffix("zone_air_temperature_sensor")
                low = float(obs[names.index(prefix + "zone_air_heating_temperature_setpoint_sensor")])
                high = float(obs[names.index(prefix + "zone_air_cooling_temperature_setpoint_sensor")])
                target = (low + high) / 2
                if mode == "heating" or mode == "mixed" and count % 2 == 0:
                    target = low - 2.0
                elif mode in {"cooling", "mixed"}:
                    target = high + 2.0
                probe[idx] = (target - norm["sample_mean"]) / norm["sample_std"]
            check(probe)

        policy_times = []
        for _ in range(24):
            start = time.perf_counter()
            action = check(obs)
            policy_times.append(time.perf_counter() - start)
            obs, _, terminated, truncated, _ = env.step(action)
            assert np.all(np.isfinite(obs))
            if terminated or truncated:
                break
        results.append({"scenario": f"{building}/{weather}",
                        "observation_shape": list(obs.shape),
                        "continuous_shape": list(spec["continuous_action"].shape),
                        "discrete_shape": list(spec["discrete_action"].shape),
                        "exact_action_comparisons": compared,
                        "simulator_steps": len(policy_times),
                        "mean_packaged_action_ms": float(np.mean(packaged_action_times) * 1000),
                        "mean_bang_bang_action_ms": float(np.mean(reference_action_times) * 1000),
                        "action_time_ratio_vs_bang_bang": float(np.mean(packaged_action_times) / np.mean(reference_action_times)),
                        "mean_comparison_and_validation_ms": float(np.mean(policy_times) * 1000)})
        print(f"PASS {building}/{weather}: {compared} exact action comparisons", flush=True)
        env.close()

    report = {"policy_version": version.upper(),
              "notebook_sha256": manifest["notebook_sha256"],
              "source_hashes": manifest.get("source_hashes", {manifest["source_path"]: manifest["source_sha256"]}),
              "offline_policy_checks": "passed", "external_network_blocked": True,
              "notebook_code_cells_compile": True, "scenarios": results,
              "official_gateway_installed_locally": importlib.util.find_spec("kaggle_evaluation") is not None,
              "gateway_transport_tested": False, "kaggle_execution_verified": False,
              "runtime_scope": "Local calls on identical observations; not official gateway/rollout runtime certification.",
              "note": "Adapter interface checked with a contract stand-in; official gateway not executed."}
    (output / "local_validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

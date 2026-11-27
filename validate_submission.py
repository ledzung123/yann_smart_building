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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("v2", "v3", "v4"), default="v2")
    version = parser.parse_args().version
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

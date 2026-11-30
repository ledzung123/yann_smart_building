"""Build a self-contained controller notebook using the existing gateway entrypoint."""

import argparse
import ast
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform


ROOT = Path(__file__).resolve().parent
POLICY = ROOT / "smart_buildings/baselines/transfer_policy.py"
OUTPUT = ROOT / "submission"
TEMPLATE_URL = "https://www.kaggle.com/code/ayushrai1114/transferpolicy-notebook"


def cell(kind, cell_id, source):
    result = {"cell_type": kind, "id": cell_id, "metadata": {},
              "source": source.splitlines(keepends=True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def paper_source_bundle():
    """Inline the three frozen v1r modules, preserving functions and constants."""
    report_path = ROOT / "results/paper_v1r/step8_confirmation_building4/comparison.json"
    report = json.loads(report_path.read_text())
    if (report.get("status") != "complete" or report.get("gate_passed") is not True or
            report.get("candidate_unchanged_since_step5") is not True or
            report.get("decision") != "proceed_to_runtime_offline_packaging"):
        raise ValueError("Paper packaging requires passed frozen confirmation")
    hashes, parts = {}, []
    allowed_project = {"smart_buildings.baselines.paper_v1r_model",
                       "smart_buildings.baselines.paper_v1r_control"}
    for name in ("model", "control", "policy"):
        relative = f"smart_buildings/baselines/paper_v1r_{name}.py"
        raw = (ROOT / relative).read_bytes()
        hashes[relative] = hashlib.sha256(raw).hexdigest()
        if hashes[relative] != report["candidate_source_hashes"][relative]:
            raise ValueError(f"Frozen paper controller changed: {relative}")
        tree = ast.parse(raw.decode("utf-8-sig"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                modules = [node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
                if not set(modules) <= {"numpy", "scipy"} | allowed_project:
                    raise ValueError(f"Review paper dependency: {modules}")
        nodes = [node for node in tree.body if not (
            isinstance(node, ast.ImportFrom) and node.module in allowed_project)]
        parts.append(ast.unparse(ast.Module(body=nodes, type_ignores=[])))
    return "\n\n".join(parts) + "\n", hashes, report_path


def build(version="v2"):
    output = OUTPUT if version == "v2" else OUTPUT / version
    label = version.upper()
    controller = {"v2": "TransferPolicy", "v3": "TransferPolicyV3",
                  "v4": "TransferPolicyV4PressureOnly", "mpc": "AdaptiveMPCPolicy",
                  "paper_v1r": "PaperV1RPolicy"}[version]
    if version == "mpc":
        from experiments.screen_adaptive_mpc import check_frozen_prototype
        check_frozen_prototype(ROOT / "results/adaptive_mpc/step2b_screen_checked/comparison.json")
        confirmation = json.loads((ROOT / "results/adaptive_mpc/step5b_confirmation_building4/comparison.json").read_text())
        if confirmation.get("gate_passed") is not True or confirmation.get("prototype_unchanged") is not True:
            raise ValueError("MPC packaging requires passed frozen-controller confirmation")
    source_bytes = POLICY.read_bytes()
    source_hashes = {str(POLICY.relative_to(ROOT)).replace("\\", "/"):
                     hashlib.sha256(source_bytes).hexdigest()}
    tree = ast.parse(source_bytes.decode("utf-8-sig"))
    # V3 needs its unchanged V2 base; no local-project imports ship to Kaggle.
    selected = [node for node in tree.body
                if isinstance(node, (ast.Import, ast.ImportFrom))
                or isinstance(node, ast.ClassDef) and node.name == "TransferPolicy"]
    imports = [node for node in selected if isinstance(node, (ast.Import, ast.ImportFrom))]
    for node in imports:
        modules = [node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
        if not set(modules) <= {"collections.abc", "typing", "numpy"}:
            raise ValueError(f"Review new policy dependencies before packaging: {modules}")
    embedded = ast.unparse(ast.Module(body=selected, type_ignores=[])) + "\n"
    if version in ("v3", "v4", "mpc"):
        v3_path = ROOT / "smart_buildings/baselines/transfer_policy_v3.py"
        v3_bytes = v3_path.read_bytes()
        v3_tree = ast.parse(v3_bytes.decode("utf-8-sig"))
        classes = [node for node in v3_tree.body
                   if isinstance(node, ast.ClassDef) and node.name == "TransferPolicyV3"]
        if len(classes) != 1:
            raise ValueError("Expected exactly one V3 controller")
        # Fail if future V3 dependencies change instead of silently dropping them.
        for node in v3_tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)) and not (
                isinstance(node, ast.ImportFrom)
                and node.module == "smart_buildings.baselines.transfer_policy"
                and [(a.name, a.asname) for a in node.names] == [("TransferPolicy", None)]
            ):
                raise ValueError("Review new V3 dependencies before packaging")
        embedded += ast.unparse(ast.Module(body=classes, type_ignores=[])) + "\n"
        source_hashes[str(v3_path.relative_to(ROOT)).replace("\\", "/")] = hashlib.sha256(v3_bytes).hexdigest()
    if version in ("v4", "mpc"):
        v4_path = ROOT / "smart_buildings/baselines/transfer_policy_v4.py"
        v4_bytes = v4_path.read_bytes()
        v4_tree = ast.parse(v4_bytes.decode("utf-8-sig"))
        for node in v4_tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)) and not (
                isinstance(node, ast.ImportFrom)
                and node.module == "smart_buildings.baselines.transfer_policy_v3"
                and [(a.name, a.asname) for a in node.names] == [("TransferPolicyV3", None)]
            ):
                raise ValueError("Review new V4 dependencies before packaging")
        full = next(node for node in v4_tree.body
                    if isinstance(node, ast.ClassDef) and node.name == "TransferPolicyV4")
        constants = {node.targets[0].id: ast.literal_eval(node.value) for node in full.body
                     if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                     and node.targets[0].id in ("MIN_AIR_PRESSURE_PA", "MAX_AIR_PRESSURE_PA")}
        if set(constants) != {"MIN_AIR_PRESSURE_PA", "MAX_AIR_PRESSURE_PA"}:
            raise ValueError("Expected both V4 air-pressure constants")

        class InlinePressureConstants(ast.NodeTransformer):
            def visit_Attribute(self, node):
                if isinstance(node.value, ast.Name) and node.value.id == "TransferPolicyV4":
                    if node.attr not in constants:
                        raise ValueError(f"Review new V4 dependency: {node.attr}")
                    return ast.copy_location(ast.Constant(constants[node.attr]), node)
                return self.generic_visit(node)

        classes = [node for node in v4_tree.body if isinstance(node, ast.ClassDef)
                   and node.name == "TransferPolicyV4PressureOnly"]
        if len(classes) != 1:
            raise ValueError("Expected exactly one pressure-only controller")
        # Embed only the selected variant, substituting its two source constants.
        # The rejected hysteresis/dwell controllers do not ship in this notebook.
        selected_v4 = InlinePressureConstants().visit(ast.Module(body=classes, type_ignores=[]))
        embedded += ast.unparse(ast.fix_missing_locations(selected_v4)) + "\n"
        source_hashes[str(v4_path.relative_to(ROOT)).replace("\\", "/")] = hashlib.sha256(v4_bytes).hexdigest()
    if version == "mpc":
        # Retain only dependency classes used by the frozen selected controller.
        dependencies = [
            ("transfer_policy_v5.py", {"TransferPolicyV5Tuned"},
             {"numpy", "smart_buildings.baselines.transfer_policy_v4"}),
            ("adaptive_thermal_model.py", {"AdaptiveThermalModel"}, {"numpy"}),
            ("adaptive_mpc_policy.py", {"GuardedThermalModel", "AdaptiveMPCPolicy"},
             {"numpy", "smart_buildings.baselines.adaptive_thermal_model",
              "smart_buildings.baselines.transfer_policy_v5"}),
        ]
        for filename, names, allowed_imports in dependencies:
            path = ROOT / "smart_buildings/baselines" / filename
            raw = path.read_bytes()
            tree = ast.parse(raw.decode("utf-8-sig"))
            for node in tree.body:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    modules = [node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
                    if not set(modules) <= allowed_imports:
                        raise ValueError(f"Review new MPC dependency: {modules}")
            nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in names
                     or isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "V5_PARAMETERS" for t in n.targets)]
            if {n.name for n in nodes if isinstance(n, ast.ClassDef)} != names:
                raise ValueError(f"Missing packaged classes: {filename}")
            embedded += ast.unparse(ast.Module(body=nodes, type_ignores=[])) + "\n"
            source_hashes[str(path.relative_to(ROOT)).replace("\\", "/")] = hashlib.sha256(raw).hexdigest()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    if version == "mpc":
        source_hash = source_hashes["smart_buildings/baselines/adaptive_mpc_policy.py"]
    if version == "paper_v1r":
        embedded, source_hashes, confirmation_path = paper_source_bundle()
        source_hash = source_hashes["smart_buildings/baselines/paper_v1r_policy.py"]
    bootstrap = '''import sys
from pathlib import Path

COMPETITION_DATA_FOLDER = "/kaggle/input/competitions/neurips-2026-smart-buildings/"
competition_root = Path(COMPETITION_DATA_FOLDER)
if not competition_root.is_dir():
    raise FileNotFoundError(
        "Attach the Smart Buildings competition input in Kaggle before running this notebook."
    )
# The second path is the one used in the organizer's TransferPolicy Notebook.
for folder in (competition_root, competition_root / "kaggle_evaluation"):
    sys.path.insert(0, str(folder))
from kaggle_evaluation import smart_buildings_inference_server
'''
    adapter = '''class SubmissionPolicy(smart_buildings_inference_server.Policy):
    """Adapt the unchanged local controller to the official policy base."""

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self._controller = CONTROLLER_CLASS(building_meta_data, action_spec)

    def get_action(self, obs):
        return self._controller.get_action(obs)
'''
    adapter = adapter.replace("CONTROLLER_CLASS", controller)
    if version == "paper_v1r":
        adapter = '''class SubmissionPolicy(smart_buildings_inference_server.Policy):
    """Gateway contract guard around the unchanged frozen v1r controller."""
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self._occupancy_index = building_meta_data["observation_field_names"].index("num_occupants")
        self._occupancy_norm = float(building_meta_data.get("occupancy_normalization_constant", 0.))
        self._controller = PaperV1RPolicy(building_meta_data, action_spec)

    def get_action(self, obs):
        count = float(obs[self._occupancy_index]) * (self._occupancy_norm + 1) + self._occupancy_norm
        if not np.isfinite(count) or count < -.001:
            raise ValueError("Gateway occupancy contract mismatch: expected raw counts or an explicit "
                             "occupancy_normalization_constant in metadata. Inspect gateway normalization "
                             "before submitting; do not silently guess its scale.")
        return self._controller.get_action(obs)
'''
    launch = '''smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run(
    competition_data_folder=COMPETITION_DATA_FOLDER,
)
'''
    notebook = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "smart_buildings": {"policy_version": label, "source_sha256": source_hash,
                                "source_hashes": source_hashes,
                                "template_url": TEMPLATE_URL},
        },
        "cells": [
            cell("markdown", "intro", f"""# Smart Buildings — TransferPolicy {label}

Fixed cooling supply-air setpoint: **290 K (16.85 C)**. No learned weights.

Entrypoint follows the [organizer's TransferPolicy Notebook]({TEMPLATE_URL}).
The embedded policy is generated from the local {label} controller without changing
its control decisions. Source SHA-256: `{source_hash}`.

Attach the **Smart Buildings Competition** input. Select **CPU** and disable
**Internet** before Save Version / Run All. The final cell invokes the official
gateway: an ordinary run uses the public example; submission uses hidden scenarios.

Based on the Apache-2.0 starter kit:
https://github.com/smart-buildings-2026/starter-kit .
Preserve its license and attribution when redistributing.
"""),
            cell("code", "gateway-import", bootstrap),
            cell("code", f"{version}-controller", embedded),
            cell("code", "gateway-adapter", adapter),
            cell("code", "gateway-launch", launch),
        ],
    }
    if version in ("v3", "v4"):
        notebook["cells"][0]["source"] += [
            "\nV3: heating-zone physical damper request is 0.5 times V2; "
            "reheat and cooling rules are unchanged. No tuning in this notebook.\n"
        ]
    if version == "v4":
        notebook["cells"][0]["source"] += [
            "\nV4 selected variant: transfer_v4_pressure. V3 switching and thermal rules; "
            "AHU air pressure follows the largest physical damper request. "
            "No hysteresis or minimum dwell. Source constants are embedded as literals.\n"
        ]
    if version == "mpc":
        notebook["cells"][0] = cell("markdown", "intro", f"""# Smart Buildings — Adaptive MPC

Frozen observation-only adaptive thermal model, approximate one-step predictive
controller and selected V5 fallback. Online RLS learning starts fresh for each
building; no saved weights, training data, building IDs or external files.
This is not reinforcement learning. The rejected uncertainty-margin variant is excluded.

Attach the **Smart Buildings Competition** input. Select **CPU**, turn **Internet off**,
then Save Version / Run All. The final cell invokes the organizer gateway;
ordinary runs use its example, competition submissions use hidden scenarios.
The policy requires only NumPy; the gateway comes from competition input.

Entrypoint: [organizer template]({TEMPLATE_URL}). Based on the
[Apache-2.0 starter kit](https://github.com/smart-buildings-2026/starter-kit);
preserve its license and NOTICE when redistributing.
Local validation is not a Kaggle score or certification of official runtime.
Controller source SHA-256: `{source_hash}`.
""")
    if version == "paper_v1r":
        notebook["cells"][0] = cell("markdown", "intro", f"""# Smart Buildings — reconstructed v1r controller

Reconstruction from [arXiv:2611.33656v1](https://arxiv.org/html/2611.33656v1):
floor-plan prior, online RLS, observation-lag compensation, H=2 planner,
analytic plant mapping, schedule, optimal start, night flush and evening trim.
This is not the authors' code, a reproduction of every experiment, or v1s–v1y.
Some implementation details are explicit reconstruction assumptions. No RL,
saved fits, building IDs or weather labels. Online state resets per scenario.

Attach the competition input; select CPU and turn Internet off. Save Version /
Run All first, then submit that completed version. NumPy and SciPy must already
be installed. No project checkout or extra data files are required.

The local occupancy contract is raw counts unless metadata explicitly supplies
`occupancy_normalization_constant`. The adapter rejects negative decoded counts
so an incompatible gateway scale is caught early. Local checks do not certify
the real Kaggle gateway or hidden-scenario runtime.

Entrypoint follows the [competition template]({TEMPLATE_URL}). Based on the
[Apache-2.0 starter kit](https://github.com/smart-buildings-2026/starter-kit);
preserve LICENSE and NOTICE when redistributing. Source SHA-256: `{source_hash}`.
""")
    output.mkdir(parents=True, exist_ok=True)
    notebook_path = output / f"transfer_{version}.ipynb"
    notebook_path.write_text(json.dumps(notebook, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / f"policy_{version}.py").write_text(embedded, encoding="utf-8")
    manifest = {
        "policy_version": label, "template_url": TEMPLATE_URL,
        "controller_class": controller,
        "policy_variant": "adaptive_mpc_step2b" if version == "mpc" else "transfer_v4_pressure" if version == "v4" else version,
        "source_hashes": source_hashes,
        "source_path": "smart_buildings/baselines/adaptive_mpc_policy.py" if version == "mpc" else "smart_buildings/baselines/transfer_policy.py",
        "source_sha256": source_hash,
        "embedded_policy_sha256": hashlib.sha256(embedded.encode()).hexdigest(),
        "notebook_sha256": hashlib.sha256(notebook_path.read_bytes()).hexdigest(),
        "build_python": platform.python_version(),
        "inference_dependencies": {"numpy": importlib.metadata.version("numpy")},
        "gateway_dependency": "kaggle_evaluation supplied by the competition input",
        "learned_weights": [], "policy_random_seeds": [],
        "policy_is_deterministic": True, "internet_required_by_policy": False,
        "kaggle_execution_verified": False,
    }
    if version == "mpc":
        manifest.update(online_learning="RLS from current episode observations only; reset per policy instance",
                        confirmation_sha256=hashlib.sha256((ROOT / "results/adaptive_mpc/step5b_confirmation_building4/comparison.json").read_bytes()).hexdigest(),
                        builder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if version == "paper_v1r":
        manifest.update(source_path="smart_buildings/baselines/paper_v1r_policy.py",
                        policy_variant="paper_v1r_reconstruction",
                        reference="https://arxiv.org/html/2611.33656v1",
                        reproduction_scope="Main v1r controller from published specification; not entire paper or author-code equivalence",
                        inference_dependencies={name: importlib.metadata.version(name) for name in ("numpy", "scipy")},
                        online_learning="RLS and episode-local controller state; reset per policy instance",
                        occupancy_contract="Raw counts by default; explicit metadata constant supported; adapter fails on negative decoded counts",
                        confirmation_sha256=hashlib.sha256(confirmation_path.read_bytes()).hexdigest(),
                        builder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        gateway_transport_tested=False, official_runtime_certified=False)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Built {notebook_path}")
    print(f"Source SHA-256: {source_hash}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("v2", "v3", "v4", "mpc", "paper_v1r"), default="v2")
    build(parser.parse_args().version)

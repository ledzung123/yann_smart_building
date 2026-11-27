"""Build a self-contained V2/V3/V4 notebook using the existing gateway entrypoint."""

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


def build(version="v2"):
    output = OUTPUT if version == "v2" else OUTPUT / version
    label = version.upper()
    controller = {"v2": "TransferPolicy", "v3": "TransferPolicyV3",
                  "v4": "TransferPolicyV4PressureOnly"}[version]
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
    if version in ("v3", "v4"):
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
    if version == "v4":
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
    source_hash = hashlib.sha256(source_bytes).hexdigest()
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
    output.mkdir(parents=True, exist_ok=True)
    notebook_path = output / f"transfer_{version}.ipynb"
    notebook_path.write_text(json.dumps(notebook, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / f"policy_{version}.py").write_text(embedded, encoding="utf-8")
    manifest = {
        "policy_version": label, "template_url": TEMPLATE_URL,
        "controller_class": controller,
        "policy_variant": "transfer_v4_pressure" if version == "v4" else version,
        "source_hashes": source_hashes,
        "source_path": "smart_buildings/baselines/transfer_policy.py",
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
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Built {notebook_path}")
    print(f"Source SHA-256: {source_hash}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("v2", "v3", "v4"), default="v2")
    build(parser.parse_args().version)

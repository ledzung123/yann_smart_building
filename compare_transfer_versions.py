"""Compare V1/V2 diagnostic rollouts with matched scenarios and horizons.

Run after evaluating transfer_v1, transfer and pid_water, for example:
    python compare_transfer_versions.py results/policy_v2_7days --steps 2016

This reports diagnostic mean loss, not an official leaderboard score.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


POLICIES = ("transfer_v1", "transfer", "pid_water")
LABELS = {"transfer_v1": "V1: variable cooling target",
          "transfer": "V2: fixed 290 K target", "pid_water": "PID water baseline"}
COLORS = {"transfer_v1": "#b5653b", "transfer": "#137c66", "pid_water": "#3666b0"}


def compare(root: Path, expected_steps: int) -> None:
    scenarios = sorted({p.parent.parent for p in root.glob("building_*/*/*/summary.json")})
    if not scenarios:
        raise ValueError(f"No evaluation summaries under {root}")
    # Resolve and validate every run before writing any comparison outputs.
    runs = {}
    rows = []
    for scenario in scenarios:
        reference = None
        for policy in POLICIES:
            folder = scenario / policy
            summary = json.loads((folder / "summary.json").read_text())
            times = pd.read_csv(folder / "timeseries.csv")
            components = pd.read_csv(folder / "reward_components.csv")
            ahus = pd.read_csv(folder / "ahu_log.csv")
            if not (summary["total_steps"] == len(times) == len(components)
                    == len(ahus) == expected_steps):
                raise ValueError(f"Mismatched episode length: {folder}")
            if reference is not None:
                pd.testing.assert_series_equal(times.timestamp, reference.timestamp)
                np.testing.assert_allclose(times.occupancy, reference.occupancy)
            reference = times
            zone_columns = [c for c in times if c.startswith("zone_") and c.endswith("_temp")]
            temps = times[zone_columns] - 273.15
            occupied = times.occupancy > 0
            run_commands = ahus.filter(like="ahu_run_cmds_")
            row = {
                "scenario": f"{scenario.parent.name}/{scenario.name}", "policy": policy,
                "steps": len(times), "total_reward": summary["total_reward"],
                "mean_loss": -summary["total_reward"] / len(times),
                "comfort_loss": -summary["productivity_weight"] * components.normalized_productivity_regret.sum(),
                "energy_loss": summary["energy_weight"] * components.normalized_energy_cost.sum(),
                "carbon_loss": summary["carbon_weight"] * components.normalized_carbon_emission.sum(),
                "energy_cost_usd": (components.electricity_energy_cost + components.natural_gas_energy_cost).sum(),
                "carbon_kg": components.carbon_emitted.sum(),
                "occupied_steps": int(occupied.sum()),
                "mean_zone_step_change_k": temps.diff().abs().iloc[1:].to_numpy().mean(),
                "occupied_zone_step_change_k": temps.diff().abs().loc[occupied].to_numpy().mean(),
                "ahu_switches": int(run_commands.diff().abs().fillna(0).to_numpy().sum()),
                "outside_min_c": ahus.outside_air.min() - 273.15,
                "outside_max_c": ahus.outside_air.max() - 273.15,
            }
            np.testing.assert_allclose(-row["total_reward"],
                                       row["comfort_loss"] + row["energy_loss"] + row["carbon_loss"],
                                       rtol=1e-4, atol=1e-4)
            rows.append(row)
            runs[scenario, policy] = times, temps

    table = pd.DataFrame(rows)
    changes = []
    for scenario, group in table.groupby("scenario"):
        indexed = group.set_index("policy")
        before, after = indexed.loc["transfer_v1"], indexed.loc["transfer"]
        changes.append({
            "scenario": scenario,
            "v2_loss_reduction_percent": 100 * (before.mean_loss - after.mean_loss) / before.mean_loss,
            "v2_energy_cost_reduction_percent": 100 * (before.energy_cost_usd - after.energy_cost_usd) / before.energy_cost_usd,
            "v2_step_variation_reduction_percent": 100 * (
                before.mean_zone_step_change_k - after.mean_zone_step_change_k
            ) / before.mean_zone_step_change_k,
        })
    table.to_csv(root / "comparison.csv", index=False)
    (root / "comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (root / "changes.json").write_text(json.dumps(changes, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(3, len(scenarios), figsize=(7 * len(scenarios), 10),
                             sharex="col", squeeze=False, layout="constrained")
    for col, scenario in enumerate(scenarios):
        for policy in POLICIES:
            times, temps = runs[scenario, policy]
            hours = (np.arange(len(times)) + 1) / 12
            axes[0, col].plot(hours, -times.reward.cumsum(), color=COLORS[policy], label=LABELS[policy])
            axes[1, col].plot(hours, temps.mean(axis=1), color=COLORS[policy], label=LABELS[policy])
            if policy == "transfer":
                axes[1, col].fill_between(hours, temps.min(axis=1), temps.max(axis=1),
                                         color=COLORS[policy], alpha=0.12, label="V2 zone min-max")
                axes[2, col].plot(hours, times.occupancy, color="#6e599c")
        axes[0, col].set_title(f"{scenario.parent.name} / {scenario.name}", fontweight="bold")
        axes[0, col].set_ylabel("Cumulative loss (lower is better)")
        axes[1, col].set_ylabel("Zone temperature (C)")
        axes[2, col].set_ylabel("Building occupancy")
        axes[2, col].set_xlabel("Simulated hours since start")
        for ax in axes[:, col]:
            ax.grid(alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0, col].legend(fontsize=8)
        axes[1, col].legend(fontsize=8)
    fig.suptitle(f"Transfer policy V2: {expected_steps / 288:g} simulated days\n"
                 "Only the cooling supply-air target rule changed; diagnostic comparison", fontsize=14)
    fig.savefig(root / "comparison.png", dpi=150)
    plt.close(fig)
    project = Path(__file__).resolve().parent
    files = ["smart_buildings/baselines/transfer_policy.py", "smart_buildings/evaluate.py"]
    (root / "source_hashes.json").write_text(json.dumps({
        name: hashlib.sha256((project / name).read_bytes()).hexdigest() for name in files
    }, indent=2), encoding="utf-8")
    print(table.round(5).to_string(index=False))
    print("\nV2 change against V1 (positive = reduction):")
    print(pd.DataFrame(changes).round(3).to_string(index=False))
    print(f"\nChart: {root / 'comparison.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--steps", type=int, default=2016)
    args = parser.parse_args()
    compare(args.results_dir, args.steps)

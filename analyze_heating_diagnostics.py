"""Analyze saved development rollouts without simulating or altering a policy.

Loads two development environments only to recover exact zone ordering and
the configured schedule. Does not step the simulator or inspect held-out scores.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from smart_buildings import evaluate as ev

ROOT = Path(__file__).resolve().parent


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_split(plan):
    groups = [set(plan[k]) for k in (
        "development_buildings", "validation_buildings", "final_check_buildings")]
    assert all(not a & b for i, a in enumerate(groups) for b in groups[i + 1:])
    available = {p.stem for p in (ROOT / "smart_buildings/buildings").glob("*.yaml")}
    assert set.union(*groups) == available
    for group, scenarios in ((groups[0], plan["screening"]["scenarios"]),
                             (groups[1], plan["validation"]["first_gate"])):
        for scenario in scenarios:
            assert scenario.split("/")[0] in group
            assert (ROOT / "smart_buildings/training_scenarios" / scenario / "config.gin").is_file()


def analyze_scenario(results, scenario):
    folder = results / scenario / "transfer"
    times = pd.read_csv(folder / "timeseries.csv")
    ahu = pd.read_csv(folder / "ahu_log.csv")
    reward = pd.read_csv(folder / "reward_components.csv")
    zone_totals = pd.read_csv(folder / "zone_diagnostics.csv")
    summary = json.loads((folder / "summary.json").read_text())
    assert len(times) == len(ahu) == len(reward) == 8640
    stamps = pd.to_datetime(times.timestamp)
    assert stamps.equals(pd.to_datetime(ahu.timestamp))
    assert stamps.equals(pd.to_datetime(reward.timestamp))
    np.testing.assert_allclose(times.occupancy, reward.total_occupancy)
    config = ROOT / "smart_buildings/training_scenarios" / scenario / "config.gin"
    env = ev.load_hybrid_environment(config)
    env.metrics_path = None
    hvac = env.building.simulator._hvac
    vavs = list(hvac.vavs.items())
    mapping = [(i, vav_id, hvac._vav_id_to_zones[vav_id][0])
               for i, (vav_id, _) in enumerate(vavs)]
    assert len(vavs) == len(zone_totals)
    assert set(z for _, _, z in mapping) == set(zone_totals.zone_id)
    schedule = hvac.schedule
    # VAV temperature is sensed at the beginning of a step and tracker saves
    # it at the end. These times describe the saved sensor, not reward-zone
    # temperatures or the precise timestamp of the previous policy command.
    sensed_at = stamps - pd.Timedelta(seconds=env.building.simulator._time_step_sec)
    windows = np.array([schedule.get_temperature_window(t) for t in sensed_at])
    comfort_mode = np.array([schedule.is_comfort_mode(t) for t in sensed_at])
    temps = times[[f"zone_{i}_temp" for i in range(len(vavs))]].to_numpy()
    low = np.maximum(windows[:, :1] - temps, 0)
    high = np.maximum(temps - windows[:, 1:] , 0)
    occupied = times.occupancy.to_numpy() > 0
    # This is explicitly a building-occupancy proxy, not per-zone occupancy.
    mask = np.broadcast_to(occupied[:, None], temps.shape)
    any_cold = (low > 0).any(axis=1)
    any_hot = (high > 0).any(axis=1)
    air_columns = [c for c in ahu if c.startswith("ahu_run_cmds_")]
    run = ahu[air_columns].to_numpy()
    weights = summary["productivity_weight"] + summary["energy_weight"] + summary["carbon_weight"]
    comfort_loss = -summary["productivity_weight"] * reward.normalized_productivity_regret.sum() / weights
    energy_loss = summary["energy_weight"] * reward.normalized_energy_cost.sum() / weights
    carbon_loss = summary["carbon_weight"] * reward.normalized_carbon_emission.sum() / weights
    np.testing.assert_allclose(comfort_loss, zone_totals.comfort_loss.sum(), rtol=1e-5)
    np.testing.assert_allclose(comfort_loss + energy_loss + carbon_loss, -summary["total_reward"], rtol=1e-5)
    occupancy_grid_count = int(mask.sum())
    transitions = np.flatnonzero(comfort_mode & ~np.roll(comfort_mode, 1))
    transitions = transitions[transitions > 0]
    row = {"scenario": scenario, "steps": len(times), "zones": len(vavs),
        "occupied_building_steps": int(occupied.sum()), "comfort_mode_steps": int(comfort_mode.sum()),
        "cold_zone_samples_fraction_when_building_occupied": float(((low > 0) & mask).sum() / occupancy_grid_count),
        "hot_zone_samples_fraction_when_building_occupied": float(((high > 0) & mask).sum() / occupancy_grid_count),
        "mean_cold_deviation_k_when_building_occupied": float(low[mask].mean()),
        "mean_hot_deviation_k_when_building_occupied": float(high[mask].mean()),
        "mean_zone_temp_c_when_building_occupied": float(temps[mask].mean() - 273.15),
        "mean_cold_deviation_first_hour_after_comfort_start_k": float(np.mean(
            [low[i:min(i + 12, len(low))].mean() for i in transitions])) if len(transitions) else None,
        "cold_and_hot_zone_coexistence_fraction": float((any_cold & any_hot).mean()),
        "ahu_on_fraction": float(run.mean()),
        "ahu_switches": int(np.abs(np.diff(run, axis=0)).sum()),
        "comfort_loss": float(comfort_loss), "energy_loss": float(energy_loss), "carbon_loss": float(carbon_loss),
        "electricity_cost_usd": float(reward.electricity_energy_cost.sum()),
        "gas_cost_usd": float(reward.natural_gas_energy_cost.sum()),
        "comfort_band_k": list(schedule.comfort_temp_window), "eco_band_k": list(schedule.eco_temp_window),
        "outside_min_c": float(ahu.outside_air.min() - 273.15),
        "outside_max_c": float(ahu.outside_air.max() - 273.15)}
    zone_rows = []
    for i, vav_id, zone_id in mapping:
        persisted = zone_totals.loc[zone_totals.zone_id == zone_id].iloc[0]
        zone_rows.append({"scenario": scenario, "zone_id": zone_id, "vav_id": vav_id,
            "timeseries_column": f"zone_{i}_temp", "comfort_loss": float(persisted.comfort_loss),
            "occupied_person_minutes_outside_fraction": float(persisted.outside_band_occupancy_fraction),
            "cold_fraction_when_building_occupied": float((low[occupied, i] > 0).mean()),
            "hot_fraction_when_building_occupied": float((high[occupied, i] > 0).mean()),
            "mean_cold_deviation_when_building_occupied_k": float(low[occupied, i].mean())})
    files = {str(p.relative_to(ROOT)): hash_file(p) for p in
             (config, folder / "timeseries.csv", folder / "ahu_log.csv",
              folder / "reward_components.csv", folder / "zone_diagnostics.csv")}
    env.close()
    return row, zone_rows, files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results/full_v1_v2")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/heating_diagnostics")
    args = parser.parse_args()
    args.results_dir = args.results_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    plan = json.loads((ROOT / "experiments/evaluation_split.json").read_text())
    validate_split(plan)
    policy = ROOT / "smart_buildings/baselines/transfer_policy.py"
    policy_hash = hash_file(policy)
    rows, zones, sources = [], [], {}
    for scenario in ("building_train_1/fairbanks_1", "building_train_2/fairbanks_2"):
        row, detail, hashes = analyze_scenario(args.results_dir, scenario)
        rows.append(row)
        zones.extend(detail)
        sources.update(hashes)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    assert hash_file(policy) == policy_hash
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "scenario_diagnostics.csv", index=False)
    pd.DataFrame(zones).sort_values("comfort_loss", ascending=False).to_csv(
        args.output_dir / "zone_diagnostics.csv", index=False)
    (args.output_dir / "provenance.json").write_text(json.dumps({"policy_sha256": policy_hash,
        "analyzer_sha256": hash_file(Path(__file__)), "source_files": sources,
        "simulation_steps_run": 0, "zone_temperature_alignment": "start of step = logged timestamp minus 5 minutes",
        "occupancy_caveat": "Instantaneous temperature metrics use building occupancy > 0, not zone occupancy.",
        "ahu_supply_caveat": "Tracker supply-air log recomputes a whole-building return temperature; not the true per-AHU mixed supply."},
        indent=2), encoding="utf-8")
    lines = ["# Chia tập đánh giá và chẩn đoán Fairbanks", "", "Ngày chốt: 26/11/2026.", "",
        "## Tập dữ liệu", "",
        "- Phát triển: building 1–2; đã xem kết quả, dùng để chẩn đoán và chọn tham số.",
        "- Validation: building 4 và 7; ưu tiên cặp Fairbanks/Phoenix của building 7 khi có ứng viên vượt sàng lọc. "
        "Building 4 dùng xác nhận cấu trúc khác. Không quét tham số trên validation.",
        "- Kiểm tra cuối: building 5 và 8; chỉ dùng sau khi chốt policy/tham số. "
        "Building 8 từng có kiểm tra interface ngắn, chưa dùng điểm để chọn phương pháp.",
        "- Chia theo tòa nhà, không bảo đảm trạm thời tiết mới. Cùng trạm có thể xuất hiện ở các nhóm với strip khác nhau.",
        "- Cấu hình máy đọc được: [evaluation_split.json](../experiments/evaluation_split.json). "
        "Sàng lọc 2016 bước trên building 1/Fairbanks và Phoenix; tái dùng đúng tiền tố V2, không lấy summary 8640 bước để so.", "",
        "## Bằng chứng từ log V2 đã có", "",
        "Không chạy bước mô phỏng mới. Nạp môi trường chỉ để lấy mapping zone và lịch setpoint chính xác.", "",
        "Các phần trăm nhiệt độ dưới đây xét mọi zone khi tòa nhà có người; không phải thống kê occupancy từng zone. "
        "Comfort loss từng zone vẫn lấy từ phân rã reward có occupancy zone đã lưu.", "",
        "| Scenario | Mẫu zone dưới dải khi tòa nhà có người | Trên dải | Thiếu nhiệt trung bình (K) | AHU bật |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for r in rows:
        lines.append(f"| {r['scenario']} | {r['cold_zone_samples_fraction_when_building_occupied']:.1%} | "
            f"{r['hot_zone_samples_fraction_when_building_occupied']:.1%} | "
            f"{r['mean_cold_deviation_k_when_building_occupied']:.2f} | {r['ahu_on_fraction']:.1%} |")
    lines.extend(["", "| Scenario | Comfort loss | Energy loss | Carbon loss | Điện (USD mô phỏng) | Gas (USD mô phỏng) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for r in rows:
        lines.append(f"| {r['scenario']} | {r['comfort_loss']:.2f} | {r['energy_loss']:.2f} | "
            f"{r['carbon_loss']:.2f} | {r['electricity_cost_usd']:.2f} | {r['gas_cost_usd']:.2f} |")
    lines.extend(["", "## Diễn giải", "",
        "- Building 1 chủ yếu thiếu nhiệt dù AHU gần như luôn bật; chưa có cơ sở coi việc tắt AHU quá nhiều "
        "hoặc giảm áp suất bơm là lời giải chính cho trường hợp này.",
        f"- Building 2 có cả lệch lạnh và lệch nóng; hai loại zone cùng xuất hiện trong "
        f"{rows[1]['cold_and_hot_zone_coexistence_fraction']:.1%} số bước toàn episode. "
        "Cần kiểm tra phối hợp gió chung và reheat cục bộ, không chỉ tăng sưởi cho mọi zone.",
        f"- Độ thiếu nhiệt trung bình trong giờ đầu sau chuyển sang comfort là "
        f"{rows[0]['mean_cold_deviation_first_hour_after_comfort_start_k']:.2f} K và "
        f"{rows[1]['mean_cold_deviation_first_hour_after_comfort_start_k']:.2f} K. "
        "Có dấu hiệu phục hồi nhiệt đầu giờ cần xem thêm; chưa phải chứng minh preheat là thay đổi tốt nhất.",
        "", "## Giới hạn và quyết định tiếp theo", "",
        "- Log cũ không lưu lịch sử damper/reheat, áp suất và nhiệt độ nước thực, hoặc nhiệt độ gió sau reheat. "
        "Chưa phân biệt chắc chắn bão hòa công suất với điều khiển chưa phù hợp.",
        "- Không dùng nhiệt độ gió cấp trong AHU log như số đo chính xác: tracker tính từ nhiệt độ hồi trung bình "
        "cả tòa nhà; simulator dùng trung bình theo lưu lượng từng AHU.",
        "- Source cho thấy reheat bị giới hạn nhiệt độ gió ra 308,15 K (35°C); áp suất bơm hiện được yêu cầu 20 bar "
        "khi có nhu cầu sưởi. Đây là cơ chế và tham số cần kiểm tra, chưa chứng minh giảm áp suất sẽ cải thiện.",
        "- Bước kế tiếp: một rollout chẩn đoán ngắn trên development, ghi đúng các biến còn thiếu và giữ nguyên V2. "
        "Sau khi xác định nguyên nhân mới chọn một thay đổi cho V3. Không khởi chạy đợt dài trong bước này.", "",
        "Chạy lại: `python analyze_heating_diagnostics.py`. Chi tiết số liệu và hash nguồn nằm trong "
        "`results/heating_diagnostics/`. Script: [analyze_heating_diagnostics.py](../analyze_heating_diagnostics.py).", ""])
    if (ROOT / "docs/heating-trace.md").exists():
        lines.extend(["Lượt đo bổ sung 720 bước đã hoàn tất sau báo cáo này: xem "
                      "[kết quả trace V2 và quyết định thí nghiệm V3](heating-trace.md).", ""])
    (ROOT / "docs/heating-diagnostics.md").write_text("\n".join(lines), encoding="utf-8")
    print("Saved docs/heating-diagnostics.md; no simulation steps or policy changes.", flush=True)


if __name__ == "__main__":
    main()

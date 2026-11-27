"""Wait for existing building-2 workers, then report the two-building experiment.

Does not launch simulations or change a policy. The queueing supervisor must
already be stopped; the existing worker processes finish independently.
"""

import argparse
import csv
import ctypes
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from evaluate_transfer_suite import complete, report, write_json

ROOT = Path(__file__).resolve().parent
BUILDINGS = {"building_train_1", "building_train_2"}


def now():
    return datetime.now(timezone.utc).isoformat()


def alive(pid):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        error = ctypes.get_last_error()
        if error == 87:  # Process no longer exists.
            return False
        raise OSError(error, f"Cannot inspect worker PID {pid}")
    try:
        code = ctypes.c_ulong()
        if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
            raise ctypes.WinError(ctypes.get_last_error())
        return code.value == 259
    finally:
        kernel.CloseHandle(handle)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def analysis_text(root):
    rows = [r for r in read_rows(root / "scenario_metrics.csv")
            if r["scenario"].split("/")[0] in BUILDINGS]
    pairs = [r for r in read_rows(root / "paired_comparison.csv")
             if r["scenario"].split("/")[0] in BUILDINGS]
    zones = [r for r in read_rows(root / "zone_metrics.csv")
             if r["scenario"].split("/")[0] in BUILDINGS and r["policy"] == "transfer"]
    selected = {p: [r for r in rows if r["policy"] == p] for p in ("transfer_v1", "transfer")}
    lines = ["# Kết quả V1/V2 trên building 1 và 2", "",
        f"Sinh tự động lúc {now()}.", "",
        f"Có {len(rows)}/20 rollout, {len(pairs)}/10 cặp scenario; mỗi rollout đủ 8640 bước.",
        "Đây là tập con gồm hai tòa nhà, không phải điểm đầy đủ 30 scenario hoặc validation chưa từng xem.", "",
        "## Mốc Kaggle", "",
        "Người dùng báo V2 đạt **0,05635**, hạng **415** ngày 26/11/2026. "
        "Chưa đối chiếu trực tiếp trang submission/version; thứ hạng là mốc tại lúc người dùng báo.", "",
        "## Mean loss trên cùng tập con — thấp hơn tốt hơn", "",
        "| Policy | Scenario | Mean loss | Comfort/bước | Energy/bước | Carbon/bước |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for p, group in selected.items():
        if group:
            mean = lambda key: sum(float(r[key]) for r in group) / len(group)
            lines.append(f"| {p} | {len(group)} | {mean('mean_loss'):.6f} | "
                         f"{mean('comfort_loss') / 8640:.6f} | {mean('energy_loss') / 8640:.6f} | "
                         f"{mean('carbon_loss') / 8640:.6f} |")
    if len(pairs) == 10:
        before = sum(float(r["v1_mean_loss"]) for r in pairs) / 10
        after = sum(float(r["v2_mean_loss"]) for r in pairs) / 10
        improvement = (before - after) / before * 100 if before else 0
        lines.extend(["", f"V2 giảm mean loss {improvement:.2f}% so với V1 trên 10 cặp này."])
    baseline = json.loads((ROOT / "baseline_returns.json").read_text())
    scenarios = sorted({r["scenario"] for r in pairs})
    if scenarios:
        lines.extend(["", "Baseline đi kèm repo trên đúng các scenario đã có đủ cặp (8640 bước):", ""])
        for p in ("bang_bang", "fixed_setpoint", "pid", "pid_water"):
            value = sum(abs(float(baseline[s][p]) / 8640) for s in scenarios) / len(scenarios)
            lines.append(f"- {p}: {value:.6f}.")
    lines.extend(["", "## Từng scenario", "",
        "Delta = mean loss V2 − V1; âm nghĩa là V2 tốt hơn.", "",
        "| Scenario | V1 | V2 | Delta |",
        "| --- | ---: | ---: | ---: |"])
    for r in sorted(pairs, key=lambda r: float(r["v2_minus_v1"]), reverse=True):
        lines.append(f"| {r['scenario']} | {float(r['v1_mean_loss']):.6f} | "
                     f"{float(r['v2_mean_loss']):.6f} | {float(r['v2_minus_v1']):+.6f} |")
    lines.extend(["", "## Các zone có comfort loss V2 lớn nhất", "",
        "Comfort loss là tổng đóng góp trong episode; chưa phân bổ energy/carbon theo zone.", "",
        "| Scenario | Zone | Comfort loss | Person-minutes ngoài dải (%) |",
        "| --- | --- | ---: | ---: |"])
    for r in sorted(zones, key=lambda r: float(r["comfort_loss"]), reverse=True)[:10]:
        fraction = r.get("outside_band_occupancy_fraction", "")
        formatted = f"{float(fraction) * 100:.2f}" if fraction else "N/A"
        lines.append(f"| {r['scenario']} | {r['zone_id']} | {float(r['comfort_loss']):.3f} | {formatted} |")
    lines.extend(["", "## Bước tiếp theo sau khi đọc kết quả", "",
        "1. Xác định scenario V2 kém nhất và thành phần loss lớn nhất; xem zone và thời điểm có người.",
        "2. Chốt một tập sàng lọc nhỏ và tập validation giữ riêng trước khi tinh chỉnh thêm.",
        "3. Chọn một cải tiến có căn cứ để thử riêng. Áp suất bơm theo nhu cầu van là một ứng viên; "
        "chưa khẳng định là nguyên nhân chính hoặc tự động đổi policy trong báo cáo này.",
        "4. Tái sử dụng kết quả V2 làm đối chứng; chỉ quét đủ tập train cho các phiên bản đáng giữ.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results/full_v1_v2")
    parser.add_argument("--report-path", type=Path,
                        default=ROOT / "docs/transfer-policy-building1-2-results.md")
    args = parser.parse_args()
    root = args.results_dir.resolve()
    state_path = root / "finish_building2_status.json"
    manifest = json.loads((root / "run_manifest.json").read_text())
    wanted = [j for j in manifest["jobs"] if j["scenario"].split("/")[0] in BUILDINGS]
    if len(wanted) != 20 or manifest["steps"] != 8640:
        raise ValueError("Expected exactly 20 full-horizon jobs for buildings 1 and 2")
    try:
        while True:
            pending = [j for j in wanted if not complete(root / j["scenario"] / j["policy"],
                                                       manifest["steps"], manifest["signature"])]
            write_json(state_path, {"status": "waiting_for_building_2" if pending else "analyzing",
                "updated_utc": now(), "completed_scope_rollouts": 20 - len(pending),
                "expected_scope_rollouts": 20, "pending": pending})
            if not pending:
                break
            for job in pending:
                progress = json.loads((root / job["scenario"] / job["policy"] / "progress.json").read_text())
                pid = progress.get("pid")
                if progress.get("status") == "failed" or not pid or not alive(pid):
                    raise RuntimeError(f"Worker stopped before completion: {job['scenario']} {job['policy']}")
            time.sleep(10)
        status = report(root, manifest)
        if status["completed_rollouts"] != 20 or status["paired_scenarios"] != 10:
            raise ValueError("Unexpected results outside the two-building scope; inspect before proceeding")
        status.update(status="stopped_after_building_2", requested_scope_rollouts=20,
                      requested_scope_complete=True, reason="User requested stopping after building 2")
        write_json(root / "suite_status.json", status)
        brief = root / "report.md"
        brief.write_text(brief.read_text(encoding="utf-8").replace(
            "**in_progress**", "**stopped_after_building_2**") +
            "\nĐã dừng theo yêu cầu sau building 2: đủ 20/20 lượt trong phạm vi đã chọn; "
            "chưa chạy đủ 60 lượt của kế hoạch ban đầu.\n", encoding="utf-8")
        args.report_path.parent.mkdir(parents=True, exist_ok=True)
        args.report_path.write_text(analysis_text(root), encoding="utf-8")
        write_json(state_path, {"status": "complete", "updated_utc": now(),
            "completed_scope_rollouts": 20, "expected_scope_rollouts": 20,
            "analysis_report": str(args.report_path)})
        print(f"Building 2 completed; analysis saved to {args.report_path}", flush=True)
    except Exception as error:
        write_json(state_path, {"status": "failed", "updated_utc": now(), "error": str(error)})
        raise


if __name__ == "__main__":
    main()

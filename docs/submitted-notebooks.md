# Các notebook đã nộp — nguồn bằng chứng cho báo cáo

Đây là 15 file người dùng cung cấp, được sao chép **nguyên byte, giữ nguyên output**.
Tên file không nhất thiết là tên thuật toán. Danh sách dưới đây xác định theo mã và log.
Hash từng notebook và từng cell code nằm trong [manifest](../submission/submitted/manifest.json).
Log tách nguyên văn và bảng máy đọc nằm ở [results/submitted_notebooks](../results/submitted_notebooks/).

**Cột reward là kết quả gateway example building_train_1/atlanta_2, không phải leaderboard.**
Mean tính từ total/steps, không suy ra từ giá trị gateway đã làm tròn. Không có output thì để trống, không đoán điểm.

| Notebook | Nội dung thực tế | Total reward | Mean reward chính xác hơn |
| --- | --- | ---: | ---: |
| [notebook5aa25c8e79.ipynb](<../submission/submitted/notebook5aa25c8e79.ipynb>) | TransferPolicy V2 — luật điều khiển nền | -208.583989825 | -0.0241388716 |
| [notebook5fab9617e5.ipynb](<../submission/submitted/notebook5fab9617e5.ipynb>) | AdaptiveRLSHVACPolicy — bản RLS độc lập, preset thermal_interval | -156.233291449 | -0.0180804642 |
| [notebook60e7bb8a4c.ipynb](<../submission/submitted/notebook60e7bb8a4c.ipynb>) | Dual-risk có hysteresis | -24.263401308 | -0.0028079390 |
| [notebook691c4ac0e5 (1).ipynb](<../submission/submitted/notebook691c4ac0e5 (1).ipynb>) | thermal_interval tuned — mốc so sánh của chuỗi cải tiến | -24.616949540 | -0.0028488542 |
| [notebook9605d8b284.ipynb](<../submission/submitted/notebook9605d8b284.ipynb>) | State-aware cooling margin | -24.315443763 | -0.0028139618 |
| [smart-building-mpc.ipynb](<../submission/submitted/smart-building-mpc.ipynb>) | Adaptive MPC với tìm kiếm hành động rời rạc; có fallback V5 | -61.656858200 | -0.0071353846 |
| [smart-building-mpc-v1r.ipynb](<../submission/submitted/smart-building-mpc-v1r.ipynb>) | thermal_interval mô hình nhiệt + RLS + khoảng công suất | -24.871782788 | -0.0028783454 |
| [smart-buildings-aware.ipynb](<../submission/submitted/smart-buildings-aware.ipynb>) | thermal_interval tuned với margin_scale học từ sai số | -24.456475764 | -0.0028302830 |
| [smart-buildings-dual-risk.ipynb](<../submission/submitted/smart-buildings-dual-risk.ipynb>) | Dual-risk: xét rủi ro nóng và lạnh | -24.296137445 | -0.0028117275 |
| [smart-buildings-flow-mix.ipynb](<../submission/submitted/smart-buildings-flow-mix.ipynb>) | Bản cuối: flow-mix + joint economizer (không chỉ flow-mix) | -23.762197200 | -0.0027499360 |
| [smart-buildings-v1r-plus.ipynb](<../submission/submitted/smart-buildings-v1r-plus.ipynb>) | fine_sat_preheat: fine SAT search và JIT optimal start | -24.583236243 | -0.0028449527 |
| [smart-building-v1r-v7.ipynb](<../submission/submitted/smart-building-v1r-v7.ipynb>) | ScheduleRefinedPolicy, cấu hình theo notebook; chưa có log output | Không có log | — |
| [smart-building-wind-pressure.ipynb](<../submission/submitted/smart-building-wind-pressure.ipynb>) | V4 pressure-only, kế thừa V3 | -119.784603112 | -0.0138623543 |
| [smart-building-yann.ipynb](<../submission/submitted/smart-building-yann.ipynb>) | V3, kế thừa TransferPolicy | -174.413034015 | -0.0201843576 |
| [smart-learning-heatlearn.ipynb](<../submission/submitted/smart-learning-heatlearn.ipynb>) | HourlyHeatPolicy — học hiệu chỉnh sưởi theo giờ | -24.051770722 | -0.0027834476 |

## Bản cuối và phạm vi kết luận

- [smart-buildings-flow-mix.ipynb](../submission/submitted/smart-buildings-flow-mix.ipynb) chứa **FlowMixPlant + JointEconomizerPlant**. Đừng viết báo cáo rằng đây chỉ là sửa gió hồi.
- Mốc tuned được cung cấp là [notebook691c4ac0e5 (1).ipynb](<../submission/submitted/notebook691c4ac0e5 (1).ipynb>).
- Notebook thermal_interval-v7 có mã/preset nhưng không có log kết quả trong file cung cấp; không đưa vào bảng xếp hạng như một thí nghiệm đã có điểm.
- Log cuối hiển thị −0,0027 do làm tròn; mean thực từ tổng chưa phải đúng −0,00274000. Ghi số chính xác trong báo cáo.
- Kết quả local ở các cửa sổ khác ngày/độ dài không so trực tiếp với gateway 8641 bước; không trộn vào bảng này.
- Các local packaging manifest cũ được giữ ở results/submitted_notebooks, tên `<nhánh>__<manifest>.json`. Đường dẫn bên trong là provenance lịch sử, không phải các file còn hoạt động sau dọn.

## Code và cách chạy hiện tại

15 controller được triển khai bằng class/hàm Python trực tiếp trong [transfer_policy.py](../smart_buildings/baselines/transfer_policy.py).
Xem [17 phương pháp, cơ chế và cách chọn](methods.md). Notebook dưới submission/submitted giữ nguyên byte/output làm bằng chứng, không là phụ thuộc runtime của module policy.

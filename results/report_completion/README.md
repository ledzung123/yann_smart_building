# Bằng chứng bổ sung cho báo cáo

Giao thức cố định: 12 lượt × 2.016 bước, process seed 20261205, occupancy seed 17321. Không tìm kiếm tham số, không thay policy đã nộp.

- HeatLearn bật/tắt **chỉ phép trừ hourly correction**: B1/Fairbanks và B2/Denver.
- Demand so với Flow-Mix: B1/Phoenix và B1/Fairbanks.
- Thermal-Interval cập nhật RLS so với đóng băng **theta/covariance tại prior**: B1/Fairbanks và B2/Denver. Bù nhiễu và khối tích nhiệt vẫn thích nghi ở cả hai phía.

## File cần đọc

- `suite_status.json`: hoàn tất khi `finished: true`; phải kiểm tra thêm `success: true`.
- `audit.json`: đủ khi `complete: true`, 12 lượt và 6 cặp đã kiểm tra.
- `paired_comparisons.csv`: thay đổi loss theo cặp; **âm là tốt hơn**. Kèm chênh comfort, năng lượng, carbon, điện/gas và runtime action sau 12 bước khởi động.
- `prediction_by_zone.csv`: MAE theo zone sau 288 bước; dự báo được phát trước khi có nhãn. Prior shadow dùng cùng trajectory/features/bù nhiễu, không phải một rollout độc lập.
- `prediction_summary.csv`: MAE gộp theo số mẫu hợp lệ; chỉ đánh giá transition hữu hạn có |delta nhiệt độ| < 3 K theo điều kiện nhận dạng, không phải MAE trên mọi transition.
- Mỗi lượt chỉ giữ `result.json` (cấu hình/hash, kết quả, chẩn đoán tích lũy) và `rewards.zip` (reward từng bước để kiểm tra số học). `progress.json` chỉ tồn tại khi đang chạy.

Chẩn đoán nhiệt là **net heat cấp cho zone**, không phải điện/gas hay riêng công suất coil reheat. Chênh nhiệt tích lũy trong giờ occupied là chỉ số diễn giải, không thay thế comfort loss chính thức. `feedback_zone_steps=0` ở nhánh bật nghĩa là chưa có can thiệp: không dùng cặp đó để khẳng định correction có tác dụng.

Tái chạy: `.venv/Scripts/python.exe experiments/complete_report_evidence.py --workers 2`.
Kiểm tra/tổng hợp: `.venv/Scripts/python.exe experiments/analyze_report.py --completion`.
Một seed/scenario chỉ hỗ trợ phép so có kiểm soát tại các cửa sổ này, không phải kiểm định thống kê trên mọi tòa nhà. Điểm public Kaggle và nguồn notebook cần bổ sung từ thông tin submission/nguồn thật, không thể suy ra bằng simulator.

## Kết quả đã kiểm tra

12/12 lượt đủ 2.016 bước; 6 cặp trùng timestamps và occupancy; hash source/config và phép tách reward từng bước đã kiểm lại. Không cần chạy lại bộ này.

- Hourly correction giảm loss 0,212% (Fairbanks), 0,111% (Denver); có can thiệp thực, energy/carbon giảm nhưng comfort loss tăng nhẹ.
- Demand giảm loss so Flow-Mix 3,059% (Fairbanks), 3,278% (Phoenix). Fairbanks giảm cả ba thành phần; Phoenix tăng comfort loss nhưng giảm energy/carbon.
- RLS cập nhật giảm loss so theta-frozen 4,706% (Fairbanks), 2,923% (Denver). Ở Fairbanks lợi ích comfort bù phần energy/carbon tăng.
- Đối chứng frozen chỉ khóa theta/covariance, không tắt mọi cơ chế thích nghi. Runtime gồm instrumentation và có hai tiến trình chạy đồng thời; không dùng để kết luận benchmark tốc độ chính xác giữa thuật toán.

# Chia tập đánh giá và chẩn đoán Fairbanks

Ngày chốt: 26/11/2026.

## Tập dữ liệu

- Phát triển: building 1–2; đã xem kết quả, dùng để chẩn đoán và chọn tham số.
- Validation: building 4 và 7; ưu tiên cặp Fairbanks/Phoenix của building 7 khi có ứng viên vượt sàng lọc. Building 4 dùng xác nhận cấu trúc khác. Không quét tham số trên validation.
- Kiểm tra cuối: building 5 và 8; chỉ dùng sau khi chốt policy/tham số. Building 8 từng có kiểm tra interface ngắn, chưa dùng điểm để chọn phương pháp.
- Chia theo tòa nhà, không bảo đảm trạm thời tiết mới. Cùng trạm có thể xuất hiện ở các nhóm với strip khác nhau.
- Cấu hình máy đọc được: [evaluation_split.json](../experiments/evaluation_split.json). Sàng lọc 2016 bước trên building 1/Fairbanks và Phoenix; tái dùng đúng tiền tố V2, không lấy summary 8640 bước để so.

## Bằng chứng từ log V2 đã có

Không chạy bước mô phỏng mới. Nạp môi trường chỉ để lấy mapping zone và lịch setpoint chính xác.

Các phần trăm nhiệt độ dưới đây xét mọi zone khi tòa nhà có người; không phải thống kê occupancy từng zone. Comfort loss từng zone vẫn lấy từ phân rã reward có occupancy zone đã lưu.

| Scenario | Mẫu zone dưới dải khi tòa nhà có người | Trên dải | Thiếu nhiệt trung bình (K) | AHU bật |
| --- | ---: | ---: | ---: | ---: |
| building_train_1/fairbanks_1 | 80.0% | 0.4% | 1.64 | 94.4% |
| building_train_2/fairbanks_2 | 35.5% | 10.6% | 0.55 | 83.1% |

| Scenario | Comfort loss | Energy loss | Carbon loss | Điện (USD mô phỏng) | Gas (USD mô phỏng) |
| --- | ---: | ---: | ---: | ---: | ---: |
| building_train_1/fairbanks_1 | 575.45 | 711.21 | 1096.04 | 11207.07 | 12864.34 |
| building_train_2/fairbanks_2 | 265.87 | 251.39 | 347.01 | 10760.53 | 8029.40 |

## Diễn giải

- Building 1 chủ yếu thiếu nhiệt dù AHU gần như luôn bật; chưa có cơ sở coi việc tắt AHU quá nhiều hoặc giảm áp suất bơm là lời giải chính cho trường hợp này.
- Building 2 có cả lệch lạnh và lệch nóng; hai loại zone cùng xuất hiện trong 32.9% số bước toàn episode. Cần kiểm tra phối hợp gió chung và reheat cục bộ, không chỉ tăng sưởi cho mọi zone.
- Độ thiếu nhiệt trung bình trong giờ đầu sau chuyển sang comfort là 2.70 K và 1.33 K. Có dấu hiệu phục hồi nhiệt đầu giờ cần xem thêm; chưa phải chứng minh preheat là thay đổi tốt nhất.

## Giới hạn và quyết định tiếp theo

- Log cũ không lưu lịch sử damper/reheat, áp suất và nhiệt độ nước thực, hoặc nhiệt độ gió sau reheat. Chưa phân biệt chắc chắn bão hòa công suất với điều khiển chưa phù hợp.
- Không dùng nhiệt độ gió cấp trong AHU log như số đo chính xác: tracker tính từ nhiệt độ hồi trung bình cả tòa nhà; simulator dùng trung bình theo lưu lượng từng AHU.
- Source cho thấy reheat bị giới hạn nhiệt độ gió ra 308,15 K (35°C); áp suất bơm hiện được yêu cầu 20 bar khi có nhu cầu sưởi. Đây là cơ chế và tham số cần kiểm tra, chưa chứng minh giảm áp suất sẽ cải thiện.
- Bước kế tiếp: một rollout chẩn đoán ngắn trên development, ghi đúng các biến còn thiếu và giữ nguyên V2. Sau khi xác định nguyên nhân mới chọn một thay đổi cho V3. Không khởi chạy đợt dài trong bước này.

Chạy lại: `python analyze_heating_diagnostics.py`. Chi tiết số liệu và hash nguồn nằm trong `results/heating_diagnostics/`. Script: [analyze_heating_diagnostics.py](../analyze_heating_diagnostics.py).

Lượt đo bổ sung 720 bước đã hoàn tất sau báo cáo này: xem [kết quả trace V2 và quyết định thí nghiệm V3](heating-trace.md).

# Chẩn đoán ngắn V2 trước khi chọn V3

Ngày 26/11/2026. Chạy nguyên V2 trên `building_train_1/fairbanks_1`, **720 bước**, gồm 145 bước tòa nhà có người. Thời gian vòng đo và khởi tạo khoảng **197 giây**; không vượt ngân sách 300 giây. Không dùng validation hoặc sửa simulator/policy nguồn.

Đã đối chiếu từng bước với V2 đã lưu: timestamp và occupancy khớp, sai khác nhiệt độ/reward lớn nhất **5,7 × 10⁻¹⁴**. Có 28.080 dòng zone–step, trong đó 3.625 mẫu vừa có người theo reward vừa có nhiệt độ cảm biến dưới setpoint sưởi.

## Đã thấy gì?

Các số sau chỉ xét 3.625 mẫu lạnh/có người đó:

| Đại lượng | Kết quả |
| --- | ---: |
| Gió vào coil reheat, trung bình | 6,35°C |
| Gió sau reheat, trung bình | 21,00°C |
| Nhiệt độ zone cảm biến, trung bình | 19,47°C |
| Nước nóng thực / setpoint, trung bình | 69,21 / 74,08°C |
| Nước thực thấp hơn setpoint trên 2 K | 56,4% mẫu |
| Chạm giới hạn gió ra 35°C | 0,74% mẫu |
| Bị giới hạn phân phối lưu lượng tối đa của AHU | 0% mẫu |
| Van reheat mở hết | 25,1% mẫu |
| Áp suất bơm | 20 bar |

Ở tất cả mẫu này, damper được yêu cầu cùng tỷ lệ với van reheat. Vì vậy khi tăng nhu cầu sưởi, V2 đồng thời tăng gió lạnh đi vào và nước sưởi lại. Gió sau reheat trung bình chỉ xấp xỉ giới hạn sưởi 20,85°C, nên không có nhiều chênh lệch nhiệt để kéo phòng lên nhanh. Không thể kết luận đây là giới hạn công suất duy nhất: nước thực cũng chưa luôn đạt setpoint, và cần xem thêm quá trình phản hồi.

Tính nhiệt gió + reheat tại nhiệt độ cảm biến đầu bước cho giá trị âm ở 17,6% mẫu lạnh/có người. Trong nhóm này, 62,6% vẫn có van reheat mở. Đây là kiểm tra cân bằng tại đầu bước, **không phải nhiệt thuần thực tế cuối bước** vì solver giải phần trao đổi gió theo nhiệt độ cuối bước. Occupancy lấy từ reward sau bước; cảm biến/coil lấy ngay trước solver, lệch pha một bước được ghi rõ trong dữ liệu.

## Quyết định cho thí nghiệm kế tiếp

Ứng viên V3 đầu tiên: **giảm riêng lượng gió yêu cầu tại zone cần sưởi, giữ luật van reheat và nhánh làm lạnh như V2**. Có thể bắt đầu bằng hệ số damper sưởi 0,5 như một phép thử cơ chế, chưa phải tham số tối ưu. Không đồng thời giảm áp suất bơm hoặc đổi nhiệt độ nước để còn biết thay đổi nào tạo khác biệt.

Lý do ưu tiên: bơm đang ở mức tối đa, giới hạn gió ra 35°C hầu như chưa chạm, nhưng phối hợp gió/reheat hiện tạo gió ra chỉ vừa đủ ấm. Thử giảm gió sưởi có thể tăng nhiệt độ gió sau reheat và giảm lượng gió ngoài trời lạnh phải xử lý; **chưa có kết quả rollout V3 để khẳng định sẽ tốt hơn**. Lưu lượng thấp cũng có thể làm giảm khả năng truyền nhiệt, nên phải đo chứ không mặc định càng thấp càng tốt.

Sau khi kiểm tra luật: chạy V3 trên hai bài sàng lọc 2016 bước Fairbanks/Phoenix của building 1, đối chiếu cùng tiền tố V2 đã có; xem cả comfort và tổng loss từng scenario. Chỉ ứng viên đáng giữ mới sang validation. V3 **chưa được viết hoặc chạy trong bước chẩn đoán này**.

## Chạy lại và dữ liệu

Script: [trace_heating.py](../trace_heating.py). Lệnh PowerShell tại repo:

```powershell
& ./.venv/Scripts/python.exe trace_heating.py --steps 720 --max-wall-seconds 300 --output-dir results/heating_trace_repeat
```

Đầu ra lần đo này: [summary.json](../results/heating_trace/summary.json), [zone_trace.csv](../results/heating_trace/zone_trace.csv), [status.json](../results/heating_trace/status.json). Các file kết quả bị Git ignore; giữ hash và chia sẻ log riêng khi cần tái lập. Nhiệt độ gió vào coil được bắt từ chính phép tính reheat trong simulator, không dùng cột gió cấp ước tính của AHU log cũ.

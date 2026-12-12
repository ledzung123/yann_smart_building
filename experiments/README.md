# Chạy và kiểm tra bằng chứng báo cáo

Các file dưới đây đều phục vụ tái lập hoặc kiểm tra kết quả, không phải script tạo Word.

| File | Vai trò |
| --- | --- |
| [run_report.py](run_report.py) | Chạy policy/baseline với cấu hình, seed và số bước chỉ định |
| [analyze_report.py](analyze_report.py) | Kiểm tra raw/hash và dựng bảng bằng chứng lịch sử; `--completion` kiểm tra bộ ablation |
| [complete_report_evidence.py](complete_report_evidence.py) | Chạy đối chứng RLS/hourly và Demand–Flow-Mix |
| [arbitration_evidence.py](arbitration_evidence.py) | Chạy bộ ba phân phối cho đối chứng Arbitration lịch sử |
| [check_arbitration_parity.py](check_arbitration_parity.py) | So action Python với notebook Arbitration |
| [analyze_arbitration.py](analyze_arbitration.py) | Kiểm tra và xuất bảng hai cặp Arbitration lịch sử |
| [native_flow_evidence.py](native_flow_evidence.py) | Hai cặp nóng/lạnh tòa nhà 2, bảy ngày, kiểm tra parity notebook 288 bước |

Không chạy lại chỉ vì dọn thư mục. Không sửa policy/runner khi bộ Native-Flow còn chạy; hash được kiểm tra và kết quả cũ không được ghi đè để giả vờ khớp code mới.

Các chỉ số audit lịch sử gắn với phiên bản nguồn lúc chạy. Việc thêm phương pháp mới không tự biến audit cũ thành xác nhận cho phiên bản mới.

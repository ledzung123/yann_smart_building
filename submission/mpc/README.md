# Bản nộp Adaptive MPC

File để upload lên Kaggle: **[transfer_mpc.ipynb](./transfer_mpc.ipynb)**.
Notebook tự chứa controller và fallback, không cần upload mã dự án hay kết quả train.
Đây là MPC tham chiếu đã qua development và validation building 4/7; không chứa nhánh biên thích nghi bị loại.

## Chạy trên Kaggle

1. Upload notebook vào competition Smart Buildings, gắn competition input.
2. Chọn CPU và tắt Internet. Chạy/lưu một version hoàn chỉnh.
3. Khi version chạy thành công, dùng version đó để nộp vào competition.
4. Gửi lại trạng thái submission, điểm và runtime để nhóm đối chiếu với local.

Không sửa cell controller trước khi nộp vì kết quả kiểm định gắn với hash của bản này.
Gateway nhập từ competition input; không cài gói hoặc tải tài nguyên qua mạng.
Một lượt chạy notebook ví dụ thành công không đồng nghĩa hidden evaluation đã hoàn tất.

## Cơ chế và phụ thuộc

- Mô hình nhiệt RLS học từ observation của episode hiện tại, không đọc dữ liệu train hoặc reward.
- MPC chọn hành động trên mô hình; fallback V5 khi mô hình chưa đủ điều kiện.
- Tạo controller mới cho mỗi episode để không mang trạng thái học từ tòa nhà trước.
- Controller chỉ cần NumPy; bản local dùng phiên bản ghi trong [manifest.json](./manifest.json).
- Không có trọng số đã train hoặc seed ngẫu nhiên của policy. Đây không phải RL.

## Kiểm tra và tái lập

Chạy từ thư mục gốc dự án:

```powershell
.venv/Scripts/python.exe build_submission.py --version mpc
.venv/Scripts/python.exe validate_submission.py --version mpc
.venv/Scripts/python.exe validate_submission.py --version mpc --runtime-only
```

Lệnh build tạo lại notebook, [policy_mpc.py](./policy_mpc.py) và manifest;
sau mỗi lần build cần chạy validator. Validator dùng cache observation đã có trên
buildings 1/2/4, so action với source và action đã lưu, gồm optimizer đang hoạt động;
thêm 24 bước simulator mới trên mỗi layout và chặn kết nối mạng trong quá trình kiểm tra.
Không chạy lại evaluation dài hay mở final holdout 5/8.

[local_validation.json](./local_validation.json) ghi kết quả offline và runtime trên cùng
observation với Bang-Bang. Local kiểm tra adapter bằng một lớp giả lập hợp đồng;
**chưa kiểm tra transport RPC của gateway chính thức hoặc runtime trên Kaggle**.
Runtime gọi policy và runtime toàn rollout là hai phép đo khác nhau.
Lệnh `--runtime-only` yêu cầu offline đã qua, chạy tuần tự Bang-Bang/MPC trên
building 2/Phoenix 6, mỗi policy 288 bước, ghi [runtime_validation.json](./runtime_validation.json).
Đây là kiểm tra ngắn có simulator, không chứng nhận runtime toàn kỳ hoặc trên Kaggle.
Kết quả local đã qua: 2.160 bước replay khớp tuyệt đối và 72 bước simulator mới.
Benchmark 288 bước: MPC/Bang-Bang **1,07×** thời gian vòng lặp, **1,21×** tính cả
khởi tạo; thời gian gọi riêng policy lớn hơn nhiều, xem hai report để phân biệt.

Loss local bốn case validation là 0,00836186 trong 7 ngày mô phỏng/case;
không dùng con số này làm dự báo điểm Kaggle. Chi tiết và đánh đổi energy/comfort ở
[tài liệu MPC](../../docs/adaptive-mpc.md).

Mã dựa trên starter-kit Apache-2.0. Giữ [LICENSE](../../LICENSE) và [NOTICE](../../NOTICE)
khi phân phối lại mã. Manifest lưu hash sáu file nguồn để truy lại đúng phiên bản đã kiểm tra.

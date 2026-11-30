# Notebook v1r tái dựng để thử trên Kaggle

Upload **[transfer_paper_v1r.ipynb](./transfer_paper_v1r.ipynb)**. Notebook chứa toàn bộ controller; không cần upload source, trọng số hoặc checkout dự án.

1. Import notebook vào Kaggle và gắn input **Smart Buildings Competition**.
2. Chọn **CPU**, tắt **Internet**, dùng **Save Version / Run All**.
3. Đợi phiên bản chạy hoàn tất, xem log rồi mới **Submit to Competition** đúng phiên bản đó.

Nếu adapter báo `occupancy contract mismatch`, giữ log để xác minh quy ước gateway trước khi nộp. Local dùng số người thô; dạng chuẩn hóa chỉ được chấp nhận khi metadata khai báo `occupancy_normalization_constant`. Không tự đoán hệ số để bỏ lỗi.

## Phạm vi phương pháp

Tái dựng **controller v1r** từ [arXiv:2611.33656v1](https://arxiv.org/html/2611.33656v1), không phải mã tác giả hoặc tái lập toàn bộ bài báo. Có model/prior, RLS, bù trễ, planner, plant mapping, lịch và preconditioning. Chưa làm lại các tập/thí nghiệm gốc, ROM/boilerfix, ablation, CMA-ES, BOPTEST hoặc v1s–v1y. Một số chi tiết là giả định tái dựng; xem [tài liệu phương pháp](../../docs/paper-v1r-reproduction.md). Không dùng RL hay trọng số học offline.

## Bằng chứng local

- [Manifest](./manifest.json): ba hash source đúng bản qua confirmation, hash notebook, phụ thuộc và trạng thái chưa xác minh Kaggle.
- [Offline validation](./local_validation.json): 2160 action khớp source và cache, 72 bước simulator mới trên ba tòa nhà, reset episode và contract occupancy được kiểm tra; mạng bị chặn và guard được thử trực tiếp.
- [Runtime validation](./runtime_validation.json): Bang-Bang/v1r chạy tuần tự, cùng kịch bản building 2/Phoenix 6, 288 bước/policy. Đọc ratio và phạm vi trong báo cáo; đây không phải chứng nhận runtime toàn kỳ trên Kaggle.
- [Confirmation](../../results/paper_v1r/step8_confirmation_building4/comparison.json): kết quả local không phải dự báo điểm Kaggle.

Gateway `kaggle_evaluation` chưa có trên máy local: adapter được thử với lớp thay thế theo contract, chưa chạy RPC thật. **Run All trên Kaggle vẫn là bước xác minh tiếp theo.**

Môi trường local: Python 3.12.16, NumPy 2.0.2, SciPy 1.16.3. Notebook cần NumPy/SciPy cài sẵn; không tải thêm thư viện hoặc dữ liệu qua mạng. RLS khởi tạo lại cho từng scenario, không có weights/seed huấn luyện để đính kèm. [policy_paper_v1r.py](./policy_paper_v1r.py) là bản code độc lập để đọc/đối chiếu.

Tạo lại gói từ root dự án:

```powershell
.venv/Scripts/python.exe build_submission.py --version paper_v1r
.venv/Scripts/python.exe validate_submission.py --version paper_v1r
.venv/Scripts/python.exe validate_submission.py --version paper_v1r --runtime-only
```

Giữ LICENSE/NOTICE của starter-kit khi phân phối lại. Gói MPC trước vẫn ở [mpc](../mpc/README.md).

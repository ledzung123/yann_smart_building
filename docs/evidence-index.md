# Bằng chứng và mã tái lập sau dọn dự án

## Đọc kết quả báo cáo

| Nội dung | Nguồn cần giữ |
| --- | --- |
| Báo cáo chính | [Word](ml-technical-report.docx), [Markdown](ml-technical-report.md) |
| 15 phiên bản và hai hướng thất bại | [Phương pháp](methods.md), [notebook đã nộp](submitted-notebooks.md) |
| So phiên bản A/B | [report_suite](../results/report_suite/) |
| Baseline, joint on/off và trace minh họa | [report_extension](../results/report_extension/) |
| RLS/persistence replay và learning curve | [report_final_evidence](../results/report_final_evidence/) |
| Ablation đã sửa | [report_strengthening_corrected](../results/report_strengthening_corrected/) |
| T1 mới, nhiều seed, B5/B8 và 30 ngày | [report_remaining_complete](../results/report_remaining_complete/) |
| Hai thử nghiệm thất bại và pilot thiết kế được trích dẫn | [paper_v1r](../results/paper_v1r/): chỉ giữ các nhánh có giá trị phân tích |
| Tính tương đương mã hợp nhất/notebook | [direct_python](../results/direct_python/), [descriptive_names](../results/descriptive_names/), [policy_consolidation](../results/policy_consolidation/) |

## Dữ liệu thô được nén, không bị loại khỏi bằng chứng

Trong mỗi bộ kết quả lớn, bảng tổng hợp, hình, protocol, summary, snapshot và log nhỏ vẫn đọc trực tiếp. CSV/NPZ thô dưới runs được chuyển sang **raw-evidence.zip** trong cùng thư mục. **raw-evidence-manifest.json** ghi đường dẫn gốc, dung lượng và SHA256 từng file; archive được đọc lại kiểm SHA256 trước khi xóa bản rời.

Các analyzer/auditor cũ đọc CSV rời. Trước khi chạy chúng, giải nén đúng bộ cần dùng, không chạy lại mô phỏng chỉ vì CSV không nằm rời trên đĩa:

```powershell
Set-Location D:\smart-building\starter-kit
Expand-Archive -LiteralPath .\results\report_remaining_complete\raw-evidence.zip -DestinationPath .\results\report_remaining_complete
& .\.venv\Scripts\python.exe experiments/review_remaining_complete.py
```

Thay tên bộ kết quả bằng report_suite, report_extension, report_final_evidence hoặc report_strengthening_corrected khi cần. Giải nén giữ nguyên cấu trúc thư mục; không dùng -Force để tránh ghi đè. Checksum SHA256 gốc nằm trong raw-evidence-manifest.json để đối chiếu khi cần. Chỉ cần đọc bảng/hình để viết báo cáo thì **không cần giải nén**.

Không chạy runner với --resume trước khi restore raw tương ứng: runner có thể coi CSV vắng là job chưa hoàn thành. Không sửa source_snapshot hoặc protocol cũ để hợp thức hóa hash. Các snapshot được giữ nhằm tái lập đúng phiên bản thí nghiệm, không phải các bản code dư có thể xóa tùy ý.

## Script nào còn cần?

| Nhóm | File entrypoint |
| --- | --- |
| Bộ A/B | [run_report_suite.py](../experiments/run_report_suite.py), [summarize_report.py](../experiments/summarize_report.py) |
| Baseline/C2/so chuyển tiếp | [run_report_extension.py](../experiments/run_report_extension.py), [analyze_report_evidence.py](../experiments/analyze_report_evidence.py) |
| Trace RLS/persistence | [run_final_evidence.py](../experiments/run_final_evidence.py), [replay_prediction_bench.py](../experiments/replay_prediction_bench.py), [audit_final_report.py](../experiments/audit_final_report.py) |
| Ablation corrected | [run_strengthening_corrected.py](../experiments/run_strengthening_corrected.py), [analyze_strengthening_corrected.py](../experiments/analyze_strengthening_corrected.py) |
| T1/T3/T4 xác nhận cuối | [run_remaining_evidence.py](../experiments/run_remaining_evidence.py), [review_remaining_complete.py](../experiments/review_remaining_complete.py) |

Chỉ giữ các worker, helper và plan cần cho chạy/phân tích kết quả báo cáo. Công cụ hợp nhất mã, đối chiếu notebook, vẽ hình riêng, cleanup và test tiện ích đã được bỏ; kết quả đã xuất vẫn giữ. Không xóa chỉ vì chúng không được gọi trực tiếp từ dòng lệnh. Runner corrected/preflight lịch sử không phải chứng nhận mọi fixture; bằng chứng kiểm chứng thực tế nằm cùng kết quả đã audit. Batch lỗi report_strengthening không dùng cho báo cáo đã bị loại.

## Những gì được xóa hẳn

Các batch V1–V5 phát triển cũ đã có bảng/notebook thay thế; batch strengthening trước sửa sai; attempts không được bảng accepted tham chiếu; smoke/preflight thừa; thử tham số/pilot không được trích dẫn; script analyzer/runner của batch sai và builder Word đã lỗi thời.

Hai nhánh startup_memory và implicit_airside cùng replay/pilot được giữ. Notebook submission, policy, starter kit và tài liệu nguồn học thuật không bị xóa. Danh sách đường dẫn, dung lượng và archive cụ thể ở [manifest dọn dẹp](evidence-cleanup-manifest.json).


## B? sung pipeline Tier D sau ki?m tra thi?u m?

- [Analyzer ??c l?p](../experiments/analyze_final_evidence.py): d?ng l?i all_runs, baseline_ranking, paired_effects t? raw v? ??i chi?u b?ng g?c.
- [Replay d? b?o](../experiments/replay_prediction_bench.py): ??c raw tr?c ti?p trong ZIP; d?ng `--output results/report_final_rebuild` ?? kh?ng ghi ?? b?ng g?c.
- [D?ng h?nh](../experiments/plot_final_report.py): ba h?nh d? b?o, learning curve, ablation; xu?t ri?ng m?c ??nh.
- [K?t qu? ki?m tra](../results/report_final_rebuild/verification.json): k?t lu?n ki?m tra s? li?u v? ??i chi?u b?ng. ??y kh?ng ph?i m?t l?n ch?y m? ph?ng m?i.

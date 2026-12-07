# Mã chạy kết quả báo cáo

Chỉ giữ runner, worker, analyzer, cấu hình và helper bắt buộc của năm bộ bằng chứng:

| Bộ kết quả | Chạy mô phỏng | Phân tích / kiểm tra kết quả |
| --- | --- | --- |
| A/B: so các phiên bản | [run_report_suite.py](run_report_suite.py) | [summarize_report.py](summarize_report.py) |
| Baseline và joint on/off | [run_report_extension.py](run_report_extension.py) | [analyze_report_evidence.py](analyze_report_evidence.py) |
| Học online và sai số dự báo | [run_final_evidence.py](run_final_evidence.py) | [replay_prediction_bench.py](replay_prediction_bench.py), [audit_final_report.py](audit_final_report.py) |
| Ablation từng cơ chế | [run_strengthening_corrected.py](run_strengthening_corrected.py) | [analyze_strengthening_corrected.py](analyze_strengthening_corrected.py) |
| T1/T3/T4: frozen, seed, chuyển giao, 30 ngày | [run_remaining_evidence.py](run_remaining_evidence.py) | [review_remaining_complete.py](review_remaining_complete.py) |

Các file `evaluate_*` là worker mô phỏng. Các file `*_plan.json` lưu cấu hình. `report_common`, `notebook_tools`, `report_ablation`, `evidence_variants`, `strengthening_variants`, `remaining_evidence_support` là helper được pipeline sử dụng, không phải công cụ tạo tài liệu.

Không giữ công cụ tạo/chuyển tài liệu, hợp nhất policy, vẽ lại hình riêng, dọn dữ liệu hoặc test tiện ích. Các hình và chứng cứ đối chiếu đã xuất vẫn nằm trong kết quả.

Xem [bản đồ bằng chứng và cách giải nén raw](../docs/evidence-index.md) trước khi chạy lại analyzer. Không cần chạy lại mô phỏng để đọc báo cáo.
## B? sung sau ki?m tra ph? thu?c

- [plot_final_report.py](plot_final_report.py): d?ng l?i ba h?nh d? b?o, learning curve v? ablation t? b?ng CSV ?? c?; m?c ??nh xu?t v?o th? m?c ri?ng, kh?ng ghi ?? h?nh b?o c?o. ??y l? script vi?t l?i, kh?ng ph?i b?n kh?i ph?c nguy?n g?c.
- [remaining_evidence_support.py](remaining_evidence_support.py): kh?i ph?c nguy?n byte t? snapshot T1/T3/T4.

## T?i t?o v? ??i chi?u Tier D kh?ng ch?y m? ph?ng

```powershell
./.venv/Scripts/python.exe experiments/analyze_final_evidence.py
./.venv/Scripts/python.exe experiments/replay_prediction_bench.py --output results/report_final_rebuild
./.venv/Scripts/python.exe experiments/plot_final_report.py
```

[analyze_final_evidence.py](analyze_final_evidence.py) l? analyzer vi?t l?i ??c l?p: ??c reward CSV t? file r?i ho?c ZIP, ki?m tra s? b??c/finite/decomposition/summary, d?ng ba b?ng v? so v?i b?ng g?c. Kh?ng ph?c h?i analyzer c? c? k?t lu?n audit hard-code. [replay_prediction_bench.py](replay_prediction_bench.py) ?? h? tr? ??c ZIP v? xu?t ri?ng. Script bi?u ?? l? ph?n c?n gi? ?? t?i l?p h?nh b?o c?o, kh?ng ph?i c?ng c? t?o t?i li?u.

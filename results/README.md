# Kết quả phục vụ báo cáo

Đọc [bản đồ bằng chứng](../docs/evidence-index.md) để biết bộ nào dùng cho bảng/hình nào và cách tái kiểm tra.

- **report_suite**: so phiên bản A/B.
- **report_extension**: baseline competition, joint on/off, trace minh họa.
- **report_final_evidence**: dữ liệu học/dự báo RLS và đối chứng bảy ngày lịch sử.
- **report_strengthening_corrected**: 20 cặp ablation hợp lệ.
- **report_remaining_complete**: 48 lượt xác nhận T1, ba seed, B5/B8, 30 ngày.
- **paper_v1r**: tên thư mục lịch sử; giữ hai nhánh thất bại và các pilot/selection được trích dẫn, không phải một batch mới cần chạy.
- Các thư mục verification/notebook nhỏ: nguồn notebook, đối chiếu hash và action khi hợp nhất mã.

Trong các bộ lớn, dữ liệu raw dưới runs được nén thành **raw-evidence.zip**, kèm checksum trong **raw-evidence-manifest.json**. Bảng/hình/protocol/summary vẫn mở trực tiếp. Restore raw trước khi gọi analyzer/runner cũ; không chạy lại mô phỏng vì CSV đã được nén.

```powershell
Expand-Archive -LiteralPath .\results\report_remaining_complete\raw-evidence.zip -DestinationPath .\results\report_remaining_complete
```

Chạy từ thư mục gốc dự án. Xem [manifest dọn dẹp](../docs/evidence-cleanup-manifest.json) cho danh sách đã bỏ và dung lượng tiết kiệm.

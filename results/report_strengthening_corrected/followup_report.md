# Kết quả hoàn tất kiểm tra và bổ sung T2

- Đủ 24 cấu hình và 20 cặp ablation; không ghi đè raw cũ.
- Chỉ chạy bổ sung 4 lượt preheat × 864 bước. Loss khớp từng lượt cũ trong tolerance 1e-10.
- Default của pipeline viết lại khớp pipeline gốc trong 144 replay có kiểm soát trên mỗi tòa nhà (2 tòa nhà). Đây không phải 288 bước rollout hiệu năng.
- Fixtures kiểm tra cả điều kiện có/không kích hoạt. Latch có thể làm lịch sử hourly khác do eligibility đổi; hourly_off vẫn giữ cập nhật surplus.
- Action trùng được loại vào file dẫn xuất chỉ khi các bản ghi cùng step giống hệt. Không thay file gốc.

## Ảnh hưởng giữ cơ chế bật so với tắt
Âm: default/on có loss thấp hơn off. Trung bình phần trăm theo bốn scenario; không cộng các hiệu ứng thành tổng.

| Cơ chế tắt trong reference | Mean paired change | Số scenario |
| --- | ---: | ---: |
| hourly_off | -0.060947% | 4 |
| latch_off | -0.593632% | 4 |
| adaptive_preheat_off | +0.061360% | 4 |
| cooling_adaptation_off | -0.551186% | 4 |
| heating_adaptation_off | -0.153808% | 4 |

## Giới hạn đo lường còn giữ
- Bộ đếm target theo zone trong log cũ không được chấp nhận như số target đổi thật; dùng so action theo hai trajectory để báo ảnh hưởng hành động.
- Fixtures/replay kiểm implementation trên input đã kiểm soát, không thay một đánh giá generalization.
- T1: đã truy lại đủ đường dẫn 16 lượt, nhưng không tìm được snapshot worker/variants của 12 lượt mới trong các snapshot có sẵn. Sáu cặp đó vẫn chưa xác minh đầy đủ provenance, không nâng nhãn accepted.
- Không chạy T3/T4 hoặc nộp Kaggle. Không sửa Word.

## File đối chiếu
- [Fixture và parity](validation/mechanism_fixtures.json)
- [Bốn lượt preheat bổ sung](validation/preheat_followup.json)
- [T1 source audit](validation/t1_source_followup.csv)
- [Bảng ablation](tables/ablation_pairs.csv)
- [Audit](integrity_review.json)

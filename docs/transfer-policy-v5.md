# V5 — thiết kế sau khi phân tích V4

Trạng thái: **đã triển khai và sàng lọc V5 gộp nhóm; chưa chọn thay V4 vì Phoenix xấu đi**. Gộp bước 9–10 của lộ trình ban đầu: lịch vận hành, chuẩn bị nhiệt và phục hồi zone lệch lớn. Kế thừa bản V4 chỉ áp suất; không quay lại hysteresis/giữ trạng thái đã bị loại.

## Bằng chứng để chọn thay đổi

Chỉ đọc hai case development building 1/Fairbanks 1 và Phoenix 5, mỗi case 2.016 bước V4 đã lưu. Không đọc thêm điểm validation hoặc building 5/8, không gọi `env.step`. Nạp/reset môi trường để lấy lịch, mapping và các trường observation. Hash nguồn simulator/policy/config khớp manifest; loss thành phần khớp reward, các bảng khớp timestamp sau parse.

| Chỉ số V4 | Fairbanks | Phoenix |
| --- | ---: | ---: |
| Loss trong bước không có người / tổng loss | 34,52% | 11,67% |
| Comfort loss trong giờ comfort, sau giờ đầu / tổng comfort loss | 89,40% | 93,45% |
| Comfort loss giờ đầu comfort / tổng comfort loss | 8,20% | 6,16% |
| Tỉ lệ mẫu zone lệch ≥ 3 K khi tòa nhà có người | 14,61% | 0,77% |
| Lệch sensor lớn nhất khi tòa nhà có người | 10,49 K | 3,34 K |

**Kết luận:** chuẩn bị nhiệt có cơ sở nhưng không đủ; cần cải thiện điều khiển suốt giờ hoạt động. Ngoài giờ có chi phí đáng kể, song không phải toàn bộ đều cắt được: duy trì nhiệt có thể giảm chi phí phục hồi sau đó. V4 đã dùng dải eco theo lịch, không phải luôn ép dải comfort suốt đêm.

Giới hạn: occupancy trong bảng là occupancy của reward; sensor nhiệt trong log tương ứng timestamp trừ một timestep. Các thống kê lệch nhiệt xét mọi zone lúc tòa nhà có người, không phân bổ chính xác comfort loss theo occupancy từng zone. Không suy rằng zone lạnh nhất chắc chắn gây loss lớn nhất. Chỉ bốn nhóm phase tạo thành phân hoạch; các nhóm occupancy/severe trong CSV chồng lấp, không cộng tất cả các dòng.

## Những gì policy thực sự được nhận

- `comfort_mode_now`: cờ 0/1 theo lịch hiện tại; `comfort_mode_soon`: lịch tại **thời điểm sau 60 phút**, không phải dự báo occupancy hoặc bảo đảm toàn bộ 60 phút tiếp theo.
- Metadata có `comfort_temp_window`, `eco_temp_window`, giờ bắt đầu/kết thúc, timezone và holidays; sensor mỗi zone có setpoint hiện tại. Dùng tên trường/mapping, không hard-code index hoặc ID building.
- Có các đặc trưng sin/cos giờ/ngày. Ưu tiên cờ lịch trực tiếp; không tự áp lịch 6–19 giờ cho mọi building hoặc coi giờ mã hóa chắc chắn là giờ địa phương của lịch.
- `num_occupants` được mã hóa `(N-c)/(c+1)`; `N` là tổng nguyên lấy từ khoảng 5 phút trước, không có occupancy từng zone. Metadata hiện không công bố `c`. Vì vậy **không dùng ngưỡng 0 trên raw observation để quyết định tòa nhà trống**, không hard-code hằng số 125 từ runner local. Occupancy reward trong CSV cũng không phải bản chụp trực tiếp tín hiệu policy này.
- AHU hiện chỉ làm lạnh; reheat ở zone cấp nhiệt. V4 đã yêu cầu reheat tối đa khi thiếu nhiệt ≥ 2 K. Vì vậy “lệch lớn thì tăng reheat lên 100%” đơn thuần không thêm khả năng mới. Recirculation V4 là 0,7, đã bằng trần ventilation trong hai config development; không chọn tăng recirculation vượt trần làm cải tiến giả.

## Thiết kế ứng viên V5 đầu tiên — triển khai cùng một nhóm

Các số dưới đây là giá trị thử ban đầu, chưa chứng minh cải thiện:

| Phần | Thay đổi định thử | Lý do |
| --- | --- | --- |
| Điều khiển sớm trong giờ | Khi `now=1`, điều khiển theo dải nằm bên trong comfort 0,5 K mỗi phía; giới hạn margin theo bề rộng dải | Bắt đầu sửa nhiệt trước khi vượt biên, thay vì đợi xuất hiện comfort loss |
| Chuẩn bị nhiệt | Khi `now=0, soon=1`, dùng dải comfort từ metadata làm mục tiêu chuẩn bị; chỉ chạy thiết bị khi zone cần | Tận dụng tín hiệu báo trước một giờ, không tự đoán lịch theo ID/ngày |
| Eco tiết kiệm có giới hạn | Khi cả hai cờ bằng 0, thử nới dải eco thêm 0,5 K mỗi phía; vẫn điều khiển khi ra ngoài dải, không tắt cứng theo occupancy suy đoán | Giảm chi phí ngoài giờ mà vẫn có đường phục hồi; phải đo cả hệ quả sang giờ có người |
| Phục hồi thiếu nhiệt lớn | Với zone thực sự thấp hơn heating setpoint hiện tại ≥ 3 K, thử giảm hệ số cửa gió sưởi từ 0,5 xuống 0,25, giữ reheat theo nhu cầu và tính lại áp suất AHU từ damper đã sửa | V3/V4 cho thấy giảm gió có lợi khi sưởi; tăng gió có thể đưa thêm khí lạnh. Đây là giả thuyết phải đo, không bảo đảm an toàn/đủ công suất |

Giữ quy tắc làm lạnh của V4 và phối hợp áp suất với cửa gió cuối cùng; không tăng quạt toàn AHU chỉ vì một zone lạnh. Chế độ khẩn cấp không ép sưởi một zone đang nóng. Khi thiếu cờ lịch/metadata cần thiết thì fallback V4; không thay observation gốc tại chỗ. Không thay simulator, reward, thiết bị hoặc giới hạn ventilation.

## Cách đo và file cần biết

- [analyze_v5_opportunities.py](../analyze_v5_opportunities.py): công cụ phân tích mới, chạy lại bằng `./.venv/Scripts/python.exe analyze_v5_opportunities.py`; không tạo rollout mới.
- [phase_diagnostics.csv](../results/v5_design/phase_diagnostics.csv), [input_audit.json](../results/v5_design/input_audit.json): bảng phase/loss, audit input và hash log/nguồn; dữ liệu local có thể bị git ignore.
- Bước triển khai dùng một policy V5 riêng, mở rộng evaluator/test/runner có sẵn; giữ V4 và notebook đã chốt. Sàng lọc hai case development 2.016 bước bằng đối chứng V4 đã có; xem riêng comfort/energy/carbon, đầu giờ, ngoài giờ và severe-zone, không chỉ điểm trung bình.
- Chỉ khi có lợi mới sang validation building 7 rồi xác nhận building 4; không quét tham số trên validation. Nếu kết quả xấu/mâu thuẫn mới tách nhóm. Không chạy đầy đủ 30 scenario cho từng thay đổi.

## Kết quả triển khai nhóm đầu tiên

Thêm [transfer_policy_v5.py](../smart_buildings/baselines/transfer_policy_v5.py), đăng ký `transfer_v5` trong evaluator và mở runner sàng lọc với cache `transfer_v4_pressure`; validation V5 vẫn bị chặn. Chỉ thêm một file mã nguồn; giữ nguyên V1–V4 và notebook đã chốt. Bổ sung 7 test vào bộ cũ, tổng **26 test đều qua**: preheat, điều khiển sớm, eco/phục hồi, cold/mixed demand, fallback, chuẩn hóa và không sửa observation gốc. Missing/invalid schedule flags fallback V4, không dùng occupancy suy đoán.

Smoke Fairbanks 24 bước đã qua, không có người nên chỉ kiểm chạy được. Hai bài development hoàn tất 2.016 bước/case, khoảng 240 giây/lượt khi chạy đồng thời; 624/779 bước có người. Nguồn giữ nguyên trong rollout; hash simulator/nguồn V2–V4/config khớp đối chứng, timestamp/occupancy/thời tiết khớp tuyệt đối, thành phần loss khớp reward. Thời gian action khoảng 2,13/1,92 ms (Fairbanks/Phoenix), chưa phải runtime chính thức.

| Case building 1 | Mean loss V4 | Mean loss V5 | Tổng loss so với V4 | Comfort loss | Energy loss | Carbon loss | Đổi trạng thái AHU V4 → V5 |
| --- | ---: | ---: | --- | --- | --- | --- | ---: |
| Fairbanks 1 | 0,128948 | 0,117773 | Giảm 8,67% | Giảm 11,82% | Giảm 6,64% | Giảm 7,14% | 152 → 188 |
| Phoenix 5 | 0,054506 | 0,062347 | **Tăng 14,39%** | Giảm 7,24% | **Tăng 25,75%** | **Tăng 57,41%** | 2.064 → 1.399 |

Trung bình hai case giảm 1,82%, nhưng không dùng số này để bỏ qua regression Phoenix. Phân tích Phoenix: loss eco_other giảm 11,957 → 8,926; trong phần comfort sau giờ đầu lại tăng 91,494 → 106,857, AHU on từ 84,13% → 99,38%. Chi phí gas mô phỏng cả lượt tăng 4,338 → 43,490; điện tăng 1.593,114 → 1.977,414. Thiết kế có vẻ đang tiêu tốn quá nhiều trong giờ comfort, có khả năng tăng sưởi lại khi làm lạnh; chưa tách nhóm nên chưa quy nguyên nhân riêng cho margin/preheat/phục hồi.

Sensor lệch lớn nhất khi có người: Fairbanks giảm 10,49 → 9,28 K nhưng Phoenix tăng 3,34 → 5,62 K. Đây là chỉ số sensor theo proxy occupancy tòa nhà, không phải phân rã comfort reward từng zone. V5 cải thiện comfort tổng không có nghĩa mọi zone đều tốt hơn.

**Quyết định:** giữ V4 làm đối chứng/bản nộp, không mở validation hay đóng gói V5 hiện tại. Bổ sung chọn policy/root vào công cụ phân tích đã có để đọc V4/V5; không thêm runner phân tích mới. Số liệu: [comparison.csv](../results/v5_grouped_screen/comparison.csv), [changes.json](../results/v5_grouped_screen/changes.json), [phase_diagnostics.csv](../results/v5_grouped_screen/diagnostics/phase_diagnostics.csv). Các lượt đã kết thúc, không còn mô phỏng chạy ngầm.

```powershell
./.venv/Scripts/python.exe screen_policy.py --policy transfer_v5 --scenario building_train_1/fairbanks_1 --baseline-policy transfer_v4_pressure --baseline-results results/v4_ablation_pressure --output-dir results/v5_grouped_screen
# Thay fairbanks_1 bằng phoenix_5 cho case còn lại. Dùng output mới nếu chạy lại.
./.venv/Scripts/python.exe screen_policy.py --policy transfer_v5 --baseline-policy transfer_v4_pressure --baseline-results results/v4_ablation_pressure --output-dir results/v5_grouped_screen --compare-only
./.venv/Scripts/python.exe analyze_v5_opportunities.py --policy transfer_v5 --results-dir results/v5_grouped_screen --output-dir results/v5_grouped_screen/diagnostics
```

## Tách nhóm sau regression — đã hoàn tất

Thêm ba subclass ngay trong file V5, không thêm file mã nguồn: `transfer_v5_no_margin` bỏ margin; `transfer_v5_eco_recovery` bỏ thêm preheat; `transfer_v5_recovery` bỏ cả nới eco, chỉ giữ giảm gió cho zone lạnh nặng. Base thêm cờ `ENABLE_PREHEAT=True` để tách nhóm; mặc định giữ luật ban đầu. Mở rộng map/runner và lựa chọn phân tích, vẫn chỉ cho V5 vào development. **29 test đều qua**, gồm kiểm phạm vi thay đổi từng biến thể. Không đổi V1–V4 hoặc notebook đã đóng gói.

| Hướng | Mean loss Phoenix | Thay đổi so V4 Phoenix | Mean loss Fairbanks | Thay đổi so V4 Fairbanks |
| --- | ---: | --- | ---: | --- |
| V4 đối chứng | 0,054506 | Mốc | 0,128948 | Mốc |
| V5 gộp ban đầu | 0,062347 | Tăng 14,39% | 0,117773 | Giảm 8,67% |
| Bỏ margin | 0,056968 | Tăng 4,52% | — | Chưa chạy |
| Eco + phục hồi | 0,055920 | Tăng 2,59% | — | Chưa chạy |
| Chỉ phục hồi | 0,054506 | Trùng V4 | 0,128998 | Tăng 0,04% |

Bốn rollout mới đều đủ 2.016 bước: bỏ margin Phoenix 231 giây; eco/phục hồi Phoenix 251/249 giây khi chạy đồng thời; phục hồi Fairbanks 231 giây. Timestamp/occupancy/thời tiết trùng đối chứng, hash simulator/nguồn V2–V4/config khớp, nguồn giữ nguyên trong từng lượt. Tái dùng mọi đối chứng cũ, không suy điểm Fairbanks cho hai biến thể chưa chạy.

**Kết luận:** margin gây đánh đổi lớn trong nhóm đang thử; bỏ nó làm Phoenix tốt hơn so với V5 gộp nhưng vẫn chưa thắng V4. Bỏ preheat tiếp tục cải thiện Phoenix trong cấu hình này, không chứng minh preheat luôn xấu ở mọi building. Riêng giảm cửa gió khi lạnh nặng không cải thiện: Fairbanks energy/carbon giảm 9,99%/9,45%, nhưng comfort tăng **18,05%**, làm tổng loss tăng 0,04%. Không thể tiếp tục suy “càng giảm gió càng tốt” từ thành công V3/V4.

**Giữ V4 là lựa chọn đã kiểm định ổn định hơn trong các bản hiện có; chưa có V5 đủ tốt để đưa sang validation/đóng gói.** Không ghép bản gộp cho Fairbanks và bản khác cho Phoenix theo tên thời tiết. Bảng tám lượt đã có: [ablation_comparison.csv](../results/v5_recovery_screen/ablation_comparison.csv), [ablation_summary.json](../results/v5_recovery_screen/ablation_summary.json). Tất cả lượt đã kết thúc, không còn mô phỏng này chạy ngầm.

Kiểm thêm cơ hội economizer từ log V4: trên Phoenix, nhiệt độ ngoài trời 300,95–319,25 K; không có bước có người nào ngoài trời mát hơn nhiệt hồi toàn building ít nhất 1 K (0/779). Fairbanks có 624/624 bước như vậy nhưng đang thiếu nhiệt. Đây chỉ là sàng lọc từ log hồi khí toàn building, không phải sensor hồi khí từng AHU hoặc chứng minh hiệu quả economizer; chưa chọn tăng khí ngoài trời làm hướng chính.

**Bước tiếp theo:** chẩn đoán giới hạn công suất làm lạnh và phối hợp nhiệt độ gió cấp–lưu lượng–reheat từ V4, ưu tiên những AHU/zone còn lệch nhiều; sau đó thiết kế nhóm điều khiển theo tải thực. Tạm dừng quét margin/eco/preheat hiện tại, không chạy validation cho bản chưa đạt. Đây chưa phải bước cuối V5 và chưa có bằng chứng V5 cải thiện đáng kể.

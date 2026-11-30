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

## Thử điều khiển theo tải — hoàn tất ngày 28/11

Ba class bổ sung nằm trong cùng file V5, không thêm file nguồn: `transfer_v5_cooling_flow` (285 K), `transfer_v5_cooling_flow_mild` (288 K), `transfer_v5_heat_priority`. Nhánh làm lạnh kế thừa V4, chỉ chạy khi ngoài trời ấm và AHU không có zone cần sưởi: giảm nhiệt độ cấp, đồng thời giảm damper/áp suất theo xấp xỉ `Q ~ damper × sqrt(pressure)` để giữ công suất lạnh. Nhánh ưu tiên nhiệt giữ gió/bơm/nhiệt độ nước V4, chỉ khi thiếu nhiệt lớn nhất > 5 K mới đổi van từ `min(heat/2, 1)` thành `heat/max_heat`, thử phân bổ nước theo mức thiếu nhiệt. Đây là giả thuyết điều khiển, không phải giải tối ưu công suất có bảo đảm.

Đã phát hiện lỗi ở lượt 285 K đầu: measurement AHU-system là `ahu_1_outside_air_temperature_sensor`, không phải tên chung `outside_air_temperature_sensor`; giải chuẩn hóa theo tên chung làm đọc sai. Đã sửa và thêm test cho cả raw/prefixed-normalized sensor; V4 không đọc sensor này nên không bị ảnh hưởng. **Loại cả hai lượt đầu 285 K khỏi chọn ứng viên**, giữ log và [experiment_status.json](../results/v5_cooling_flow_screen/experiment_status.json), không ghi đè. Lượt 288 K sau sửa là kết quả hợp lệ.

| Hướng hợp lệ | Fairbanks: mean loss / so V4 | Phoenix: mean loss / so V4 | Quyết định |
| --- | --- | --- | --- |
| V4 | 0,128948 / mốc | 0,054506 / mốc | Giữ đối chứng/bản nộp |
| Gió cấp 288 K + giảm lưu lượng | 0,128948 / trùng V4 | 0,057081 / **tăng 4,73%** | Không chọn |
| Ưu tiên nước nóng | 0,170502 / **tăng 32,23%** | 0,054506 / trùng V4 | Không chọn |

Ở Phoenix, bản 288 K giảm energy loss 8,62% nhưng comfort tăng 18,75%, carbon tăng 1,83%. Ở Fairbanks, ưu tiên nước nóng làm comfort tăng 64,40%, energy tăng 15,84%, carbon tăng 14,52%. Chưa có V5 thắng V4 ổn định; không dùng các lợi ích đơn lẻ để kết luận đã cải tiến.

Hai lượt ưu tiên nhiệt tối 27/11 bị gián đoạn ở 1.440/2.016, không có checkpoint/process còn sống khi kiểm tra sáng 28/11. Đã chạy lại đúng hai lượt vào [v5_heat_priority_screen_retry](../results/v5_heat_priority_screen_retry), mỗi lượt 2.016 bước, khoảng 261 giây khi chạy đồng thời. Giữ thư mục cũ làm bằng chứng gián đoạn. Hai lượt 288 K đã hoàn tất trước đó trong khoảng 282/285 giây, không chạy lại. Các đối chứng đều tái dùng; timestamp/occupancy/thời tiết và hash simulator/V2–V4/config khớp. Nguồn giữ nguyên trong từng rollout.

**34 test đều qua; không chọn hai hướng này, không chạy validation/đóng gói V5.** Không đổi V1–V4 hoặc notebook. Tổng hợp máy đọc được: [v5_followup_summary.json](../results/v5_followup_summary.json); bảng từng lượt trong thư mục kết quả tương ứng. Mọi lượt của đợt này đã kết thúc, không còn mô phỏng chạy ngầm.

## Đo V4 và chốt đợt tìm kiếm tham số — 28/11

Đã mở rộng [trace_heating.py](../trace_heating.py) để chọn V4 và thư mục đối chứng; giữ chế độ V2 mặc định. Không sửa policy V1–V4, vật lý simulator hoặc notebook. Đã đo **720 bước/case** trên building 1/Fairbanks và Phoenix, mỗi lượt khoảng 105–106 giây khi chạy đồng thời. Cả hai hoàn tất; timestamp/occupancy khớp, nhiệt độ/reward sai lệch tối đa `5,69e-14`, trong dung sai `1e-10`. Hash nguồn policy/simulator được đối chiếu với cache và kiểm tra không đổi trong lượt đo. Đây là prefix ngắn, không thay kết quả 2.016 bước.

| Mẫu zone có người | Fairbanks | Phoenix |
| --- | ---: | ---: |
| Số mẫu lạnh / nóng so với dải tại thời điểm solver | 2.186 / 159 | 451 / 3.834 |
| Mẫu lạnh chạm giới hạn nhiệt độ gió ra | 57,64% | 21,29% |
| Mẫu lạnh có nhiệt ròng âm | 40,53% | 30,38% |
| Mẫu lạnh bị giới hạn tổng lưu lượng AHU | 0% | 0% |

**Diễn giải:** Chưa có cơ sở ưu tiên tăng nhiệt độ nước ở Fairbanks: nước thực tế đã gần mục tiêu, chỉ khoảng 1,05% mẫu lạnh thấp hơn mục tiêu >2 K. Trong mẫu thiếu nhiệt >3 K, 84,56% chạm giới hạn gió ra; giảm gió thêm có thể làm giảm nhiệt mang vào phòng. Tuy nhiên nhiều mẫu lạnh nhẹ vẫn bị gió cấp lạnh kéo nhiệt xuống, nên tăng gió đồng loạt cũng chưa có cơ sở. Cần tìm phối hợp lượng gió và độ mạnh phản hồi. Phoenix khi AHU bật chủ yếu đã cấp lạnh đúng chiều; chỉ 3,70% mẫu nóng mở hết damper, không có dấu hiệu chạm trần tổng lưu lượng trong prefix này. Ưu tiên phối hợp gain với nhiệt độ gió cấp thay vì giảm lưu lượng theo công thức vừa thất bại.

Nhiệt ròng ở đây tính theo nhiệt độ zone trước solver; occupancy lấy thụ động từ reward sau bước. Policy quyết định bằng observation trước đó, vì vậy các mẫu chuyển lịch/trễ một bước không chứng minh action sai. Khi AHU tắt, luồng khí sàn số học chỉ tạo khoảng 0,045 W ở Phoenix: không gọi đây là sưởi ngược đáng kể. Chẩn đoán dùng thêm ngưỡng ±1 W. Dữ liệu và hash: [v4_trace/](../results/v4_trace/), [diagnosis.json](../results/v4_trace/diagnosis.json).

**Đợt tìm kiếm đã thực hiện:** đồng thời 3 tham số, 8 tổ hợp của `HEATING_AIRFLOW_SCALE ∈ {0.40, 0.65}`, `FULL_DEMAND_K ∈ {1.25, 2.75}`, `COOLING_SUPPLY_K ∈ {289, 291}`. V4 `(0.5, 2, 290)` giữ làm đối chứng từ cache. `FULL_DEMAND_K` tác động cả damper, reheat và nhu cầu nước; phải đánh giá cả comfort/energy/carbon, không xem là chỉ chỉnh quạt. Đây là miền thử có cơ sở vật lý, chưa phải bộ tham số tối ưu.

Sàng lọc 720 bước trên hai case, tối đa hai ứng viên tốt chạy 2.016 bước/case; ưu tiên ứng viên giảm mean loss và không làm từng case xấu hơn V4 quá 1%, đồng thời xem riêng comfort. Giới hạn development 45 phút, tối đa hai rollout đồng thời; hết ngân sách thì dừng sau rollout đang chạy, không tự mở rộng. Chỉ một ứng viên qua cổng mới tới validation building 7; không chỉnh theo validation, giữ building 5/8. Quy định chi tiết: [parameter_search_plan.json](../results/v4_trace/parameter_search_plan.json). Prefix ngắn chỉ loại ứng viên kém, không đủ kết luận thắng.

### Kết quả tìm kiếm — 28/11

Thêm một class `TransferPolicyV5Tuned` trong [file V5](../smart_buildings/baselines/transfer_policy_v5.py), mặc định khớp V4; cấu hình được nạp qua `--policy-config` của [screen_policy.py](../screen_policy.py) và ghi vào manifest/hash. File mới duy nhất là [search_v5_parameters.py](../search_v5_parameters.py), tự chạy 8 tổ hợp rồi tối đa hai bản xác nhận dài; không thêm class cho từng tổ hợp hoặc sửa V1–V4/notebook. Đã qua **37 test**, gồm mặc định tương đương V4, tác động tham số và chặn cấu hình sai.

Đã hoàn tất 16 lượt sàng lọc 720 bước và 4 lượt xác nhận 2.016 bước. Hai bản tốt nhất vòng ngắn là 03/04; chỉ khác nhiệt độ gió lạnh 289/291 K. Timestamp, occupancy, thời tiết và physics/config được kiểm tra tương thích cache V4. Bảng dưới là **mean loss trên 2.016 bước, thấp hơn tốt hơn**:

| Bản | Fairbanks | Phoenix | Trung bình / so V4 |
| --- | ---: | ---: | ---: |
| V4 đối chứng | 0,128948 | 0,054506 | 0,091727 / mốc |
| Tổ hợp 03 | 0,112348 | 0,043066 | 0,077707 / **−15,28%** |
| Tổ hợp 04 | 0,112348 | 0,050937 | 0,081642 / −10,99% |

**Chọn 03 để validation**, với cấu hình cố định [candidate_03.json](../results/v5_parameter_search/configs/candidate_03.json): gió sưởi `0.4`, đạt yêu cầu tối đa ở độ lệch `2.75 K`, gió lạnh `289 K`. Đây vẫn là luật V4 được chỉnh phối hợp, không ghép các nhánh lịch/recovery đã thất bại. Trên development, phản hồi nhẹ hơn và gió sưởi thấp hơn giúp giảm loss năng lượng/carbon; chưa suy ra hiệu quả trên tòa nhà mới.

Đánh đổi cần nhớ: Fairbanks tổng loss giảm **12,87%**, nhưng comfort loss **tăng 9,39%**; energy/carbon giảm 27,18%/23,67%. Phoenix tổng giảm **20,99%**, cả comfort/energy/carbon đều giảm (7,47%/31,39%/34,08%). Không gọi đây là thắng mọi thành phần hoặc dự đoán điểm Kaggle.

Một lượt Fairbanks bị `WinError 5` khi thay file tiến độ. Đã thêm retry có giới hạn cho ghi JSON, kiểm tra khóa tạm thời/lỗi kéo dài; chỉ chạy lại lượt lỗi vào `retry_01`, tái dùng toàn bộ lượt hoàn tất. Log cũ và provenance sửa runner được giữ. `--resume` tái dùng các lượt hoàn tất, chạy lại phần chưa hoàn tất vào đường dẫn mới; thay đổi policy/physics/config/plan sẽ bị chặn. Khi sửa riêng runner, phải có audit hash trước/sau.

Đầu ra cần xem: [search_summary.json](../results/v5_parameter_search/search_summary.json) (quyết định và đường dẫn từng lượt), [screen_ranking.json](../results/v5_parameter_search/screen_ranking.json) (đủ 8 tổ hợp), [audit.json](../results/v5_parameter_search/audit.json) (20 lượt hoàn tất, hash V1–V4/notebook giữ nguyên). Chạy bằng `.venv/Scripts/python.exe search_v5_parameters.py --output-dir results/<thu_muc_moi>`; xem `search_status.json`, chi tiết bước trong log từng case. Các lượt đã kết thúc, không còn mô phỏng của đợt này chạy ngầm.

### Validation building 7 — hoàn tất 28/11

Giữ nguyên cấu hình 03 `(0.4, 2.75, 289 K)`, chạy hai case **2.016 bước**, khoảng 148 giây/lượt khi chạy đồng thời; đối chứng V4 tái dùng. Chỉ mở validation cho bản đã được chọn qua `--selection-record` trong [screen_policy.py](../screen_policy.py): kiểm tra cấu hình/hash, mã policy và kết quả development hoàn tất. Kiểm tra đã qua: chấp nhận bản chọn; chặn đổi tham số, horizon hoặc hash. Không sửa policy, không thêm file nguồn và không tìm tham số trên validation.

| Case | Mean loss V4 | Mean loss ứng viên 03 | So V4 |
| --- | ---: | ---: | ---: |
| Fairbanks 7 | 0,031080 | 0,021665 | **−30,29%** |
| Phoenix 3 | 0,020962 | 0,019717 | **−5,94%** |
| Trung bình | 0,026021 | 0,020691 | **−20,48%** |

**Qua gate đã ghi trước khi xem kết quả:** mean loss giảm và không case nào xấu hơn 1%. Fairbanks comfort/energy/carbon loss giảm 10,58%/66,39%/45,92%. Phoenix comfort loss **tăng 7,07%**, energy/carbon giảm 24,76%/28,17%; không phải thắng mọi thành phần. Timestamp, occupancy, thời tiết khớp đối chứng; toàn bộ hash manifest giữ nguyên trong các lượt. Action local khoảng 1,51–1,57 ms/lần, chưa chứng nhận runtime Kaggle.

Chi tiết: [validation_summary.json](../results/v5_tuned_validation_building7/validation_summary.json), [comparison.csv](../results/v5_tuned_validation_building7/comparison.csv); quy tắc trước phép đo ở [protocol.json](../results/v5_tuned_validation_building7/protocol.json). Building 7 đã từng đánh giá V3/V4, nên đây là kiểm tra một ứng viên V5 cố định trên nhóm validation, không phải final holdout chưa từng dùng. Giữ building 5/8. Hai lượt đã kết thúc.

### Xác nhận building 4 — hoàn tất 28/11

Giữ nguyên cấu hình 03 và chạy hai case 2.016 bước, tái dùng V4. Runner chỉ mở `confirmation` khi `--selection-record` khớp bản chọn và `--validation-record` xác nhận đã qua building 7. Đã kiểm tra chặn validation thất bại, khác ứng viên, chưa hoàn tất hoặc khác tham số. Không sửa policy hoặc thêm file nguồn.

| Case | Mean loss V4 | Mean loss V5 | So V4 |
| --- | ---: | ---: | ---: |
| Fairbanks 4 | 0,013110 | 0,011105 | **−15,30%** |
| Phoenix 8 (building 4) | 0,009818 | 0,009365 | **−4,62%** |
| Trung bình | 0,011464 | 0,010235 | **−10,72%** |

**Qua gate, giữ cấu hình 03 để đóng gói.** Fairbanks giảm comfort/energy/carbon loss 4,18%/34,44%/35,09%. Phoenix comfort loss **tăng 7,23%**, energy/carbon giảm 23,20%/35,11%; vẫn có đánh đổi. Số lần chuyển trạng thái AHU giảm trên cả hai case. Gộp bốn case validation/xác nhận building 7/4, mean loss giảm **17,50%** so V4; không phải ước lượng điểm Kaggle.

Hai lượt hoàn tất khoảng 693 giây/lượt khi chạy đồng thời; action khoảng 5,15–5,16 ms. Đây là đo local, cần benchmark Bang-Bang cùng điều kiện trước khi kết luận giới hạn runtime. Timestamp/occupancy/thời tiết khớp cache, hash manifest và nguồn V1–V4/notebook V4 giữ nguyên. Building 4/7 đã được dùng cho các phiên bản trước; chưa mở final holdout building 5/8.

Kết quả đầy đủ: [confirmation_summary.json](../results/v5_tuned_confirmation_building4/confirmation_summary.json), [comparison.csv](../results/v5_tuned_confirmation_building4/comparison.csv); gate ghi trước phép đo trong [protocol.json](../results/v5_tuned_confirmation_building4/protocol.json). Các lượt đã kết thúc, không còn mô phỏng của đợt này chạy ngầm.

**Bước tiếp theo là bước cuối chuẩn bị notebook V5:** bổ sung xuất V5 vào công cụ đóng gói hiện có, nhúng đúng cấu hình 03, kiểm tra action tương đương bản local, offline/interface và runtime so Bang-Bang. Chỉ sau khi qua các kiểm tra mới giao notebook để nộp. Hiện **chưa đóng gói/nộp V5**; V4 vẫn là bản nộp hiện tại.

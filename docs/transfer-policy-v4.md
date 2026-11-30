# V4 — ổn định AHU và phối hợp áp suất gió

Ngày bắt đầu: 27/11/2026. V4 là ứng viên thử nghiệm kế thừa V3; chưa thay bản nộp V3. Theo yêu cầu rút ngắn thời gian, gộp các thay đổi cùng nhóm AHU thay vì đo từng thay đổi riêng ngay từ đầu.

Cập nhật 28/11: người dùng báo đã nộp V4, điểm Kaggle **0,03478** (V3: 0,04664; V2: 0,05635). Chưa trực tiếp đối chiếu submission/version; các đoạn bên dưới ghi lại quá trình thử và kiểm tra local trước khi nộp. Giữ bản chỉ áp suất làm đối chứng cho V5.

## Vấn đề và thay đổi

V3 bật AHU khi bất kỳ zone nào vừa lệch khỏi dải comfort. Nhu cầu nhỏ dao động quanh ngưỡng có thể gây bật/tắt liên tục. V3 giảm cửa gió khi sưởi nhưng áp suất gió vẫn theo độ lệch nhiệt như V2. V4 thử ba thay đổi:

| Phần | Luật khởi đầu | Lý do thử |
| --- | --- | --- |
| Hysteresis | AHU đang tắt chỉ bật khi nhu cầu lớn nhất ≥ 0,3 K; đang bật chỉ được tắt khi nhu cầu ≤ 0,1 K | Tránh đổi trạng thái ngay khi chạm biên comfort; vùng 0,1–0,3 K giữ trạng thái cũ |
| Giữ trạng thái | Tối thiểu 3 quyết định bật và 3 quyết định tắt; zone lệch ≥ 2 K được bật ngay, bỏ qua thời gian tắt tối thiểu | Hạn chế đóng ngắt nhanh, có đường phục hồi khi lệch lớn |
| Áp suất gió | Khi bật: `max(200 Pa, 2000 Pa × cửa_gió_yêu_cầu_lớn_nhất)`; khi tắt: 0 Pa | Phối hợp với yêu cầu gió đã giảm ở V3; 200 Pa là mức tối thiểu AHU đang chạy trong simulator hiện tại |

Nhu cầu của AHU là độ lệch lớn nhất của các zone thuộc nó ra ngoài dải sưởi/lạnh, sau khi giải chuẩn hóa observation. Cửa gió được chuyển từ action chuẩn hóa về phần trăm vật lý bằng metadata trước khi tính áp suất. Ví dụ chỉ sưởi mạnh: V3 yêu cầu damper 50%, V4 đặt áp suất 1.000 Pa thay vì 2.000 Pa của V3; làm lạnh mạnh vẫn tới 2.000 Pa.

Ba quyết định tương ứng 15 phút ở timestep 5 phút hiện tại; code đếm lần gọi, không có đồng hồ phút độc lập. Cần một lần gọi `get_action` mỗi bước và một instance mới mỗi rollout. Trạng thái lưu riêng từng AHU và khởi tạo cho phép bật ngay nếu đủ nhu cầu. Khi giữ bật dù đã hết nhu cầu, AHU vẫn có áp suất tối thiểu và mức thông gió tối thiểu của simulator.

Với cùng observation, luật cửa gió, reheat, nhiệt độ gió/nước, áp suất bơm và lệnh bơm giữ như V3. Đây là **áp suất gió AHU**, không phải áp suất bơm nước. Điều này cũng có nghĩa bơm vẫn có thể chạy khi AHU tạm tắt theo hysteresis; chưa thử tối ưu nước trong nhóm này.

## Rủi ro và cách đánh giá

Giữ bật có thể đưa thêm khí lạnh vào zone; giảm áp suất có thể làm thiếu lưu lượng; chờ bật có thể làm tăng lệch nhiệt. Ngưỡng 0,3/0,1 K, số bước 3 và hệ số áp suất đều là giá trị thử, chưa tối ưu. Nếu nhóm tốt thì giữ ứng viên; nếu xấu mới tách nhóm để tìm nguyên nhân. Không thể quy toàn bộ mức cải thiện cho một thay đổi riêng khi thử gộp.

- [transfer_policy_v4.py](../smart_buildings/baselines/transfer_policy_v4.py): policy mới; [evaluate.py](../smart_buildings/evaluate.py) thêm khóa `transfer_v4`, mặc định V2 giữ nguyên.
- [transfer_policy_test.py](../smart_buildings/baselines/transfer_policy_test.py): 16 test đã qua, gồm 5 test V4 cho hysteresis, dwell/khẩn cấp, áp suất theo damper vật lý, floor/off và trạng thái độc lập giữa AHU/instance.
- [screen_policy.py](../screen_policy.py): dùng lại runner, thêm chọn baseline V3 đã lưu và số lần đổi lệnh bật/tắt AHU. Kiểm timestamp/occupancy, thành phần loss và hash simulator/nguồn V3/config khi tái dùng đối chứng.

Sàng lọc đúng hai case building 1/Fairbanks 1 và Phoenix 5, 2.016 bước/case theo [chia tập](../experiments/evaluation_split.json). Đối chứng V3 tại [v3_heating_airflow_05](../results/v3_heating_airflow_05), không chạy lại. Chỉ ứng viên đáng giữ mới sang validation; building 5/8 tiếp tục giữ riêng.

```powershell
& ./.venv/Scripts/python.exe -m unittest smart_buildings.baselines.transfer_policy_test
& ./.venv/Scripts/python.exe screen_policy.py --policy transfer_v4 --scenario building_train_1/fairbanks_1 --baseline-policy transfer_v3 --baseline-results results/v3_heating_airflow_05 --output-dir results/v4_ahu_screen
& ./.venv/Scripts/python.exe screen_policy.py --policy transfer_v4 --scenario building_train_1/phoenix_5 --baseline-policy transfer_v3 --baseline-results results/v3_heating_airflow_05 --output-dir results/v4_ahu_screen
& ./.venv/Scripts/python.exe screen_policy.py --policy transfer_v4 --baseline-policy transfer_v3 --baseline-results results/v3_heating_airflow_05 --output-dir results/v4_ahu_screen --compare-only
```

## Trạng thái

Đã qua 16 test và lượt thử 24 bước tại [v4_ahu_smoke_verified](../results/v4_ahu_smoke_verified), nguồn giữ nguyên đến cuối. Lượt thử trước tại `v4_ahu_smoke` bị loại vì runner thay đổi khi đang chạy; không dùng để kết luận. Smoke hợp lệ chưa có người, chỉ kiểm tra chạy được.

**Đã xong hai lượt sàng lọc**, mỗi lượt 2.016 bước, khoảng 974 giây/lượt trên máy lúc chạy. Cùng timestamp, occupancy và nhiệt độ ngoài trời với đối chứng; hash simulator, nguồn V2/V3 và config khớp; ba thành phần loss khớp reward đổi dấu. Có 624/779 bước có người ở Fairbanks/Phoenix. Runtime tính riêng policy V4 khoảng 9,61/8,76 ms mỗi action, chưa phải kiểm runtime chính thức và không so tốc độ với lần V3 cũ vì tải máy khác nhau.

| Case building 1 | Mean loss V3 | Mean loss V4 | Tổng loss V4 so với V3 | Comfort loss | Energy loss | Carbon loss | Đổi trạng thái AHU V3 → V4 |
| --- | ---: | ---: | --- | --- | --- | --- | ---: |
| Fairbanks 1 | 0,198392 | 0,128359 | Giảm 35,30% | Giảm 32,62% | Giảm 44,22% | Giảm 32,15% | 120 → 194 |
| Phoenix 5 | 0,060723 | 0,061543 | **Tăng 1,35%** | Giảm 0,74% | **Tăng 3,35%** | **Tăng 2,10%** | 1.912 → 1.917 |

Mean loss trung bình hai case từ 0,129557 xuống 0,094951, giảm 26,71%, nhưng con số này che khuất việc Phoenix xấu đi. Số lần đổi trạng thái là tổng chênh lệch lệnh run giữa hai bước liên tiếp trên mọi AHU, không tính khởi tạo đầu lượt.

Kiểm thêm độ dài các đoạn trạng thái (bỏ đoạn đầu/cuối bị cắt bởi horizon): V4 không có đoạn bật dưới 3 bước ở cả hai case. Đoạn tắt dưới 3 bước vẫn được phép vì ngoại lệ bật khẩn cấp. Như vậy luật giữ bật hoạt động, nhưng **chưa đạt mục tiêu giảm tổng số lần bật/tắt** trong vòng phản hồi nhiệt thực tế; không được suy từ unit test rằng chỉ số rollout chắc chắn tốt hơn.

Số liệu: [comparison.csv](../results/v4_ahu_screen/comparison.csv), [changes.json](../results/v4_ahu_screen/changes.json), [dwell_checks.json](../results/v4_ahu_screen/dwell_checks.json). Không quy kết lợi ích Fairbanks cho riêng reset áp suất hay hysteresis vì đang thử gộp.

**Quyết định sau bước đầu:** giữ code V4 làm ứng viên nghiên cứu, **chưa chọn cả nhóm thay V3, chưa chạy validation hoặc đóng gói V4**. V3 tiếp tục là bản dự phòng/nộp đã chuẩn bị. Bước tiếp theo là hai phép tách nhóm trên chính case development Phoenix: (1) chỉ hysteresis + giữ trạng thái, dùng lại áp suất V3; (2) chỉ áp suất theo damper, dùng lại bật/tắt V3. Tái dùng đối chứng hiện có; ứng viên đáng giữ sau đó phải được kiểm lại Fairbanks trước khi sang validation. Chưa chạy hai phép tách trong bước này. Cả hai rollout sàng lọc đã dừng, không chạy thêm bài ngầm.

## Tách nhóm trên Phoenix

Thêm hai class ngay trong [file V4](../smart_buildings/baselines/transfer_policy_v4.py), không tạo file policy/runner mới:

- `transfer_v4_stability`: dùng lệnh AHU của V4, mọi yêu cầu liên tục và lệnh bơm giống V3 tại cùng observation. V3 hiện stateless nên có thể gọi lại để giữ đúng luật nguồn, không dịch trạng thái thêm một bước.
- `transfer_v4_pressure`: dùng lệnh bật/tắt V3, chỉ đổi áp suất gió theo công thức V4. Không hysteresis, không giữ trạng thái.

Đã qua 19 test, gồm 3 test mới kiểm phạm vi thay đổi của từng biến thể và giải chuẩn hóa damper. Fingerprint AST của class V4 gốc giữ nguyên sau khi thêm class, nên kết quả V4 đầy đủ trước đây vẫn dùng làm đối chứng được. Runner thêm `--compare-scenarios` chỉ để so một tập con của các case đã chốt; không mở thêm dữ liệu validation.

Đã hoàn tất hai lượt Phoenix 5 của building 1, mỗi lượt 2.016 bước tại [v4_ablation_stability](../results/v4_ablation_stability) và [v4_ablation_pressure](../results/v4_ablation_pressure), khoảng 283–286 giây/lượt. Giữ nguyên ngưỡng 0,3/0,1 K, số bước 3 và hệ số áp suất; chỉ bật/tắt nhóm tính năng. Dùng lại V3 và V4 đầy đủ đã lưu; chưa chạy Fairbanks hoặc validation trong bước tách này. Thời gian chạy khác đợt trước không được dùng để kết luận policy nhanh hơn vì tải máy khác nhau.

```powershell
& ./.venv/Scripts/python.exe screen_policy.py --policy transfer_v4_stability --scenario building_train_1/phoenix_5 --baseline-policy transfer_v3 --baseline-results results/v3_heating_airflow_05 --output-dir results/v4_ablation_stability
& ./.venv/Scripts/python.exe screen_policy.py --policy transfer_v4_pressure --scenario building_train_1/phoenix_5 --baseline-policy transfer_v3 --baseline-results results/v3_heating_airflow_05 --output-dir results/v4_ablation_pressure
# So sánh riêng Phoenix; đổi stability thành pressure và thư mục tương ứng cho biến thể kia.
& ./.venv/Scripts/python.exe screen_policy.py --policy transfer_v4_stability --baseline-policy transfer_v3 --baseline-results results/v3_heating_airflow_05 --output-dir results/v4_ablation_stability --compare-only --compare-scenarios building_train_1/phoenix_5
```

### Kết quả và quyết định

Đã đối chiếu đủ 2.016 dòng cho cả bốn trường hợp: timestamp, occupancy và nhiệt độ ngoài trời trùng tuyệt đối; có 779 bước có người. Simulator, nguồn V2/V3 và config khớp hash đối chứng, nguồn giữ nguyên trong hai rollout mới. Bảng dưới dùng đúng các lượt hoàn tất, không chạy lại đối chứng:

| Policy trên Phoenix 5 | Mean loss | Tổng loss so với V3 | Comfort loss | Energy loss | Carbon loss | Số lần đổi trạng thái AHU |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| V3 | 0,060723 | Mốc | 55,858477 | 53,438521 | 13,120608 | 1.912 |
| V4 đầy đủ | 0,061543 | Tăng 1,35% | 55,445237 | 55,230425 | 13,395497 | 1.917 |
| Chỉ giữ trạng thái | 0,067426 | **Tăng 11,04%** | 61,022954 | 59,974366 | 14,934326 | 2.306 |
| Chỉ reset áp suất | 0,054506 | **Giảm 10,24%** | 49,099613 | 49,063631 | 11,720554 | 2.064 |

Trên case này, bản chỉ áp suất giảm comfort loss 12,10%, energy loss 8,19%, carbon loss 10,67%. Nhưng số lần bật/tắt vẫn tăng 7,95%: chưa đạt mục tiêu giảm chu kỳ. Bộ hysteresis/giữ trạng thái với tham số hiện tại làm cả ba thành phần loss xấu đi khi thử riêng; kết quả không có nghĩa mọi cách hysteresis đều xấu trên mọi scenario.

**Chọn `transfer_v4_pressure` làm ứng viên kiểm tra tiếp, bỏ nhóm giữ trạng thái hiện tại khỏi ứng viên đó; giữ nguyên code các biến thể để đối chứng.** Chưa thay V3, chưa đóng gói/nộp V4 và chưa đánh giá trên building khác. Kết luận hiện chỉ giới hạn trên Phoenix development, không chọn policy theo ID tòa nhà hoặc tên thời tiết.

Bảng bốn trường hợp: [ablation_comparison.csv](../results/v4_ablation_pressure/ablation_comparison.csv), [ablation_summary.json](../results/v4_ablation_pressure/ablation_summary.json). Hai lượt đã kết thúc, không còn mô phỏng của bước này chạy ngầm.

## Kiểm lại bản chỉ áp suất trên Fairbanks

Đã chạy xong `transfer_v4_pressure` trên building 1/Fairbanks 1 đủ 2.016 bước trong 390 giây; thời gian tính policy trung bình 3,06 ms/action trên tải máy lúc chạy. Không sửa code, không chạy lại V3, V4 đầy đủ hoặc Phoenix. Runner xác nhận nguồn giữ nguyên trong rollout và hash simulator/nguồn V2–V3/config khớp đối chứng. Timestamp, occupancy và nhiệt độ ngoài trời trùng tuyệt đối giữa ba policy trên từng case; Fairbanks/Phoenix có 624/779 bước có người.

| Case building 1 | Mean loss V3 | Mean loss chỉ áp suất | Tổng loss so với V3 | Comfort loss | Energy loss | Carbon loss | Đổi trạng thái AHU V3 → chỉ áp suất |
| --- | ---: | ---: | --- | --- | --- | --- | ---: |
| Fairbanks 1 | 0,198392 | 0,128948 | Giảm 35,00% | Giảm 32,40% | Giảm 43,92% | Giảm 31,80% | 120 → 152 |
| Phoenix 5 (tái dùng) | 0,060723 | 0,054506 | Giảm 10,24% | Giảm 12,10% | Giảm 8,19% | Giảm 10,67% | 1.912 → 2.064 |

Mean loss trung bình hai case giảm từ 0,129557 xuống 0,091727, tương ứng 29,20%. Trên Fairbanks, bản chỉ áp suất có loss cao hơn V4 đầy đủ 0,46%, nhưng tránh được mức tăng loss của V4 đầy đủ trên Phoenix. **Giữ bản chỉ áp suất làm ứng viên sang validation**, dùng cùng một luật trên mọi tòa nhà/thời tiết. Kết quả chỉ chứng minh trên hai case development ngắn; chưa đủ để kết luận điểm Kaggle sẽ tăng. Số lần bật/tắt vẫn tăng 26,67% ở Fairbanks và 7,95% ở Phoenix, nên mục tiêu giảm chu kỳ chưa đạt.

Kết quả hai case: [comparison.csv](../results/v4_ablation_pressure/comparison.csv), [screening_changes.json](../results/v4_ablation_pressure/screening_changes.json). Các file ablation Phoenix phía trên giữ nguyên. Bước này chỉ bổ sung kết quả và docs, không thêm file mã nguồn. Rollout đã kết thúc, không còn bài mô phỏng này chạy ngầm; chưa thay hoặc đóng gói lại V3.

## Validation building 7

Đã hoàn tất hai lượt `transfer_v4_pressure` trên Fairbanks 7/Phoenix 3, mỗi lượt 2.016 bước và 777 bước có người, khoảng 179–180 giây/lượt khi chạy đồng thời. Tái dùng V3 tại [v3_validation_building7](../results/v3_validation_building7), không chỉnh policy hoặc tham số theo validation. Timestamp, occupancy, thời tiết trùng tuyệt đối; hash simulator, nguồn V2/V3 và config khớp đối chứng; nguồn giữ nguyên suốt lượt chạy. Thời gian tính policy 1,75/1,70 ms mỗi action theo thứ tự Fairbanks/Phoenix, chưa phải kiểm runtime chính thức.

| Case building 7 | Mean loss V3 | Mean loss chỉ áp suất | Tổng loss so với V3 | Comfort loss | Energy loss | Carbon loss | Đổi trạng thái AHU V3 → chỉ áp suất |
| --- | ---: | ---: | --- | --- | --- | --- | ---: |
| Fairbanks 7 | 0,046821 | 0,031080 | Giảm 33,62% | Giảm 29,08% | Giảm 44,71% | Giảm 32,52% | 500 → 592 |
| Phoenix 3 | 0,021214 | 0,020962 | Giảm 1,19% | Giảm 2,02% | **Tăng 0,16%** | Giảm 0,24% | 1.803 → 1.866 |

Mean loss trung bình hai case giảm 23,51%. Hiệu quả trên Phoenix nhỏ hơn development; energy loss tăng nhẹ và đóng ngắt vẫn tăng trên cả hai case. **Cho ứng viên sang xác nhận building 4, giữ nguyên tham số**, chưa thay bản nộp V3 và chưa tuyên bố cải thiện trên toàn bộ tập train/Kaggle.

Chỉ sửa [screen_policy.py](../screen_policy.py): mở đúng `transfer_v4_pressure` ở stage validation với đối chứng V3, đường dẫn cache và output chỉ định rõ. Cache kiểm stage/completion và hash phần simulator/V2/V3/config thay vì buộc toàn bộ runner cũ có cùng hash. Các cổng V2/V3 cũ giữ nguyên; full V4, stability-only và pressure-only ở confirmation vẫn bị chặn. Đã kiểm ba trường hợp lệnh sai bị từ chối; 19 test policy đều qua. Không thêm file mã nguồn.

```powershell
# Chạy từng case; thay fairbanks_7 bằng phoenix_3 cho lượt còn lại.
& ./.venv/Scripts/python.exe screen_policy.py --stage validation --policy transfer_v4_pressure --scenario building_train_7/fairbanks_7 --baseline-policy transfer_v3 --baseline-results results/v3_validation_building7 --output-dir results/v4_pressure_validation_building7
& ./.venv/Scripts/python.exe screen_policy.py --stage validation --policy transfer_v4_pressure --baseline-policy transfer_v3 --baseline-results results/v3_validation_building7 --output-dir results/v4_pressure_validation_building7 --compare-only
```

Kết quả: [comparison.csv](../results/v4_pressure_validation_building7/comparison.csv), [changes.json](../results/v4_pressure_validation_building7/changes.json). Hai lượt đã kết thúc, không còn chạy ngầm.

## Xác nhận building 4 và chốt ứng viên V4

Đã hoàn tất Fairbanks 4/Phoenix 8 với `transfer_v4_pressure`, mỗi case 2.016 bước, tương ứng 779/624 bước có người. Chạy đồng thời khoảng 376–377 giây/lượt; thời gian tính policy 2,61/2,60 ms/action trên tải máy lúc chạy. Tái dùng V3 tại [v3_confirmation_building4_retry](../results/v3_confirmation_building4_retry). Timestamp, occupancy và nhiệt độ ngoài trời khớp tuyệt đối; hash simulator, nguồn V2/V3 và config khớp cache; nguồn giữ nguyên suốt lượt. Không đổi tham số hoặc policy theo kết quả validation.

| Case building 4 | Mean loss V3 | Mean loss chỉ áp suất | Tổng loss so với V3 | Comfort loss | Energy loss | Carbon loss | Đổi trạng thái AHU V3 → chỉ áp suất |
| --- | ---: | ---: | --- | --- | --- | --- | ---: |
| Fairbanks 4 | 0,019554 | 0,013110 | Giảm 32,95% | Giảm 20,29% | Giảm 48,13% | Giảm 46,55% | 496 → 504 |
| Phoenix 8 | 0,011379 | 0,009818 | Giảm 13,72% | Giảm 6,91% | Giảm 20,95% | Giảm 31,27% | 675 → 751 |

Trung bình hai case building 4 giảm 25,88%. Tính chung bốn case của building 4/7, mean loss từ 0,024742 xuống 0,018743, giảm **24,25% so với V3**, tốt hơn trên cả bốn case về tổng loss và comfort. Energy loss Phoenix của building 7 vẫn tăng nhẹ 0,16%; số lần đổi trạng thái AHU tăng ở cả bốn case. Đây là kiểm định ngắn trong phân phối train, chưa phải điểm toàn tập hoặc điểm Kaggle.

**Chốt bản chỉ áp suất làm ứng viên đóng gói V4**, bỏ nhóm hysteresis/giữ trạng thái khỏi bản đóng gói; giữ các biến thể thí nghiệm để đối chứng. Bản nộp V3 vẫn được giữ làm dự phòng. Chỉ mở rộng điều kiện cổng trong [screen_policy.py](../screen_policy.py) để cho đúng ứng viên này vào confirmation với cache V3 và output chỉ định rõ; không thêm file mã nguồn, không đổi luật điều khiển. Đã kiểm lệnh thiếu đối chứng/output, full V4 và stability-only đều bị từ chối ở cổng confirmation.

```powershell
# Thay fairbanks_4 bằng phoenix_8 cho case còn lại.
& ./.venv/Scripts/python.exe screen_policy.py --stage confirmation --policy transfer_v4_pressure --scenario building_train_4/fairbanks_4 --baseline-policy transfer_v3 --baseline-results results/v3_confirmation_building4_retry --output-dir results/v4_pressure_confirmation_building4
& ./.venv/Scripts/python.exe screen_policy.py --stage confirmation --policy transfer_v4_pressure --baseline-policy transfer_v3 --baseline-results results/v3_confirmation_building4_retry --output-dir results/v4_pressure_confirmation_building4 --compare-only
```

Số liệu: [comparison.csv](../results/v4_pressure_confirmation_building4/comparison.csv), [changes.json](../results/v4_pressure_confirmation_building4/changes.json). Hai lượt đã kết thúc, không còn mô phỏng của bước này chạy ngầm.

## Hoàn tất bước cuối chuẩn bị local V4 — đóng gói

Đã sinh [transfer_v4.ipynb](../submission/v4/transfer_v4.ipynb), [policy_v4.py](../submission/v4/policy_v4.py), [manifest.json](../submission/v4/manifest.json) và [local_validation.json](../submission/v4/local_validation.json). Notebook chọn đúng `TransferPolicyV4PressureOnly`/`transfer_v4_pressure`: nhúng lớp nền V2, V3 và lớp chỉ áp suất; lấy hai hằng số áp suất từ nguồn để chèn thành literal. Không nhúng class hysteresis/giữ trạng thái. Không đổi policy nguồn hoặc tham số; hash bốn đầu ra V2 và bốn đầu ra V3 giữ nguyên.

Mở rộng hai script có sẵn [build_submission.py](../build_submission.py) và [validate_submission.py](../validate_submission.py) bằng `--version v4`; cập nhật [hướng dẫn submission](../submission/README.md). Chỉ thêm bốn đầu ra trong thư mục V4, không thêm runner/policy nguồn mới. Manifest ghi rõ variant, ba hash nguồn và hash notebook/embedded; policy xác định, không có trọng số/seed học hoặc yêu cầu tải mạng.

```powershell
& ./.venv/Scripts/python.exe build_submission.py --version v4
& ./.venv/Scripts/python.exe validate_submission.py --version v4
```

Kiểm tra offline đã qua: 84 so sánh action khớp chính xác (12 probe idle/sưởi/lạnh/trái chiều và 72 bước mô phỏng) trên building 1/Phoenix, 4/Fairbanks, 2/Singapore; shape/dtype/bounds đúng, observation hữu hạn, các cell compile, hash khớp, kết nối mạng bị chặn. Cả 19 test policy đều qua. Chỉ kiểm tra ngắn cho đóng gói, không chạy lại các bài đánh giá dài hoặc mở tập building 5/8.

| Layout | Thời gian action V4 | Bang-Bang cùng observation | Tỉ lệ V4/Bang-Bang |
| --- | ---: | ---: | ---: |
| Building 1 | 1,95 ms | 0,28 ms | 7,03 lần |
| Building 4 | 2,76 ms | 0,40 ms | 6,92 lần |
| Building 2 | 3,48 ms | 0,40 ms | 8,80 lần |

Đây là đo lời gọi local trên mẫu nhỏ, không chứng nhận giới hạn runtime chính thức. Gateway Kaggle không được cài local: adapter chỉ được kiểm contract bằng stand-in; chưa chạy transport/gateway chính thức hoặc xác nhận điểm Kaggle V4. Notebook SHA-256: `ccb86fd8d10dbb80ff46abc5f6f2fe3002da6028b2738dafec316dadbabf2cc0`.

**Đã xong phần chuẩn bị local V4. Việc tiếp theo của người nộp:** import đúng notebook V4 phía trên vào notebook riêng trên Kaggle, gắn competition input, chọn CPU/Internet Off rồi Save Version với Run All. Kiểm log gateway hoàn tất và phiên bản chạy thành công; sau đó Submit đúng version đó. Ghi lại submission/version, trạng thái và public score để so mốc V2 người dùng báo 0,05635, kiểm tra lại đúng phiên bản trước khi kết luận. Reward của scenario mẫu không phải điểm leaderboard. Nếu có lỗi, gửi log cuối để chẩn đoán; không sửa/thử tham số mới chỉ vì đang chờ chấm. Building 5/8 tiếp tục giữ riêng cho đánh giá cuối dự án; kết thúc chuẩn bị V4 chưa kết thúc toàn bộ lộ trình.

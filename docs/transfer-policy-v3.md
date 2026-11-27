# V3 — giảm gió khi sưởi

Ngày thử: 26/11/2026. Đây là thí nghiệm phát triển, chưa phải bản nộp mới.

## Thay đổi và lý do

[Phép đo V2](heating-trace.md) cho thấy gió thật vào coil rất lạnh trong Fairbanks. V2 tăng cả cửa gió lẫn van nước khi phòng lạnh hơn ngưỡng sưởi; tăng gió có thể tăng lượng nhiệt phải bù. V3 thử tách hai yêu cầu này bằng đúng một thay đổi:

- Đặt `heat = max(ngưỡng sưởi − nhiệt độ phòng, 0)` (K).
- Khi `heat > 0`, cửa gió yêu cầu `0.5 × min(heat / 2, 1)`; van reheat vẫn là `min(heat / 2, 1)` như V2.
- Ví dụ thiếu 2 K: V2 yêu cầu cửa gió 100%, V3 yêu cầu 50%, cả hai vẫn yêu cầu van reheat 100%.

Các phần trăm này là giá trị vật lý trước khi chuẩn hóa action. Simulator còn áp dụng mức gió tối thiểu; giảm lệnh cửa gió một nửa không bảo đảm lưu lượng thật giảm đúng một nửa. Với cùng observation, mọi action khác giữ như V2. Trong rollout, nhiệt độ thay đổi sẽ làm những lệnh đó thay đổi qua phản hồi.

Giảm gió quá nhiều cũng có thể làm giảm khả năng mang nhiệt vào phòng. Hệ số 0.5 là giá trị thử ban đầu, chưa được chứng minh tối ưu. Phép tính trên ảnh chụp trạng thái của chẩn đoán cũ chỉ tạo giả thuyết, không thay thế kết quả rollout.

## Mã và cách kiểm tra

- [transfer_policy_v3.py](../smart_buildings/baselines/transfer_policy_v3.py): kế thừa V2, chỉ ghi đè cửa gió của zone cần sưởi. Giữ nguyên nguồn V1/V2.
- [evaluate.py](../smart_buildings/evaluate.py): thêm khóa `transfer_v3`; policy mặc định vẫn là `transfer` (V2).
- [transfer_policy_test.py](../smart_buildings/baselines/transfer_policy_test.py): tổng 11 kiểm tra, thêm đối chiếu từng action với V2 ở trạng thái lạnh/nóng/hỗn hợp/trong dải, dùng mapping bị đảo thứ tự.
- [screen_policy.py](../screen_policy.py): chạy có giới hạn 2.016 bước và ngân sách 1.800 giây mỗi case; lưu tiến độ, runtime policy và hash nguồn; từ chối ghi đè. Mặc định chỉ chạy development; thêm `--stage validation` mới chạy được hai case building 7 đã chốt, chỉ nhận V2/V3. Chế độ so sánh không chạy mô phỏng.

Đã qua 11 unit test và smoke test 24 bước. Smoke không có người nên chỉ kiểm tra chạy được, không kết luận hiệu quả comfort.

```powershell
& ./.venv/Scripts/python.exe -m unittest smart_buildings.baselines.transfer_policy_test
& ./.venv/Scripts/python.exe screen_policy.py --scenario building_train_1/fairbanks_1
& ./.venv/Scripts/python.exe screen_policy.py --scenario building_train_1/phoenix_5
& ./.venv/Scripts/python.exe screen_policy.py --compare-only
```

Hai lệnh rollout có thể chạy song song trong hai terminal. Kết quả mặc định ở [results/v3_heating_airflow_05](../results/v3_heating_airflow_05); muốn thử lại dùng `--output-dir` mới. Đối chứng lấy đúng 2.016 dòng đầu của V2 trong [full_v1_v2](../results/full_v1_v2), kiểm tra trùng timestamp/occupancy và tách ba thành phần loss. Loss càng thấp càng tốt; đây không phải điểm Kaggle.

## Kết quả và bước sau

Đã hoàn tất hai bài, mỗi bài 2.016 bước. Timestamp và occupancy trùng tuyệt đối đối chứng V2; có lần lượt 624 và 779 bước có người. Tổng ba thành phần loss khớp tổng reward đổi dấu. Mã simulator/reward và nguồn V1/V2 khớp hash đợt đối chứng; trong những file nguồn cũ chỉ evaluator đăng ký policy và unit test thay đổi.

| Scenario của building 1 | Mean loss V2 | Mean loss V3 | Giảm tổng loss | Giảm comfort loss | Giảm energy loss | Giảm carbon loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fairbanks 1 | 0,360063 | 0,198392 | 44,90% | 32,11% | 51,60% | 48,49% |
| Phoenix 5 | 0,063649 | 0,060723 | 4,60% | 7,59% | 1,26% | 4,61% |

Mean loss trung bình hai case giảm từ **0,211856 xuống 0,129557 (38,85%)**. Không lấy trung bình hai phần trăm riêng. Các phần trăm energy/carbon là giảm thành phần loss chuẩn hóa, không mặc định bằng phần trăm điện tiêu thụ hoặc kg CO₂.

Mỗi rollout mất khoảng **210 giây**, policy tự tính action trung bình **1,39 ms ở Fairbanks, 1,30 ms ở Phoenix** (đo riêng, không tính mô phỏng/validation action). Đây chưa phải phép kiểm runtime theo giới hạn thi hoặc tỷ lệ với Bang-Bang. Hash nguồn được kiểm lại khi kết thúc. Số liệu chi tiết: [comparison.csv](../results/v3_heating_airflow_05/comparison.csv), [changes.json](../results/v3_heating_airflow_05/changes.json); manifest/summary/progress nằm trong từng thư mục scenario/policy. Dữ liệu local bị Git ignore.

**Kết luận:** giữ V3 làm ứng viên validation, vì cả tổng loss lẫn comfort đều giảm trên hai case sàng lọc. Chưa kết luận tốt trên cả sáu tòa nhà, toàn bộ 30 ngày hoặc Kaggle; chưa đổi notebook nộp V2.

## Validation trên building 7

Đợt tiếp theo dùng V3 giữ nguyên hệ số 0,5, đo V2/V3 trên building 7/Fairbanks 7 và Phoenix 3, mỗi case 2.016 bước theo [kế hoạch chia tập](../experiments/evaluation_split.json). Bốn lượt chạy, tối đa hai lượt đồng thời. Chỉ bổ sung chế độ validation vào runner cũ, không thêm file nguồn hay sửa policy. So sánh đòi hỏi đủ bốn lượt, cùng hash nguồn/cấu hình giữa hai policy, timestamp và occupancy khớp.

```powershell
# Chạy lần lượt hai policy cho mỗi scenario; có thể dùng hai terminal.
& ./.venv/Scripts/python.exe screen_policy.py --stage validation --scenario building_train_7/fairbanks_7 --policy transfer
& ./.venv/Scripts/python.exe screen_policy.py --stage validation --scenario building_train_7/fairbanks_7 --policy transfer_v3
& ./.venv/Scripts/python.exe screen_policy.py --stage validation --scenario building_train_7/phoenix_3 --policy transfer
& ./.venv/Scripts/python.exe screen_policy.py --stage validation --scenario building_train_7/phoenix_3 --policy transfer_v3
& ./.venv/Scripts/python.exe screen_policy.py --stage validation --compare-only
```

**Đã hoàn tất đủ bốn lượt**, mỗi lượt 2.016 bước. Hai policy có timestamp/occupancy trùng tuyệt đối, mỗi case có 777 bước có người; hash nguồn/cấu hình giữa các cặp khớp. Ba thành phần loss khớp reward đổi dấu. Không sửa policy/hệ số trong đợt này.

| Scenario của building 7 | Mean loss V2 | Mean loss V3 | Giảm tổng loss | Giảm comfort loss | Giảm energy loss | Giảm carbon loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fairbanks 7 | 0,060655 | 0,046821 | 22,81% | 10,54% | 33,02% | 32,65% |
| Phoenix 3 | 0,021363 | 0,021214 | 0,70% | **−0,35%** | 1,44% | 5,44% |

Số âm ở cột giảm nghĩa là **xấu đi**: comfort loss Phoenix tăng từ 25,773340 lên 25,864498. Tổng loss vẫn giảm nhẹ nhờ energy/carbon, nhưng không thể nói mọi thành phần đều tốt hơn. Mean loss trung bình hai case từ **0,041009 xuống 0,034018, giảm 17,05%**. Đây là so sánh trên hai đoạn 7 ngày với seed cố định, chưa phải bằng chứng thống kê qua nhiều seed hay điểm Kaggle.

Fairbanks mất khoảng 289 giây/lượt; Phoenix 458–463 giây/lượt. Thời gian tính action trung bình V2/V3 lần lượt 2,11/2,58 ms ở Fairbanks và 3,46/4,10 ms ở Phoenix. Số đo phụ thuộc tải máy, không dùng để khẳng định tỷ lệ runtime chính thức với Bang-Bang.

Kết quả: [comparison.csv](../results/v3_validation_building7/comparison.csv), [changes.json](../results/v3_validation_building7/changes.json); các manifest/summary/progress nằm trong [v3_validation_building7](../results/v3_validation_building7). Cả bốn tiến trình đã hoàn tất.

**Quyết định:** tiếp tục giữ V3 làm ứng viên, vì lợi ích tổng loss chuyển được sang building 7, mạnh hơn ở Fairbanks. **Bước sau là xác nhận V2/V3 trên building 4/Fairbanks và Phoenix**, giữ hệ số 0,5 và xem lại comfort. Chưa chạy building 4, chưa đổi notebook V2, không tìm tham số trên validation và không mở lại quét toàn bộ 30 scenario. Nếu các lần kiểm tra này dẫn tới thiết kế lại policy thì chúng đã tham gia lựa chọn phương pháp, không còn là đánh giá cuối độc lập.

## Xác nhận trên building 4 — mốc cuối của validation V3

Giữ nguyên nguồn V2/V3 so với building 7, hệ số 0,5; xác nhận thêm hai case **building 4/Fairbanks 4 và Phoenix 8**, mỗi case 2.016 bước với cả hai policy. Ghi rõ hai scenario vào kế hoạch trước khi xem kết quả; giữ nguyên nhóm chia tập. Dùng thêm `--stage confirmation` trong runner cũ, chỉ cho phép hai case này và V2/V3. Không thêm file nguồn, không tinh chỉnh theo validation.

```powershell
& ./.venv/Scripts/python.exe screen_policy.py --stage confirmation --scenario building_train_4/fairbanks_4 --policy transfer
& ./.venv/Scripts/python.exe screen_policy.py --stage confirmation --scenario building_train_4/fairbanks_4 --policy transfer_v3
& ./.venv/Scripts/python.exe screen_policy.py --stage confirmation --scenario building_train_4/phoenix_8 --policy transfer
& ./.venv/Scripts/python.exe screen_policy.py --stage confirmation --scenario building_train_4/phoenix_8 --policy transfer_v3
& ./.venv/Scripts/python.exe screen_policy.py --stage confirmation --compare-only
```

Lần chạy đầu bị gián đoạn, không còn process hoạt động: Fairbanks V2 tới 1.584 bước, V3 tới 1.440 bước; chưa có summary hoàn tất và chưa chạy Phoenix. Giữ dữ liệu dở tại [v3_confirmation_building4](../results/v3_confirmation_building4). Runner chưa có checkpoint trạng thái simulator nên không thể tiếp tục từ bước giữa; ngày 27/11 chạy lại riêng bốn lượt building 4 vào [v3_confirmation_building4_retry](../results/v3_confirmation_building4_retry), dùng các lệnh trên kèm `--output-dir results/v3_confirmation_building4_retry`. Không chạy lại building 1/7 và không sửa policy.

**Đã hoàn tất ngày 27/11:** đủ bốn lượt, mỗi lượt 2.016 bước. Fairbanks có 779 bước có người, Phoenix có 624; timestamp/occupancy khớp tuyệt đối giữa V2/V3, hash nguồn/cấu hình trong từng cặp khớp, ba thành phần loss khớp reward đổi dấu. Nguồn V2/V3 vẫn khớp bản đã dùng trên building 7. Mỗi lượt Fairbanks mất 627–632 giây, Phoenix 568–571 giây.

| Scenario của building 4 | Mean loss V2 | Mean loss V3 | Giảm tổng loss | Giảm comfort loss | Giảm energy loss | Giảm carbon loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fairbanks 4 | 0,028422 | 0,019554 | 31,20% | 20,11% | 38,15% | 44,22% |
| Phoenix 8 | 0,016603 | 0,011379 | 31,46% | 26,53% | 33,38% | 46,46% |

Mean loss trung bình hai case building 4 giảm **31,30%**. Gộp riêng bốn case validation của building 4/7, mỗi case trọng số bằng nhau, mean loss từ **0,031761 xuống 0,024742, giảm 22,10%**; không trộn building 1 đã dùng phát triển. Tổng loss giảm ở cả bốn case, comfort giảm ở ba case và tăng nhẹ 0,35% tại building 7/Phoenix. Kết quả là so sánh trên các đoạn 7 ngày với seed cố định, chưa phải điểm toàn bộ train hoặc bảo đảm điểm Kaggle.

Bảng chi tiết: [comparison.csv](../results/v3_confirmation_building4_retry/comparison.csv), [changes.json](../results/v3_confirmation_building4_retry/changes.json). Giữ lần chạy cũ dở dang làm dấu vết; chỉ dùng đợt retry hoàn tất để kết luận.

**Đã xong bước cuối của validation ngắn V3 đã chọn.** Giữ V3 hệ số 0,5 để chuyển sang **đóng gói và kiểm tra notebook V3**; chưa thay notebook V2 hoặc gửi submission mới trong bước này. Không còn rollout của đợt này chạy ngầm. Các kiểm tra cuối dài hơn trên tập giữ riêng và runtime/offline thuộc phần sau, chưa hoàn tất toàn bộ dự án.

## Đóng gói V3 và kiểm tra offline local — 27/11

Đã tạo [notebook V3](../submission/v3/transfer_v3.ipynb) riêng. Notebook nhúng nguyên luật V2 và class V3, adapter chọn đúng `TransferPolicyV3`; không import mã dự án local, không có cell cài thư viện/tải mạng. Giữ nguyên hệ số 0,5 và nguồn đã validation. [Manifest V3](../submission/v3/manifest.json) ghi hash của **cả hai file nguồn**, policy nhúng, notebook, NumPy và trạng thái chưa xác minh Kaggle; không có trọng số học hoặc seed policy vì bộ điều khiển xác định.

Dùng lại hai công cụ [build_submission.py](../build_submission.py) và [validate_submission.py](../validate_submission.py), thêm tham số chọn phiên bản; mặc định cũ vẫn là V2. Chỉ thêm bốn đầu ra trong [submission/v3](../submission/v3): notebook, [policy độc lập](../submission/v3/policy_v3.py), manifest và [báo cáo local](../submission/v3/local_validation.json). Cập nhật [hướng dẫn submission](../submission/README.md); không thêm runner mới.

```powershell
& ./.venv/Scripts/python.exe build_submission.py --version v3
& ./.venv/Scripts/python.exe validate_submission.py --version v3
```

**Đã qua:** compile mọi code cell; kiểm hash nguồn/embedded/notebook; 84 lần so action khớp tuyệt đối với V3 nguồn trên building 1/Phoenix, 4/Fairbanks và 2/Singapore (4 trạng thái tổng hợp + 24 bước simulator mỗi case). Action đúng shape, dtype và bounds; chặn kết nối mạng ngoài trong kiểm tra. Tổng 72 bước simulator chỉ kiểm tra đóng gói, không thay cho kết quả 7 ngày. Thời gian tính riêng action nhúng trung bình khoảng 0,46–1,03 ms theo ba layout, không bao gồm RPC và không chứng nhận giới hạn runtime cuộc thi.

Bốn file V2 dự phòng (notebook, policy, manifest, báo cáo local) giữ nguyên hash. Đã thử builder V2 ở thư mục kết quả riêng: policy nhúng, bootstrap và lệnh launch vẫn giống bản V2 cũ. README được cập nhật chung, không tái sinh các đầu ra V2.

**Bước local này đã xong. Còn chạy trên Kaggle rồi nộp thử V3 để khép vòng thử nghiệm V3 đầu tiên.** Gateway chính thức không cài local: adapter mới được kiểm bằng lớp thay thế cho contract constructor/get_action, chưa kiểm transport/scoring/gateway thực. Trên Kaggle: import notebook V3, gắn competition input, chọn CPU, tắt Internet, Save Version / Run All; kiểm log hoàn tất trước khi submit. Trong bước này chưa chạy Kaggle, chưa gửi submission và chưa đổi cờ xác minh trong manifest. Xem hướng dẫn chi tiết trong README submission.

## Cập nhật Kaggle do người dùng báo ngày 27/11/2026

V3 đã được người dùng báo submit thành công, public score **0,04664**, mất khoảng **6 giờ từ nộp tới hoàn tất**. Mốc V2 người dùng báo là 0,05635. Chưa đối chiếu trực tiếp submission ID/version hoặc log runtime, nên không quy toàn bộ 6 giờ cho thời gian chạy policy và không sửa manifest local cũ thành bằng chứng xác minh gateway. Cập nhật này thay trạng thái chờ nộp phía trên.

## Dọn mã sau thí nghiệm

Chưa xóa hay di chuyển file. Khi chốt phương pháp, có thể gom runner/phân tích vào một thư mục công cụ, giữ policy được chọn, kiểm tra cần thiết, cấu hình và báo cáo để tái lập. Các phiên bản bị loại có thể lưu theo mốc Git rồi bỏ khỏi mã hoạt động. Cần cập nhật import/lệnh/tài liệu và kiểm tra lại trước khi xóa; không xóa dữ liệu hoặc phần gốc chưa rõ nguồn gốc.

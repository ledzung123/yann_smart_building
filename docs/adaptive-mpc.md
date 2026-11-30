# Hướng mới: mô hình nhiệt thích nghi và điều khiển dự đoán

Tài liệu riêng của nhóm, bắt đầu 28/11/2026. V5 vẫn là đối chứng/dự phòng. Ngày 29/11, người dùng báo điểm Kaggle MPC **0,01803**; chưa xác minh độc lập log Kaggle. Bản này giữ nguyên làm đối chứng. Nhánh tái lập v1r từ bài báo được ghi riêng ở [paper-v1r-reproduction.md](paper-v1r-reproduction.md); không nhầm nó với bản MPC đơn giản trong tài liệu này.

**Dọn dự án 29/11/2026:** các file của nhánh biên thích nghi bị loại và công cụ/gói nộp cũ đã chuyển vào [bản nén dự phòng](../results/cleanup_2026-11-29/retired_versions.zip). Các lệnh/đường dẫn đến file đã bỏ ở phần lịch sử bên dưới cần khôi phục từ bản nén nếu muốn tái lập. Runner hiện tại chỉ giữ MPC tham chiếu; các lớp V2–V5 cần cho fallback, kết quả đã chạy và [notebook MPC](../submission/mpc/transfer_mpc.ipynb) giữ nguyên.

## Mục tiêu và cơ sở

V1–V5 chủ yếu phản ứng theo độ lệch nhiệt độ và các ngưỡng. Hướng mới dự đoán tác dụng của hành động lên từng phòng, rồi chọn lượng gió/sưởi để cân bằng comfort, năng lượng và carbon. Phòng phản ứng nhanh/chậm cần điều khiển khác nhau.

Tham khảo [Online Identification Can Replace a Floor-Plan Prior on Unseen Buildings](https://arxiv.org/abs/2611.33656) và [nghiên cứu MPC so với PPO](https://arxiv.org/abs/2611.33946). Đây là triển khai dựa trên ý tưởng, chưa phải tái lập mã nguồn của tác giả. **RLS không phải RL**: RLS học hệ số mô hình từ sai số nhiệt độ; MPC tính hành động dựa trên mô hình. PPO mới là phương pháp RL trong bài so sánh. Không suy từ kết quả tác giả sang điểm bài nhóm.

Lộ trình: (1) kiểm tra dữ liệu/mô hình → (2) mô hình dùng được qua observation và bộ điều khiển dự đoán nhẹ → (3) đối chứng khép kín trên development → (4) thử một cải tiến riêng về biên comfort theo độ tin cậy → (5) validation, runtime và đóng gói. Biên thích nghi là giả thuyết để đo, không tuyên bố ý tưởng mới trong nghiên cứu.

## Bước 1 — kiểm chứng offline, hoàn tất

### Dữ liệu và thời gian

Tái dùng hai trace V4 của **building_train_1**: Fairbanks 1/Phoenix 5, mỗi case 720 bước × 39 zone. Không chạy thêm simulator; không mở validation hoặc final holdout. Mỗi bước là 5 phút, nên một trace dài 60 giờ, chưa đại diện đủ mùa/thời tiết.

- `zone_temp_k` là nhiệt độ trước solver; `reward_zone_temp_k` là nhiệt độ sau solver. Nhiệt độ sau bước k khớp cảm biến trước bước k+1 trong sai số lượng tử float32, tolerance 0,00002 K.
- Nhiệt độ trong timeseries của tracker là cảm biến trước solver, dù timestamp đã tăng. Policy vì vậy phải xử lý cảm biến chậm một bước so với trạng thái vật lý hiện tại; không được ghép nhãn chỉ dựa vào timestamp.
- Dùng đúng `zone_id`/VAV; thứ tự cột timeseries theo thứ tự VAV trong tracker, không phải thứ tự số phòng.
- Không dùng `ahu_supply_temps` trong AHU log làm nhiệt độ cấp thật: tracker tính lại bằng nhiệt độ hồi trung bình toàn tòa nhà. Trace tại coil mới ghi nhiệt độ cấp thật từng AHU.
- Input ngoài trời lấy mẫu log trước đó; bỏ dòng đầu khỏi fit vì thiếu mẫu trước. Không dùng occupancy sau bước làm đầu vào mô hình.

### Mô hình thử

Mỗi zone có mô hình tuyến tính dự đoán **độ thay đổi nhiệt độ 5 phút** từ: chênh nhiệt ngoài trời–phòng, trạng thái nhiệt chậm (EMA 36 bước), chênh nhiệt trung bình tòa nhà–phòng, nhiệt HVAC cấp vào phòng (kW), thay đổi nhiệt độ trước đó và hệ số nền.

Nhiệt HVAC ở đây tính tại nhiệt độ đầu bước: `Q = rho_air * cp_air * airflow * (T_supply - T_zone) + Q_reheat`. Solver thật xử lý trao đổi nhiệt theo cách implicit; mô hình tuyến tính hiện tại chỉ là xấp xỉ để kiểm tra tính khả thi, chưa phải công thức MPC cuối.

Fit 431 mẫu đầu có đủ đầu vào (trong 432 bước đầu), kiểm tra **288 bước cuối theo thứ tự thời gian**, không xáo trộn. So sánh mô hình giữ nguyên hệ số và RLS cập nhật sau mỗi nhãn; mỗi dự đoán được tính trước khi nhận nhãn tương ứng. Ridge = 1, forgetting = 0,995, không tìm kiếm tham số. Thử bỏ riêng Q để biết mô hình có cần tín hiệu hành động hay chỉ học xu hướng.

### Kết quả: MAE nhiệt độ sau 5 phút (K, bằng độ chênh °C)

| Cách dự đoán | Fairbanks 1 | Phoenix 5 |
| --- | ---: | ---: |
| Giữ nguyên nhiệt độ đầu bước | 1,1734 | 0,7959 |
| Kéo dài xu hướng bước trước | 1,4576 | 0,9636 |
| Mô hình nhiệt giữ nguyên hệ số | 0,2396 | 0,1542 |
| Mô hình nhiệt + RLS trực tuyến | **0,1471** | **0,1180** |
| Cùng RLS nhưng bỏ Q | 0,6783 | 0,4126 |

Mô hình RLS có Q tốt hơn xu hướng ở cả 39/39 zone mỗi case; hệ số Q sau fit ban đầu dương ở cả 39/39 zone. P95 sai số tuyệt đối của RLS lần lượt 0,5186/0,3517 K: vẫn có những bước dự đoán sai đáng kể. Các kiểm tra này ủng hộ việc tiếp tục hướng mô hình, chưa chứng minh quan hệ nhân quả khi đổi policy.

### Giới hạn bắt buộc nhớ

**Đây là chẩn đoán với trạng thái/nhiệt thực của simulator, chưa phải kết quả của policy triển khai được.** Mô hình đang biết nhiệt độ đầu bước thật và Q thực sau khi plant nhận hành động. Lúc chọn hành động, policy chỉ có cảm biến trễ và chưa biết Q thực của hành động định chọn. RLS trong phép đo cũng nhận nhãn theo timeline chẩn đoán, chưa mô phỏng việc nhãn đến muộn qua observation. Không được mang trực tiếp MAE này đi báo cáo như độ chính xác của controller Kaggle.

Metadata hiện có cung cấp floor plan, zone map, mapping AHU, lịch và thang chuẩn hóa; không xuất đầy đủ mọi hệ số lưu lượng/coil. Bước sau phải ước lượng tác dụng thiết bị từ tín hiệu công khai, khởi tạo từ thông tin được cấp và kiểm tra lại sai số. Không đọc config của scenario hay trạng thái riêng của simulator trong policy.

Hai trace cùng một tòa nhà và policy V4 đang dao động; mô hình có thể học tương quan của V4 thay vì đáp ứng đúng với hành động mới. Cần kiểm tra dấu/độ lớn hệ số, giới hạn công suất, bù độ trễ, lỗi dưới hành động khác và rollout khép kín. Đây không phải giảm loss hay dự đoán điểm Kaggle; chưa đánh giá nhiều bước liên tiếp.

### File và cách tái lập

Chỉ thêm 3 file nguồn/tài liệu, không sửa V1–V5 hoặc simulator:

| File mới | Vai trò |
| --- | --- |
| [check_thermal_model.py](../experiments/check_thermal_model.py) | Đọc trace dev, kiểm tra alignment/hash, fit và đánh giá mô hình từng zone |
| [check_thermal_model_test.py](../experiments/check_thermal_model_test.py) | 3 kiểm tra: khôi phục đáp ứng nhiệt tổng hợp; nhãn tương lai không ảnh hưởng dự đoán trước đó; bỏ dòng weather chưa có mẫu trước |
| [adaptive-mpc.md](./adaptive-mpc.md) | Tài liệu chính của hướng mới |

Kết quả chính: [summary.json](../results/adaptive_mpc/step1_checked/summary.json), [per_zone.csv](../results/adaptive_mpc/step1_checked/per_zone.csv). Summary có hash đầu vào, kiểm tra mã physics/policy đối chứng và cấu hình phép đo. Lần kiểm tra cuối gồm ablation bỏ Q mất khoảng 6 giây tính toán. Thư mục `results/adaptive_mpc/step1` giữ kết quả sơ bộ trước khi bổ sung ablation/hash; dùng `step1_checked` để đọc kết luận.

```powershell
.venv/Scripts/python.exe experiments/check_thermal_model.py --output-dir results/adaptive_mpc/<thu_muc_moi>
.venv/Scripts/python.exe -m unittest experiments.check_thermal_model_test -v
```

Không ghi đè output có sẵn. Ba kiểm tra đã qua. V5 và split cũ giữ nguyên.

Kết luận bước 1: tiếp tục kiểm tra bộ ước lượng qua interface công khai trước khi nối bộ chọn hành động.

## Bước 2a — bộ ước lượng qua observation, hoàn tất 28/11

### Đã làm gì và vì sao

Thêm [adaptive_thermal_model.py](../smart_buildings/baselines/adaptive_thermal_model.py), một bộ ước lượng **chưa tự chọn hành động**. Nó chỉ nhận metadata công khai, observation và hành động đã gửi; không import simulator, không đọc config, trace, ID scenario, trọng số đã fit hay reward. Các hệ số khởi tạo giống nhau cho mọi zone; RLS học từ đầu trong mỗi episode, không dùng fit offline ở bước 1.

Interface gồm ba thao tác: `observe(obs)` cập nhật từ cảm biến và ước lượng nhiệt độ hiện tại; `preview(action)` dự đoán kết quả một hành động ứng viên mà không thay đổi trạng thái học; `commit(action)` ghi nhớ đúng hành động cuối cùng đã gửi. Sau này MPC có thể thử nhiều ứng viên, nhưng chỉ commit một lần mỗi bước. Một instance ứng với một episode, cần tạo mới khi reset.

Timeline quan trọng: tại quyết định k, cảm biến mới nhất là nhiệt độ vật lý T[k−1]. Nhãn cho chuyển tiếp dùng hành động u[k−2] lúc này mới đến và được dùng cập nhật RLS. Sau đó dùng u[k−1] đã lưu để ước lượng T[k]; dùng hành động ứng viên u[k] để dự đoán T[k+1]. Lúc reset, cảm biến được coi là trạng thái khởi tạo. Trace chỉ dùng ở runner để chấm dự đoán, không truyền vào bộ ước lượng.

Mô hình dùng 7 đặc trưng: hệ số nền, chênh nhiệt ngoài trời, trạng thái nhiệt chậm, chênh nhiệt trung bình tòa nhà, nhiệt phía gió, proxy reheat và biến thiên nhiệt đã quan sát. RLS forgetting 0,995; nhiệt độ thay đổi dự đoán và sai số update giới hạn ±8 K để tránh bước học bùng nổ. Giới hạn này không phải chứng nhận an toàn cho controller.

### Mapping thiết bị và các vấn đề đã xử lý

- Trường AHU thực tế có dạng `ahs_ahu_1_outside_air_temperature_sensor`: device là `ahs`, measurement là `ahu_1_outside_air_temperature_sensor`. Generic normalizer `outside_air_temperature_sensor` **không áp dụng** cho measurement lồng này trong environment hiện tại; giá trị được cấp ở đơn vị gốc. VAV vẫn dùng generic normalizer theo measurement của nó. Bộ đọc đã xử lý đúng hai trường hợp từ danh sách field/metadata; có test hồi quy riêng.
- `supply_air_temperature_sensor` trong [air_handler.py](../smart_buildings/smart_control/simulator/air_handler.py) trả về setpoint, không phải nhiệt độ thực sau hòa trộn. Bộ ước lượng tính nhiệt độ hồi có trọng số lưu lượng **riêng từng AHU**, hòa với gió ngoài rồi áp dụng giới hạn làm lạnh.
- Lưu lượng VAV ước lượng từ lưu lượng thiết kế quan sát được, damper và căn bậc hai áp suất. Áp suất bơm lấy từ **`pressure_indices[-1]`**, không phải `water_indices[1]` (metadata hiện tại chỉ có một water index cho nhiệt độ nước).
- Reheat chỉ là proxy: metadata chưa đủ hệ số van nước/header để tính Q chính xác cho mọi building. Proxy xét nước đang đo, van, áp suất bơm, lưu lượng gió và trần nhiệt độ xả. Không coi proxy này là số đo điện/gas hay công suất chắc chắn đạt được.
- Các prior vật lý dùng chung: damper tối thiểu 0,1; áp suất quạt tối thiểu 200 Pa, design 2.000 Pa; recirculation tối đa 0,7; trần xả 308,15 K; hằng số không khí 1,2 kg/m³ và 1,006 kJ/kg/K. Đây là giả định từ plant hiện tại, không phải tham số fit theo ID. Prototype chưa xử lý giới hạn tổng lưu lượng AHU chưa được metadata xuất đầy đủ; cần kiểm tra khi đưa sang building khác.

### Cách đánh giá và kết quả

Chạy lại **đúng V4 cũ**, mỗi case 720 bước, chỉ để lưu mảng observation/action công khai mà trace cũ chưa có. Mỗi bước kiểm tra timestamp, occupancy, reward và nhiệt độ tracker khớp cache cũ (reward/nhiệt độ tolerance 1e−10). Sau đó replay interface bằng NumPy, không chạy thêm simulator khi sửa bộ ước lượng.

Chấm ở bước **433–720**; 432 bước đầu là thời gian học online, không phải tập fit được đưa sẵn vào policy. So sánh cùng thời điểm, lấy trung bình các mẫu zone. Đây là MAE nhiệt độ, không phải reward/loss competition.

| Đại lượng dự đoán / cách tính | Fairbanks 1 (K) | Phoenix 5 (K) |
| --- | ---: | ---: |
| Trạng thái hiện tại: tin cảm biến trễ | 1,1722 | 0,7957 |
| Trạng thái hiện tại: kéo dài xu hướng | 1,4563 | 0,9674 |
| **Trạng thái hiện tại: bộ ước lượng** | **0,1169** | **0,1008** |
| Sau hành động tiếp theo: giữ cảm biến trễ | 1,7038 | 1,2597 |
| Sau hành động tiếp theo: kéo dài xu hướng | 3,5755 | 2,4207 |
| **Sau hành động tiếp theo: mô hình** | **0,1910** | **0,3346** |
| Nhiệt độ cấp AHU ước lượng so coil thật | 0,0626 | 0,0186 |

P95 sai số dự đoán sau hành động là **0,6497/1,2145 K**. Lưu lượng trên hai trace khớp gần mức sai số số học (MAE khoảng 1,1e−9/2,8e−9 m³/s), nhưng đây chưa phải chứng minh cho building có AHU bị cap. Proxy reheat MAE khoảng 0,0258/0,0007 kW; Phoenix ít sưởi nên số nhỏ không chứng minh học được phản ứng sưởi.

**Quyết định:** đủ cơ sở tiếp tục thử controller có giới hạn và fallback, chưa đủ để điều khiển trực tiếp bằng mọi hệ số RLS. Cuối replay, Phoenix có **2/39 zone có hệ số reheat âm**; Fairbanks không có. Đây là vấn đề nhận dạng khi kích thích sưởi ít/tương quan đầu vào, phải chặn hệ số trái vật lý và dùng prior/fallback trước khi tối ưu hành động. Không điều chỉnh ngưỡng hay tìm tham số dựa trên kết quả lần này.

Sai số hiện tại đã được đo qua interface công khai và timeline có trễ. Tuy nhiên, tất cả vẫn trên quỹ đạo của V4, cùng một building; chưa kiểm chứng đáp ứng với hành động khác, cold-start comfort, loss, hoặc khả năng khái quát. Không so trực tiếp với MAE bước 1 như cùng một benchmark: đầu vào, cách fit và mốc dự đoán khác nhau. Chưa có điểm Kaggle mới.

### Tái lập, kiểm tra và file mới

Thêm đúng 3 file trong bước này; không sửa các policy V1–V5, evaluator hoặc physics:

| File | Vai trò |
| --- | --- |
| [adaptive_thermal_model.py](../smart_buildings/baselines/adaptive_thermal_model.py) | Bộ ước lượng chỉ dùng interface công khai |
| [adaptive_thermal_model_test.py](../smart_buildings/baselines/adaptive_thermal_model_test.py) | 6 test: timeline trễ, preview không đổi state, chuẩn hóa/lưu lượng, prefix AHU, độc lập instance và quan hệ nhân quả theo thời gian |
| [check_observable_model.py](../experiments/check_observable_model.py) | Thu interface V4 có đối chứng, replay và chấm riêng với trace |

Tổng hướng mới hiện có **6 file nguồn/tài liệu** tính cả bước 1. **9 test** đã qua (6 mới + 3 bước 1), editor không báo lỗi. Hash nguồn trong cả hai kết quả cuối khớp file hiện tại. Runtime bộ ước lượng trung bình khoảng **4,4–4,6 ms/bước** trên máy local; chưa gồm MPC, chưa so Bang-Bang cùng điều kiện, không chứng nhận runtime Kaggle.

Kết quả chính thức của bước này là [Fairbanks summary](../results/adaptive_mpc/step2_units_checked/fairbanks_1/summary.json) và [Phoenix summary](../results/adaptive_mpc/step2_units_checked/phoenix_5/summary.json). Mỗi thư mục có `per_zone.csv`, `predictions.npz`, `public_interface.npz`, `metadata.json`, hash và trạng thái hoàn tất. File interface chứa dữ liệu công khai; predictions có ground truth chỉ để chấm, không đưa vào submission.

Lưu vết thử lỗi: hai lượt thu V4 đã qua đủ 720 bước, sau đó bộ đọc estimator lỗi prefix AHU; arrays đã lưu được giữ lại. Lần replay kế tiếp bắt thêm lỗi giả định water index. Sau khi sửa mapping, phép chấm phát hiện lỗi chuẩn hóa AHU (sai số supply Fairbanks hơn 21 K); sửa đúng khóa measurement rồi replay vài giây ra kết quả trên. Giữ các thư mục `step2`, `step2_checked`, `step2_final` làm lịch sử, **không dùng chúng để kết luận**. Không chạy lại simulator sau khi đã thu đủ interface. Vì lượt thu đầu lỗi trước khi lưu summary nên giá trị maximum reference difference không được khôi phục (`null`); kiểm tra từng bước đã chạy, và sensor alignment được kiểm tra lại trên arrays đã lưu. Các summary cuối có hash để các replay sau kiểm tra toàn vẹn.

Tái lập từ cache cuối, không cần simulator (dùng thư mục output mới):

```powershell
.venv/Scripts/python.exe experiments/check_observable_model.py --case fairbanks_1 --replay-from results/adaptive_mpc/step2_units_checked/fairbanks_1 --output-dir results/adaptive_mpc/<thu_muc_moi>/fairbanks_1
.venv/Scripts/python.exe experiments/check_observable_model.py --case phoenix_5 --replay-from results/adaptive_mpc/step2_units_checked/phoenix_5 --output-dir results/adaptive_mpc/<thu_muc_moi>/phoenix_5
.venv/Scripts/python.exe -m unittest smart_buildings.baselines.adaptive_thermal_model_test experiments.check_thermal_model_test -v
```

Kết luận bước 2a: tiếp tục thử controller có ràng buộc và fallback; chưa đưa hệ số RLS thô vào tối ưu hành động.

## Bước 2b — controller dự đoán một bước

### Cơ chế của bản thử

Thêm [adaptive_mpc_policy.py](../smart_buildings/baselines/adaptive_mpc_policy.py), gồm mô hình có giới hạn và policy mới. Không sửa bộ ước lượng gốc của bước 2a hoặc V1–V5. Đây là controller dự đoán xấp xỉ, không tuyên bố tái lập nguyên bản phương pháp trong paper.

- Giới hạn hệ số nhiệt phía gió ở `[0,002; 1,5]`, hệ số reheat ở `[0; 1,5]` K/kW proxy. Chặn dấu trái vật lý khi dự đoán; đây là chiếu hệ số heuristic, chưa phải nhận dạng có ràng buộc tối ưu đầy đủ.
- Học từ nhãn trễ như bước 2a; theo dõi EMA sai số dự đoán và phương sai đầu vào gió/reheat. AHU chỉ được tối ưu sau ít nhất 48 lần update, khi mọi zone trong nhóm có EMA sai số dưới 0,75 K và phương sai đầu vào gió trên 0,0025. Nếu trạng thái hiện tại cần sưởi, yêu cầu thêm biến thiên reheat. Ngưỡng là giá trị ban đầu, không tìm kiếm trên validation.
- Khi không đủ điều kiện, giữ hành động của V5 cố định `(0,4; 2,75 K; 289 K)`. Khi chưa AHU nào tối ưu, toàn bộ action giữ nguyên V5. Nếu đã tối ưu một nhóm, bơm nước chung có thể thay đổi theo nhu cầu của toàn bộ van.
- Mỗi AHU có lựa chọn tắt hoặc chạy với SAT `{285, 290, 305 K}` × áp suất `{600, 1500 Pa}`. Mỗi zone thử damper `{0,1; 0,25; 0,5; 0,75; 1}` × reheat `{0; 0,1; 0,3; 1}`. Tính các lựa chọn zone cùng lúc bằng NumPy, không gọi simulator để thử hành động.
- Hai vòng lựa chọn xấp xỉ cập nhật nhiệt độ gió hồi chung AHU theo lưu lượng vừa chọn. Không bảo đảm nghiệm tối ưu toàn cục vì các zone vẫn chia sẻ gió hồi và plant nước.
- Hàm mục tiêu là tổng bình phương độ lệch khỏi band thu hẹp cố định 0,15 K cộng `0,002 × proxy công suất`. Proxy gồm quạt, làm lạnh với COP 3,5 và reheat/0,85. **Đây không phải reward chính thức**, chưa mô hình hóa trực tiếp giá điện/carbon hay occupancy từng zone. Việc chấm sau rollout vẫn dùng reward chuẩn.
- Dự đoán dùng nhiệt độ nước đang đo; controller không giả định đổi setpoint làm nước nóng tức thì. Khi có nhóm tối ưu yêu cầu sưởi, bơm đặt 20 bar và target nước ít nhất 330 K; đây là điều khiển chung đơn giản, chưa tối ưu động lực học bồn nước.

### Giới hạn của bản thử

Giữ recirculation ở 0,7; chưa thêm economizer, tối ưu lịch trước giờ làm, biên comfort theo bất định hay RL. Các cấu hình dùng prior/floor của plant hiện tại như bước 2a và chưa xử lý đầy đủ AHU flow cap không được xuất qua metadata. Điều kiện tin cậy reheat kiểm tra khi trạng thái đang cần sưởi, chưa đủ để chứng minh nhận dạng mọi hành động reheat ứng viên; một-step optimizer vẫn có thể chọn hành động ngoài miền đã quan sát. Đây là điểm cần xem khi đánh giá rollback/fallback và trước khi mở rộng sang building khác.

### File và kiểm tra

| File mới | Vai trò |
| --- | --- |
| [adaptive_mpc_policy.py](../smart_buildings/baselines/adaptive_mpc_policy.py) | Mô hình giới hạn, điều kiện fallback và bộ chọn hành động dự đoán |
| [adaptive_mpc_policy_test.py](../smart_buildings/baselines/adaptive_mpc_policy_test.py) | 5 test: fallback khớp V5, dấu tác động nhiệt, thiếu dữ liệu/tin cậy, tối ưu làm lạnh zone nóng và dấu comfort trong tổng hợp loss |
| [screen_adaptive_mpc.py](../experiments/screen_adaptive_mpc.py) | Rollout development có giới hạn, dùng cache V5 và lưu protocol/hash trước chạy |

Tổng hướng mới có **9 file nguồn/tài liệu**; **14 test** đã qua. Không đăng ký policy vào evaluator chung hoặc đóng gói notebook ở giai đoạn này.

Smoke test Fairbanks **96 bước**: action hợp lệ, chưa AHU nào đủ dữ liệu tối ưu; mean loss khớp V5 trong sai số số học (~1,4e−14 tương đối). Lượt này chỉ xác minh interface/fallback, không có comfort loss và không phải bằng chứng cải thiện. Kết quả: [smoke summary](../results/adaptive_mpc/step2b_smoke/fairbanks_1/summary.json).

Lưu vết lỗi runner: hai lượt đầu ở `step2b_screen` hoàn thành 720 bước nhưng lỗi assertion tổng hợp vì dùng sai dấu `normalized_productivity_regret`. Công thức đúng: `loss = −0,6 × regret + 0,2 × energy + 0,2 × carbon` (regret không dương). Chỉ sửa runner và thêm test dấu; policy giữ nguyên. Vì lượt đầu chưa ghi raw trước assertion nên đã phải chạy lại hai đoạn ngắn. Runner hiện lưu reward components, timeseries, telemetry, nhiệt độ sensor và interface observation/action **trước** phần tổng hợp; không dùng thư mục lỗi làm kết quả. Đây là lỗi báo cáo của runner mới, không phải sửa reward/physics hay policy V5.

### Kết quả khép kín — hoàn tất bước 2b

Hai case development chạy **720 bước/case = 60 giờ**, cùng thời điểm bắt đầu và occupancy với cache V5 cấu hình 03; không thay tham số giữa hai case. Trước chạy đã ghi gate: tổng mean loss phải giảm trên **cả hai case**, đồng thời báo mọi thành phần và mức fallback.

| Case | Mean loss V5 | Mean loss dự đoán | Thay đổi tổng loss |
| --- | ---: | ---: | ---: |
| Fairbanks 1 | 0,04974844 | **0,03077284** | **−38,14%** |
| Phoenix 5 | 0,04160453 | **0,01769827** | **−57,46%** |
| Trung bình hai case | 0,04567648 | **0,02423556** | **−46,94%** |

| Case | Comfort loss | Energy loss | Carbon loss |
| --- | ---: | ---: | ---: |
| Fairbanks 1 | **−94,00%** | **+13,06%** | **+12,39%** |
| Phoenix 5 | **−96,10%** | **−10,59%** | **−10,87%** |

**Qua gate screening, giữ nguyên prototype để kiểm tra dài hơn.** Đây là giảm loss chính thức trong rollout local, khác với MAE dự đoán ở bước 1/2a. Fairbanks đánh đổi thêm năng lượng để giảm mạnh comfort loss; không gọi là tiết kiệm cả ba mặt. Phoenix cải thiện cả ba. Bù trễ và chọn hành động theo đáp ứng ước lượng là giải thích hợp lý cho kết quả comfort, nhưng chưa có ablation để tách đóng góp của từng phần.

AHU được tối ưu ở 1.373/2.880 lượt (**47,67%**) Fairbanks và 2.397/2.880 lượt (**83,23%**) Phoenix; còn lại fallback. Mỗi lượt là một AHU tại một bước, không phải số bước toàn building. Runtime cuối khoảng 106/110 giây mỗi rollout khi chạy đồng thời; policy trung bình 11,67/15,97 ms, P95 24,29/29,76 ms. Thời gian này chưa phải benchmark đối chứng Bang-Bang hoặc chứng nhận Kaggle.

Kết quả tổng hợp: [comparison.json](../results/adaptive_mpc/step2b_screen_checked/comparison.json). Chi tiết: [Fairbanks summary](../results/adaptive_mpc/step2b_screen_checked/fairbanks_1/summary.json), [Phoenix summary](../results/adaptive_mpc/step2b_screen_checked/phoenix_5/summary.json); mỗi thư mục có protocol/hash trước chạy, status hoàn tất và dữ liệu thô. Hash mã nguồn/physics/đối chứng cùng config của baseline đều khớp khi audit. `sensor_temperatures.csv` vẫn là cảm biến trễ, không phải nhãn nhiệt độ vật lý sau bước. Các lượt chạy đã kết thúc, không còn mô phỏng chạy ngầm.

Tái lập (dùng output mới, chỉ hai case development được cho phép):

```powershell
.venv/Scripts/python.exe experiments/screen_adaptive_mpc.py --case fairbanks_1 --output-dir results/adaptive_mpc/<thu_muc_moi>/fairbanks_1
.venv/Scripts/python.exe experiments/screen_adaptive_mpc.py --case phoenix_5 --output-dir results/adaptive_mpc/<thu_muc_moi>/phoenix_5
.venv/Scripts/python.exe -m unittest smart_buildings.baselines.adaptive_mpc_policy_test smart_buildings.baselines.adaptive_thermal_model_test experiments.check_thermal_model_test -v
```

**Giới hạn kết luận:** cả hai case vẫn trên building 1, chỉ 60 giờ có warm-up và hai vùng khí hậu; chưa phải 7/30 ngày, building mới hoặc public score. Không nhân tỷ lệ giảm này vào điểm Kaggle để dự báo. Chưa thêm cải tiến riêng về bất định; chưa đủ điều kiện thay bản submission.

Kết luận bước 2b: giữ prototype, mở kiểm tra development dài hơn trước khi dùng validation; chưa đóng gói hoặc nộp Kaggle.

## Bước 3 — kiểm tra dài và chuyển sang building khác

Giữ nguyên hash MPC, bộ ước lượng gốc và toàn bộ V1–V5. Chỉ mở rộng [screen_adaptive_mpc.py](../experiments/screen_adaptive_mpc.py) để đo 1–2.016 bước và hỗ trợ hai case bổ sung đã có trong split: building 2/Fairbanks 2, building 2/Phoenix 6. Không thêm file nguồn mới. Runner đòi bản ghi screening 720 bước đã qua gate và chặn nếu mã controller/fallback thay đổi; hai test mới kiểm tra screen không đạt và hash controller đổi. Tổng hiện có **16 test** đã qua.

Gate ghi trước phép đo:

1. Hai case building 1 chạy **2.016 bước = 7 ngày**, lấy nguyên V5 cấu hình 03 đã có đủ horizon làm đối chứng; tổng mean loss phải giảm trên cả hai case.
2. Nếu qua, thử hai case building 2 **720 bước/case**. Chỉ thu thêm baseline V5 nếu chưa có; không dùng V2 thay V5. MPC và V5 cùng thời gian bắt đầu/occupancy; cả hai case phải giảm tổng loss trước khi đi validation.
3. Báo riêng comfort/energy/carbon và mức fallback; không tìm tham số trên kết quả này. Nếu không qua thì dừng mở validation, chẩn đoán regression trước.

720 bước đầu của lượt dài còn được đối chiếu với rollout MPC bước 2b để xác nhận mở rộng runner không đổi hành vi controller. Các kết quả mới lưu riêng, không ghi đè cache. Building 2 là **development đã được tiếp xúc trước đây**, không gọi là holdout độc lập; validation 4/7 và final holdout 5/8 chưa dùng trong bước này.

### Building 1, đủ 7 ngày — đã qua gate

| Case | Mean loss V5 | Mean loss MPC | Thay đổi |
| --- | ---: | ---: | ---: |
| Fairbanks 1 | 0,11234770 | **0,07218396** | **−35,75%** |
| Phoenix 5 | 0,04306551 | **0,01890252** | **−56,11%** |
| Trung bình | 0,07770660 | **0,04554324** | **−41,39%** |

Fairbanks comfort loss giảm **92,20%**, energy/carbon cùng tăng **8,34%**; vẫn là đánh đổi thêm năng lượng để giảm vi phạm comfort. Phoenix comfort giảm **97,52%**, energy/carbon giảm **10,60%/10,80%**.

Reward từng bước của prefix 720 khớp **chính xác** lượt bước 2b (max difference = 0), timestamp/occupancy khớp. Riêng phần **bước 721–2.016** vẫn giảm loss **35,30%/55,39%** so với V5: cải thiện không chỉ nằm ở đoạn đầu. Hash controller/fallback/physics/config khớp. Không điều chỉnh tham số giữa các lần chạy.

Runtime khoảng **273/280 giây** mỗi rollout khi chạy đồng thời; policy trung bình **13,99/18,32 ms**, P95 **30,27/33,23 ms**. Chưa chứng nhận giới hạn Kaggle. Kết quả: [comparison 7 ngày](../results/adaptive_mpc/step3_long/comparison.json), [Fairbanks summary](../results/adaptive_mpc/step3_long/fairbanks_1/summary.json), [Phoenix summary](../results/adaptive_mpc/step3_long/phoenix_5/summary.json).

Qua gate này mới thu hai baseline V5 720 bước của building 2 nếu thiếu, rồi đánh giá MPC giữ nguyên trên cùng hai case. Không chạy lại V5 building 1.

### Building 2, hai đoạn 60 giờ — đã qua gate

Building 2 có **85 zone**, khác building 1 (39 zone); mỗi policy khởi tạo mới, tự học từ đầu, không chuyển hệ số đã học giữa building. Thu V5 còn thiếu rồi chạy MPC cùng 720 bước, cùng timestamp và occupancy. Giữ nguyên tất cả hằng số controller.

| Case | Mean loss V5 | Mean loss MPC | Thay đổi |
| --- | ---: | ---: | ---: |
| Fairbanks 2 | 0,07212601 | **0,04142803** | **−42,56%** |
| Phoenix 6 | 0,03033843 | **0,01400801** | **−53,83%** |
| Trung bình riêng building 2 | 0,05123222 | **0,02771802** | **−45,90%** |

| Case | Comfort loss | Energy loss | Carbon loss |
| --- | ---: | ---: | ---: |
| Fairbanks 2 | −79,88% | −2,69% | −1,95% |
| Phoenix 6 | −95,49% | −12,10% | −13,16% |

Cả ba thành phần cùng giảm ở building 2. Kết quả Fairbanks building 1 vẫn phải giữ đánh đổi energy/carbon +8,34%; không kết luận MPC tiết kiệm năng lượng trên mọi tòa nhà. Mức dùng tối ưu AHU lần lượt **57,10%/90,12%**, còn lại fallback.

Hai baseline V5 mất khoảng **182 giây/case**, MPC khoảng **217/227 giây/case** khi chạy theo cặp. Policy MPC trung bình **38,22/47,20 ms**, P95 **81,96/87,74 ms**. Chi phí tính tăng khi nhiều zone/AHU; cần benchmark đúng điều kiện và tối ưu thực thi trước đóng gói, không suy từ số local này thành chứng nhận runtime Kaggle.

Kết quả: [comparison building 2](../results/adaptive_mpc/step3_building2_final/comparison.json), [Fairbanks summary](../results/adaptive_mpc/step3_building2_final/fairbanks_2/summary.json), [Phoenix summary](../results/adaptive_mpc/step3_building2_final/phoenix_6/summary.json). Baseline ở [step3_building2_v5](../results/adaptive_mpc/step3_building2_v5/). Hash nguồn/controller/fallback/physics/config được kiểm tra; mỗi candidate khớp thời gian và occupancy của V5.

Runner đã sửa hai lỗi interface trước lượt đo cuối: resolve đường dẫn baseline tương đối; so timestamp sau parse thay vì so chuỗi có `T` với chuỗi có dấu cách. Lỗi timestamp bị bắt ở bước đầu, không phải sau một rollout đầy đủ. Các thư mục `step3_building2`/`step3_building2_checked` không có kết quả hoàn tất và không dùng để chấm; dùng **`step3_building2_final`**. Các sửa này chỉ ở runner, không đổi input thời gian, reward hoặc policy. Hash runner ở những lượt trước vẫn được giữ trong protocol để truy vết phiên bản đo.

Tái lập lượt dài building 1 bằng runner hiện tại:

```powershell
.venv/Scripts/python.exe experiments/screen_adaptive_mpc.py --case fairbanks_1 --steps 2016 --output-dir results/adaptive_mpc/<thu_muc_moi>/fairbanks_1
```

Với building 2, tái dùng baseline đã có, không thu lại:

```powershell
.venv/Scripts/python.exe experiments/screen_adaptive_mpc.py --building building_train_2 --case fairbanks_2 --steps 720 --baseline-dir results/adaptive_mpc/step3_building2_v5/fairbanks_2 --output-dir results/adaptive_mpc/<thu_muc_moi>/fairbanks_2
```

Case còn lại dùng `phoenix_5` cho building 1, `phoenix_6` và thư mục baseline tương ứng cho building 2. `--baseline-only` chỉ dùng nếu thiếu baseline building 2. Không ghi đè output; giới hạn wall time mặc định 1.200 giây/lượt.

**Chốt bước 3: đã hoàn tất và qua hai gate**, ghi ở [step3_summary.json](../results/adaptive_mpc/step3_summary.json). Không lấy trung bình chung bốn case để gọi là điểm competition vì horizon khác nhau. Validation 4/7 và final holdout 5/8 vẫn chưa mở cho MPC. Các tiến trình của đợt này đã kết thúc.

Kết luận bước 3: giữ MPC làm bản tham chiếu, thử một cải tiến riêng có đối chứng trên development trước khi chốt ứng viên validation.

## Bước 4 — thử biên comfort theo sai số dự đoán

Chỉ đổi biên phía trong band của optimizer từ 0,15 K cố định sang `clip(0,5 × EMA_abs_error_zone, 0,05, 0,5)` K, đồng thời không vượt 45% bề rộng band để tránh band đảo chiều. EMA là sai số quá khứ đã nhận qua observation trễ; **không phải độ lệch chuẩn hay khoảng bảo đảm xác suất**. Zone dự đoán tốt có thể dùng biên nhỏ, giảm cấp nhiệt/lạnh dư; dự đoán kém dùng biên lớn hơn. Đây là giả thuyết của nhánh thí nghiệm, chưa phải cải tiến đã được chứng minh hay tuyên bố mới trong nghiên cứu.

Giữ nguyên toàn bộ mô hình, readiness/fallback, grid hành động, trọng số cost, plant nước và mapping của MPC tham chiếu; readiness vẫn dùng band cố định cũ để phép đo chỉ đổi mục tiêu optimizer. Không sửa [adaptive_mpc_policy.py](../smart_buildings/baselines/adaptive_mpc_policy.py). Nhánh mới ở [adaptive_mpc_uncertainty.py](../smart_buildings/baselines/adaptive_mpc_uncertainty.py), kiểm tra riêng ở [adaptive_mpc_uncertainty_test.py](../smart_buildings/baselines/adaptive_mpc_uncertainty_test.py); runner cũ thêm `--variant uncertainty --mpc-reference-dir`.

Kiểm tra log bước 433–2.016 đã có: EMA lớn nhất giữa các zone trung bình khoảng 0,245 K ở Fairbanks và 0,100 K ở Phoenix. Đây chỉ là thống kê **max giữa zone** từng bước, không phải phân phối đầy đủ hay chứng minh coverage; nó cho thấy thử giảm biên ở zone dự đoán tốt có thể thay đổi hành động. Không cần chạy lại simulator chỉ để khảo sát sai số.

Ngân sách/gate ghi trước khi xem kết quả: chỉ một công thức, **hai case building 1 × 720 bước**, dùng prefix MPC 7 ngày đã có làm đối chứng, không chạy lại baseline. Chỉ xem xét giữ nếu mean total loss giảm ít nhất **1%**, và không case nào tăng loss quá **1%**. Nếu không qua thì dừng nhánh, bỏ chạy dài/building 2 và không quét lại hằng số. Nếu qua mới cân nhắc xác nhận dài trước khi thay bản tham chiếu. Không mở validation/holdout ở phép thử này.

Ba test mới kiểm tra biên đơn điệu/có giới hạn/band hẹp, action khớp reference khi biên đúng 0,15 K với optimizer đang hoạt động, và fallback khớp reference. Tổng **19 test**; thêm 2 file nguồn, tổng hướng mới **11 file nguồn/tài liệu**. Không thêm bộ runner hay tài liệu độc lập khác.

### Kết quả — không giữ nhánh biên thích nghi

| Case, 720 bước | Loss MPC tham chiếu | Loss biên thích nghi | Thay đổi |
| --- | ---: | ---: | ---: |
| Fairbanks 1 | 0,03077284 | 0,03057065 | −0,66% |
| Phoenix 5 | 0,01769827 | 0,01842418 | **+4,10%** |
| Trung bình | 0,02423556 | 0,02449742 | **+1,08%** |

**Không qua gate, giữ MPC tham chiếu 0,15 K.** Fairbanks energy/carbon giảm 1,64%/1,18% nhưng comfort loss tăng 13,30%; Phoenix energy/carbon chỉ giảm khoảng 0,26%/0,25% trong khi comfort tăng 86,63%. Biên thực tế trung bình chỉ 0,059/0,053 K. Kết quả phù hợp với việc thu hẹp dư địa bảo vệ comfort quá nhiều để đổi lấy tiết kiệm nhỏ. Không suy ra mọi phương pháp xử lý bất định đều kém; chỉ loại công thức EMA này trong phép thử hiện tại.

Kết quả và quyết định: [comparison.json](../results/adaptive_mpc/step4_margin_screen/comparison.json), [Fairbanks summary](../results/adaptive_mpc/step4_margin_screen/fairbanks_1/summary.json), [Phoenix summary](../results/adaptive_mpc/step4_margin_screen/phoenix_5/summary.json). Timestamp/occupancy, các thành phần loss và hash nguồn được kiểm tra; cả hai lượt hoàn tất khoảng 110/115 giây khi chạy đồng thời. Không có lần tìm hệ số thứ hai. Mã thử giữ riêng để nhóm tái lập kết quả âm, không dùng làm ứng viên submission.

Theo yêu cầu tiết kiệm tài nguyên: **bỏ xác nhận 2.016 bước, bỏ building 2 cho biến thể, không quét hằng số, không chạy lại MPC đối chứng**. Bước 4 kết thúc; các tiến trình đã dừng. Chưa có cải tiến riêng này đạt tiêu chí để thay MPC gốc; ưu tiên kiểm định bản đã có kết quả tốt thay vì cố thêm tính năng.

Tái lập nếu cần, không bắt buộc chạy lại:

```powershell
.venv/Scripts/python.exe experiments/screen_adaptive_mpc.py --variant uncertainty --case fairbanks_1 --steps 720 --mpc-reference-dir results/adaptive_mpc/step3_long/fairbanks_1 --output-dir results/adaptive_mpc/<thu_muc_moi>/fairbanks_1
```

Case còn lại dùng `phoenix_5` và reference tương ứng. Runner vẫn mặc định dùng MPC gốc; chỉ khi chọn rõ `--variant uncertainty` mới dùng nhánh thử.

**Bước tiếp theo — bước 5:** kiểm định **MPC tham chiếu** giữ nguyên trên hai case building 7, dùng kết quả V5 đã có để đối chứng; không tìm tham số trên validation. Sau khi qua mới xét xác nhận building 4, runtime/offline và đóng gói. Không mở final holdout 5/8 hoặc chạy đủ 30 scenario lúc này. Đây là giai đoạn kiểm định trước đóng gói, chưa phải bước nộp Kaggle.

## Bước 5a — validation building 7

Giữ nguyên MPC tham chiếu (biên 0,15 K) và mô hình/fallback; không dùng nhánh biên thích nghi đã bị loại. Chỉ chạy **Fairbanks 7 và Phoenix 3 × 2.016 bước**, đối chiếu V5 đã hoàn tất ở [cache building 7](../results/v5_tuned_validation_building7/). Building 7 chưa được dùng phát triển MPC nhưng đã dùng trong V3–V5, nên không gọi đây là holdout hoàn toàn mới.

Gate chốt trước khi chạy: **loss trung bình thấp hơn V5, không case nào tăng quá 1%**. Nếu qua mới xác nhận building 4; nếu trượt thì phân tích lỗi và quay về development, không tinh chỉnh trên validation. Chưa mở final 5/8. Runner cũ thêm `--stage validation`, chặn sai case/horizon/variant, yêu cầu các quyết định development đã hoàn tất và kiểm tra hash controller. Baseline phải đúng tham số V5 đã chọn, đủ bước và hoàn tất; timestamp/occupancy được đối chiếu mỗi bước. Tổng **21 test** qua; không thêm file nguồn mới.

```powershell
.venv/Scripts/python.exe experiments/screen_adaptive_mpc.py --stage validation --building building_train_7 --case fairbanks_7 --steps 2016 --baseline-dir results/v5_tuned_validation_building7/building_train_7/fairbanks_7/transfer_v5_tuned --output-dir results/adaptive_mpc/<thu_muc_moi>/fairbanks_7
```

Case còn lại dùng `phoenix_3` cùng baseline tương ứng. Giới hạn wall time 1.200 giây/case; không chạy lại V5, không quét tham số.

### Kết quả — qua gate validation đầu tiên

| Case, 2.016 bước | Loss V5 | Loss MPC | Thay đổi |
| --- | ---: | ---: | ---: |
| Fairbanks 7 | 0,02166506 | 0,01678032 | −22,55% |
| Phoenix 3 | 0,01971663 | 0,00720437 | −63,46% |
| Trung bình | 0,02069084 | 0,01199234 | **−42,04%** |

Fairbanks: comfort loss giảm **34,65%**, nhưng energy/carbon tăng **9,66%/6,70%**. Phoenix: comfort giảm **92,35%**, energy/carbon giảm **1,32%/1,23%**. Vì vậy kết quả chủ yếu đến từ giảm phạt comfort; không kết luận tiết kiệm năng lượng trên mọi case. MPC tối ưu khoảng **30,32%/80,44%** lượt AHU ở hai case, còn lại dùng fallback V5; vẫn cần đánh giá khả năng chuyển sang tòa nhà khác.

Hai lượt hoàn tất trong khoảng **176/191 giây**, policy trung bình **9,98/15,95 ms** (P95 **20,17/29,33 ms**) khi chạy cùng nhau. Đây không phải benchmark runtime Kaggle. Hash controller/fallback/physics/config khớp, baseline không đổi, timestamp/occupancy trùng đủ 2.016 bước. Không sửa controller hay chọn tham số từ validation.

Lưu tại [comparison.json](../results/adaptive_mpc/step5_validation_building7/comparison.json), [Fairbanks summary](../results/adaptive_mpc/step5_validation_building7/fairbanks_7/summary.json), [Phoenix summary](../results/adaptive_mpc/step5_validation_building7/phoenix_3/summary.json); dữ liệu rollout và protocol nằm cùng thư mục. **Đã hoàn tất, không còn tiến trình của hai lượt này.** Đây là loss local 7 ngày, không phải điểm Kaggle hay bằng chứng đã đạt 0,009 toàn competition.

**Bước tiếp theo — 5b:** xác nhận đúng MPC đã giữ nguyên trên hai case building 4 × 2.016 bước, dùng lại cache V5. Nếu qua mới kiểm tra runtime/offline và đóng gói notebook. Chưa phải bước cuối; không mở final 5/8 hoặc chạy toàn bộ 30 scenario lúc này.

## Bước 5b — xác nhận building 4

Giữ nguyên controller/mô hình/fallback từ development và bước 5a. Chạy **Fairbanks 4 và Phoenix 8 × 2.016 bước**, tái dùng [baseline V5](../results/v5_tuned_confirmation_building4/). Gate ghi trước kết quả: **mean loss thấp hơn V5, không case tăng quá 1%**; không tinh chỉnh trên building 4. Đây là xác nhận khả năng chuyển tòa nhà, không phải phiên bản controller mới. Building 4 từng dùng ở V3–V5; final 5/8 vẫn chưa mở.

Runner cũ thêm `--stage confirmation`, chỉ cho hai case trong split, yêu cầu bước 5a đã qua, kiểm tra hash policy và baseline. Thêm một test chặn validation chưa qua và cho phép khi đủ điều kiện; tổng **22 test** qua. Không thêm file nguồn mới.

```powershell
.venv/Scripts/python.exe experiments/screen_adaptive_mpc.py --stage confirmation --building building_train_4 --case fairbanks_4 --steps 2016 --baseline-dir results/v5_tuned_confirmation_building4/building_train_4/fairbanks_4/transfer_v5_tuned --output-dir results/adaptive_mpc/<thu_muc_moi>/fairbanks_4
```

Case còn lại dùng `phoenix_8` và baseline tương ứng. Giới hạn 1.200 giây/case; không chạy lại V5 hoặc full 30 scenario.

### Kết quả — qua gate xác nhận

| Case, 2.016 bước | Loss V5 | Loss MPC | Thay đổi |
| --- | ---: | ---: | ---: |
| Fairbanks 4 | 0,01110476 | 0,00550598 | −50,42% |
| Phoenix 8 | 0,00936464 | 0,00395678 | −57,75% |
| Trung bình building 4 | 0,01023470 | 0,00473138 | **−53,77%** |

Fairbanks: comfort/energy/carbon đều giảm **62,41%/16,87%/24,04%**. Phoenix: comfort giảm **85,47%**, nhưng energy/carbon tăng **16,63%/12,92%**; tổng loss vẫn giảm do trọng số comfort 0,6. MPC tối ưu **37,18%/59,14%** lượt AHU; phần còn lại fallback. Không có thay đổi policy từ kết quả validation.

Hai lượt hoàn tất trong **365/375 giây** khi chạy cùng nhau. Policy trung bình **16,60/20,19 ms**, P95 **36,22/42,12 ms**. Timestamp/occupancy khớp đủ 2.016 bước; hash controller/fallback/physics/config và dữ liệu baseline không đổi. Đây chưa phải phép chứng nhận runtime Kaggle. **Hai tiến trình đã kết thúc.**

Gộp bốn case validation building 4/7, cùng horizon 2.016 bước và trọng số mỗi case bằng nhau: **V5 0,01546277 → MPC 0,00836186 (−45,92%)**. Con số dưới 0,009 này chỉ mô tả bốn case local 7 ngày; không phải điểm Kaggle, không đại diện các case/thời gian chưa đo. Các case development vẫn có loss cao hơn nhiều, ví dụ Fairbanks 1 là 0,07218; không suy ra toàn competition đã đạt mục tiêu 0,01.

Kết quả và quyết định: [comparison.json](../results/adaptive_mpc/step5b_confirmation_building4/comparison.json), [Fairbanks summary](../results/adaptive_mpc/step5b_confirmation_building4/fairbanks_4/summary.json), [Phoenix summary](../results/adaptive_mpc/step5b_confirmation_building4/phoenix_8/summary.json). Raw rollout/protocol giữ cùng thư mục. Không thêm file nguồn, không chạy lại baseline, không mở final 5/8, không quét tham số.

**Bước 5b hoàn tất. Tiếp theo — 5c:** kiểm tra runtime với cùng điều kiện đối chứng, đóng gói MPC tham chiếu thành notebook độc lập và kiểm tra offline/gateway. Đây là phần cuối chuẩn bị ứng viên nộp của hướng MPC hiện tại; chỉ sau khi kiểm tra đạt mới gửi notebook để nộp và dùng điểm Kaggle đánh giá khoảng cách tới mục tiêu. Chưa tuyên bố đã hoàn tất đóng gói hoặc đã có điểm Kaggle MPC.

## Bước 5c — đóng gói và kiểm tra offline/runtime

Mở rộng hai công cụ cũ [build_submission.py](../build_submission.py) và [validate_submission.py](../validate_submission.py) bằng `--version mpc`, không thêm runner hoặc thay controller. Notebook tự chứa V2/V3/pressure-only/V5 đã chọn, mô hình nhiệt và MPC tham chiếu; bỏ các class thử bị loại. Sáu file nguồn được ghi hash trong manifest. Không có trọng số train, seed ngẫu nhiên hoặc tra cứu dữ liệu/tòa nhà; RLS khởi tạo lại mỗi episode.

Bộ xuất nằm trong [submission/mpc](../submission/mpc/): **[transfer_mpc.ipynb](../submission/mpc/transfer_mpc.ipynb)** để upload, [policy_mpc.py](../submission/mpc/policy_mpc.py), [manifest.json](../submission/mpc/manifest.json), [local_validation.json](../submission/mpc/local_validation.json), [runtime_validation.json](../submission/mpc/runtime_validation.json) và [README](../submission/mpc/README.md). Đây là sáu file đầu ra/hướng dẫn mới, không phải sáu biến thể policy.

Offline đã qua **2.160 bước replay (720/layout)** trên buildings 1/2/4: action khớp tuyệt đối source và action đã lưu, đúng shape/dtype/bounds, có optimizer hoạt động ở cả ba layout. Thêm **72 bước simulator mới** (24/layout), kiểm tra reset trạng thái episode và chặn mạng bằng audit hook có thử thực tế. Mọi code cell compile; **22 test** mô hình/controller qua. Không chạy lại evaluation dài, không mở final 5/8. Controller chỉ cần NumPy; build local Python 3.12.16/NumPy 2.0.2, không yêu cầu cài qua mạng trong notebook.

| Layout replay | MPC trung bình | P95 | Bang-Bang trung bình | Tỷ lệ thời gian gọi policy |
| --- | ---: | ---: | ---: | ---: |
| Building 1/Phoenix 5 | 18,36 ms | 33,64 ms | 0,230 ms | 79,85× |
| Building 2/Phoenix 6 | 50,83 ms | 78,45 ms | 0,501 ms | 101,38× |
| Building 4/Phoenix 8 | 10,95 ms | 42,18 ms | 0,174 ms | 62,93× |

Đây là thời gian riêng `get_action`, không tính simulator/RPC. [Bài mô tả của ban tổ chức](https://papers.creativemachineslab.com/2026%20-%20The%20Smart%20Buildings%20Challenge%20Learning%20Foundation%20Models%20for%20Real-World%20Optimization%20at%20Scale.pdf) quy định **wall-clock toàn rollout ≤10× Bang-Bang**, không phải riêng action. [Kaggle overview](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/overview) nêu notebook tối đa 9 giờ và tắt Internet (đối chiếu 28/11/2026); trang Rules không đọc được toàn văn qua công cụ, không tuyên bố đã xác minh đầy đủ luật hiện hành. Bổ sung phép đo ngắn tuần tự trên cùng máy/cấu hình building 2/Phoenix 6, 288 bước/policy, tính cả simulator, qua `--runtime-only`; không coi phép đo ngắn là chứng nhận 8.640 bước.

**Phạm vi gateway:** module `kaggle_evaluation` không có trên máy. Đã kiểm tra adapter bằng lớp giả lập hợp đồng và cú pháp cell gọi gateway theo template đang dùng; chưa chạy RPC/gateway chính thức. Notebook không mang lớp giả lập sang Kaggle. Manifest/report vẫn ghi `kaggle_execution_verified=false`; cần chạy CPU/Internet-off với competition input trên Kaggle để xác nhận thực tế.

Kết quả wall-clock 288 bước, chạy tuần tự một lượt/policy:

| Policy | Vòng lặp gồm simulator | Khởi tạo + vòng lặp |
| --- | ---: | ---: |
| Bang-Bang | 65,35 giây | 71,40 giây |
| MPC đóng gói | 70,07 giây | 86,21 giây |
| Tỷ lệ MPC/Bang-Bang | **1,07×** | **1,21×** |

MPC có 2.002 lượt AHU tối ưu trong phép đo, không phải chỉ đo fallback. Kết quả ngắn dưới 10×; khác biệt chi phí simulator giữa quỹ đạo và tải máy có thể ảnh hưởng số đo, không ngoại suy tuyến tính thành chứng nhận hidden evaluation/9 giờ. Không phát sinh bản policy mới hoặc chạy lại validation dài.

**Chốt 5c phần local: hoàn tất.** File upload là [transfer_mpc.ipynb](../submission/mpc/transfer_mpc.ipynb), hướng dẫn ngắn ở [README](../submission/mpc/README.md). Không còn tiến trình kiểm tra của bước này. **Đây là bước cuối chuẩn bị bản MPC tham chiếu. Việc tiếp theo của người nộp:** upload notebook, gắn competition input, CPU/Internet-off, chạy/lưu version và nộp đúng version đó; gửi lại trạng thái/điểm/runtime hoặc log lỗi để nhóm quyết định cải tiến tiếp. Chỉ khi Kaggle chạy xong mới xác nhận gateway và điểm thực tế; không hứa đạt 0,009/0,01 từ loss local.

## Dọn file cũ — 29/11/2026

Đã bỏ **19 file** khỏi cây làm việc: 5 công cụ cũ (`finish_building2`, `compare_transfer_versions`, `analyze_v5_opportunities`, `search_v5_parameters`, `screen_policy`), 12 file đóng gói V2/V3/V4 và 2 file uncertainty/test. Danh sách, hash và snapshot runner trước khi bỏ nhánh uncertainty ở [manifest](../results/cleanup_2026-11-29/manifest.json), nội dung ở bản nén dự phòng nêu trên. Archive nằm trong `results/` bị Git ignore; cần mang theo nếu chuyển máy và muốn khôi phục công cụ cũ.

Giữ nguyên sáu file nguồn tạo MPC, toàn bộ gói `submission/mpc`, dữ liệu/kết quả và tài liệu lịch sử. Giữ công cụ trace/chẩn đoán nhiệt cùng helper evaluation còn phụ thuộc nhau. Không rút gọn class thử trong các file V2–V5 lúc này vì thay hash sẽ làm mất liên kết với bản đã kiểm định; không cần chạy lại simulator chỉ để dọn file.

Kiểm tra sau dọn: **56 test qua**, không còn import module đã xoá ở các entrypoint giữ lại, CLI từ chối nhánh uncertainty, hash cả sáu nguồn và toàn bộ gói MPC không đổi. Bản nén được kiểm từng file trước/sau xoá; manifest dọn dẹp có trạng thái `complete`. Không chạy lại simulator.

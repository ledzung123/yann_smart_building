# Hiểu bài toán Smart Buildings và cách nhóm xây dựng TransferPolicy V1/V2

Cập nhật: 26/11/2026. Tài liệu mô tả code và các phép đo đang có trong dự án; các đề xuất cải tiến policy ở cuối **chưa được triển khai**.

## Bắt đầu ở đây: cuộc thi đang yêu cầu mình làm gì?

### Hình dung mình là người vận hành điều hòa của một tòa nhà

Buổi sáng, nhân viên sắp đến văn phòng. Có phòng đang nóng vì nắng chiếu, có phòng vẫn lạnh từ đêm trước. Mình cần điều khiển hệ thống làm mát và sưởi sao cho khi có người làm việc, nhiệt độ phù hợp mà không tiêu tốn quá nhiều năng lượng và gây phát thải lớn.

Trong cuộc thi, mình viết chương trình làm công việc đó tự động. **Cứ mỗi 5 phút mô phỏng, chương trình nhận số đo mới và quyết định các lệnh điều khiển tiếp theo.** Hệ thống mô phỏng tính xem các phòng thay đổi nhiệt độ ra sao, tốn bao nhiêu tiền năng lượng và phát thải bao nhiêu carbon.

Sản phẩm nhóm cần làm là **một policy điều khiển dùng được cho nhiều tòa nhà và điều kiện thời tiết**, được đóng gói để hệ thống đánh giá gọi chạy. Mỗi lần gọi, policy phải trả ra lệnh cho thiết bị. Điểm được tính từ những gì xảy ra trong quá trình vận hành mô phỏng.

### Một ví dụ nhỏ để thấy vì sao bài này khó

Giả sử có hai phòng A và B cùng nhận gió từ một máy xử lý không khí trung tâm. Dải nhiệt độ mong muốn trong ví dụ là **21–24°C**; đây chỉ là số minh họa, khi chạy thật phải đọc setpoint được cung cấp.

| Phòng | Nhiệt độ hiện tại | Vấn đề cần xử lý |
| --- | --- | --- |
| A | 27°C | Nóng hơn giới hạn trên 3°C, cần làm lạnh. |
| B | 20°C | Lạnh hơn giới hạn dưới 1°C, cần sưởi. |

Nếu chỉ ra lệnh “tăng làm lạnh cả tầng”, phòng A có thể dễ chịu hơn nhưng phòng B lại lạnh thêm. Nếu tắt máy để tránh làm B lạnh, A vẫn nóng. Nếu làm lạnh mạnh rồi sưởi lại nhiều ở B, có thể giữ được nhiệt độ cả hai phòng nhưng tốn năng lượng.

Vấn đề nằm ở cấu trúc thiết bị: **hai phòng dùng chung nhiệt độ gió cấp từ máy trung tâm**, nhưng mỗi phòng có cửa chỉnh lượng gió và van sưởi lại riêng. Vì vậy mình phải phối hợp quyết định chung và quyết định từng phòng.

```text
Gió ngoài trời + gió hồi từ tòa nhà
                  |
                  v
       AHU: quạt + bộ làm lạnh
       chọn nhiệt độ gió và áp suất chung
                  |
         +--------+--------+
         |                 |
         v                 v
      VAV phòng A       VAV phòng B
      chỉnh lượng gió   chỉnh lượng gió
      + van sưởi lại    + van sưởi lại
         |                 |
         v                 v
       Phòng A           Phòng B

Hệ nước nóng + bơm ---> cấp nước nóng cho các van sưởi lại
```

AHU là máy xử lý không khí trung tâm; VAV là cụm điều chỉnh gió tại từng vùng/phòng. Trong mô phỏng này AHU chỉ làm lạnh, còn việc sưởi được thực hiện bằng nước nóng qua các van reheat. “Zone” là vùng nhiệt được điều khiển; để dễ hình dung, tài liệu thường gọi là phòng.

Nhìn hình này có thể hiểu tại sao code phải có cả luật cho từng zone, luật cho từng AHU và luật cho hệ nước nóng chung.

### Mình biết được gì, quyết định được gì?

| Phần bài toán | Nói dễ hiểu | Ví dụ |
| --- | --- | --- |
| Observation | Bảng số đo tại thời điểm hiện tại, được gửi lại sau mỗi bước. | Nhiệt độ các zone, dải setpoint hiện tại, ngoài trời, trạng thái thiết bị, số người toàn tòa nhà, cờ lịch và thời gian. |
| Metadata | Bản mô tả tòa nhà và cách đọc/ghi dữ liệu, cung cấp lúc khởi tạo policy. | Phòng nào thuộc AHU nào, sensor nằm ở phần tử nào, có bao nhiêu action và cách chuẩn hóa. |
| Action | Các nút và thông số chương trình được phép điều khiển. | Bật/tắt AHU và bơm; đặt nhiệt độ, áp suất, tuần hoàn; chỉnh cửa gió và van sưởi từng zone. |
| Policy | Cách mình biến thông tin nhận được thành quyết định. | “Phòng nóng vượt dải thì tăng gió; phòng lạnh thì mở reheat”, hoặc một phương pháp phức tạp hơn. |
| Simulator | Mô hình tòa nhà và thiết bị do bài thi cung cấp. | Tính nhiệt độ tiếp theo từ thời tiết, người, truyền nhiệt và lệnh thiết bị. |
| Reward/score | Cách đánh giá các quyết định đã vận hành tốt hay chưa. | Phạt thiếu thoải mái, chi phí năng lượng và phát thải. |

Một giới hạn quan trọng: policy đặt **lệnh cho thiết bị**, chứ không trực tiếp gán nhiệt độ phòng. Không thể ra lệnh “phòng A lập tức thành 23°C”. Nhiệt độ còn phụ thuộc nhiệt tích trong tường, gió, ngoài trời, người và công suất thiết bị.

### Một lần chạy diễn ra như thế nào?

1. Hệ thống chọn một **scenario = một tòa nhà + một chuỗi thời tiết**, rồi khởi tạo policy với metadata của tòa nhà đó.
2. Policy nhận observation ở bước hiện tại.
3. Policy trả action, ví dụ bật AHU, đặt gió cấp và chỉnh van/cửa gió.
4. Simulator mô phỏng 5 phút tiếp theo, tính trạng thái mới và reward.
5. Policy nhận observation mới và tiếp tục quyết định. Chu trình lặp lại suốt episode.

Một episode local đầy đủ mặc định dài 30 ngày, tương ứng 8640 bước. Những lần thử 48 giờ hoặc 7 ngày của nhóm là rollout ngắn để chẩn đoán trước khi đánh giá đầy đủ.

Có thể hình dung luồng chính như sau:

```text
Số đo hiện tại --> Policy của nhóm --> Lệnh thiết bị
      ^                                  |
      |                                  v
      +--- Số đo mới <--- Simulator mô phỏng 5 phút
                              |
                              v
                       Reward của bước đó
```

V1/V2 hiện dùng số đo và metadata để quyết định; chúng không học hoặc tự cập nhật tham số từ reward. Nhóm dùng reward sau các lần chạy để đánh giá và chọn cải tiến.

### Họ chấm tốt/xấu theo điều gì?

Ba mục tiêu cần cân bằng là:

| Mục tiêu | Ý nghĩa | Chỉ chạy theo mục tiêu này có vấn đề gì? |
| --- | --- | --- |
| Comfort | Giảm thiệt hại do người làm việc trong zone quá nóng hoặc quá lạnh so với dải yêu cầu. | Có thể chạy thiết bị quá mạnh, tốn tiền và carbon. |
| Energy cost | Giảm tiền điện và nhiên liệu theo mô hình chi phí của bài thi. | Tắt hết có thể tiết kiệm nhưng làm người dùng không thoải mái. |
| Carbon | Giảm phát thải từ việc dùng năng lượng. | Chi phí tiền và phát thải là hai đại lượng riêng; tiết kiệm tiền không bảo đảm giảm carbon cùng mức. |

Trong cấu hình hiện tại, cách hiểu công thức tại mỗi bước là:

```text
loss = 0,6 × thiếu thoải mái đã chuẩn hóa
     + 0,2 × chi phí năng lượng đã chuẩn hóa
     + 0,2 × phát thải đã chuẩn hóa

reward = -loss
```

“Đã chuẩn hóa” nghĩa là các thành phần đã được đổi về thang đo phù hợp trước khi cộng. **Không lấy trực tiếp độ C, USD và kg cộng với nhau.** Trọng số 0,6 cũng không bảo đảm comfort luôn chiếm đúng 60% loss thực tế; phần đóng góp còn phụ thuộc giá trị từng thành phần.

Comfort được mô hình hóa qua mức giảm năng suất khi có người trong các zone lệch dải, không đơn thuần là sai số nhiệt độ trung bình cả tòa nhà. Khi không có người, thành phần comfort không phạt giống khi có người; nhưng để tòa nhà quá nóng/lạnh có thể khiến lúc người đến không xử lý kịp.

Với các kết quả đang dùng, reward bằng 0 là lý tưởng, reward âm là có thiệt hại. Ví dụ **-100 tốt hơn -300** khi cùng scenario và cùng số bước. Khi đổi sang loss để đọc, **100 nhỏ hơn 300 nên tốt hơn**. Cách tổng hợp điểm local đầy đủ được giải thích ở mục 10.

Căn cứ phần này là [README của starter-kit](../README.md), [hàm reward](../smart_buildings/smart_control/reward/setpoint_energy_carbon_regret.py) và [cấu hình scenario mẫu](../smart_buildings/training_scenarios/building_train_1/phoenix_5/config.gin). Đây là mô tả bài toán và cấu hình code đang dùng, không thay thế luật tham gia trên Kaggle.

### Vì sao không đặt một nhiệt độ cố định cho tất cả?

Nhu cầu thay đổi theo giờ và theo phòng: ánh nắng, ngoài trời, số người và lịch sử nhiệt độ đều ảnh hưởng. Thiết bị có độ trễ, nên một action tốt ngay lúc này có thể gây quá lạnh ở bước sau. Các phòng dùng chung AHU nên còn tác động lẫn nhau.

Ngoài ra, policy phải dùng được khi chuyển sang tòa nhà có số zone, cách chia AHU và điều kiện thời tiết khác. Tập train đi kèm hiện có 6 tòa nhà × 5 thời tiết = 30 scenario; tập đánh giá ẩn có tòa nhà và chuỗi thời tiết chưa thấy. Vì vậy nhóm cần một nguyên tắc điều khiển dựa vào số đo và cấu trúc tòa nhà, thay vì học thuộc vài tình huống đã chạy.

### Từ bài toán này mới đi đến phương pháp của nhóm

V1 bắt đầu bằng câu hỏi dễ kiểm tra nhất: **mỗi zone đang lệch khỏi dải yêu cầu bao nhiêu?** Từ độ lệch đó, nhóm tính cần mở gió hoặc sưởi bao nhiêu, rồi gộp nhu cầu lên các thiết bị dùng chung.

Khi chạy thử cho thấy còn biến động nhiệt độ lớn, V2 thử giữ cố định nhiệt độ gió cấp lúc làm lạnh để kiểm tra ảnh hưởng của một thay đổi. Các phần dưới giải thích công thức, lý do và bằng chứng đo cụ thể.

Sau phần nhập môn, người đọc nên tự trả lời được bốn câu: **mình nhận gì, điều khiển gì, bị chấm ra sao và vì sao quyết định ở một phòng có thể ảnh hưởng phòng khác?** Đó là nền tảng để hiểu và phản biện V1/V2.

## 1. Đọc nhanh: nhóm đã làm được gì?

Nhóm đã viết một bộ điều khiển HVAC bằng luật, dùng chung cho các tòa nhà có số phòng và số thiết bị khác nhau. Bộ điều khiển nhìn nhiệt độ hiện tại của từng zone, so với dải nhiệt độ yêu cầu, rồi điều chỉnh lượng gió, van sưởi, AHU và hệ nước nóng.

- **V1**: nhiệt độ gió cấp khi làm lạnh thay đổi theo mức nóng của zone cần làm lạnh nhiều nhất trong mỗi AHU.
- **V2**: giữ nhiệt độ gió cấp khi có nhu cầu làm lạnh ở **290 K = 16,85°C**. Lượng gió và áp suất vẫn thay đổi theo nhu cầu như V1.
- Đã so sánh V1, V2 và baseline `pid_water` trên **một tòa nhà, hai thời tiết, mỗi lần chạy 7 ngày**.
- V2 cải thiện rõ trong lần thử Phoenix; Fairbanks cho kết quả bằng V1. Đây chưa phải kết luận trên toàn bộ tập train hoặc các tòa nhà mới.
- Đã đóng gói V2 vào notebook và kiểm tra tính tương đương cục bộ. **Chưa xác nhận chạy thành công qua gateway chính thức trên Kaggle.**

Đây là **bộ điều khiển phản hồi theo luật**, chưa phải mô hình học máy, RL hay PID đầy đủ. Các con số như ngưỡng 2 K và nhiệt độ 290 K là lựa chọn thử nghiệm ban đầu, chưa được tối ưu bằng tìm kiếm tham số.

Nếu mới vào nhóm, đọc phần nhập môn ở đầu trước, rồi mục 2–6 để hiểu cách làm, mục 7–8 để hiểu kết quả và hạn chế, cuối cùng mục 9–11 để chạy lại và tiếp tục.

## 2. Bài toán thực sự cần giải quyết

Mục tiêu là giữ người trong tòa nhà thoải mái, đồng thời giảm chi phí năng lượng và phát thải carbon. Làm phòng thật lạnh hoặc thật nóng không tự động tốt: phải so với dải nhiệt độ yêu cầu và chi phí để đạt được nó.

| Khái niệm | Hiểu trong dự án này |
| --- | --- |
| Zone | Một vùng/phòng có nhiệt độ và dải nhiệt độ yêu cầu riêng. |
| AHU | Cụm xử lý không khí, cấp gió cho nhiều zone. Một AHU dùng chung một nhiệt độ gió cấp cho các zone của nó. |
| VAV | Thiết bị ở từng zone, điều chỉnh lượng gió và sưởi lại gió trước khi đưa vào phòng. |
| Damper | Cửa gió. Mở lớn hơn thường cho phép nhiều gió đi vào zone hơn; lưu lượng thực còn phụ thuộc áp suất và mô phỏng thiết bị. |
| Reheat valve | Van nước nóng để sưởi lại gió tại zone. |
| Setpoint | Giá trị yêu cầu gửi cho thiết bị; không bảo đảm giá trị thực đo được bằng đúng yêu cầu. |
| Policy | Hàm nhận observation và trả action tại mỗi bước mô phỏng. |
| Regret/loss | Phần thiệt hại do chưa thoải mái, dùng năng lượng và phát thải. Nhỏ hơn là tốt hơn. |

Một bước mô phỏng là 5 phút. Action hiện tại làm thay đổi trạng thái sau đó; policy lại đọc trạng thái mới để ra action tiếp theo. Vì có phản hồi, một thay đổi nhỏ trong luật có thể tạo ra quỹ đạo nhiệt độ rất khác sau nhiều bước.

AHU trong mô phỏng này **chỉ làm lạnh**: nhiệt độ gió cấp thực bị giới hạn bởi nhiệt độ gió trộn và khả năng làm lạnh. Khi cần sưởi, VAV reheat và hệ nước nóng đảm nhiệm việc đó. Đặt gió cấp 305 K không có nghĩa AHU sẽ tự làm nóng gió lên 31,85°C.

## 3. Observation khác metadata và thông số cài đặt ở đâu?

| Thành phần | Có gì? | Policy dùng thế nào? |
| --- | --- | --- |
| Observation | Các giá trị tại bước hiện tại: nhiệt độ phòng, setpoint, trạng thái thiết bị, thời gian, ngoài trời, occupancy… | V1/V2 hiện chỉ đọc nhiệt độ zone và hai setpoint sưởi/lạnh của zone. |
| Building metadata | Tên và vị trí trường observation, zone thuộc AHU nào, vị trí action, hệ số chuẩn hóa… | Đọc lúc khởi tạo để biết phải lấy và ghi đúng phần tử trong vector. |
| Hằng số thiết kế | Ngưỡng 2 K, gió cấp 290 K ở V2, mức tuần hoàn 0,7… | Các lựa chọn của người viết policy; cần thí nghiệm để đánh giá hoặc tối ưu. |
| Action | Lệnh gửi ra sau khi xử lý observation | Bật/tắt thiết bị và đặt các giá trị điều khiển đã chuẩn hóa. |

**Không được coi mọi phần tử observation là số đo vật lý thô.** Hàm `_read` tra metadata theo từng loại phép đo, rồi khôi phục:

```text
giá trị vật lý = giá trị observation × sample_std + sample_mean
```

Ví dụ minh họa: nếu metadata của nhiệt độ có mean = 295 K, std = 5 K, observation bằng 0,63 thì nhiệt độ vật lý là 298,15 K = 25°C. Đây là ví dụ giải thích công thức, không phải khẳng định mọi scenario dùng các hệ số này. Trường không có hệ số chuẩn hóa được đọc nguyên giá trị.

Ngược lại, action phải chuyển từ đơn vị thiết bị sang miền chuẩn hóa bằng `_normalize`. Continuous action nằm trong `[-1, 1]`; discrete action là `0/1`. **Continuous bằng 0 thường là giữa khoảng điều khiển, không phải tắt.**

Nhờ metadata, policy không cần ghi cứng vị trí sensor hay số zone của một tòa nhà. Tuy nhiên, code vẫn giả định quy ước tên `room_N`, `VAV_N` và AHU có hậu tố số giống starter-kit hiện tại.

## 4. Phần thuật toán chung của V1 và V2

Code chính: [transfer_policy.py](../smart_buildings/baselines/transfer_policy.py).

### 4.1. Khởi tạo một lần cho mỗi tòa nhà

`__init__` lấy kích thước action, tạo bảng tên sensor → vị trí trong observation, sắp AHU theo hậu tố số và ghép zone với AHU/VAV tương ứng. Việc tìm sensor được làm một lần để tránh tìm lại ở từng bước.

Với `K` AHU và `V` zone:

```text
continuous_action: float32, số phần tử = 3K + 2 + 2V
discrete_action:   int32,   số phần tử = K + 1
```

### 4.2. Tính nhu cầu tại từng zone

Gọi `T` là nhiệt độ zone, `L` là setpoint sưởi và `U` là setpoint làm lạnh, đều đã đọc về đơn vị vật lý:

```text
heat = max(L - T, 0)
cool = max(T - U, 0)
damper = min(max(heat, cool) / 2, 1)
reheat = min(heat / 2, 1)
```

- Trong dải `[L, U]`: không yêu cầu sưởi/lạnh thêm.
- Lệch 1 K: yêu cầu 50% damper; nếu đang lạnh thì thêm 50% reheat.
- Lệch từ 2 K: yêu cầu tối đa theo luật này.

Chênh lệch 1 K bằng chênh lệch 1°C. Nhiệt độ tuyệt đối trong code dùng Kelvin.

Lý do dùng luật tỉ lệ: dễ hiểu và dễ kiểm tra; lệch ít thì can thiệp ít, lệch nhiều thì can thiệp mạnh. Ngưỡng 2 K là điểm xuất phát, không phải giá trị đã chứng minh tối ưu.

### 4.3. Gộp nhu cầu lên AHU và hệ nước nóng

| Thiết bị/lệnh | Luật hiện tại | Lý do thiết kế và giới hạn |
| --- | --- | --- |
| Bật AHU | Bật nếu có ít nhất một zone thuộc AHU cần sưởi hoặc lạnh. | Tránh chạy khi mọi zone trong dải; chưa có thời gian bật/tắt tối thiểu. |
| Áp suất gió AHU | `2000 × min(max(heating_need, cooling_need) / 2, 1)` Pa, với các nhu cầu là cực đại trong AHU. | Tăng khả năng cấp gió theo zone cần nhiều nhất; một zone có thể kéo cả AHU lên cao. |
| Nhiệt độ gió cấp | Khác nhau giữa V1/V2, xem mục 5. | Một giá trị dùng chung cho các zone thuộc AHU. |
| Tỉ lệ tuần hoàn | Yêu cầu 0,7. | Giữ lại nhiều gió hồi; chưa tận dụng gió ngoài trời mát để làm lạnh miễn phí. |
| Bật bơm nước nóng | Bật nếu bất kỳ zone nào cần sưởi. | Reheat cần nguồn nước nóng. |
| Nhiệt độ nước nóng | `310 + 40 × min(largest_heating_need / 2, 1)` K. | Tăng nhiệt độ nước theo zone lạnh nhất toàn tòa nhà. |
| Áp suất chênh bơm | Yêu cầu 20 nếu cần sưởi, ngược lại 0, theo đơn vị native của thiết bị. | Luật bật/tắt đơn giản; chưa điều chỉnh liên tục theo nhu cầu. |

Khi một AHU phục vụ cả zone nóng và zone lạnh, code ưu tiên làm lạnh gió cấp để xử lý zone nóng; zone lạnh dùng reheat cục bộ. Cách này khả thi với cấu trúc thiết bị, nhưng có thể tốn năng lượng do vừa làm lạnh vừa sưởi lại.

Simulator có giới hạn thông gió: damper không đóng hoàn toàn, và AHU đang chạy chịu mức áp suất tối thiểu. Vì vậy **lệnh yêu cầu tối thiểu không đồng nghĩa lưu lượng thực bằng 0**. Cần phân biệt command với sensor thực đo.

Ví dụ: zone có dải 21–24°C, hiện tại 26°C → `heat = 0`, `cool = 2`, damper yêu cầu 100%, reheat 0%. AHU của zone được bật và yêu cầu áp suất 2000 Pa. Nếu đây là nhu cầu làm lạnh lớn nhất của AHU, V1 yêu cầu gió 285 K còn V2 yêu cầu 290 K.

### 4.4. Chi tiết index dễ sửa nhầm

Trong metadata hiện tại:

- `temp_indices`: nhiệt độ gió cấp của các AHU.
- `recirculation_indices`: tỉ lệ tuần hoàn của các AHU.
- `zone_action_indices`: vị trí damper và reheat theo từng VAV.
- `water_indices[0]`: nhiệt độ nước cấp.
- `pressure_indices`: có cả áp suất gió AHU và áp suất chênh bơm; bơm ở `pressure_indices[-1]` theo thứ tự tạo hiện tại.

Đã đối chiếu với `get_action_indices` trong [evaluate.py](../smart_buildings/evaluate.py): việc dùng `pressure_indices[-1]` cho bơm là đúng với cấu trúc hiện tại. **Không đổi thành `water_indices[1]`**: danh sách water hiện chỉ có phần tử nhiệt độ. Nếu upstream đổi cách dựng metadata, phải kiểm tra lại giả định thứ tự này.

## 5. V1 và V2 khác nhau chính xác ở đâu?

Tên class và tên chạy không giống nhau:

| Phiên bản | Class trong code | Tên truyền vào `--policies` |
| --- | --- | --- |
| V1 | `TransferPolicyV1` | `transfer_v1` |
| V2 | `TransferPolicy` | `transfer` |

V1 kế thừa V2 và chỉ override `_supply_air_target`. Với `c` là nhu cầu làm lạnh lớn nhất của AHU:

```text
V1: c > 0 → 295 - 10 × min(c / 2, 1) K
V2: c > 0 → 290 K
Cả hai: c = 0 → 305 K
```

| Nhu cầu làm lạnh lớn nhất | V1 | V2 |
| --- | --- | --- |
| 0 K | 305 K (31,85°C) | 305 K (31,85°C) |
| 0,5 K | 292,5 K (19,35°C) | 290 K (16,85°C) |
| 1 K | 290 K (16,85°C) | 290 K (16,85°C) |
| 2 K trở lên | 285 K (11,85°C) | 290 K (16,85°C) |

**V2 không phải lúc nào cũng làm lạnh nhẹ hơn.** Với nhu cầu nhỏ hơn 1 K, V2 yêu cầu gió lạnh hơn V1; với nhu cầu lớn hơn 1 K, V2 yêu cầu gió ấm hơn V1.

### Vì sao thử thay đổi này?

Ở V1, khi zone nóng hơn, cả damper, áp suất và độ lạnh gió đều tăng. Nhiều tác động cùng tăng có thể khiến phản ứng quá mạnh, rồi tắt khi nhiệt độ quay về dải, tạo dao động. Đây là **giả thuyết thiết kế** cần đo, không phải nguyên nhân đã được chứng minh cho mọi lần dao động.

V2 giữ một biến ở mức cố định khi làm lạnh, để nhu cầu chủ yếu điều chỉnh qua damper và áp suất. Chọn 290 K là mức giữa dải 285–295 K của V1 để làm thí nghiệm ban đầu, chưa phải kết quả tối ưu tham số.

Giữ các luật còn lại giống nhau giúp kiểm tra ảnh hưởng của một thay đổi. Với **cùng observation**, hai bản chỉ khác action nhiệt độ gió cấp khi công thức cho kết quả khác nhau. Trong hai lần mô phỏng độc lập, nhiệt độ tương lai khác nhau sẽ làm các action khác cũng khác theo; không được nói toàn bộ chuỗi damper/áp suất luôn giống nhau.

## 6. Những việc đã thực hiện và cách kiểm chứng

| Việc | Bằng chứng trong dự án | Giới hạn |
| --- | --- | --- |
| Viết controller dùng metadata, chuẩn hóa input/output | [transfer_policy.py](../smart_buildings/baselines/transfer_policy.py) | Vẫn phụ thuộc quy ước tên và thứ tự thiết bị của starter-kit. |
| Cho evaluator gọi được hai bản | [evaluate.py](../smart_buildings/evaluate.py), `POLICY_MAP` | `transfer` là V2; cần chọn đúng tên khi so sánh. |
| Viết 9 unit test | [transfer_policy_test.py](../smart_buildings/baselines/transfer_policy_test.py) | Kiểm tra luật/contract, không chứng minh điểm tốt trên mọi tòa nhà. |
| Chạy so sánh 7 ngày và phân tích | [compare_transfer_versions.py](../compare_transfer_versions.py) | Một tòa nhà, hai scenario train. |
| Đóng gói V2 cho notebook | [build_submission.py](../build_submission.py), [notebook](../submission/transfer_v2.ipynb) | Cần kiểm tra thực tế trên Kaggle. |
| Kiểm tra bản đóng gói cục bộ khi chặn mạng ngoài | [validate_submission.py](../validate_submission.py), [báo cáo](../submission/local_validation.json) | Gateway dùng bản thay thế kiểm tra contract ở local, chưa chạy gateway chính thức. |

Unit test bao gồm sưởi, lạnh, trong dải, nhu cầu trái chiều, phản ứng tỉ lệ, nhiệt độ làm lạnh cố định của V2 và khác biệt V1/V2 với action index bị đổi thứ tự.

Bản đóng gói đã cho action khớp chính xác bản nguồn trong **84 lần so sánh**, gồm 72 bước mô phỏng và 12 probe cưỡng bức trạng thái trên ba tòa nhà có kích thước input/output khác nhau. Điều này chứng minh tính tương đương trong các kiểm tra đó; không phải phép đánh giá hiệu năng 30 ngày trên ba tòa nhà.

## 7. Kết quả đã đo: đọc thế nào cho đúng?

Nguồn số liệu: [comparison.csv](../results/policy_v2_7days/comparison.csv), được tạo bằng script so sánh. Mỗi rollout gồm **2016 bước = 7 ngày**, trên `building_train_1`, với `fairbanks_1` và `phoenix_5`. Các policy được đối chiếu cùng timestamp, occupancy và độ dài trước khi lập bảng.

### 7.1. Chỉ số tổng hợp

Trong bảng này: `mean loss = -total reward / 2016`. **Loss nhỏ hơn tốt hơn; total reward gần 0 hơn tốt hơn.**

| Scenario | Policy | Total reward | Mean loss | Chi phí năng lượng mô phỏng (USD) | Carbon (kg) |
| --- | --- | ---: | ---: | ---: | ---: |
| Fairbanks | V1 | -725,887 | 0,360063 | 6962,56 | 24165,11 |
| Fairbanks | V2 | -725,887 | 0,360063 | 6962,56 | 24165,11 |
| Fairbanks | pid_water | -763,390 | 0,378666 | 7047,61 | 24318,24 |
| Phoenix | V1 | -341,726 | 0,169507 | 3905,83 | 4247,18 |
| Phoenix | V2 | -128,317 | 0,063649 | 1765,56 | 1032,57 |
| Phoenix | pid_water | -243,245 | 0,120657 | 2545,00 | 2030,30 |

Tại Phoenix, V2 giảm mean loss **62,45%** và chi phí năng lượng **54,80%** so với V1 trong lần thử này. Tại Fairbanks, hai bản bằng nhau. Kết quả bằng nhau ở một kịch bản lạnh không bảo đảm hai bản sẽ bằng nhau trong mọi điều kiện lạnh.

### 7.2. Loss xấu đến từ đâu?

Các cột dưới đây là **tổng thành phần loss đã chuẩn hóa và nhân trọng số**, không phải nhiệt độ, USD hay kg. Tổng ba cột bằng `-total reward`, sai khác nhỏ do làm tròn.

| Scenario | Policy | Comfort loss | Energy loss | Carbon loss |
| --- | --- | ---: | ---: | ---: |
| Fairbanks | V1/V2 | 197,842 | 204,764 | 323,280 |
| Fairbanks | pid_water | 231,340 | 206,793 | 325,258 |
| Phoenix | V1 | 166,944 | 118,306 | 56,476 |
| Phoenix | V2 | 60,444 | 54,118 | 13,755 |
| Phoenix | pid_water | 138,788 | 77,448 | 27,009 |

V2 ở Phoenix giảm cả ba thành phần trong phép thử này. Vì vậy kết quả không chỉ đến từ tiết kiệm năng lượng bằng cách hy sinh comfort.

### 7.3. Có ổn định hơn không?

| Scenario | Policy | Trung bình độ đổi nhiệt độ giữa hai bước (K) | Tổng lần bật/tắt AHU |
| --- | --- | ---: | ---: |
| Fairbanks | V1/V2 | 0,428 | 152 |
| Fairbanks | pid_water | 0,356 | 673 |
| Phoenix | V1 | 1,598 | 1330 |
| Phoenix | V2 | 0,743 | 2261 |
| Phoenix | pid_water | 1,286 | 2858 |

Độ đổi nhiệt độ là trung bình `abs(T[t] - T[t-1])` trên các zone và bước, không phải sai số so với setpoint. Số bật/tắt cộng trên các AHU, không phải số lần của một máy.

Ở Phoenix, độ đổi nhiệt độ trung bình giảm **53,49%**, nhưng số bật/tắt tăng từ 1330 lên 2261. Có thể nói nhiệt độ biến động ít hơn theo chỉ số đã đo; **chưa thể nói đã giải quyết việc bật/tắt liên tục**. V2 vẫn còn dao động đáng quan tâm.

### 7.4. Những điều không được suy ra từ bảng này

- Đây là chẩn đoán 7 ngày, **không phải điểm leaderboard chính thức** và chưa đủ 30 scenario train.
- Không so total reward của rollout 48 giờ với rollout 7 ngày hoặc 30 ngày để kết luận bản nào tốt hơn.
- Những lần thử ngắn trước đây có rất ít bước có người; `all_off` có thể trông tốt vì bỏ qua giai đoạn cần comfort. Trong thử nghiệm 7 ngày, Fairbanks có 624 bước có occupancy > 0, Phoenix có 779 bước; đây là số bước, không phải số người.
- Nhiệt độ trung bình toàn tòa nhà có thể che zone quá nóng/quá lạnh. Phải xem từng zone và dải setpoint, đặc biệt trong giờ có người.
- Chi phí USD và carbon là kết quả mô phỏng theo dữ liệu/cấu hình bài thi, không phải dự báo hóa đơn của tòa nhà thực.

## 8. Điểm yếu và rủi ro của hai bản hiện tại

1. **Chỉ phản ứng sau khi lệch dải.** Chưa làm nóng/lạnh trước giờ làm việc. Dù observation có cờ lịch và occupancy, policy chưa đọc trực tiếp; chỉ phản ứng gián tiếp khi setpoint hiện tại thay đổi.
2. **Chưa có hysteresis hoặc thời gian chạy tối thiểu.** Chạm lại dải là có thể tắt, lệch nhẹ lại bật. Đây là hướng cần kiểm tra từ số bật/tắt lớn.
3. **Lấy nhu cầu cực đại.** Một zone lệch nhiều có thể khiến quạt AHU hoặc nước nóng toàn tòa nhà chạy mạnh; chưa cân nhắc số người, diện tích, hay phân bố nhu cầu giữa các zone.
4. **Các actuator tương tác.** Damper và áp suất cùng thay đổi; V1 còn thay đổi độ lạnh. Chưa có điều khiển lưu lượng thực hay mô hình quán tính nhiệt để phối hợp các tác động.
5. **Có thể vừa làm lạnh vừa reheat.** Cần cho zone có nhu cầu trái chiều nhưng có thể tốn năng lượng; chưa tối ưu sự đánh đổi này.
6. **Tỉ lệ tuần hoàn cố định.** Chưa có economizer dựa trên nhiệt độ gió ngoài/gió hồi; chưa đánh giá lợi ích thông gió và năng lượng theo điều kiện thực tế.
7. **Nước nóng điều khiển đơn giản.** Nhiệt độ tăng theo zone lạnh nhất, còn áp suất bơm chỉ dùng hai mức; có thể quá mạnh hoặc không phù hợp một số cấu hình.
8. **Tham số chưa được kiểm định khả năng chuyển sang tòa nhà mới.** Hai scenario trên cùng tòa nhà không đủ chứng minh tổng quát hóa. V2 cũng chưa chắc có nhiệt độ 290 K tốt nhất.
9. **Chưa có cơ chế dự phòng sensor lỗi.** Code báo lỗi với số đo không hữu hạn hoặc dải setpoint sai; đây là kiểm tra hợp lệ, chưa phải chiến lược tiếp tục điều khiển khi thiếu sensor.
10. **Chưa chứng minh giới hạn runtime đầu-cuối.** Trong evaluator hiện tại, timer `seconds_per_step` bắt đầu sau `get_action` và validation, nên không đo đầy đủ thời gian policy. Không dùng riêng số này để kết luận đáp ứng giới hạn cuộc thi.

V1/V2 không dùng ID tòa nhà hay nhãn thời tiết để chọn luật. Không nên thêm nhánh kiểu “nếu Phoenix thì…” để cải thiện tập train; cần dựa vào sensor và metadata có ý nghĩa vật lý.

## 9. Các file nhóm cần biết

| File | Khi nào đọc/sửa? |
| --- | --- |
| [transfer_policy.py](../smart_buildings/baselines/transfer_policy.py) | Hiểu thuật toán, tham số, chuẩn hóa và điểm khác V1/V2. |
| [transfer_policy_test.py](../smart_buildings/baselines/transfer_policy_test.py) | Kiểm tra thay đổi có phá luật hoặc contract action không. |
| [evaluate.py](../smart_buildings/evaluate.py) | Chọn policy/scenario, tạo metadata, chạy mô phỏng và lưu log. |
| [compare_transfer_versions.py](../compare_transfer_versions.py) | So sánh cùng horizon, tách loss, đo biến động nhiệt độ và bật/tắt. Hiện script cố định ba tên `transfer_v1`, `transfer`, `pid_water`. |
| [score_leaderboard.py](../score_leaderboard.py) | Chấm kết quả local đủ horizon, đối chiếu baseline có sẵn. |
| [baseline_returns.json](../baseline_returns.json) | Kết quả bốn baseline được starter-kit cung cấp, đủ 30 scenario × 8640 bước. |
| [build_submission.py](../build_submission.py) | Sinh notebook V2 và manifest từ code nguồn. |
| [validate_submission.py](../validate_submission.py) | Kiểm tra đóng gói, hash, interface và action tương đương ở local. |
| [submission/README.md](../submission/README.md) | Hướng dẫn dùng bản đóng gói. |

**Lưu ý kế thừa:** V1 đang dùng chung phần lớn code với V2. Sửa luật chung trong `TransferPolicy` sẽ làm V1 thay đổi theo. Trước khi phát triển V3, cần lưu mốc code/kết quả rõ ràng để bản tham chiếu V1/V2 không âm thầm thay đổi. Việc tách mốc này chưa được làm trong tài liệu này.

## 10. Chạy lại như thế nào?

Các lệnh dưới đây dùng PowerShell tại thư mục gốc repo, với môi trường `.venv` đã được chuẩn bị trên máy hiện tại. Máy thành viên khác cần cài môi trường theo [README](../README.md) trước.

### Kiểm tra luật điều khiển

```powershell
& ./.venv/Scripts/python.exe -m unittest smart_buildings.baselines.transfer_policy_test -v
```

### Tái hiện phép so sánh 7 ngày

Dùng thư mục kết quả mới để tránh ghi đè hoặc trộn với lần thử trước:

```powershell
& ./.venv/Scripts/python.exe -m smart_buildings.evaluate --policies transfer_v1 transfer pid_water --buildings building_train_1 --weathers fairbanks_1 phoenix_5 --steps 2016 --results-dir results/reproduce_v1_v2_7days
& ./.venv/Scripts/python.exe compare_transfer_versions.py results/reproduce_v1_v2_7days --steps 2016
```

Script so sánh sinh bảng CSV/JSON, biểu đồ và hash mã nguồn. Trong từng thư mục scenario/policy, xem:

- `summary.json`: tổng reward và thông tin rollout.
- `timeseries.csv`: nhiệt độ từng zone, occupancy, reward theo thời gian.
- `reward_components.csv`: thành phần comfort/energy/carbon và chi phí.
- `ahu_log.csv`: dữ liệu AHU, ngoài trời và lệnh chạy.

Thư mục `results/` đang bị git bỏ qua. Vì vậy bạn cùng nhóm có thể chưa có các link kết quả local trong tài liệu này; các bảng trên giữ lại số liệu chính, còn log/biểu đồ phải được chia sẻ riêng hoặc chạy lại. Khi chia sẻ cần kèm commit/hash code và cấu hình chạy.

### Đánh giá đủ tập train trước khi kết luận

Đây là bước cần làm tiếp, **không phải kết quả đã hoàn tất**:

```powershell
& ./.venv/Scripts/python.exe -m smart_buildings.evaluate --policies transfer_v1 transfer --results-dir results/full_v1_v2
& ./.venv/Scripts/python.exe score_leaderboard.py results/full_v1_v2 --policy transfer_v1 --expect 30
& ./.venv/Scripts/python.exe score_leaderboard.py results/full_v1_v2 --policy transfer --expect 30
```

Mặc định là 8640 bước = 30 ngày. Script chấm local dùng trung bình trên scenario của `abs(total_reward / 8640)`; nhỏ hơn tốt hơn. Bốn baseline chuẩn đã có kết quả đi kèm repo nên không phải chạy lại chỉ để có mốc tổng hợp. `all_off` không nằm trong bốn baseline tham chiếu đó.

Không dùng báo cáo 2016 bước như thể là điểm đủ 8640 bước. Điểm chính thức còn phụ thuộc tập đánh giá ẩn và hệ thống Kaggle.

### Bản notebook đang ở trạng thái nào?

[Notebook V2](../submission/transfer_v2.ipynb) đã có policy và adapter để gọi hệ thống đánh giá. Kiểm tra local đã qua, nhưng báo cáo hiện ghi `kaggle_execution_verified = false`. Phần còn lại là chạy notebook với dữ liệu và gateway chính thức trên Kaggle, đọc lỗi/log nếu có và xác nhận output hợp lệ. Chưa thể ghi “đã nộp thành công”.

Nếu code policy thay đổi, cần sinh lại bản đóng gói và kiểm tra lại theo [hướng dẫn submission](../submission/README.md); không giả định notebook cũ tự cập nhật theo file nguồn.

## 11. Hướng đi tiếp: từ dễ đến khó

Thứ tự đề xuất cho nhóm:

1. **Giữ mốc V1/V2 và đo đủ tập train.** Ghi rõ code, scenario, horizon, kết quả, thời gian; tận dụng số liệu có sẵn để tránh chạy lại vô ích.
2. **Khoanh nơi mất điểm.** Xem zone lệch dải khi có người, đỉnh nhu cầu và số bật/tắt; phân biệt thiếu công suất, phản ứng trễ và dao động. Log hiện tại có nhiệt độ từng zone, nhưng không tự phân bổ chính xác energy/carbon cho từng zone.
3. **Thử từng cải tiến riêng.** Ví dụ hysteresis/thời gian chạy tối thiểu, chuẩn bị trước giờ có người, economizer hoặc tách cách xử lý nóng/lạnh. Mỗi thử nghiệm chỉ đổi một ý tưởng và so với cùng mốc.
4. **Tối ưu ít tham số trước.** Bắt đầu với ngưỡng nhu cầu và nhiệt độ gió; giữ một tòa nhà hoặc nhóm thời tiết làm validation trước khi chọn tham số. Báo cả kết quả validation, không chỉ train.
5. **Kiểm tra đóng gói và runtime thực.** Xác nhận chạy trên Kaggle với cấu hình yêu cầu, rồi mới coi khâu triển khai là hoàn tất.
6. **Chỉ tăng độ phức tạp khi có bằng chứng cần thiết.** PID có trạng thái, mô hình dự đoán hoặc RL là hướng sau; trước hết cần chỉ ra luật hiện tại thất bại ở đâu và cách mới giải quyết được gì.

Mỗi thành viên có thể ghi một thí nghiệm theo mẫu sau trong trao đổi/PR:

```text
Giả thuyết: vấn đề nào đang gây mất điểm?
Thay đổi: một luật/tham số nào được đổi, vì sao?
Mốc so sánh: phiên bản và hash/commit nào?
Cấu hình: tòa nhà, thời tiết, số bước, seed nếu có.
Kết quả: total/mean loss, comfort, energy, carbon, bật/tắt, runtime.
Đánh đổi: tốt hơn ở đâu, xấu hơn ở đâu?
Quyết định: giữ, bỏ hay cần thử thêm? Dựa vào số liệu nào?
```

Mục tiêu của cách làm này là để mọi thành viên có thể đọc lại và giải thích được một thay đổi, thay vì chỉ biết bản mới có một con số điểm khác.

## 12. Thống kê các file đã thêm/sửa từ đầu quá trình làm việc

Phạm vi: các thay đổi của quá trình xây dựng V1, V2, chạy thử, đóng gói và viết tài liệu trong cuộc trò chuyện này, đối chiếu trạng thái working tree ngày 25/11/2026 với bản starter-kit trong Git. Đây là bản bàn giao theo phần việc; chưa có chuỗi commit riêng để gắn từng thay đổi với một commit.

Hiện có **3 file có sẵn được sửa và 35 file mới** thuộc code, bộ kiểm tra, cấu hình thí nghiệm, tài liệu và bản đóng gói. Ngoài ra còn có kết quả chạy và môi trường cài đặt do công cụ sinh ra, thống kê riêng phía dưới. Các file kết quả rollout không được tính vào con số 35; bốn đầu ra đóng gói mỗi bản V3/V4 có tính như các đầu ra V2. Các bổ sung được ghi ở cuối bảng 12.2 và giải thích trong mục 13–16 cùng tài liệu V3/V4/V5.

### 12.1. File có sẵn trong starter-kit đã được sửa

| File | Thuộc phần việc | Đã sửa ở phần nào? | Vì sao cần sửa? |
| --- | --- | --- | --- |
| [smart_buildings/baselines/transfer_policy.py](../smart_buildings/baselines/transfer_policy.py) | Xây dựng V1 → V2 | Thay policy mẫu trả action bằng 0 bằng bộ điều khiển tỉ lệ: khởi tạo bảng sensor/metadata, đọc và chuẩn hóa, điều khiển zone/AHU/nước nóng. Hiện `TransferPolicy` là V2; thêm `TransferPolicyV1` ở cuối để giữ công thức nhiệt độ gió của V1. | Có policy thực sự để vận hành và giữ hai luật làm lạnh nhằm so sánh. V1/V2 nằm chung một file, không có hai file policy nguồn độc lập. |
| [smart_buildings/evaluate.py](../smart_buildings/evaluate.py) | Cho chạy so sánh hai bản | Bổ sung import `TransferPolicyV1`, thêm khóa `transfer_v1` vào `POLICY_MAP` và cập nhật chú thích mô tả hai bản. | Gọi được V1 bằng `--policies transfer_v1`, V2 bằng `--policies transfer`. Không viết lại vòng mô phỏng hay hàm tính reward. |
| [README.md](../README.md) | Hướng dẫn chạy và bàn giao | Cập nhật phần Quickstart mô tả controller hiện tại; thêm lệnh thử V1/V2 trong cửa sổ 7 ngày và cảnh báo khác horizon; thêm mục Team documentation dẫn tới tài liệu tiếng Việt này. | Người đọc biết bản local đã khác policy mẫu ban đầu, chọn đúng phiên bản và tìm được hướng dẫn nhóm. |

Các mục 4–5 của tài liệu giải thích chi tiết thay đổi policy; mục 7 là kết quả; mục 10 là lệnh chạy.

### 12.2. File mới do nhóm tạo

| File mới | Thuộc phần việc | Nội dung và mục đích | Khi nào cần dùng? |
| --- | --- | --- | --- |
| [smart_buildings/baselines/transfer_policy_test.py](../smart_buildings/baselines/transfer_policy_test.py) | Kiểm tra V1/V2 | 9 unit test cho các trạng thái sưởi/lạnh/trong dải, nhu cầu trái chiều, phản ứng tỉ lệ, nhiệt độ gió cố định của V2 và khác biệt với V1. | Sau khi sửa controller để kiểm tra luật và cấu trúc action. |
| [compare_transfer_versions.py](../compare_transfer_versions.py) | Phân tích thử nghiệm V2 | Đọc kết quả V1/V2/`pid_water`, kiểm tra cùng độ dài/timestamp/occupancy, tách loss, tính chi phí/carbon, biến động nhiệt độ và bật/tắt; xuất bảng, biểu đồ, hash nguồn. | Sau khi chạy evaluator cho đủ ba policy trên cùng scenario/horizon. |
| [build_submission.py](../build_submission.py) | Đóng gói V2/V3/V4 | Chọn `--version v3` hoặc `v4` để xuất riêng; V4 nhúng đúng lớp chỉ áp suất và hằng số từ nguồn. | Chuẩn bị notebook, giữ bản đóng gói cũ. |
| [validate_submission.py](../validate_submission.py) | Kiểm tra bản đóng gói | Chọn V2/V3/V4, kiểm hash, compile, contract adapter, action tương đương và đo riêng thời gian action/Bang-Bang cùng observation; chặn mạng ngoài. | Sau khi build, trước khi thử trên Kaggle. Không thay thế chạy gateway chính thức. |
| [submission/policy_v2.py](../submission/policy_v2.py) | Đầu ra đóng gói | Bản V2 độc lập được sinh từ nguồn để kiểm tra/đóng gói. | Đọc bản được xuất hoặc kiểm tra tương đương. Sửa nguồn rồi build lại thay vì coi đây là nguồn chính. |
| [submission/transfer_v2.ipynb](../submission/transfer_v2.ipynb) | Đầu ra đóng gói | Notebook có phần thiết lập đường dẫn dữ liệu, code V2 được nhúng, adapter kế thừa interface policy của gateway và cell gọi chạy. | Nhập vào Kaggle để kiểm tra thực tế với dữ liệu/gateway chính thức. |
| [submission/manifest.json](../submission/manifest.json) | Truy xuất phiên bản đóng gói | Ghi hash code nguồn, policy nhúng, notebook; phiên bản Python/dependency và trạng thái xác nhận Kaggle lúc build. | Xác định bản notebook được sinh từ code nào. Không tự cập nhật nếu chỉ sửa nguồn. |
| [submission/local_validation.json](../submission/local_validation.json) | Bằng chứng kiểm tra đóng gói | Báo cáo ba scenario kiểm tra, kích thước input/output, số so sánh action và các trạng thái gateway/Kaggle chưa được xác nhận. | Đọc phạm vi đã kiểm tra và phần còn thiếu. Đây là báo cáo sinh ra, không phải code điều khiển. |
| [submission/README.md](../submission/README.md) | Hướng dẫn đóng gói | Cách build, kiểm tra local, dùng notebook và giới hạn của kiểm tra hiện tại. | Thành viên phụ trách chuẩn bị/chạy bản Kaggle đọc trước. |
| [docs/transfer-policy-v1-v2.md](transfer-policy-v1-v2.md) | Tài liệu nhóm | Chính tài liệu này: bài toán nhập môn, V1/V2, lý do thiết kế, kết quả, hạn chế, cách chạy, bước tiếp theo và danh sách thay đổi. | Thành viên mới đọc để nắm dự án; cập nhật khi có thay đổi đã được kiểm chứng. |
| [evaluate_transfer_suite.py](../evaluate_transfer_suite.py) | Bước 3: đánh giá đủ tập train | Chạy V1/V2 trong process riêng, lưu tiến độ và mốc nguồn; bỏ qua rollout đã hoàn tất khi chạy tiếp; xuất báo cáo scenario và chẩn đoán comfort từng zone. | Đánh giá 60 rollout đầy đủ hoặc chạy smoke test để kiểm tra công cụ; xem mục 13. |
| [finish_building2.py](../finish_building2.py) | Thu hẹp đợt đánh giá ngày 26/11 | Sau khi chặn supervisor cũ, chờ các worker hiện tại hoàn tất building 2 rồi tổng hợp 20 rollout, đối chiếu baseline và comfort từng zone. Không sinh rollout hoặc sửa policy. | Theo dõi hai lượt Singapore còn dở và tự tạo báo cáo khi đủ dữ liệu. |
| [docs/transfer-policy-building1-2-results.md](transfer-policy-building1-2-results.md) | Kết quả hai tòa nhà và mốc Kaggle | Báo cáo riêng, ngắn hơn việc chèn toàn bộ số liệu vào hướng dẫn này; ban đầu ghi trạng thái chờ, được công cụ cập nhật khi đủ 20 lượt. | Đọc kết quả trước khi chọn cải tiến tiếp theo. |
| [experiments/evaluation_split.json](../experiments/evaluation_split.json) | Bước 6: chia tập | Cố định nhóm building phát triển/validation/kiểm tra cuối, scenario sàng lọc, số bước và quy tắc tái dùng đối chứng. | Tra cứu trước khi thiết kế V3 và chọn tham số; chưa được các runner cũ tự động cưỡng chế. |
| [analyze_heating_diagnostics.py](../analyze_heating_diagnostics.py) | Chẩn đoán Fairbanks | Đọc log V2, lấy đúng mapping/lịch từ môi trường rồi phân tích lệch lạnh/nóng, bật AHU và thành phần loss. Không step simulator. | Tái lập phần phân tích từ dữ liệu đã có. |
| [docs/heating-diagnostics.md](heating-diagnostics.md) | Kết quả bước 6 và chẩn đoán | Bản ngắn về chia tập, bằng chứng và giới hạn trước khi chọn V3. | Đọc thay vì chèn toàn bộ bảng chẩn đoán vào hướng dẫn này. |
| [trace_heating.py](../trace_heating.py) | Đo chẩn đoán ngắn với V2 | Quan sát giá trị thật tại coil/solver: gió, van, áp suất, nước và nhiệt reheat; đối chiếu từng bước với V2 đã lưu. | Phân biệt giới hạn thiết bị và phối hợp điều khiển trước khi chọn V3; mặc định 720 bước, ngân sách vòng chạy 300 giây. |
| [docs/heating-trace.md](heating-trace.md) | Kết luận đo chẩn đoán ngắn | Phạm vi đo, các biến vật lý đã quan sát, giới hạn kết luận và một thay đổi được chọn để thử cho V3. | Đọc trước khi triển khai V3; không coi giả thuyết là kết quả cải thiện đã được chứng minh. |

| [smart_buildings/baselines/transfer_policy_v3.py](../smart_buildings/baselines/transfer_policy_v3.py) | Thử V3 | Giảm riêng cửa gió khi sưởi còn 0.5 lần V2; giữ nguồn V1/V2. | Sàng lọc bằng khóa `transfer_v3`, chưa thay bản nộp. |
| [screen_policy.py](../screen_policy.py) | Sàng lọc ngắn | Chạy từng case development có giới hạn, lưu tiến độ/runtime/hash và so với tiền tố V2 đã có. | Mỗi thử nghiệm dùng thư mục mới; không tự chạy validation hay toàn bộ train. |
| [docs/transfer-policy-v3.md](transfer-policy-v3.md) | Ghi nhận V3 | Giả thuyết, thay đổi duy nhất, cách kiểm tra, kết quả và bước sau. | Theo dõi V3 mà không kéo dài hướng dẫn V1/V2. |

| [submission/v3/transfer_v3.ipynb](../submission/v3/transfer_v3.ipynb) | Notebook V3 | Nhúng nguồn V2/V3 và adapter gọi đúng V3; giữ notebook V2 dự phòng. | Import lên Kaggle để chạy gateway. |
| [submission/v3/policy_v3.py](../submission/v3/policy_v3.py) | Policy nhúng V3 | Đầu ra độc lập chứa lớp nền V2 và V3, không import dự án local. | Đối chiếu đóng gói; sửa nguồn rồi build lại. |
| [submission/v3/manifest.json](../submission/v3/manifest.json) | Mốc đóng gói V3 | Hash cả hai nguồn, embedded/notebook và phụ thuộc; chưa xác minh Kaggle. | Xác định đúng phiên bản được nộp. |
| [submission/v3/local_validation.json](../submission/v3/local_validation.json) | Bằng chứng local V3 | 84 so sánh action chính xác, 72 bước simulator trên ba layout, shape/dtype/bounds và runtime action. | Đọc phạm vi đã kiểm tra trước khi chạy Kaggle. |

| [smart_buildings/baselines/transfer_policy_v4.py](../smart_buildings/baselines/transfer_policy_v4.py) | Nhóm AHU V4 | Kế thừa V3, thử hysteresis, giữ trạng thái và áp suất gió theo damper. | Sàng lọc ứng viên bằng khóa `transfer_v4`; chưa thay bản nộp. |
| [docs/transfer-policy-v4.md](transfer-policy-v4.md) | Tài liệu V4 | Luật, lý do, rủi ro và kết quả nhóm cải tiến AHU. | Đọc trạng thái và quyết định giữ/bỏ V4. |

| [submission/v4/transfer_v4.ipynb](../submission/v4/transfer_v4.ipynb) | Notebook V4 được chọn | Nhúng V2 + V3 + bản chỉ áp suất, adapter và gateway launch. | File import lên Kaggle; chưa xác nhận gateway/điểm chính thức. |
| [submission/v4/policy_v4.py](../submission/v4/policy_v4.py) | Policy nhúng V4 | Bản độc lập sinh từ nguồn, không có hysteresis/dwell. | Đối chiếu đóng gói; sửa nguồn rồi build lại. |
| [submission/v4/manifest.json](../submission/v4/manifest.json) | Mốc đóng gói V4 | Variant, hash ba nguồn, policy/notebook và dependency. | Nhận diện đúng phiên bản nộp. |
| [submission/v4/local_validation.json](../submission/v4/local_validation.json) | Bằng chứng local V4 | 84 so sánh action, 72 bước simulator trên ba layout, offline và runtime lời gọi so với Bang-Bang. | Xem bằng chứng và giới hạn; không phải chứng nhận gateway/runtime Kaggle. |

| [analyze_v5_opportunities.py](../analyze_v5_opportunities.py) | Phân tích trước V5 | Đọc hai log development V4, chia phase/loss, kiểm observation/metadata và lưu audit; không step simulator. | Tái lập bằng chứng thiết kế V5. |
| [docs/transfer-policy-v5.md](transfer-policy-v5.md) | Thiết kế và kết quả V5 | Bằng chứng, nhóm thay đổi và kết quả sàng lọc; Phoenix regression nên chưa chọn. | Xem quyết định trước lần thử tiếp. |
| [smart_buildings/baselines/transfer_policy_v5.py](../smart_buildings/baselines/transfer_policy_v5.py) | Policy V5 gộp nhóm | Siết dải comfort, preheat, eco và phục hồi lạnh; fallback V4. | Thí nghiệm bằng khóa `transfer_v5`; chưa đóng gói/nộp. |
| [search_v5_parameters.py](../search_v5_parameters.py) | Tìm kiếm tham số hữu hạn | 8 cấu hình JSON dùng chung class `transfer_v5_tuned`; runner ngắn lưu cấu hình/hash, so cache V4, tối đa hai ứng viên xác nhận dài. | Xem tiến độ/kết quả trong `results/v5_parameter_search`; không tự chạy validation hoặc đóng gói. |

Trong bảng trên, các đầu ra submission được sinh/cập nhật bằng script hoặc quá trình kiểm tra; không phải tất cả file đều được viết tay độc lập. Bộ kiểm tra hiện có 37 test (11 V1–V3, 5 V4, 3 tách nhóm, 15 V5 trước tuning và 3 kiểm tra cấu hình tuning). Runner ngắn hỗ trợ cache V3/V4, cấu hình JSON, đếm đổi trạng thái AHU và so tập con case đã chốt. V3/V4 đã được người dùng báo điểm Kaggle; V5 chưa đóng gói. Chi tiết trong tài liệu từng phiên bản.

### 12.3. File/thư mục kết quả đã sinh khi chạy thử

Các đường dẫn dưới đây là dữ liệu local. Chúng đang bị Git bỏ qua, nên thành viên clone repo có thể không có sẵn.

| Thư mục hoặc file | Sinh ở phần việc nào? | Chứa gì, dùng để làm gì? |
| --- | --- | --- |
| [results/policy_demo/](../results/policy_demo/) | Thử V1 ban đầu trong cửa sổ ngắn | Log các rollout chẩn đoán và bảng/biểu đồ tổng hợp. Dùng hiểu hành vi ban đầu; không so trực tiếp tổng reward với lần chạy 7 ngày. |
| [results/policy_v2_7days/](../results/policy_v2_7days/) | So V1, V2, `pid_water` trong 7 ngày | Log trên `building_train_1` với Fairbanks/Phoenix; là nguồn các bảng số liệu ở mục 7. |
| [comparison.csv](../results/policy_v2_7days/comparison.csv), [comparison.json](../results/policy_v2_7days/comparison.json) | Phân tích kết quả 7 ngày | Bảng chỉ số của từng scenario/policy, thuận tiện đọc hoặc xử lý tiếp. |
| [changes.json](../results/policy_v2_7days/changes.json) | Phân tích kết quả 7 ngày | Phần trăm thay đổi V2 so với V1 theo các chỉ số được script tính. |
| [comparison.png](../results/policy_v2_7days/comparison.png) | Phân tích kết quả 7 ngày | Biểu đồ đối chiếu các rollout. |
| [source_hashes.json](../results/policy_v2_7days/source_hashes.json) | Ghi nguồn khi phân tích | Hash các file nguồn tại thời điểm chạy script so sánh. Nếu sửa code sau rollout rồi mới phân tích, hash này không tự chứng minh code lúc rollout; cần lưu mốc ngay khi chạy. |

Trong từng thư mục con `building/weather/policy`, evaluator có sẵn sinh các loại file sau: `summary.json`, `timeseries.csv`, `reward_components.csv`, `ahu_log.csv`, `overview.png`, `rewards.png`, `ahu.png`. Nhóm đã **chạy công cụ để tạo đầu ra**, không viết mới bảy loại công cụ mô phỏng tương ứng. Các tên ở đây mô tả mẫu file lặp lại ở nhiều scenario, không phải bảy file duy nhất.

### 12.4. Cài đặt môi trường, không phải phần thuật toán

- Đã chuẩn bị môi trường Python và cài dependency để chạy local. [.venv/](../.venv/) là môi trường chạy, không phải mã nguồn cần đưa vào Git.
- Các file cache, bytecode và thông tin gói cài đặt có thể được công cụ sinh ra; không coi chúng là phần triển khai V1/V2 cần bàn giao.
- File khóa dependency [uv.lock](../uv.lock) từng bị công cụ cài đặt cập nhật và đã được khôi phục về bản Git; hiện không tính là thay đổi của nhóm. [pyproject.toml](../pyproject.toml) cũng không có thay đổi trong working tree được đối chiếu.

### 12.5. Những file đã đọc/dùng nhưng không phải nhóm viết mới

Các baseline [all_off.py](../smart_buildings/baselines/all_off.py), [bang_bang.py](../smart_buildings/baselines/bang_bang.py), [fixed_setpoint.py](../smart_buildings/baselines/fixed_setpoint.py), [pid.py](../smart_buildings/baselines/pid.py) và [pid_plus.py](../smart_buildings/baselines/pid_plus.py) là code có sẵn. Việc đọc hoặc chạy chúng không đồng nghĩa đã sửa chúng.

[score_leaderboard.py](../score_leaderboard.py), [baseline_returns.json](../baseline_returns.json), [hàm reward](../smart_buildings/smart_control/reward/setpoint_energy_carbon_regret.py), simulator, định nghĩa building, weather và training scenario cũng là thành phần có sẵn được sử dụng/đối chiếu. Chưa thay đổi hàm chấm điểm hoặc vật lý mô phỏng để làm điểm policy tốt hơn.

Các notebook/output được đính kèm trong hội thoại là snapshot chỉ đọc, không phải file đã chỉnh sửa trực tiếp. Bản notebook được nhóm sinh trong repo là [submission/transfer_v2.ipynb](../submission/transfer_v2.ipynb). Chưa xác nhận chạy/nộp thành công trên Kaggle, chưa triển khai V3 và chưa hoàn tất sweep V1/V2 đủ 30 scenario.

Để kiểm tra bảng bàn giao này trong các lần làm việc sau, dùng `git status --short` để thấy file mới/sửa và `git diff` để xem thay đổi so với bản Git. Với đầu ra đang bị ignore, cần kiểm tra thêm thư mục kết quả; Git không liệt kê chúng trong trạng thái thông thường.

## 13. Nhật ký bước 3: đo V1 và V2 trên toàn bộ train

**Bắt đầu ngày 25/11/2026.** Phạm vi là hai policy đã có, không thêm V3 và không thay đổi luật điều khiển. Cần 30 scenario × 2 policy × 8640 bước = **518.400 bước mô phỏng**. Thử nghiệm ngắn trước đây không được tính thay cho rollout đủ 30 ngày.

### Công cụ mới và lý do thêm

[evaluate_transfer_suite.py](../evaluate_transfer_suite.py) tái sử dụng hàm nạp môi trường, khởi tạo policy, kiểm tra action, tracker và lưu dữ liệu của evaluator hiện có. Công cụ bổ sung:

- Mỗi rollout chạy trong process riêng để tách trạng thái Gin và bộ sinh ngẫu nhiên; mặc định tối đa hai rollout cùng lúc.
- Lưu hash code Python, cấu hình scenario, phiên bản Python và dependency **trước khi chạy**. Không trộn kết quả khi nguồn, cấu hình hoặc horizon đã đổi. Dữ liệu weather/building cũng phải được giữ nguyên trong thời gian chạy; manifest hiện không hash toàn bộ dữ liệu đầu vào đó.
- Lưu tiến độ định kỳ và log từng rollout. Đánh dấu hoàn tất sau khi đủ số bước và lưu đủ dữ liệu. Nếu ngắt giữa chừng, lần sau bỏ qua rollout đã hoàn tất; **rollout đang dở phải chạy lại từ đầu**, chưa có checkpoint trạng thái simulator.
- Đo riêng thời gian policy + validation, thời gian tracker step và thời gian toàn lượt. Đây vẫn là phép đo local, chưa chứng minh runtime tương đối với Bang-Bang hoặc runtime Kaggle.
- Cập nhật báo cáo sau mỗi rollout hoàn tất; không công bố điểm đủ tập train khi chưa có đủ 30 scenario cho mỗi policy.

### Phân tích từng zone mà không làm lệch mô phỏng

Không gọi thêm hàm lấy occupancy/reward info vì việc đó có thể ảnh hưởng trạng thái ngẫu nhiên. Công cụ quan sát kết quả trả về từ các lần gọi reward đã có của environment/tracker, không sửa nội dung kết quả.

Từ reward info đó, công cụ ghi tổng hợp theo **room/zone ID của reward**: nhiệt độ, độ lệch dải, số bước có người, person-minutes, tỉ lệ person-minutes ngoài dải và phần comfort loss đóng góp. ID này khác với tên cột số thứ tự `zone_0_temp` trong log cũ; không tự đồng nhất hai tên nếu chưa kiểm tra mapping.

Comfort loss từng zone được tính bằng hàm productivity đang dùng, cùng denominator occupancy toàn tòa nhà và trọng số reward. Mỗi bước có kiểm tra tổng đóng góp của các zone khớp comfort loss của reward. Energy và carbon vẫn được ghi ở cấp tòa nhà, không chia đều tùy ý cho các zone.

### Kiểm tra trước khi chạy dài

Thư mục [results/step3_validation/](../results/step3_validation/) dành cho thử nghiệm 576 bước của V1/V2 trên `building_train_1/phoenix_5`. Mục đích là so từng timestamp, occupancy, nhiệt độ và reward với tiền tố 576 bước trong lần chạy 7 ngày đã có. Đây là kiểm tra công cụ ghi đo, không phải một policy mới hoặc bằng chứng đủ tập train.

**Kết quả kiểm tra đã hoàn tất:** cả hai policy khớp các file timeseries, reward components và AHU log của 576 bước trước đây, sai khác số đo lớn nhất bằng **0**. Tổng comfort loss từng zone khớp thành phần comfort của reward. Kiểm tra chạy tiếp bỏ qua đúng rollout đã hoàn tất; đổi horizon bị từ chối; kết quả ngắn không được ghi thành điểm đủ tập train. Chi tiết: [validation_against_previous.json](../results/step3_validation/validation_against_previous.json). Chín unit test của policy cũng đã chạy lại và đều qua; hash nguồn policy vẫn giữ nguyên.

### Trạng thái khởi chạy toàn bộ

Đã khởi chạy supervisor nền lúc **22:10 ngày 25/11/2026, giờ Việt Nam/Bangkok**, tối đa hai rollout đồng thời. Danh sách công việc có đủ 60 rollout, mỗi lượt 8640 bước. Tại lúc bắt đầu, lượt đầu tiên là V1/V2 trên `building_train_1/atlanta_2`; chưa có rollout đầy đủ hoàn tất để công bố điểm mới.

Các liên kết theo dõi sẽ được tiến trình cập nhật theo tiến độ:

- [Báo cáo đọc nhanh](../results/full_v1_v2/report.md).
- [Trạng thái toàn bộ](../results/full_v1_v2/suite_status.json).
- [Manifest của lần chạy](../results/full_v1_v2/run_manifest.json).
- [Log supervisor](../results/full_v1_v2/supervisor.log), [log lỗi supervisor](../results/full_v1_v2/supervisor_error.log) và [thông tin tiến trình](../results/full_v1_v2/supervisor_process.json).

Đây là công việc chạy trên máy local, cần giữ máy bật và không sleep. Đóng phiên chat không đồng nghĩa có cơ chế tự thông báo kết quả; xem file trạng thái để biết tiến trình đã hoàn tất, đang chạy hay cần kiểm tra. Trạng thái tổng được làm mới sau mỗi rollout; muốn biết tiến độ trong rollout đang chạy, xem `progress.json` trong thư mục policy tương ứng. Dấu thời gian không còn cập nhật cần được đối chiếu với log và tình trạng process, không mặc định là vẫn chạy.

### Lệnh chạy và theo dõi

Chạy tại thư mục repo, trong PowerShell:

```powershell
& ./.venv/Scripts/python.exe evaluate_transfer_suite.py --results-dir results/full_v1_v2 --workers 2
```

Chạy lại cùng lệnh để tiếp tục các rollout còn thiếu nếu tiến trình trước đã dừng. Không chạy hai supervisor cùng ghi vào một thư mục. Nếu thay code/dependency hoặc cấu hình, dùng thư mục kết quả mới.

Để làm mới báo cáo từ các rollout đã hoàn tất mà không mô phỏng lại:

```powershell
& ./.venv/Scripts/python.exe evaluate_transfer_suite.py --results-dir results/full_v1_v2 --report-only
```

Các file được công cụ sinh trong thư mục kết quả:

| File | Ý nghĩa |
| --- | --- |
| `run_manifest.json` | Danh sách công việc, số bước, phiên bản môi trường và hash nguồn/cấu hình trước chạy. |
| `suite_status.json` | Số lượt và số cặp scenario đã hoàn tất; điểm đủ tập train chỉ có khi đủ dữ liệu. |
| `report.md` | Báo cáo đọc nhanh được cập nhật theo tiến độ. |
| `scenario_metrics.csv` | Tách comfort/energy/carbon, chi phí, phát thải và thời gian từng scenario/policy đã xong. |
| `paired_comparison.csv` | So V1/V2 trên những scenario đã có đủ cặp và khớp timestamp/occupancy; delta âm nghĩa là V2 giảm loss. |
| `zone_metrics.csv` | Chẩn đoán và phần comfort loss từng zone của các rollout đã hoàn tất. |
| `failures.json` | Danh sách rollout lỗi sau khi supervisor xử lý hết danh sách công việc. |
| `building/weather/policy/progress.json`, `run.log` | Tiến độ định kỳ và log lỗi/thực thi của từng rollout. |
| `building/weather/policy/zone_diagnostics.csv`, `complete.json` | Chẩn đoán zone và dấu xác nhận rollout hoàn tất hợp lệ. |
| `supervisor.log`, `supervisor_error.log`, `supervisor_process.json` | Đầu ra, lỗi và PID/lệnh khởi chạy nền của lần quét toàn bộ trên máy hiện tại. |

Ngoài các file mới này, vẫn có summary, timeseries, reward components và AHU log từ công cụ cũ. Runner này không sinh biểu đồ cho từng rollout để tránh công việc phụ khi quét dài. Các bảng tổng hợp chỉ xuất khi đã có dữ liệu tương ứng; không coi một file chưa xuất là kết quả bằng 0.

Khi đủ kết quả, cần đọc cả scenario V2 tốt hơn **và xấu hơn**, xác định các zone gây comfort loss lớn, đối chiếu bốn baseline có sẵn bằng script chấm local và ghi kết luận vào tài liệu. Cho đến lúc đó, bước 3 vẫn là **đang thực hiện**, chưa có kết luận tổng quát mới thay cho mục 7.

### Điều chỉnh theo yêu cầu ngày 26/11/2026: dừng sau building 2

Do mỗi rollout của building 2 mất khoảng 60–87 phút trên máy hiện tại và thời gian dự án còn ba tuần, người dùng yêu cầu **chạy hết building 2 rồi dừng**, sau đó phân tích để tiếp tục cải tiến. Đây là phạm vi mới thay cho việc đợi toàn bộ 60 lượt; không thay đổi công thức V1/V2.

Tại thời điểm thiết lập đã xong 18/60 lượt. Đã dừng riêng supervisor nhận việc mới, giữ hai worker Singapore của building 2 tiếp tục. [finish_building2.py](../finish_building2.py) chờ đủ 20 rollout hợp lệ và tự sinh [báo cáo hai tòa nhà](transfer-policy-building1-2-results.md). Trạng thái theo dõi: [finish_building2_status.json](../results/full_v1_v2/finish_building2_status.json); thông tin giới hạn đợt chạy: [stop_after_building2.json](../results/full_v1_v2/stop_after_building2.json).

Khi xong, trạng thái tổng là `stopped_after_building_2`, có 20/60 lượt theo manifest ban đầu và `requested_scope_complete = true` cho phạm vi 20 lượt mới. `full_train_local_score` vẫn để trống vì chưa đủ 30 scenario. Không chạy lại lệnh supervisor toàn bộ trong mục trên nếu chưa quyết định mở lại các building còn lại. Nếu máy tắt trước khi hai worker xong, phải kiểm tra lại và khởi chạy đúng hai lượt còn thiếu; watcher không tự khởi chạy mô phỏng.

Người dùng báo V2 trên Kaggle đạt **0,05635**, hạng **415**; đây là mốc ngày 26/11, chưa đối chiếu trực tiếp submission/version. Log người dùng cung cấp trước đó cho thấy gateway đã hoàn tất scenario mẫu trong 696 giây; khác với việc chỉ kiểm tra adapter local. Không sửa các manifest đóng gói cũ để giả định chúng đã tự được xác minh lại.

Sau đợt này, phân tích loss/zone trước, chọn tập sàng lọc nhỏ và validation giữ riêng, rồi thử một thay đổi mỗi lần. Tái sử dụng kết quả đối chứng đã có; lượt chạy đủ 30 scenario × 30 ngày dành cho các bản đáng giữ, không áp dụng cho mọi lần chỉnh sửa. Áp suất bơm theo nhu cầu van là ứng viên chưa được triển khai hoặc chứng minh hiệu quả.

## 14. Bước 6 đã chốt ngày 26/11/2026

Phát triển trên building **1 và 2**; validation trên **4 và 7**; giữ **5 và 8** để kiểm tra cuối. Chia theo building để đánh giá khả năng chuyển sang cấu trúc khác, không tuyên bố đã giữ riêng trạm thời tiết. Nhóm giữ lại đã có kiểm tra interface ngắn, chưa dùng điểm V2 của chúng để tinh chỉnh.

Mỗi ý tưởng bắt đầu bằng kiểm tra lỗi và hai rollout 7 ngày trên building 1/Fairbanks, Phoenix; đối chứng V2 lấy đúng tiền tố 2016 bước từ kết quả đã có. Hai tiền tố có lần lượt 624 và 779 bước có người. Chỉ ứng viên đáng giữ mới dùng validation; không quét tham số trên validation hoặc chạy lại toàn bộ 30 scenario cho mỗi chỉnh sửa. Đây là quy trình đã chốt, chưa phải cơ chế tự giới hạn của runner hiện tại.

Cấu hình chi tiết: [evaluation_split.json](../experiments/evaluation_split.json). Kết quả đọc log và hướng đo tiếp: [chẩn đoán Fairbanks](heating-diagnostics.md). Bước này không thay đổi V1/V2, không chạy thêm bước mô phỏng và không mở lại đợt quét đã dừng. Bước kế tiếp là đo chẩn đoán ngắn với V2 để phân biệt thiếu công suất/phối hợp gió–reheat/khởi động trễ, rồi mới chọn một thay đổi cho V3.

**Đã hoàn tất lượt chẩn đoán tiếp theo:** 720 bước với V2 giữ nguyên, có 145 bước có người, khớp kết quả đối chứng tới sai số số thực. Kết luận và giả thuyết giảm riêng gió khi sưởi nằm trong [heating-trace.md](heating-trace.md). Sau đó đã triển khai V3 và sàng lọc hai bài 7 ngày: giảm loss 44,90% ở Fairbanks và 4,60% ở Phoenix so với cùng tiền tố V2. Đến 27/11 đã hoàn tất validation ngắn trên building 7 và xác nhận building 4: tổng loss giảm ở cả bốn case, mean loss trung bình giảm 22,10%, nhưng comfort building 7/Phoenix tăng nhẹ 0,35%. **Phần validation ngắn và đóng gói/kiểm tra offline local V3 đã xong**; còn chạy notebook trên Kaggle và nộp thử, chưa chạy lại quét đầy đủ hoặc nộp V3. Xem [tài liệu V3](transfer-policy-v3.md) cho số liệu, bản đóng gói, lần chạy lại sau gián đoạn và giới hạn.

## 15. Bước đầu V4 — thử gộp nhóm AHU

Theo yêu cầu rút thời gian, V4 thử gộp hysteresis, giữ trạng thái tối thiểu và áp suất gió theo damper; nguồn V1–V3 giữ nguyên. Đã qua smoke hợp lệ 24 bước và hai bài development 2.016 bước với đối chứng V3 được tái dùng. Fairbanks giảm loss 35,30%, nhưng Phoenix tăng 1,35%. Sau đó thêm hai class tách nhóm ngay trong file V4, bộ test tăng lên 19 và chạy riêng hai biến thể trên Phoenix: chỉ giữ trạng thái làm loss tăng 11,04%, chỉ reset áp suất giảm 10,24%. Bản chỉ áp suất kiểm lại Fairbanks giảm loss 35,00%; trung bình hai case development giảm 29,20%. **Đã xong validation building 7 và xác nhận building 4, không đổi tham số: tổng loss giảm trên cả bốn case, mean loss trung bình giảm 24,25% so với V3. Chọn bản chỉ áp suất để đóng gói V4.** Phoenix của building 7 có energy loss tăng nhẹ 0,16%; mục tiêu giảm đóng ngắt vẫn chưa đạt. Runner mở cổng validation/confirmation có giới hạn cho ứng viên này, không thêm file mã nguồn. Các lượt đã kết thúc; chưa thay V3 hoặc đóng gói V4. Bước cuối chuẩn bị local V4 tiếp theo là đóng gói notebook và kiểm tra offline/interface/runtime. Luật, kết quả: [tài liệu V4](transfer-policy-v4.md).

## 16. V5 theo nhóm cải tiến

Cập nhật 28/11: người dùng báo V4 Kaggle **0,03478**. Sau trace và tìm kiếm 8 tổ hợp, chọn 03 `(0.4, 2.75, 289 K)`: mean loss development giảm 15,28%. **Đã qua validation building 7 và xác nhận building 4**, giữ nguyên tham số; trung bình bốn case giảm 17,50% so V4. Vẫn có đánh đổi comfort: Fairbanks development tăng 9,39%, Phoenix validation/xác nhận tăng khoảng 7%. Đã qua 37 test policy và kiểm tra khóa cấu hình/gate; thêm duy nhất runner tìm kiếm, ghi cấu hình/hash và xử lý khóa file Windows. Không đổi V1–V4/notebook; bước tiếp theo là đóng gói V5, kiểm offline/interface/runtime, **chưa có notebook V5 để nộp**. Kết quả hiện hành ở cuối [tài liệu V5](transfer-policy-v5.md); đoạn dưới ghi lịch sử thử trước trace.

Người dùng báo V3 Kaggle đạt **0,04664**, hoàn tất sau khoảng 6 giờ; chưa đối chiếu submission/version hoặc tách thời gian chờ/chạy. V5 gộp lịch vận hành rồi tách nhóm chưa cải thiện ổn định. Đến 28/11 đã thử thêm phối hợp gió cấp 288 K–lưu lượng: Phoenix tăng loss 4,73%, Fairbanks trùng V4; ưu tiên nước nóng: Fairbanks tăng 32,23%, Phoenix trùng V4. Lượt 285 K đầu bị loại vì lỗi giải chuẩn hóa sensor AHU-system; đã sửa/thêm test, V4 không bị ảnh hưởng. Hai lượt ưu tiên nhiệt bị gián đoạn đã chạy lại đủ trong thư mục mới. **34 test đều qua; giữ V4, không chạy validation/đóng gói V5.** Không thêm file nguồn cho các subclass thử nghiệm, các lượt đã kết thúc. Bước tiếp theo là đo trace ngắn V4 tại coil/solver để xác định nút thắt trước khi thử luật mới. Chi tiết: [tài liệu V5](transfer-policy-v5.md).

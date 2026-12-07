# Tài liệu phương pháp: 15 bản đã nộp và 2 thử nghiệm thất bại

Tài liệu này giải thích **nhóm đã thử gì, cơ chế hoạt động, lý do chọn, điểm khác nhau và bằng chứng đang có**. Mục tiêu là một thành viên chưa theo dõi quá trình phát triển vẫn đọc được mã, hiểu kết quả và viết báo cáo đúng phạm vi.

**Phạm vi:** 15 entry tương ứng 15 notebook được cung cấp, không có nghĩa 15 thuật toán hoàn toàn độc lập hay 15 phát minh mới. Nhiều entry là một lớp bổ sung trên cùng nền. Hai entry `fail_*` chỉ là đối chứng, không được bật trong mặc định.

### Đi thẳng tới một phương pháp

| Nhóm | Phương pháp |
| --- | --- |
| Luật và MPC đời đầu | [rule_v2](#rule_v2), [rule_v3](#rule_v3), [pressure_v4](#pressure_v4), [adaptive_mpc](#adaptive_mpc) |
| Nền mô hình và tuning | [adaptive_rls](#adaptive_rls), [thermal_interval](#thermal_interval), [thermal_interval_tuned](#thermal_interval_tuned) |
| Margin thích nghi | [aware](#aware), [state_cooling](#state_cooling), [dual_risk](#dual_risk), [dual_hysteresis](#dual_hysteresis) |
| Feedback và nhánh riêng | [hourly_heatlearn](#hourly_heatlearn), [fine_sat_preheat](#fine_sat_preheat), [schedule_refined](#schedule_refined) |
| Bản cuối | [joint_economizer: hourly đã tune + adaptive preheat + flow-mix + joint search](#joint_economizer) |
| Hai fail được giữ | [startup memory](#fail_startup_memory), [implicit air-side](#fail_implicit_airside) |

## A. Nên đọc theo thứ tự nào?

1. Đọc phần B–E để hiểu bài toán, thuật ngữ và nền mô hình nhiệt. Nếu chưa biết MPC/RLS thì không bắt đầu bằng mã final.
2. Đọc `rule_v2 → rule_v3 → pressure_v4 → adaptive_mpc` để thấy chuyển từ luật phản hồi sang dự báo.
3. Đọc `thermal_interval → thermal_interval_tuned`, sau đó các nhánh `aware`, `state_cooling`, `dual_risk`, `dual_hysteresis`, `hourly_heatlearn`.
4. Đọc kỹ mục `joint_economizer`: đây là bản cuối, bao gồm cả hourly feedback đã tune, adaptive preheat và flow-mix, không chỉ một công thức economizer.
5. Đọc các nhánh riêng `adaptive_rls`, `fine_sat_preheat`, `schedule_refined` và hai fail để tránh gộp nhầm nguồn/kết quả.

Sơ đồ dưới đây thể hiện quan hệ ý tưởng/chồng lớp chính, **không phải thứ tự submit chính xác hoặc bằng chứng ablation**:

```mermaid
flowchart TD
    A[rule_v2] --> B[rule_v3: giảm airflow sưởi]
    B --> C[pressure_v4: áp suất theo damper]
    C --> D[adaptive_mpc: model + fallback]
    P[thermal_interval: mô hình nhiệt và khoảng công suất] --> T[thermal_interval_tuned]
    T --> S[aware: sigma margins]
    T --> E[state_cooling]
    E --> F[dual_risk]
    F --> G[dual_hysteresis]
    G --> H[hourly_heatlearn]
    H --> I[Tham số hourly + adaptive preheat]
    I --> J[flow-mix]
    J --> K[joint_economizer: bản cuối]
    T --> L[fine_sat_preheat: fine SAT + JIT]
    X[adaptive_rls: implementation riêng]
    Y[schedule_refined: preset/refinements riêng]
```

## B. Bài toán điều khiển thực sự là gì?

### B.1. Thiết bị và quyết định

| Khái niệm | Hiểu đơn giản | Ảnh hưởng tới quyết định |
| --- | --- | --- |
| Zone | Một khu vực/phòng có nhiệt độ riêng | Không thể chỉ nhìn nhiệt độ trung bình tòa nhà |
| VAV | Hộp chia gió và gia nhiệt lại cho zone | Damper quyết định gió; van reheat quyết định trao đổi nhiệt với nước nóng |
| AHU | Bộ xử lý gió chung cho nhiều VAV | SAT, áp suất và tuần hoàn là biến chung: giúp zone này có thể gây tốn năng lượng ở zone khác |
| SAT | Supply-air temperature setpoint, nhiệt độ gió cấp yêu cầu | Là **setpoint**, không nhất thiết là nhiệt độ gió thực |
| Recirculation `r` | Tỷ lệ lấy lại gió trong nhà | `r=0,7` là 70% gió hồi và 30% gió ngoài, không phải ngược lại |
| Bơm/nước nóng | Nguồn phục vụ reheat chung | Phải phối hợp van từng zone với áp suất bơm toàn nhà |
| Comfort band | Khoảng nhiệt độ được chấp nhận | Không cần giữ chính giữa band nếu sát biên vẫn thoải mái và rẻ hơn |

Mỗi bước mô phỏng là 5 phút. Policy chỉ điều khiển bước hiện tại; tác động của lệnh kéo dài sang các bước sau vì khối nhiệt của tường/sàn, nước và độ trễ đo. Đó là lý do một luật phản hồi tức thời có thể tắt quá muộn hoặc khởi động quá trễ.

### B.2. Observation, metadata, state và action không phải một thứ

- **Metadata:** cấu trúc tòa nhà, chỉ số action/observation, chuẩn hóa, AHU phục vụ zone nào, comfort window, lịch và zone map nếu có. Dùng để hiểu vector và khởi tạo controller.
- **Observation:** vector đọc mỗi bước: nhiệt độ, trạng thái/lệnh thiết bị, số người toàn nhà, thời gian, v.v. Nhiều trường đã chuẩn hóa; phải khôi phục đơn vị trước khi so ngưỡng Kelvin hoặc tính nhiệt.
- **State nội bộ:** mô hình/RLS, bộ nhớ lỗi, latch, hourly surplus và ước lượng nhiệt độ hiện tại. State này được cập nhật từ dữ liệu **đã quan sát**, không phải thông tin ẩn từ simulator.
- **Action:** bật/tắt discrete và các giá trị continuous chuẩn hóa. Số phần tử tùy số AHU/VAV, nên đọc index từ metadata chứ không gán vị trí cứng cho một building.

Trong code, mapping/normalization nằm trong interface của từng phiên bản. Một giá trị action chuẩn hóa `0` thường không có nghĩa thiết bị tắt: nó có thể là giữa miền vật lý. Ngược lại, không được đem số chuẩn hóa của nhiệt độ so trực tiếp với `294 K`.

### B.3. Cách hiểu điểm

Với cấu hình chuẩn đang dùng:

```text
r_t = 0,6 × productivity_regret_t − 0,2 × energy_cost_t − 0,2 × carbon_t
productivity_regret ≤ 0
scenario_loss = |mean(r_t)|
```

Reward càng gần 0 càng tốt; loss càng nhỏ càng tốt. “Total reward giảm về độ âm ít hơn” nghĩa là cải thiện. Khi không có người, comfort regret có thể bằng 0 nhưng quạt, bơm và reheat vẫn tiêu thụ năng lượng.

**Ví dụ cách so:** nếu mean reward từ `−0,0030` thành `−0,0028`, loss giảm; không được hiểu “−0,0030 nhỏ hơn nên tốt hơn”. Tính phần trăm bằng loss dương:

```text
relative_loss_change = loss_candidate / loss_baseline − 1
âm: tốt hơn; dương: xấu hơn
```

**Ba loại bằng chứng phải tách riêng:**

1. Chi phí proxy hoặc sai số dự báo: giúp sàng lọc ý tưởng, chưa chứng minh điểm tăng.
2. Local paired rollout: cùng scenario, seed, restart, độ dài; có reward thật nhưng thường chỉ là cửa sổ phát triển.
3. Gateway example/Kaggle leaderboard: example Atlanta là một scenario; leaderboard tổng hợp scenario ẩn, không đồng nhất với example.

[Bảng notebook](submitted-notebooks.md) lấy total/mean từ output gốc, không tự gán điểm leaderboard. `8640` và `8641` bước khác nhau; không so total giữa hai độ dài như cùng phép đo. Việc các log có cùng tên scenario chưa tự xác minh backend simulator không đổi phiên bản.

## C. Kiến trúc code Python trực tiếp

Tất cả controller nằm trong [transfer_policy.py](../smart_buildings/baselines/transfer_policy.py), dưới dạng `class` và `def` Python bình thường. **Không còn `_CODE`, chuỗi mã thuật toán, `exec()`, `compile()` hay tạo class bằng `type()` trong module policy lúc chạy.**

```text
import transfer_policy
  → các _build_<method>() chạy một lần, định nghĩa class/hàm/tham số thực
  → giữ class implementation của từng phương pháp

JointEconomizerPolicy(metadata, action_spec)
hoặc TransferPolicy(metadata, action_spec, method="joint_economizer")
  → tạo instance implementation đã chọn
  → get_action(obs) gọi logic Python trực tiếp
```

| Thành phần | Vai trò | Khi cần xem |
| --- | --- | --- |
| `METHODS` | Tên, nguồn, hash và loại submitted/failed; chỉ metadata | Xác định chính xác bản đang chạy |
| `_build_<method>()` | Nhóm class/hàm/hằng số riêng của một phương pháp bằng lexical scope | Đọc/sửa cơ chế, đặt breakpoint trong class thực |
| `<Method>PolicyImplementation` | Class điều khiển đã được định nghĩa khi import | Xem controller mà API công khai sẽ khởi tạo |
| `JointEconomizerPolicy`, `ThermalIntervalTunedPolicy`, … | Các class công khai chọn từng phương pháp | Import trực tiếp trong chương trình hoặc evaluator |
| `TransferPolicy` | API chung, mặc định joint_economizer | Chọn bằng tên method, chuyển observation/action |
| `_IMPLEMENTATIONS`, `METHOD_POLICIES` | Dictionary tham chiếu class thật, không chứa source string | Registry và kiểm tra lựa chọn |

Ví dụ import class cụ thể:

```python
from smart_buildings.baselines.transfer_policy import (
    JointEconomizerPolicy, ThermalIntervalTunedPolicy,
)
final_policy = JointEconomizerPolicy(metadata, action_spec)
baseline = ThermalIntervalTunedPolicy(metadata, action_spec)
```

Các helper class nằm trong `_build_*` để những bản cùng tên helper nhưng khác hằng số không ghi đè nhau. Đây là scope Python tĩnh, không phải nạp namespace từ chuỗi; hàm build chạy một lần khi import, không chạy mỗi bước hay đọc notebook. Có thể xem class source, đặt breakpoint và theo stack trace tại dòng Python thật.

**Trade-off:** để giữ chính xác 15 implementation và 2 đối chứng, một số phần nền vẫn được lặp ở các scope. File vì vậy dài hơn bản lưu chuỗi đã deduplicate; lần chuyển này ưu tiên code thực dễ đọc/debug và không đổi hành vi, chưa tuyên bố đã tối giản mọi quan hệ kế thừa. Khi sửa, chọn đúng khu vực `_build_<method>` thay vì sửa tất cả các bản tương tự.

Không ghép 15 controller thành ensemble. Chọn một class/method là chọn một controller; hai fail không tự được kích hoạt trong final. Notebook nguyên bản chỉ còn vai trò bằng chứng và đối chiếu hành vi.

## D. Nền mô hình nhiệt thích nghi: giải thích dùng chung cho các nhánh sau

### D.1. Grey-box model và ý nghĩa vật lý

Mô hình tuyến tính theo tham số cho từng zone `i`, ở dạng diễn giải:

```text
ΔT_i ≈ θ1_i (T_out − T_i)
       + θ2_i Q_i
       + θ3_i (M_i − T_i)
       + θ4_i (mean(T) − T_i)
       + θ5_i scheduled
       + θ6_i
```

- `T_out − T_i`: trao đổi với bên ngoài.
- `Q_i`: nhiệt ròng do gió/reheat, kW; âm khi làm lạnh.
- `M_i`: trạng thái chậm gần với quán tính khối nhiệt; không phải đo trực tiếp nhiệt độ sàn.
- `mean(T) − T_i`: tương tác gần đúng giữa zone và phần còn lại của nhà.
- `scheduled`: chỉ báo lịch, không phải occupancy chính xác từng phòng.
- Hệ số hằng/bias: phần mô hình đơn giản chưa giải thích hết.

Trạng thái chậm có dạng EMA `M ← M + (T_next − M)/24`. Model có ít tham số nên học online tương đối nhẹ, nhưng không tái tạo toàn bộ lưới nhiệt/tường hoặc mọi phi tuyến thiết bị.

### D.2. Vì sao có prior floor-plan rồi vẫn cần RLS?

Khi bắt đầu episode, chưa có đủ transition để học. Prior dùng số ô phòng và tiếp xúc exterior để đưa ra hệ số khởi tạo hợp lý: phòng lớn thường đổi nhiệt chậm hơn theo cùng kW; phòng nhiều tiếp xúc ngoài trời chịu ảnh hưởng môi trường mạnh hơn. Phòng nhỏ hoặc map không hợp lệ có fallback global.

Prior không biết đủ vật liệu, occupancy, thời tiết tương lai và sai lệch thiết bị. RLS cập nhật hệ số bằng cặp **feature đã gây ra transition / nhiệt độ sau transition đã tới**. Dạng cơ bản:

```text
g = Pφ / (λ + φᵀPφ)
θ ← θ + g × clipped_prediction_error
P ← (P − gφᵀP) / λ
λ = 0,9995
```

`λ` gần 1 giữ bộ nhớ dài. Code còn clip tham số/residual và bỏ transition bất thường để tránh một mẫu lỗi phá mô hình. Đây là **nhận dạng online**, không phải reinforcement learning: không có agent cập nhật policy bằng reward để học hành động.

### D.3. Disturbance nhanh khác RLS thế nào?

RLS đổi chậm, trong khi người vào phòng hoặc thay đổi tải có thể xảy ra trong ngày. `d_i` là EMA residual để bù phần ngắn hạn. Bản thermal_interval nền dùng time constant khoảng `7,28` bước; tuned dùng `5,8` bước.

Phần bù này không chứng minh đã tách được tải người/solar/vật liệu. Nó là sai lệch gộp. Làm EMA nhanh hơn có thể phản ứng tốt hoặc chỉ đuổi theo nhiễu; không suy “nhanh hơn luôn tốt hơn”.

### D.4. Bù trễ và ngăn leakage

Trong quy ước timing đang dùng, nhiệt độ quan sát chậm một bước. Adapter lưu lệnh `C/T_discharge`, ghép nhãn mới với lệnh trước đó đúng thời điểm, cập nhật mô hình, rồi đẩy cảm biến tiến một bước để ước lượng state hiện tại.

Khi một forecast được phát ra, lỗi của nó chỉ được đưa vào bộ nhớ sau khi observation tương ứng tới. Các lớp margin có hàng đợi `due`/forecast để làm việc này. Không được lấy nhiệt độ cuối bước mà controller chưa biết làm input cho chính quyết định đầu bước đó.

### D.5. Từ dự báo đến khoảng nhiệt yêu cầu

Planner H=2 rollout hai lần: không cấp nhiệt (`free`) và cấp 1 kW cho mọi zone (`unit`).

```text
G_i = max(unit_i − free_i, 0,0001)
center_i = free_i + H × d_i
L_i = comfort_low + heating_margin_i
U_i = comfort_high − cooling_margin_i
q_lo_i = (L_i − center_i) / G_i
q_hi_i = (U_i − center_i) / G_i
```

Cận được clip theo công suất sưởi/lạnh. `q_lo > 0` là cần sưởi; `q_hi < 0` là cần lạnh. Không có nhu cầu ràng buộc ngoài giờ thì zone được thả trôi, trừ logic preconditioning/flush.

**Ví dụ minh họa, không phải cấu hình mặc định:** comfort 21–24°C, margin sưởi 0,23 K → target thấp bên trong là 21,23°C. Nếu free forecast 20,90°C và gain 0,08 K/kW, cận sưởi gần `4,125 kW` trước clip. Giảm margin làm cận này giảm, nhưng cũng bớt chỗ dự phòng cho sai số.

Rollout equal-input tạo một gần đúng diagonal dù model có coupling giữa zone; vì vậy khoảng nhiệt không phải bảo đảm mọi phòng sẽ ở trong band.

### D.6. Plant mapping và lịch

Plant chọn airflow/áp suất đủ phục vụ yêu cầu zone, tính van reheat và bơm chung, so các SAT cần lạnh. Có ít nhất bốn giới hạn cần phân biệt: airflow thiết kế, damper minimum, nhiệt độ xả tối đa và khả năng trao đổi coil/nước. Setpoint nước 350 K không đồng nghĩa nước thực đã đạt 350 K ngay.

Trong code nền, `T_supply = min(T_mixed, SAT_setpoint)`: AHU không tự làm nóng gió lên SAT khi gió trộn đã lạnh hơn. Đây cũng là lý do không được coi sensor trả về SAT setpoint là phép đo nhiệt gió thực để tái dựng kWh.

Các khối lịch:

- **Optimal start:** bắt đầu sớm khi nếu chờ thêm sẽ không đạt band lúc bắt đầu ca.
- **Night flush:** dùng gió ngoài mát để tích trữ làm mát khi điều kiện đủ, không chỉ chạy bất cứ lúc trời lạnh.
- **Holiday/early departure:** giảm điều khiển nếu thực sự vắng, có wait để tránh gọi nhầm một ngày đi làm là holiday.
- **Evening trim:** xử lý mép giờ khi reward/occupancy sensor không cùng thời điểm; phải xem đúng bản code trước khi mô tả.

## E. Vì sao phải có guard, floor và fallback?

Đây là lớp bảo vệ quyết định theo dữ liệu, không phải “chắc chắn an toàn” về mặt chứng minh. Ví dụ margin được giảm chỉ khi đủ số lỗi dự báo và zone ổn định; gần biên thì tăng bảo thủ lại; model ít excitation thì fallback.

Ba rủi ro chính: học sai do độ trễ, giảm mức bảo thủ theo noise, và tối ưu proxy nhưng làm comfort thực xấu. Các fail được giữ ở cuối tài liệu minh họa rủi ro thứ ba.

---

<a id="rule_v2"></a>

## 01. `rule_v2` — Luật tỷ lệ theo nhu cầu từng zone

**Mã cần đọc:** [TransferPolicy](../smart_buildings/baselines/transfer_policy.py#L101).

### Vấn đề và lý do chọn

Cần một controller đầu tiên dễ kiểm tra: mỗi zone lạnh thì tăng sưởi, nóng thì tăng lạnh, không chạy thiết bị khi không có nhu cầu. Không cần dữ liệu huấn luyện hoặc solver tối ưu.

### Luồng xử lý một bước

1. Đọc nhiệt độ zone và hai setpoint heating/cooling sensor, denormalize về Kelvin.
2. Tính `h=max(T_low−T,0)`, `c=max(T−T_high,0)`.
3. Yêu cầu damper `clip(max(h,c)/2,0,1)`; van reheat `clip(h/2,0,1)`.
4. Mỗi AHU lấy nhu cầu lớn nhất trong nhóm. Có nhu cầu thì bật; áp suất yêu cầu `2000×clip(demand/2,0,1)` Pa.
5. Nếu cần lạnh, SAT cố định 290 K; nếu không thì 305 K. Tuần hoàn 0,7.
6. Theo nhu cầu sưởi lớn nhất toàn nhà, setpoint nước `310+40×effort` K; có sưởi thì bật bơm/đặt 20 bar, không thì tắt.

**Ý nghĩa tham số:** `FULL_DEMAND_K=2` là lệch 2 K yêu cầu effort đầy đủ, không phải target comfort hay thông số được học. SAT 290 K là mục tiêu lệnh, không là gió cấp thực chắc chắn 290 K.

**Ví dụ:** zone thiếu 1 K → effort xấp xỉ 0,5 trước các giới hạn thiết bị. Luật không biết phòng đó sẽ hồi nhiệt nhanh trong 5 phút hay cần 30 phút.

### Ưu điểm và điểm yếu

Dễ phát hiện lỗi mapping/normalization và có baseline của nhóm để so. Tuy nhiên không dự báo quán tính, không phân biệt hiệu suất từng zone; chọn AHU theo nhu cầu lớn nhất có thể làm nhiều zone nhận gió lạnh phải reheat. Tắt/bật chỉ theo nhu cầu hiện tại có thể bỏ lỡ preconditioning. Không giải thích tất cả chênh lệch điểm chỉ bằng một hằng số.

**Kết quả được lưu:** [notebook gốc](<../submission/submitted/notebook5aa25c8e79.ipynb>), total **-208.583989825**, mean **-0.0241388716**, **8641 bước** tại gateway example Atlanta. Đây không phải điểm leaderboard; xem [bảng nguồn đầy đủ](submitted-notebooks.md).


<a id="adaptive_rls"></a>

## 02. `adaptive_rls` — Implementation RLS độc lập

**Mã cần đọc:** [AdaptiveRLSHVACPolicy](../smart_buildings/baselines/transfer_policy.py#L325).

### Vấn đề và vị trí trong dự án

Đây là class `AdaptiveRLSHVACPolicy` độc lập: cùng dùng mô hình grey-box và RLS nhưng có luồng xử lý mapping, timing, lịch và giải lệnh riêng. Không coi nó là alias của controller khoảng nhiệt.

### Cơ chế

Khởi tạo xác minh mapping → parse zone map → khởi tạo prior/model → unpack observation → cập nhật daily state → học transition cũ → ước lượng state hiện tại → tính capacity/khoảng nhiệt → giải AHU vectorized → chuẩn hóa action. Cơ chế gồm RLS, mass chậm, disturbance, lịch, optimal start và flush.

Notebook chọn preset mô hình khoảng nhiệt: margin 0,283/0,260 K, H=2, disturbance 7,28 bước, κ=0,752, holiday wait 0,979 h. `frost_target_c=None`; không được mô tả như đã bật frost protection 5°C. Các lựa chọn `conservative`, `schedule_refined`, freeze-RLS hoặc reset disturbance trong chữ ký class không tự được bật chỉ vì code có hỗ trợ.

### Vì sao vẫn giữ riêng?

Kết quả lưu kém implementation thermal_interval khác là bằng chứng rằng **chi tiết triển khai quan trọng**, không phải bằng chứng RLS không hiệu quả. Muốn quy nguyên nhân phải kiểm tra timing/plant mapping và ablate riêng; không có thí nghiệm trong tài liệu này chứng minh một lỗi duy nhất gây ra toàn bộ mức chênh.

**Điểm cần kiểm khi đọc:** `_build_verified_mappings`, `_update_online_model`, `_estimate_current_state`, `_plan_heat_intervals`, `_solve_ahu_vectorized`. Không tự gộp các tham số của class này vào bản final vì tên chúng giống nhau.

**Kết quả được lưu:** [notebook gốc](<../submission/submitted/notebook5fab9617e5.ipynb>), total **-156.233291449**, mean **-0.0180804642**, **8641 bước** tại gateway example Atlanta. Đây không phải điểm leaderboard; xem [bảng nguồn đầy đủ](submitted-notebooks.md).


<a id="dual_hysteresis"></a>

## 03. `dual_hysteresis` — Dual-risk có vùng trễ vào/ra

**Mã cần đọc:** [StateCoolingPolicy](../smart_buildings/baselines/transfer_policy.py#L1543); [DualRiskPolicy](../smart_buildings/baselines/transfer_policy.py#L1620).

### Vấn đề bản trước

Trong `dual_risk`, điều kiện “ổn định/đủ mẫu” được xét lại từng bước. Một dao động nhỏ có thể làm zone rời trạng thái đủ điều kiện, margin trở về mặc định, rồi lại giảm khi đủ điều kiện. Chi phí và khả năng hồi nhiệt có thể không ổn định.

### Cơ chế latch

Mỗi zone có `cool_latched` và `heat_latched`:

```text
latch_next = (latch_previous OR entry_condition) AND safe_to_keep
```

- Entry: đủ dữ liệu, ít nhất 12 bước ổn định và ít nhất 200 accepted updates; heating còn yêu cầu sensor/current trên biên thấp ít nhất 0,15 K.
- Giữ latch: cả cảm biến và current estimate không tiến sát biên comfort hơn 0,02 K.
- Reset latch ngoài khoảng giờ/occupied được phép hoặc thiếu số lỗi cần thiết. Latch không phải cứ bật là giữ cả episode.
- Margin giảm tối đa 0,02 K mỗi bước; khi cần bảo thủ hơn có thể tăng ngay.

### Phân biệt vùng trễ với giữ nguyên hành động

Latch giữ **quyền dùng adaptive margin**, không giữ cứng damper/SAT hoặc một giá trị margin. Risk vẫn được tính từ lỗi mới và planner vẫn ra lệnh mỗi bước. Nó cũng không phải luật dwell time bắt AHU phải chạy tối thiểu N phút.

Bản notebook này dùng cooling floor 0,12 K, heating floor 0,10 K. Các floor 0,08 K và kéo cửa sổ heating đến evening−1 xuất hiện ở nhánh hourly/final về sau, không gán ngược cho `dual_hysteresis`.

**Giới hạn:** latch vẫn có thể giữ mức bảo thủ không phù hợp nếu model drift hoặc các điều kiện safe chưa đại diện tốt rủi ro; cần paired rollout, không chỉ nhìn số lần chuyển trạng thái giảm.

**Kết quả được lưu:** [notebook gốc](<../submission/submitted/notebook60e7bb8a4c.ipynb>), total **-24.263401308**, mean **-0.0028079390**, **8641 bước** tại gateway example Atlanta. Đây không phải điểm leaderboard; xem [bảng nguồn đầy đủ](submitted-notebooks.md).


<a id="thermal_interval_tuned"></a>

## 04. `thermal_interval_tuned` — Mốc thermal_interval đã điều chỉnh tham số

**Mã cần đọc:** [floorplan_prior](../smart_buildings/baselines/transfer_policy.py#L1727); [heat_interval](../smart_buildings/baselines/transfer_policy.py#L1966).

### Khác bản thermal_interval nền ở đâu?

Không thay bằng một kiến trúc khác. Nó vẫn dùng model/RLS, bù lag, H=2, khoảng nhiệt và plant mapping, nhưng thay các hằng số điều khiển/prior. Những giá trị quan trọng đã kiểm từ mã:

| Đại lượng | `thermal_interval` nền | `thermal_interval_tuned` |
| --- | ---: | ---: |
| Heating margin | 0,283 K | 0,23 K |
| Cooling margin | 0,260 K | 0,21 K |
| Disturbance time constant | 7,28 bước | 5,8 bước |
| Envelope prior multiplier | 1,1 | 1,3 |
| RLS forgetting | 0,9995 | 0,9995 |
| Slow-mass time constant | 24 bước | 24 bước |

κ=0,752, flush window 44 bước và holiday wait 0,979 h là các giá trị đáng chú ý trong bản tuned. Không hiểu “tuned” nghĩa là tối ưu toàn cục hoặc tối ưu riêng cho từng ID building.

### Cơ sở điều chỉnh

Margin lớn tạo dự phòng cho sai số nhưng có thể sưởi/lạnh sâu hơn mức cần thiết. Disturbance nhanh hơn phản ứng sớm hơn nhưng nhạy nhiễu hơn. Prior mạnh hơn có thể giúp cold-start hoặc tạo bias nếu tòa nhà khác tập phát triển. Vì đổi nhiều hằng số, phần cải thiện từ log không thể quy riêng cho giảm margin nếu chưa ablate.

### Vai trò trong chuỗi sau

Đây là mốc cố định cho aware/state/dual/hourly và các sửa plant. So sánh phải giữ nguyên baseline, không thay baseline mỗi khi thấy một đoạn ngắn có điểm đẹp. [Full tuned trace](../results/paper_v1r/tuned_atlanta_full/) lưu reward, model/command diagnostics và quan sát để audit không cần chạy lại tháng.

**Kết quả được lưu:** [notebook gốc](<../submission/submitted/notebook691c4ac0e5 (1).ipynb>), total **-24.616949540**, mean **-0.0028488542**, **8641 bước** tại gateway example Atlanta. Đây không phải điểm leaderboard; xem [bảng nguồn đầy đủ](submitted-notebooks.md).


<a id="state_cooling"></a>

## 05. `state_cooling` — Cooling margin theo trạng thái và lỗi một phía

**Mã cần đọc:** [StateCoolingPolicy](../smart_buildings/baselines/transfer_policy.py#L2774).

### Vấn đề muốn giải quyết

Cooling margin 0,21 K giữ một khoảng dự phòng cố định ngay cả khi zone ổn định và dự báo khá chính xác. Nếu giảm cào bằng thì zone khó dự báo có thể vượt biên cao. Vì vậy giảm theo từng zone và chỉ sau khi đủ dữ liệu.

### Lỗi nào cần quan tâm?

Khi forecast đến hạn, lưu `e=T_observed−T_predicted`, giữ tối đa 48 vector lỗi. Với làm lạnh, phía nguy hiểm là `e>0`: thực tế nóng hơn dự báo. Risk gần đúng là `max(0,Q99(e))`.

### Điều kiện và công thức

Chỉ xét khi occupied và sau morning+3 giờ. Có ít nhất 24 lỗi; zone đã nằm ổn định 12 bước, model có ít nhất 200 accepted updates. “Inside” kiểm cả sensor và state estimate, với khoảng đệm phía thấp 0,10 K và phía cao 0,08 K.

```text
target_cooling_margin = clip(risk + 0,04; 0,12; HIGH_MARGIN)
margin_next ≥ margin_current − 0,02  # khi đang giảm
```

Nếu điều kiện không đủ thì target trở lại HIGH_MARGIN. Chỉ sửa upper heat bound của zone thật sự cần cooling; dùng gain mô hình để đổi chênh K thành chênh kW. Không sửa tùy tiện tất cả action.

**Ví dụ:** risk 0,05 K → risk+buffer=0,09 nhưng floor buộc ít nhất 0,12 K. Zone risk 0,20 K không được giảm margin chỉ vì những zone khác dễ dự báo hơn.

### Giới hạn

Q99 trên tối đa 48 lỗi không phải chứng nhận xác suất an toàn: mẫu có tương quan, số mẫu nhỏ và điều kiện có thể đổi. Bản này chỉ xử lý cooling margin; nó không tự giảm heating margin hoặc học nhu cầu occupancy từng zone.

**Kết quả được lưu:** [notebook gốc](<../submission/submitted/notebook9605d8b284.ipynb>), total **-24.315443763**, mean **-0.0028139618**, **8641 bước** tại gateway example Atlanta. Đây không phải điểm leaderboard; xem [bảng nguồn đầy đủ](submitted-notebooks.md).


<a id="adaptive_mpc"></a>

## 06. `adaptive_mpc` — Mô hình học online và tìm lệnh rời rạc có fallback

**Mã cần đọc:** [AdaptiveMPCPolicy](../smart_buildings/baselines/transfer_policy.py#L3205); [GuardedThermalModel](../smart_buildings/baselines/transfer_policy.py#L3169).

### Khác các luật đời đầu

Thay vì suy action hoàn toàn từ độ lệch hiện tại, mô hình ước lượng nhiệt độ sau lệnh rồi so các lựa chọn thiết bị. Tuy nhiên không giao hoàn toàn cho model ngay từ đầu; V5 tuned vẫn là fallback.

### Mô hình và độ tin cậy

`GuardedThermalModel` giữ residual, excitation của air/reheat và số updates. Một nhóm chỉ được tối ưu khi updates≥48, mọi residual trong nhóm <0,75 K, excitation air >0,0025; nếu cần heating thì excitation heat cũng phải vượt ngưỡng. Hệ số được project để tránh dấu/độ lớn phi vật lý.

Đủ nhiều mẫu chưa đủ: nếu input hầu như không thay đổi thì chưa biết tòa nhà đáp ứng với hành động khác thế nào. Đó là ý nghĩa kiểm excitation.

### Tìm kiếm hành động

Ứng viên gồm off và các tổ hợp:

- SAT: 285, 290, 305 K;
- Áp suất: 600 hoặc 1500 Pa;
- Damper: 0,1 / 0,25 / 0,5 / 0,75 / 1;
- Valve: 0 / 0,1 / 0,3 / 1.

Chi phí nội bộ có dạng `violation² + 0,002×energy_proxy`. Code cập nhật ước lượng nhiệt gió hồi hai lượt trong quá trình chọn tổ hợp. Sau chọn lệnh nhóm, đồng bộ bơm và commit lệnh cuối cho nhận dạng.

### Vì sao không mô tả là MPC giống thermal_interval?

Trong class này, phần tối ưu dùng dự báo ngắn để chấm lệnh rời rạc với proxy; thermal_interval tính khoảng nhiệt H=2 rồi dùng mapping giải tích. Cùng có dự báo không nghĩa hai bài toán tối ưu giống nhau. `0,002` cũng không phải trọng số reward gateway.

### Ưu điểm / yếu

Ưu điểm là giữ lối fallback khi model chưa tin cậy, đồng thời có thể chọn off khi forecast cho phép. Hạn chế là proxy, lưới hành động thưa, mô hình công suất và counterfactual prediction có thể sai. Một AHU đáng tin và một AHU không đáng tin có thể chạy hai chế độ khác nhau trong cùng bước; không gọi toàn nhà đã “chuyển sang MPC” chỉ từ một can thiệp.

**Kết quả được lưu:** [notebook gốc](<../submission/submitted/smart-building-mpc.ipynb>), total **-61.656858200**, mean **-0.0071353846**, **8641 bước** tại gateway example Atlanta. Đây không phải điểm leaderboard; xem [bảng nguồn đầy đủ](submitted-notebooks.md).


<a id="thermal_interval"></a>

## 07. `thermal_interval` — Nền grey-box + RLS + khoảng nhiệt H=2

**Mã cần đọc:** [ZoneThermalModel](../smart_buildings/baselines/transfer_policy.py#L3375); [DelayedStateAdapter](../smart_buildings/baselines/transfer_policy.py#L3525); [AirWaterPlant](../smart_buildings/baselines/transfer_policy.py#L3591); [ThermalIntervalPolicy](../smart_buildings/baselines/transfer_policy.py#L3746).

### Phương pháp đầy đủ

Đọc mô hình và phương trình tại phần D. Một lượt `get_action` gồm: đọc lịch/observation → ghép nhãn và học RLS → bù trễ → ước lượng capacity → tạo khoảng nhiệt → optimal start nếu ngoài giờ → map plant → night flush/trim nếu phù hợp → chuẩn hóa và commit đúng lệnh đã phát.

### Vì sao tách planner và plant?

Planner trả lời “zone cần khoảng nhiệt nào?”, còn plant trả lời “làm sao thực hiện bằng các thiết bị dùng chung?”. Tách hai câu hỏi giúp xử lý giới hạn coil, airflow và áp suất thay vì xem mỗi action continuous như một biến độc lập.

Ở cooling, thử SAT `{285,287,289,291,293}` K. Hàm J proxy cộng công suất quạt/chiller với hệ số điện gần 2 so gas/reheat, kèm phạt lớn nếu nhiệt vượt upper bound. Hệ số này là gần đúng để chọn lệnh; không coi J là reward thật.

### Optimal start và capacity share

Khi còn dưới 36 h tới ca ngày thường, cứ mỗi 3 quyết định kiểm tra rollout, tối đa 192 bước. So free với khả năng khởi động trễ hơn bằng khoảng 75,2% công suất. Nếu không kịp thì conditioning ngay. Bản thermal_interval nền vẫn có thể phát full heating capacity khi đã bật preheat; đừng nhầm tỷ lệ dùng trong **phép thử** với công suất **được phát**.

### Các thành phần được triển khai và kiểm tra

Controller phối hợp prior từ hình học, RLS, disturbance nhanh, khoảng nhiệt và ánh xạ thiết bị. Nhóm kiểm tra timing, giao diện, ánh xạ và các thí nghiệm local. [Các stage local](../results/paper_v1r/step8_confirmation_building4/) ghi kết quả của implementation này trên những cửa sổ đã chạy; không thay cho kiểm định trên mọi điều kiện.

**Điểm yếu chính:** model tuyến tính gần đúng, coupling làm interval không chính xác tuyệt đối, forecast chưa có thời tiết tương lai, lịch có thể sai khi người đến muộn, và plant/simulator version có thể thay đổi. Các giả định của mô hình vẫn phải được kiểm tra trên dữ liệu và rollout tương ứng.

**Kết quả được lưu:** [notebook gốc](<../submission/submitted/smart-building-mpc-v1r.ipynb>), total **-24.871782788**, mean **-0.0028783454**, **8641 bước** tại gateway example Atlanta. Đây không phải điểm leaderboard; xem [bảng nguồn đầy đủ](submitted-notebooks.md).


<a id="aware"></a>

## 08. `aware` — Phân bố margin theo độ biến thiên sai số

**Mã cần đọc:** [ZoneThermalModel](../smart_buildings/baselines/transfer_policy.py#L3939); [heat_interval](../smart_buildings/baselines/transfer_policy.py#L4156).

### Khác state-cooling như thế nào?

`aware` dùng độ biến thiên residual của model để điều chỉnh độ bảo thủ tương đối giữa zone. Nó không dùng cùng cơ chế Q99 một phía và readiness/latch của nhánh state/dual. Không gom tất cả thành một tên “uncertainty-aware” rồi coi cùng thuật toán.

### Công thức chính

Model giữ `err_var`, `err_count`. Sau residual đã có:

```text
err_var ← err_var + (innovation² − err_var) / min(count,576)
σ_i = sqrt(max(err_var_i,10⁻⁶))
σ_ref = exp(mean(log(σ_i)))
raw_i = clip((σ_i/σ_ref)^0,8; 0,6; 1,6)
raw ← raw / mean(raw)
w_i = min(count_i/288,1)
scale_i = clip(1+w_i(raw_i−1); 0,6; 1,6)
```

Scale được áp vào margin tương ứng trong planner. Warm-up làm thay đổi xuất hiện dần, tránh vài lỗi đầu episode quyết định toàn bộ độ bảo thủ.

### Trực giác và ví dụ

Nếu zone A có residual ổn định hơn mặt bằng, scale có thể <1, giảm margin. Zone B khó dự báo có scale >1 để giữ thêm dự phòng. Chuẩn hóa scale về mean gần 1 là cách **phân bổ** chứ không chủ ý hạ margin toàn bộ nhà.

### Hạn chế

Sigma không phân biệt lỗi nóng hay lạnh. Chuẩn hóa theo các zone khác làm một zone đổi scale ngay cả khi sigma riêng không đổi. Mean scale gần 1 cũng không có nghĩa chi phí không đổi vì các zone có diện tích/capacity khác nhau. Log tốt hơn tuned không chứng minh uncertainty calibration chính xác hoặc tốt ở mọi building.

**Kết quả được lưu:** [notebook gốc](<../submission/submitted/smart-buildings-aware.ipynb>), total **-24.456475764**, mean **-0.0028302830**, **8641 bước** tại gateway example Atlanta. Đây không phải điểm leaderboard; xem [bảng nguồn đầy đủ](submitted-notebooks.md).


<a id="dual_risk"></a>

## 09. `dual_risk` — Adaptive margin cho cả phía nóng và lạnh

**Mã cần đọc:** [StateCoolingPolicy](../smart_buildings/baselines/transfer_policy.py#L4973); [DualRiskPolicy](../smart_buildings/baselines/transfer_policy.py#L5041).

### Tại sao mở rộng từ state-cooling?

Một building lạnh có thể tốn nhiều reheat; giảm cooling margin không giải quyết phần đó. Nhánh dual giữ logic cooling, thêm heating margin học từ phía lỗi có thể làm phòng lạnh hơn dự báo.

Vẫn lấy `e=T_observed−T_predicted`. Với heating, lỗi nguy hiểm là âm, nên dùng `risk_heat=max(0,Q99(−e))`. Công thức bản này:

```text
target_heat_margin = clip(2×risk_heat + 0,04; 0,10; 0,30)
```

Chỉ xét từ morning+3 tới trước evening−2, khi occupied, có≥24 lỗi, ổn định≥12 bước, accepted updates≥200, và sensor/current cao hơn low ít nhất 0,15 K. Margin giảm tối đa 0,02 K/bước. Nếu risk lớn, target có thể cao hơn margin mặc định0,23 K: adaptive không có nghĩa luôn giảm.

### Cập nhật planner, không chỉ đổi một biến tên margin

Khi margin sưởi đổi, `lo_kw` được dịch theo `(new_margin−LOW_MARGIN)/gain`, clip vào `[0, heating_capacity]`; `hi_kw` được nâng nếu cần để không nhỏ hơn `lo_kw`. Đây là nơi tham số nhiệt độ trở thành nhu cầu công suất.

### Hạn chế và quan hệ bản sau

Điều kiện ready ở bản này không được latch. Khi điều kiện dao động, margin có thể mất/được giảm liên tục, dẫn đến nhu cầu thêm hysteresis. Risk từ lịch sử ngắn không bảo đảm cover một đợt lạnh hoặc model drift mới.

**Kết quả được lưu:** [notebook gốc](<../submission/submitted/smart-buildings-dual-risk.ipynb>), total **-24.296137445**, mean **-0.0028117275**, **8641 bước** tại gateway example Atlanta. Đây không phải điểm leaderboard; xem [bảng nguồn đầy đủ](submitted-notebooks.md).


<a id="joint_economizer"></a>

## 10. `joint_economizer` — Bản cuối: chuỗi cải tiến và tối ưu gió hồi/gió ngoài

**Mã cần đọc:** [AdaptivePreheatPolicy](../smart_buildings/baselines/transfer_policy.py#L5798); [FlowMixPlant](../smart_buildings/baselines/transfer_policy.py#L5826); [JointEconomizerPlant](../smart_buildings/baselines/transfer_policy.py#L5851).

### 10.1. Đừng hiểu bản cuối chỉ có một sửa đổi

Notebook mang tên flow-mix nhưng chứa `JointEconomizerPlant`. Chuỗi hoạt động gồm tuned → state/dual/hysteresis → hourly feedback đã tune → adaptive preheat → FlowMixPlant → JointEconomizerPlant. Các cải tiến này nằm trong đúng source của bản cuối; không tự ghép những nhánh fail khác vào.

### 10.2. Bộ tham số hourly trong final

| Thành phần | Bản `hourly_heatlearn` đầu | Bản final |
| --- | ---: | ---: |
| Heating risk multiplier | 2 | 1,414 |
| Hourly EMA | 0,20 | 0,186 |
| Surplus target | 0,12 K | 0,086 K |
| Correction cap | 0,10 K | 0,138 K |
| Số mẫu hourly tối thiểu | 6 | 4 |

Các floor 0,08 K và guard/slew vẫn tồn tại. Bộ này được chọn bằng tìm kiếm hữu hạn rồi kiểm tra ngày khác; [selection](../results/paper_v1r/hourly_parameter_search/selection.json) không phải bằng chứng tối ưu toàn cục. Không dùng tham số final để giải thích ngược điểm của notebook hourly cũ.

### 10.3. Adaptive preheat: cần bao nhiêu nhiệt thay vì luôn hết công suất?

Giữ trigger optimal start dựa trên khả năng đạt band nếu chờ khởi động thêm một khoảng lead time. Khi một zone cần heating, rollout tới ca với free và unit, tối đa 192 bước:

```text
required_i = (comfort_low + 0,05 − free_at_start_i) / gain_to_start_i
preheat_request_i = clip(required_i; 0,4×capacity_i; capacity_i)
```

Tính lại khi đang preheat; phần sát giờ bắt đầu dùng logic nền theo thời gian còn lại. κ=0,752 vẫn có vai trò trong trigger/default request, không phải lúc nào công suất phát cũng bằng 0,752×capacity. Mức sàn40% là lựa chọn thiết kế, không là định luật rằng mọi coil đều hiệu quả nhất ở40%.

Mục tiêu là giảm preheat dư mà không đổi occupied control thành một policy mới hoàn toàn. Forecast tới ca vẫn đóng băng thời tiết ở hiện tại và có model error, nên có thể thiếu nhiệt nếu dự báo quá lạc quan.

### 10.4. Flow-mix sửa gần đúng nào?

Trung bình nhiệt độ không trọng số giả sử các zone đóng góp gió hồi như nhau. Nếu zone A nhận nhiều gió hơn B thì gió hồi phải nghiêng về A. Dùng `C_i` là airflow heat-capacity rate, tỷ lệ với lưu lượng:

```text
T_return = Σ(C_i T_i) / Σ(C_i)
T_mixed = r×T_return + (1−r)×T_out
T_supply = min(T_mixed, SAT)
```

Nhưng `C_i` lại phụ thuộc gió cấp, nhu cầu và giới hạn coil. Vì thế phải giải tự nhất quán:

1. Bắt đầu bằng một ước lượng return temperature.
2. Tính supply, airflow, discharge và coil/van theo khoảng nhiệt.
3. Dùng airflow vừa tìm tính lại return.
4. Lặp tối đa 8 lượt; nếu sai lệch return <0,001 K thì nhận. Không hội tụ thì quay về mapping parent.

Ví dụ hai zone 20°C và24°C, nhận 80%/20% lưu lượng: gió hồi theo trọng số là20,8°C, không phải trung bình22°C. Chênh này làm thay đổi mixed air và lượng reheat cần bù. Đây là ví dụ minh họa, không phải số đo của một building cụ thể.

Flow-mix không làm zone tự đổi nhiệt nhanh hơn; nó làm phép tính lệnh bớt sai về nhiệt độ không khí đầu vào. Local simulator và main upstream đã kiểm có airflow-weighted return; **không tự suy mọi gói Kaggle version luôn giống local**. Không dùng lỗi cân bằng nhiệt để tạo nhiệt miễn phí.

### 10.5. Joint economizer mở thêm biến nào?

Parent thường chọn tỷ lệ tuần hoàn theo công thức để mixed air chạm SAT khi trời đủ mát. Phương án đó giảm chiller nhưng không chắc tối ưu tổng fan/chiller/reheat. Final giữ baseline và xét:

```text
SAT ∈ {285,287,289,291,293} K
r ∈ {0; 0,35; 0,7}
```

Mỗi cặp tính lại flow-weighted mixing. Chỉ thay baseline nếu:

- Fixed-point hội tụ;
- Proxy cost thấp hơn (không dùng reward ẩn để chọn online);
- Với từng zone, mức thiếu `lo` và vượt `hi` không tăng theo mô hình.

Sau khi mọi nhóm chọn xong, tính lại `water_capacity`, pump head và van **toàn nhà**. Nếu chỉ thay airflow mà giữ van/bơm cũ thì kế hoạch vật lý đã không còn nhất quán.

**Tại sao không mở gió ngoài hết cỡ?** Gió ngoài có thể giúp làm lạnh nhưng tăng exhaust fan và khiến zone khác cần reheat; tuần hoàn nhiều có thể giảm phần đó nhưng tăng chiller. Phải so cả tổ hợp, không chỉ xem outside có thấp hơn inside không. Đây là phạm vi mô phỏng hiện tại, không tự bỏ qua yêu cầu thông gió/độ ẩm của một hệ thực.

### 10.6. Bằng chứng và giới hạn

[Shadow screen](../results/paper_v1r/joint_economizer_screen/summary.json):72 timestamp trên trace cũ,254 AHU decisions,79 lựa chọn đổi; cost proxy giảm 0,37243%. **Chưa phải gain reward.**

[Paired pilot](../results/paper_v1r/joint_economizer_pilot/decision.json):20/3×576 bước giảm loss0,13794%, comfort tăng nhẹ nhưng energy/carbon giảm đủ bù.13/3×864 bước không đổi trong sai số số học. Không được gọi cả hai case đều cải thiện.

Gate so với0 ban đầu chặn ở relative8,88×10⁻¹⁵ do roundoff khi đọc CSV. Initial decision được giữ, tolerance cuối10⁻¹² chỉ để nhận equality; không đổi controller hoặc chạy lại nhằm chọn điểm đẹp.

Snapshot cuối có total−23,762197200114315/8641, mean khoảng−0,0027499360. Log−0,0027 là làm tròn, không phải mean chính xác−0,00274000. Bản cuối tốt hơn các log đã lưu của chuỗi chính nhưng chưa chứng minh từng thành phần đều cần thiết hoặc sẽ tốt trên mọi building ẩn.

**Kết quả được lưu:** [notebook gốc](<../submission/submitted/smart-buildings-flow-mix.ipynb>), total **-23.762197200**, mean **-0.0027499360**, **8641 bước** tại gateway example Atlanta. Đây không phải điểm leaderboard; xem [bảng nguồn đầy đủ](submitted-notebooks.md).


<a id="fine_sat_preheat"></a>

## 11. `fine_sat_preheat` — Fine SAT search và JIT preconditioning

**Mã cần đọc:** [FineSupplyPlant](../smart_buildings/baselines/transfer_policy.py#L6473); [FineSupplyPreheatPolicy](../smart_buildings/baselines/transfer_policy.py#L6523).

### Cơ chế 1: tìm lệnh cooling chi tiết hơn

Từ nghiệm nền, `FineSupplyPlant` xét SAT từ 285 đến293 K, bước `SAT_STEP_K=1`. Nếu economizer share thấp hơn0,7, `TRY_MAX_RECIRC=True` cho thử thêm r=0,7. Chỉ nhận khi cost giảm hơn `MIN_REL_GAIN=0,0002` (0,02%). Tính lại bơm/van nếu có đổi.

Nhánh này có cả lựa chọn tuần hoàn bổ sung nhưng **không phải final joint economizer**: không cùng tập ba r, không có cùng FlowMixPlant tự nhất quán và không có cùng toàn bộ lớp hourly/final. Không kết luận hai bản “giống hệt, chỉ khác tên”.

### Cơ chế 2: JIT optimal start

Sau free/unit rollout, tính lượng heating/cooling cần để đạt band tại ca. Công suất preconditioning có safety factor `1+0,15`; clip về capacity. Chỉ dùng khi còn hơn12 bước (1 h) trước ca, bỏ yêu cầu rất nhỏ dưới0,05 kW. Gần ca giữ cách xử lý nền thay vì tiếp tục dùng quyết định JIT xa giờ.

### Vì sao có thể tốt / vì sao không khẳng định nguyên nhân?

SAT grid mịn có thể tìm một trade-off bị lưới thưa bỏ qua; preheat sizing có thể giảm overconditioning. Nhưng notebook bật cả hai (`USE_FINE_SEARCH=True`, `USE_JIT_START=True`), nên log chỉ chứng minh kết quả của tổ hợp. Không có ablation ở đây để nói riêng JIT hoặc riêng fine-SAT tạo bao nhiêu gain. Risk đặc biệt là proxy và forecast tới giờ ca không phản ánh đúng nhiệt tích trữ/coupling.

**Kết quả được lưu:** [notebook gốc](<../submission/submitted/smart-buildings-v1r-plus.ipynb>), total **-24.583236243**, mean **-0.0028449527**, **8641 bước** tại gateway example Atlanta. Đây không phải điểm leaderboard; xem [bảng nguồn đầy đủ](submitted-notebooks.md).


<a id="schedule_refined"></a>

## 12. `schedule_refined` — Preset schedule_refined và tập refinement mép lịch/plant

**Mã cần đọc:** [ScheduleRefinedPolicy](../smart_buildings/baselines/transfer_policy.py#L7156); [SubmissionPolicy](../smart_buildings/baselines/transfer_policy.py#L7288).

### Đây là một implementation/preset riêng

Adapter khởi tạo `ScheduleRefinedPolicy` với `POLICY_PRESET='schedule_refined'`, `CONFIG_OVERRIDES={}`. Registry giữ đúng cấu hình đó. Không coi tên “v7” hay comment nêu một mức điểm là kết quả đã đo.

### Feature toggle thực đang chọn

| Toggle | Preset hiện tại | Mục đích |
| --- | --- | --- |
| fine_sat_grid | bật | Thử SAT chi tiết hơn thay lưới nền |
| afternoon_cool_margin | bật | Giảm độ bảo thủ cooling trong giai đoạn sau giờ đầu |
| ignore_evening_occ_lag | bật | Tránh bật lại do occupancy sensor còn dư sau giờ đóng |
| opt_start_kappa_heat | bật | Công suất heat khi optimal start theo share thay vì luôn full |
| cooling_day_from_last_occ | bật | Dùng ngày có người gần nhất để suy nhu cầu flush |
| short_holiday_wait | bật | Rút thời gian chờ holiday khi lịch sử arrivals cho phép |
| cold_mix_reheat_floor | bật | Tránh gió trộn quá lạnh ở các zone nhận minimum flow |
| extreme_cold_preheat_floor | bật | Bảo vệ trước ca trong điều kiện rất lạnh |
| boiler_idle_setback | bật | Giảm water target sau thời gian không dùng, phục hồi khi reheat |
| adaptive_heat_margin | **tắt** | Không được ghi rằng preset này đang học heating margin |

Các guard và điều kiện ngoài trời/thời gian nằm trong implementation này; không lấy một ngưỡng từ final hourly để gán sang v7.

### Trade-off cần viết đúng

Holiday wait ngắn giảm chạy vô ích khi vắng nhưng có nguy cơ gọi nhầm ngày người đến muộn. Cold protection giảm thiếu nhiệt nhưng tốn năng lượng ngoài giờ. Boiler setback có động học làm nóng lại. Vì nhiều toggle cùng bật, không có cách quy điểm cho riêng một toggle nếu chưa ablate. File hiện không có gateway output nên chỉ mô tả phương pháp/cấu hình, không xếp hạng hiệu quả.

**Kết quả được lưu:** [notebook gốc](<../submission/submitted/smart-building-v1r-v7.ipynb>) chưa có output gateway để xác minh total/mean. Việc có tên trong danh sách đã nộp không thay thế bằng chứng về điểm; không dùng con số ở comment/title làm kết quả đo.


<a id="pressure_v4"></a>

## 13. `pressure_v4` — Áp suất theo damper lớn nhất, không thêm dwell

**Mã cần đọc:** [TransferPolicyV4PressureOnly](../smart_buildings/baselines/transfer_policy.py#L7450).

### Vấn đề của luật trước

Áp suất AHU không nên cao như nhau khi chỉ cần ít gió và khi nhiều zone yêu cầu gió. Quạt dùng công suất phụ thuộc cả lưu lượng lẫn áp suất; giảm áp suất có thể giảm điện nhưng đồng thời giảm khả năng cấp gió.

### Luật chính xác của notebook này

Gọi V3 để lấy kế hoạch trước, đổi damper action chuẩn hóa về độ mở vật lý, tìm `d_max` trong nhóm:

```text
Nếu AHU chạy: P = max(200; 2000×d_max) Pa
Nếu AHU tắt: P = 0
```

Không thêm thời gian giữ trạng thái/dwell; quyết định chạy vẫn từ V3. Vì vậy tên registry `pressure_v4` chỉ bản pressure-only, không phải một bản V4 gộp mọi thử nghiệm cũ.

### Phân biệt với thermal_interval

Ở thermal_interval, áp suất có dạng bình phương theo tỷ lệ airflow yêu cầu/design để đủ flow. Ở V4 này là **tuyến tính theo max damper**, không tự thay công thức khi viết báo cáo. Áp suất thấp nhất 200 Pa là floor của luật đang dùng, không phải mức tối thiểu vật lý phổ quát cho mọi HVAC.

**Giới hạn:** khi giảm áp suất thì cùng damper không giữ nguyên airflow; điểm tốt hơn không đồng nghĩa mọi phòng đều hồi nhiệt nhanh hơn. Điều khiển từ cảm biến trễ vẫn có thể phản ứng muộn. Không suy toàn bộ gain so V3 là do giảm kWh nếu chưa tách reward components.

**Kết quả được lưu:** [notebook gốc](<../submission/submitted/smart-building-wind-pressure.ipynb>), total **-119.784603112**, mean **-0.0138623543**, **8641 bước** tại gateway example Atlanta. Đây không phải điểm leaderboard; xem [bảng nguồn đầy đủ](submitted-notebooks.md).


<a id="rule_v3"></a>

## 14. `rule_v3` — Giảm airflow ở zone cần sưởi

**Mã cần đọc:** [TransferPolicyV3](../smart_buildings/baselines/transfer_policy.py#L7606).

### Giả thuyết

Để sưởi, không nhất thiết tăng gió cùng tỷ lệ với reheat. Nhiều gió hơn làm tăng quạt và phần không khí ngoài trời lạnh cần gia nhiệt. Thử giảm airflow nhưng giữ yêu cầu van sưởi có thể giảm chi phí mà vẫn đủ heat.

### Cách làm cụ thể

Gọi V2 trước. Với zone `T<T_heating_setpoint`, thay damper bằng:

```text
damper_request = 0,5×min((T_low−T)/FULL_DEMAND_K,1)
```

Van reheat, SAT, áp suất và quyết định AHU/bơm không được thay trực tiếp ở lớp V3. Cooling-only zone giữ lệnh từ V2. Sau đó simulator vẫn có damper/ventilation floor và giới hạn trao đổi coil.

### Ví dụ và điều cần tránh nói sai

Nếu V2 yêu cầu damper0,6 thì V3 muốn0,3 trong zone heating. Nhưng không thể viết “giảm 50% airflow thực ở toàn nhà”: áp suất, floor và trạng thái AHU cũng tác động. Tương tự, giữ van không có nghĩa giữ đúng kW nhiệt vì hiệu quả coil phụ thuộc airflow/nước.

V3 này là thử **heating airflow scale**, không phải điều khiển bơm theo valve hoặc pressure-only; các ý tưởng đó dễ bị gọi nhầm khi chỉ nhớ tên version. Ưu điểm là một thay đổi dễ ablate; điểm yếu là có thể thiếu công suất lúc lạnh sâu hoặc phục hồi chậm.

**Kết quả được lưu:** [notebook gốc](<../submission/submitted/smart-building-yann.ipynb>), total **-174.413034015**, mean **-0.0201843576**, **8641 bước** tại gateway example Atlanta. Đây không phải điểm leaderboard; xem [bảng nguồn đầy đủ](submitted-notebooks.md).


<a id="hourly_heatlearn"></a>

## 15. `hourly_heatlearn` — Học surplus sưởi theo giờ và zone

**Mã cần đọc:** [DualRiskPolicy](../smart_buildings/baselines/transfer_policy.py#L8255); [HourlyHeatPolicy](../smart_buildings/baselines/transfer_policy.py#L8317).

### Vấn đề còn lại sau dual/hysteresis

Sai số forecast nhỏ vẫn có thể đi kèm zone thường xuyên ấm hơn biên thấp trong lúc đang sưởi. Risk margin xử lý bất định dự báo, còn surplus feedback xử lý vị trí nhiệt thực sau điều khiển; hai tín hiệu không giống nhau.

### Dữ liệu được học

Mỗi zone giữ 24 slot theo giờ: `hourly_surplus[hour,zone]` và `hourly_samples`. Surplus là nhiệt độ đã quan sát trừ comfort_low. Chỉ học khi zone đã ready, số liệu hữu hạn và hàng đợi lệnh xác nhận đã có heat command `Q>0,1 kW` đủ trễ (2 bước). Không dùng heat của chính quyết định chưa tác động để giải thích nhiệt độ hiện tại.

### Công thức bản hourly ban đầu

```text
s_hour ← s_hour + 0,20×(measured_surplus−s_hour)
correction = clip(s_hour−0,12; 0; 0,10) K
target_heat_margin ← max(0,08; risk_margin−correction)
```

Cần ít nhất 6 mẫu trong slot, đủ các điều kiện ready và sensor/current trên low+0,12 K. Giảm margin vẫn chịu slew0,02 K/bước. Cooling floor của chuỗi này là0,08 K; cửa sổ heating tới evening−1, không giống bản dual-hysteresis đầu.

### Ví dụ

Surplus EMA0,20 K → correction0,08 K. Nếu risk-based margin 0,18 K thì target có thể về0,10 K; nếu trừ xuống0,04 thì floor chặn ở0,08 K. Một giờ chưa đủ mẫu không được giảm chỉ vì giờ khác đã có dữ liệu tốt.

### Điểm yếu / khác bản final

Slot theo giờ có thể học chậm, số mẫu liên tiếp không độc lập, và hôm nay có thể khác hôm trước. Surplus cảm biến không phải comfort regret được gán occupancy từng zone. Bộ final đổi risk multiplier/EMA/target/cap/samples, thêm adaptive preheat/flow-mix/joint search; do đó không gọi bản hourly ban đầu là toàn bộ đóng góp final.

**Kết quả được lưu:** [notebook gốc](<../submission/submitted/smart-learning-heatlearn.ipynb>), total **-24.051770722**, mean **-0.0027834476**, **8641 bước** tại gateway example Atlanta. Đây không phải điểm leaderboard; xem [bảng nguồn đầy đủ](submitted-notebooks.md).


<a id="fail_startup_memory"></a>

## 16. `fail_startup_memory` — Thất bại: nhớ thiếu nhiệt đầu ca

**Mã cần đọc:** [StartupMemoryPolicy](../smart_buildings/baselines/transfer_policy.py#L9084).

### Giả thuyết và cách thử

Nếu cùng zone lạnh ở đầu ca hai ngày liên tiếp, forecast preheat có thể đang quá lạc quan. Thêm một reserve theo thiếu hụt lịch sử dường như là cách nhẹ để khắc phục mà không tăng heat cho mọi zone.

Controller ghi nhiệt độ đầu giờ sáng, chỉ commit ngày khi đã quan sát có người. Giữ hai đầu ca gần nhất; nếu cả hai thiếu dưới low−0,05 K, reserve là thiếu hụt trung bình clip tối đa 0,20 K. Reserve cộng vào cả trigger và target adaptive preheat cho ca sau. Không fit trước từ cả tháng hoặc hard-code zone nào lạnh.

### Kết quả và cách hiểu

[Paired pilot](../results/paper_v1r/startup_memory_pilot/decision.json),864 bước 13–16/3: loss **0,005575533410 → 0,005581024072**, xấu hơn **0,09848%**. Comfort gần như không đổi; energy/carbon tăng. Vì không qua gate nên dừng, không quét reserve/cap tiếp để tìm một đoạn đẹp.

Giả thuyết “có thiếu nhiệt lặp lại” chưa đủ để kết luận “thêm nhiệt trước ca làm total loss tốt hơn”. Chi phí heat tăng có thể lớn hơn giá trị comfort được cải thiện; trong phép thử này comfort thậm chí không đổi đáng kể. Không quy riêng cho timing hay reserve cap khi chưa ablate.

**Bài học được giữ:** ưu tiên hiểu thiết bị/phép map và chấm toàn bộ gồm preheat, không chỉ giờ occupied. Đây là lý do fail hữu ích cho báo cáo, không là một phương pháp nên bật trong final.


<a id="fail_implicit_airside"></a>

## 17. `fail_implicit_airside` — Thất bại: forecast tốt hơn nhưng control xấu hơn

**Mã cần đọc:** [ImplicitAirsideAdapter](../smart_buildings/baselines/transfer_policy.py#L9875); [ImplicitAirsidePlant](../smart_buildings/baselines/transfer_policy.py#L9909).

### Giả thuyết và mô hình sửa

Heat theo gió phụ thuộc chênh nhiệt với zone. Nếu zone đổi nhiệt trong bước, tính hoàn toàn theo đầu bước khác với air-side exchange được solver local giải implicit. Thử học bằng heat ở nhiệt độ cuối bước đã quan sát, và khi dự báo giải gần đúng dạng:

```text
ΔT = (other_drift + gain×C×(T_discharge−T_start)/1000)
      / (1 + gain×C/1000)
```

Nhãn cuối bước chỉ dùng khi nó đã tới. Pilot còn có 2 lượt hiệu chỉnh mapping từ khoảng nhiệt net sang tham chiếu đầu bước; fallback về mapping parent khi forecast biến động vượt0,5 K. Đây là model thấp bậc, không phải toàn bộ lưới/ROM của simulator.

### Hai tầng bằng chứng cho kết luận khác nhau

1. [Replay audit](../results/paper_v1r/implicit_airside_audit/summary.json): cùng chuỗi command cũ, current MAE giảm 2,41%/2,85%, issued-next MAE giảm 1,80%/1,85% trên hai đoạn thời gian; P95 cùng giảm. Đây là dự báo trên **trajectory tuned cũ**, không phải rollout controller mới.
2. [Pilot vòng kín](../results/paper_v1r/implicit_airside_pilot/decision.json):864 bước, loss **0,005569453449 → 0,005595357252**, xấu **0,46510%**. Comfort **0,000410867033 → 0,000455585786**; điện/carbon giảm rất ít, không đủ bù.

### Bài học và điều không được suy ra

Khi đổi lệnh, trajectory/model updates cũng đổi, nên thắng trên data replay chưa chứng minh thắng trong closed loop. Forecast metric không phải reward. Vì pilot đổi cả observer/identification và mapping, chưa thể quy fail cho một phần riêng hoặc kết luận mọi cách mô hình implicit đều tệ. Giữ code làm đối chứng, không ghép vào final, không chạy tiếp cửa sổ thứ hai sau gate fail.

---

## F. Bằng chứng cho thấy gì và chưa cho thấy gì?

### F.1. Nguồn kết quả

| Loại file | Dùng để làm gì | Không dùng để kết luận gì |
| --- | --- | --- |
| Notebook nguyên bản + output | Xác định đúng code/preset và log đã lưu | Không tự suy leaderboard hoặc số lần submit |
| reward_components.csv | Tính comfort/energy/carbon và loss trên đoạn chạy đó | Không so total giữa các số bước khác nhau |
| protocol/hash/source snapshot | Xác định nguồn, scenario, restart và phiên bản đã chạy | Hash cũ không tự khớp module sau hợp nhất mã |
| Replay/forecast audit | Kiểm timing, dự báo, tác dụng của biến đổi trên cùng input | Không coi là tác dụng nhân quả lên reward mới |
| Paired rollout | So candidate/baseline cùng điều kiện | Không biến cửa sổ đã chọn thành holdout độc lập |

Các path/hash trong kết quả trước dọn là **provenance lịch sử**; một số script tạo kết quả đã bỏ. Không sửa hash cũ thành hash module mới rồi nói là vừa chạy lại. Tài liệu này không tạo ra kết quả mới.

### F.2. Kiểm tra hợp nhất mã không phải kiểm tra hiệu năng

**Cấu trúc mới nhất:** đã chuyển từ lưu chuỗi/exec sang class/hàm Python trực tiếp. Xem [kiểm tra direct_python](../results/direct_python/verification.json) cho lần chuyển này; báo cáo đổi tên/hợp nhất trước đó là lịch sử, không lấy hash cũ xác minh file mới.

**Kiểm tra mới nhất sau đổi tên:** [descriptive_names/verification.json](../results/descriptive_names/verification.json) xác nhận 17 controller khớp action nguồn gốc trên 144 input mỗi bản, khớp kiểm tra tòa nhà thứ hai, 8 unit test qua và smoke 2 bước không đổi reward. Mã dùng tên phương pháp mới; notebook và Downloads không sửa. Các báo cáo hợp nhất cũ phía dưới là lịch sử, không dùng hash module cũ để xác minh file hiện tại.

[Verification](../results/policy_consolidation/verification.json) xác nhận 15 notebook nguyên byte,17 controller khớp action trên 144 input mỗi bản, khởi tạo/action đầu ở building thứ hai cũng khớp,8 unit test qua và smoke2 bước bản cuối khớp notebook. Điều đó kiểm **không đổi thuật toán khi gom code**.

144 input gồm 96 input liên tiếp và48 input lấy theo thời điểm khác để chạm các nhánh lịch. Phần nhảy thời điểm không phải một episode vật lý mới; không chấm reward từ replay này. Smoke2 bước kiểm đường chạy, không đo lại điểm tháng.

### F.3. Gợi ý cách viết phần đóng góp trong báo cáo

- Kiến trúc nền: mô hình grey-box, RLS, bù trễ, interval planner, phương trình thiết bị và điều khiển theo lịch; giải thích vai trò của từng thành phần và các giả định hoạt động.
- Thiết kế được nhóm triển khai và đánh giá trong chuỗi này: luật đời đầu, guard/model learning, margin theo rủi ro/trạng thái, hysteresis, hourly surplus feedback, tìm tham số hữu hạn, adaptive preheat, flow-weighted plant mapping và joint economizer.
- Không nhận mọi ý tưởng trên là phát minh học thuật mới; cần viết rõ **cụ thể đã thay gì trong implementation đang dùng** và dẫn đúng code/kết quả.
- Gọi một thay đổi là cải thiện score chỉ khi có rollout/log tương ứng. Nêu trade-off comfort tăng nếu tổng loss giảm nhờ năng lượng, không che chỉ số xấu đi.
- Không khẳng định final tốt hơn trên mọi tòa nhà hoặc đã đạt chính xác một ngưỡng chỉ vì gateway in4 chữ số thập phân.

## G. Cách chọn, chạy và đọc/sửa mã

```python
from smart_buildings.baselines.transfer_policy import TransferPolicy

final_policy = TransferPolicy(metadata, action_spec)
baseline = TransferPolicy(metadata, action_spec, method="thermal_interval_tuned")
failed_control = TransferPolicy(metadata, action_spec, method="fail_implicit_airside")
action = final_policy.get_action(obs)
```

Từ repo root, ví dụ local:

```powershell
.venv/Scripts/python.exe -m smart_buildings.evaluate --policies joint_economizer thermal_interval_tuned --buildings building_train_1 --weathers atlanta_2 --steps 288
.venv/Scripts/python.exe -m unittest smart_buildings.baselines.transfer_policy_test
```

288 bước là smoke, không đại diện30 ngày. Không cần chạy lại mọi bản mỗi khi sửa docs. Baseline starter-kit `bang_bang`, `fixed_setpoint`, `pid`, `pid_water`, `all_off` vẫn được giữ; module policy đời cũ được thay bằng registry15+2 này.

Để đọc một bản:

1. Tìm ID trong `METHODS` và xác nhận source/preset, đừng chỉ dựa tên file.
2. Đọc phần phương pháp trong tài liệu và theo link class/hàm tới định nghĩa Python đúng trong `_build_<method>`.
3. Kiểm tra khu vực phương pháp đang sửa; những helper giống tên ở khu vực khác là implementation của bản khác, không tự đồng bộ.
4. Nếu sửa bản mới, tạo entry/source mới hoặc quản lý version rõ; không sửa notebook snapshot đang làm bằng chứng.
5. Kiểm normalization, số chiều, timing và action trước khi đo điểm. Sau đó mới paired rollout với ngân sách hợp lý.

Việc hợp nhất mã từ notebook đã hoàn tất; công cụ chuyển đổi một lần đã được bỏ khỏi dự án. [Source manifest](../results/policy_consolidation/source_manifest.json) và [equivalence](../results/policy_consolidation/equivalence.json) lưu bằng chứng đối chiếu việc hợp nhất.

## H. Thuật ngữ nhanh

| Thuật ngữ | Nghĩa trong dự án |
| --- | --- |
| Grey-box | Model có cấu trúc vật lý đơn giản nhưng hệ số học từ dữ liệu |
| RLS | Recursive Least Squares, cập nhật hệ số theo transition đã quan sát |
| MPC / receding horizon | Dự báo để chọn lệnh rồi lập kế hoạch lại ở bước sau; các phiên bản có cấu trúc tối ưu khác nhau |
| Margin | Khoảng đệm bên trong comfort band, không phải thay comfort band chính thức |
| Quantile99 / Q99 | Phân vị99% của bộ mẫu lỗi, không phải lời bảo đảm xác suất99% |
| Hysteresis / latch | Điều kiện vào/giữ/ra khác nhau để hạn chế chuyển trạng thái do nhiễu |
| EMA | Trung bình mũ, trọng số cao hơn cho dữ liệu gần đây |
| Excitation | Input đã biến thiên đủ để học đáp ứng, không chỉ có nhiều mẫu |
| Proxy cost | Hàm chi phí gần đúng nội bộ để chọn lệnh; khác reward thật |
| Paired test | Hai controller chạy cùng điều kiện để giảm nhiễu so sánh |
| Ablation | Chỉ bỏ/thêm một thành phần để xác định vai trò của nó |
| Counterfactual forecast | Dự báo kết quả của hành động khác với hành động đã thực hiện |
| Leakage | Dùng thông tin tương lai/ẩn khi quyết định hoặc học trước lúc nhãn tới |

## I. Tài liệu tham khảo và nguồn bằng chứng

Nguồn học thuật, phạm vi sử dụng và quan hệ giữa tên lịch sử/tên hiện tại được gom ở [tài liệu tham khảo](references.md). Các mục phương pháp phía trên giải thích trực tiếp cơ chế, không dùng nhãn phiên bản từ nguồn ngoài để thay cho mô tả kỹ thuật.
Các phép đo vẫn đối chiếu với [notebook và output nguyên bản](submitted-notebooks.md); đổi tên không tạo ra một thuật toán mới hoặc một kết quả mới.

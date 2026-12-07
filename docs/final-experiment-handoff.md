# Kịch bản bàn giao cuối: bằng chứng ML và tác dụng của các cải tiến HVAC

**Ngày chốt: 06/12/2026. Đối tượng: người/agent tiếp nhận dự án để triển khai công cụ và chạy thực nghiệm.**

Đây là đặc tả kỹ thuật, không phải các chức năng đã có. File [final_evidence_plan.json](../experiments/final_evidence_plan.json) là ma trận máy đọc **chưa được runner hiện tại hỗ trợ**. Không đưa file này vào runner cũ rồi giả định chạy được.

## 1. Mục tiêu, phạm vi và nguyên tắc dừng

Bổ sung bằng chứng cho báo cáo môn ML theo chuỗi: vấn đề quan sát được → giả thuyết → thay đổi đúng cơ chế → kết quả trước/sau → đánh đổi và giới hạn. Không tìm tham số mới, không tạo policy để tăng leaderboard, không chạy Kaggle. Dùng cách gọi “trước cải tiến/sau cải tiến”; vẫn giữ nguồn tham khảo.

Phải phân biệt ba loại kết luận:

1. **So sánh controller:** bản nào tốt hơn toàn bộ, có thể khác nhiều yếu tố.
2. **Can thiệp cùng code:** chỉ bật/tắt một cơ chế; tác dụng có điều kiện trên nền đang giữ lại, không phải phần trăm đóng góp duy nhất có thể cộng các cơ chế lại.
3. **Giải thích cơ chế:** telemetry có xác nhận cơ chế thay đổi action và hiện tượng dự kiến không. Điểm tốt hơn chỉ riêng nó chưa chứng minh đường truyền cơ chế.

Không hứa mọi cải tiến phải thành công. Điểm xấu, không kích hoạt, không đổi action hoặc không đổi loss đều phải giữ. Không tự đổi scenario, thời lượng hoặc ngưỡng để tìm kết quả thuận lợi. Dừng ngay khi phát hiện bug, leakage, toggle không cô lập, action sai hoặc hash không hợp lệ; sửa công cụ trước khi chạy tiếp. Không tự chạy lại toàn bộ sau một lỗi ở một lượt.

## 2. Bằng chứng đã có: giữ và tái sử dụng

- [report_suite](../results/report_suite/): A gồm 8 controller × 4 scenario × 864 bước; B gồm 3 controller × 4 scenario × 2.016 bước. Tổng 44 lượt/51.840 bước.
- [report_extension](../results/report_extension/): C1 gồm cả bốn baseline controller và all_off trên A; C2 là joint mapper on/off trên hai scenario. Tổng 24 lượt/20.736 bước.
- C2 hiện **không đổi loss/action**, không được tự tuyên bố joint có ích. Không chạy lại C2 chỉ để thay kết quả.
- Notebook gốc, manifest và [log gateway](submitted-notebooks.md) là bằng chứng lịch sử, không trộn với local khác thời lượng/backend.
- Kiểm tra tương đương code/notebook hiện có là hồi quy trên đầu vào đã thử, không phải bằng chứng hiệu năng hoặc học hội tụ.

Không xóa raw cũ, các attempt lỗi, counterexample hoặc các nhánh thất bại được giữ có chủ ý. Không sửa kế hoạch đóng băng để hợp thức hóa cache. Không chạy [consolidate_policies.py](../experiments/consolidate_policies.py): script này ghi đè module và có thể làm mất hook nếu đã thêm.

## 3. Danh sách thiếu và phép thử tương ứng

| Thiếu bằng chứng | Cách bổ sung | Khối |
| --- | --- | --- |
| Lợi ích riêng của cập nhật hệ số RLS | Cùng controller, theta cập nhật/đóng băng | ML |
| Sai số dự báo ngoài mẫu theo thời gian | Dự báo phát trước nhãn + replay trace chung; persistence/prior/online | PRED, dùng dữ liệu ML, không thêm rollout |
| V2→V3→V4 trong cùng điều kiện | So ba bản, xác minh quan hệ code và log physical command | EARLY |
| Cooling margin thích nghi có tác dụng gì | State cooling bật/tắt riêng can thiệp margin | COOL |
| Thêm risk phía sưởi có ích không | Dual risk bật/tắt riêng heating-risk margin | HEAT |
| Vùng trễ có thực sự xử lý dao động readiness | Cùng dual hysteresis, latch bật/tắt | LATCH |
| Feedback theo giờ có giảm dư sưởi | Cùng hourly controller, correction bật/tắt | HOURLY |
| Preheat thích nghi có giảm công suất dư | Cùng bản cuối, adaptive request bật/tắt | PREHEAT |
| Flow-mix có cải thiện mapping | Cùng bản cuối, flow-weighted return bật/tắt và joint tắt ở cả hai phía | FLOW |
| Baseline phù hợp cửa sổ bảy ngày mới | Chạy đủ 5 đối chứng trên đúng hai scenario ML | BASE7 |
| Thiếu số liệu tổng hợp chẩn đoán | Phân tích raw cũ và telemetry mới, không mô phỏng thêm | ANALYSIS |
| Tương đương notebook với code sau instrumentation | Replay có trạng thái trước khi rollout | PREFLIGHT |

Giữa MPC và interval là so sánh kiến trúc, không thể dùng một toggle nhỏ để chứng minh mọi nguyên nhân. Các nhánh aware, fine_sat_preheat, schedule_refined, adaptive_rls là khảo sát/nhánh song song: chưa cần chạy lại tất cả để giả lập một chuỗi tuyến tính. Không có output thì ghi chưa đánh giá.

## 4. Khóa ma trận trước khi chạy

### 4.1. Các scenario

S2 dùng cho các phép can thiệp chính, cố định từ bây giờ:

- `building_train_1/fairbanks_1` — một trường hợp lạnh.
- `building_train_2/singapore_1` — một trường hợp nóng ẩm trên tòa nhà khác.

S4 dùng EARLY và ghép C1:

- `building_train_1/fairbanks_1`
- `building_train_1/phoenix_5`
- `building_train_2/denver_8`
- `building_train_2/singapore_1`

Không có ID hoặc nhãn khí hậu nào được đưa vào policy để đổi cách điều khiển. Scenario chỉ là danh sách đánh giá. Vì S2 có building và climate cùng đổi, không tách riêng được hiệu ứng building khỏi climate; báo cáo kết quả từng case, không suy tác dụng cho toàn bộ khí hậu. Những case này đã có lịch sử phát triển, không gọi là unseen.

### 4.2. Ma trận tổng

| Khối | Method nền | Hai phía/cấu hình | Case | Bước/lượt | Lượt logic | Bước logic |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| ML | joint_economizer | default / theta_frozen | S2 | 2.016 | 4 | 8.064 |
| COOL | state_cooling | default / cooling_off | S2 | 864 | 4 | 3.456 |
| HEAT | dual_risk | default / heatingrisk_off | S2 | 864 | 4 | 3.456 |
| LATCH | dual_hysteresis | default / latch_off | S2 | 864 | 4 | 3.456 |
| HOURLY | hourly_heatlearn | default / hourly_off | S2 | 2.016 | 4 | 8.064 |
| PREHEAT | joint_economizer | default / adaptive_preheat_off | S2 | 2.016 | 4 | 8.064 |
| FLOW | joint_economizer | joint_off_flow_on / joint_off_flow_off | S2 | 864 | 4 | 3.456 |
| EARLY | rule_v2, rule_v3, pressure_v4 | Ba controller gốc | S4 | 864 | 12 | 10.368 |
| BASE7 | 4 baseline + all_off | Controller gốc | S2 | 2.016 | 10 | 20.160 |

**FLOW quan trọng:** tắt joint ở cả hai phía để không khiến parent lookup của joint thay đổi ngoài ý định khi tắt flow-mix. Vì vậy không dùng nguyên bản final-default làm nhánh flow-on. Định nghĩa variant của FLOW trong JSON phải đúng hai tên trên.

ML/PREHEAT dùng chung hai lượt default bảy ngày với telemetry đầy đủ. Tổng sau dedup: **48 lượt duy nhất / 64.512 bước**. Nếu tám lượt V2/V4 trong A được chấp nhận dùng lại: **40 lượt mới / 57.600 bước**. Đây là ngân sách toàn bộ phần bổ sung, không phải phải chạy liên tục một phiên. Không trừ thêm cache hoặc cắt prefix bảy ngày nếu chưa có kế hoạch kiểm tra tương thích riêng.

### 4.3. Chạy theo từng tầng ngân sách

- **Tầng 0:** audit, test toggle, replay; không rollout dài.
- **Tầng 1:** ML + PRED + BASE7. 14 lượt mới, 28.224 bước. Trả lời câu hỏi ML và đối chứng bảy ngày.
- **Tầng 2:** COOL + HOURLY + FLOW. Thêm 12 lượt, 14.976 bước. Củng cố các refinement ở giai đoạn sau.
- **Tầng 3:** HEAT + LATCH + PREHEAT + EARLY. Nếu cache EARLY hợp lệ, thêm 14 lượt mới, 14.400 bước. Hoàn thiện giải thích các cơ chế còn lại.

PREHEAT chỉ chạy hai lượt off vì default đã có ở tầng 1. Nếu không chạy hết tầng 3 thì báo cáo chỉ kết luận nhân quả cho những khối thực sự hoàn thành; không coi mô tả ý tưởng là kết quả. Dừng sau mỗi tầng để bàn giao bảng, số thời gian/ước tính phần còn lại và chờ người dùng quyết định tiếp. Không tự chạy ngoài tầng đã giao.

## 5. Định nghĩa can thiệp ở mức code

Mã nền nằm trong [transfer_policy.py](../smart_buildings/baselines/transfer_policy.py). Các helper và hằng số nằm trong scope `_build_<method>()`; không giả định đổi một global là tác động đúng instance. Một số wrapper thay `core.prepare/core.finish` bằng closure, nên thay superclass hoặc bỏ toàn bộ wrapper có thể vô tình tắt thêm cơ chế.

Ưu tiên adapter đánh giá riêng, hoặc hook tối thiểu có mặc định giữ nguyên hành vi. Không refactor toàn bộ file. Không copy một notebook khác rồi gọi đó là cùng controller khi tắt cơ chế. Mỗi variant phải có descriptor: method gốc, factory, hook, dòng/hàm bị thay, trạng thái giữ nguyên và hash nguồn. Mặc định phải khớp mã gốc trên replay trước khi triển khai rollout.

### 5.1. ML: cập nhật hệ số so với hệ số cố định

Nền là `_build_joint_economizer`, đối tượng model có `theta`, `cov`, `mass`, `disturbance`, `accepted_updates`. Trong `fit_transition`, residual dùng trước RLS cũng cập nhật disturbance; nhiều guard phụ thuộc số update. Không được thay `fit_transition` bằng no-op.

Treatment được khóa là **cho phép/cấm cập nhật theta**, không tắt toàn bộ bookkeeping RLS:

- `default`: code gốc.
- `theta_frozen`: giữ theta ở prior ban đầu, vô hiệu đúng phép gán cập nhật theta và projection làm đổi theta; giữ validation, covariance update, disturbance, mass, delay queue và việc đếm transition hợp lệ theo cùng quy tắc. Không zero residual, không tắt guard, không ép controller về fallback bằng cách giữ bộ đếm bằng 0.
- Giải thích `accepted_updates` ở nhánh frozen là transition đủ điều kiện xử lý; báo `theta_update_applied=false` riêng. Không gọi đó là số lần học hệ số thật.
- Covariance có thể tiếp tục cập nhật để giữ đường xử lý và guard khác; vì theta cố định, phải gọi đúng “hệ số dự báo đóng băng”, không tuyên bố đóng băng toàn bộ thích nghi.
- Disturbance của hai nhánh được phép khác do residual khác. Đây là tác động tiếp diễn hợp lệ của việc thay theta, không phải tự đổi disturbance constant.
- Kiểm tra theta từng bước bằng giá trị prior snapshot, tolerance 1e-12; trước/ sau thao tác telemetry không được đổi theta/cov/mass/queue.
- Các trajectory và readiness có thể khác do action khác; không ép state giữa hai rollout giống nhau. Shared seed giữ nhiễu ngoại sinh, không giữ được occupancy quan sát nếu implementation bị gọi thừa; audit số lần gọi.

Nếu không cô lập được theta mà không làm guard tắt toàn bộ, đánh dấu preflight fail, bàn giao diff và nguyên nhân; không chạy dài và không đổi định nghĩa sang no-op im lặng. Đóng băng tất cả adaptive state là một thí nghiệm khác, ngoài kế hoạch này.

### 5.2. COOL và HEAT

COOL dùng `StateCoolingPolicy` trong `_build_state_cooling`. Bản off vẫn thu forecast/error, cập nhật trạng thái hợp lệ và tính diagnostic shadow, nhưng không áp hiệu chỉnh làm thay `ctx['hi_kw']` do adaptive cooling margin; giữ upper-bound nền đã có trước lớp này. Không thay SAT, lịch hoặc HIGH_MARGIN.

HEAT dùng `DualRiskPolicy` trong `_build_dual_risk`. Bản off bỏ riêng hiệu chỉnh heating risk vào `ctx['lo_kw']` và các điều chỉnh `hi_kw` phát sinh từ hiệu chỉnh đó; giữ cooling và forecast queue. Xác minh bản này chưa có hourly correction; nếu có thì phải cô lập đúng term, không tắt cả prepare wrapper.

Ở cả hai phía, ghi bound trước/sau và margin/eligibility, không chỉ đo final action. Hết tầng gọi `prepare` chỉ một lần; shadow tính từ bản sao context, không gọi adapter.observe hoặc model.fit lần hai.

### 5.3. LATCH

Nền `_build_dual_hysteresis`. Bản off thay điều kiện dùng latch `(previous_latch OR entry) AND safe` bằng điều kiện instantaneous `entry AND safe`, vẫn giữ risk calculation, floor, tốc độ giảm margin, lịch và guard safety như bản on. Không dùng điều kiện của một version khác nếu floor hoặc threshold của version đó khác.

Ghi entry/safe/ready/latch theo zone, số lần chuyển ready, số bước được giữ khi entry false và độ biến thiên margin. AHU switching chỉ là chỉ số phụ, không dùng thay bằng chứng latch vì latch không phải dwell timer.

### 5.4. HOURLY

Nền `_build_hourly_heatlearn`, logic nằm trong `DualRiskPolicy.dual_prepare`, feedback được xếp hàng trong `HourlyHeatPolicy`. Bản off **chỉ không trừ correction hourly khỏi target heating margin**. Giữ queue delay, sample collection, EMA, ready mask, heating risk, latch, margin floor, ramp và preheat.

Ghi `hourly_samples`, surplus, correction proposed/applied, margin trước/sau, eligible mask, feedback-delivered và bound/action thực thay đổi. Một proposal khác 0 chưa có nghĩa action khác; cần log cả hai. Bản off vẫn học shadow hourly để so điều kiện tương ứng trong chính trajectory đó; không tắt cả feedback queue.

### 5.5. PREHEAT

Nền `_build_joint_economizer`, lớp `AdaptivePreheatPolicy`. Bản off giữ **trigger và thời gian bắt đầu** từ logic optimal-start hiện tại nhưng không dùng lượng `required=(low+buffer-free)/gain`; dùng request ngay trước phần adaptive sizing, cụ thể default `KAPPA*heating_capacity` theo cùng code đã kiểm. Không mặc định full capacity nếu lớp ngay trước không làm vậy.

Giữ nhánh sát giờ, clipping, capacity estimate, lịch và safety như on. Log trigger, request mặc định/adaptive, số zone thay đổi, heat/action thực và sensor deficit đầu ca. Phép thử này đo **sizing preheat**, không phải bật/tắt toàn bộ optimal start. Nếu code review cho thấy hook làm đổi trigger, phải sửa hoặc đổi tên claim trước khi freeze.

### 5.6. FLOW

Nền `_build_joint_economizer` có `AirWaterPlant → FlowMixPlant → JointEconomizerPlant`. Tắt joint ở cả hai phía bằng mapper cha đã được kiểm tra C2, sau đó:

- `joint_off_flow_on`: giữ `_group` của FlowMixPlant.
- `joint_off_flow_off`: thay riêng `_group` bằng implementation `_FlowMixBase` trước flow iteration; giữ các thành phần khác.
- Không thay cả plant bằng một version notebook khác. Nếu joint còn bật, việc thay group có thể đồng thời đổi tập candidate so sánh; không làm như vậy trong phép thử chính.
- Định nghĩa khác biệt bao gồm toàn bộ heuristic flow-mix đang có (lặp nhiệt gió hồi và quy tắc share gắn trong `_group`), không gọi đây là tác dụng riêng của một phép weighted mean.
- Ghi mean-return, flow-weighted return, mixed/discharge estimate, iteration/convergence/fallback, share, heat_kw và action. Đơn vị là dự báo nội bộ, không gắn nhãn đo thật.

### 5.7. EARLY và quan hệ với phiên bản trước

Đánh giá ba controller gốc V2/V3/V4 trên S4. Xác minh bằng AST/diff và replay rằng V3 chỉ sửa damper ở zone heating, V4 lấy lệnh V3 rồi sửa áp suất. Không gán V2→V4 là ablation một yếu tố. Những thay đổi state/trajectory sau action là tác động hợp lệ; cùng observation thì các chiều ngoài phạm vi phải khớp.

Nếu quan hệ code thật còn thay hằng số/lịch, bổ sung variant off trong cùng implementation thay vì gọi hai version là one-factor. Khi đó dừng để cập nhật kế hoạch trước rollout, không tự phình ngân sách. Kết quả đã chạy A của V2/V4 chỉ dùng lại nếu audit tương thích và đủ action trace để lấy các chỉ số yêu cầu.

Với các chuyển tiếp muộn, bảng báo cáo bắt buộc có ba cột P (version trước), N− (version mới tắt cơ chế), N+ (version mới bật). Nếu N− không khớp P trên replay/rollout, phần gain P→N+ không được gán toàn bộ cho cơ chế. On/off vẫn là bằng chứng can thiệp hợp lệ trên nền N. Không cần ép P=N− để kể lịch sử đẹp.

## 6. Đánh giá dự báo và learning curve: PRED

PRED không có rollout riêng; dữ liệu lấy từ các lượt ML và đánh giá offline.

### 6.1. Định nghĩa target, horizon và timing

- Primary prediction: một transition nhiệt độ có feature `phi` và nhãn `measured_delta_k` được căn giống `DelayedStateAdapter.pending/fit_transition`. Sai số tính bằng Kelvin.
- Forecast phải được phát và ghi tại lúc feature/lệnh đã có, **trước observation nhãn đích**. Ghi `issued_step`, `target_step`, timestamp, zone, theta version, feature và prediction. Nhãn đến rồi mới match, chấm và update.
- Forecast queue `due=decisions+2` trong cooling là timing sensor cụ thể, không tự đổi nhãn thành H=2 physical forecast. Ghi riêng physical horizon, sensor delay và due step; dùng unit test để xác minh index. Không trộn lỗi một transition với lỗi horizon planner vào cùng RMSE.
- Không dùng `ctx.current` hậu nghiệm làm ground-truth ẩn. Nhãn primary là sensor-aligned transition; ghi đúng giới hạn này.
- Khi fit được gọi trên label đã đến, không lấy theta sau fit để tính lại forecast rồi lưu như forecast gốc. Không điều chỉnh thời gian cho đến khi MAE đẹp.

### 6.2. Hai phép so bổ trợ

**A. Closed-loop:** bảng lỗi từng controller trên trajectory riêng, kèm loss điều khiển. Hữu ích cho vận hành nhưng không phải common-test-set model comparison.

**B. Common-trace replay:** chốt trước dùng trace của hai lượt ML-default, không chọn trace theo kết quả. Cùng chuỗi feature/nhãn đã lưu, reset ba predictor:

1. Persistence: dự báo delta=0.
2. Frozen prior: theta khởi tạo cố định.
3. Online RLS: theta cập nhật bằng lịch sử đã đến.

Primary replay chấm structural prediction `theta @ phi` cho prior/online; disturbance correction không tham gia cả hai để tách riêng hệ số. Có thể thêm bảng phụ dự báo có disturbance nếu ghi rõ state và phép cập nhật. Feature trên common trace có thể chứa ước lượng từ controller đã sinh trace: đây là đánh giá có điều kiện trên feature chung, không phải bằng chứng generalization độc lập. Không replay lại simulator.

### 6.3. Chỉ số và biểu đồ

- Per-zone MAE, RMSE, signed bias và số dự báo hợp lệ; báo tất cả zone, không chỉ zone dễ.
- Macro mean theo zone và theo scenario; micro/pooled metrics nếu có phải đặt tên khác. Không gộp tất cả timestep rồi coi như số mẫu độc lập để báo p-value.
- Toàn bộ cửa sổ và phần sau ngày đầu báo riêng; primary vẫn toàn bộ.
- Learning curve chia bảy block 288 bước theo **thời điểm nhãn đích**; block đầu có thể ít nhãn hơn do delay. Ghi denominator thực.
- Đồ thị norm `theta-theta_initial`, số transition hợp lệ, rejected samples và readiness qua thời gian. Hệ số ổn định không đủ chứng minh hội tụ thống kê.
- Bảng trước/sau guard và residual clipping để biết mô hình thật sự học hay hầu hết mẫu bị loại.
- Không dùng metric R² khi delta gần hằng số mà không báo denominator; MAE/RMSE/bias là bắt buộc, R² không cần.

## 7. Telemetry chung và chẩn đoán theo cơ chế

Tất cả lượt mới cần file reward, sensor và action cơ bản. Các lượt variant thêm telemetry đúng cơ chế, không phải log toàn bộ object mỗi bước. Ưu tiên CSV/NPZ mảng, không dump JSON khổng lồ lặp nhiều lần.

`learning_trace` tối thiểu: zone_id, issued/target step, target sensor timestamp, six features, theta trước cập nhật, structural/full forecast, realized delta, valid/reject reason, applied theta update, accepted/processed counters và disturbance. Nếu có label chưa đến lúc kết thúc, để pending, không tự tạo nhãn.

`mechanism_trace`: zone/AHU id, state/eligibility, proposal, applied value, before/after heat bounds, issued action và activation count. Chỉ số theo khối:

| Khối | Chỉ số cần phân tích |
| --- | --- |
| EARLY | Native damper/pressure command khôi phục bằng metadata, sensor recovery, energy/carbon/comfort |
| COOL/HEAT | Error quantile, margin, eligibility, bound change, sensor high/low excursions |
| LATCH | Entry/ready transitions, retained steps, margin variation; AHU switching là phụ |
| HOURLY | Sample count theo slot, surplus, correction, effective action changes, excess-temperature khi có heating feedback |
| PREHEAT | Start/trigger, requested/delivered-model heat, startup sensor deficit và energy/cost đầu ca |
| FLOW | Return/mixed-air estimate, iterations/fallback, share, action và cost components |
| ML | Forecast error, theta movement, valid updates, guard activity và control loss |

Định nghĩa chẩn đoán nhiệt: sum/max/mean khoảng cách sensor ngoài band theo Kelvin; có thể tính K·h khi nhân đúng 5/60 giờ. Chỉ gọi occupancy-weighted nếu có occupancy từng zone thụ động từ reward response đang có; không gọi occupancy generator lần nữa để suy ra. Nếu không có, gọi đúng sensor-band excursion và dùng comfort reward làm chỉ số occupancy-weighted chính.

Cửa sổ đầu ca: 12 bước đầu sau cạnh chuyển comfort-mode quan sát được; ghi rõ quy tắc này, không gọi là thời điểm người đầu tiên đến. Với HOURLY, excess-temperature chỉ là chẩn đoán trong các bước có heating feedback theo cùng định nghĩa, không tự gọi toàn bộ nhiệt độ trên lower band là lãng phí thực.

## 8. Phải thêm/sửa code gì

Không tạo framework mới trùng lặp toàn bộ runner. Tái sử dụng helpers đã được audit, nhưng đầu ra mới phải có schema và hash riêng.

Các file dự kiến cần tạo dưới `experiments/`:

1. `evidence_variants.py`: registry các variant, descriptor toggle, hooks instance-local, telemetry. Không sửa controller mặc định nếu có thể; nếu cần hook factory thì default tương đương bắt buộc.
2. `evaluate_final_evidence.py`: chạy một method/variant, reward capture một lần, đúng seed/timing, log học và cơ chế. Dùng registry chính thức cho baseline.
3. `run_final_evidence.py`: đọc JSON mới, expand/dedup jobs, cache audit, freeze, sequential subprocess, progress, resume và pair batching.
4. `analyze_final_evidence.py`: audit, bảng paired effect, so version trước, baseline, components, denominator và mechanism diagnostics.
5. `replay_prediction_bench.py`: common trace, persistence/prior/RLS và leakage tests.
6. `test_final_evidence.py`: kiểm tra các toggle, parity, timing và runner bằng fixtures nhỏ; không lấy hàng nghìn bước simulator làm unit test CLI.

File JSON hiện kèm tài liệu chỉ là specification. Bên thực hiện bổ sung `variant_descriptor`, hash, paths và signature trước khi freeze. Không sửa ma trận sau khi có điểm. Runner cũ chỉ hỗ trợ method registry/matrix cũ; không dùng tùy chọn chưa triển khai như thể đã có.

Giao diện đề xuất bắt buộc: `--plan`, `--check-only`, `--stage`, `--tier`, `--resume`, `--max-pairs`, `--finish-current-run`. Job key không chứa stage nếu method/variant/scenario/steps giống nhau; telemetry superset thu một lần cho default ML/PREHEAT.

Mặc định 1 worker; không mở nhiều terminal cùng ghi output. Trên Windows không phụ thuộc fork global state. Không cài thêm thư viện nặng/LLM/API; dùng môi trường dự án hiện có. Không reset máy, không đụng Downloads hay notebook gốc.

## 9. PREFLIGHT và tiêu chí chấp nhận trước rollout

1. Kiểm kê mã, plan, nguyên trạng 68 lượt cũ và version môi trường. Lưu code diff/hash đầu vào.
2. Dựng instance gốc và instance `default` có instrumentation trên chuỗi observation có trạng thái; phải khớp action chính xác ở độ chính xác action dtype. Reset instance bằng khởi tạo mới giữa chuỗi, không reset từng timestep.
3. Fixture nhỏ phải buộc từng cơ chế đủ điều kiện; xác nhận on/off thay đúng term, các term khác bằng nhau trên cùng context. Fixture chỉ kiểm tra triển khai, không tính là bằng chứng lợi ích.
4. Test theta_frozen giữ prior, disturbance/bookkeeping không bị bỏ; test valid/rejected counters và guard không bị vô tình chặn.
5. Test queue forecast: label t+1/t+2 đúng quy ước; đổi label tương lai không thay forecast đã phát; score trước fit.
6. Trên replay trace thật, instrumented default khớp action gốc; nếu không đủ trace thì smoke tối đa 12 bước một scenario, nêu rõ overhead ngoài ngân sách. Chưa parity thì không rollout dài.
7. Counterfactual diagnostic phải pure: snapshot state trước/sau và không thay model/queue/RNG. Không gọi get_action hai lần một env step.
8. Kiểm tra reward decomposition, dimensions, NaN/Inf, action spec. Trong mọi lượt, capture count phải một reward response/step.
9. Test dedup, cache mismatch, complete-but-missing-rows và interrupt. Không ghép CSV của hai attempt thành resume giữa episode.

PREFLIGHT xuất `preflight.json` với passed/failed riêng từng stage. Stage nào không cô lập được thì dừng stage đó và ghi missing, không đổi thành cơ chế khác khi chưa chốt lại.

## 10. Trình tự và lệnh giao cho bên chạy

**Các lệnh sau là giao diện phải triển khai trước, chưa chạy được ở thời điểm viết tài liệu.**

```powershell
Set-Location D:\smart-building\starter-kit
.\.venv\Scripts\python.exe -m unittest discover -s experiments -p test_final_evidence.py
.\.venv\Scripts\python.exe experiments\run_final_evidence.py --plan experiments\final_evidence_plan.json --check-only
.\.venv\Scripts\python.exe experiments\run_final_evidence.py --plan experiments\final_evidence_plan.json --preflight-only
```

Check-only phải in đủ 50 logical jobs/48 unique jobs/64.512 bước và danh sách cache có điều kiện; không tính old cache là hợp lệ chỉ vì tên thư mục tồn tại.

```powershell
.\.venv\Scripts\python.exe experiments\run_final_evidence.py --tier 1 --resume --max-pairs 1
.\.venv\Scripts\python.exe experiments\replay_prediction_bench.py --root results\report_final_evidence
.\.venv\Scripts\python.exe experiments\analyze_final_evidence.py --root results\report_final_evidence --existing results\report_suite --references results\report_extension
```

Lặp lệnh tier 1 đến khi đủ, nhưng bàn giao sau cặp ML đầu để kiểm tra schema/timing. Chạy theo paired blocks; BASE7 là block năm baseline cùng scenario, không được bỏ baseline xấu. `max-pairs` phải định nghĩa rõ cách đếm reference block trong help.

```powershell
.\.venv\Scripts\python.exe experiments\run_final_evidence.py --tier 2 --resume --max-pairs 1
.\.venv\Scripts\python.exe experiments\run_final_evidence.py --tier 3 --resume --max-pairs 1
```

Tier 2/3 chỉ chạy khi người giao việc đồng ý tiếp sau bảng tầng trước. Không bật qua đêm bắt buộc; dừng sau lượt đang chạy, hôm sau resume bỏ lượt complete đúng signature. Nếu bị cắt điện, giữ partial attempt và chạy lại lượt đó từ đầu trong attempt mới.

Đo wall time ở cặp đầu trên máy đích; ước tính theo từng loại controller/số zone, không dùng chung tốc độ all_off cho mọi method. Lưu ETA và số bước còn lại. Chạy Python độc lập không cần agent poll mỗi vài phút; chỉ xem status hoặc khi có lỗi.

## 11. Cache, signature và điều kiện ghép bảng

Mỗi chữ ký gồm method, variant descriptor, factory/hash implementation, scenario và các file phụ thuộc, seed, start timestamp, steps, evaluator semantic version, package versions và telemetry schema. Phân biệt signature mô phỏng và signature instrumentation; chỉ cho reuse nếu chứng minh instrumentation không đổi action/reward. Không giả mạo hash cũ.

Tám lượt EARLY V2/V4 có thể dùng lại vì reward/action cơ bản đã có. Phải kiểm đủ rows, timestamps, RNG, normalized-action decode và code parity. Nếu thiếu telemetry native nhưng có normalized action + đúng metadata, được decode offline và ghi là **command**, không phải measurement. Nếu thiếu thông tin cần thiết thì cache rejected; tổng chi phí trở lại tối đa 64.512 bước.

Old default state_cooling/hourly có reward nhưng chưa có internal telemetry; không dùng chúng để lấp activation counts chưa đo. ML/PREHEAT default dùng chung mới chỉ khi runtime thu superset telemetry. Không dùng bản C2 joint_off làm flow_off vì C2 vẫn giữ FlowMix.

Tất cả lượt bảy ngày S2 có đủ năm BASE7 đối chứng tương ứng; các lượt ba ngày dùng C1. B của suite cũ vẫn chỉ so tuned/hourly/final cho đến khi có baseline đúng bốn scenario B — kế hoạch này không chạy C3 đầy đủ.

## 12. Kết quả bàn giao và công thức thống kê

Thư mục mới `results/report_final_evidence/` gồm:

```text
plan_frozen.json, environment.json, preflight.json, cache_audit.json
suite_status.json, missing_evidence.json
runs/<job_key>/attempt-001/
  protocol.json, progress.json, summary.json
  reward_components.csv, diagnostics.csv
  learning_trace.npz hoặc learning_trace.csv
  mechanism_trace.csv, stdout.log, stderr.log
tables/
  all_runs.csv, paired_effects.csv, baseline_comparisons.csv
  previous_vs_off_vs_on.csv, mechanism_activation.csv
  prediction_closed_loop.csv, prediction_common_trace.csv
  learning_curve.csv, comfort_tradeoffs.csv, runtime.csv
figures/
  learning_curve.png, prediction_scatter.png, theta_updates.png
  paired_loss.png, component_deltas.png, mechanism_traces.png
audit.json, report.md
```

Các trace lớn không cần nộp kèm file Word nhưng phải giữ trong bàn giao. `.venv` không sao chép sang máy khác; cài theo project và ghi version. Thư mục results có thể bị Git ignore: phải kiểm gói bàn giao thực tế, không coi git push là đã gửi raw.

Mỗi paired effect báo loss on/off, `100*(L_on/L_off-1)` (âm tốt hơn), số case win/tie/loss và component delta. Reference loss gần 0 thì relative=N/A; vẫn có absolute delta. Tie theo sai số số học reward đã kiểm, không đặt epsilon lớn để che gain nhỏ. Tách tỷ lệ của mean khỏi mean của tỷ lệ.

Không cộng các leave-one-out gains thành tổng gain và không dùng chúng làm duy nhất lời giải thích mọi version. Bảng P/N−/N+ phải ghi mismatch. Mỗi case có activation, applied intervention và action change riêng; không gộp proposal thành hành động thực. Số candidate từ instrumented loop hay suy từ kích thước lưới phải ghi rõ cách đếm.

Với hai building trong S2, ưu tiên bảng case cụ thể và phạm vi effect; không tạo confidence interval mạnh bằng cách bootstrap hàng nghìn timestep. Nếu bootstrap scenario với mẫu ít thì chỉ mô tả và ghi giới hạn; không hứa ý nghĩa thống kê. Nhiều seed không bắt buộc chỉ để tăng số lượt giống hệt; muốn kiểm độ nhạy phải chốt reseed đúng nguồn exogenous và budget riêng.

## 13. Khi nào được viết “cải tiến xử lý được vấn đề”?

Chỉ khi: toggle đúng → có intervention/action effect → chỉ số hiện tượng đúng hướng → control loss/đánh đổi được đo. Tác dụng chỉ trong phạm vi case đã thử. Ví dụ giảm switching eligibility không tự chứng minh giảm điện quạt; giảm nhiệt vượt band không tự đồng nghĩa occupancy-weighted comfort tốt hơn.

- **Gain + telemetry phù hợp:** kết luận cơ chế có lợi trong phạm vi thử.
- **Prediction tốt hơn nhưng loss xấu:** ghi mismatch modeling/control, không bỏ số liệu.
- **Loss tốt nhưng telemetry không đủ:** chỉ kết luận paired intervention effect, không đoán đường truyền vật lý.
- **Không kích hoạt:** kết quả hợp lệ về điều kiện thử, không xác nhận hữu ích hoặc vô ích tổng quát; không thay case để tìm gain.
- **Kích hoạt nhưng không đổi action:** phân biệt model/proxy improvement với decision effect.
- **Kết quả xấu:** ghi trade-off/negative result; không tìm threshold thay thế trong kế hoạch kiểm chứng.

## 14. Các phần chưa làm và vì sao không đưa vào đợt này

| Hạng mục | Trạng thái / cách xử lý báo cáo |
| --- | --- |
| 30 ngày trên mọi method | Không bắt buộc; giới hạn kết luận 3/7 ngày |
| Baseline đầy đủ trên bốn case B cũ | Chưa có; không ghép BASE7 S2 sang B |
| Tòa nhà hoàn toàn mới/holdout mới | Chưa có; không tuyên bố unseen transfer từ case cũ |
| Nhiều seed occupancy | Chưa có; không coi lặp seed cũ là robustness |
| Prior × RLS 2×2 factorial | Có giá trị nhưng không bắt buộc; ML hiện giữ prior để đo theta update, không đo tương tác prior |
| Sensitivity toàn bộ hyperparameter | Không cần nếu không tuyên bố tham số tối ưu |
| Learned controller RL/neural baseline | Không bắt buộc để gọi RLS là ML; không tuyên bố thắng mọi phương pháp ML |
| Kiểm định runtime mạnh/giới hạn Kaggle | Chỉ đo mô tả; muốn tuyên bố phải benchmark đúng protocol riêng |
| Oracle, simulator thứ hai, real building | Ngoài phạm vi báo cáo môn học |
| Chứng minh trần của luật | Chưa có; không dùng “đã chạm trần” như kết luận |

Đây là danh sách đầy đủ các khoảng trống đã nhận diện, không phải tất cả đều phải làm. Phần causal giữa các kiến trúc vẫn cần diễn đạt đúng dù hoàn thành toàn bộ ma trận.

## 15. Kế hoạch sửa báo cáo sau khi có dữ liệu

Mục tiêu là technical report đầy đủ khoảng **20–25 trang gồm phụ lục**, không kéo dài bằng lặp hạn chế. Nếu mẫu giảng viên quy định khác thì áp dụng mẫu đó. Không gọi số trang là bằng chứng chất lượng.

| Phần | Nội dung cần mở rộng | Bằng chứng sử dụng |
| --- | --- | --- |
| Giới thiệu và related work, 1–2 trang | Vấn đề, nguồn phương pháp, câu hỏi ML/control | Paper cùng competition, code và task |
| Bài toán/dữ liệu, 2 trang | Observation, target, action, normalization, timing và thiết bị | Metadata/interface/reward |
| Phương pháp, 4–5 trang | Feature engineering, prior, RLS objective/update/safeguard, disturbance, delay, interval, plant và pseudocode | Implementation cụ thể, trích dẫn rõ |
| Protocol, 2 trang | Ma trận, cache, seed, prequential/common-trace, đối chứng và định nghĩa can thiệp | Frozen plans và audit |
| Kết quả, 5–6 trang | Baseline, learning curves, theta, causal pairs, P/N−/N+, trade-offs và negative results | A/B/C và tầng mới đã hoàn tất |
| Discussion/kết luận, 1–2 trang | ML error versus control loss, giới hạn mô hình/thông tin/tài nguyên | Dữ liệu đo và phạm vi thật |
| Phụ lục, 3–5 trang | 15 phiên bản, tham số, file/commands, trường hợp lỗi và số liệu chi tiết | Notebook/hash/raw |

Ở phần causal dùng lối trình bày chuẩn: hiện tượng quan sát → giả thuyết → can thiệp cố định → effect/activation → đánh đổi → giới hạn ngoại suy. Không viết ngược lịch sử rằng mọi nguyên nhân được biết trước. Các nhánh trước không có toggle riêng vẫn được trình bày như so sánh kiến trúc.

Chỉ cập nhật [bản Word](ml-technical-report.docx) và [nguồn báo cáo](ml-technical-report.md) bằng kết quả thực; giữ tác giả/nguồn nền. Không xóa joint-null hoặc branch thất bại để tạo chuỗi thành công giả. Nếu còn missing, gom vào một bảng scope thay vì rải câu xin lỗi khắp bài. Kết quả nào đủ để kết luận phải dẫn tới bảng/raw cụ thể.

## 16. Checklist hoàn thành để người giao việc nghiệm thu

- [ ] Preflight parity/toggle/timing passed, production default không đổi.
- [ ] Đủ các stage đã được giao; chưa chạy stage nào ghi rõ, không tính complete cả kế hoạch.
- [ ] Không thiếu hàng, NaN/Inf, mismatch timestamp/seed hoặc reward decomposition.
- [ ] ML có paired control loss và common-trace metrics, không leakage.
- [ ] Mỗi causal pair có activation và action effect, P/N−/N+ không bị đánh đồng.
- [ ] Mọi bảng so baseline đúng thời lượng/scenario; không lấy benchmark paper khác làm số liệu dự án.
- [ ] Tác dụng bằng không/xấu và trade-off comfort được giữ.
- [ ] Cache reuse có lý do kiểm được; ML/PREHEAT default không chạy hai lần.
- [ ] Bàn giao code diff, frozen plan, raw, hình, bảng và missing_evidence.
- [ ] Người viết báo cáo có thể truy từ từng kết luận về bảng và raw tương ứng.

**Lệnh giao việc ngắn:** Đọc tài liệu này và JSON kèm theo, triển khai công cụ tối thiểu, hoàn thành tầng 0, rồi chạy tầng 1 và bàn giao trước. Không tự đổi thuật toán hoặc mở tầng 2/3 khi chưa chốt ngân sách với người dùng. Không khẳng định đã hỗ trợ các lệnh trong tài liệu trước khi code và test thực sự có.

Báo cáo môn Học máy

## Điều khiển HVAC đa vùng bằng mô hình nhiệt grey-box học trực tuyến: Smart Buildings Challenge 2026

Thành viên, mã sinh viên, lớp và giảng viên: [bổ sung theo thông tin nhóm]

## Tóm tắt

Báo cáo nghiên cứu điều khiển HVAC đa vùng bằng mô hình nhiệt grey-box học trực tuyến với Recursive Least Squares (RLS) và lập kế hoạch theo khoảng nhiệt. Trên bốn kịch bản ba ngày, bản cuối giảm loss 63–89% so với baseline mạnh nhất từng kịch bản; so với bản tuned, mức giảm trung bình là 1,42% ở cửa sổ ba ngày và 3,92% ở cửa sổ bảy ngày. Cập nhật mô hình online tốt hơn giữ prior ở 7/8 kịch bản. Ablation cho thấy hysteresis và thích nghi làm lạnh có lợi, còn preheat tăng nhẹ loss. Cấu hình cuối tiếp tục tốt hơn tuned ở 2/2 tòa nhà giữ riêng và trên một kịch bản 30 ngày; ba seed occupancy cũng duy trì hướng cải thiện. RLS giảm sai số dự báo so với prior, nhưng persistence vẫn có MAE một bước thấp hơn, cho thấy cần đánh giá chất lượng điều khiển riêng với độ chính xác mô hình.

Từ khóa: học trực tuyến, grey-box, RLS, HVAC đa vùng, điều khiển dự báo, chuyển giao giữa tòa nhà.

## 1. Giới thiệu và nghiên cứu liên quan

Một tòa nhà có nhiều vùng nhiệt nhưng dùng chung AHU, hệ nước nóng và bơm. Tăng lưu lượng giúp một phòng hồi nhiệt nhanh nhưng làm tăng điện quạt và tải gia nhiệt lại ở các phòng khác. Quán tính tường/sàn và độ trễ cảm biến khiến luật chỉ phản ứng theo nhiệt độ tức thời khó cân bằng các mục tiêu. Một mô hình dự báo được cập nhật từ dữ liệu vận hành là hướng tiếp cận phù hợp, và là hướng báo cáo này theo đuổi.

Smart Buildings Challenge cung cấp môi trường mô phỏng trong đó một policy được khởi tạo trên các tòa nhà khác nhau từ metadata và sensor stream [1]. Bài toán ML của báo cáo nằm ở nhận dạng động học nhiệt: học quan hệ giữa trạng thái, nhiệt cấp và thay đổi nhiệt độ, rồi dùng mô hình trong controller. Đây không phải huấn luyện policy bằng reward theo reinforcement learning.

Nền grey-box, prior hình học, RLS và interval planning tham khảo Shieh và Fu [2]. SADR của Sirivara [3] tổ chức luật theo đặc điểm plant, so baseline và phân tích leave-one-out; Morev [4] trình bày các refinement trên một controller công khai kèm trace và đối chứng phiên bản simulator; Rudra và cộng sự [5] chỉ ra rằng giảm sai số mô hình không tự động thu hẹp khoảng cách điều khiển. Các tài liệu này định hướng cách đặt câu hỏi và kiểm chứng; số liệu trong báo cáo là của nhóm.

### 1.1. Câu hỏi nghiên cứu và đóng góp

Báo cáo đặt bốn câu hỏi. RQ1: pipeline có giảm loss so với baseline competition không? RQ2: thay đổi giữa các phiên bản và từng cơ chế điều khiển tạo lợi ích, đánh đổi nào? RQ3: cập nhật mô hình online có tác dụng gì so với giữ prior? RQ4: hiệu quả có duy trì khi đổi seed occupancy, chuyển sang tòa nhà giữ riêng và kéo dài episode không?

Nền grey-box, RLS và interval planning tham khảo [2]. Báo cáo trình bày cách triển khai và phát triển qua 15 snapshot, hai thử nghiệm không được chọn, cùng đánh giá ghép cặp có kiểm soát. Giá trị kỹ thuật nằm ở việc nối cơ chế với bằng chứng: so baseline để đánh giá toàn pipeline, toggle để định lượng tác dụng từng thành phần, nhiều seed để đo độ nhạy, và tập giữ riêng để kiểm tra chuyển giao.

## 2. Bài toán và dữ liệu

### 2.1. Quan sát, hành động và thiết bị

Mỗi bước mô phỏng dài năm phút. Zone là một vùng nhiệt; VAV điều chỉnh damper và van reheat từng zone; AHU xử lý gió cho nhiều zone; bơm và nguồn nước nóng phục vụ chung. Policy xuất lệnh bật/tắt và các setpoint liên tục (SAT, áp suất, tuần hoàn, damper, van) theo action spec.

Kích thước observation/action phụ thuộc tòa nhà nên mapping được suy từ metadata; các trường chuẩn hóa được khôi phục đơn vị trước khi tính toán. Trạng thái nội bộ (hệ số RLS, covariance, khối nhiệt chậm, bộ nhớ sai số) hình thành hoàn toàn từ dữ liệu đã quan sát. SAT là nhiệt độ gió cấp yêu cầu, không phải nhiệt độ gió thực; action áp suất và damper cũng không phải phép đo airflow hay kWh.

### 2.2. Dữ liệu học và chỉ số điều khiển

Một mẫu nhận dạng gồm feature của transition đã phát lệnh và nhãn thay đổi nhiệt độ khi observation tương ứng đến. Dữ liệu tăng tuần tự trong episode; không có huấn luyện nhiều epoch trên một bảng cố định.

Reward chuẩn là:

\[
r_t=0{,}6\,p_t-0{,}2\,e_t-0{,}2\,c_t,
\]

với productivity regret không dương, chi phí năng lượng và carbon đã chuẩn hóa. Reward càng gần 0 càng tốt. Loss một lượt là:

\[
L=-\frac{1}{N}\sum_{t=1}^{N}r_t.
\]

Reward chỉ dùng để đánh giá điều khiển, không phải nhãn cập nhật RLS. Khi vắng người, comfort penalty bằng 0 dù thiết bị vẫn tiêu thụ năng lượng, nên mọi so sánh đều kèm phân rã comfort, năng lượng và carbon. Các thành phần này là chi phí chuẩn hóa, không quy đổi sang kWh hay kg CO₂.

### 2.3. Các phép đo trong báo cáo

Báo cáo dùng bốn loại phép đo; mỗi loại trả lời một câu hỏi riêng.

**Bảng 2.1. Đơn vị quan sát và mục tiêu của từng phép đo.**

| Đối tượng | Đơn vị mẫu | Dùng để trả lời |
| --- | --- | --- |
| Transition học | Một zone ở một lần ghép nhãn hợp lệ | Mô hình có dự báo được thay đổi nhiệt độ không? |
| Rollout closed-loop | Một scenario, controller, seed, cửa sổ | Controller có giảm tổng loss không? |
| Replay trace chung | Các predictor cùng nhận một feature và nhãn | Thay đổi predictor có giảm lỗi trên cùng trajectory không? |
| Gateway example | Một episode mẫu trong notebook | Notebook chạy đúng giao diện và có hành vi gì ở ví dụ này? |

Action làm thay đổi dữ liệu tương lai, nên hai controller gặp phân phối feature khác nhau; vì vậy so sánh predictor dùng replay trên một trace chung chứ không so MAE của hai rollout riêng. Số transition lớn hơn số bước vì có nhiều zone mỗi bước, nhưng các zone dùng chung thời tiết, AHU và plant, nên số này là mẫu số của sai số dự báo, không phải số lần kiểm định độc lập. Mean reward của episode Atlanta trong notebook là một lần chạy mẫu qua gateway, không phải điểm leaderboard.

### 2.4. Cách đọc chỉ số

Reward âm tăng về 0 là tốt hơn; loss dương giảm về 0 là tốt hơn. Trong các bảng phần trăm, giá trị âm nghĩa là loss giảm. Thay đổi tương đối của một cặp là 100 × (loss_sau / loss_trước − 1) theo từng kịch bản, sau đó lấy trung bình giữa các kịch bản; cấu hình làm mốc luôn được ghi rõ. Với cách tính này, mức giảm so với thermal_interval_tuned là 1,42% (ba ngày) và 3,92% (bảy ngày); tính theo mean loss gộp thì là 1,57% và 2,60%.

## 3. Phương pháp

### 3.1. Mô hình nhiệt grey-box

Mỗi zone dùng mô hình tuyến tính theo sáu tham số:

\[
\widehat{\Delta T}_{i,t}=\boldsymbol\theta_i^\top\boldsymbol\phi_{i,t},
\qquad
\boldsymbol\phi_{i,t}=
\begin{bmatrix}
T_{\mathrm{out},t}-T_{i,t}\\
Q_{i,t}\\
M_{i,t}-T_{i,t}\\
\overline T_t-T_{i,t}\\
s_t\\
1
\end{bmatrix}.
\]

Các feature lần lượt là chênh lệch với ngoài trời, nhiệt ròng do thiết bị (âm khi làm lạnh), trao đổi với trạng thái nhiệt chậm (EMA 24 bước), tương tác gần đúng giữa các zone, lịch và bias. Mô hình gọn có chi phí nhận dạng thấp và chi phí tính toán tăng gần tuyến tính theo số zone.

Hệ số ban đầu lấy từ prior hình học (số ô phòng, tiếp xúc exterior) khi zone map hợp lệ; nếu không thì dùng prior toàn cục. Prior xử lý cold start, còn cập nhật online thích nghi với động học thực tế của episode, theo [2].

### 3.2. Nhận dạng bằng RLS

Với feature và nhãn đã căn thời gian, RLS cập nhật theo:

\[
\mathbf k_t=\frac{\mathbf P_t\boldsymbol\phi_t}
{\lambda+\boldsymbol\phi_t^\top\mathbf P_t\boldsymbol\phi_t},
\]

\[
\epsilon_t=\Delta T_t-\boldsymbol\theta_t^\top\boldsymbol\phi_t,
\qquad
\boldsymbol\theta_{t+1}=\boldsymbol\theta_t+
\mathbf k_t\operatorname{clip}(\epsilon_t,−0{,}5,0{,}5),
\]

\[
\mathbf P_{t+1}=\frac{\mathbf P_t-
\mathbf k_t\boldsymbol\phi_t^\top\mathbf P_t}{\lambda}.
\]

Forgetting factor là 0,9995. Transition không hữu hạn hoặc có nhãn tuyệt đối từ 3 K trở lên bị bỏ, residual được clip ở ±0,5 K, một số hệ số bị chặn và covariance có giới hạn. Mỗi zone có sáu hệ số và covariance 6×6, không cần huấn luyện ngoại tuyến.

Một EMA residual nhanh (hằng số 5,8 bước) bù tải chưa được mô hình giải thích. RLS và disturbance chạy ở hai tốc độ: RLS đổi quan hệ giữa feature và độ tăng nhiệt, disturbance bù lệch ngắn hạn. Adapter lưu lệnh trước và ghép observation chậm với transition đúng; mô hình tính residual bằng hệ số đang có rồi mới cập nhật, và nhãn chỉ được dùng cho các quyết định sau đó.

### 3.3. Dùng mô hình để điều khiển

Planner dự báo horizon hai bước, so rollout không cấp nhiệt và cấp 1 kW để xấp xỉ gain:

\[
G_i=\max(T_i^{\mathrm{unit}}-T_i^{\mathrm{free}},10^{−4}).
\]

Từ dự báo có bù disturbance và band comfort đã điều chỉnh margin, khoảng nhiệt được tính:

\[
q_i^{\min}=\frac{T_i^L-\widetilde T_i}{G_i},
\qquad
q_i^{\max}=\frac{T_i^U-\widetilde T_i}{G_i}.
\]

Lập kế hoạch theo khoảng thay cho một setpoint duy nhất: thay vì kéo nhiệt độ về tâm band, planner hỏi cấp bao nhiêu nhiệt thì dự báo còn trong khoảng cho phép, nhờ đó tách mục tiêu comfort khỏi cách phối hợp quạt, coil và reheat. Plant mapper tìm SAT, airflow, tuần hoàn, reheat và bơm để đáp ứng nhu cầu nhiệt từng zone trong giới hạn thiết bị, với chi phí proxy để chọn lệnh. Optimal start, setback và các guard xử lý chuyển tiếp theo lịch.

Luồng một quyết định: nhận observation → khôi phục đơn vị → ghép transition và cập nhật mô hình → bù trễ → dự báo và tính khoảng nhiệt → xử lý lịch/plant → xuất action và lưu lệnh cho transition sau.

### 3.4. Các nhóm cải tiến và cấu hình cuối

Các phiên bản được tổ chức theo bốn nhóm trong Bảng 3.1. Phần chính tập trung vào cơ chế và cách kiểm chứng; chi tiết đủ 15 snapshot, hằng số và hai nhánh không được chọn được giữ ở Phụ lục E để phục vụ tái lập.

**Bảng 3.1. Từ vấn đề điều khiển đến nhóm phương pháp và phép kiểm chứng.**

| Vấn đề | Cơ chế xử lý | Bằng chứng |
| --- | --- | --- |
| Luật tức thời chưa phản ánh quán tính và độ trễ | Grey-box + RLS, bù disturbance, interval planning; V2/V3/V4 làm đối chứng lịch sử | So nhóm phương pháp, baseline và online/frozen (5.1–5.4) |
| Margin cố định và điều kiện bật/tắt nhạy nhiễu | Margin theo sai số một phía, thích nghi nóng/lạnh và dual hysteresis | Ablation cooling, heating, latch (5.9) |
| Dư sưởi lặp lại và tải quanh giờ có người | Hourly feedback, lịch và adaptive preheat | So phiên bản và toggle hourly/preheat (5.2, 5.9) |
| Mapping nhiệt–gió có thể gây reheat dư | Flow-mix và joint economizer; joint tối ưu tính nhất quán của mapper | Đối chiếu phiên bản; joint on/off (5.2, 5.5); flow-mix chưa có toggle riêng |

Cấu hình cuối dùng chung chuỗi nhận dạng online → dự báo khoảng nhiệt → mapping thiết bị. Phụ lục E giữ chi tiết tái lập; mục 5 phân biệt hiệu quả của cả cấu hình với tác dụng được đo riêng bằng toggle.

## 4. Thiết kế thực nghiệm

### 4.1. Ma trận và dữ liệu đánh giá

**Bảng 4.1. Phạm vi các đợt thực nghiệm.**

| Đợt | Phạm vi | Lượt | Bước |
| --- | --- | --- | --- |
| A/B | So phiên bản trên 8 scenario phát triển | 44 | 51.840 |
| C1/C2 | Baseline và joint on/off | 24 | 20.736 |
| D–BASE7 | 5 đối chứng × 2 scenario × 7 ngày | 10 | 20.160 |
| D–ML lịch sử | 2 cặp theta ban đầu; được T1 tái kiểm | 4 | 8.064 |
| T2 corrected | 5 toggle và default × 4 scenario × 3 ngày | 24 | 20.736 |
| T1 mới | Online/frozen × 8 scenario × 7 ngày | 16 | 32.256 |
| T3 | 3 cấu hình × 3 seed × 2 scenario × 3 ngày | 18 | 15.552 |
| T4a | 6 controller × 2 tòa nhà giữ riêng × 7 ngày | 12 | 24.192 |
| T4b | Final/tuned × 1 scenario × 30 ngày | 2 | 17.280 |

A/C1 gồm B1/Fairbanks_1, B1/Phoenix_5, B2/Denver_8 và B2/Singapore_1. B gồm B4/Fairbanks_4, B4/Phoenix_8, B7/Fairbanks_7 và B7/Phoenix_3. T1 dùng lại đúng tám scenario này nhưng chạy mới cả hai nhánh trong cùng snapshot. T2 dùng bốn scenario A. Mỗi bước dài năm phút; các cửa sổ 864, 2.016 và 8.640 bước tương ứng ba, bảy và 30 ngày.

T4a giữ riêng B5/Fairbanks_5 và B8/Singapore_7 trong đợt đánh giá. Rà soát artifact thực nghiệm trước khi chọn tập không tìm thấy hai tòa nhà này được dùng tinh chỉnh trong lịch sử local đã lưu. Các tham số được cố định trước khi chạy; không chọn lại cấu hình theo điểm giữ riêng. Cả hai vẫn là tòa nhà thuộc bộ public của competition. Mô hình tiếp tục học từ transition trong episode mới theo thiết kế, nên đây là chuyển giao có thích nghi trực tuyến.

Bảng phân biệt các đợt để tránh đếm nhầm phép tái kiểm thành bằng chứng độc lập. T1 mới thay hai cặp D–ML trong kết luận chính về theta; giữ D–ML làm lịch sử và nguồn trace dự báo. Các lượt toggle triển khai sai, smoke, parity replay và bốn lượt preheat chỉ bổ sung log không được cộng thành cấu hình hiệu năng mới trong bảng ablation.

### 4.2. Đối chứng và chỉ số

Bốn baseline controller là bang_bang, fixed_setpoint, pid và pid_water; all_off là đối chứng tắt thiết bị. Thermal_interval_tuned là mốc nội bộ. Các lượt ghép cặp giữ scenario, ngày bắt đầu mặc định, thời lượng, seed quá trình 20261205 và seed occupancy/convection theo cấu hình; mỗi lượt tạo instance mới. C1 ghép với A sau khi audit code, cấu hình, asset và ngữ nghĩa evaluator.

Chỉ số chính giữ đủ 864 hoặc 2.016 bước; phân tích phụ dùng 576 bước cuối của các lượt ba ngày. Cùng scenario và cùng seed nghĩa là hai controller chạy trên cùng điều kiện, nên chênh loss phản ánh controller. Các timestep liên tiếp tương quan nên báo cáo không đưa p-value.

T3 dùng occupancy seed 17321, 17322 và 17323; process seed giữ 20261205, convection seed giữ config. Trong mỗi cặp, checksum chuỗi occupancy khớp nhau; giữa các seed, chuỗi occupancy khác nhau. T4b giữ đủ 30 ngày, kể cả cuối tuần, thay vì chỉ chọn các block có người.

### 4.3. Tái lập

Môi trường: Python 3.12.16, NumPy 2.0.2, pandas 2.3.3, SciPy 1.16.3, Gymnasium 1.2.0 trên Windows 11. Mỗi lượt lưu hash nguồn/cấu hình, reward từng bước, diagnostic, summary và log. Reward lấy từ đúng một lần tính của env.step.

### 4.4. Can thiệp theta-frozen

Đợt D–ML tạo hai instance độc lập cho mỗi scenario với cùng registry joint_economizer. Nhánh default cập nhật hệ số bình thường. Nhánh theta_frozen chạy cùng logic fit để cập nhật covariance, disturbance và bộ đếm transition, rồi khôi phục theta về prior sau mỗi lần fit. Hai nhánh chỉ khác nhau ở một điểm: hệ số động học đứng yên ở prior; guard độ sẵn sàng và disturbance giữ như nhau. Chênh loss giữa hai nhánh là tác động của việc cho phép theta cập nhật, gồm cả hệ quả closed-loop.

T1 mới ghi đủ snapshot source/config và audit riêng quá trình đóng băng theta. Cả tám cặp cùng thời lượng bảy ngày, không ghép default ba ngày với frozen bảy ngày. Covariance, disturbance và bookkeeping vẫn hoạt động ở nhánh frozen; phép thử đo việc cho phép cập nhật hệ số, không phải tắt toàn bộ thích nghi.

### 4.5. Replay dự báo trên trace chung

Trace của nhánh default được chấm bằng ba predictor trên cùng feature, nhãn và mask: persistence (độ tăng bằng 0), frozen-prior (theta khởi tạo nhân feature) và online-RLS (theta trước cập nhật nhân feature). Chỉ transition hợp lệ được chấm. MAE, RMSE và bias tính trên nhãn trừ dự báo, đơn vị K của độ tăng nhiệt mỗi transition. Dự báo là phần cấu trúc, chưa cộng disturbance, để ba predictor cùng điều kiện. Đường học chia trace theo thứ tự thành bảy block gần bằng nhau về số bản ghi.

### 4.6. Ablation và kiểm chứng implementation

T2 chạy trên cùng cấu hình final, mỗi lần tắt đúng một cơ chế. Hourly off đặt correction bằng 0 nhưng vẫn học surplus; latch off dùng điều kiện vào tức thời thay trí nhớ hysteresis; cooling/heating off thay target thích nghi tương ứng bằng target nền; preheat off giữ trigger và dùng sizing nền. Can thiệp được đặt trước khi cận nhiệt hoặc request được đưa tới plant mapping.

Đợt corrected có 24 cấu hình tạo 20 cặp so sánh. Fixtures kiểm tra điều kiện có/không kích hoạt; pipeline viết lại khi không tắt cơ chế khớp pipeline gốc trên 144 lượt replay kiểm soát ở mỗi trong hai tòa nhà. Dữ liệu reward/action được audit; các action-record trùng hoàn toàn được chuẩn hóa sang file dẫn xuất, giữ nguyên raw. Bốn lượt preheat bổ sung trigger/request logging cho loss khớp lượt cũ. Những kiểm tra này tách hiệu ứng cơ chế khỏi lỗi công cụ đo.

## 5. Kết quả và phân tích

### 5.1. Hiệu quả so với baseline (RQ1)

**Bảng 1. Loss ba ngày, thấp hơn tốt hơn.**

| Controller | B1 Fairbanks | B1 Phoenix | B2 Denver | B2 Singapore |
| --- | --- | --- | --- | --- |
| Bang-bang | 0,128299 | 0,254635 | 0,187397 | 0,274752 |
| Fixed setpoint | 0,062308 | 0,090620 | 0,093162 | 0,020975 |
| PID | 0,050764 | 0,130528 | 0,075923 | 0,021365 |
| PID water | 0,148127 | 0,098902 | 0,055569 | 0,021356 |
| All off | 0,190586 | 0,349746 | 0,172153 | 0,408707 |
| Bản cuối | 0,018524 | 0,011489 | 0,006105 | 0,004006 |

Bản cuối có loss thấp hơn cả bốn baseline ở cả bốn kịch bản. Baseline mạnh nhất thay đổi theo kịch bản: PID ở B1/Fairbanks, fixed setpoint ở B1/Phoenix và B2/Singapore, PID water ở B2/Denver. So với baseline tốt nhất của từng kịch bản, loss giảm lần lượt 63,51%, 87,32%, 89,01% và 80,90%. Theo mean rank, fixed setpoint là baseline mạnh nhất, và bản cuối giảm loss trung bình 82,985% so với nó. Đây là giảm hàm mục tiêu tổng chuẩn hóa, không phải phần trăm tiết kiệm điện.

### 5.2. So sánh các nhóm phương pháp (RQ2)

**Bảng 2. Mean loss và thay đổi so với tuned.**

| Đợt / phương pháp | Mean loss | Thay đổi tương đối |
| --- | --- | --- |
| A / rule v2 | 0,06703705 | +562,843% |
| A / pressure v4 | 0,04519745 | +400,405% |
| A / adaptive mpc | 0,01762748 | +78,110% |
| A / thermal interval tuned | 0,01019163 | Mốc |
| A / state cooling | 0,01016770 | −0,293% |
| A / dual hysteresis | 0,01013149 | −0,661% |
| A / hourly heatlearn | 0,01010828 | −0,882% |
| A / bản cuối | 0,01003118 | −1,417% |
| B / thermal interval tuned | 0,00309177 | Mốc |
| B / hourly heatlearn | 0,00303880 | −2,155% |
| B / bản cuối | 0,00301140 | −3,920% |

Mức giảm lớn nhất nằm giữa các nhóm luật, controller dự báo và interval planning; sau tuned, mỗi lớp refinement giảm thêm loss. State cooling, dual hysteresis, hourly heatlearn và bản cuối tốt hơn tuned ở cả bốn kịch bản A; hourly và bản cuối tốt hơn tuned ở cả bốn kịch bản B.

![Hình trong báo cáo](../results/report_extension/figures/loss_by_scenario.png)

**Hình 1. Loss theo từng scenario của A/C1. Khoảng cách với các baseline lớn hơn nhiều so với chênh lệch giữa các refinement cuối chuỗi, nên Bảng 2 và phân rã loss được dùng để phân tích các refinement.**

Từng bước. Thermal interval tuned tốt hơn adaptive MPC ở cả bốn kịch bản và giảm cả ba thành phần loss trung bình. State cooling giảm loss 0,293% so với tuned, với cả ba thành phần đều giảm. Dual hysteresis giảm thêm 0,369% so với state cooling; comfort loss trung bình tăng nhẹ, đây là một đánh đổi. Hourly heatlearn giảm trung bình 0,222% so với dual hysteresis trong A, chủ yếu ở energy/carbon. Bản cuối giảm thêm 0,540% so với hourly (hai kịch bản tốt hơn, một bằng, một xấu hơn; B2/Singapore xấu hơn khoảng 0,067%). Mean reward của episode Atlanta qua gateway (Phụ lục A) đi từ −0,0241 ở rule v2 đến −0,00275 ở bản cuối.

Theo phương pháp loại trừ, flow-mix là giả thuyết giải thích phần giảm 0,540% của bản cuối so với hourly: preheat có tác động +0,061% trên nền final, còn joint không đổi action/loss ở hai cửa sổ đã thử. Tuy nhiên các phép so sánh khác nền và độ bao phủ, các cơ chế còn có thể tương tác; vì vậy không cộng trừ các tỷ lệ này để quy một mức cải thiện riêng cho flow-mix. Cần toggle flow-mix trên cùng cấu hình, seed và cửa sổ để kiểm chứng giả thuyết này.

### 5.3. Thành phần loss và đánh đổi

**Bảng 3. Loss thành phần trung bình, đã nhân trọng số reward.**

| Đợt / controller | Comfort | Energy | Carbon |
| --- | --- | --- | --- |
| A / tuned | 0,00024095 | 0,00482496 | 0,00512572 |
| A / bản cuối | 0,00026759 | 0,00474640 | 0,00501719 |
| B / tuned | 0,00014809 | 0,00157450 | 0,00136918 |
| B / bản cuối | 0,00014976 | 0,00152310 | 0,00133854 |

Energy và carbon giảm đủ bù comfort tăng, nên tổng loss thấp hơn. Trong báo cáo, “tốt hơn” nghĩa là tốt hơn theo hàm mục tiêu tổng, không phải comfort luôn được giữ nguyên.

![Hình trong báo cáo](../results/report_extension/figures/temperature_traces.png)

**Hình 2. Trace sensor trước action ở hai scenario B1 và band quan sát được, so với fixed setpoint. Hai scenario được chọn trước khi đối chiếu kết quả.**

### 5.4. Vai trò của cập nhật theta (RQ3)

**Bảng 4. Loss bảy ngày của tám cặp T1 chạy mới. Phần trăm lấy frozen làm mốc; âm là online tốt hơn.**

| Scenario | Frozen | Online | Online/frozen |
| --- | --- | --- | --- |
| B1 / fairbanks_1 | 0,041056 | 0,039002 | −5,004% |
| B1 / phoenix_5 | 0,013746 | 0,012443 | −9,481% |
| B2 / denver_8 | 0,004918 | 0,004774 | −2,929% |
| B2 / singapore_1 | 0,004374 | 0,004317 | −1,309% |
| B4 / fairbanks_4 | 0,001134 | 0,001112 | −1,985% |
| B4 / phoenix_8 | 0,001248 | 0,001249 | 0,119% |
| B7 / fairbanks_7 | 0,005904 | 0,005301 | −10,212% |
| B7 / phoenix_3 | 0,004396 | 0,004384 | −0,275% |

Online giảm loss ở 7/8 scenario, trung bình 3,884% theo phần trăm từng cặp. Mức giảm lớn nhất là 10,212% ở B7/Fairbanks_7 và 9,481% ở B1/Phoenix_5. Ngoại lệ B4/Phoenix_8 tăng nhẹ 0,119%. Nhận dạng online có lợi trên phần lớn trường hợp được kiểm tra, nhưng lợi ích phụ thuộc động học và điều kiện vận hành thay vì đồng đều ở mọi scenario.

Ở B1/Fairbanks, loss giảm từ 0,04105609 xuống 0,03900174. Comfort giảm mạnh từ 0,00299880 xuống 0,00081718, bù phần energy/carbon tăng nhẹ. Ở B2/Singapore, cả ba thành phần cùng giảm. Vì vậy tác dụng học online không chỉ là tiết kiệm thiết bị: nó còn cải thiện đáp ứng nhiệt ở nơi prior chưa phù hợp. Replay dự báo trong mục 5.7 bổ sung một góc nhìn khác, không thay phép đánh giá closed-loop này.

### 5.5. Joint economizer

Tắt joint nghĩa là thay mapper joint bằng mapper cha FlowMix, giữ nguyên mô hình, RLS, hourly, margin và preheat.

**Bảng 5. Đối chứng bật/tắt joint economizer trên hai cửa sổ ba ngày.**

| Scenario, 864 bước | Joint bật | Joint tắt | Chênh lệch loss |
| --- | --- | --- | --- |
| B1 / Fairbanks | 0,018524421 | 0,018524421 | 0 |
| B1 / Phoenix | 0,011489279 | 0,011489279 | 0 |

Diagnostic ghi 1.423 trường hợp AHU đủ điều kiện xem xét và 21.345 lần đánh giá ứng viên, không lần nào chọn thay đổi joint. Vì vậy mức cải thiện của bản cuối so với tuned không đến từ lớp joint; trên hai cửa sổ thử, lớp này chưa thêm lợi ích nào so với FlowMix.

### 5.6. So sánh bảy ngày với đầy đủ baseline

Đợt D–BASE7 chạy bốn baseline cùng all_off ở cùng scenario và 2.016 bước như D–ML.

**Bảng 6. Loss bảy ngày của bản cuối và năm đối chứng.**

| Controller | B1 Fairbanks, 7 ngày | B2 Singapore, 7 ngày |
| --- | --- | --- |
| bang bang | 0,39017490 | 0,29837713 |
| fixed setpoint | 0,23622291 | 0,02278512 |
| pid | 0,22930449 | 0,02318106 |
| pid water | 0,37866590 | 0,02317672 |
| all off | 1,70022637 | 1,49589202 |
| joint economizer (bản cuối) | 0,03900174 | 0,00431662 |

Bản cuối có loss thấp hơn cả bốn baseline ở cả hai kịch bản. Baseline tốt nhất là PID ở Fairbanks và fixed_setpoint ở Singapore; so với chúng, loss giảm khoảng 82,991% và 81,055%. All_off có energy gần bằng 0 nhưng comfort loss rất lớn, cho thấy tối thiểu hóa chi phí thiết bị bằng cách không điều khiển không giải được mục tiêu tổng.

### 5.7. Sai số dự báo và đường học

**Bảng 7. Sai số dự báo trên cùng trace và mask hợp lệ.**

| Scenario | Predictor | Transition hợp lệ | MAE (K) | RMSE (K) | Bias (K) |
| --- | --- | --- | --- | --- | --- |
| fairbanks 1 | Persistence | 78364 | 0,042218 | 0,154206 | −0,019402 |
| fairbanks 1 | Frozen prior | 78364 | 0,571227 | 0,722569 | 0,442932 |
| fairbanks 1 | Online RLS | 78364 | 0,180549 | 0,239924 | 0,044484 |
| singapore 1 | Persistence | 171190 | 0,024038 | 0,123519 | 0,003542 |
| singapore 1 | Frozen prior | 171190 | 0,129421 | 0,208425 | −0,122974 |
| singapore 1 | Online RLS | 171190 | 0,038220 | 0,090282 | −0,022810 |

RLS giảm MAE mạnh so với prior trên cùng feature và nhãn: từ 0,571 xuống 0,181 K ở Fairbanks và từ 0,129 xuống 0,038 K ở Singapore. Persistence có MAE thấp nhất ở cả hai kịch bản. Về RMSE, persistence tốt hơn RLS ở Fairbanks còn RLS tốt hơn ở Singapore, vì RMSE nhạy với lỗi lớn.

![Hình trong báo cáo](../results/report_final_evidence/figures/prediction_errors.png)

**Hình 3. Predictor cấu trúc được chấm trên cùng mask hợp lệ của default trace, không cộng disturbance.**

Với bước năm phút và quán tính nhiệt lớn, thay đổi nhiệt độ mỗi bước nhỏ, nên dự báo “không đổi” là một mốc mạnh. Persistence không phụ thuộc action nên không cho biết cần cấp bao nhiêu nhiệt, còn planner cần đúng gain theo action của mô hình. Điều này phù hợp với việc loss điều khiển giảm khi bật theta dù MAE gộp không thắng persistence: MAE gộp bị chi phối bởi các transition gần như đứng yên. Kiểm tra trực tiếp giả thuyết này cần đo MAE theo mức lệnh nhiệt (mục 6.3).

![Hình trong báo cáo](../results/report_final_evidence/figures/learning_blocks.png)

**Hình 4. MAE theo block liên tiếp của trace; số mẫu hợp lệ của từng block lưu trong learning_curve.**

Ở Fairbanks, MAE của RLS giảm rõ ở block hai rồi tăng lại ở block ba; ở Singapore, MAE tăng ở block hai rồi giảm. RLS thấp hơn frozen-prior trong từng block, và đường học phản ánh thay đổi điều kiện vận hành chứ không giảm đều như loss huấn luyện.

### 5.8. Chi phí thực thi

Thời gian policy trung bình là 24,79 ms mỗi bước ở Fairbanks và 57,17 ms mỗi bước ở Singapore (đã gồm ghi covariance, theta và feature ra CSV để diagnostic); cả lượt chạy 2.016 bước mất 247,98 s và 462,97 s, gồm khởi tạo môi trường và mô phỏng.

### 5.9. Tác dụng riêng của các cơ chế điều khiển (RQ2)

**Bảng 8. Ablation từng cơ chế trên nền final; đơn vị phần trăm, âm là giữ cơ chế có lợi.**

| Cơ chế | Fairbanks | Phoenix | Denver | Singapore | Mean |
| --- | --- | --- | --- | --- | --- |
| Hourly feedback | −0,144 | 0,000 | −0,100 | 0,000 | −0,061 |
| Hysteresis / latch | −0,368 | −0,656 | −0,652 | −0,698 | −0,594 |
| Adaptive preheat | 0,217 | 0,000 | 0,028 | 0,000 | 0,061 |
| Cooling adaptation | −0,007 | −1,005 | −0,337 | −0,856 | −0,551 |
| Heating adaptation | −0,265 | 0,000 | −0,350 | 0,000 | −0,154 |

![Hình trong báo cáo](../results/report_strengthening_corrected/figures/verified_ablation_heatmap.png)

**Hình 5. Ablation trên nền final. Số âm biểu diễn giảm loss khi giữ cơ chế; ô bằng 0 biểu diễn không đổi loss trong cửa sổ đã thử.**

Hysteresis có lợi trên cả bốn scenario, giảm loss trung bình 0,594%. Kết quả phù hợp cơ chế: giữ quyền dùng adaptive margin qua dao động nhỏ tránh quay lại mức bảo thủ chỉ vì một điều kiện tạm thời không còn đạt. Cooling adaptation cũng tốt hơn trên cả bốn trường hợp, giảm trung bình 0,551%; lợi ích lớn nhất ở Phoenix và Singapore. Hai phép can thiệp này củng cố giải thích rằng điều chỉnh dự phòng theo độ tin cậy và duy trì trạng thái thích nghi giúp giảm vận hành dư.

Heating adaptation và hourly feedback giảm trung bình 0,154% và 0,061%, chủ yếu có tác dụng ở Fairbanks/Denver; hai scenario nóng không đổi tổng loss trong phép thử. Điều này phù hợp phạm vi cơ chế sưởi và cho thấy không nên kỳ vọng mọi refinement tạo gain ở mọi khí hậu. Đây là tác dụng khi giữ các lớp còn lại của final cố định; các phần trăm không được cộng để suy tổng gain của toàn controller.

Adaptive preheat là kết quả ngược chiều: giữ sizing thích nghi làm loss tăng trung bình 0,061%, gồm +0,217% ở Fairbanks và +0,028% ở Denver. Riêng Fairbanks, sizing thích nghi giảm energy/carbon nhưng comfort tăng đủ để tổng loss xấu hơn. Cơ chế có cơ sở thiết kế nhưng lợi ích chưa được xác nhận trong bộ này. Báo cáo giữ nguyên snapshot final để đánh giá T1/T3/T4; không bỏ preheat sau khi nhìn kết quả rồi gán điểm cũ cho cấu hình mới.

### 5.10. Độ ổn định theo seed occupancy (RQ4)

T3 kiểm tra ba seed độc lập cho lịch occupancy trên hai scenario. Mỗi seed dùng chung cho các controller trong cùng cặp; cả final/default, final/frozen và tuned đều khởi tạo lại. Bảng dưới báo mean và độ lệch chuẩn mẫu của phần trăm thay đổi loss, không phải độ lệch giữa các timestep.

**Bảng 9. Độ nhạy theo ba seed occupancy: mean và độ lệch chuẩn.**

| Scenario | So sánh | Mean (%) | SD (điểm %) |
| --- | --- | --- | --- |
| B1 / fairbanks_1 | Online / frozen | −3,989 | 0,477 |
| B1 / fairbanks_1 | Final / tuned | −2,074 | 0,123 |
| B2 / singapore_1 | Online / frozen | −2,150 | 0,042 |
| B2 / singapore_1 | Final / tuned | −0,806 | 0,020 |

Cả 12 phép so sánh ghép cặp theo scenario–seed–loại đối chứng đều có loss thấp hơn ở candidate. Online tốt hơn frozen trung bình 3,989% tại Fairbanks và 2,150% tại Singapore; final tốt hơn tuned lần lượt 2,074% và 0,806%. Trong ba seed đã thử, độ phân tán nhỏ hơn mức cải thiện trung bình, cho thấy kết quả không chỉ xuất hiện ở seed mặc định. Ba seed cung cấp bằng chứng ổn định mô tả, không được dùng để suy một khoảng tin cậy chính xác cho mọi tòa nhà.

### 5.11. Chuyển giao sang hai tòa nhà giữ riêng (RQ4)

T4a giữ nguyên tham số controller và đánh giá B5/Fairbanks_5, B8/Singapore_7 trong bảy ngày. Bảng dưới dùng đủ bốn baseline starter; baseline mạnh nhất được xác định riêng ở mỗi scenario thay vì chọn một baseline yếu để làm đối chứng.

**Bảng 10. Loss bảy ngày trên hai tòa nhà giữ riêng.**

| Controller | B5 / Fairbanks | B8 / Singapore |
| --- | --- | --- |
| bang bang | 0,196317 | 0,315640 |
| fixed setpoint | 0,013968 | 0,025858 |
| pid | 0,013891 | 0,150193 |
| pid water | 0,013809 | 0,077420 |
| thermal interval tuned | 0,001475 | 0,005731 |
| joint economizer | 0,001418 | 0,005685 |

Final giảm loss so tuned 3,826% ở B5 và 0,792% ở B8. So baseline starter mạnh nhất từng scenario, mức giảm tương ứng 89,728% so PID-water và 78,014% so fixed setpoint. Hướng cải thiện được duy trì ở 2/2 tòa nhà giữ riêng đã thử, với mức giảm khác nhau giữa B5 và B8.

Sự khác nhau giữa B5 và B8 không chỉ do khí hậu: cấu trúc, thiết bị, lịch và thời điểm bắt đầu cũng thay đổi. Kết quả được hiểu là chuyển giao có thích nghi online sang hai tòa nhà public chưa thấy trong lịch sử tinh chỉnh local đã lưu. Đây là phạm vi phù hợp với cách mô hình được khởi tạo từ metadata và tự cập nhật từ transition của episode mới, thay vì học một luật gắn với building ID.

### 5.12. Hiệu quả trong episode 30 ngày (RQ4)

**Bảng 11. Mean loss của episode liên tục 30 ngày.**

| Controller | Mean loss 30 ngày | Số bước |
| --- | --- | --- |
| joint economizer | 0,043927967 | 8640 |
| thermal interval tuned | 0,044459278 | 8640 |

Trên B1/Fairbanks_1, final đạt mean loss 0,043927967 so tuned 0,044459278, giảm 1,195% trong toàn 8.640 bước. Đây là một trajectory liên tục gồm ngày làm việc và cuối tuần, không phải ghép các rollout ngắn. Mức cải thiện có mặt ở cả bốn block bảy ngày và block hai ngày cuối; vì vậy kết quả tháng không chỉ do một cửa sổ đầu thuận lợi.

**Bảng 12. Phân rã episode 30 ngày theo các block liên tiếp.**

| Cửa sổ trong tháng | Final | Tuned | Thay đổi (%) |
| --- | --- | --- | --- |
| Ngày 1–7 | 0,039002 | 0,039441 | −1,113 |
| Ngày 8–14 | 0,063205 | 0,063843 | −0,999 |
| Ngày 15–21 | 0,043307 | 0,043856 | −1,251 |
| Ngày 22–28 | 0,032448 | 0,032882 | −1,322 |
| Ngày 29–30 | 0,036053 | 0,036812 | −2,062 |

Các block thuộc cùng một episode và có trạng thái học nối tiếp, nên không xem là năm lần lặp độc lập. Trên một scenario B1/Fairbanks_1 dài 30 ngày đã thử, final giảm loss 1,195% so với tuned; bằng chứng đổi tòa nhà được cung cấp riêng ở mục 5.11.

### 5.13. Kết quả Kaggle public

Điểm Kaggle public đã ghi nhận cho snapshot thermal_interval_tuned là 0,00988 (kết quả nộp do người thực hiện cung cấp). Đây là điểm leaderboard; mean reward Atlanta ở Phụ lục A là phép chạy gateway riêng. Điểm public của cấu hình cuối chưa được cung cấp trong bộ bằng chứng này.

## 6. Thảo luận và giới hạn

### 6.1. Ý nghĩa đối với học máy và điều khiển

Các phép so sánh trả lời những câu hỏi khác nhau: bản cuối thấp hơn baseline tốt nhất ở 4/4 kịch bản ba ngày; cập nhật theta tốt hơn giữ prior ở 7/8 kịch bản bảy ngày; ablation đo tác dụng từng cơ chế trên bốn kịch bản. Hướng giảm loss cũng xuất hiện ở ba seed occupancy trên hai kịch bản, ở 2/2 tòa nhà giữ riêng và trên một episode 30 ngày. Những phạm vi này cho phép liên hệ cơ chế với kết quả mà không đồng nhất số transition với số phép thử độc lập.

Độ chính xác mô hình và chất lượng điều khiển vẫn không đồng nhất. RLS chưa thắng persistence về MAE một bước nhưng cập nhật theta giảm loss ở 7/8 scenario. Mô hình phụ thuộc action còn cung cấp gain phục vụ quyết định phản thực, trong khi persistence không biểu diễn tác động cấp nhiệt. Đồng thời, implicit airside dự báo tốt hơn nhưng pilot điều khiển xấu hơn; joint search không đổi action ở C2; adaptive preheat không tạo gain trong T2. Những kết quả này cho thấy phần có cơ chế hợp lý vẫn phải được kiểm chứng closed-loop.

### 6.2. Phạm vi của kết quả

Bộ đánh giá đã mở rộng tới cả sáu tòa nhà training được cung cấp, nhưng mỗi tòa nhà chỉ có một số tổ hợp thời tiết/thời điểm được thử. Hai tòa nhà B5/B8 được giữ riêng trong quy trình local, không phải hidden evaluation. Vì vậy kết luận chuyển giao được gắn với hai trường hợp này; không suy mức giảm tương tự cho mọi building hoặc khí hậu mới.

Ngân sách tính toán cho phép ba occupancy seed trên hai scenario và một cặp 30 ngày, chưa tạo một thiết kế đầy đủ nhiều seed × mọi scenario × cả tháng. Mô hình sáu feature, nhiệt cấp ước lượng và horizon ngắn là đánh đổi giữa biểu diễn và chi phí. Các refinement có tương tác; hiệu ứng ablation trên final không phải phần trăm đóng góp độc lập để cộng lại. Trace dự báo lịch sử chưa có đầy đủ timestamp/zone ID để phân tích lỗi theo từng zone, trong khi kết luận control mới dựa trên reward và snapshot đã audit.

### 6.3. Công việc tiếp theo

Hướng mở rộng phù hợp là lặp held-out trên nhiều tổ hợp thời tiết/seed, đo lỗi dự báo theo mức kích thích action và kiểm tra sizing preheat với đối chứng riêng. Việc bỏ hoặc thay preheat cần một cấu hình mới và đánh giá mới; kết quả hiện tại không được sửa hậu nghiệm để làm mọi thành phần đều có lợi. Các phép thử tiếp theo ưu tiên đo riêng flow-mix và mở rộng chuyển giao trong ngân sách tính toán cho phép.

## 7. Kết luận

Báo cáo trình bày quá trình phát triển điều khiển HVAC từ luật phản hồi đến mô hình nhiệt grey-box học online và interval planning, với 15 snapshot cùng hai nhánh thử nghiệm không được chọn. Kết quả so baseline cho thấy lợi ích lớn của pipeline dự báo–mapping; các refinement sau tuned tạo mức giảm nhỏ hơn nhưng được giải thích bằng phép can thiệp cụ thể.

Cập nhật theta giảm loss ở 7/8 scenario, trung bình 3,884%. Hysteresis và cooling adaptation cho hiệu quả ablation rõ nhất, lần lượt giảm trung bình 0,594% và 0,551%; heating/hourly có lợi nhỏ hơn và phụ thuộc nhu cầu sưởi, còn adaptive preheat chưa được xác nhận có lợi. Ba seed occupancy duy trì hướng cải thiện của final và online learning. Trên hai tòa nhà giữ riêng, final tiếp tục tốt hơn tuned và cả bốn baseline starter; episode 30 ngày duy trì mức giảm 1,195% so tuned. Các kết quả củng cố khả năng chuyển giao có thích nghi của controller trong phạm vi đã thử, đồng thời làm rõ thành phần nào thực sự tạo lợi ích và thành phần nào cần xem xét lại.

## Tài liệu tham khảo

[1] Smart Buildings Challenge Organizers, Smart Buildings Competition 2026, [trang competition](https://smart-buildings-2026.github.io/competition/) và [starter kit](https://github.com/smart-buildings-2026/starter-kit). Phiên bản thực nghiệm xác định bằng hash trong protocol.

[2] E. T.-H. Shieh và C. Fu, Online Identification Can Replace a Floor-Plan Prior on Unseen Buildings, 2026. [arXiv:2611.33656v1](https://arxiv.org/html/2611.33656v1).

[3] N. Sirivara, Schedule-Aware Demand-Based Reset: A Structured Rule-Based Controller for Cross-Building HVAC Transfer, Smart Buildings Competition Track, NeurIPS 2026. [Kho mã tác giả](https://github.com/neelsirivara/neurips2026-smart-buildings).

[4] S. Morev, Stop Heating an Empty Building: Reward Anatomy and a Supervisory Layer for the NeurIPS 2026 Smart Buildings Challenge. [Mã và paper](https://github.com/MorS1337/sb26-stop-heating).

[5] H. R. Rudra và cộng sự, Diagnosing the Transfer Gap of a Physics Prior Planner for HVAC Control, 2026. [arXiv:2611.35718v1](https://arxiv.org/html/2611.35718v1).

## Phụ lục A. Các phiên bản và kết quả gateway lịch sử

Mean reward dưới đây lấy từ output notebook example Atlanta, 8.641 bước; đây không phải điểm leaderboard và không so trực tiếp với cửa sổ local ngắn.

**Bảng A.1. Mean reward gateway của các notebook lịch sử.**

| Phương pháp | Mean reward | Nội dung chính |
| --- | --- | --- |
| rule v2 | −0,0241388716 | Luật phản hồi nền |
| rule v3 | −0,0201843576 | Giảm damper khi sưởi |
| pressure v4 | −0,0138623543 | Áp suất theo damper |
| adaptive rls | −0,0180804642 | Implementation RLS độc lập |
| adaptive mpc | −0,0071353846 | Tìm action rời rạc có fallback |
| thermal interval | −0,0028783454 | Mô hình và khoảng nhiệt |
| thermal interval tuned | −0,0028488542 | Điều chỉnh prior/margin/tham số |
| aware | −0,0028302830 | Margin theo biến thiên residual |
| fine sat preheat | −0,0028449527 | Fine SAT và chuẩn bị nhiệt |
| schedule refined | Chưa có output xác minh | Preset lịch và plant |
| state cooling | −0,0028139618 | Cooling margin thích nghi |
| dual risk | −0,0028117275 | Rủi ro nóng/lạnh |
| dual hysteresis | −0,0028079390 | Latch điều kiện margin |
| hourly heatlearn | −0,0027834476 | Surplus sưởi theo giờ |
| Bản cuối | −0,0027499360 | Hourly/preheat/flow-mix/joint |

Mã Python được kiểm tra bằng replay 144 observation mỗi phương pháp, chín unit test và smoke hai bước.

## Phụ lục B. Cấu hình phương pháp

**Bảng B.1. Cấu hình các thành phần phương pháp.**

| Thành phần | Giá trị hoặc quy tắc | Ý nghĩa |
| --- | --- | --- |
| Bước điều khiển | 5 phút | 288 bước/ngày |
| Cửa sổ A/C | 864 bước | 3 ngày; không bỏ warm-up trong chỉ số chính |
| Cửa sổ B/D | 2.016 bước | 7 ngày từ timestamp mặc định |
| Process seed | 20261205 | Seed occupancy/convection theo config |
| Kích thước hồi quy | 6 hệ số/zone, covariance 6×6 | Chi phí nhỏ, biểu diễn gộp |
| Forgetting factor | 0,9995 | Trọng số dữ liệu cũ giảm chậm |
| Clip residual khi cập nhật | ±0,5 K | Giới hạn tác động outlier |
| Guard nhãn transition | Trị tuyệt đối dưới 3 K và hữu hạn | Không dùng nhãn bất thường để fit |
| Hằng số khối nhiệt | 24 bước | Trạng thái EMA, không phải sensor sàn |
| Hằng số disturbance | 5,8 bước | Bù residual nhanh |
| Horizon interval | 2 bước | Xấp xỉ ngắn hạn |
| Gain floor | 10⁻⁴ | Tránh chia cho gain gần 0 |
| Hourly EMA / target | 0,186 / 0,086 K | Feedback sưởi theo giờ |
| Hourly cap / min samples | 0,138 K / 4 | Giới hạn correction và cold start |
| Adaptive preheat | 40–100% capacity, forecast tối đa 192 bước | Sizing theo thiếu nhiệt dự báo |
| Flow-mix | Tối đa 8 lần, tolerance 0,001 K | Fixed-point có fallback |

Các giá trị trên mô tả cấu hình cuối, không áp ngược cho cả 15 notebook. MAE là trung bình trị tuyệt đối của nhãn trừ dự báo, RMSE bình phương lỗi trước khi lấy trung bình, bias giữ dấu nhãn trừ dự báo; bias dương nghĩa là predictor dự báo độ tăng nhiệt thấp hơn thực đo.

## Phụ lục C. Kiểm toán kết quả D–ML

Kiểm toán chỉ đọc dữ liệu (audit_final_report.py), không chạy simulator. Kết quả: 14/14 lượt đủ 2.016 reward-row (tổng 28.224 bước); reward hữu hạn; các thành phần loss cộng đúng (dung sai 10⁻⁶ mỗi bước, 10⁻¹⁰ khi so mean với summary); hash nguồn và cấu hình khớp protocol; structural forecast bằng tích theta trước fit với feature. Bảng dưới cho thấy nhánh frozen giữ nguyên hệ số nhưng covariance và disturbance vẫn được cập nhật.

**Bảng C.1. Thống kê trace và cập nhật tham số D–ML.**

| Scenario / biến thể | Dòng trace | Transition hợp lệ | Dòng theta thay đổi | Dòng covariance thay đổi | Dòng disturbance thay đổi |
| --- | --- | --- | --- | --- | --- |
| Fairbanks / online | 78.546 | 78.364 | 78.364 | 78.364 | 29.666 |
| Fairbanks / frozen | 78.546 | 78.390 | 0 | 78.390 | 29.693 |
| Singapore / online | 171.190 | 171.190 | 171.190 | 171.190 | 77.350 |
| Singapore / frozen | 171.190 | 171.162 | 0 | 171.162 | 77.322 |

Số transition hợp lệ của online và frozen khác nhau vì trajectory và điều kiện guard khác nhau; replay dùng tập của online cho cả ba predictor. Mã và kết quả nằm trong repo nộp kèm: transfer_policy.py, thư mục results/report_suite (A/B), report_extension (C1/C2), report_final_evidence (D–ML, D–BASE7, replay) và manifest các notebook.

## Phụ lục D. Kết quả bổ sung và tái lập

Nguồn T1/T3/T4: results/report_remaining_complete gồm cấu hình cố định, snapshot mã, môi trường, 48 lượt chạy và các bảng tổng hợp. Audit kiểm tra đủ 89.280 bước, hash source/config/assets, tính hữu hạn của reward, độ khớp summary và seed/timestamp/occupancy stream của các cặp.

Nguồn T2: results/report_strengthening_corrected gồm 24 cấu hình và 20 cặp ablation. Audit kiểm tra fixture/parity, reward ghép cặp và action trajectory; các bảng đóng góp cơ chế dùng trực tiếp những cặp này.

Các bảng nguồn để kiểm tra lại: paired_effects.csv cho tám cặp theta và các seed; seed_summary.csv cho mean/SD; heldout_comparison.csv cho baseline mạnh nhất; long_horizon.csv cho block tháng; ablation_pairs.csv cho delta loss thành phần từng cơ chế. Các kết quả bất lợi và bằng nhau được giữ nguyên. Không thực hiện tìm kiếm tham số trong đợt xác nhận.


## Phụ lục E. Chi tiết triển khai và lịch sử các nhóm phương pháp

### E.1. Từ luật phản hồi đến điều phối áp suất: V2, V3 và V4

Ba phiên bản đầu xác lập một controller phản hồi dễ kiểm tra, sau đó giảm vận hành dư ở phần gió và áp suất. Chúng chưa sử dụng mô hình dự báo. Đầu vào là nhiệt độ zone và hai biên heating/cooling sau khi khôi phục đơn vị; đầu ra được phân phối theo quan hệ AHU–zone trong metadata.

Luật V2 (rule_v2). Với mỗi zone, đặt h = max(T_low − T, 0), c = max(T − T_high, 0). Damper nhận clip(max(h,c)/2; 0; 1), van reheat nhận clip(h/2; 0; 1). Mức lệch 2 K tương ứng effort đầy đủ. AHU bật khi nhóm có nhu cầu, lấy nhu cầu lớn nhất để đặt áp suất; SAT là 290 K khi cần lạnh và 305 K trong trường hợp còn lại, tỷ lệ tuần hoàn 0,7. Nhu cầu sưởi lớn nhất toàn nhà đồng thời điều khiển nhiệt độ nước và bơm.

Ưu điểm của V2 là luồng quyết định trực tiếp: có thể đối chiếu một zone thiếu 1 K với effort khoảng 0,5 và kiểm tra ngay action mapping. Điểm yếu là cùng một độ lệch nhiệt tạo cùng effort dù các phòng khác nhau về kích thước, quán tính và công suất thiết bị. Controller cũng chưa biết nhiệt độ sẽ tiếp tục tăng hoặc giảm sau lệnh hiện tại.

Giảm gió khi sưởi ở V3 (rule_v3). V3 giữ kế hoạch nền nhưng giảm yêu cầu damper của zone đang lạnh xuống 0,5 × min((T_low − T)/2; 1), trong khi giữ yêu cầu van sưởi của V2. Cơ sở là sưởi không nhất thiết cần tăng gió và reheat cùng tỷ lệ: thêm gió có thể tăng điện quạt và lượng không khí lạnh phải gia nhiệt lại. Thay đổi này tách hai mức effort vốn đi cùng nhau ở V2.

Áp suất theo nhu cầu ở V4 (pressure_v4). Sau kế hoạch V3, controller lấy độ mở damper vật lý lớn nhất d_max trong nhóm. Khi AHU chạy, áp suất đặt là max(200; 2000 × d_max) Pa; khi AHU tắt thì đặt 0. Đây là luật tuyến tính theo damper, khác công thức áp suất theo bình phương tỷ lệ airflow trong mapper dự báo về sau. Quyết định bật/tắt vẫn từ V3, không thêm dwell timer.

Log gateway Atlanta của ba bản lần lượt có mean reward −0,02413887, −0,02018436 và −0,01386235. Chuỗi này cho thấy hiệu quả của các cấu hình điều phối ngày càng tiết kiệm hơn ở ví dụ đã chạy. Bảng local V2/V4 trong mục kết quả dùng để so trên nhiều scenario; bản V3 được giữ trong lịch sử gateway để thể hiện chính xác bước chuyển giữa hai luật.

### E.2. Học động học và lựa chọn hành động: adaptive RLS và adaptive MPC

Giới hạn của luật phản hồi dẫn đến câu hỏi tiếp theo: cùng một action sẽ làm mỗi zone thay đổi nhiệt độ bao nhiêu? Hai implementation sử dụng mô hình học online để đưa thông tin động học vào quyết định, nhưng có cách lập lệnh khác nhau.

Adaptive RLS (adaptive_rls) là một implementation độc lập, không phải tên khác của thermal_interval. Luồng xử lý gồm xác minh mapping, tạo prior từ zone map, đọc observation, cập nhật trạng thái ngày, học transition đã hoàn tất, ước lượng nhiệt độ hiện tại, tính nhu cầu nhiệt rồi giải lệnh AHU theo nhóm. Nó kết hợp khối nhiệt chậm, disturbance, lịch, optimal start và flush. Preset notebook dùng horizon hai bước, margin sưởi/lạnh 0,283/0,260 K và hằng số disturbance 7,28 bước.

Adaptive MPC (adaptive_mpc) dùng dự báo để chấm các lệnh thiết bị rời rạc và giữ controller nền làm fallback. Tối ưu chỉ được mở cho nhóm có ít nhất 48 cập nhật, residual dưới 0,75 K và đủ biến thiên kích thích ở đầu vào air; nhóm cần sưởi còn kiểm tra kích thích heat. Kiểm tra kích thích có ý nghĩa riêng: nhiều mẫu đầu vào gần như không đổi chưa giúp nhận dạng tốt phản ứng trước một action mới.

Lưới ứng viên gồm SAT 285/290/305 K, áp suất 600/1500 Pa, damper 0,1/0,25/0,5/0,75/1 và van 0/0,1/0,3/1, cùng lựa chọn tắt. Hàm chấm nội bộ kết hợp vi phạm nhiệt độ bình phương với 0,002 lần energy proxy. Sau khi chọn lệnh cho các nhóm, controller đồng bộ bơm và lưu lệnh cuối cho bước nhận dạng tiếp theo.

Điểm gateway adaptive_rls là −0,01808046, còn adaptive_mpc là −0,00713538. Sự khác biệt này nhấn mạnh vai trò của cả quy trình sử dụng mô hình: cùng có RLS không đồng nghĩa có cùng chất lượng điều khiển. MPC cải thiện quyết định so với phản hồi thuần, nhưng lưới action thưa và proxy vẫn để lại khoảng cách giữa nhu cầu nhiệt của zone với lệnh plant thực hiện được.

### E.3. Tách nhu cầu nhiệt khỏi action: thermal interval và bản tuned

Thermal interval (thermal_interval) tổ chức controller thành hai tầng như mục 3.3: planner tìm khoảng công suất nhiệt từng zone, mapper chuyển khoảng đó thành SAT, airflow, reheat và các setpoint chung. Cách tổ chức này tránh phải tìm trực tiếp mọi tổ hợp action của cả tòa nhà. Mô hình grey-box, RLS và bù trễ cung cấp forecast; horizon H = 2 cho xấp xỉ phản ứng ngắn hạn.

Với forecast tự do, forecast khi thêm 1 kW và gain tương ứng, planner tính cận nhiệt đủ đưa nhiệt độ vào band. Cận được giới hạn bởi công suất sưởi/lạnh của zone. Nếu khoảng chứa 0, việc chưa cấp nhiệt có thể đã phù hợp. Mapper sau đó giải sự phụ thuộc dùng chung giữa các zone thuộc một AHU, thay vì ra lệnh mỗi zone hoàn toàn độc lập.

Thermal interval tuned (thermal_interval_tuned) giữ kiến trúc này nhưng chỉnh bộ tham số. Heating margin giảm từ 0,283 xuống 0,23 K; cooling margin từ 0,260 xuống 0,21 K; hằng số disturbance từ 7,28 xuống 5,8 bước; hệ số nhân envelope prior tăng từ 1,1 lên 1,3. Forgetting factor 0,9995 và khối nhiệt chậm 24 bước được giữ nguyên. Các tham số khác gồm κ = 0,752 và cửa sổ flush 44 bước.

Giảm margin làm planner bớt kéo nhiệt độ sâu vào vùng comfort; disturbance nhanh hơn giúp bù lệch vận hành sớm hơn. Đây là một bộ điều chỉnh phối hợp, không phải một luật mới cho từng building ID. Gateway cải thiện từ −0,00287835 của interval nền lên −0,00284885 của tuned. Bản tuned được chọn làm mốc nội bộ cố định để phân tích các refinement tiếp theo, còn baseline competition vẫn được đối chiếu riêng.

### E.4. Margin theo sai số: aware, state cooling, dual risk và hysteresis

Margin cố định phải dùng cùng mức dự phòng cho cả zone dễ và khó dự báo. Nhóm phương pháp này khai thác sai số đã quan sát để phân bổ lại dự phòng: giảm điều khiển dư khi mô hình ổn định nhưng duy trì bảo vệ ở phía có rủi ro vượt band.

Aware (aware) điều chỉnh margin dựa trên độ biến thiên residual, nhằm thay mức bảo thủ cố định bằng thông tin chất lượng dự báo. Nó là một nhánh đánh giá uncertainty, không phải việc thay thế RLS bằng một mô hình học khác. Mean reward gateway của nhánh này là −0,00283028.

State cooling (state_cooling) tập trung vào sai số một phía. Khi forecast đến hạn, controller lưu e = T_observed − T_predicted; e dương là trường hợp thực tế nóng hơn dự báo, nguy hiểm cho biên trên. Bộ nhớ giữ tối đa 48 vector lỗi và dùng risk xấp xỉ max(0; Q99(e)). Target margin là clip(risk + 0,04; 0,12; HIGH_MARGIN), chỉ áp dụng khi occupied, sau morning + 3 giờ và đủ điều kiện độ tin cậy.

Các điều kiện gồm ít nhất 24 lỗi, 12 bước ổn định và 200 accepted updates; kiểm tra cả sensor và state estimate. Margin giảm tối đa 0,02 K mỗi bước, còn khi cần bảo thủ hơn có thể tăng ngay. Nhờ đó chỉ zone đủ điều kiện được giảm yêu cầu làm lạnh, thay vì giảm đồng loạt toàn nhà. Gateway đạt −0,00281396; so tuned, loss tương đối trung bình trong đợt A giảm 0,293%.

Dual risk (dual_risk) mở rộng cùng tư tưởng sang phía sưởi. Phía làm lạnh quan tâm thực tế nóng hơn forecast, còn phía sưởi cần xử lý nguy cơ thực tế lạnh hơn forecast. Hai phía được đánh giá riêng vì chi phí và rủi ro thiếu sưởi không đối xứng với thiếu lạnh. Gateway của dual risk là −0,00281173.

Dual hysteresis (dual_hysteresis) xử lý dao động ở điều kiện đủ tin cậy bằng hai latch theo zone. Quy tắc tổng quát là latch_next = (latch_previous OR entry_condition) AND safe_to_keep. Điều kiện vào yêu cầu dữ liệu và trạng thái ổn định; điều kiện giữ cho phép tiếp tục thích nghi qua dao động nhỏ nhưng nhả latch khi nhiệt độ tiến sát biên hoặc ra ngoài khung lịch cho phép. Với heating, điều kiện vào còn yêu cầu sensor/current cao hơn biên thấp ít nhất 0,15 K; khoảng bảo vệ khi giữ latch là 0,02 K.

Latch giữ quyền sử dụng adaptive margin, không khóa damper hoặc bắt AHU chạy một thời lượng tối thiểu. Snapshot hysteresis dùng cooling floor 0,12 K và heating floor 0,10 K; các floor 0,08 K xuất hiện ở nhánh hourly/final sau đó. Gateway đạt −0,00280794. So state cooling, cấu hình dual hysteresis giảm loss tương đối trung bình 0,369% ở A, với đánh đổi comfort trình bày trong phần kết quả.

### E.5. Refine lịch và preconditioning: fine SAT–preheat và schedule refined

Điều khiển ổn định trong giờ có người vẫn có thể vận hành dư quanh thời điểm mở/đóng ca. Hai nhánh này tập trung vào chuyển tiếp lịch và lựa chọn lệnh plant: chuẩn bị đủ nhiệt trước giờ comfort, tránh tiếp tục chạy vì tín hiệu occupancy còn trễ và giảm duy trì thiết bị khi không cần dùng.

Fine SAT–preheat (fine_sat_preheat) kết hợp lưới tìm SAT chi tiết hơn với JIT preconditioning. Lưới mịn cho mapper thêm lựa chọn cân bằng chiller, quạt và reheat; JIT hướng tới chỉ chuẩn bị nhiệt đủ gần thời điểm cần. Notebook bật cả fine search và JIT start. Gateway của tổ hợp là −0,00284495, tốt hơn tuned một lượng nhỏ nhưng kém aware; kết quả này giúp phân biệt nhánh thử nghiệm với một bước cải thiện chắc chắn trong chuỗi chính.

Schedule refined (schedule_refined) là preset riêng, bật các refinement về fine SAT, cooling margin buổi chiều, xử lý occupancy lag cuối ngày, optimal-start heating share, dùng ngày occupied gần nhất để suy nhu cầu flush và rút holiday wait. Phần plant bổ sung cold-mix reheat floor, bảo vệ preheat khi ngoài trời rất lạnh và boiler idle setback. Adaptive heating margin trong preset này tắt; vì vậy cơ chế học heating margin thuộc nhánh khác, không gộp ngược vào đây.

Các thay đổi lịch có đánh đổi rõ: chờ ngắn hơn có thể giảm chạy ngày vắng nhưng gặp người đến muộn; giảm nhiệt nước lúc idle tiết kiệm duy trì nhưng cần phục hồi khi reheat trở lại. Schedule refined được mô tả về cơ chế; Phụ lục A liệt kê output gateway sẵn có của các phiên bản.

### E.6. Học sưởi dư theo giờ: hourly heatlearn

Ngay cả khi dự báo ngắn hạn khá ổn, một zone vẫn có thể nhận dư nhiệt lặp lại ở những giờ nhất định. Hourly heatlearn (hourly_heatlearn) thêm bộ nhớ surplus theo cặp zone–giờ để hiệu chỉnh có chọn lọc yêu cầu sưởi. Khác với RLS học động học nhiệt, thành phần này học một correction cho quyết định điều khiển trên nền mô hình đang dùng.

Controller chỉ áp dụng correction sau khi đủ mẫu, cập nhật surplus bằng EMA và chặn độ lớn điều chỉnh. Ở cấu hình cuối, EMA là 0,186, surplus target 0,086 K, correction cap 0,138 K và tối thiểu bốn mẫu. Các giá trị này thuộc preset cuối sau tìm kiếm tham số; snapshot hourly lịch sử dùng bộ tham số riêng. Correction được trừ khỏi yêu cầu sưởi trong điều kiện được phép, trong khi floor, guard và planner vẫn kiểm soát biên an toàn.

Hiệu chỉnh theo giờ tránh tăng hoặc giảm sưởi đồng loạt cho cả ngày: một zone có surplus vào buổi trưa không nhất thiết cần bớt nhiệt lúc mới mở ca. Đây là bước từ thích nghi theo độ tin cậy dự báo sang feedback có cấu trúc theo lịch vận hành. Gateway hourly đạt −0,00278345. So dual hysteresis, loss tương đối trung bình ở A giảm 0,222%, chủ yếu nhờ energy/carbon.

### E.7. Cấu hình cuối: adaptive preheat, flow-mix và joint economizer

Cấu hình cuối giữ nền học online, margin thích nghi và hourly feedback, đồng thời cải tiến cách phân bổ nhiệt trước ca và phép tính gió hồi. Tên registry joint_economizer chỉ toàn bộ tổ hợp này; lớp joint search là một thành phần bên trong.

Adaptive preheat sizing. Thay vì luôn yêu cầu một tỷ lệ công suất cố định khi preheat, controller dự báo nhiệt độ tự do tại giờ bắt đầu comfort, dùng gain tới thời điểm đó để ước lượng nhiệt còn thiếu rồi clip yêu cầu trong 40–100% capacity. Dự báo tối đa 192 bước; yêu cầu được tính lại khi đang preheat, còn trigger và logic sát giờ ca tiếp tục dùng nền lịch. Cơ chế hướng tới giảm nhiệt cấp dư trước giờ có người mà vẫn giữ khả năng phục hồi nhiệt.

Flow-mix. Trung bình nhiệt độ zone không trọng số coi các phòng đóng góp gió hồi ngang nhau. Bản mới dùng T_return = Σ(C_i T_i)/ΣC_i, với C_i là heat-capacity rate tỷ lệ airflow. Ví dụ minh họa hai zone 20°C và 24°C nhận 80%/20% gió sẽ cho return 20,8°C thay vì 22°C. Chênh lệch này ảnh hưởng mixed air và reheat cần cấp.

Vì airflow phụ thuộc điều kiện gió cấp và khoảng nhiệt yêu cầu, mapper giải lặp: ước lượng return → tính supply/airflow → tính lại return → kiểm tra hội tụ. Giới hạn là tám lần lặp và tolerance 0,001 K; không hội tụ thì dùng mapper cha. Như vậy thay đổi nằm ở tính tự nhất quán của mapping, không ở việc tạo thêm công suất nhiệt ngoài giới hạn thiết bị.

Joint economizer. Trên mapper flow-mix, controller thử SAT thuộc {285; 287; 289; 291; 293} K và tỷ lệ tuần hoàn thuộc {0; 0,35; 0,7}. Mỗi ứng viên được tính lại điều kiện trộn và action, kiểm tra khả thi rồi so chi phí proxy với phương án cha. Phương án cha luôn được giữ làm lựa chọn nền. Tìm kiếm phối hợp có thể cân bằng giảm chiller với chi phí quạt/reheat tốt hơn quyết định tuần hoàn chỉ theo nhiệt độ ngoài trời.

Gateway cấu hình cuối đạt −0,0027499360. Trong A/B, bản cuối giảm loss so tuned lần lượt 1,417% và 3,920% theo mean relative change. Phép tắt riêng joint search ở hai cửa sổ C2 không đổi action hoặc loss: kết quả của tổ hợp cuối được phân biệt với lợi ích biên của riêng lớp joint. Các bảng thành phần và can thiệp trong mục 5 làm rõ phần hiệu quả đã quan sát được.

### E.8. Hai thử nghiệm không được chọn và bài học thiết kế

Startup memory (fail_startup_memory). Giả thuyết là thiếu nhiệt đầu ca lặp lại cho thấy forecast preheat còn lạc quan. Controller giữ hai đầu ca gần nhất của từng zone, chỉ commit ngày đã quan sát có người. Nếu cả hai nhiệt độ thấp hơn comfort_low − 0,05 K, thiếu hụt trung bình tạo reserve tối đa 0,20 K, cộng vào trigger và target preheat cho ca sau.

Pilot 864 bước cho loss 0,005575533410 → 0,005581024072, tăng 0,09848%. Comfort gần như không đổi nhưng energy/carbon tăng. Thử nghiệm chỉ ra rằng có một lỗi nhiệt độ lặp lại chưa đủ để biện minh cho cấp thêm nhiệt: phần correction phải tạo lợi ích comfort đủ bù chi phí vận hành. Cơ chế reserve này không được bật trong cấu hình cuối.

Implicit airside (fail_implicit_airside). Nhánh này sửa mô hình trao đổi nhiệt theo gió khi nhiệt độ zone thay đổi ngay trong bước. Dự báo dùng dạng độ tăng nhiệt bằng drift cộng nhiệt gió ở đầu bước, chia cho hệ số 1 + gain × C/1000. Khi nhãn đã đến, nhiệt cuối bước được dùng để học; mapping cũng có hiệu chỉnh và fallback khi forecast biến động lớn.

Trên replay hai đoạn trace cũ, current MAE giảm 2,41%/2,85% và issued-next MAE giảm 1,80%/1,85%. Nhưng pilot vòng kín 864 bước cho loss 0,005569453449 → 0,005595357252, tăng 0,46510%; comfort loss tăng từ 0,000410867033 lên 0,000455585786, tiết kiệm energy/carbon không đủ bù. Đây là trường hợp trực tiếp cho thấy cải thiện một predictor trên trajectory cũ chưa bảo đảm cải thiện controller tạo trajectory mới.

Hai nhánh thất bại bổ sung tiêu chí lựa chọn: giữ cả forecast metric và reward thành phần, đánh giá full window có preheat, và quyết định giữ/bỏ bằng hiệu quả closed-loop. Các kết quả được dùng để giải thích quá trình phát triển, không đưa vào cấu hình nộp cuối.

### E.9. Tổng hợp vai trò của các phiên bản

Mười lăm notebook được phân biệt theo thay đổi thực hiện: ba luật V2/V3/V4; hai implementation adaptive RLS/MPC; nền thermal interval và bản tuned; bốn nhánh aware/state cooling/dual risk/dual hysteresis; hai nhánh fine SAT–preheat và schedule refined; hourly heatlearn; cấu hình joint_economizer cuối. Hai thử nghiệm startup memory và implicit airside được giữ làm đối chứng thiết kế không thành công.

Sơ đồ phát triển theo cơ chế là: phản hồi hiện tại → điều khiển dùng mô hình → tách nhu cầu nhiệt và mapping → margin theo sai số → feedback theo giờ và refine plant. Aware, fine SAT–preheat và schedule refined là các nhánh khảo sát, không phải mọi bản đều được ghép tuần tự vào bản cuối. Nền grey-box/RLS/interval tham khảo [2]; phần này mô tả cách triển khai, hiệu chỉnh và kiểm chứng các cấu hình cụ thể trong dự án.

Phụ lục A đối chiếu tên phiên bản với mean reward gateway. Mục 5 phân tích hiệu quả theo scenario, thành phần loss và các phép can thiệp; nhờ đó nội dung phương pháp trả lời thay đổi được thực hiện như thế nào, còn phần kết quả trả lời thay đổi đó thể hiện tác dụng ở đâu.


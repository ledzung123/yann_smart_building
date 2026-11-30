# Tái lập v1r — đặc tả và tiến độ

Ngày bắt đầu: 29/11/2026. Bản MPC trước có điểm Kaggle **0,01803 do người dùng báo**; giữ nguyên để đối chứng. Mục tiêu ban đầu là triển khai theo mô tả công bố, ghi rõ phần thiếu thông tin. Bản v1r gốc giữ nguyên; nhánh mở rộng của nhóm được ghi riêng cuối tài liệu. Đây chưa phải tái lập thành công kết quả.

**Phạm vi hiện tại:** tái dựng controller chính **v1r** theo đặc tả công bố, gồm model/prior, RLS, bias, bù trễ, planner H=2, plant mapping, lịch, optimal start, night flush và evening trim. **Không phải tái lập toàn bộ bài báo hoặc bảo đảm tương đương mã tác giả**: chưa làm lại các bộ generated val18p/hard18x/hold18, ROM/boilerfix, ablation, tìm tham số CMA-ES, BOPTEST, frost target và các cải tiến v1s–v1y. Dùng các hằng số công bố, không chạy lại quá trình tìm ra chúng. Các lựa chọn tái dựng thiếu mã gốc vẫn được ghi rõ dưới đây. Đây cũng chưa phải cải tiến phương pháp so với paper; phần cải thiện đã đo là so với MPC cũ của nhóm.

## Nguồn và phiên bản

Chốt [arXiv:2611.33656v1](https://arxiv.org/html/2611.33656v1), **controller v1r**, public 0,00996 ở Table 1. v1y/public 0,00961 là giai đoạn sau. Không ghép thay đổi Appendix B.7 vào v1r. Appendix C dự kiến phát hành script sau 15/01/2027; hiện chưa có mã tác giả để xác nhận tương đương từng lệnh.

Đặc tả tham chiếu trực tiếp, không chép toàn văn:

| Khối | Đặc tả v1r | Nguồn |
| --- | --- | --- |
| Model | `Δx=θ·[To−x,Q,m−x,mean(x)−x,c,1]`; `m+=(x_next−m)/24` | §4.1, Eq.2 |
| Initial | `θg=(.018,.115,.31,.05,.3,.08)`; `diag(P0)=(1e−5,1e−3,1e−3,1e−3,1e−2,1e−3)` | Appendix A |
| Geometry | 4-neighbour labels; `n=room cells`, `e=exterior reach≤2`; `s=1−.65·clip((To0−278)/15,0,1)`; envelope `clip(1.1e/n,0,.05)`, gain `clip(1000s/n,.01,.5)`; `n≤50`: global | §4.2, B.12–13 |
| Identification | `λ=.9995`; residual clip ±.5 K; skip nonfinite/`abs(Δy)≥3`; trace(P)>1 → normalize; bounds first four θ: `[0,.05],[.002,.5],[0,.8],[0,.3]` | Eq.3, A, B.11 |
| Disturbance | `d+=clip(Δy−θφ−d,−.5,.5)/7.28`; active occupied/next-start≤2h; excluded from RLS | Eq.10, B.1 |
| Timing | observed transition ↔ command k−2; advance latest sensor with command k−1 and d | B.11 |
| Planner | `H=2`; margins `.283/.260 K`; free/unit-Q rollouts; heat interval Eq.5; capacity clipping, heating priority | §4.3, B.15 |
| Plant | capacities Eq.6–7; airflow/pressure Eq.8; reheat/pump Appendix A.1; cooling Eq.9; hot-water target 350 K | Appendix A.1 |
| Schedule | holiday `.979h`; optimal-start lead 2, κ=.752, cadence 3, cap 192 steps; flush window 44, target offset .777 K, outside margin 3.30 K | A, B.3, B.14–16 |

Các ngưỡng phụ và điều kiện chi tiết phải theo đúng [Appendix A](https://arxiv.org/html/2611.33656v1#A1) và [Appendix B](https://arxiv.org/html/2611.33656v1#A2); không suy diễn từ tên tham số. Không đổi sang lưới action/cost của MPC cũ hoặc tự thêm fallback V5 vào bản tái lập.

## Những điểm phải phân biệt và còn cần xác nhận

- **Độ chính xác hằng số:** dùng giá trị in trong phụ lục, không gọi chúng là tham số gốc đầy đủ chữ số. Một số phần chính làm tròn khác phụ lục (ví dụ margin, κ); ưu tiên bảng tham số Appendix A và ghi lại nếu tìm thấy nguồn chính xác hơn.
- **Nhịp trạng thái:** adapter đã viết và kiểm timeline k−2/k−1. Chọn slab theo đồng hồ sensor, slab dùng planning tiến thêm một bước; Q được dựng lại từ C/Td tại sensor của transition. Replay và closed loop của nhóm đã qua; các lựa chọn này vẫn chưa được đối chiếu từng lệnh với mã tác giả.
- **Giờ vận hành:** đã tích hợp lịch và kiểm các điều kiện biên; `c` trong mô hình là lịch, còn occupied trong planner có điều kiện riêng. Clock lấy từ observation, không từ số bước episode. Lỗi giả định occupancy ban đầu và cách sửa có evidence ở bước 5.
- **Nhà máy:** đã đối chiếu các hằng số nước và capacity với cấu hình development. Policy không đọc config nội bộ hoặc thông tin riêng simulator. Giả định ngoài metadata được đánh dấu; chưa khẳng định hidden configuration luôn có cùng thông số.
- **Đánh giá:** chưa có các tập generated/ROM/boilerfix của tác giả trên máy. Dùng simulator hiện có để kiểm thử triển khai, không gọi kết quả trên tập của nhóm là tái lập các bảng trong paper. Kiểm riêng số bước 8.640/8.641 trước bài dài.

## Đã triển khai ở lần bắt đầu

Chỉ thêm hai file nguồn/test:

- [paper_v1r_model.py](../smart_buildings/baselines/paper_v1r_model.py): prior từ map, mô hình sáu feature, RLS và bias có dấu, safeguards, forecast không làm đổi trạng thái học. Đầu vào nhiệt là kW; không dùng proxy nhiệt sưởi của MPC cũ. Lớp này **chưa có `get_action`**.
- [paper_v1r_model_test.py](../smart_buildings/baselines/paper_v1r_model_test.py): 9 test độc lập về đơn vị/thứ tự feature, diện tích/exposure và số phòng, fallback map, công thức RLS, loại transition sai, bias, trace/projection và forecast/slab không gây thay đổi ngoài ý muốn.

Kiểm tra map có sẵn của **development building 1/2**: nhãn phòng khớp simulator từng ô nội thất, đủ **39/85 phòng**, không có phòng cần fallback kích thước nhỏ. So sánh simulator chỉ dùng trong kiểm tra offline, không import vào module policy. Không khởi tạo rollout, không mở final holdout.

Evidence: [step2 foundation report](../results/paper_v1r/step2_foundation/report.json). Source và notebook của MPC cũ vẫn khớp hash manifest. Đây là bằng chứng công thức/mapping cơ bản, **chưa có loss của policy v1r**.

```powershell
.venv/Scripts/python.exe -m unittest smart_buildings.baselines.paper_v1r_model_test
```

## Lộ trình đặt ra lúc bắt đầu (xem tiến độ mới nhất ở cuối)

1. Đã có adapter observation/action và capacity/mapping + planner H=2; kết quả phần control core ghi dưới.
2. Tiếp theo: tích hợp đầy đủ lịch, optimal start, night flush, evening trim; rà từng hàng đặc tả rồi mới có controller ứng viên.
3. Sau đó: smoke ngắn, đối chứng development với MPC 0,01803, xác nhận dài/validation khi đủ điều kiện; cuối cùng offline/runtime và Kaggle. Không quét tham số khi còn sai khác chưa giải thích với đặc tả.

**Chốt:** bước 2 đã có đặc tả theo nguồn công bố và bắt đầu phần mô hình/prior; các điểm mơ hồ vẫn được đánh dấu. Chưa hoàn tất controller hoặc bước cuối của tái lập.

## Tiếp bước — adapter, mapping và planner

Thêm đúng hai file: [paper_v1r_control.py](../smart_buildings/baselines/paper_v1r_control.py) và [paper_v1r_control_test.py](../smart_buildings/baselines/paper_v1r_control_test.py). Control core nối mô hình với input/action public; **không có `get_action`**, buộc caller truyền riêng `scheduled`, `occupied`, `disturbance_active` cho tới khi lớp lịch hoàn tất. Không dùng grid action, cost `.002` hay fallback V5 của bản MPC cũ.

Đã có: chuyển đúng đơn vị kể cả AHU có wrapper; ghép nhãn với lệnh k−2 và dự đoán hiện tại bằng lệnh k−1; interval từ free/unit-heat rollout H=2; capacity theo kink của reheat; áp suất/damper tối thiểu, van và bơm dùng chung; lựa chọn SAT/economizer và cost Eq.9; nước nóng 350 K. Bias vào free response bằng H×d, không đưa vào nhãn RLS. Cờ lịch trong model khác với cờ có người trong planner.

15 test mới kiểm timeline biết trước, không học trước khi có nhãn, reset episode, slab, nghiệm interval scalar và saturation, trường hợp vắng, inverse nhiệt/flow/pressure/valve, economizer, bơm chung, normalizer và mapping index bị đảo. Thêm nghiệm cost Eq.9 với cooling thiếu 3,2 kW để kiểm penalty và đơn vị năng lượng. Tổng 24 test v1r; **80 test gồm regression cũ qua**. Scope tái dựng vẫn theo đặc tả công bố, chưa chứng minh tương đương mã tác giả.

Giả định plant công khai dùng cho tái dựng: Kv=0,108 m³/h, header resistance bằng 0, rho_water=1.000 kg/m³ và cp_water=4.180 J/kg/K; module không import simulator hoặc đọc config. Kiểm tra offline đối chiếu các hằng số với cấu hình development hiện có. Chưa chứng minh giả định đúng cho mọi hidden building; không thêm tra cứu theo ID.

Smoke 48 bước/case trên building 1/Fairbanks 1 và building 2/Phoenix 6 dùng **cờ tổng hợp cố định True** để kiểm tích hợp. Không tính điểm policy từ phép thử này và không dùng để chọn tham số; còn thiếu lớp lịch thực, optimal start, night flush và evening trim. Evidence ở [control-core report](../results/paper_v1r/step3_control_core/report.json). Chưa mở validation/final holdout hoặc chạy lại đánh giá dài.

**Smoke hoàn tất:** cả 96 bước hợp lệ, layout 39/85 zone và 4/9 AHU. Mỗi zone nhận 46 update hợp lệ sau hai bước khởi tạo; chỉ số lệnh k−2 được kiểm ở mọi bước. Sai khác giữa water capacity yêu cầu và valve/pump tái dựng chỉ ở mức làm tròn (tối đa 7,2e−15 W/K) trong lượt ngắn này. Core call trung bình 11,00/18,19 ms, **không dùng số này so tốc độ với MPC cũ** vì horizon/flags/tải máy khác. Toàn bộ source và notebook đối chứng giữ nguyên hash; không còn tiến trình smoke.

## Bước 4 — lịch và controller ứng viên

Thêm [paper_v1r_policy.py](../smart_buildings/baselines/paper_v1r_policy.py) và [7 test lịch](../smart_buildings/baselines/paper_v1r_policy_test.py). Nối clock public, occupancy, holiday/early departure, optimal start mỗi 3 bước (forecast tối đa 192 bước), night flush và evening trim. Core tách `prepare/finish` để chỉ commit lệnh cuối sau mọi override; giữ API test cũ. Mở lựa chọn `paper_v1r` trong runner hiện có, chỉ cho development và bắt buộc baseline MPC lưu sẵn; không tạo runner khác hoặc sửa MPC đối chứng.

Chi tiết tái dựng: thứ Hai=0; giải mã giờ từ sin/cos phase 0, làm tròn theo bước 5 phút. **Giả định ban đầu occupancy dùng `(count−125)/126` đã bị bác bỏ ở bước 5**; bản hiện tại dùng contract được kiểm tra ở bước đó. Cờ holiday/departure giữ tới ngày mới, nhưng có người thực tế luôn ghi đè; đây là lựa chọn ở điểm bài báo chưa mô tả hết. Night flush dùng ngày lịch trước; không thêm frost floor hoặc các thay đổi v1s–v1y.

Kiểm tra: 84 test baseline và 3 test công cụ phân tích đều qua (31 test riêng v1r). Kiểm tra lịch gồm Sunday→Monday, holiday/reset, arrival override, departure, trim dù occupancy trễ, flush ghi đúng mixed-air/flow và van đóng, preheat và hai bước sát giờ vào làm. Các giả định clock đối chiếu công thức simulator offline; policy không import simulator.

Đối chứng đăng ký trước: 720 bước building 1/Fairbanks 1 và Phoenix 5, dùng prefix từ MPC cũ đã chạy 2016 bước; timestamp/occupancy phải khớp từng bước. Gate: trung bình loss giảm và không case nào xấu hơn quá 1%. Dữ liệu thô lưu trước tổng hợp; hash nguồn phải giữ nguyên suốt rollout. Đây là screening development, không phải ước lượng điểm Kaggle hoặc xác nhận tái lập tương đương mã tác giả. Kết quả ở [step4_screen](../results/paper_v1r/step4_screen).

### Kết quả screening đã hoàn tất

**Đã phát hiện lỗi ở lượt kiểm tra kế tiếp: không dùng bảng dưới để chọn policy.** Bản này giải mã occupancy với hằng số 125 trong khi observation local là số người thô (hằng số thực tế 0); vì thế cả 720 bước đều bị coi là có người. Giữ bảng/dữ liệu để truy vết, không coi gate số học đã qua là bằng chứng controller lịch đúng. Bản sửa và kết quả thay thế ghi ở bước 5 dưới.

| Case (720 bước) | MPC cũ | v1r tái dựng | Thay đổi loss |
|---|---:|---:|---:|
| Building 1 / Fairbanks 1 | 0,030773 | 0,028287 | −8,08% |
| Building 1 / Phoenix 5 | 0,017698 | 0,014237 | −19,56% |
| Trung bình hai case | 0,024236 | 0,021262 | −12,27% |

Các số component/timing lịch sử giữ trong [comparison.json](../results/paper_v1r/step4_screen/comparison.json). Raw observation và timestamp đối chứng khớp nhưng phép giải mã occupancy trong policy sai: kiểm tra dữ liệu đầu vào thôi chưa bảo đảm quyết định lịch đúng. Gate số học lúc đó qua, nhưng kết quả đã bị loại khỏi lựa chọn policy ở bước 5.

**Giới hạn đáng chú ý:** optimal start và night flush chưa kích hoạt trong hai prefix này; evening trim kích hoạt 2 lần/case. Vì vậy test tổng hợp kiểm tra công thức nhánh chưa thay được bằng chứng rollout của chúng. Không suy ra điểm Kaggle 0,009 từ trung bình local. Báo cáo có component và giới hạn ở [comparison.json](../results/paper_v1r/step4_screen/comparison.json); MPC cũ và notebook đã nộp vẫn giữ nguyên hash.

**Bước tiếp theo:** rà nốt các điểm tái dựng chưa rõ theo phương trình, kiểm tra có giới hạn trên development để thực sự kích hoạt optimal start/night flush, rồi mở rộng đối chứng tới prefix 2016 bước đã có baseline. Chỉ sau đó mới quyết định validation và đóng gói; chưa phải bước cuối của tái lập.

## Bước 5 — sửa contract occupancy trước khi xác nhận dài

Nguyên nhân đã đối chiếu mã và trace thật: observation đọc `env.occupancy_normalization_constant`, nhưng runner/starter evaluate gán `_occupancy_normalization_constant` — một thuộc tính khác không được dùng. Public attribute hiện mặc định 0; quan sát lúc vắng là 0. Mặc định 125 của policy mới do ta giả định sai, làm số 0 bị giải mã thành 125 người. Không sửa simulator hay nguồn MPC đối chứng. Policy mới mặc định raw count, runner truyền rõ hằng số public thực tế qua metadata; chế độ 125 chỉ dùng khi metadata xác nhận. Trước đóng gói vẫn phải kiểm tra contract gateway thực tế, không tự suy ra từ dòng gán thuộc tính legacy.

Rà B.16 đồng thời sửa optimal start chỉ đặt cận dưới khi sưởi, cận trên khi lạnh; không ép hai cận bằng nhau thành yêu cầu nhiệt chính xác ngoài mô tả bài báo. Lượt trước chưa kích hoạt preconditioning nên sửa này không ảnh hưởng các số lịch sử đó. Thêm kiểm tra raw/normalized occupancy, nghiệm scalar lead 2 bước và các điều kiện từ chối flush; không thay hằng số điều khiển để tìm điểm đẹp. Dùng runner cũ, lưu riêng ở [step5_occupancy_checked](../results/paper_v1r/step5_occupancy_checked).

**Kết quả thay thế, 720 bước:** Fairbanks loss 0,030773→0,020274 (−34,12%); Phoenix 0,017698→0,013270 (−25,02%); trung bình 0,024236→0,016772 (**−30,80%**). Cả comfort, energy, carbon đều giảm trên từng case. Comfort penalty còn 0,000492/0,000123, không phải 0 như bản đọc sai occupancy. Raw count khớp diagnostic ở toàn bộ bước; Fairbanks có 156 occupied/564 unoccupied, Phoenix 301/419. Optimal start kích hoạt 5/2 bước, evening trim 2/2, flush chưa kích hoạt. Hash nguồn không đổi trong lượt chạy; gate qua. [Báo cáo 720 bước đã sửa](../results/paper_v1r/step5_occupancy_checked/comparison.json).

Kiểm tra sau sửa: 87 test baseline + 3 test công cụ qua, trong đó 34 test v1r (10 test policy/lịch). Đã bắt đầu đối chứng 2016 bước/case tại [step5_long](../results/paper_v1r/step5_long), giữ cùng candidate và baseline MPC lưu sẵn; chưa mở validation hoặc đóng gói.

Vì sao flush vẫn bằng 0 trong 720 bước: kiểm 88 bước vắng trong cửa sổ flush ở mỗi case (352 lượt AHU). Fairbanks không có lượt AHU nào thỏa điều kiện đủ ấm; Phoenix có 349 lượt đủ ấm nhưng ngoài trời luôn nóng hơn return trong cửa sổ này (return−outside lớn nhất −3,58 K), không thỏa chênh tối thiểu 3,3 K. Hai case đều có 0 lượt khớp đồng thời các ngưỡng nhiệt. [Audit từ observation thật](../results/paper_v1r/step5_occupancy_checked/flush_audit.json) chỉ giải thích việc không kích hoạt; nhánh dương vẫn mới có kiểm tra tổng hợp, chưa có closed-loop tự nhiên.

### Đối chứng 7 ngày đã hoàn tất

| Building 1, 2016 bước/case | MPC cũ | Bản sửa | Thay đổi loss |
|---|---:|---:|---:|
| Fairbanks 1 | 0,072184 | 0,039587 | −45,16% |
| Phoenix 5 | 0,018903 | 0,012556 | −33,57% |
| Trung bình | 0,045543 | 0,026071 | **−42,75%** |

Cả ba component đều giảm ở từng case. Comfort penalty Fairbanks 0,006406→0,001061; Phoenix 0,000930→0,000053. Optimal start kích hoạt 77/5 bước; trim 10/10; flush vẫn 0. Mỗi lượt mất khoảng 8,4 phút khi chạy chồng thời gian, không dùng làm benchmark runtime chính thức. 720 bước đầu khớp tuyệt đối observation/action/reward của lượt ngắn; mọi hash nguồn và notebook MPC cũ giữ nguyên. [Báo cáo đầy đủ](../results/paper_v1r/step5_long/comparison.json).

Thêm một test tích hợp flush dùng planner thật và theo lệnh qua hai observation đến update RLS, không mock optimal start. Tổng cuối bước: **88 test baseline + 3 test phân tích qua**, trong đó 35 test v1r. Không thêm module production mới ở bước này; chỉ sửa policy/runner hiện có, mở rộng test và lưu evidence. Hai tiến trình rollout đều đã kết thúc.

**Quyết định:** qua gate development, giữ nguyên tham số. Chưa có validation trên tòa nhà khác, chưa có runtime/offline gateway hoặc điểm Kaggle mới; mức giảm 42,75% không phải dự báo giảm tương ứng trên leaderboard. **Bước tiếp theo:** đối chứng cố định 720 bước trên building 2/Fairbanks 2 và Phoenix 6 bằng baseline MPC có sẵn, sau đó mới mở validation nếu không có case thoái lui. Chưa phải bước cuối của tái lập.

## Bước 6 — chuyển sang building 2, đã hoàn tất

Giữ nguyên cả ba module v1r theo hash của lượt 2016 bước, không tinh chỉnh tham số và không thêm file code. Chạy 720 bước/case trên building 2 (85 zone, 9 AHU), dùng đúng reward/timestamp/occupancy của baseline MPC đã lưu, không lấy nhầm điểm V5 nằm trong trường `baseline` của báo cáo MPC cũ.

| Building 2, 720 bước/case | MPC cũ | v1r giữ nguyên | Thay đổi loss |
|---|---:|---:|---:|
| Fairbanks 2 | 0,041428 | 0,022852 | −44,84% |
| Phoenix 6 | 0,014008 | 0,009410 | −32,82% |
| Trung bình | 0,027718 | 0,016131 | **−41,80%** |

Comfort, energy và carbon đều giảm ở từng case. Comfort penalty Fairbanks 0,012568→0,003629; Phoenix 0,001139→0,000415. Optimal start kích hoạt 26/8 bước, trim 2/2, flush vẫn 0. Mỗi case có 301 quyết định occupied; hằng số occupancy thực tế vẫn 0. Action hợp lệ, timestamp/occupancy khớp từng bước, toàn bộ hash nguồn và notebook đối chứng giữ nguyên. Hai lượt đã kết thúc, mất khoảng 5,7 phút/case khi chạy chồng thời gian; không dùng làm chứng nhận runtime. [Báo cáo bước 6](../results/paper_v1r/step6_building2/comparison.json).

**Quyết định:** gate qua, tiếp tục với cùng candidate. Đây vẫn là development (building 2 đã dùng ở các phiên bản trước); 0,009410 chỉ là một case local chạy ngắn, không phải điểm Kaggle. **Bước tiếp theo:** validation cố định 2016 bước/case trên building 7/Fairbanks 7 và Phoenix 3, dùng MPC lưu sẵn; không tìm tham số trên validation. Sau đó mới xét confirmation/runtime/offline và đóng gói. Chưa đến bước cuối của tái lập.

## Bước 7 — validation building 7, đã hoàn tất

Giữ nguyên ba module policy theo hash bước 5/6; chỉ mở gate validation trong runner hiện có và thêm 4 test chặn sai case/horizon, thiếu baseline, development chưa qua hoặc candidate đã đổi. 92 test baseline + 3 test phân tích qua (39 test thuộc v1r). Không thêm file code mới. Gate đăng ký trước: loss trung bình giảm, không case nào thoái lui quá 1%; không tinh chỉnh trên validation.

| Building 7 (36 zone, 4 AHU), 2016 bước/case | MPC cũ | v1r giữ nguyên | Thay đổi loss |
|---|---:|---:|---:|
| Fairbanks 7 | 0,016780 | 0,005471 | −67,40% |
| Phoenix 3 | 0,007204 | 0,004486 | −37,74% |
| Trung bình | 0,011992 | 0,004978 | **−58,49%** |

Cả comfort, energy và carbon đều giảm từng case. Comfort penalty Fairbanks 0,016853→0,000985; Phoenix 0,001716→0. Night flush đã kích hoạt tự nhiên tại Phoenix: 44 quyết định, tổng 91 lượt AHU, đều khi vắng và trong cửa sổ 1–44 bước trước giờ làm; optimal start Fairbanks 3 bước, trim 10/case. Đây là bằng chứng rollout cho nhánh flush, bổ sung cho test tổng hợp trước đó. Mỗi lượt mất khoảng 7,1 phút khi chạy chồng thời gian, chưa phải benchmark runtime. Timestamp/occupancy đối chứng và toàn bộ hash kiểm tra khớp; MPC cũ/notebook giữ nguyên. Hai tiến trình đã kết thúc. [Báo cáo validation và audit flush](../results/paper_v1r/step7_validation_building7/comparison.json).

**Quyết định:** gate qua, giữ candidate. Building 7 đã được dùng ở V3–V5/MPC nên không gọi đây là final holdout độc lập; 0,004978 là trung bình local hai đoạn 7 ngày, không phải điểm Kaggle. **Bước tiếp theo:** confirmation cố định building 4/Fairbanks 4 và Phoenix 8, mỗi case 2016 bước với MPC lưu sẵn. Nếu qua, kiểm tra runtime/offline và contract occupancy gateway rồi đóng gói. Chưa phải bước cuối của tái lập.

## Bước 8 — confirmation building 4, đã hoàn tất

Giữ nguyên ba module v1r; runner chỉ mở confirmation khi validation building 7 đã qua, quyết định tiếp tục đã được ghi và hash candidate khớp cả sáu case trước. Thêm hai test cho gate này, đổi log tiến độ sang counter v1r thay counter optimizer MPC cũ; không thêm file code. **94 test baseline + 3 test phân tích qua**, trong đó 41 test v1r.

| Building 4 (54 zone, 6 AHU), 2016 bước/case | MPC cũ | v1r giữ nguyên | Thay đổi loss |
|---|---:|---:|---:|
| Fairbanks 4 | 0,005506 | 0,001196 | −78,27% |
| Phoenix 8 | 0,003957 | 0,001370 | −65,37% |
| Trung bình | 0,004731 | 0,001283 | **−72,88%** |

Cả comfort, energy và carbon đều giảm từng case; comfort penalty còn 0,00000562/0,0000000601. Phoenix flush tự nhiên trong 85 quyết định, tổng 227 lượt AHU, đều khi vắng và trong cửa sổ 1–44 bước; trim 10/case. Timestamp/occupancy khớp baseline, mọi hash kiểm tra giữ nguyên; notebook MPC cũ không đổi. Hai tiến trình đã kết thúc, khoảng 12,4 phút/case khi chạy chồng thời gian, chưa phải benchmark runtime. [Báo cáo xác nhận, hash candidate đã chọn và audit](../results/paper_v1r/step8_confirmation_building4/comparison.json).

Trung bình **bốn case validation/confirmation cùng 2016 bước**: MPC 0,008362→v1r 0,003131 (**−62,56%**). Không gộp các lượt development khác độ dài; không suy ra điểm Kaggle từ trung bình này. Building 4 đã dùng ở các phiên bản trước nên không gọi là holdout độc lập mới.

**Chốt phần đối chứng hiệu năng local theo kế hoạch hiện tại:** gate qua, chọn đúng candidate theo ba hash trong báo cáo bước 8. **Bước tiếp theo là khâu kỹ thuật cuối trước khi nộp:** gộp kiểm tra runtime, offline/contract occupancy gateway và đóng gói notebook cho cùng candidate; giữ nguyên gói MPC cũ. Chưa có điểm Kaggle cho bản tái dựng này.

## Bước 9 — đóng gói và kiểm tra local, đã hoàn tất

Mở rộng [build_submission.py](../build_submission.py) và [validate_submission.py](../validate_submission.py), không thêm script mới hoặc thay ba module controller đã chọn. Gói riêng [submission/paper_v1r](../submission/paper_v1r/) gồm notebook, source độc lập, manifest, README, báo cáo offline và runtime; [submission/README.md](../submission/README.md) trỏ đến ứng viên mới, gói MPC cũ giữ nguyên hash. Notebook chỉ chứa ba module v1r, không kèm fallback V2–V5, không cần weights/file dự án. Manifest ghi NumPy 2.0.2, SciPy 1.16.3, online state reset từng episode và nguồn paper.

Offline chặn mạng, thử trực tiếp guard: **2160 action khớp tuyệt đối** với source lẫn cache trên building 1/Fairbanks 1, building 2/Phoenix 6 và building 7/Phoenix 3; thêm **72 bước simulator mới**, reset episode, dtype/range/shape và các nhánh optimal start/flush. Adapter thử được raw occupancy và hằng số 125 khai báo qua metadata; từ chối số người âm khi quy ước không khai báo để tránh lặp lỗi bước 4. **94 test regression qua.** [Offline report](../submission/paper_v1r/local_validation.json).

Runtime đo tuần tự cùng building 2/Phoenix 6, 288 bước/policy: Bang-Bang loop **93,10 s**, v1r **108,56 s**, tỷ lệ **1,166×** (cả setup **1,170×**). Riêng thời gian gọi policy là 0,205/12,642 s, khoảng 61,6×; không nhầm tỷ lệ này với thời gian rollout có simulator. Đây là một benchmark local ngắn, không chứng nhận giới hạn runtime chính thức/toàn kỳ. [Runtime report](../submission/paper_v1r/runtime_validation.json).

**File upload:** [transfer_paper_v1r.ipynb](../submission/paper_v1r/transfer_paper_v1r.ipynb); [hướng dẫn](../submission/paper_v1r/README.md). Local không có `kaggle_evaluation`: lớp thay thế kiểm contract, không phải RPC/gateway thật. Chưa xác minh quy ước occupancy thực tế của gateway Kaggle, chưa có score mới. **Phần chuẩn bị local đã xong; tiếp theo import notebook, gắn competition input, CPU + Internet off, Save Version / Run All trên Kaggle; xem log hoàn tất rồi Submit đúng version.** Nếu báo `occupancy contract mismatch`, giữ log để xác minh gateway, không tự đổi hệ số hoặc bỏ guard.

## Mở rộng sau v1r — kiểm tra tương tác nhiệt, đã hoàn tất chẩn đoán

Mục tiêu: xem có đáng hiệu chỉnh phép gần đúng khoảng nhiệt theo từng zone (paper B.2) trước khi viết một nhánh riêng. Thêm duy nhất script phân tích [audit_paper_coupling.py](../experiments/audit_paper_coupling.py); **không đổi ba module v1r hoặc notebook đã đóng gói**. Phát lại 5.472 observation development: building 1 hai case × 2.016 bước, building 2 hai case × 720 bước. Toàn bộ action khớp tuyệt đối cache; dùng hệ số online tại từng bước, không fit lại offline, không dùng validation/confirmation. Chỉ khởi tạo environment để lấy metadata; **0 lần gọi simulator step**.

Với nhiệt lệnh cuối `Q` giữ cố định trong hai bước, so dự báo đầy đủ với `free + (unit−free)*Q`. Công thức chênh lệch là `eᵢ=θ₄ᵢ[mean(θ₂Q)−Qᵢ mean(θ₂)]`. Công thức khớp rollout trực tiếp trong toàn bộ mẫu và 102 kiểm tra số riêng (Q=0, đồng đều, hỗn hợp); sai số số học dưới 2×10⁻¹² K. Bias được cộng giống planner, không dùng kết quả tương lai để học.

| Development, chỉ các quyết định occupied | Phân vị 99% của sai lệch tuyệt đối | Lớn nhất | Dự báo mới vượt comfort >0,01 K* |
|---|---:|---:|---:|
| Building 1 / Fairbanks 1 | 0,325 K | 0,463 K | 437 |
| Building 1 / Phoenix 5 | 0,039 K | 0,081 K | 0 |
| Building 2 / Fairbanks 2 | 0,148 K | 0,243 K | 10 |
| Building 2 / Phoenix 6 | 0,031 K | 0,065 K | 0 |

*Đếm zone–bước mà dự báo gần đúng nằm trong dải comfort gốc, còn dự báo đầy đủ vượt dải hơn 0,01 K; đây **không phải số lần mất comfort thực tế**. Sai lệch giữa hai cách tính trong cùng mô hình không chứng minh mô hình đầy đủ dự báo sensor tốt hơn, cũng không chứng minh giảm loss. Phân vị này dùng hệ số online của nhóm, khác cách đo bằng hệ số fit offline trong paper nên không so trực tiếp hai thống kê. [Kết quả, hash và phạm vi](../results/paper_v1r/coupling_audit/diagnostic.json).

**Quyết định trước thử nghiệm:** có tín hiệu đáng thử, chủ yếu ở khí hậu lạnh. Làm nhánh hiệu chỉnh một lượt từ nghiệm nhiệt ban đầu rồi map lại thiết bị, giữ v1r gốc làm đối chứng; sàng lọc ngắn trên development trước khi mở validation. Đăng ký trước khi chạy: mean loss không tăng quá 2%, không case tăng quá 5%; kiểm riêng comfort/energy/carbon và thời gian. Đây là tiêu chí giữ hiệu năng gần v1r do nhóm chọn, không phải luật Kaggle hay chứng minh tương đương thống kê. Kết quả triển khai nằm ở mục tiếp theo.

## Nhánh coupled — sàng lọc development đã hoàn tất

Thêm [paper_v1r_coupled.py](../smart_buildings/baselines/paper_v1r_coupled.py) và [5 test](../smart_buildings/baselines/paper_v1r_coupled_test.py); mở rộng [runner hiện có](../experiments/screen_adaptive_mpc.py) với `--variant paper_v1r_coupled`. Chỉ chạy development, bắt buộc baseline v1r đúng case/horizon, khóa hash v1r gốc theo manifest; chặn validation khi chưa review. **46 test v1r + nhánh mới qua**, không sửa ba module gốc hoặc notebook đã đóng gói.

Cơ chế: khi occupied, map khoảng nhiệt v1r thành lệnh sơ bộ `Q₀`, tính `e(Q₀)` theo B.2, rồi tính lại hai cận từ `free + 2d + e(Q₀)` trước khi clip công suất và map thiết bị lần cuối. Chỉ hiệu chỉnh **một lượt**, không giải tối ưu tương tác đầy đủ. Giữ mô hình/RLS, margin, lịch, optimal start, flush và trim của v1r; bộ học chỉ ghi nhận lệnh cuối, không ghi lệnh sơ bộ. Đây là mở rộng triển khai của nhóm dựa trên hạn chế công bố, không phải RL hoặc tuyên bố phương pháp mới trong nghiên cứu.

Chạy **4 case × 720 bước = 2.880 bước mới**, dùng prefix baseline đã lưu, không chạy lại baseline hoặc dùng validation để chọn tham số. Timestamp/occupancy khớp từng bước; action hợp lệ và hash nguồn không đổi trong mỗi lượt.

| Development, loss càng thấp càng tốt | v1r gốc | Coupled | Thay đổi loss |
|---|---:|---:|---:|
| Building 1 / Fairbanks 1 | 0,020274 | 0,020377 | +0,509% |
| Building 1 / Phoenix 5 | 0,013270 | 0,013277 | +0,052% |
| Building 2 / Fairbanks 2 | 0,022852 | 0,022912 | +0,263% |
| Building 2 / Phoenix 6 | 0,009410 | 0,009408 | −0,022% |
| Trung bình bốn case cùng độ dài | **0,016451** | **0,016494** | **+0,256%** |

Comfort penalty trung bình **giảm 3,96%**, giảm ở cả bốn case (Fairbanks 1 giảm 20,21%); energy component tăng 0,347%, carbon component tăng 0,527%. Tổng loss vì thế chưa tốt hơn. Chi phí gọi policy trung bình 44,25–50,70 ms/case khi chạy hai job đồng thời; không dùng làm tỷ lệ runtime chính thức hoặc so trực tiếp với trung bình baseline khác horizon. [Báo cáo tổng hợp, component và hash candidate](../results/paper_v1r/coupled_development/comparison.json); mỗi thư mục case có protocol, summary, telemetry và raw trace.

**Quyết định:** qua tiêu chí gần bằng (trung bình ≤+2%, từng case ≤+5%); giữ làm ứng viên để kiểm tra tiếp, **chưa thay bản nộp v1r và chưa chứng minh tăng điểm**. Không tinh chỉnh thêm trên bốn case này. **Bước tiếp theo:** khóa bốn hash controller trong báo cáo, validation cố định building 7/Fairbanks 7 và Phoenix 3, 2.016 bước/case, so với cache v1r. Giữ cùng ngưỡng loss và kiểm riêng comfort/energy/carbon; nếu qua mới xét confirmation, runtime/offline và đóng gói. Đây chưa phải bước cuối của nhánh; chưa có điểm Kaggle cho coupled.

## Nhánh conditional — chỉ sửa khi dự báo vượt dải comfort

Theo yêu cầu phải tìm cải thiện tổng điểm, **chưa chạy validation của coupled**; thử giả thuyết tiết kiệm hơn. Thêm [paper_v1r_conditional.py](../smart_buildings/baselines/paper_v1r_conditional.py), bổ sung 4 test vào [file test sẵn có](../smart_buildings/baselines/paper_v1r_coupled_test.py), mở rộng [runner](../experiments/screen_adaptive_mpc.py) với `--variant paper_v1r_conditional`. **50 test qua**; v1r gốc, coupled cũ và notebook gốc không đổi.

Khi occupied, tính lệnh sơ bộ v1r và dự báo H=2 đầy đủ tương tác, cộng bias đúng như planner. Nếu vẫn trong comfort window gốc thì giữ nguyên cận v1r. Nếu vượt, chỉ nâng cận dưới/hạ cận trên của zone rủi ro để bù phần thiếu đến biên comfort; không yêu cầu khôi phục thêm margin .283/.260 K. Clip công suất và map lại thiết bị, học từ lệnh cuối. Vẫn chỉ một lượt hiệu chỉnh: dự báo có thể sai, tương tác sau khi đổi Q và giới hạn thiết bị vẫn có thể khiến không đạt biên. Không có bảo đảm giảm năng lượng hoặc loss.

Tiêu chí trước lượt ngắn: **mean loss phải thấp hơn v1r**, không case tăng quá 1%, kiểm riêng comfort/energy/carbon. Hai case building 1 × 720 bước không đạt tiêu chí giảm: Fairbanks tăng **0,000128%**, Phoenix action trùng hoàn toàn v1r (chênh loss chỉ sai số số học). Mean hai case tăng **0,0000776%**, thực tế gần như bằng nhau. Chỉ đổi cận 1/0 lần; các lệnh sau đó có thể khác do trạng thái và RLS đã thay đổi, không đồng nghĩa chỉ một action khác.

Do log chẩn đoán 7 ngày cho thấy rủi ro xuất hiện nhiều về sau, mở rộng **duy nhất Fairbanks 1 tới 2.016 bước**, không đổi policy/tham số hoặc chạy building 2. Đây là kiểm tra development bổ sung có chủ đích, không phải validation độc lập. Chỉ sửa runner cho phép horizon này; năm hash controller giống hệt lượt ngắn. Tổng **3.456 bước simulator mới**. Prefix 720 observation/action của lượt dài khớp tuyệt đối lượt ngắn.

| Cùng building 1/Fairbanks 1, 2.016 bước | v1r | Conditional | Thay đổi |
|---|---:|---:|---:|
| Mean loss | 0,039586527 | 0,039583719 | **−0,00709%** |
| Comfort penalty | 0,001060575 | 0,001035426 | −2,371% |
| Energy component | 0,054873576 | 0,054906043 | +0,0592% |
| Carbon component | 0,139877332 | 0,139906276 | +0,0207% |

Lượt dài đổi cận 259 lần, mất khoảng 346 s; thời gian policy trung bình 18,97 ms trong lượt này, không chứng nhận runtime chính thức. Không có lượt coupled vô điều kiện 2.016 bước để so trực tiếp, không ghép số ngắn/dài thành một mean. [Báo cáo tổng hợp, đối chứng ngắn với coupled, hash và giới hạn](../results/paper_v1r/conditional_development/comparison.json).

**Kết luận:** có mức giảm loss rất nhỏ trên một case dài, chưa phải cải thiện tổng quát; hai case ngắn không cho mức giảm. Chưa thay bản nộp, chưa có điểm Kaggle và không tuyên bố mới trong nghiên cứu. Không tiếp tục quét tham số coupling. Nếu kiểm chứng tiếp, khóa năm hash trong báo cáo, chỉ chạy Fairbanks 7/building 7 ở 2.016 bước với baseline v1r sẵn có, không tinh chỉnh trên validation; nếu không giữ được lợi ích thì dừng nhánh, nếu có mới kiểm tra Phoenix 3. Chưa phải bước cuối của đóng gói/đánh giá.

## Conditional — validation lạnh và quyết định dừng nhánh

Mở gate trong [runner](../experiments/screen_adaptive_mpc.py), thêm 2 kiểm tra gate vào [test hiện có](../smart_buildings/baselines/paper_v1r_coupled_test.py): khóa năm hash controller sau development, bắt buộc đúng cache/case/horizon, chặn case nóng nếu case lạnh chưa qua. **52 test qua**, không sửa controller hoặc tham số. Tiêu chí trước khi chạy: cold loss phải giảm (tolerance số học tuyệt đối 10⁻¹²), comfort không xấu hơn; nếu không đạt thì dừng, không chạy Phoenix 3.

**Building 7 / Fairbanks 7, 2.016 bước đã hoàn tất** (~251 s): cả v1r và conditional có loss **0,005470656918**; comfort **0,000984557393**, energy **0,006450701736**, carbon **0,017948910783**. Chênh lệch chỉ ở sai số đọc/ghi số thực: **toàn bộ 2.016 observation và action khớp tuyệt đối** với v1r. Không có quyết định occupied nào dự báo vượt dải comfort gốc, không lần đổi cận; sai lệch tương tác lớn nhất 0,1526 K. Vì không có cải thiện, gate **không qua**; đã bỏ lượt nóng theo tiêu chí dừng. [Báo cáo validation và quyết định](../results/paper_v1r/conditional_validation_building7/comparison.json).

Building 7 đã dùng ở các nhánh trước nên không phải holdout độc lập mới; không dùng kết quả này để sửa/tune conditional. Mức giảm 0,00709% ở development chưa có bằng chứng chuyển sang tòa nhà khác. **Kết thúc nhánh coupling/conditional ở đây, giữ v1r làm bản nộp gốc; không đóng gói ứng viên này, không có score Kaggle mới.** Giữ mã và báo cáo làm evidence, chưa xóa.

**Bước tiếp theo đề xuất:** đối chiếu mô hình chi phí của lớp chọn lệnh thiết bị (SAT/lưu lượng/reheat) với energy/carbon đo được trên development, rồi mới chọn sửa đổi có cơ sở. Ưu tiên cơ hội giảm chi phí; không tiếp tục thêm nhiệt hoặc quét ngưỡng coupling khi chưa có bằng chứng hiệu quả.

## Audit chi phí thiết bị — đã hoàn tất, chưa viết policy mới

Thêm script đọc log [audit_paper_plant.py](../experiments/audit_paper_plant.py), phát lại **5.472 bước development** (building 1 × 2.016/case, building 2 × 720/case); mọi action khớp v1r gốc. **0 bước simulator mới**, không dùng validation hoặc sửa controller/notebook. [Kết quả và hash](../results/paper_v1r/plant_audit/diagnostic.json).

So công suất quạt/làm lạnh/reheat dự báo từ lệnh cuối với điện/gas suy ngược từ reward CSV. Chỉ dùng tariff/scorer internals để chẩn đoán offline, không làm đầu vào policy. Kiểm tra round-trip carbon; dùng đúng khoảng reward `[timestamp, timestamp+5 phút]` theo simulator, không lấy timestamp CSV làm cuối khoảng. Báo cáo cả lag 0/1/2, không chọn lag tốt nhất để khẳng định độ chính xác.

| Case development | Energy + carbon / tổng loss | Gas khi tắt liên tục / tổng loss* |
|---|---:|---:|
| Building 1 / Fairbanks 1 | 98,39% | 0,274% |
| Building 1 / Phoenix 5 | 99,75% | 0,321% |
| Building 2 / Fairbanks 2 | 90,47% | 0,168% |
| Building 2 / Phoenix 6 | 97,35% | 0,180% |

*Tất cả AHU và pump tắt ít nhất 12 lệnh liên tiếp (1 giờ). Đây là chi phí đo được trong các khoảng đó, **không phải lượng chắc chắn tiết kiệm được** bằng hạ nước nóng; tái làm nóng có thể bù lại. Bốn case khác horizon nên không gộp thành một điểm trung bình.

Kết quả chính: (1) Ở case nóng, MAE công suất điện quạt + lạnh chia cho công suất điện đo trung bình khoảng **0,74% / 1,48%** tại lag 0. Ở case lạnh, mô hình chưa cộng pump nên không gọi chênh điện là bug; reheat dự báo 136,79/162,19 kW so gas đo 137,71/163,57 kW, có phần tank/standby bị bỏ qua. (2) Trọng số biên điện/gas chính xác khoảng 1,81–2,35 thay vì 2, nhưng **0/8.033 quyết định AHU kiểm tra đổi lựa chọn SAT** trên cùng lưới và cận nhiệt. (3) Metadata được kiểm tra không có tariff/reward, observation không có công suất điện/gas; không thể giả định triển khai học công suất online từ các trường này. Water sensor/setpoint có sẵn.

**Quyết định:** chưa có bằng chứng đủ mạnh để chạy một policy chỉ thay trọng số điện/gas hoặc chỉ hạ nước nóng khi nghỉ. Không triển khai các biến thể đó và không suy ra mức tăng điểm từ audit. Chi phí phần cứng dự báo khá sát ở các case này, còn energy/carbon chiếm phần lớn loss; cần xét giảm **nhu cầu nhiệt do planner yêu cầu**, không chỉ đổi cách xếp hạng các lệnh đang có.

**Bước tiếp theo đề xuất:** kiểm tra margin comfort cố định .283/.260 K có thể điều chỉnh theo sai số dự báo thực tế hay không, với giới hạn bảo vệ comfort và đối chứng v1r. Trước khi viết policy, đo lỗi dự báo đã căn đúng trễ từ log development để chọn quy tắc có cơ sở; không dùng validation vừa rồi để chọn tham số. Đây là hướng xem xét tiếp, chưa có bằng chứng cải thiện hoặc tuyên bố mới trong nghiên cứu.

## Audit lỗi dự báo — cơ sở chọn hướng margin

Thêm [audit_paper_forecast.py](../experiments/audit_paper_forecast.py), bổ sung 3 test timeline/chiều lỗi/nhãn thiếu vào [test công cụ hiện có](../experiments/check_thermal_model_test.py); tổng **6 test công cụ qua**. Phát lại **5.472 bước development**, action khớp tuyệt đối; **0 bước simulator mới**, không sửa v1r/notebook hoặc dùng validation. [Báo cáo](../results/paper_v1r/forecast_audit/diagnostic.json) và NPZ lỗi từng zone được lưu để không cần replay lại khi phân tích.

Timeline theo lag adapter: dự báo trạng thái hiện tại tại quyết định k được đối chiếu sensor k+1; planner H=2 đối chiếu sensor k+3. Dự báo được chụp trước khi nhãn tương lai xuất hiện, chấm lỗi trước update với observation mới; bỏ 1/3 nhãn cuối chưa quan sát. Lỗi `e=prediction−sensor`: e dương là rủi ro sưởi thiếu, e âm là rủi ro làm lạnh thiếu. Bảng dưới dùng sau 288 bước, source policy occupied và target có người, tách theo dấu Q tại lúc dự báo.

| Case development | Q99 rủi ro sưởi, trạng thái hiện tại | Q99 rủi ro lạnh, trạng thái hiện tại | Q99 rủi ro lạnh, H=2 diagonal |
|---|---:|---:|---:|
| Building 1 / Fairbanks 1 | 0,227 K | 0,048 K | 0,175 K |
| Building 1 / Phoenix 5 | Không có mẫu sưởi | 0,082 K | 0,279 K |
| Building 2 / Fairbanks 2 | 0,643 K | 0,082 K | 0,250 K |
| Building 2 / Phoenix 6 | Không có mẫu sưởi | 0,089 K | 0,377 K |

**Không suy ra có thể giảm margin đồng loạt từ lỗi trạng thái hiện tại.** H=2 giả sử Q, ngoài trời và lịch giữ nguyên, trong khi policy thực tế có thể đổi lệnh ở bước sau; lỗi này chứa cả sai lệch giả định điều khiển, không phải nhiễu mô hình thuần. Q99 ở trajectory v1r là mô tả retrospective, không phải bảo đảm coverage hay tiết kiệm khi đổi policy.

Phân tích riêng từng zone có ≥60 mẫu cooling sau ngày đầu: Phoenix 5 có **24/39 zone**, Phoenix 6 có **36/85 zone** có Q99 rủi ro H=2 dưới 0,260 K. Đây là tín hiệu trước khi thêm buffer, không phải margin đã được duyệt. [Thống kê từng zone và hash đầu vào](../results/paper_v1r/forecast_audit/zone_tail_summary.json).

**Quyết định:** giữ nguyên margin sưởi .283 K; không giảm đồng loạt margin lạnh .260 K. **Bước tiếp theo:** thử một ứng viên margin lạnh theo từng zone, học từ lỗi dự báo cũ chỉ khi nhãn tương ứng đã đến; giữ mặc định khi ít mẫu/rủi ro cao, giảm có giới hạn và phục hồi khi sai số/comfort xấu. Không nhúng ID zone hoặc quantile fit sẵn từ log, không dùng reward/scorer nội bộ làm input. Chỉ chạy đối chứng ngắn development cho ứng viên này trước khi mở validation; chưa có policy mới hoặc kết quả tăng điểm ở bước audit.

## Thử nghiệm margin lạnh online — cấu hình khóa trước khi chạy

Thêm [policy thử nghiệm](../smart_buildings/baselines/paper_v1r_adaptive_margin.py) và [test](../smart_buildings/baselines/paper_v1r_adaptive_margin_test.py), mở variant trong [runner hiện có](../experiments/screen_adaptive_mpc.py). Không sửa ba module v1r hoặc notebook đã đóng gói. Đây là cải biên của nhóm, chưa có bằng chứng tăng điểm.

Mỗi zone lưu tối đa 144 lỗi H2 của **lệnh cuối cùng**; dự báo tại k chỉ nhận nhãn sensor k+3. Chỉ học khi nguồn occupied, Q < -0,01 kW và lúc nhãn đến quan sát có người. Sau tối thiểu 60 mẫu: margin = clip(Q99(max(sensor-prediction, 0)) + 0,03 K, 0,16 K, 0,260 K). Giảm tối đa 0,002 K/bước; tăng ngay. Khi sensor vượt comfort high hoặc lỗi thiếu lạnh >0,260 K, quay về mặc định trong 24 bước; thiếu mẫu cũng giữ mặc định. Giữ nguyên biên sưởi 0,283 K, lịch và plant mapping. Quantile này là hiệu chỉnh thực nghiệm, không bảo đảm xác suất an toàn.

Ngân sách: bốn case development cũ, mỗi case 720 bước, baseline lấy cache; tối đa hai cấu hình ứng viên trong nhánh này, không quét tham số. Tiêu chí ưu tiên tài nguyên của nhóm: **mean loss giảm ít nhất 1%, không case nào tăng quá 1%**. Chưa đạt thì không mở validation/đóng gói. Chạy một cấu hình này trước, không bắt buộc dùng hết ngân sách. Các tòa nhà 4/7 chưa dùng để chọn tham số của thử nghiệm này. Kết quả sẽ ghi ngay dưới đây sau khi chạy xong.

### Kết quả margin online và quyết định dừng (30/11/2026)

**57 test qua**, không có lỗi editor trong ba file mới/sửa. Bốn lượt **720 bước/case** đã hoàn tất, dùng cùng hash controller và cấu hình nêu trên; baseline lấy cache đúng horizon/timestamp/occupancy. Hai lượt Phoenix trước bị gián đoạn, không có summary, đã giữ riêng trong các thư mục `interrupted_*`; chúng không được tính vào bảng. Có 2.880 bước so sánh hoàn chỉnh, ngoài phần chạy dở đó.

| Case | Loss v1r | Loss margin online | Thay đổi loss |
|---|---:|---:|---:|
| Building 1 / Fairbanks 1 | 0,02027406 | 0,02027351 | −0,0027% |
| Building 1 / Phoenix 5 | 0,01327001 | 0,01323058 | −0,2972% |
| Building 2 / Fairbanks 2 | 0,02285153 | 0,02284863 | −0,0127% |
| Building 2 / Phoenix 6 | 0,00941031 | 0,00938858 | −0,2309% |
| Trung bình bốn case | 0,01645148 | 0,01643532 | **−0,0982%** |

Trung bình comfort gần như không đổi (−0,0011%), energy −0,1716%, carbon −0,0418%. Có thay đổi margin thực sự: 419 / 4.321 / 6.485 / 11.330 zone-step theo thứ tự bảng; đây là số zone × thời điểm có margin thấp hơn mặc định, không phải số zone khác nhau hay bằng chứng mỗi lần đều đổi action. Thời gian policy đo được khoảng 39,6–72,2 ms/lần trong các lượt này; không so runtime với cache khác thời điểm và không chứng nhận giới hạn Kaggle.

**Quyết định: dừng nhánh này vì mức giảm nhỏ hơn ngưỡng 1% đã chốt.** Không dùng hết ngân sách hai cấu hình một cách máy móc, không chỉnh ngưỡng tiếp, không mở validation hoặc đóng gói notebook mới. Giữ mã thử và [báo cáo đầy đủ/hash](../results/paper_v1r/adaptive_margin_development/comparison.json) làm bằng chứng cho nhóm. Ba module và bản nộp v1r giữ nguyên; kết quả này chỉ là development, không suy ra điểm Kaggle hoặc mục tiêu 0,009.

**Việc tiếp theo:** lấy điểm Kaggle của [notebook v1r đã đóng gói](../submission/paper_v1r/transfer_paper_v1r.ipynb) nếu chưa nộp. Điểm MPC cũ 0,01803 chưa phải điểm v1r này. Cần mốc v1r thực tế để quyết định có tiếp tục thay đổi phương pháp; không kéo dài nhánh margin bằng các chỉnh sửa nhỏ.

## Mốc Kaggle v1r và thử nghiệm SAT tinh hơn (30/11/2026)

Người dùng báo điểm Kaggle **v1r = 0,00992**, so với MPC cũ 0,01803 (loss thấp hơn khoảng 45%). Đây là score người dùng cung cấp, chưa đọc trực tiếp submission ID/phiên bản trên Kaggle. Thay thế việc chờ điểm ở mục trước: giữ v1r làm bản chuẩn, chưa đổi notebook.

Thêm [policy SAT tinh hơn](../smart_buildings/baselines/paper_v1r_sat_refined.py), [test](../smart_buildings/baselines/paper_v1r_sat_refined_test.py), mở variant trong [runner](../experiments/screen_adaptive_mpc.py). Giữ nguyên mô hình, margin, lịch, economizer formula và hàm chi phí của v1r. Sau khi xét năm SAT gốc, thử thêm 12 SAT tạo lưới 0,5 K trong [285,293] K cho AHU cần lạnh; giữ lựa chọn cũ khi hòa. Chỉ nhận SAT mới nếu chi phí surrogate giảm >1e-6 và vi phạm cận dưới/trên của mỗi zone không tăng quá 1e-8 kW; tính lại pump/valve chung sau khi chọn tất cả AHU. Cận không khả thi sẵn có không được xem là bảo đảm comfort. Đây là cải biên của nhóm, chưa tuyên bố tính mới học thuật hay lợi ích thực tế. Tổng 62 test qua, gồm 100 bài toán nhóm AHU ngẫu nhiên kiểm tra cost/cận/ánh xạ và kiểm tra giữ lịch, commit lệnh cuối.

**Cấu hình khóa trước khi chạy:** một ứng viên, không quét tham số. Hai case nóng development Phoenix 5/building 1 và Phoenix 6/building 2, mỗi case 720 bước, baseline v1r dùng cache. Chỉ mở hai case lạnh development nếu mean loss hai case nóng giảm >=1% và không case nào xấu hơn >1%; sau bốn case cần mean giảm >=1%, không case nào xấu hơn >1% trước khi xem xét validation. Chưa mở validation/đóng gói. Chi phí surrogate không phải reward thực tế; runtime phải đo vì số SAT tăng từ 5 lên 17 mỗi AHU cần lạnh. Ba module gốc v1r giữ nguyên.

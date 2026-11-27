# Kết quả V1/V2 trên building 1 và 2

Sinh tự động lúc 2026-11-26T09:33:03.527309+00:00.

Có 20/20 rollout, 10/10 cặp scenario; mỗi rollout đủ 8640 bước.
Đây là tập con gồm hai tòa nhà, không phải điểm đầy đủ 30 scenario hoặc validation chưa từng xem.

## Mốc Kaggle

Người dùng báo V2 đạt **0,05635**, hạng **415** ngày 26/11/2026. Chưa đối chiếu trực tiếp trang submission/version; thứ hạng là mốc tại lúc người dùng báo.

## Mean loss trên cùng tập con — thấp hơn tốt hơn

| Policy | Scenario | Mean loss | Comfort/bước | Energy/bước | Carbon/bước |
| --- | ---: | ---: | ---: | ---: | ---: |
| transfer_v1 | 10 | 0.114415 | 0.049920 | 0.033616 | 0.030879 |
| transfer | 10 | 0.063730 | 0.022431 | 0.020243 | 0.021057 |

V2 giảm mean loss 44.30% so với V1 trên 10 cặp này.

Baseline đi kèm repo trên đúng các scenario đã có đủ cặp (8640 bước):

- bang_bang: 0.227310.
- fixed_setpoint: 0.076257.
- pid: 0.072446.
- pid_water: 0.066336.

## Từng scenario

Delta = mean loss V2 − V1; âm nghĩa là V2 tốt hơn.

| Scenario | V1 | V2 | Delta |
| --- | ---: | ---: | ---: |
| building_train_1/fairbanks_1 | 0.276018 | 0.275776 | -0.000242 |
| building_train_2/fairbanks_2 | 0.110160 | 0.100031 | -0.010130 |
| building_train_1/atlanta_2 | 0.040793 | 0.024140 | -0.016654 |
| building_train_2/atlanta_3 | 0.054409 | 0.016240 | -0.038169 |
| building_train_1/denver_7 | 0.064081 | 0.024390 | -0.039691 |
| building_train_2/denver_8 | 0.107733 | 0.056911 | -0.050822 |
| building_train_1/singapore_8 | 0.078297 | 0.023715 | -0.054583 |
| building_train_2/singapore_1 | 0.102757 | 0.017794 | -0.084963 |
| building_train_2/phoenix_6 | 0.138317 | 0.034679 | -0.103638 |
| building_train_1/phoenix_5 | 0.171586 | 0.063625 | -0.107961 |

## Các zone có comfort loss V2 lớn nhất

Comfort loss là tổng đóng góp trong episode; chưa phân bổ energy/carbon theo zone.

| Scenario | Zone | Comfort loss | Person-minutes ngoài dải (%) |
| --- | --- | ---: | ---: |
| building_train_1/fairbanks_1 | room_25 | 27.977 | 90.01 |
| building_train_1/fairbanks_1 | room_39 | 26.854 | 97.11 |
| building_train_1/fairbanks_1 | room_1 | 26.093 | 89.93 |
| building_train_1/fairbanks_1 | room_28 | 25.135 | 87.38 |
| building_train_1/fairbanks_1 | room_27 | 21.576 | 85.15 |
| building_train_1/fairbanks_1 | room_20 | 21.563 | 82.77 |
| building_train_1/fairbanks_1 | room_24 | 20.821 | 88.86 |
| building_train_1/fairbanks_1 | room_14 | 20.554 | 90.55 |
| building_train_1/fairbanks_1 | room_11 | 19.935 | 86.28 |
| building_train_1/fairbanks_1 | room_12 | 19.809 | 91.10 |

## Bước tiếp theo sau khi đọc kết quả

1. Xác định scenario V2 kém nhất và thành phần loss lớn nhất; xem zone và thời điểm có người.
2. Chốt một tập sàng lọc nhỏ và tập validation giữ riêng trước khi tinh chỉnh thêm.
3. Chọn một cải tiến có căn cứ để thử riêng. Áp suất bơm theo nhu cầu van là một ứng viên; chưa khẳng định là nguyên nhân chính hoặc tự động đổi policy trong báo cáo này.
4. Tái sử dụng kết quả V2 làm đối chứng; chỉ quét đủ tập train cho các phiên bản đáng giữ.

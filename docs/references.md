# Tài liệu tham khảo và đối chiếu nguồn

Tài liệu phương pháp dùng tên theo cơ chế để dễ đọc. Việc đổi tên không thay đổi nguồn gốc ý tưởng, không làm thuật toán thành đóng góp mới hoàn toàn và không sửa lại số liệu đã đo.

## Nguồn học thuật

1. Elias T.-H. Shieh và Chun Fu, **Online Identification Can Replace a Floor-Plan Prior on Unseen Buildings**, [arXiv:2611.33656v1](https://arxiv.org/html/2611.33656v1). Tham khảo cấu trúc mô hình grey-box, prior hình học, RLS, bù nhiễu/trễ, interval planning, plant mapping và các refinement theo lịch. Dự án triển khai/tái dựng theo mô tả; không tuyên bố tái lập toàn bộ đánh giá hay tương đương mã tác giả chưa có.
2. Gang Wang và Li Song, **Air handling unit supply air temperature optimal control during economizer cycles**, [Energy and Buildings, 2012](https://www.sciencedirect.com/science/article/pii/S0378778812001016). Tham khảo trade-off điện quạt, làm lạnh và reheat trong tối ưu economizer; không dùng kết quả tiết kiệm của nghiên cứu đó làm kết quả nhóm.

## Tên mô tả hiện tại và nhãn lịch sử

| Tên dùng trong code/docs | Nhãn trước đổi tên | Cơ chế |
| --- | --- | --- |
| thermal_interval | v1r | Grey-box/RLS, bù trễ, khoảng nhiệt H=2 |
| thermal_interval_tuned | v1r_tuned | Cùng nền với tham số margin/prior/disturbance đã chỉnh |
| fine_sat_preheat | v1r_plus | SAT mịn và định lượng công suất preconditioning |
| schedule_refined | v1y_v7 | Preset các refinement mép lịch và giới hạn plant |

Những nhãn này là quan hệ nguồn/lịch sử, không là các alias runtime. Chạy code hiện tại bằng tên mô tả mới.

## Bằng chứng không đổi

Notebook gốc dưới [submission/submitted](../submission/submitted/), các log, manifest/hash và code snapshot trong results giữ nguyên làm bằng chứng. Vì thế tên file/đường dẫn lịch sử vẫn có thể chứa paper/v1r/v1y. Không đổi tên chuỗi bên trong hash-protected evidence để che nguồn hoặc làm mất khả năng tái kiểm chứng.

Code runtime được đổi tên class/hàm/preset và viết docstring trực tiếp về cơ chế; các nhận xét nguồn chi tiết được gom tại đây. Các yêu cầu license/copyright/NOTICE vẫn giữ. [Bảng notebook và kết quả](submitted-notebooks.md), [mô tả phương pháp](methods.md).

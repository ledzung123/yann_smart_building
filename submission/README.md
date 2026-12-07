# Notebook nguyên bản và code Python trực tiếp

Nguồn code để chạy/sửa: [transfer_policy.py](../smart_buildings/baselines/transfer_policy.py).
[17 phương pháp và cách chọn](../docs/methods.md), [bảng15 notebook/output](../docs/submitted-notebooks.md).

Thư mục [submitted/](submitted/) giữ15 file gốc có output và [manifest/hash](submitted/manifest.json), không sửa bản bằng chứng.
Mặc định TransferPolicy chạy joint_economizer, đúng thuật toán bản cuối smart-buildings-flow-mix.ipynb.
Các phương pháp khác chọn bằng tên trong METHODS hoặc --policies của smart_buildings.evaluate.

Kiểm hash/nạp notebook để đối chiếu: `python experiments/notebook_tools.py`.
Kiểm tương đương sau hợp nhất: `python experiments/verify_consolidated.py`.
Chạy trực tiếp module hợp nhất bằng runner: `python experiments/evaluate_submitted.py --policy smart_buildings/baselines/transfer_policy.py --config smart_buildings/training_scenarios/building_train_1/atlanta_2/config.gin --steps 288 --output results/manual_runs/final_consolidated`.

Notebook snapshot không tự đồng bộ khi sửa Python. Muốn nộp bản chỉnh mới, tạo notebook mới và kiểm chứng riêng; không sửa file snapshot có hash.

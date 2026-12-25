# Locked Dataset Splits (`splits/`)

Thư mục này chứa file chỉ số chia tập nhẹ (`splits.json` hoặc `indices.npz`) **được phép commit lên GitHub** theo Mục 3 của `DATA_RULES.md`:
- Do **Technical Lead (Võ Hoàng Quý)** sinh 1 lần duy nhất từ bước tiền xử lý với `default_seed: 42`.
- Quy định rõ danh sách mốc phát hành (`Operational Issue Date`, ngày `07` hằng tháng) thuộc `tiny_sample` (1-5%), `dev_subset` (10-20%, nằm hoàn toàn trong `<= 2004`), `initial_train` (`1985-2004`), `oof_calibration_buffer` (`1995-2009`) và `walk_forward_test` (`2010-2025`), bảo đảm điều kiện cách ly nhân quả $t_i + 7h < t_{\text{issue}}$.

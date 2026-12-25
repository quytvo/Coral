---
name: large-dataset-research-workflow
description: Quy tắc quản lý, lưu trữ, chia tập, tối ưu hóa dữ liệu lớn và tái lập thực nghiệm (Random Seed & Environment) cho nhóm nghiên cứu 2 người.
---

# Quy Tắc Làm Việc Với Dữ Liệu & Tái Lập Thực Nghiệm (Data & Reproducibility Policy)

## 1. Lưu trữ & Phân tách Code - Data
- **Không commit dữ liệu lên GitHub:** Mọi file dữ liệu thô, dữ liệu đã xử lý, và model checkpoint phải được chặn trong `.gitignore`. GitHub chỉ chứa code, file cấu hình và file index/split nhỏ.
- **Một nguồn sự thật duy nhất (Single Source of Truth):** Lưu bản dữ liệu gốc tại một nơi chung (Google Drive / Kaggle Private Dataset). Không tự ý chỉnh sửa đè lên bản gốc (`data/raw/` chỉ đọc).
- **Định dạng tối ưu:**
  - Dữ liệu dạng bảng/đồ thị: ưu tiên **Parquet (Snappy)** thay vì CSV.
  - Nhiều file nhỏ trên Google Drive (như các lô GRIB/NetCDF theo năm): nén thành 1 file `.tar.gz` hoặc `.zip`. Khi chạy trên Google Colab/cloud, copy sang ổ đĩa tạm (`/content/`) rồi giải nén trước khi xử lý/train để tránh nghẽn I/O Google Drive.

## 2. Chiến lược 3 tầng dữ liệu (Sample First)
Cấm chạy thí nghiệm mới trực tiếp trên toàn bộ dữ liệu khi chưa test xong luồng xử lý. Mọi thay đổi phải đi qua 3 tầng:
1. **`tiny_sample` (1–5% hoặc vài trăm mẫu):** Dùng để debug code, kiểm tra shape dữ liệu/tensor, test pipeline chống rò rỉ và cho Writing/Analysis Lead viết script vẽ biểu đồ/phân tích lỗi.
2. **`dev_subset` (10–20%):** Dùng để sàng lọc nhanh ý tưởng, chọn kiến trúc mô hình và tuning tham số thô (chỉ cắt bên trong miền huấn luyện hợp lệ, không chạm vào tập Test cuối).
3. **`full_dataset` (100%):** Chỉ chạy khi code đã sạch lỗi và phương pháp đã có tín hiệu tốt trên `dev_subset`, dùng để lấy số liệu cuối cùng đưa vào bài báo.

## 3. Khóa Split & Đồng bộ giữa 2 người
- **Tiền xử lý 1 lần duy nhất:** Technical Lead (Người A) chịu trách nhiệm tải dữ liệu, làm sạch và chia tập `Train / Val (Calibration) / Test` cố định với `seed` và mốc thời gian xác định.
- **Lưu file index nhẹ:** Xuất danh sách ID/chỉ số/mốc thời gian của các tập ra file nhỏ (`splits/splits.json` hoặc `splits/indices.npz`) và **commit lên GitHub** để cả hai dùng chung một chuẩn đánh giá tuyệt đối.
- **Phân quyền đọc:** Writing/Analysis Lead (Người B) không cần tải `full_dataset`; chỉ cần `data/samples/tiny_sample.parquet` để viết code phân tích/vẽ hình và nhận file `results/results_summary.csv` cùng `results/ablation.csv` do Technical Lead xuất ra.

## 4. Tối ưu tài nguyên khi huấn luyện
- **Nạp dữ liệu tiết kiệm RAM:** Dùng DataLoader / trình đọc dạng streaming hoặc lazy loading theo batch/năm, không nạp toàn bộ dữ liệu thô vào RAM cùng lúc.
- **Tiết kiệm VRAM:** Bật Mixed Precision (`fp16` hoặc `bf16`) khi huấn luyện các mô hình học sâu/tensor nếu phần cứng GPU hỗ trợ.
- **Chống mất tiến độ (Resume-safe):** Bắt buộc lưu checkpoint định kỳ (sau mỗi vài epoch hoặc mỗi chặng Walk-Forward) kèm trạng thái optimizer/model ra bộ nhớ bền vững (Google Drive) để có thể tiếp tục (`resume`) ngay khi Colab bị ngắt kết nối.

## 5. Ghi nhận kết quả (Experiment Logging)
Mỗi lần chạy xong trên `dev_subset` hoặc `full_dataset`, ghi tự động ngay 1 dòng vào file `results/results_summary.csv` với các trường tối thiểu:
- `run_id`, `date`, `dataset_tier` (`dev` / `full`), `seed`, `config_or_changes`, `val_metric`, `test_metric`, `checkpoint_path`, `notes`.

## 6. Tái lập Thực nghiệm, Random Seed & Môi trường (Reproducibility Policy)
- **Cố định mọi Random Seed:** Đặt hàm khóa seed thống nhất cho `random`, `numpy`, `lightgbm` và `torch` (cả CPU và CUDA nếu sử dụng) ngay ở đầu mỗi script thực thi.
- **Chạy nhiều seed khi báo cáo cuối (Multi-Seed Evaluation):** Với mọi mô hình có yếu tố ngẫu nhiên (như lấy mẫu cột/hàng trong `Quantile LightGBM` hoặc khởi tạo mạng học sâu/GNN), bắt buộc chạy ít nhất **3–5 seeds** độc lập trên cấu hình chốt cuối cùng và báo cáo dưới dạng **`Mean ± Std`** thay vì chỉ lấy 1 lần chạy cao nhất (nghiêm cấm cherry-picking). *(Lưu ý: dùng `Mean ± Std` qua 3–5 seeds để báo cáo độ ổn định khởi tạo, còn kiểm định ý nghĩa thống kê vẫn tính trên tập mẫu kiểm thử theo khối thời gian).*
- **Lưu cấu hình & phiên bản môi trường:** Xuất file `requirements.txt` (hoặc `environment.yml`), và luôn lưu kèm bản sao file cấu hình (`YAML` / `JSON`) tương ứng vào cùng thư mục với mỗi checkpoint mô hình.

## 7. Cấu trúc thư mục chuẩn
```text
coral_bleaching_scs/
├── configs/              # File cấu hình hyperparameter, đường dẫn data (.yaml/.json)
├── data/                 # ĐÃ THÊM VÀO .gitignore
│   ├── raw/              # Bản gốc trên Drive / giải nén tạm ở /content/ (chỉ đọc)
│   ├── processed/        # Bản đã tiền xử lý (.parquet Snappy / .pt)
│   └── samples/          # tiny_sample (1-5%, nhẹ, dùng để debug & viết script vẽ hình)
├── splits/               # File splits.json / indices.npz (CÓ commit lên Git)
├── src/                  # Code pipeline, model, training, evaluation
├── results/              # results_summary.csv, ablation.csv, figures/
├── requirements.txt      # Khóa phiên bản thư viện tái lập môi trường
├── .gitignore            # Chặn toàn bộ data/, checkpoints/, *.grib, *.nc, *.parquet
└── DATA_RULES.md         # File quy tắc này
```

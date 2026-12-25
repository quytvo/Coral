# South China Sea Coral Bleaching Early Warning Benchmark (1985-2025)

Khung mã nguồn nghiên cứu cho đề tài **"Hệ thống AI cảnh báo sớm rủi ro tẩy trắng san hô Biển Đông theo các kiểu El Niño kèm lượng hóa độ tin cậy"**, hướng tới công bố bài báo Hội nghị Quốc tế chuẩn IEEE (`IEEEtran`, 6-8 trang) trong lộ trình 8 tuần trên Google Colab.

## Thứ tự đọc bắt buộc khi bàn giao cho Agent (Agent Handoff Order)
1. [DATA_RULES.md](./DATA_RULES.md): Luật cứng về phân tách Code/Data, 3 tầng `tiny -> dev -> full`, khóa `splits/splits.json`, ghi log `results_summary.csv`, `set_all_seeds()` và báo cáo `Mean ± Std` trên 5 seeds.
2. [configs/scs_domain.yaml](./configs/scs_domain.yaml): Cấu hình miền Biển Đông, 5 cụm rạn, mốc phát hành ngày `07`, lưới phân vị `{0.05..0.99}` và 5 seeds chuẩn.
3. [IMPLEMENTATION_PLAN.md](./IMPLEMENTATION_PLAN.md): Đặc tả kỹ thuật chi tiết từng file code cần viết (`[TODO]`) và các tệp nền tảng đã dựng sẵn (`[DONE]`), đã tích hợp 11 bản vá từ báo cáo [../PEER_REVIEW_KE_HOACH_NGHIEN_CUU.md](../PEER_REVIEW_KE_HOACH_NGHIEN_CUU.md).
4. [../KE_HOACH_PHAN_CONG_2_THANH_VIEN.md](../KE_HOACH_PHAN_CONG_2_THANH_VIEN.md): Lịch trình 8 tuần theo hai vai trò `Technical / Experiment Lead` (Quý) và `Literature / Writing Lead` (Dương).

## Quy tắc bắt buộc trước khi chạy code
Đọc kỹ [DATA_RULES.md](./DATA_RULES.md) trước khi thêm bất kỳ script hay dữ liệu nào:
1. **Không đẩy dữ liệu hoặc checkpoint lên Git:** Toàn bộ `data/` và `checkpoints/` đã bị khóa trong `.gitignore`. Bản gốc chỉ đọc nằm trên Google Drive chung (copy file nén `.tar.gz` sang `/content/` trên Colab trước khi giải nén).
2. **Đi đúng 3 tầng dữ liệu (`Sample First`):** `tiny` (1-5%, debug & viết code vẽ hình) -> `dev` (10-20%, sàng lọc & tuning trong `<= 2004`) -> `full` (100%, chạy **5 seeds** báo cáo `Mean ± Std`).
3. **Khóa Split & Seed:** Mọi script bắt đầu bằng `from src.utils.seed import set_all_seeds; set_all_seeds(seed)` và đọc chỉ số chia tập từ `splits/splits.json`.
4. **Ghi log tự động:** Mọi lần chạy trên `dev` và `full` tự động ghi vào `results/results_summary.csv` qua `src.utils.experiment_logger.log_experiment_run`.

## Phân vai 2 thành viên
- **Võ Hoàng Quý (`Technical / Experiment Lead`):** Phụ trách `src/data/`, `src/calibration_qdm/`, `src/models/`, `src/uncertainty/`, `src/evaluation/`, `splits/splits.json`, `tests/` và đảm bảo tái lập `Restart & Run All` trên Colab.
- **Lâm Thị Thùy Dương (`Literature / Writing Lead`):** Phụ trách tổng quan tài liệu, chốt Research Gap, chạy phân tích lỗi & xuất biểu đồ/bảng chuẩn IEEE vào `results/figures/` dựa trên `data/samples/tiny_sample.parquet` cùng `results/results_summary.csv` / `results/ablation.csv`, và dẫn dắt bản thảo trong `paper/`.

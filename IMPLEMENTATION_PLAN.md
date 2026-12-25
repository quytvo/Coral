# Kế hoạch Triển khai Tăng tốc 2 Tháng (8 Tuần) & Peer-Review Độc lập: Hệ thống AI Cảnh báo Sớm Tẩy trắng San hô Biển Đông (1985–2025)

## Mục tiêu Tổng thể
Tài liệu này chuyển hóa bản thuyết minh ý tưởng [23521322_Du_bao_tay_trang_san_ho_Bien_Dong.docx](file:///d:/năm%204/Paper_idea/04_El_Nino/23521322_Du_bao_tay_trang_san_ho_Bien_Dong.docx) thành **kế hoạch thực thi nghiên cứu tăng tốc trong đúng 02 tháng (8 tuần)** trên **Google Colab** (từ khâu tải dữ liệu mở, tiền xử lý chống rò rỉ nhân quả, xây dựng 3 trụ cột thuật toán, kiểm định thống kê cuốn chiếu đến xuất bản tin cảnh báo mẫu và hoàn thiện **01 bài báo Hội nghị Quốc tế chuẩn IEEE 6–8 trang**), đã tích hợp đầy đủ các bản vá từ báo cáo phản biện độc lập [PEER_REVIEW_KE_HOACH_NGHIEN_CUU.md](file:///d:/năm%204/Paper_idea/04_El_Nino/PEER_REVIEW_KE_HOACH_NGHIEN_CUU.md).

> [!IMPORTANT]
> **Nguyên tắc phân tách "Thuyết minh Ý tưởng" và "Kế hoạch Triển khai Thực tế":**
> Bản Word nộp vòng thi Ý tưởng được viết gọn, trực quan để thuyết phục Ban giám khảo liên ngành; ngược lại, **Kế hoạch triển khai (Research Protocol)** dưới đây khóa chặt toàn bộ chi tiết toán học, kiểm soát rò rỉ thời gian, cỡ mẫu hữu hiệu và quy trình kiểm định để khi bắt tay vào code và viết bài báo khoa học không phát sinh lỗi phương pháp luận.

```mermaid
flowchart TD
    P0["Đã hoàn tất: Peer-Review độc lập bằng Subagent Claude (6/6 CLI PASS) & Vá 11 lỗ hổng M1-M6, m1-m5"] --> P1["Tuần 1: Treo tải SEAS5 MARS + Lấy nhanh SEAS5 2017-2025, CRW 5 cụm rạn (<50 MB), ERSST & GCBD"]
    P1 --> P2["Tuần 2: Trụ cột 1 - Masked IDW + Causal Online QDM (12y) + Pytest chống rò rỉ 4 luồng"]
    P2 --> P3["Tuần 3: Trụ cột 2 - Baselines + Quantile LightGBM/GAM (0.05..0.99) + Cắt bỏ 3 bậc H1"]
    P3 --> P4["Tuần 4: Trụ cột 3 - Warm-Season NexCP 90% + Platt/Beta/Venn-Abers & Chạy Walk-Forward"]
    P4 --> P5["Tuần 5: Đóng băng Thống kê (Holm-Bonferroni, 12m Block Bootstrap) + SHAP & Case-study GCBD"]
    P5 --> P6["Tuần 6-8: Bản tin mẫu 1 trang, Viết LaTeX IEEE 6-8 trang, Kiểm thử Colab Run All & Nộp bài"]
```

---

## Hướng dẫn Bàn giao cho Agent Khác (Agent Handoff Brief)

> [!NOTE]
> **Tài liệu này đã sẵn sàng 100% để bàn giao trực tiếp cho bất kỳ Agent thực thi nào (Coding Agent cho Người A hoặc Research/Writing Agent cho Người B):**
> * **Trạng thái hiện tại:** Đã hoàn tất thẩm định độc lập `/peer-review` (vá toàn bộ 11 điểm `M1–M6, m1–m5`) và **đã dựng xong khung thư mục chuẩn `[DONE]`** tại `d:\năm 4\Paper_idea\04_El_Nino\coral_bleaching_scs\` (gồm `.gitignore`, `DATA_RULES.md`, `configs/scs_domain.yaml`, `src/utils/seed.py`, `src/utils/experiment_logger.py`, `results/results_summary.csv`, `results/ablation.csv`, `requirements.txt`).
> * **Thứ tự đọc bắt buộc cho Agent nhận bàn giao:**
>   1. `04_El_Nino/coral_bleaching_scs/DATA_RULES.md` (luật cứng về `.gitignore`, 3 tầng `tiny -> dev -> full`, khóa `splits/splits.json`, ghi `results_summary.csv`, `set_all_seeds()` và báo cáo `Mean ± Std` trên 5 seeds).
>   2. `04_El_Nino/coral_bleaching_scs/configs/scs_domain.yaml` (tham số chuẩn đã khóa).
>   3. `04_El_Nino/coral_bleaching_scs/IMPLEMENTATION_PLAN.md` (bản sao của kế hoạch này nằm ngay trong thư mục code, triển khai lần lượt các tệp đánh dấu `[TODO]`).
>   4. `04_El_Nino/KE_HOACH_PHAN_CONG_2_THANH_VIEN.md` và `04_El_Nino/PEER_REVIEW_KE_HOACH_NGHIEN_CUU.md` (để không tái phạm 11 bẫy phương pháp luận).

## Cấu hình Thực thi & Quy tắc Quản lý Dữ liệu / Tái lập Đã Chốt (Locked Decisions - 02 Tháng)

> [!TIP]
> **Bốn nguyên tắc kỹ thuật bắt buộc xuyên suốt 8 tuần (chi tiết tại [DATA_RULES.md](file:///d:/năm%204/Paper_idea/04_El_Nino/DATA_RULES.md)):**
> 1. **Phân tách Code – Data & Tối ưu I/O Colab:** Chặn toàn bộ `data/` và checkpoints trong `.gitignore`; lưu bản gốc chỉ đọc (Single Source of Truth) trên Google Drive chung; bảng lưu dạng **Parquet (Snappy)**, các lô file nhỏ nén `.tar.gz`/`.zip` và **copy sang ổ tạm `/content/` của Colab rồi mới giải nén**; nạp dữ liệu kiểu streaming/lazy loading, bật `fp16`/`bf16` (nếu dùng mô-đun tensor/GPU) và lưu **resume-safe checkpoint kèm bản sao file config `.yaml`** định kỳ ra Drive.
> 2. **Chiến lược 3 tầng dữ liệu (`Sample First`):** Cấm chạy thẳng trên toàn bộ dữ liệu khi chưa test luồng. Bắt buộc đi qua: **`tiny_sample` (1–5%)** (debug code, test shape & gửi cho Writing Lead viết code vẽ biểu đồ/phân tích lỗi) -> **`dev_subset` (10–20%)** (sàng lọc mô hình & tuning tham số thô trong miền train) -> **`full_dataset` (100%)** (chỉ chạy khi code sạch lỗi để xuất số liệu cuối cho bài báo).
> 3. **Khóa Split, Ghi Log Tự động & Đa Seed (`Mean ± Std`):** Technical Lead (Quý) tiền xử lý 1 lần duy nhất, xuất `splits/splits.json` commit lên GitHub; khóa cứng mọi Random Seed (`random, numpy, lightgbm, torch` CPU/CUDA) ở đầu mỗi script; ghi tự động mọi lần chạy `dev`/`full` vào `results/results_summary.csv` (`run_id, date, dataset_tier, seed, config_or_changes, val_metric, test_metric, checkpoint_path, notes`); với mô hình có yếu tố ngẫu nhiên, bắt buộc chạy **3–5 seeds** trên cấu hình chốt và báo cáo **`Mean ± Std`** (cấm cherry-picking 1 seed) kèm `requirements.txt`.
> 4. **Đích công bố mục tiêu:** **01 bài báo Hội nghị Quốc tế chuẩn IEEE** (định dạng `IEEEtran` 2 cột, 6–8 trang), giữ duy nhất giao thức chuẩn `Expanding-Window Walk-Forward` (bỏ `LOEO` và web app nặng).

---

## Cấu trúc Thư mục Chuẩn & Chi tiết Từng Phần Cần Thực hiện (Proposed Changes)

Toàn bộ dự án nghiên cứu được tổ chức trong `04_El_Nino/coral_bleaching_scs/` tuân thủ nghiêm ngặt cấu trúc của [DATA_RULES.md](file:///d:/năm%204/Paper_idea/04_El_Nino/DATA_RULES.md):

```text
coral_bleaching_scs/
├── configs/              # File cấu hình hyperparameter, đường dẫn data (.yaml/.json)
├── data/                 # ĐÃ THÊM VÀO .gitignore
│   ├── raw/              # Bản gốc chỉ đọc (nén .tar.gz trên Drive, copy sang /content/ khi chạy)
│   ├── processed/        # Bản đã tiền xử lý 1 lần duy nhất (.parquet Snappy)
│   └── samples/          # tiny_sample.parquet (1-5%, nhẹ, debug & cho Dương viết code vẽ hình)
├── splits/               # splits.json (khóa mốc Train/Calib/Test & seed - CÓ commit lên Git)
├── src/                  # Code pipeline, model, training, evaluation (set_all_seeds ở đầu mỗi file)
├── results/              # results_summary.csv, ablation.csv, figures/
├── requirements.txt      # Khóa phiên bản môi trường Colab
├── .gitignore
└── DATA_RULES.md
```

### Thành phần 0 (Đã hoàn tất): Thẩm định Độc lập Đề cương Nghiên cứu (`/peer-review` Protocol Audit)
Đã thực thi xong trước khi viết code thực nghiệm (6/6 công cụ kiểm định đạt `exit code 0`), toàn bộ 11 bản vá (`M1–M6`, `m1–m5`) đã được tích hợp trực tiếp vào các Thành phần 1–6 bên dưới.

#### [DONE] PEER_REVIEW_KE_HOACH_NGHIEN_CUU.md (`04_El_Nino/PEER_REVIEW_KE_HOACH_NGHIEN_CUU.md`)
* **Quy trình thực thi bắt buộc theo skill `peer-review`:**
  1. Khởi tạo hồ sơ `review_intake.json` trong thư mục `scratch/peer_review_plan/` (khai báo rõ đây là đề cương nghiên cứu do chính tác giả ủy quyền thẩm định nội bộ `local_only: true`, không gửi dữ liệu mật ra dịch vụ ngoài) và kiểm tra qua `validate_review_intake.py` đạt `READY_FOR_LOCAL_REVIEW`.
  2. Chạy `select_reporting_guidelines.py` với hồ sơ `report_kind: "protocol"`, `features: ["ai_based"]` (tham chiếu chuẩn báo cáo mô hình dự báo AI như TRIPOD+AI và chuẩn đánh giá dự báo khí tượng xác suất).
  3. Lập ma trận đối chiếu **Tuyên bố – Bằng chứng** (`claim_evidence_matrix.csv`) cho hai giả thuyết `H1`, `H2` cùng các tuyên bố dữ liệu, kiểm tra bằng `validate_claim_evidence.py`.
  4. Kiểm toán phương pháp thống kê và khả năng tái lập (`statistical_reproducibility.json` chạy qua `audit_statistics_reproducibility.py`): soi kỹ đơn vị suy luận, tự tương quan không gian – thời gian, nguy cơ rò rỉ cửa sổ 12 tuần của DHW, cỡ mẫu hữu hiệu $N_{\text{eff}}$ và xử lý dữ liệu khuyết.
  5. Sinh khung phản biện chuẩn (`generate_review_scaffold.py`), giao **Subagent Claude độc lập** viết nhận xét phản biện khắt khe theo đúng 5 trường bắt buộc (`Location`, `Observation`, `Evidence or criterion`, `Why it matters`, `Requested action`), kiểm tra qua `lint_review.py` (`exit code 0`), rồi xuất bản báo cáo hoàn chỉnh để nhóm chỉnh sửa kế hoạch lần cuối.

---

### Thành phần 1 (Tuần 1 – Đầu Tuần 2): Thu thập Nhanh, Lọc 5 Cụm Rạn (`< 50 MB`) & Đồng bộ Nhân quả 4 Nguồn Dữ liệu Mở (`src/data/`)

#### [DONE - Đã khởi tạo khung] scs_domain.yaml (`04_El_Nino/coral_bleaching_scs/configs/scs_domain.yaml`) & Tiện ích lõi (`src/utils/seed.py`, `src/utils/experiment_logger.py`)
* Khóa cứng miền không gian bồn trũng Biển Đông: `lat: [0.0, 23.0]`, `lon: [105.0, 121.0]`.
* Định nghĩa **5 cụm rạn trọng điểm nằm trọn trong bồn trũng Biển Đông** (loại Phú Quốc `~103.9°E` thuộc Vịnh Thái Lan nông ra khỏi hộp `[105.0, 121.0]` theo phản biện `M3` để đồng nhất chế độ hải dương): Hoàng Sa, Trường Sa, Côn Đảo, Vịnh Nha Trang – Ninh Thuận, Cù Lao Chàm – Lý Sơn. Khóa **đơn vị suy luận chính ở cấp cụm rạn** (tính DHW trên từng pixel rạn `0.05°` hợp lệ rồi tổng hợp trung bình và phân vị không gian P90 của cụm theo phản biện `M2`).
* Phân biệt rõ **Mốc khởi tạo danh nghĩa (`Nominal Init Date`: ngày `01` hằng tháng)** và **Mốc phát hành vận hành thực tế (`Operational Issue Date`: ngày `07` hằng tháng, sau khi SEAS5 và ERSST v5 đã phát hành công khai trên CDS/NOAA theo phản biện `M4`)** từ `1985-01` đến `2025-12` (492 kỳ tháng); ba hạn dự báo `h in {4, 8, 12}` tuần (`28, 56, 84` ngày tính từ `t_issue`).

#### [NEW] download_crw.py (`04_El_Nino/coral_bleaching_scs/src/data/download_crw.py`) | *Phụ trách: Quý - Technical Lead (Tuần 1)*
* Tải dữ liệu **NOAA CRW v3.1 (CoralTemp)** giai đoạn `1985–2025` trên **Google Colab** qua giao thức cắt vùng trực tuyến ERDDAP (`0°–23°N, 105°–121°E`), lọc giữ duy nhất các pixel rạn thuộc **5 cụm rạn mục tiêu** rồi tổng hợp chuỗi ngày cấp cụm ghi xuống **Google Drive** dạng Parquet siêu gọn (`< 15 MB`, chạy xong ngay trong Tuần 1):
  * Biến tải: `analysed_sst` (SST ban đêm `0.05°` hằng ngày), bản đồ tĩnh `MMM` (Maximum Monthly Mean climatology của CRW) và `reef_mask`.
  * Tự tính lại và đối chiếu chéo với sản phẩm `DHW` chính thức của CRW theo đúng công thức chuẩn NOAA:
    $$\text{HotSpot}_{d} = \max(0, \text{SST}_{d} - \text{MMM}), \quad \text{DHW}(t) = \frac{1}{7}\sum_{d=t-83}^{t} \text{HotSpot}_{d} \cdot \mathbb{I}(\text{HotSpot}_{d} \ge 1.0^\circ\text{C})$$

#### [NEW] download_seas5.py (`04_El_Nino/coral_bleaching_scs/src/data/download_seas5.py`) | *Phụ trách: Quý (Tuần 1)*
* **Chiến thuật tải 2 pha cho khung 8 tuần:** Ngay **Ngày 1 Tuần 1**, tải tức thì lô đĩa nóng `2017–2025` (chỉ mất vài phút trên CDS để có dữ liệu code ngay lập tức) đồng thời gửi lô bất đồng bộ băng từ MARS cho `1985–2016` (lưu `request_id` ra Google Drive để tự động thu hồi kết quả mà không cần treo phiên Colab).
* Tải bộ `seasonal-original-single-levels` (hệ thống ECMWF SEAS5 / System 51) ở định dạng `GRIB` gốc (`area: [23, 105, 0, 121]`, phủ 96 ngày dự báo), **tách thành 2 luồng request theo `stepType`** và chỉ trích xuất **~20 nút đại dương `1.0°` bao quanh 5 cụm rạn** (nén toàn bộ 41 năm xuống `< 30 MB` Parquet):
  * **Luồng 1 (`stepType=instant`, bước 6 giờ):** Tải `sea_surface_temperature` (chỉ trích mốc **`18:00 UTC` tức `01:00` đêm giờ Biển Đông** khớp vật lý với SST ban đêm của CRW!), `10m_u_component_of_wind` và `10m_v_component_of_wind` (tính trung bình ngày của độ lớn tốc độ gió $W_{10} = \sqrt{u_{10}^2 + v_{10}^2}$ qua 4 mốc 6 giờ).
  * **Luồng 2 (`stepType=accum`, bước 24 giờ):** Tải `surface_solar_radiation_downwards` (`ssrd`, lấy sai phân 24 giờ và cắt nhiễu lượng tử hóa âm nhỏ của GRIB `max(0, diff)` với kiểm tra `diff >= -1e-2` theo phản biện `m4`).
  * **Đồng bộ thành viên cục bộ sau khi tải:** Do CDS không cho lọc tập con thành viên phía máy chủ, cắt cục bộ ngay **25 thành viên đầu tiên (`number = 0..24`)** xuyên suốt cả `1985–2016` (25 thành viên) lẫn `2017–2025` (51 thành viên) trước khi lưu Parquet.

#### [NEW] compute_enso_ep_cp.py (`04_El_Nino/coral_bleaching_scs/src/data/compute_enso_ep_cp.py`) | *Phụ trách: Quý (Tuần 1)*
* Tải **NOAA ERSST v5** vùng Thái Bình Dương nhiệt đới (`10°S–10°N, 120°E–80°W`) theo tháng (dung lượng chỉ vài chục MB, xử lý xong trong 1 buổi).
* **Tính cặp chỉ số $(E_{t_0}, C_{t_0})$ và `Niño3.4` nhân quả tuyệt đối trước ngày phát hành $t_{\text{issue}}$ (ngày `07` hằng tháng):**
  * Chỉ dùng chuỗi ERSST v5 đến hết tháng $t_0 - 1$ (đã công bố hoàn tất từ ngày `03–06` hằng tháng; tuyệt đối không dùng chỉ số ONI trung bình trượt 3 tháng có chứa tháng $t_0$ và $t_0+1$).
  * Khử chu kỳ mùa và xu thế tuyến tính chỉ trên cửa sổ lịch sử $\le t_0 - 1$, trích xuất `Niño3.4_{t0-1}` cùng 2 thành phần chính `PC1, PC2` và xoay trục $45^\circ$ theo Takahashi et al. (2011):
    $$E_{t_0} = \frac{\text{PC1} - \text{PC2}}{\sqrt{2}}, \quad C_{t_0} = \frac{\text{PC1} + \text{PC2}}{\sqrt{2}}$$

#### [NEW] curate_gcbd.py (`04_El_Nino/coral_bleaching_scs/src/data/curate_gcbd.py`) | *Phụ trách: Quý - Technical Lead (Tuần 1)*
* Tải bộ **Global Coral Bleaching Database (GCBD)**, lọc tọa độ nằm trong Biển Đông (`0°–23°N, 105°–121°E`).
* **Kiểm soát chất lượng ngày khảo sát:** Loại bỏ mọi bản ghi thiếu tháng/ngày khảo sát thật (các bản ghi gán mặc định ngày 15 hoặc chỉ có năm), thống kê rõ cỡ mẫu còn lại theo từng đợt El Niño (1998, 2010, 2015–2016, 2019–2020) để sử dụng đúng vai trò **đối chiếu tình huống ngoại kiểm (case-study)**.

#### [NEW] build_causal_dataset.py (`04_El_Nino/coral_bleaching_scs/src/data/build_causal_dataset.py`) | *Phụ trách: Quý (Đầu Tuần 2)*
* Tiền xử lý **1 lần duy nhất** với `seed` cố định, xuất bảng đặc trưng định dạng **Parquet (Snappy)** vào `data/processed/`, đồng thời tự động sinh:
  1. `splits/splits.json` (commit lên GitHub): khóa danh sách mốc thời gian/chỉ số của `Train`, `Calibration`, `Test`, `tiny_sample` (1–5%) và `dev_subset` (10–20% cắt bên trong miền `<= 2004`).
  2. `data/samples/tiny_sample.parquet` (nhẹ, vài trăm mẫu) gửi cho Dương viết script phân tích lỗi và vẽ biểu đồ mà không cần tải `full_dataset`.
* **Tách thành phần quá khứ và tương lai của DHW (chống ảo giác kỹ năng ở hạn ngắn):**
  Với hạn dự báo $h \in \{4, 8, 12\}$ tuần (`28, 56, 84` ngày tính từ ngày phát hành $t_{\text{issue}}$), cửa sổ tích lũy 84 ngày tại $t_{\text{issue}} + 7h$ được tách chính xác đến từng ngày thành phần **đã xảy ra $\le t_{\text{issue}}$** ($\text{DHW}_{\text{known}}(t_{\text{issue}}, h)$) cộng với phần **chưa xảy ra sau $t_{\text{issue}}$** ($\Delta\text{DHW}_{\text{future}}(t_{\text{issue}}, h)$):
  $$\text{DHW}(t_{\text{issue}} + 7h) = \text{DHW}_{\text{known}}(t_{\text{issue}}, h) + \Delta\text{DHW}_{\text{future}}(t_{\text{issue}}, h)$$

---

### Thành phần 2 (Tuần 2): Trụ cột 1 - Hiệu chuẩn QDM Bảo toàn Xu thế Từng Thành viên (`src/calibration_qdm/`) | *Phụ trách: Quý*

#### [DONE - Code sẵn sàng] memberwise_qdm.py (`04_El_Nino/coral_bleaching_scs/src/calibration_qdm/memberwise_qdm.py`) & experiment_bias_correction.py
* **Ánh xạ không gian có nhận biết mặt nạ biển (`Land-Sea-Mask-Aware Nearest-Wet-Cell / Masked IDW`, vá lỗi `M3`):** Tuyệt đối không dùng nội suy song tuyến 4 góc ngây thơ (vì các nút `1.0°` phía Tây của Nha Trang – Ninh Thuận và Cù Lao Chàm rơi vào đất liền `NaN`); chỉ nội suy trọng số nghịch đảo khoảng cách trên các nút đại dương hợp lệ (`non-NaN`).
* **Lý do khóa 25 thành viên SEAS5 (`0..24`) xuyên suốt `1985–2025`:** Giai đoạn hindcast `1985–2016` chỉ có 25 thành viên trong khi operational `11/2017–2025` có 51 thành viên; cắt đồng bộ 25 thành viên ngăn nhảy bậc phân phối đặc trưng (*covariate shift*), lệch trọng số 2:1 trong cửa sổ trượt 12 năm của QDM và nhiễu lẫn khi đánh giá `H2`.
* **Công thức Causal Online QDM phân tầng theo `(init_month, lead_window)` (vá lỗi suy biến `M1`):**
  $$\hat{x}_{m, \text{QDM}}(t) = F_{o, \text{hist}}^{-1}\!\left(F_{s, \text{proj}}^{(t_0)}\!\left(x_m(t)\right)\right) + \left[x_m(t) - F_{s, \text{hist}}^{-1}\!\left(F_{s, \text{proj}}^{(t_0)}\!\left(x_m(t)\right)\right)\right]$$
  1. Cố định cặp phân phối tham chiếu cơ sở $F_{o, \text{hist}}$ (CRW) và $F_{s, \text{hist}}$ (SEAS5) trên `1985–2004` (`20 năm × 25 thành viên = 500` mẫu cho mỗi tháng khởi tạo và cửa sổ hạn dự báo $\pm 15$ ngày nhằm khử trôi khí hậu theo hạn, siết chặt `nominal_init_date < t0` và `valid_date <= t_issue`).
  2. Ước lượng hàm phân phối hiện hành $F_{s, \text{proj}}^{(t_0)}$ trên **cửa sổ trượt lùi thuần quá khứ 12 năm $[t_0 - 11\text{ năm}, t_0]$** (`300` chuỗi năm-thành viên, kèm ngoại suy đuôi hàm mũ khả nghịch ngoài `[0.05, 0.95]`).
* **Thiết kế thí nghiệm so sánh tách bước bằng CLI (`experiment_bias_correction.py`):** Chạy từng phương pháp độc lập theo cờ `--method` (`--tier {tiny, dev, full}`, `--trailing-years`, `--lead-half-window`, `--no-tail-extrap`, `--compare-only`) để dễ theo dõi kết quả trên `results_summary.csv` & `results/pillar1_bias_correction_comparison.csv`:
  1. `raw`: SEAS5 25 thành viên thô chưa hiệu chuẩn.
  2. `mva`: *Causal daily-stratified Mean-Variance Adjustment* điều chỉnh từ **Manzanas et al. (2019, *Climate Dynamics*, 53:1287–1305)** ($\hat{x}_{m,t} = \mu_o + \frac{\sigma_o}{\sigma_s}(x_{m,t} - \mu_s)$, khóa nhân quả `<= t_issue` và phân tầng `±15 ngày`).
  3. `stationary_qm`: Ánh xạ phân vị tĩnh ($\Delta = 0$, không bảo toàn xu thế).
  4. `standard_qdm`: QDM thuần nguyên bản (**Cannon et al., 2015** — cửa sổ đối xứng toàn chuỗi, không phân tầng `lead_window`, kẹp biên thực nghiệm, gắn nhãn `non_causal_offline_reference`).
  5. `causal_qdm`: **Causal Online QDM đề xuất**.
* Tính chuỗi `HotSpot` và $\Delta\text{DHW}_{\text{QDM}, m}(t_{\text{issue}}, h)$ **trên từng thành viên $m$ trước**, rồi trích xuất trung bình (`qdm_dhw_mean`), trung vị (`qdm_dhw_q50`), phân vị cao (`qdm_dhw_q90`), độ phân tán (`qdm_dhw_spread`) và tỷ lệ thành viên vượt ngưỡng (`qdm_prob_ge4_raw`, `qdm_prob_ge8_raw`).

---

### Thành phần 3 (Tuần 3–5): Trụ cột 2 - Học máy Nhận biết Đa dạng El Niño (`Quý - Technical Lead`) & Trực quan hóa / Phân tích lỗi SHAP (`Dương - Writing Lead`) (`src/models/`)

#### [DONE - Code sẵn sàng] baselines.py (`04_El_Nino/coral_bleaching_scs/src/models/baselines.py`)
* Cài đặt đầy đủ các mô hình nền bắt buộc để so sánh công bằng:
  1. `ClimatologyBaseline`: Phân phối lịch sử theo tháng trong năm tại từng cụm rạn (`< t_issue`).
  2. `NaivePersistenceBaseline` *(bổ sung sàn không tham số)*: Giả định mức tích nhiệt hiện tại kéo dài $\widehat{\text{DHW}}(t_{\text{issue}} + 7h) = \text{DHW}(t_{\text{issue}})$ kèm cắt ngưỡng cứng `4.0 / 8.0`.
  3. `DampedPersistenceBaseline`: Kết hợp chính xác phần nhiệt đã biết $\text{DHW}_{\text{known}}(t_{\text{issue}}, h)$ với hồi quy phân vị suy giảm quán tính từ `HotSpot`, `sst_trend_14d`, `dhw_t_issue`.
  4. `DeterministicRawSEAS5Baseline` *(bổ sung mốc tất định không hậu xử lý)*: Dùng trực tiếp trung bình tổ hợp SEAS5 thô cắt ngưỡng cứng toàn cầu NOAA CRW (`>= 4.0`, `>= 8.0`) thành cảnh báo nhị phân `0/1`.
  5. `RawSEAS5Baseline` & `QDMOnlyBaseline`: Dự báo xác suất tổ hợp 25 thành viên SEAS5 trước và sau QDM (chưa có học máy sửa sai).
  6. `LightweightQuantileGAM`: Hồi quy phân vị cộng tính B-Spline (`SplineTransformer + QuantileRegressor`) với ít bậc tự do làm chốt chặn kiểm tra hiện tượng quá khớp (overfitting control), hỗ trợ đủ 3 bậc cắt bỏ ENSO của `H1`.

#### [DONE - Code sẵn sàng] quantile_lgbm.py (`04_El_Nino/coral_bleaching_scs/src/models/quantile_lgbm.py`)
* Huấn luyện mô hình **Quantile LightGBM** có kiểm soát độ phức tạp chặt (`max_depth <= 4`, `num_leaves <= 15`, `min_child_samples >= 30`, `colsample_bytree = 0.8`; mọi bước chọn siêu tham số chỉ chạy bằng nested walk-forward **bên trong tập `<= 2004`** theo phản biện `M4`) trên **lưới phân vị mở rộng đuôi cực trị** $\tau \in \{0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975, 0.99\}$ (kèm `isotonic rearrangement` và cưỡng bức vật lý không âm $\hat{q}_\tau(\Delta\text{DHW}_{\text{future}}) \leftarrow \max(0, \hat{q}_\tau)$ trước khi cộng hoàn nguyên với $\text{DHW}_{\text{known}}$ theo phản biện `m1`).
* **Bộ đặc trưng đầu vào gọn (~12 đặc trưng):**
  * Nhóm SEAS5 sau QDM: `qdm_dhw_mean`, `qdm_dhw_q90`, `qdm_dhw_spread`, `ssrd_anom_mean`, `wind10m_anom_mean` (chuẩn hóa dị thường chỉ từ lịch sử SEAS5 `< t_issue`).
  * Nhóm hiện trạng CRW tại $t_{\text{issue}}$: `dhw_t_issue`, `dhw_known_future_window`, `hotspot_7d_mean`, `sst_trend_14d`.
  * Nhóm El Niño & Mùa vụ: `E_t0`, `C_t0`, `sin_month`, `cos_month` và mã cụm rạn.
* **Thiết kế cắt bỏ 3 bậc cho Giả thuyết H1 (vá lỗi nhiễu lẫn `M5`):** So sánh đồng thời 3 cấu hình trên cả `LightGBM` và `Quantile GAM`: (i) `No-ENSO` (0 biến ENSO), (ii) **`Single-Index Canonical ENSO` (`Niño3.4_{t0-1}` hoặc `PC1_{t0-1}`, 1 bậc tự do)**, và (iii) `EP/CP-Aware (E_t0, C_t0)` (2 bậc tự do) nhằm cô lập đúng giá trị của việc phân biệt hình thái Đông vs. Trung tâm Thái Bình Dương.

#### [NEW] explain_shap.py (`04_El_Nino/coral_bleaching_scs/src/models/explain_shap.py`)
* Tính giá trị **TreeSHAP** trên tập kiểm thử cuốn chiếu `2010–2025`, phân tầng theo:
  1. Chế độ ENSO: Đông Thái Bình Dương (EP) vs. Trung tâm Thái Bình Dương (CP) vs. Trung tính/La Niña.
  2. Mùa chuyển tiếp gió mùa tại Biển Đông (tháng 4–6 giai đoạn tích nhiệt đầu hè vs. tháng 7–9 đỉnh hè).
  3. Tiểu vùng địa lý (quần đảo xa bờ Hoàng Sa, Trường Sa vs. vùng ven bờ miền Trung có nước trồi cục bộ Ninh Thuận – Bình Thuận).

---

### Thành phần 4 (Tuần 4): Trụ cột 3 - Khoảng Dự báo NexCP 90% & Hiệu chuẩn Xác suất (`src/uncertainty/`) | *Phụ trách: Quý*

#### [DONE - Code sẵn sàng] nexcp_intervals.py (`04_El_Nino/coral_bleaching_scs/src/uncertainty/nexcp_intervals.py`)
* Cài đặt **Warm-Season Mondrian NexCP / EnCQR** (Barber et al., 2023; Jensen et al., 2024; vá lỗi lạm phát điểm không mùa đông `M2` và rò rỉ siêu tham số `M4`):
  * Chỉ hiệu chuẩn và đánh giá trọng tâm trên **mùa có nguy cơ tích nhiệt (tháng 4–10)** để các tháng mùa đông tầm thường ($\text{DHW}=0$) không làm xẹp ngưỡng phân vị 90% của mùa hè; nạp bộ đệm hiệu chuẩn khởi đầu từ **dự báo cuốn chiếu ngoài mẫu `1995–2009`** (bao gồm bắt buộc đợt siêu El Niño `1997–1998`).
  * Với mỗi kỳ quá khứ đã kết thúc hoàn toàn theo số học ngày chính xác ($t_i + 7h < t_{\text{issue}}$), tính điểm bất tương thích $s_i = \max(\hat{q}_{0.05}(X_i) - Y_i,\; Y_i - \hat{q}_{0.95}(X_i))$.
  * Ấn định hệ số suy giảm $\rho$ **tiên nghiệm theo chu kỳ bán rã vật lý 5 mùa nóng** (kèm kiểm tra độ nhạy minh bạch $\rho \in \{0.98, 0.99, 1.00\}$, không tối ưu hóa hậu nghiệm trên `2005–2009`), đối chứng với `Static Split Conformal` ($\rho = 1$) để kiểm chứng **Giả thuyết H2**, và báo cáo bắt buộc **Warm-Season Conditional Coverage**.

#### [DONE - Code sẵn sàng] prob_calibration.py (`04_El_Nino/coral_bleaching_scs/src/uncertainty/prob_calibration.py`)
* Tách biệt hoàn toàn với NexCP và chống sụp đổ xác suất sự kiện hiếm (vá lỗi `M2` và `m1`):
  * Khởi tạo tập hiệu chuẩn bằng dự báo ngoài mẫu `1995–2009` (có chứa biến cố $\text{DHW} \ge 8$ năm 1998, tránh việc tập `2005–2009` không có sự kiện $\ge 8$ làm xác suất năm 2010 suy biến về 0).
  * Nội suy điểm vượt ngưỡng từ lưới phân vị mở rộng tới $\tau = 0.99$ (hoặc đầu ra logit nhị phân phụ trợ), sau đó đối chứng bộ hiệu chuẩn đơn điệu ít tham số có điều chuẩn (**Platt / Beta Calibration**) với **Regularized Venn-Abers** để xuất xác suất tin cậy $P(\text{DHW} \ge 4)$ và $P(\text{DHW} \ge 8)$.

---

### Thành phần 5 (Tuần 4–5): Giao thức Kiểm định Cuốn chiếu, Thống kê (`Quý - Technical Lead`) & Phân tích Lỗi / Tình huống GCBD (`Dương - Writing Lead`) (`src/evaluation/`)

#### [DONE - Code sẵn sàng] walk_forward.py (`04_El_Nino/coral_bleaching_scs/src/evaluation/walk_forward.py`) | *Phụ trách: Quý (Tuần 4)*
* **Khóa Seed, Chạy 3 Tầng (`tiny -> dev -> full`), Resume Checkpoint & Ghi Log Tự động:**
  * Đầu script gọi `set_all_seeds(seed)` khóa `random, numpy, lightgbm, torch` (CPU & CUDA).
  * Hỗ trợ tham số `--tier {tiny, dev, full}` đọc đúng chỉ số từ `splits/splits.json`; lưu **resume-safe checkpoint kèm bản sao file config `.yaml`** ra Google Drive sau mỗi chặng; khi hoàn tất tự động ghi nối 1 dòng vào `results/results_summary.csv` (`run_id, date, dataset_tier, seed, config_or_changes, val_metric, test_metric, checkpoint_path, notes`).
  * Trên cấu hình chốt cuối (`full_dataset`), chạy lặp qua **5 seeds độc lập** (ví dụ `seeds = [42, 100, 2026, 777, 999]`) và xuất `Mean ± Std` ra `results/ablation.csv` (nghiêm cấm cherry-picking 1 seed).
* **Giao thức chuẩn duy nhất (Expanding-Window Walk-Forward):**
  * Huấn luyện gốc ban đầu: `1985–2004` (20 năm, mọi chọn siêu tham số trên `dev_subset` chỉ diễn ra bên trong giai đoạn này); sinh dự báo cuốn chiếu ngoài mẫu `1995–2009` làm bộ đệm hiệu chuẩn khởi đầu cho `Warm-Season NexCP` và bộ hiệu chuẩn xác suất (chứa siêu El Niño `1997–1998`).
  * Kiểm thử cuốn chiếu ngoài mẫu chính thức (Out-of-sample Test): `2010–2025` (16 năm = **192 kỳ phát hành ngày 07 hằng tháng**), tuân thủ điều kiện cách ly ngày Julian (`t_i + 7*h < t_issue`).

#### [DONE - Code sẵn sàng] metrics_and_tests.py (`04_El_Nino/coral_bleaching_scs/src/evaluation/metrics_and_tests.py`) | *Phụ trách: Quý (Tuần 5)*
* **Phân cấp Thước đo Chính – Phụ cho Bài báo Hội nghị IEEE 6–8 trang (vá lỗi đa kiểm định `M6`):**
  * **Primary Estimand cho H1:** Mức cải thiện $\Delta\text{CRPS}$ trên phần dự báo thuần $\Delta\text{DHW}_{\text{future}}(t_{\text{issue}}, h)$ trong mùa nóng (tháng 4–10) giữa `EP/CP-Aware` so với `Canonical-Niño3.4` và `No-ENSO`, kiểm soát đa kiểm định qua 3 hạn $h \in \{4, 8, 12\}$ tuần bằng **Holm-Bonferroni**.
  * **Primary Estimand cho H2:** **Winkler Score** mức 90% kèm sai số bao phủ mùa nóng $|\text{Coverage}_{\text{warm}} - 0.90|$ giai đoạn `2010–2025` giữa `Warm-Season NexCP` và `Static Split Conformal`.
  * **Secondary / Exploratory Outcomes:** Tổng $\text{DHW}$, **PR-AUC**, **BSS**, **ECE / Reliability Diagram** cho ngưỡng $\text{DHW} \ge 4$ và $\ge 8$, cùng đối chiếu tình huống `GCBD` (bán kính ghép $\le 10\text{ km}$, cửa sổ trễ sinh học `[-42, +14]` ngày theo `m5`).
  * **Suy luận thống kê bảo toàn tương quan không-thời gian:** Tính khoảng tin cậy 95% bằng **Year-Block / 12-Month Moving-Block Bootstrap** (giữ nguyên đồng thời vector tất cả 5 cụm rạn trong cùng khối năm để bảo toàn trọn vẹn tương quan không gian và mùa vụ ENSO).

#### [DONE - Code sẵn sàng] gcbd_case_studies.py (`04_El_Nino/coral_bleaching_scs/src/evaluation/gcbd_case_studies.py`) | *Code xuất dữ liệu: Quý; Phân tích lỗi & lập bảng Case-study: Dương (Tuần 4–5)*
* Đối chiếu tình huống các bản tin dự báo mùa hằng tháng (kèm cập nhật theo dõi tích nhiệt thực tế hằng tuần từ CRW theo `m2`) với các đợt khảo sát lặn đã lọc ngày chính xác trong **GCBD Biển Đông** (1998, 2010, 2016, 2019–2020), kèm phân tích lỗi sâu (Error Analysis) tại vùng nước trồi ven bờ Ninh Thuận.

---

### Thành phần 6 (Tuần 6–8): Hình Minh họa Bản tin Cảnh báo, Kiểm chứng Tái lập (`Quý`) & Biên soạn Bài báo IEEE (`Dương` dẫn dắt) (`src/app/` & `paper/`)

#### [NEW] bulletin_generator.py (`04_El_Nino/coral_bleaching_scs/src/app/bulletin_generator.py`) | *Code xuất số liệu: Quý; Thiết kế hình biểu đồ minh họa trong bài báo: Dương (Tuần 5)*
* Script gọn nhẹ (`Matplotlib + Jinja2/HTML`, không tốn thời gian dựng web server) tự động xuất **1 trang Bản tin & Bản đồ cảnh báo chuẩn đẹp (PNG/PDF)** cho 5 cụm rạn Biển Đông gồm 4 thông tin hành động cho Ban quản lý Khu bảo tồn biển:
  1. Mức cảnh báo dự báo mùa hằng tháng kèm theo dõi tích nhiệt CRW hằng tuần (Theo dõi / Cảnh báo cấp 1: $\text{DHW} \ge 4$ / Cảnh báo cấp 2: $\text{DHW} \ge 8$) ở 4, 8, 12 tuần tới.
  2. Xác suất vượt ngưỡng đã hiệu chuẩn và khoảng dự báo an toàn 90%.
  3. Giải thích tự động 3 nguyên nhân hàng đầu từ SHAP bằng ngôn ngữ tự nhiên.
  4. Khuyến nghị mức ưu tiên lập kế hoạch lặn khảo sát sớm trước đỉnh nhiệt.

#### [NEW] manuscript_and_benchmark.md (`04_El_Nino/coral_bleaching_scs/paper/manuscript_and_benchmark.md`) | *Tái lập & Kiểm toán số liệu: Quý; Dẫn dắt bài báo & Format LaTeX: Dương (Tuần 6–8)*
* **Quý (Technical / Experiment Lead):** Đóng gói bộ dữ liệu đặc trưng 5 cụm rạn Biển Đông 41 năm đã chuẩn hóa (`< 50 MB` Parquet) + notebook Google Colab tái lập toàn bộ bảng/hình trong `< 10 phút` bằng 1 lần chạy (`Restart & Run All`), khóa `requirements.lock`, phát hành kho ẩn danh `Anonymous GitHub / Zenodo` và soát khớp 1-1 toàn bộ công thức/số liệu.
* **Dương (Literature / Writing Lead):** Dẫn dắt cấu trúc và biên soạn bản thảo **01 bài báo Hội nghị Quốc tế chuẩn IEEE (6–8 trang, định dạng `IEEEtran` 2 cột)** tuân thủ khung báo cáo `TRIPOD+AI`.

---

## Phân công Vai trò 2 Thành viên Theo Mô hình Technical Lead & Writing Lead (8 Tuần)

Nhóm tổ chức theo mô hình phân vai chuyên môn hóa cao giữa **Người A - Võ Hoàng Quý (Technical / Experiment Lead)** và **Người B - Lâm Thị Thùy Dương (Literature / Writing Lead)**, kết hợp cơ chế phản biện chéo hai chiều xuyên suốt 8 tuần. Chi tiết từng tuần xem tại [KE_HOACH_PHAN_CONG_2_THANH_VIEN.md](file:///d:/năm%204/Paper_idea/04_El_Nino/KE_HOACH_PHAN_CONG_2_THANH_VIEN.md).

### 1. Ma trận Phân vai Theo 4 Giai đoạn Chuyên trách

| Hạng mục | **Người A: Võ Hoàng Quý** (`23521322` - *Technical / Experiment Lead*) | **Người B: Lâm Thị Thùy Dương** (`23520347` - *Literature / Writing Lead*) |
| :--- | :--- | :--- |
| **Giai đoạn đầu** *(Tuần 1–2)* | **Khảo sát dataset, tiền xử lý 1 lần & dựng baseline code:** Lưu gốc chỉ đọc trên Drive (`.tar.gz` copy sang `/content/`), xuất `Parquet (Snappy)` + khóa `splits/splits.json` commit lên Git; trích `tiny_sample` (1–5%) & `dev_subset` (10–20%); cài `Causal Online QDM`, `pytest` chống rò rỉ và test Baselines trên `tiny -> dev`. | **Đọc tổng quan tài liệu (Lit Review) & chốt khoảng trống (Gap):** Tổng hợp tài liệu Q1/IEEE (2021–2026), lập Literature Matrix, chốt Research Gap, dựng khung LaTeX `IEEEtran`; dùng **`tiny_sample`** (không tải `full_dataset`) để viết sẵn script phân tích & vẽ hình. |
| **Giai đoạn giữa** *(Tuần 3–5)* | **Code mô hình chính, tuning trên `dev_subset` & chạy ablation trên `full_dataset`:** Khóa mọi seed ở đầu script; lưu resume-safe checkpoint kèm config `.yaml`; tuning `Quantile LightGBM` + `Warm-Season NexCP` trên `dev_subset`, sau đó chạy `full_dataset` (**3–5 seeds**, báo cáo `Mean ± Std`), ghi mọi run vào `results_summary.csv` & `ablation.csv`. | **Phân tích lỗi (Error Analysis), vẽ biểu đồ/bảng, viết Related Work & Methodology:** Đọc `results_summary.csv` & `ablation.csv` để mổ xẻ các ca dự báo lệch (nước trồi Ninh Thuận, EP vs. CP, `GCBD`), vẽ toàn bộ Hình `300 DPI` & Bảng `booktabs` (`Mean ± Std`); viết *Related Work* & *Methodology*. |
| **Giai đoạn cuối** *(Tuần 6–8)* | **Rà soát độ chính xác số liệu & tái lập kết quả (Reproducibility):** Đối chiếu 1-1 mọi số `Mean ± Std` trên bài báo với `results_summary.csv`; xuất `requirements.txt`, kiểm thử Colab sạch `Restart & Run All` và đóng gói kho ẩn danh `Anonymous GitHub / Zenodo` (0 file `data/` trên Git). | **Dẫn dắt cấu trúc bài báo, viết Abstract / Intro / Conclusion & format LaTeX:** Khâu nối mạch lập luận toàn bài 6–8 trang, viết *Abstract*, *Introduction*, *Discussion* và *Conclusion*; chuẩn hóa BibTeX, format LaTeX 2 cột, kiểm tra mù đôi & chuẩn PDF eXpress. |
| **Phản biện chéo** *(Xuyên suốt)* | **Review lý thuyết/diễn giải so với code:** Đọc soát công thức, `splits.json` và tham số trong *Methodology / Error Analysis* của Dương để bảo đảm khớp tuyệt đối 100% với code thực chạy. | **Review độ thuyết phục của kết quả thí nghiệm:** Kiểm toán `results_summary.csv` & `ablation.csv` của Quý (xác nhận không cherry-pick 1 seed, đi đúng `tiny -> dev -> full`, độ mạnh Ablation `Niño3.4` & khoảng `NexCP`). |

```mermaid
flowchart LR
    subgraph Q["Người A: Võ Hoàng Quý (Technical / Experiment Lead)"]
        Q1["T1-T2: Khảo sát 4 Dataset (<50MB), QDM, Pytest & Baselines"] --> Q2["T3-T5: Code LGBM + Warm-Season NexCP, Tuning & Ablations H1/H2"]
        Q2 --> Q3["T6-T8: Soát số liệu 1-1 & Colab Run-All Reproducibility"]
    end
    subgraph D["Người B: Lâm Thị Thùy Dương (Literature / Writing Lead)"]
        D1["T1-T2: Lit Review Q1/IEEE, Chốt Gap & Khung Overleaf"] --> D2["T3-T5: Error Analysis (SHAP/GCBD), Vẽ Hình/Bảng, Viết Related Work & Method"]
        D2 --> D3["T6-T8: Dẫn dắt cấu trúc bài, Viết Abstract/Intro/Conclusion & Format LaTeX"]
    end
    D1 -- "Chốt Gap & đối chứng bắt buộc" --> Q2
    Q1 -- "Thống kê EDA & đặc tả Pipeline" --> D2
    Q2 -- "Xuất bảng dự báo & log thí nghiệm" --> D2
    D2 -- "Phản biện chéo: Soi độ thuyết phục kết quả" --> Q2
    Q3 -- "Phản biện chéo: Soát lý thuyết khớp 100% code" --> D3
```

### 2. Lịch trình Sprint Tóm tắt 8 Tuần (2 Tháng)

| Tuần | **Người A: Võ Hoàng Quý** *(Technical / Experiment Lead)* | **Người B: Lâm Thị Thùy Dương** *(Literature / Writing Lead)* | Điểm Chốt & Phản biện Chéo |
| :--- | :--- | :--- | :--- |
| **Tuần 1** | Treo tải `SEAS5 1985–2016` (MARS) + tải ngay `2017–2025`; tải & khảo sát `CRW v3.1` (5 cụm rạn), `ERSST v5` (`EP/CP, Niño3.4`) và lọc `GCBD`. | Tổng quan 15–20 bài Q1/IEEE mới nhất; lập Literature Matrix, chốt sắc nét **Research Gap** và khởi tạo project LaTeX `IEEEtran` trên Overleaf. | Dương chốt danh sách đối chứng từ Gap để Quý khóa thiết kế code. |
| **Tuần 2** | Ghép bảng nhân quả ngày `07` (`< 50 MB`), code `Masked IDW` + `Causal Online QDM (12y)`, `pytest` chống rò rỉ 4 luồng và toàn bộ **Baselines**. | Viết bản nháp *Related Work*; vẽ **Sơ đồ kiến trúc 3 trụ cột** và **Bản đồ 5 cụm rạn Biển Đông** chuẩn vector 300 DPI; chuẩn hóa `.bib`. | Pass 100% `pytest` chống rò rỉ, có điểm Baseline & nháp *Related Work*. |
| **Tuần 3** | Code `Quantile LightGBM` (`0.05..0.99`, tuning `<= 2004`) và chạy **Ablation H1** (`No-ENSO` vs. `Niño3.4` vs. `EP/CP-Aware`). | Viết hoàn chỉnh *Methodology* (QDM, EP/CP Quantile & Walk-Forward); thiết kế tiêu chí phân nhóm cho **Error Analysis**. | Quý review *Methodology* của Dương để công thức khớp 100% với code. |
| **Tuần 4** | Code `Warm-Season Mondrian NexCP` + `Platt/Beta/Venn-Abers`; chạy **Ablation H2** trên `Walk-Forward 2010–2025` và xuất dữ liệu `TreeSHAP`. | Bắt đầu **Error Analysis** trên dự báo vòng 1 (ca lỗi nước trồi Ninh Thuận, EP vs. CP, ca lặn `GCBD`); viết nốt *Methodology* của Trụ cột 3. | Dương phản biện chéo bảng kết quả vòng 1 để Quý kiểm tra điểm bất thường. |
| **Tuần 5** | Chạy kiểm định `Primary Estimands`, `Holm-Bonferroni`, `12-Month Block Bootstrap`; **đóng băng toàn bộ số liệu thực nghiệm**. | Vẽ trọn bộ **Hình & Bảng chuẩn IEEE** (`booktabs`, `TreeSHAP`, `Reliability`, bảng `GCBD`, hình Bản tin mẫu); viết mục *Error Analysis*. | **Đóng băng toàn bộ Bảng/Hình số liệu chính thức của bài báo.** |
| **Tuần 6** | Kiểm toán khớp 1-1 từng con số giữa log code và bảng LaTeX; cấu trúc hóa package code gọn sạch và viết `README.md`. | Dẫn dắt mạch toàn bài 6–8 trang: viết chính *Introduction*, *Abstract*, *Experimental Discussion* và *Conclusion*. | Hoàn thành **Bản thảo IEEE đầy đủ v1 (Full Draft 6–8 trang)**. |
| **Tuần 7** | Mở Colab trắng kiểm chứng **Reproducibility (`Restart & Run All` < 10 phút)**; khóa `requirements.lock` & đóng gói `Anonymous GitHub / Zenodo`. | Biên tập tiếng Anh học thuật, format LaTeX `IEEEtran` 2 cột sắc nét, kiểm tra chuẩn `TRIPOD+AI` và quy tắc phản biện mù đôi. | Quý soát lý thuyết khớp code lần cuối; Dương xác nhận link tái lập chạy tốt. |
| **Tuần 8** | Rà soát lần cuối toàn bộ gói mã nguồn mở & benchmark (`< 50 MB`); trực hỗ trợ số liệu phụ nếu cần khi đọc duyệt cuối. | Kiểm tra file qua **IEEE PDF eXpress**, hoàn tất thủ tục nộp bài Hội nghị Quốc tế IEEE và bộ slide/hồ sơ báo cáo dự án. | **Về đích đúng hạn 8 tuần:** Nộp bài báo IEEE + Kho Benchmark mở. |

---

## Kế hoạch Kiểm chứng & Nghiệm thu (Verification Plan)

### 1. Kiểm định Tự động Kế hoạch bằng Bộ Công cụ `/peer-review` (Chạy ngay ở Bước 0 sau khi duyệt Plan)
Các lệnh kiểm định tất định cục bộ từ skill `peer-review` sẽ được chạy tuần tự (yêu cầu tất cả trả về `exit code 0`):
```powershell
python "d:\năm 4\Paper_idea\.agents\skills\peer-review\scripts\validate_review_intake.py" "<scratch>\peer_review_plan\completed_intake.json"
python "d:\năm 4\Paper_idea\.agents\skills\peer-review\scripts\select_reporting_guidelines.py" "<scratch>\peer_review_plan\study_profile.json"
python "d:\năm 4\Paper_idea\.agents\skills\peer-review\scripts\validate_claim_evidence.py" "<scratch>\peer_review_plan\claim_evidence_matrix.csv"
python "d:\năm 4\Paper_idea\.agents\skills\peer-review\scripts\audit_statistics_reproducibility.py" "<scratch>\peer_review_plan\stat_repro_audit.json"
python "d:\năm 4\Paper_idea\.agents\skills\peer-review\scripts\lint_review.py" "d:\năm 4\Paper_idea\04_El_Nino\PEER_REVIEW_KE_HOACH_NGHIEN_CUU.md"
```

### 2. Kiểm thử Đơn vị (Unit Tests) khi Triển khai Code (Tuần 1–5)
* `pytest tests/test_no_leakage.py`: Kiểm thử tự động cắt dữ liệu tại một mốc phát hành $t_{\text{issue}}$ bất kỳ; làm nhiễu ngẫu nhiên đồng thời **cả 4 luồng dữ liệu đầu vào (`CRW SST`, `kho dự báo hồi cố SEAS5`, `ERSST v5` và `GCBD`)** ở mọi mốc thời gian vượt quá $t_{\text{issue}}$ (theo phản biện `m4`) và xác nhận **100% đầu ra QDM, chỉ số $(E_{t_0}, C_{t_0})$, dự báo LightGBM, khoảng NexCP và xác suất vượt ngưỡng tại $t_{\text{issue}}$ không thay đổi dù chỉ $10^{-12}$**.
* `pytest tests/test_seas5_member_harmony.py`: Kiểm thử số lượng thành viên SEAS5 luôn cố định đúng 25 thành viên trước và sau mốc tháng 11/2017, không có giá trị `NaN` tại 5 cụm rạn Biển Đông sau bước nội suy mặt nạ biển, và biến bức xạ `ssrd` sau sai phân thỏa `diff >= -1e-2` trước khi cắt ngưỡng không âm `max(0, diff)`.
* `pytest tests/test_dhw_decomposition.py`: Kiểm thử đẳng thức $\text{DHW}(t_{\text{issue}}+7h) \equiv \text{DHW}_{\text{known}}(t_{\text{issue}}, h) + \Delta\text{DHW}_{\text{future}}(t_{\text{issue}}, h)$ khớp tuyệt đối đến từng ngày với công thức tích lũy 84 ngày của NOAA CRW.

### 3. Kiểm tra Thủ công (Manual Verification cùng Nhóm Tác giả)
* Bạn đọc báo cáo phản biện độc lập `04_El_Nino/PEER_REVIEW_KE_HOACH_NGHIEN_CUU.md` sau Bước 0 để chốt các điều chỉnh phương pháp trước khi tải dữ liệu lớn.
* Kiểm tra trực quan biểu đồ chuỗi thời gian $(E_{t_0}, C_{t_0})$ tại các năm El Niño kinh điển (1997–1998 và 2015–2016 nổi bật đỉnh $E$; 2004–2005 và 2009–2010 nổi bật đỉnh $C$) và bản đồ nhiệt thử nghiệm tại Côn Đảo, Trường Sa, Ninh Thuận.

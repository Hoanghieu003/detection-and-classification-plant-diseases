# Đặc tả Yêu cầu Nghiên cứu (Research Requirements)

## 1. Bài toán & Mục tiêu khoa học
Đánh giá định lượng và khách quan câu hỏi nghiên cứu: **Quy trình 2 giai đoạn (Stage 1: Định vị vùng lá/vết bệnh độc lập lớp $\rightarrow$ Stage 2: Phân loại bệnh chuyên biệt) có thực sự đóng góp so với mô hình phát hiện 1 giai đoạn có chi phí tính toán tương đương hay không?**

- **Input:** Ảnh RGB thực địa hoặc bán thực địa chụp lá cây / tán cây (`H × W × 3`, kích thước chuẩn hóa detector `640×640`, crop classifier `224×224` với lề ngữ cảnh `pad_ratio = 0.08`).
- **Output:**
  1. **Bài toán End-to-End Detection + Classification:** Danh sách khung dự đoán `(x1, y1, x2, y2, class_id, score)` với **tối đa 1 lớp mỗi khung (`topk_per_box = 1`)**, cùng ngưỡng `conf = 0.001`, `iou = 0.60`, `max_det = 100`.
  2. **Bài toán Phân loại mức ảnh (Image-Level Ablation trên ảnh đơn bệnh):** Nhãn bệnh mức ảnh `class_id` để cô lập đóng góp loại bỏ nhiễu nền của Stage 1.

## 2. Bộ dữ liệu & Ghi chú Data Leakage (Bắt buộc báo cáo minh bạch)
| Bộ dữ liệu | Train / Val / Test | Số lớp | Bản chất khung GT | Rà soát trùng ảnh (SHA-256 + dHash≤4) & Quy ước |
|---|---:|---:|---|---|
| **PlantDoc** *(Singh et al., CoDS-COMAD 2020)* | 1990 / 352 / 236 | 27 | **Lá nguyên** (median 6,71% diện tích ảnh, 3,45 khung/ảnh) | Phát hiện **10 ảnh trùng byte SHA-256** giữa `train ↔ test` (14 ảnh test `dHash≤4`, ~5,9% tập test), 1 SHA-256 `train↔val`, 1 SHA-256 `val↔test`. **Quy ước:** Giữ nguyên split gốc khi train để so sánh công bằng với bài báo trước; lưu danh sách 10 cặp trùng tại `duplicates_train_test.csv`; `eval.py` tự động báo cáo song song **Official Test** (236 ảnh) và **Clean Test** (đã loại 10 ảnh trùng SHA-256 với `train`). |
| **TomatoVillage (Variant-c)** *(Gehlot et al., Springer 2023)* | 1250 / 268 / 268 | 6 | **Hỗn hợp vết bệnh & lá chét nhỏ bị bệnh** (median 0,69% ảnh, 11,83 khung/ảnh; đã bỏ `_aug*`) | **0 ảnh trùng SHA-256** (`dHash≤4`: 7/7/6). Do khung nghiêng về vết bệnh/vùng nhỏ (khác lá nguyên của PlantDoc), **bắt buộc báo cáo tách riêng** bài toán. |
| **CoffeeLeaf-CO (DECAFIA v2.1.0)** *(Rosas Ruiz et al., Zenodo 2026; CC-BY-4.0)* | 1577 / 382 / 356 | 3 | **Vết bệnh** (median 0,34% ảnh, 5,53 khung/ảnh; có ảnh lá khỏe làm nền âm) | **0 ảnh trùng SHA-256** (`dHash≤4`: 4/5/2). Báo cáo tách riêng bài toán *"tìm vết bệnh $\rightarrow$ phân loại"*. Đã xác minh: `10.5281/zenodo.19931903` là Concept DOI, còn `10.5281/zenodo.24691602` là Version DOI của bản `v2.1.0` (xem `literature.md`). |
| **FieldPlant** *(IEEE Access 2023)* | — | — | Tùy chọn (đang tắt `ENABLE_FIELDPLANT=False`) | Cần `ROBOFLOW_API_KEY` (không ghi vào code/log/commit). |

## 3. Thước đo Đánh giá (Metrics) & Giao thức Công bằng
### Metrics chính (Primary)
- **COCO `mAP@50`** (tính bằng `pycocotools`, `topk_per_box = 1`, `conf = 0.001`, `iou = 0.60`, `max_det = 100` đồng nhất cho cả 1-Stage và 2-Stage).
- **Kiểm định thống kê:** **Paired Image-Level Bootstrap trên `mAP@50`** (`B = 2000` khi train thật; `B = 200` khi smoke test) — báo cáo `ΔmAP@50 (pp)`, khoảng tin cậy `95% CI`, `p-value` hai phía và `P(2-Stage > 1-Stage)` (tôn trọng tương quan giữa các khung cùng ảnh và tính đủ dương tính giả FP).
- **Chạy nhiều random seeds:** Tối thiểu **3 seeds** (`[42, 123, 2026]`) ở vòng khóa cấu hình, báo cáo **`mean ± std`**.

### Metrics phụ (Secondary & Diagnostic)
- **COCO `mAP@50:95`** và **`Agnostic AP@50`** (chất lượng định vị độc lập lớp).
- **Error Decomposition (tại `op_conf_thr = 0.20`, `IoU ≥ 0.50`):** `Loc Recall@50`, `Matched-Box Top-1 Acc`, `Matched-Box Macro-F1`, `E2E F1`, `E2E GT Correct Rate`.
- **Image-Level Classification Ablation (ảnh đơn bệnh):** `Top-1 Acc`, `Macro-F1`, và `Image-Level McNemar p-value` (mỗi ảnh là 1 mẫu độc lập) giữa Whole-Image vs 2-Stage vs Oracle GT.
- **Chi phí tính toán & Tốc độ (đo đồng nhất):**
  - **Params (M)** và **GFLOPs theo số khung mỗi ảnh $K$** (`FlopCounterMode`, quy ước 2×MACs): $\text{GFLOPs}_{\text{2-stage}}(K) = F_{\text{Stage1}} + K \cdot F_{\text{Stage2}}$, báo cáo tại `Avg K (Op)`, `P95 K (Op)`, `Eval K`, và điểm hòa vốn $K^*$ so với `YOLO12s`.
  - **Latency (`ms/img`):** Loại trừ I/O đọc đĩa (`cv2.imread`) cho cả 1-Stage và 2-Stage, warmup đầy đủ cả 2 mạng, báo cáo cả tốc độ vận hành (`op@0.20`) và tốc độ đánh giá (`eval@0.001`).

## 4. Danh sách Baseline & Biến thể Công bằng
| ID | Cấu hình | Vai trò đối chứng | Trạng thái code |
|---|---|---|---|
| **A** | 1-Stage `YOLO12n` (~2.6M, ~7.4 GFLOPs) | Baseline nhẹ | Đã cài đặt |
| **B** | 1-Stage `YOLO12s` (~9.3M, ~23.2 GFLOPs) | **Capacity Control** (nhiều tham số hơn 2-Stage ~6.6M; hòa vốn GFLOPs tại $K^* \approx 20.6$) | Đã cài đặt |
| **C** | 2-Stage: `YOLO12n` 1-class $\rightarrow$ `EfficientNet-B0` (train Stage 2 trên GT crops) | Mô hình đề xuất cơ bản | Đã cài đặt |
| **W** | `EfficientNet-B0` Whole-Image (không có Stage 1) | Ablation kiểm chứng H2 (đóng góp loại nhiễu nền của Stage 1) | Đã cài đặt |
| **E** | Oracle Upper Bound (`GT Box` $\rightarrow$ `Stage 2`) | Trần trên phân tách lỗi định vị vs lỗi phân loại | Đã cài đặt |
| **C2** | Như C nhưng train Stage 2 trên khung dự đoán Stage 1 | Cải tiến khắc phục train-test crop mismatch | Chưa cài đặt |
| **D** | Stage 1 theo họ cây + mask lớp ngoài họ | Kiểm chứng H3 | Chưa cài đặt |

## 5. Ràng buộc Tài nguyên & Quy trình trên Google Colab
- **Phần cứng:** GPU Tesla T4 (15 GB VRAM), `det_batch = 16`, `cls_batch = 64`, `workers = 2`.
- **Ngân sách:** Không vượt quá **40 Compute Units** trong một đợt; luôn ước tính thời gian/units và chờ người dùng duyệt trước khi chạy thật.
- **Khóa tập `test`:** `EVAL_TEST = False` trong toàn bộ giai đoạn sàng lọc 1 seed & cải tiến; chỉ mở `EVAL_TEST = True` sau khi khóa cấu hình và chạy đa seed (3–5 seeds).
- **Lưu trữ & Tái lập:** Thư viện ghim cố định (`ultralytics==8.4.237`, `timm==1.0.32`, `pycocotools==2.0.11`). Code, docs, log và checkpoint lưu trên Google Drive + Git; hỗ trợ `RESUME = True` sau mỗi model và `SMOKE_TEST = True` (1 epoch).

## 6. Tiêu chí Quyết định (Decision Criteria)
- **"Có đóng góp":** Cấu hình 2-Stage (`C` hoặc cải tiến công bằng) vượt `B` (`YOLO12s`) **$\ge 3$ điểm `mAP@50`**, khoảng tin cậy 95% của hiệu số (`Paired Image Bootstrap`) **không chứa 0**, trên ít nhất **2 bộ dữ liệu**, và không kém rõ rệt ở bộ còn lại.

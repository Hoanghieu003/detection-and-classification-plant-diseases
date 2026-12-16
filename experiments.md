# Nhật ký Thực nghiệm (Experiments Log)

> **Quy tắc:** Tuyệt đối không xóa log cũ. Mọi lần chạy (kể cả thất bại hay smoke test) đều phải ghi rõ Run ID, ngày giờ, Git commit hash, giả thuyết, biến thể, seed, kết quả trên tập `val` (`mean ± std` khi đa seed), chi phí (Params / GFLOPs / Thời gian) và nhận xét.
> **Lưu ý PlantDoc Data Leakage:** Phát hiện **10 ảnh trùng byte SHA-256** giữa `train ↔ test` (14 ảnh test `dHash≤4`) từ split gốc GitHub, đã lưu chi tiết tại [duplicates_train_test.csv](file:///content/drive/MyDrive/two_stage_benchmark/duplicates_train_test.csv). Giữ nguyên split gốc khi train; khi mở khóa `EVAL_TEST=True`, `src/eval.py` tự động báo cáo song song **Official Test** và **Clean Test** (loại 10 ảnh trùng).

## Bảng Theo dõi Thực nghiệm Chuẩn hóa

| Run ID | Ngày giờ | Commit | Giả thuyết | Biến thể / Nội dung | Seed | Val Metric (`mean ± std`) | Chi phí (Params / GFLOPs / Thời gian) | Kết luận & Ghi chú |
|---|---|---|---|---|---:|---|---|---|
| `RUN-0001` | 2026-12-14 | `068f239` *(pre-git)* | — | Chuẩn bị 3 bộ dữ liệu PlantDoc, TomatoVillage (bỏ `_aug*`), CoffeeLeafCO trên T4 | 42 | N/A *(chuẩn bị dữ liệu)* | T4, ~3 phút | **Xong.** Cần kiểm tra trùng ảnh bằng perceptual hash. |
| `RUN-0002` | 2026-12-14 | `068f239` *(pre-git)* | H1 | PlantDoc — train Baseline `A` (YOLO12n, 30 ep) | 42 | Bị ngắt ở epoch 11/30 *(chưa có kết quả)* | 2.59M params / ~8 phút trước khi ngắt | **Thất bại (ngắt runtime).** Thúc đẩy bổ sung lưu Google Drive + `RESUME=True` + `SMOKE_TEST`. |
| `RUN-0003` | 2026-12-14 12:48–13:02 | `068f239` *(uncommitted)* | H0 | Sửa đủ 8 mục Mục 4 (`topk=1`, `conf=0.001`, đo tốc độ loại I/O đĩa, Paired Image Bootstrap mAP@50, GFLOPs theo $K$, Drive+RESUME+SMOKE, ghim `ultralytics==8.4.237` & `timm==1.0.32`, xoá output cũ) + `SMOKE_TEST` 2 ep (3 bộ, 12% train, 48 ảnh) | 42 | *(Smoke test 2 ep — chỉ kiểm tra pipeline, không dùng làm kết quả khoa học)* | A: 2.58M / 7.38 GFLOPs; B: 9.26M / 23.20 GFLOPs; C: 6.61M / `7.36 + K×0.77` GFLOPs ($K^*\approx 20.6$); ~12 phút tổng 3 bộ trên T4 | **Đạt smoke test.** Bootstrap khớp `COCOeval` (`<1e-5`); xác minh `RESUME=True` nạp lại tức thì từ `smoke_test/reports/`. |
| `RUN-0004` | 2026-12-14 13:21–13:24 | `068f239` *(uncommitted)* | H0 | Kiểm tra trùng ảnh SHA-256 + 64-bit dHash (`Hamming≤4`) & kiểm tra trực quan khung GT TomatoVillage | — | N/A *(audit dữ liệu)* | CPU ~60s | **Phát hiện quan trọng:** (1) **PlantDoc** có **10 ảnh trùng SHA-256 `train↔test`** (`dHash≤4`: 14/236 test imgs ≈ 5.9%; `train↔val`: 1 SHA-256 / 17 `dHash≤4`; `val↔test`: 1 SHA-256) $\rightarrow$ lưu `duplicates_train_test.csv`, giữ split gốc khi train và báo cáo song song Official/Clean Test. (2) **TomatoVillage**: 0 SHA-256 trùng; khung GT là **hỗn hợp vết bệnh & lá chét nhỏ** (median 0.69% ảnh, 11.83 khung/ảnh; xem `smoke_test/reports/tomatovillage_gt_boxes_audit.png`). (3) **CoffeeLeafCO**: 0 SHA-256 trùng (`dHash≤4`: 4/5/2), khung là vết bệnh (median 0.34%). |
| `RUN-0005` | 2026-12-14 13:24–13:45 | `8f59eb1` *(snapshot)* | H0 | Thêm cờ `EVAL_TEST=False` (khóa tập `test`), auto-symlink `.md`/`.agent`, sửa bug `ultralytics 8.4.237` gọi `train(resume=True)` trên checkpoint `epoch=-1` fallback sang `coco8.yaml`; `SMOKE_TEST` 1 ep trên `val` (3 bộ, 48 ảnh `val`) | 42 | *(Smoke test 1 ep trên VAL — khóa TEST)* PlantDoc: A=0.11%, B=0.74%, C=1.19% mAP@50; TomatoVillage: A=0.57%, B=0.29%, C=1.24%; CoffeeLeafCO: A=10.14%, B=0.33%, C=0.53% | T4, ~3 phút/bộ (~10 phút tổng 3 bộ + plots) | **Đạt.** Toàn bộ cell xanh, không chạm `test`, kết quả lưu `smoke_test/reports/*_val.{json,csv,png}`. |
| `RUN-0006` | 2026-12-14 14:53–15:15 | `8b0eedf` | H0 | Tách toàn bộ code lõi khỏi notebook sang 8 module độc lập trong `src/` (`__init__.py`, `config.py`, `dataset.py`, `model.py`, `train.py`, `eval.py`, `multi_seed.py`, `error_analysis.py`); bổ sung báo cáo song song **Official Test / Clean Test** trong `src/eval.py` (đọc `duplicates_train_test.csv`, giữ nguyên split gốc lúc train); rút gọn `Custom-Pipeline-Detection-Classification.ipynb` còn 20.6 KB; kiểm thử CPU + chạy xanh toàn bộ notebook trên `SMOKE_TEST=True, EVAL_TEST=False, RESUME=True` | 42 | *(CPU verification + Notebook RESUME trên VAL — không train lại)* Khớp 100% split 3 bộ (`PlantDoc` 1990/352/236 với đúng 10 SHA-256 `train↔test` → lọc Clean Test `236→226`; `TomatoVillage` 1250/268/268 với 0 SHA-256; `CoffeeLeafCO` 1577/382/356 với 0 SHA-256); `py_compile` 8/8 đạt; Bootstrap khớp `COCOeval` `<1e-5` cho cả Official & Clean Test | CPU runtime (~10 phút tải/chuẩn hóa lại 3 bộ dữ liệu + kiểm thử đơn vị + tổng hợp 4 bảng & 3 biểu đồ) | **Đạt.** Sẵn sàng chuyển sang runtime GPU T4 để chạy smoke test train 1 ep xác nhận trên T4 hoặc báo ước tính units xin duyệt chạy PlantDoc 1 seed (trên `val`). |
| `RUN-0007` | 2026-12-15 15:58–16:02 | `0a0ab38` | H0 | Xác minh end-to-end luồng train/eval của `src/` trên GPU Tesla T4 (`SMOKE_TEST=True`, `EVAL_TEST=False`, `resume=False`, 1 ep, `det_fraction=0.12`, 48 ảnh `val`, `B=200`) trên **PlantDoc** | 42 | *(Smoke test 1 ep trên VAL — khóa TEST)* PlantDoc: `A (YOLO12n)`=0.11%, `B (YOLO12s)`=0.74%, `C (2-Stage)`=1.19% mAP@50; Oracle GT Acc=4.93%; Whole-Image Acc=10.42% — **khớp chính xác 100% với `RUN-0005` trước khi tách `src/`** | T4 (PyTorch 2.14.1+cu130): A=2.59M / 7.40 GFLOPs (33.8s ep1), B=9.26M / 23.23 GFLOPs (21.4s ep1), C=6.63M / `7.36 + K×0.77` GFLOPs ($K^*=20.6$, S1 18.4s ep1); tổng ~4 phút trên T4 | **Đạt.** Pipeline `src/` train/eval & lưu checkpoint Google Drive hoạt động ổn định trên T4. Ghi nhận thêm: Zenodo trả `403 Forbidden` khi tải tự động `CoffeeLeaf-CO_v2.1.0_data.zip` từ IP Colab (không ảnh hưởng vòng Baseline PlantDoc; cần cache file zip lên Drive cho vòng CoffeeLeafCO). Chờ người dùng duyệt ước tính thời gian/units cho Full Run PlantDoc 1 seed (`val`). |
| `RUN-0008` | 2026-12-16 02:32–04:40 UTC *(resume cuối 04:06–04:40 UTC)* | `42e246f` | H1, H2 | **Baseline đầy đủ đầu tiên trên PlantDoc (VAL ONLY — khóa TEST):** `SMOKE_TEST=False`, `EVAL_TEST=False`, `RESUME=True`, 30 ep detector (`det_imgsz=640`, `det_batch=16`), 25 ep classifier (`cls_imgsz=224`, `cls_batch=64` / Whole-Image `32`, `lr=5e-4`, `pad_ratio=0.08`), `topk_per_box=1`, `conf=0.001`, `iou=0.60`, `max_det=100`, `op_conf_thr=0.20`, `best_alpha_val=0.5`, Paired Image Bootstrap `B=2000` trên `N=352` ảnh `val` (1292 GT boxes) | 42 | **VAL End-to-End mAP@50:** `A (YOLO12n)` = **53.08%** `[49.8, 59.1]`, `B (YOLO12s)` = **55.88%** `[52.1, 61.6]`, `C (2-Stage)` = **48.66%** `[45.2, 54.3]` (Δ vs A = **−4.42 pp**, 95% CI `[−8.61, −0.67]`, `p=0.020`; Δ vs B = **−7.22 pp**, 95% CI `[−10.84, −3.33]`, `p=0.001`). `Agn.AP@50`: C=**72.38%** > B=70.11% > A=68.90%; `Loc.Rec@50`: C=**77.71%** > A=71.98% > B=71.36%; `Matched Macro-F1`: B=**75.20%** > A=72.59% > C=68.05%; `Oracle GT Crops (n=1288)`: Acc=70.42%, Macro-F1=66.37%. **Image-Level (`n=350`):** `W`=66.00% Acc (64.28% F1) vs `C`=**70.86%** Acc (69.13% F1, +4.86 pp Acc, McNemar `p=0.093`, 54 vs 37) vs `Oracle GT`=72.86% Acc (71.58% F1). | T4 (`PyTorch 2.14.1+cu130`, `ultralytics==8.4.237`, `timm==1.0.32`): A=2.59M / 7.40 GFLOPs / 16.2ms Op (767s train); B=9.26M / 23.23 GFLOPs / 16.5ms Op (1373s train); C=6.63M / `7.36 + K×0.769` = 11.01 GFLOPs@Op (`K=4.73`, `K*=20.62`) / 45.5ms Op, 137.3ms Eval (S1 1420s + S2 ~1351s); W=4.04M (934s train); Eval+Bootstrap 254s. Tổng ~101.7 phút (phiên resume cuối: 34.14 phút). | **STOP TRIGGER #1 — Đã hoàn thành Baseline đầu tiên trên PlantDoc `val`.** Phát hiện khoa học rõ nét: (1) **H1 bị bác bỏ trên baseline C tại PlantDoc `val`**: Dù Stage 1 định vị tốt hơn 1-Stage (`+5.73/+6.35 pp Loc.Rec@50`, `+3.48/+2.27 pp Agn.AP@50`), Stage 2 `EfficientNet-B0` cắt lá đơn lẻ mất ngữ cảnh toàn ảnh nên phân loại kém hơn YOLO 1-Stage (ngay cả **Oracle GT Crops** chỉ đạt 70.42% Acc / 66.37% F1 vs YOLO12s `Matched Acc 80.37% / F1 75.20%`) và `E2E F1` giảm mạnh (`41.50%` vs `54.25%`). (2) **H2 có xu hướng dương (+4.86 pp Acc / +4.85 pp F1)** trên ảnh đơn bệnh nhưng chưa đạt ý nghĩa thống kê ở `α=0.05` (`p=0.093`). **Dừng lại ngay, chưa chạy bộ khác — chuyển `reviewer-2` thẩm định.** |

### Chi tiết Kết quả `RUN-0008` — PlantDoc Full Baseline (`VAL ONLY`, `seed = 42`, commit `42e246f`)

- **Artifact lưu bền vững:** [PlantDoc_results_val.json](file:///content/drive/MyDrive/two_stage_benchmark/full_run/reports/PlantDoc_results_val.json), [summary_e2e_detection_val.csv](file:///content/drive/MyDrive/two_stage_benchmark/full_run/reports/summary_e2e_detection_val.csv), [summary_gflops_by_boxes_val.csv](file:///content/drive/MyDrive/two_stage_benchmark/full_run/reports/summary_gflops_by_boxes_val.csv), [summary_paired_bootstrap_map50_val.csv](file:///content/drive/MyDrive/two_stage_benchmark/full_run/reports/summary_paired_bootstrap_map50_val.csv), [summary_stage1_cls_contribution_val.csv](file:///content/drive/MyDrive/two_stage_benchmark/full_run/reports/summary_stage1_cls_contribution_val.csv) và 3 biểu đồ 300 DPI trong `full_run/reports/`.

#### Bảng 1 — So sánh End-to-End trên PlantDoc `val` (`N = 352` ảnh, 1.292 GT boxes; `topk = 1`, `conf = 0.001`, `best_alpha_val = 0.5`)

| Model | Params (M) | GFLOPs (Op) | Boxes/Img (Op) | Lat Op / Eval (ms) | mAP@50 (%) [95% CI] | mAP@50:95 (%) | Agn.AP@50 (%) | Loc.Rec@50 (%) | Matched Acc (%) | Matched Macro-F1 (%) | E2E GT Correct (%) | E2E F1 (%) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **A: 1-Stage YOLO12n** | 2.59 | 7.40 | 4.51 | 16.2 / 17.0 | 53.08 `[49.8, 59.1]` | 37.22 | 68.90 | 71.98 | 78.71 | 72.59 | 56.66 | 52.41 |
| **B: 1-Stage YOLO12s** | 9.26 | 23.23 | 4.26 | 16.5 / 17.1 | **55.88** `[52.1, 61.6]` | **39.26** | 70.11 | 71.36 | **80.37** | **75.20** | **57.35** | **54.25** |
| **C: 2-Stage (YOLO12n + EffNet-B0)** | 6.63 | 11.01 *(P95: 19.25; Eval: 36.19)* | 4.73 *(P95: 15.45)* | 45.5 / 137.3 | 48.66 `[45.2, 54.3]` | 34.06 | **72.38** | **77.71** | 71.41 | 68.05 | 55.50 | 41.50 |
| **E: Oracle Upper Bound (GT Crops → Stage 2)** | — | — | — | — | — | — | — | — | 70.42 *(n=1288)* | 66.37 *(n=1288)* | — | — |

#### Bảng 2 — Kiểm định Paired Image-Level Bootstrap trên `mAP@50` (`B = 2000`, `N = 352` ảnh `val`)

| So sánh | Δ mAP@50 (pp) | 95% CI (pp) | Bootstrap p-value (2 phía) | P(2-Stage > 1-Stage) |
|---|---:|---|---:|---:|
| `C (2-Stage)` vs `A (1-Stage YOLO12n)` | **−4.42** | `[−8.61, −0.67]` | `0.01999` | 0.9% |
| `C (2-Stage)` vs `B (1-Stage YOLO12s)` | **−7.22** | `[−10.84, −3.33]` | `0.0009995` | 0.0% |

#### Bảng 3 — Đóng góp Stage 1 cho Phân loại Ảnh Đơn Bệnh (`N = 350` ảnh `val`, kiểm chứng H2)

| Cấu hình | Top-1 Acc (%) | Macro-F1 (%) | So với Whole-Image | Image-level McNemar (`W` vs `C`) |
|---|---:|---:|---|---|
| **W: Whole-Image (`EfficientNet-B0`, no Stage 1)** | 66.00 | 64.28 | Baseline | — |
| **C: 2-Stage (`Stage 1 + Stage 2`)** | 70.86 | 69.13 | `+4.86 pp Acc` / `+4.85 pp F1` | `p = 0.09295` (`2S wins = 54`, `Whole wins = 37`) |
| **E: Oracle Upper Bound (`GT Crops`)** | 72.86 | 71.58 | `+6.86 pp Acc` / `+7.30 pp F1` | — |

#### Bảng 4 — Chi tiết Thời gian Huấn luyện & Đánh giá (`RUN-0008`, Tesla T4)

| Giai đoạn | Số epoch | Thời gian (s / phút) | Ghi chú |
|---|---:|---:|---|
| `1stage_yolo12n` (`A`) | 30 | `767.3s` (~12.8 phút) | Hoàn tất 02:45 UTC (`.done.json`) |
| `1stage_yolo12s` (`B`) | 30 | `1373.1s` (~22.9 phút) | Hoàn tất 03:08 UTC (`.done.json`) |
| `stage1_1class_yolo12n` (Stage 1) | 30 | `1419.8s` (~23.7 phút) | Ep 1–13 (`328.1s`) + resume ep 14–30 (`1091.7s`), hoàn tất 03:54 UTC |
| `stage2_cls` (`EfficientNet-B0`) | 25 | `~1351s` (~22.5 phút) | Ep 1–6 phiên trước (~490s) + resume ep 7–25 (`861.1s`) |
| `whole_image_cls` (`EfficientNet-B0`) | 25 | `933.7s` (~15.6 phút) | 1.975 ảnh train / 350 ảnh val |
| Đánh giá `val` (`alpha`, latency, `B=2000` bootstrap, CSV/plots) | — | `253.7s` (~4.2 phút) | Khóa tập `test` (`EVAL_TEST=False`) |
| **Tổng cộng** | — | **~101.7 phút** *(phiên resume cuối: 34.14 phút)* | `GFLOPs` hòa vốn vs `YOLO12s`: **$K^* = 20.62$ khung/ảnh** |

## Checklist tiếp tục phiên sau (Next Session Handoff)

> **Trạng thái hiện tại (2026-12-16 04:40 UTC):** Đã hoàn thành **Baseline đầy đủ đầu tiên trên PlantDoc (`RUN-0008`, `seed = 42`, `VAL ONLY`)** và **DỪNG TẠI STOP TRIGGER #1** theo `AGENTS.md`. Tập `test` vẫn đang **KHÓA** (`EVAL_TEST = False`). Chưa chạy TomatoVillage/CoffeeLeafCO và chưa chỉnh sửa kiến trúc.

1. **~~Khởi động lại phiên mới trên GPU Tesla T4 & Smoke test 1 epoch (`src/`):~~ *(Đã xong 2026-12-15 — `RUN-0007`)***
   - Đã chạy `RUN-0007` trên Tesla T4 (`PyTorch 2.14.1+cu130`, `ultralytics==8.4.237`, `timm==1.0.32`), xác nhận luồng train/eval/checkpoint Drive hoạt động ổn định và khớp 100% số liệu `val` smoke (`A=0.11%`, `B=0.74%`, `C=1.19%`).
2. **~~Xác minh tài liệu & siêu dữ liệu dataset (không tốn GPU):~~ *(Đã xong 2026-12-15)***
   - Đã đối chiếu qua DataCite/Crossref/GitHub: `10.5281/zenodo.19931903` là Concept DOI và `10.5281/zenodo.24691602` là Version DOI của bản `v2.1.0` (CC-BY-4.0); đã cập nhật bảng trích dẫn, DOI và giấy phép chuẩn cho cả 3 bộ vào `literature.md` và xóa file trùng cũ `EXPERIMENTS.md`.
3. **~~Chạy Baseline đầy đủ đầu tiên: PlantDoc 1 seed trên tập `val`:~~ *(Đã xong 2026-12-16 — `RUN-0008`)***
   - Đã hoàn tất 5 cấu hình (`A`, `B`, `C`, `W`, `E`) và đánh giá `val` (`B = 2000` bootstrap) tại `full_run/reports/PlantDoc_results_val.json`.
   - **STOP TRIGGER #1 (`AGENTS.md`) — HÀNH ĐỘNG NGAY:** Ngắt GPU để tiết kiệm Compute Units và kích hoạt skill **`reviewer-2`** phản biện kết quả `RUN-0008` (đặc biệt: nguyên nhân `C` thua `A/B` trên PlantDoc dù `Agn.AP@50` & `Loc.Rec@50` cao hơn, khoảng cách giữa `Oracle GT Crops` vs `YOLO12s Matched Acc`, và hiện tượng tụt `E2E F1`).
4. **Mở rộng & Cải tiến (chỉ chạy sau khi qua phản biện `reviewer-2`):**
   - Chạy `src/error_analysis.py` trên `PlantDoc val` (không cần GPU nặng) để trích Top-20 lỗi nặng nhất, tỷ lệ nhầm chéo loài, và phân tích FP/calibration của 2-Stage.
   - Chạy 1 seed trên `val` cho **TomatoVillage** và **CoffeeLeafCO** (báo cáo tách riêng vì khung GT là vết bệnh/lá chét nhỏ; dùng file zip `CoffeeLeaf-CO_v2.1.0_data.zip` lưu sẵn trên Drive nếu Zenodo tiếp tục 403).
   - Thiết kế & đăng ký giả thuyết cho các vòng cải tiến công bằng (`C2`, `D`, score calibration / context crop / backbone đối chứng).
   - Khóa cấu hình cuối → chạy **3–5 seeds** (`src/multi_seed.py`, `mean ± std`) → xin duyệt mở khóa `EVAL_TEST = True` để xuất kết quả cuối song song **Official Test** và **Clean Test**.

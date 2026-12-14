# Nhật ký thí nghiệm

| Ngày | Việc | Kết quả | Trạng thái |
|------|------|---------|------------|
| 2026-12-14 | Chuẩn bị PlantDoc, TomatoVillage, CoffeeLeafCO (T4) | Chạy xong | Cần kiểm tra trùng ảnh |
| 2026-12-14 | PlantDoc, train A (YOLO12n) | Bị ngắt giữa chừng | Chưa có kết quả |
| 2026-12-14 | Sửa đủ 8 mục Mục 4 (`topk_per_box=1`, `conf=0.001` đồng nhất, đo tốc độ giống nhau loại I/O đĩa, Paired Image-Level Bootstrap mAP@50, GFLOPs theo số khung $K$, lưu Google Drive + `RESUME` + `SMOKE_TEST`, ghim `ultralytics==8.4.237` & `timm==1.0.32`, xoá output cũ) & chạy thử `SMOKE_TEST` 2 epoch trên T4 (3 bộ) | Xong 3/3 bộ, lưu tại `/content/drive/MyDrive/two_stage_benchmark/smoke_test/reports/`; bootstrap khớp `COCOeval` (`<1e-5`); GFLOPs 2-Stage = `7.36 + K × 0.77`, điểm hòa vốn `K* ≈ 20.6` khung/ảnh so với YOLO12s (`23.2` GFLOPs); xác minh `RESUME=True` nạp lại tức thì | Đạt smoke test (không phải kết quả train thật) |
| 2026-12-14 | Kiểm tra trùng ảnh bằng SHA-256 + dHash (`Hamming <= 4`) & kiểm tra trực quan khung TomatoVillage | **PlantDoc:** 10 ảnh trùng SHA-256 `train↔test` (14 ảnh test `dHash<=4`, ~5.9% tập test), 1 SHA-256 `train↔val` (17 ảnh val `dHash<=4`), 1 SHA-256 `val↔test`. **TomatoVillage:** 0 SHA-256 trùng (`dHash<=4`: 7/7/6 ảnh); khung GT là **hỗn hợp vết bệnh & lá chét bị bệnh, nghiêng về vết bệnh/vùng nhỏ** (median 0.69% diện tích ảnh, 11.83 khung/ảnh; ảnh kiểm tra lưu tại `smoke_test/reports/tomatovillage_gt_boxes_audit.png`). **CoffeeLeafCO:** 0 SHA-256 trùng (`dHash<=4`: 4/5/2 ảnh), khung là vết bệnh (median 0.34%, 5.53 khung/ảnh). | Cần người dùng quyết định xử lý trùng ảnh PlantDoc trước khi train thật |
| 2026-12-14 | Thêm cờ `EVAL_TEST=False` (khóa tập `test`, chỉ đánh giá `val`), auto-symlink 3 file `.md` từ Drive về `/content/`, sửa lỗi Ultralytics `train(resume=True)` fallback `coco8` khi `epoch=-1`, chạy `SMOKE_TEST` 1 epoch (`EVAL_TEST=False`) trên T4 (3 bộ + tổng hợp) | Xong 3/3 bộ + cell tổng hợp (tất cả cell xanh), kết quả lưu riêng `*_val.json` / `*_val.csv` / `*_val.png` trên Drive | Hoàn tất chuẩn bị Mục 4–5, sẵn sàng cho bước PlantDoc 1 seed (val) |

## Bước tiếp theo
1. **Quyết định xử lý dữ liệu trước khi train thật:**
   - **PlantDoc:** Có 10 ảnh trùng byte (SHA-256) và 14 ảnh gần trùng (`dHash<=4`) giữa `train` và `test` (cùng 1 SHA-256 / 17 `dHash<=4` giữa `train` và `val`) từ bộ gốc GitHub. Chọn: (a) giữ nguyên split gốc để so sánh với bài báo khác và báo cáo rõ số trùng, hay (b) khử trùng ảnh giữa các split trước khi train.
   - **TomatoVillage (variant-c):** Ghi nhận khung GT là hỗn hợp vết bệnh/lá chét nhỏ (không phải toàn bộ lá như PlantDoc) để báo cáo tách riêng đúng theo Mục 3 `RESEARCH_PLAN.md`.
2. **Xác minh trích dẫn, DOI, giấy phép** của 3 bộ dữ liệu (đặc biệt kiểm tra sự khác biệt giữa DOI `zenodo.19931903` và link tải `records/24691602` của CoffeeLeaf-CO).
3. **Báo ước tính thời gian và Compute Units trên T4**, chờ người dùng đồng ý rồi chạy **PlantDoc 1 seed trên tập `val` (`SMOKE_TEST=False, EVAL_TEST=False`)** — dừng lại báo cáo trước khi mở rộng sang 2 bộ còn lại.

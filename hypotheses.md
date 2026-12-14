# Sổ Theo dõi Giả thuyết Nghiên cứu (Hypotheses Log)

> **Quy tắc bắt buộc (theo `AGENTS.md`):** Mọi thực nghiệm mới **PHẢI** được đăng ký giả thuyết vào bảng dưới đây **TRƯỚC** khi chạy. Sau khi có kết quả trên tập `val`, cập nhật trạng thái (`Xác nhận` / `Bác bỏ`) và phân tích nguyên nhân nếu sai.

## Mẫu chuẩn
| ID giả thuyết | Thay đổi đề xuất | Kỳ vọng cải thiện metric nào, trên nhóm mẫu nào, vì sao | Trạng thái | Phân tích nguyên nhân nếu sai |
|---|---|---|---|---|
| `[H-ID]` | `[Mô tả thay đổi kiến trúc / dữ liệu / huấn luyện]` | `[Metric mục tiêu + nhóm mẫu/lớp + cơ chế kỳ vọng]` | `Đang chờ / Xác nhận / Bác bỏ` | `[Nguyên nhân định lượng/định tính từ error analysis]` |

## Danh sách Giả thuyết Hiện tại

| ID giả thuyết | Thay đổi đề xuất | Kỳ vọng cải thiện metric nào, trên nhóm mẫu nào, vì sao | Trạng thái | Phân tích nguyên nhân nếu sai |
|---|---|---|---|---|
| **H0** | Chuẩn hóa giao thức đánh giá công bằng (`topk_per_box=1`, `conf=0.001`, đo tốc độ loại I/O đĩa, Paired Image Bootstrap mAP@50, GFLOPs theo $K$, khóa `EVAL_TEST=False`) và tách module `src/*.py` | Không nhằm tăng điểm; kỳ vọng toàn bộ pipeline chạy xanh trên T4 (`SMOKE_TEST=True`, 1 epoch), bootstrap khớp `COCOeval` (`<1e-5`), resume nạp tức thì, và lưu đầy đủ log/checkpoint trên Drive. | **Xác nhận** *(smoke test)* | — |
| **H1** | Tách phát hiện 1 giai đoạn (`A`: YOLO12n, `B`: YOLO12s) thành 2 giai đoạn (`C`: Stage 1 YOLO12n 1-class định vị + Stage 2 EfficientNet-B0 phân loại crop) | Kỳ vọng `C` vượt `B` $\ge 3$ điểm `mAP@50` (95% CI không chứa 0) và tăng mạnh `Matched-Box Macro-F1` trên các bộ nhiều lớp/nhiễu nền mạnh (đặc biệt **PlantDoc** 27 lớp và các lớp bệnh hiếm/tương tự nhau), với chi phí GFLOPs tương đương khi $K \le K^* \approx 20.6$ khung/ảnh, vì Stage 1 tập trung học đặc trưng hình học chung của lá/vết bệnh còn Stage 2 nhận ảnh phóng đại `224×224` ít nền nhiễu. | **Đang chờ** *(chưa chạy full 30 ep)* | — |
| **H2** | Thêm Stage 1 cắt vùng lá/vết bệnh (`C`) trước bộ phân loại `EfficientNet-B0`, so với phân loại trực tiếp toàn ảnh (`W`: Whole-Image) | Kỳ vọng `C` vượt `W` rõ rệt về `Image-Level Acc` và `Macro-F1` (Image-level McNemar $p < 0.05$) trên ảnh đơn bệnh có nhiều nhiễu nền (đặc biệt ảnh thực địa có đất/lá khác/tay người), vì cắt vùng loại bỏ nền gây nhiễu. | **Đang chờ** *(chưa chạy full 25 ep)* | — |
| **H3** | Biến thể `D`: Stage 1 dự đoán **họ/loài cây** thay vì 1 lớp chung, sau đó che (mask) xác suất các lớp bệnh không thuộc loài cây đó ở Stage 2 | Kỳ vọng giảm nhầm lẫn chéo loài (cross-species confusion) trên **PlantDoc** (13 loài, 27 lớp), tăng `mAP@50` và `Matched-Box Macro-F1` so với `C`, vì ràng buộc không gian lớp hợp lệ theo loài cây. | **Đang chờ** *(chưa cài đặt)* | — |
| **H-C2** | Biến thể `C2`: Huấn luyện Stage 2 bằng crop cắt từ **box dự đoán của Stage 1** (kết hợp/thay thế GT crops) | Kỳ vọng thu hẹp khoảng cách `Oracle GT` vs `2-Stage End-to-End` trên `mAP@50` và `Matched-Box Macro-F1` ở các ảnh có box lệch nhẹ hoặc nhiều lá chồng lấp (**TomatoVillage**, **PlantDoc**), do giảm train-test distribution shift của khung cắt. | **Đang chờ** *(chưa cài đặt)* | — |

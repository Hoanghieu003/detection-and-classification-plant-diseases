# Hai giai đoạn có thật sự đóng góp không?

## 1. Câu hỏi
- H1: Hai giai đoạn hơn một giai đoạn có chi phí tính toán tương đương.
- H2: Cắt vùng bằng Stage 1 giúp phân loại hơn so với phân loại cả ảnh.
- H3 (chưa cài đặt): Thông tin họ cây từ Stage 1 giúp phân loại bệnh.

## 2. Cấu hình
| ID | Nội dung | Trong notebook |
|----|----------|----------------|
| A  | 1 giai đoạn YOLO12n | có |
| B  | 1 giai đoạn YOLO12s (đối chứng dung lượng) | có |
| C  | YOLO12n 1 lớp -> EfficientNet-B0 (train trên crop khung thật) | có |
| W  | EfficientNet-B0 phân loại cả ảnh (chỉ ảnh một loại bệnh) | có |
| E  | Khung thật -> EfficientNet-B0 (trần trên) | có |
| C2 | Như C, train Stage 2 trên khung dự đoán | chưa |
| D  | Stage 1 theo họ cây, che lớp không thuộc họ | chưa |

## 3. Dữ liệu (số ảnh train/val/test theo lần chạy đã lưu)
| Bộ | Ảnh | Lớp | Khung là | Ghi chú |
|----|-----|-----|----------|---------|
| PlantDoc | 1990/352/236 | 27 | lá | bộ chính |
| TomatoVillage (variant-c) | 1250/268/268 | 6 | cần kiểm tra: lá hay vết bệnh | đã bỏ file _aug |
| CoffeeLeaf-CO | 1577/382/356 | 3 | vết bệnh | có ảnh nền không khung |
| FieldPlant | - | - | - | tuỳ chọn, đang tắt |

- Bộ có khung là vết bệnh kiểm tra bài toán "tìm vết bệnh -> phân loại", không phải "tìm lá -> phân loại".
  Trong bài phải báo cáo tách riêng.
- Kiểm tra chống rò rỉ hiện chỉ so đường dẫn file. Cần thêm perceptual hash. Chưa được ghi "0% leakage".
- Đã xác minh trích dẫn, DOI, giấy phép của cả 3 bộ trong `literature.md` (`10.5281/zenodo.19931903` là
  Concept DOI, còn `10.5281/zenodo.24691602` là Version DOI của bản `v2.1.0` đang tải).
- Kiểm tra chéo dữ liệu: tuỳ chọn, chỉ giữa PlantDoc và TomatoVillage trên lớp chung.

## 4. PHẢI SỬA trước khi train thật
1. Công bằng mAP: 2 giai đoạn đang xuất tới 3 lớp mỗi khung (topk_per_box=3), còn YOLO predict
   chỉ 1 lớp mỗi khung. Đặt topk_per_box=1.
2. Ngưỡng conf khác nhau: 1 giai đoạn 0.001, Stage 1 0.01. Dùng cùng 0.001.
3. Đo tốc độ: 1 giai đoạn tính cả thời gian đọc ảnh, 2 giai đoạn thì không. Đo giống nhau.
4. Thống kê: McNemar trên từng khung coi các khung cùng ảnh là độc lập và bỏ qua dương tính giả.
   Thay bằng bootstrap ghép cặp theo ảnh trên mAP@50.
5. Lưu kết quả ra Drive (hiện ở /content, ngắt là mất), thêm chạy tiếp và SMOKE_TEST.
6. Ghim phiên bản thư viện (lần đã chạy: ultralytics 8.4.237, timm 1.0.32).
7. Xoá output cũ. Output ở cell TomatoVillage và CoffeeLeafCO là của notebook trước, không phải kết quả.
8. Chi phí: báo cáo GFLOPs theo số khung mỗi ảnh, không chỉ số tham số.

## 5. Tiêu chí quyết định (đề xuất, tôi duyệt trước khi xem test)
- "Có đóng góp": C hơn B >= 3 điểm mAP@50, khoảng tin cậy 95% không chứa 0, trên ít nhất 2 bộ,
  và không kém rõ rệt ở bộ còn lại.
- Sàng lọc 1 seed, xem val. Kết quả cuối 3-5 seed, mở test sau khi khoá cấu hình.
- Lưu ý: notebook hiện đánh giá test ngay trong cùng hàm huấn luyện. Cần cờ để chỉ đánh giá val
  khi còn đang cải tiến.

## 6. Thứ tự
1. Sửa mục 4, chạy thử trên T4.
2. PlantDoc 1 seed, xem val. Báo cáo rồi dừng.
3. Hai bộ còn lại, 1 seed. Phân tích lỗi.
4. Cải tiến (C2, D), tối đa 6 vòng. Cải tiến áp dụng được cho A/B thì áp dụng cả cho A/B.
5. Khoá cấu hình, chạy nhiều seed, mở test.

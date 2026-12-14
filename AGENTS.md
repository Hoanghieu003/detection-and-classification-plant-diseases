# Quy tắc cho agent

## Bối cảnh
- File làm việc chính: Custom-Pipeline-Detection-Classification.ipynb.
  plant_experiments_fixed.ipynb là bản cũ, không dùng nữa.
- Kế hoạch: RESEARCH_PLAN.md. Nhật ký: EXPERIMENTS.md. Đọc cả ba file trước khi làm.
- Chạy trên Google Colab. CBAM và Grad-CAM đã bỏ.

## Vòng lặp
1. Sửa trên một nhánh riêng, commit trước khi train.
2. Kiểm tra trên CPU (cú pháp, đường dẫn, mã đánh giá trên vài ảnh mẫu).
3. Chạy thử trên T4: 1 epoch, ít ảnh. Cần có cờ SMOKE_TEST (notebook hiện chưa có).
4. Lỗi thì đọc toàn bộ log, sửa nguyên nhân, chạy lại.
5. Báo thời gian và units ước tính, CHỜ tôi đồng ý rồi mới chạy thật.
6. Lưu trọng số, log, kết quả ra Google Drive sau MỖI model. Chạy lại thì bỏ qua model đã xong.
7. Xong thì tắt runtime và ghi vào EXPERIMENTS.md.

## Dừng và hỏi tôi khi
- Cùng một lỗi còn sau 3 lần sửa.
- Muốn đổi dữ liệu, cách chia, thước đo, siêu tham số hoặc kiến trúc.
- Kết quả bất thường.
- Đã dùng quá 40 units trong một đợt.

## Cấm
- Che lỗi (try/except rỗng, xoá bước đánh giá, bỏ assert, bỏ model bị lỗi).
- Dùng test để chọn model hoặc tham số.
- Sửa tay số liệu.
- Ghi API key vào code, log hoặc commit.
- Trích output cũ trong notebook làm kết quả.

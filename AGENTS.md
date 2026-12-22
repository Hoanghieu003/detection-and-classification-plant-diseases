# Quy tắc cho agent

## Bối cảnh

- File làm việc chính: `Custom-Pipeline-Detection-Classification.ipynb` (giao diện gọi module & trực quan hóa) và các module độc lập trong `src/` (`config.py`, `dataset.py`, `model.py`, `train.py`, `eval.py`, `multi_seed.py`, `error_analysis.py`). `plant_experiments_fixed.ipynb` là bản cũ, không dùng nữa.  
- Tài liệu bắt buộc đọc trước khi làm: `RESEARCH_PLAN.md`, `requirement.md`, `hypotheses.md`, `experiments.md`, `literature.md`.  
- Chạy trên Google Colab (Tesla T4). CBAM và Grad-CAM đã bỏ. Toàn bộ repo, tài liệu, code, log và checkpoint lưu bền vững trên Google Drive (`/content/drive/MyDrive/two_stage_benchmark`).

## Luật bất di bất dịch (BẮT BUỘC)

1. **KHÔNG tự ý thay đổi logic chia dữ liệu (`train/val/test split`) hoặc hàm tính metric** khi chưa có sự đồng ý của người dùng.  
2. **BẮT BUỘC ghi giả thuyết vào `hypotheses.md` TRƯỚC khi chạy bất kỳ thực nghiệm mới nào.**  
3. **Mọi kết quả chạy thử (kể cả thất bại)** phải được log đầy đủ vào `experiments.md` kèm: **Run ID, ngày giờ, Git commit hash, config/hyperparameters, kết quả trên tập `val`, thời gian chạy và nhận xét ngắn.**  
4. **Trước khi chạy thực nghiệm lớn, luôn rà soát nguy cơ data leakage** (kiểm tra trùng ảnh SHA-256 \+ dHash, khóa tập `test` bằng `EVAL_TEST = False`, đảm bảo không rò rỉ crop/augmentation giữa các split).

## Vòng lặp

1. Sửa trên một nhánh Git riêng, commit trước khi train (chỉ commit cục bộ; hỏi người dùng trước khi `git push`, tuyệt đối không force-push).  
2. Kiểm tra trên CPU (cú pháp `py_compile`, đường dẫn, mã đánh giá trên vài ảnh mẫu).  
3. Chạy thử trên T4: 1 epoch, ít ảnh (`SMOKE_TEST = True`, `EVAL_TEST = False`).  
4. Lỗi thì đọc toàn bộ log, sửa nguyên nhân, chạy lại.  
5. Báo thời gian và units ước tính, CHỜ người dùng đồng ý rồi mới chạy thật.  
6. Lưu trọng số, log, kết quả ra Google Drive sau MỖI model. Chạy lại thì bỏ qua model đã xong (`RESUME = True`).  
7. Xong thì tắt runtime và ghi đầy đủ vào `experiments.md`.

## Chuẩn bàn giao tự động (`HANDOFF_SUMMARY.md`)

- Sau mỗi mốc commit hoặc sau mỗi phiên thực nghiệm, **bắt buộc tự động xuất/cập nhật** tệp `full_run/reports/HANDOFF_SUMMARY.md` trên Google Drive, bao gồm đầy đủ:
  1. **Mốc Git:** Nhánh hiện tại, mã commit hash (`HEAD`), thông điệp commit và `git diff --stat` đầy đủ.
  2. **Bảng Markdown đầy đủ không cắt cột:** Xuất trọn vẹn toàn bộ các cột số liệu/đối chiếu (tuyệt đối không rút gọn cột bằng `...`).
  3. **Các cảnh báo kiểm toán (Audit Warnings):** Trạng thái khóa `DATASET_SPLIT_SEED = 42`, `EVAL_TEST`, xác thực SHA-256 checkpoint gốc (`seed42_checkpoints_sha256.json`), cảnh báo rò rỉ/lệch split hoặc `STOP TRIGGER` (nếu có).

## Dừng và hỏi người dùng khi

- Cùng một lỗi còn sau 3 lần sửa.  
- Muốn đổi dữ liệu, cách chia, thước đo, siêu tham số hoặc kiến trúc.  
- Kết quả bất thường.  
- Đã dùng quá 40 units trong một đợt.  
- Trước khi push lên GitHub hoặc mở khóa tập `test` (`EVAL_TEST = True`).

## Cấm

- Che lỗi (`try/except` rỗng, xoá bước đánh giá, bỏ `assert`, bỏ model bị lỗi).  
- Dùng `test` để chọn model hoặc tham số.  
- Sửa tay số liệu hoặc xóa dữ liệu log cũ trong `experiments.md`.  
- Ghi API key vào code, log hoặc commit.  
- Trích output cũ trong notebook làm kết quả.

## Quy tắc tạm dừng để Review (STOP TRIGGERS)

> **Cấu hình model cho `reviewer-2`:** Skill `reviewer-2` (`.agent/skills/reviewer-2/SKILL.md`) được cấu hình cố định `model: claude-opus-5-5-high` trên Google Drive để phản biện độc lập. Khi kích hoạt `reviewer-2`, cần chạy trên model `claude-opus-5-5-high` (nếu phiên `agy` hiện tại đang dùng model khác, cần chuyển model trước khi chạy phản biện chính thức).

Dừng lại, KHÔNG tự chạy thực nghiệm tiếp và thông báo cho người dùng kích hoạt skill \`reviewer-2\` nếu xảy ra một trong các điều kiện sau:

1\. Vừa hoàn thành Baseline đầu tiên.

2\. Vừa đề xuất hoặc hoàn tất thay đổi lớn về kiến trúc / hàm loss (trước khi chạy multi-seed).

3\. Chuẩn bị chạy loạt thí nghiệm Ablation study cuối cùng.

4\. Val metric tăng/giảm đột biến bất thường so với run trước.

5\. Đã chạy 3 run liên tiếp không cải thiện rõ rệt so với giả thuyết trong \`hypotheses.md\`.

6\. Cần thay đổi logic chia dữ liệu, tiền xử lý trên tập val/test hoặc hàm tính metric.

&nbsp;
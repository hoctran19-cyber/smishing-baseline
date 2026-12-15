# Giai đoạn 4 — Giải thích dự đoán bằng Gemini

## Kết quả
Đã sinh 40 explanation chính thức cho 20 SMS ghép cặp: 20 LLM-only, 20 Evidence-guided; 40/40 JSON hợp lệ. Pilot 18 request không được tính vào batch chính thức. Ground truth không có trong prompt.

Điểm chấm được lấy từ workbook AI do người dùng cung cấp, là AI-based evaluation chứ không phải human evaluation. Sau Wilcoxon signed-rank ghép cặp và hiệu chỉnh Holm cho sáu tiêu chí, điểm Evidence-guided cao hơn về Completeness và Usefulness trong bộ điểm này; chưa kết luận hiệu quả cho người dùng. Xem `Stage_4_Explanation_Report.md` và `notebooks/Stage_4_Analysis.ipynb`.

## Tệp chính
- Notebook sinh/kiểm tra output: `notebooks/Stage_4_LLM_Explanation.ipynb`.
- Notebook phân tích điểm AI: `notebooks/Stage_4_Analysis.ipynb`.
- Báo cáo: `Stage_4_Explanation_Report.md`.
- Kết quả ghép cặp: `Stage_4_Explanation_Results.csv`.
- Phiếu mù: `Stage_4_Blind_Evaluation.csv` (dùng cho đánh giá thủ công; không có điểm AI).
- Workbook do người dùng cung cấp: `data/Stage_4_Explanation_Comparison_AI_Scored.xlsx` và `data/Stage_4_Explanation_Decoded_Analysis.xlsx`.
- Prompt và log: `Stage_4_Explanation_Prompts.md`, `results/stage4/official_generation_log.jsonl`.
- Summary số liệu tái tính: `results/stage4/quantitative_summary_ai_ratings.csv`; biểu đồ `results/stage4/figures/stage4_ai_score_comparison.png`.
- Khóa nối mã mù riêng: `results/stage4/official_blind_key_private.csv`; chỉ mở sau khi chấm mù.

## Cấu hình và chi phí
Model `gemini-3.8-flash`; temperature 0; seed 42; thinking LOW; max output 512; JSON schema. Batch ghi nhận 29.699 input tokens và 7.829 output tokens. Chi phí ước tính $0.051633 USD theo giá tham chiếu $0,75/triệu input và $3,75/triệu output; không phải hóa đơn. Billing balance không xác minh được qua API. Không bật Auto-reload, không tự nạp thêm tiền.

## Phân tích có thể tái lập
Trong project environment, chạy `python src/analyze_stage4.py` để kiểm tra mapping/điểm, tái tính statistics và xuất báo cáo/biểu đồ/notebook. Script không gọi Gemini và không chỉnh sửa workbook nguồn. Notebook Stage 4 Analysis đọc lại CSV/XLSX và thực thi kiểm tra/thống kê từ đầu đến cuối.

## Lưu ý đánh giá
Điểm có nguồn từ một AI rater (ChatGPT), không phải đánh giá con người; method có thể được suy đoán từ nội dung explanation dù mã mù. Tất cả điểm gốc được giữ nguyên; không có điểm nào được tạo thêm trong phân tích.

# Báo cáo tổng kết dự án SmishX

## Phạm vi và nguồn
Dự án triển khai bốn giai đoạn: khảo sát tài liệu, baseline TF-IDF, thực nghiệm so sánh và mở rộng giải thích bằng Gemini. Tóm tắt Giai đoạn 1 dựa trên [Literature Survey gốc](../Literature_Survey_Smishing.md), báo cáo/notebook baseline hiện có và bài SmishX SOUPS 2025. Không sửa các số liệu gốc của Giai đoạn 1–3.

## 1. Literature Survey
Bài trung tâm Wang et al. giới thiệu SmishX, một hệ thống agentic LLM gồm trích xuất SMS, thu thập ngữ cảnh bên ngoài (URL redirects, lịch sử domain, HTML/screenshot và thông tin thương hiệu), phát hiện và tạo explanation ngắn. Tác giả báo cáo accuracy tổng thể 98,8% trên bộ SMS 1.200 mẫu và nghiên cứu người dùng N=175; độ chính xác phân loại người tham gia tăng từ 0,712 lên 0,928 sau khi xem explanation, SUS trung bình 82,6. Đây là kết quả của paper trên dữ liệu/thiết kế riêng, không dùng làm baseline trực tiếp cho project này. Survey cũng phân biệt phishing, spam và legitimate, nhấn mạnh giới hạn về adversarial testing, generalization và khả năng người dùng tin nhầm AI. [Bài báo SOUPS 2025](https://www.usenix.org/system/files/soups2025-wang.pdf).

## 2. Baseline Implementation
Dataset có 1.200 dòng cấu trúc hợp lệ; 25 dòng trùng cùng nhãn bị gộp, không có dòng lỗi cấu trúc hoặc xung đột nhãn. Sau loại 312 spam, tập nhị phân có 863 SMS: 610 legitimate và 253 phishing. Split phân tầng 80/20, seed 42: 690 train, 173 test. Cả hai baseline dùng word TF-IDF unigram/bigram, `sublinear_tf=True`; NB là MultinomialNB(alpha=1.0), SVM là LinearSVC(C=1.0).

| Mô hình | Accuracy | Precision phishing | Recall phishing | F1 phishing | FN |
|---|---:|---:|---:|---:|---:|
| TF-IDF + MultinomialNB | 0.9133 | 0.9500 | 0.7451 | 0.8352 | 13 |
| TF-IDF + LinearSVC | 0.9711 | 0.9423 | 0.9608 | 0.9515 | 2 |

Trên split này, SVM phát hiện thêm phishing và có ít FN hơn; NB có precision cao hơn một chút. Đây là so sánh một test split. Chi tiết: `REPORT_NB.md`, `REPORT_SVM.md` và notebook baseline trong `notebooks/`.

## 3. Experimentation & Analysis
Giai đoạn 3 giữ nguyên test split, so sánh word unigram, word unigram/bigram, char/char_wb n-grams cho cả hai classifier và thực hiện 5-fold CV chỉ trên train để chọn cấu hình. `char_wb_3_5 + LinearSVC` được chọn theo CV F1 phishing (0.9521); trên test đạt accuracy 0.9711, precision 0.9423, recall 0.9608, F1 0.9515 và 2 FN, bằng baseline LinearSVC ở các metrics tổng hợp. 12 bất đồng NB/SVM được phân tích. Kết quả không chứng minh cấu hình tốt nhất ngoài split hiện tại. Xem `Stage_3_Experimental_Report.md` và notebook Stage 3.

## 4. LLM-based Explanation Extension
Dùng Gemini `gemini-3.8-flash`, temperature 0, seed 42, thinking LOW, max 512 tokens, JSON schema. Trên 20 SMS chọn có chủ đích (mọi 5 lỗi LinearSVC, 12 bất đồng NB/SVM và mẫu bổ sung), tạo 20 LLM-only và 20 Evidence-guided. Ground truth không nằm trong prompt. 40/40 JSON hợp lệ; usage 29.699 input và 7.829 output token. Chi phí ước tính $0.051633 theo mức giá tham chiếu, không phải hóa đơn.

Điểm lấy từ workbook do người dùng cung cấp được ghi nhận là **AI-based evaluation (ChatGPT), không phải human evaluation**. Theo điểm AI, Evidence-guided cao hơn về completeness (4.90±0.31 so với 3.95±0.22; 19 cặp cao hơn, 1 bằng) và usefulness (4.95±0.22 so với 3.95±0.22; cả 20 cặp cao hơn). Sau Wilcoxon ghép cặp hai phía và Holm trên sáu tiêu chí, lần lượt p=1.91×10⁻⁵ và 1.14×10⁻⁵. Faithfulness gần bằng (4.00±0.00 so với 3.95±0.22; 19 cặp hòa); factual correctness thấp hơn ở Evidence-guided (3.95±0.22 so với 4.30±0.57; p-Holm=0.0625, không đạt 0.05). Không kết luận phương pháp tốt hơn cho người dùng vì chỉ có AI rater và việc làm mù có thể bị suy đoán qua nội dung.

Error analysis gồm 2 FN và 3 FP trong mẫu. Evidence-guided giải thích chiều decision score/contributions nhưng không đổi nhãn. LLM-only đôi lúc đưa ra suy luận nội tại không được chứng minh hoặc gọi URL là rút gọn khi chưa kiểm tra redirect. Các ví dụ đầy đủ và giới hạn nằm trong `Stage_4_Explanation_Report.md`.

## 5. Overall Findings
- Baseline SVM giảm FN đáng kể so với NB trên cùng split; NB giữ precision nhỉnh hơn.
- Giai đoạn 3 cho thấy char-level/tuning chưa cải thiện metrics test so với word LinearSVC trong dữ liệu này.
- Evidence-guided có điểm AI cao hơn về đầy đủ/hữu ích, còn faithfulness gần như ngang; factual correctness không cho thấy lợi thế sau hiệu chỉnh.
- Các điểm ở Giai đoạn 4 không thay thế đánh giá con người và không xác nhận ích lợi thực tế cho người nhận SMS.

## 6. Limitations
Một dataset và split test duy nhất; dữ liệu mất cân bằng, có một số nội dung bị lỗi mã hóa. Mẫu Giai đoạn 4 gồm 20 SMS chọn có chủ đích, không đại diện test. Chỉ một AI rater, method có khả năng bị đoán từ nội dung; thang Likert 1–5 có ceiling effect/ties. Gemini chỉ nhận SMS và model evidence, không xác minh redirect/website/brand; explanations không phải bằng chứng ground truth. Chi phí là ước tính theo giá tham chiếu. Kết quả của SmishX paper không thể so sánh trực tiếp với các baseline trong project.

## 7. Future Work
1. Thu thập đánh giá độc lập của người chấm chính và người chấm thứ hai; giữ blind protocol và báo inter-rater agreement.
2. Kiểm định độ trung thành tự động bằng cách đối chiếu feature contributions/decision score với model artifact, song song với rubric người.
3. Mở rộng test theo thời gian, ngôn ngữ và nguồn dữ liệu; audit lỗi mã hóa, deduplicate trước split, giữ tách spam/phishing/legitimate nếu nhãn hỗ trợ.
4. Đánh giá calibration, chi phí FP/FN, subgroup URL/no-URL và robustness trước URL obfuscation/adversarial prompts.
5. Nếu nghiên cứu usefulness, làm user study với người dùng thật; không suy luận khả năng phát hiện của người từ điểm AI.

## Tệp kết quả chính
- Literature Survey: [Literature_Survey_Smishing.md](../Literature_Survey_Smishing.md)
- Baseline: `REPORT_NB.md`, `REPORT_SVM.md`, `notebooks/tfidf_naive_bayes.ipynb`, `notebooks/tfidf_svm.ipynb`
- Giai đoạn 3: `Stage_3_Experimental_Report.md`, `notebooks/Stage_3_Experimentation_Analysis.ipynb`
- Giai đoạn 4: `Stage_4_Explanation_Report.md`, `notebooks/Stage_4_LLM_Explanation.ipynb`, `notebooks/Stage_4_Analysis.ipynb`

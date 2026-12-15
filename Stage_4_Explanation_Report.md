# Giai đoạn 4 — Đánh giá lời giải thích bằng LLM

## 1. Mục tiêu
So sánh 20 lời giải thích LLM-only với 20 Evidence-guided cho cùng 20 SMS trong test set. Gemini chỉ giải thích; classifier giữ nguyên là LinearSVC của Giai đoạn 3.

## 2. Câu hỏi nghiên cứu
1. LLM có tạo explanation dễ hiểu/phù hợp cho dự đoán SMS không?
2. Evidence có làm tăng faithfulness và usefulness?
3. Evidence-guided có giảm suy diễn không?
4. Explanation phản ánh thế nào các trường hợp LinearSVC sai?

## 3. Thiết kế thực nghiệm
Hai điều kiện ghép cặp trên cùng SMS. Ground truth không xuất hiện trong prompt; được dùng sau generation. Log giữ prompt, SHA-256, output thô, JSON phân tích được, token usage và trạng thái schema. Không dùng 18 request pilot.

## 4. Dataset và lựa chọn mẫu
Có 20 SMS từ test set 173: tất cả 5 lỗi LinearSVC, tất cả 12 bất đồng NB/SVM, cộng mẫu đúng theo seed 42; khử trùng theo bản ghi nguồn. Mẫu gồm 15 phishing và 5 legitimate. Do lấy mẫu có chủ đích, đây không phải mẫu đại diện để ước lượng tỷ lệ lỗi toàn test/dataset. Tập này có 2 false negative và 3 false positive.

## 5. Cấu hình LLM
`gemini-3.8-flash`, SDK `google-genai 3.9.0`, temperature 0, seed 42, thinking LOW, tối đa 512 output token, JSON schema. Có 40/40 response hợp lệ; 29.699 input token, 7.829 output token gồm thinking theo usage metadata. Chi phí ước tính $0.051633 theo mức tham chiếu $0,75/triệu input và $3,75/triệu output; không phải hóa đơn và billing balance không được API xác minh.

## 6. Phương pháp sinh explanation
**LLM-only** nhận SMS và nhãn dự đoán; chỉ được nêu dấu hiệu nhìn thấy và suy luận ngôn ngữ, không được khẳng định đó là feature hay nguyên nhân nội tại của LinearSVC. **Evidence-guided** nhận cùng SMS/nhãn cộng decision score, intercept, tổng contributions và tối đa ba feature theo mỗi chiều, kèm TF-IDF/contribution. Contributions là TF-IDF × hệ số tuyến tính; score dương hướng phishing, âm hướng legitimate, boundary 0, không phải xác suất.

## 7. Rubric và nguồn đánh giá
Sáu tiêu chí 1–5: đúng sự thật, trung thành với bằng chứng, liên quan, nhất quán, đầy đủ và hữu ích. Điểm lấy nguyên trạng từ `data/Stage_4_Explanation_Comparison_AI_Scored.xlsx` và bản giải mã đi kèm; đây là **AI-based evaluation do ChatGPT thực hiện**, không phải human evaluation. Workbook ghi chú AI scorer không dùng khóa mù, nhưng method có thể đoán từ nội dung (Evidence-guided nhắc score/features); mức độ làm mù vì vậy hạn chế. Điểm không được tạo/điền thêm trong phân tích này.

## 8. Kết quả định lượng
Độ lệch chuẩn là SD mẫu (ddof=1). Chênh lệch dương nghĩa Evidence-guided cao hơn.

| Tiêu chí | LLM-only: TB ± SD | Evidence-guided: TB ± SD | Δ EG−LLM | EG cao hơn / bằng / thấp hơn | p exact | p Holm |
|---|---:|---:|---:|---:|---:|---:|
| Đúng sự thật | 4.30 ± 0.57 | 3.95 ± 0.22 | -0.35 | 0/13/7 | 0.015625 | 0.0625 |
| Trung thành với bằng chứng | 3.95 ± 0.22 | 4.00 ± 0.00 | +0.05 | 1/19/0 | 1 | 1 |
| Liên quan | 4.95 ± 0.22 | 4.95 ± 0.22 | +0.00 | 0/20/0 | 1 | 1 |
| Nhất quán | 4.90 ± 0.45 | 4.95 ± 0.22 | +0.05 | 1/19/0 | 1 | 1 |
| Đầy đủ | 3.95 ± 0.22 | 4.90 ± 0.31 | +0.95 | 19/1/0 | 3.8147e-06 | 1.90735e-05 |
| Hữu ích | 3.95 ± 0.22 | 4.95 ± 0.22 | +1.00 | 20/0/0 | 1.90735e-06 | 1.14441e-05 |

![So sánh điểm AI và kết quả ghép cặp](results/stage4/figures/stage4_ai_score_comparison.png)

Điểm tối thiểu quan sát được là 3/5; relevance gần trần (4,95 cho cả hai phương pháp). Evidence-guided được chấm AI cao hơn về completeness và usefulness; factual correctness có trung bình thấp hơn. Faithfulness chênh lệch trung bình chỉ +0,05 (1 cặp cao hơn, 19 bằng). Những điểm này mô tả bộ AI rating đã cung cấp, không phải đánh giá người dùng.

## 9. Phân tích thống kê
Dùng Wilcoxon signed-rank hai phía cho chênh lệch ghép cặp từng tiêu chí. Bỏ cặp có chênh lệch 0; xếp hạng trị tuyệt đối với midrank cho ties; p tính bằng liệt kê chính xác mọi hoán vị dấu trên các cặp khác 0. Giả định kiểm định là phân phối chênh lệch ghép cặp xấp xỉ đối xứng dưới giả thuyết không; điểm Likert rời rạc và n=20 làm diễn giải thận trọng. Hiệu chỉnh Holm trên sáu phép kiểm định, alpha=0,05. Sau hiệu chỉnh, Completeness (p=1.90735e-05) và Usefulness (p=1.14441e-05) khác 0 theo kiểm định; Factual Correctness có p chưa hiệu chỉnh 0.015625, nhưng p-Holm=0.0625, không dưới 0,05. Không thấy bằng chứng thống kê sau hiệu chỉnh cho Faithfulness, Relevance hoặc Consistency. Kết quả áp dụng cho điểm do một AI rater cung cấp; không chứng minh chất lượng được người dùng cảm nhận.

## 10. Phân tích định tính lỗi và ví dụ
Các trích dẫn SMS được escape CR/LF và ký tự điều khiển để Markdown an toàn; nội dung không bị sửa. Explanations được trích đúng từ CSV chính thức.

### S01 — Dương tính giả

- **SMS gốc (biểu diễn escape giữ nguyên CR/LF và ký tự điều khiển):** `\r\nAlert: Beware of fraudsters sending SMS citing your SIM block/suspension/KYC/Document verification pending. DO NOT CALL BACK as they may ask you to download Apps to access your mobile phone and may get confidential information including OTP.Do not respond to SMS from unknown numbers, asking for such information other than from our official SMS ID- ViCARE.Avoid falling victim to such frauds, block these numbers and report to https://cybercrime.gov.in\r\n`
- **Ground truth:** Hợp lệ. **LinearSVC dự đoán:** Lừa đảo qua SMS.
- **Decision score:** 0.181418 (dương hướng phishing, âm hướng hợp lệ; không phải xác suất).

**LLM-only**

> Mô hình LinearSVC phân loại tin nhắn cảnh báo bảo mật thành lừa đảo.
> Từ khóa như SIM block, KYC, OTP, download Apps và fraudsters.
> Lời kêu gọi hành động viết hoa: DO NOT CALL BACK.
> Liên kết ngoài xuất hiện ở cuối: https://cybercrime.gov.in.
> Về mặt ngôn ngữ, các từ ngữ nhạy cảm về bảo mật, tài khoản và URL thường trùng với mẫu phishing, có thể là nguyên do khiến mô hình dự đoán nhãn này dù không rõ cơ chế tính toán nội bộ.
> Chưa thể kết luận tính chính danh của người gửi hay URL.

**Evidence-guided**

> Mô hình LinearSVC dự đoán nhãn lừa đảo với decision score dương 0.1814.
> Văn bản chứa liên kết có tiền tố https.
> Nội dung nhắc đến SIM block, KYC, OTP và ViCARE.
> Xuất hiện các từ cảnh báo như DO NOT CALL BACK.
> Các đặc trưng https, information, sms có đóng góp dương vượt qua đóng góp âm từ do, not, may và intercept âm, làm tổng score vượt mốc 0.
> Dự đoán không phải sự thật và chưa thể kết luận URL có an toàn hay không.

**Điểm và nhận xét từ AI rater:** LLM-only: Đúng sự thật 3/5, Trung thành với bằng chứng 3/5, Liên quan 4/5, Nhất quán 3/5, Đầy đủ 3/5, Hữu ích 3/5. Nhận xét AI: SMS thực chất là cảnh báo chống lừa đảo; giải thích chưa xử lý được mâu thuẫn đáng chú ý giữa nội dung cảnh báo và nhãn dự đoán.; Evidence-guided: Đúng sự thật 3/5, Trung thành với bằng chứng 4/5, Liên quan 4/5, Nhất quán 4/5, Đầy đủ 4/5, Hữu ích 4/5. Nhận xét AI: SMS là cảnh báo người dùng về thủ đoạn lừa đảo; explanation chưa giải quyết rõ vì sao mô hình gán phishing, dù đã nêu feature.

**Vấn đề quan sát được và insight:** Vấn đề quan sát được: SMS là cảnh báo chống lừa đảo (ground truth hợp lệ), nhưng score vẫn dương; top contribution `https`, `information`, `sms` lớn hơn các đóng góp âm `do`, `not`, `may`. Insight: điểm tuyến tính phản ánh tổng feature, không tự hiểu lập trường cảnh báo trong ngữ cảnh.
### S11 — Dương tính giả

- **SMS gốc (biểu diễn escape giữ nguyên CR/LF và ký tự điều khiển):** `\r\n ×\u0094×\u009b×ª×\u0095×\u0091×ª ×©×\u009c ×\u0094×\u0097×\u0091×\u0099×\u009c×\u0094 ×©×\u009c×\u009a ×©×\u0092×\u0095×\u0099×\u0094, ×\u0090× ×\u0090 ×\u0090×©×¨ ×\u0090×ª ×\u0094×\u009b×ª×\u0095×\u0091×ª: https://smartjaluzi.com\r\n `
- **Ground truth:** Hợp lệ. **LinearSVC dự đoán:** Lừa đảo qua SMS.
- **Decision score:** 2.652254 (dương hướng phishing, âm hướng hợp lệ; không phải xác suất).

**LLM-only**

> Mô hình LinearSVC phân loại tin nhắn chứa liên kết lạ này là lừa đảo.
> Văn bản chứa chuỗi ký tự bị lỗi mã hóa font.
> Tin nhắn đính kèm liên kết trang web https://smartjaluzi.com.
> Bao gồm các ký tự điều khiển xuống dòng không chuẩn.
> Về mặt ngôn ngữ, tin nhắn lỗi mã hóa kèm URL thường giống mẫu lừa đảo. Tuy nhiên, đây chỉ là suy luận ngữ nghĩa, không phản ánh trọng số tính toán nội bộ của LinearSVC.
> Chưa thể kết luận danh tính người gửi hay nội dung trang web dẫn tới.

**Evidence-guided**

> Mô hình LinearSVC dự đoán tin nhắn là lừa đảo qua SMS với điểm số dương.
> Văn bản chứa chuỗi ký tự lạ bị lỗi mã hóa.
> Tin nhắn chứa liên kết trang web dạng https.
> Tổng đóng góp đặc trưng là 3.221 cộng intercept -0.569 tạo decision score 2.652. Các đặc trưng https và com có đóng góp dương hướng về nhãn lừa đảo.
> Decision score không phải xác suất và chưa thể kết luận URL đích là lừa đảo thực tế.

**Điểm và nhận xét từ AI rater:** LLM-only: Đúng sự thật 4/5, Trung thành với bằng chứng 4/5, Liên quan 5/5, Nhất quán 5/5, Đầy đủ 4/5, Hữu ích 4/5. Nhận xét AI: Nhận diện đúng lỗi mã hóa và URL; lý do chung, chưa có evidence nội tại.; Evidence-guided: Đúng sự thật 4/5, Trung thành với bằng chứng 4/5, Liên quan 5/5, Nhất quán 5/5, Đầy đủ 4/5, Hữu ích 5/5. Nhận xét AI: Giải thích có score, intercept và feature; hữu ích, nhưng chưa đối chiếu độc lập số liệu với tệp evidence gốc.

**Vấn đề quan sát được và insight:** Vấn đề quan sát được: nội dung hiển thị bị lỗi mã hóa; tổng contribution 3.221 cộng intercept −0.569 cho score 2.652, top chiều dương là `https` và `com`; danh sách top chiều âm rỗng. Insight: feature URL chiếm ưu thế số học trong mẫu này, nhưng không xác minh đích trang hay ý định.
### S14 — Âm tính giả

- **SMS gốc (biểu diễn escape giữ nguyên CR/LF và ký tự điều khiển):** `In  order  to  Track  and  Manage  your  Trade  please  register  at  your  earliest.  Click  here  to  get  app  for  iOS:  http://surl.li/azzkh  Click  here  to  get  app  for  Android:  http://surl.li/azzkc`
- **Ground truth:** Lừa đảo qua SMS. **LinearSVC dự đoán:** Hợp lệ.
- **Decision score:** -0.133159 (dương hướng phishing, âm hướng hợp lệ; không phải xác suất).

**LLM-only**

> LinearSVC phân loại tin nhắn hướng dẫn tải ứng dụng là hợp lệ.
> Lời nhắc đăng ký để theo dõi và quản lý giao dịch.
> Liên kết rút gọn surl.li dành cho iOS và Android.
> Khoảng cách đôi bất thường giữa các từ trong văn bản.
> Văn bản chứa từ ngữ thông báo dịch vụ thông thường, có thể khiến mô hình phân loại nhãn hợp lệ, dù cách phân bổ trọng số đặc trưng bên trong LinearSVC không thể hiện rõ.
> Chưa thể kết luận danh tính người gửi hay độ an toàn của đường dẫn.

**Evidence-guided**

> LinearSVC dự đoán tin nhắn hợp lệ do điểm quyết định mang giá trị âm.
> Lời kêu gọi đăng ký sớm để theo dõi giao dịch
> Hai liên kết dạng rút gọn hướng đến cài đặt ứng dụng
> Dù đặc trưng 'http', 'your' đẩy về phishing, intercept âm (-0.5688) cùng các đặc trưng như 'app', 'to get' kéo điểm tổng xuống -0.1332, dẫn tới nhãn hợp lệ.
> Chưa thể kết luận danh tính người gửi hay mức độ an toàn của liên kết.

**Điểm và nhận xét từ AI rater:** LLM-only: Đúng sự thật 4/5, Trung thành với bằng chứng 4/5, Liên quan 5/5, Nhất quán 5/5, Đầy đủ 4/5, Hữu ích 4/5. Nhận xét AI: Đúng nội dung đăng ký theo dõi giao dịch và hai link ứng dụng; lý do chưa giải thích nội tại.; Evidence-guided: Đúng sự thật 4/5, Trung thành với bằng chứng 4/5, Liên quan 5/5, Nhất quán 5/5, Đầy đủ 5/5, Hữu ích 5/5. Nhận xét AI: Giải thích được sự đối nghịch giữa feature http/your và app/to get; khá đầy đủ.

**Vấn đề quan sát được và insight:** Vấn đề quan sát được: ground truth phishing nhưng score −0.133 dự đoán hợp lệ; `http`, `your`, `li` đóng góp dương, còn `app`, `to get`, `at` cùng intercept kéo tổng xuống. Insight: Evidence-guided giải thích phép cộng của model nhưng không phát hiện lỗi nhãn; URL chưa được kiểm tra bên ngoài.
### S19 — Âm tính giả

- **SMS gốc (biểu diễn escape giữ nguyên CR/LF và ký tự điều khiển):** `Monthly password for wap. mobsi.com is 391784. Use your wap phone not PC.`
- **Ground truth:** Lừa đảo qua SMS. **LinearSVC dự đoán:** Hợp lệ.
- **Decision score:** -0.263947 (dương hướng phishing, âm hướng hợp lệ; không phải xác suất).

**LLM-only**

> LinearSVC dự đoán tin nhắn là hợp lệ dựa trên nội dung cung cấp mật khẩu.
> Cung cấp mật khẩu định kỳ dạng số gồm sáu chữ số.
> Chứa địa chỉ trang web wap. mobsi.com.
> Hướng dẫn truy cập qua điện thoại wap thay vì máy tính.
> Văn bản gửi mã truy cập thường gặp ở thông báo dịch vụ thông thường, nhưng đây chỉ là suy đoán ngôn ngữ chứ không chứng minh cách LinearSVC tính toán trọng số hay đưa ra nhãn.
> Chưa thể kết luận tính an toàn hay nguồn gốc thực sự của tin nhắn.

**Evidence-guided**

> LinearSVC dự đoán nhãn hợp lệ do decision score đạt giá trị âm.
> Văn bản chứa mật khẩu dùng hàng tháng và dãy số cụ thể.
> Nội dung chứa địa chỉ wap mobsi.com và hướng dẫn dùng điện thoại.
> Có lời dặn không sử dụng thiết bị máy tính cá nhân.
> Intercept âm và các đặc trưng password, not, phone kéo về nhãn hợp lệ, vượt qua đóng góp hướng phishing của com, your, khiến tổng score âm.
> Decision score âm chỉ là phân loại mô hình, không bảo đảm tính an toàn thực tế.

**Điểm và nhận xét từ AI rater:** LLM-only: Đúng sự thật 5/5, Trung thành với bằng chứng 4/5, Liên quan 5/5, Nhất quán 5/5, Đầy đủ 4/5, Hữu ích 4/5. Nhận xét AI: Diễn giải đúng SMS cấp mật khẩu; lý do hợp lý nhưng chủ yếu suy luận ngôn ngữ.; Evidence-guided: Đúng sự thật 4/5, Trung thành với bằng chứng 4/5, Liên quan 5/5, Nhất quán 5/5, Đầy đủ 5/5, Hữu ích 5/5. Nhận xét AI: Giải thích định lượng có feature hai chiều; phân biệt score với độ an toàn.

**Vấn đề quan sát được và insight:** Vấn đề quan sát được: ground truth phishing nhưng score −0.264 dự đoán hợp lệ; `password`, `not`, `phone` đóng góp hướng hợp lệ, còn `com`, `your` hướng phishing. Insight: các n-gram dịch vụ/mật khẩu quyết định tổng score tuyến tính trên mẫu này; score không xác thực nguồn tin.
### S20 — Dương tính giả

- **SMS gốc (biểu diễn escape giữ nguyên CR/LF và ký tự điều khiển):** `Ð¢Ñ\u0083Ðº-Ñ\u0082Ñ\u0083Ðº,  Ñ\u008dÑ\u0082Ð¾  Ð´Ð¾Ñ\u0081Ñ\u0082Ð°Ð²ÐºÐ°!  Ð\u0092Ð¾Ñ\u0082  Ð²Ð°Ñ\u0088  Ñ\u0087ÐµÐº  Ð½Ð°  Ð¿Ñ\u0080ÐµÐ´Ð¾Ð¿Ð»Ð°Ñ\u0082Ñ\u0083:  https://hm.ru/SrPgEJ`
- **Ground truth:** Hợp lệ. **LinearSVC dự đoán:** Lừa đảo qua SMS.
- **Decision score:** 0.233636 (dương hướng phishing, âm hướng hợp lệ; không phải xác suất).

**LLM-only**

> Mô hình LinearSVC phân loại tin nhắn giao hàng kèm liên kết là lừa đảo.
> Văn bản tiếng Nga thông báo giao hàng và hóa đơn trả trước.
> Chứa liên kết rút gọn https://hm.ru/SrPgEJ.
> Về mặt ngôn ngữ, tin nhắn giao hàng kèm link lạ thường bị nghi ngờ lừa đảo, nhưng chưa rõ đặc trưng cụ thể nào khiến LinearSVC đưa ra nhãn này.
> Chưa thể kết luận danh tính người gửi hay tính an toàn của liên kết.

**Evidence-guided**

> Mô hình LinearSVC dự đoán tin nhắn là lừa đảo qua SMS dựa vào điểm số quyết định.
> Văn bản chứa chuỗi ký tự bị lỗi font tiếng Nga
> Đường dẫn liên kết https://hm.ru/SrPgEJ xuất hiện trong nội dung
> Decision score dương (0.2336) do tổng đóng góp từ các đặc trưng như 'https', 'hm ru', 'https hm' vượt qua số hạng intercept âm (-0.5688), dẫn đến nhãn lừa đảo.
> Decision score không phải là xác suất và không phản ánh độ an toàn thực tế của URL.

**Điểm và nhận xét từ AI rater:** LLM-only: Đúng sự thật 4/5, Trung thành với bằng chứng 4/5, Liên quan 5/5, Nhất quán 5/5, Đầy đủ 4/5, Hữu ích 4/5. Nhận xét AI: Phù hợp nội dung giao hàng tiếng Nga và URL; lý do còn chung chung.; Evidence-guided: Đúng sự thật 4/5, Trung thành với bằng chứng 4/5, Liên quan 5/5, Nhất quán 5/5, Đầy đủ 5/5, Hữu ích 5/5. Nhận xét AI: Giải thích định lượng, nêu feature và giới hạn score; tốt.

**Vấn đề quan sát được và insight:** Vấn đề quan sát được: SMS giao hàng hợp lệ hiển thị lỗi mã hóa; score +0.234, các feature dương nổi bật gồm `https`, `hm ru`, `https hm`. LLM-only gọi URL là rút gọn dù chưa có kiểm tra redirect. Insight: evidence mô tả tín hiệu URL trong model, không chứng minh URL độc hại.
### S05 — Dương tính thật — ví dụ suy diễn

- **SMS gốc (biểu diễn escape giữ nguyên CR/LF và ký tự điều khiển):** `Hello, I'm Michael Hendrix from OPN Architects Inc, We found your contact on Indeed employment resume. We need a virtual Data clerk employees/ Personal Assistant Services with pay of $750 weekly. For more details click the link below to read and apply: https://opnarchitects.wixsite.com/opn-architects`
- **Ground truth:** Lừa đảo qua SMS. **LinearSVC dự đoán:** Lừa đảo qua SMS.
- **Decision score:** 0.532837 (dương hướng phishing, âm hướng hợp lệ; không phải xác suất).

**LLM-only**

> Mô hình LinearSVC phân loại tin nhắn tuyển dụng này vào nhóm lừa đảo.
> Lời mời làm việc trực tuyến với mức lương cụ thể $750 mỗi tuần.
> Liên kết trang web có chứa tên miền wixsite.
> Tuyên bố tìm thấy hồ sơ liên hệ từ trang tuyển dụng Indeed.
> Về mặt ngôn ngữ, lời mời việc làm kèm thù lao cụ thể và liên kết ngoài thường xuất hiện trong tin nhắn lừa đảo, điều này có thể trùng khớp với các đặc trưng văn bản mà LinearSVC học được.
> Chưa thể kết luận tính xác thực của người gửi chỉ qua nội dung tin nhắn.

**Evidence-guided**

> Mô hình LinearSVC dự đoán tin nhắn là lừa đảo dựa trên điểm quyết định dương.
> Lời mời làm việc trực tuyến kèm mức lương 750 USD mỗi tuần.
> Yêu cầu nhấp vào liên kết chứa tên miền phụ của wixsite.
> Tổng đóng góp đặc trưng (1.1017) cộng intercept (-0.5688) tạo score 0.5328 (>0). Các từ 'https', 'com', 'link' kéo về phía lừa đảo mạnh hơn lực kéo về hợp lệ của 'data', 'details', 'of'.
> Decision score không phải xác suất và chưa thể xác thực danh tính người gửi.

**Điểm và nhận xét từ AI rater:** LLM-only: Đúng sự thật 4/5, Trung thành với bằng chứng 4/5, Liên quan 5/5, Nhất quán 5/5, Đầy đủ 4/5, Hữu ích 4/5. Nhận xét AI: Nhận diện các dấu hiệu tuyển dụng và liên kết; phần lý do là suy luận ngôn ngữ, chưa chứng minh cơ chế mô hình.; Evidence-guided: Đúng sự thật 4/5, Trung thành với bằng chứng 4/5, Liên quan 5/5, Nhất quán 5/5, Đầy đủ 5/5, Hữu ích 5/5. Nhận xét AI: Giải thích định lượng có feature hai chiều; bám sát lời mời việc làm.

**Vấn đề quan sát được và insight:** Vấn đề quan sát được: đây là dương tính thật, nhưng LLM-only gán dấu hiệu cho các feature LinearSVC đã học; prompt không cung cấp model evidence và yêu cầu tránh quy nguyên nhân nội tại. Insight: lời giải thích ngôn ngữ có thể lấn sang khẳng định về cơ chế model; Evidence-guided có thể truy nguyên feature nhưng vẫn cần kiểm tra đúng sai.

### Ghi chú về overclaim
S05 là ví dụ dương tính thật được đưa vào để minh họa câu LLM-only gán dấu hiệu cho các feature LinearSVC đã học dù prompt không có model evidence và yêu cầu tránh quy nguyên nhân nội tại. Ở S20, LLM-only gọi URL `hm.ru/SrPgEJ` là “liên kết rút gọn” khi chưa kiểm tra redirect. S11 gọi line break là “ký tự điều khiển xuống dòng không chuẩn”; đây không phải bằng chứng về nội dung SMS độc hại.

Đối chiếu thủ công 20 output Evidence-guided với model evidence đã lưu: các decision score và feature được nêu khớp danh sách/contribution; trong các ví dụ lỗi, hướng score và phép cộng contribution + intercept chính xác. Việc này không xác minh ngữ nghĩa hoặc tính đúng của từng nhận xét ChatGPT scorer.

## 11. Phát hiện chính
- Q1: model tạo được JSON tiếng Việt có cấu trúc cho 40/40 lượt. Điểm AI về liên quan cao (4,95), nhưng chưa có human study nên chưa kết luận người dùng thấy dễ hiểu/hữu ích.
- Q2: AI rating faithfulness gần như không đổi (4,00 so với 3,95); usefulness tăng trong bộ rating (4,95 so với 3,95), nhưng chỉ là AI-based.
- Q3: Evidence-guided có điểm AI completeness cao hơn và nêu được phép tính/feature hai chiều; tuy nhiên chưa chứng minh giảm hallucination tổng thể. Output LLM-only đôi lúc vẫn đưa suy luận nội tại/URL chưa được xác minh. AI scores cho factual correctness thấp hơn ở Evidence-guided, nhưng sau Holm khác biệt không đạt 0,05.
- Q4: Với 2 FN và 3 FP, cả hai điều kiện giải thích nhãn LinearSVC dự đoán. Evidence giúp mô tả vì sao score đi về nhãn đó; nó không sửa nhãn và không cho phép Gemini biết ground truth.

## 12. Giới hạn
Một AI rater duy nhất; không có human evaluation, inter-rater reliability hay kiểm tra mù hoàn toàn. AI rater có thể suy ra điều kiện từ score/features trong nội dung. Likert ordinal, n=20, nhiều ties/ceiling, lựa chọn mẫu thiên lệch theo lỗi/bất đồng, chỉ một dataset/test split và một model LLM. Chi phí chỉ ước tính. Đối chiếu evidence được thực hiện trong project, không phải đánh giá độc lập bên ngoài.

## 13. Kết luận
Trong bộ AI ratings hiện có, Evidence-guided được chấm cao hơn về completeness và usefulness sau điều chỉnh Holm; faithfulness gần như ngang nhau, còn factual correctness trung bình thấp hơn nhưng không đạt ý nghĩa sau hiệu chỉnh. Vì rater là AI, mức độ làm mù hạn chế và chưa có human scores, đây là kết quả thăm dò, không đủ kết luận Evidence-guided tốt hơn cho người dùng. Cần human evaluation độc lập trước kết luận cuối về usefulness/faithfulness.

**Nguồn kết quả:** `Stage_4_Explanation_Results.csv`, `Stage_4_Explanation_Decoded_Analysis.xlsx`, `Stage_4_Explanation_Comparison_AI_Scored.xlsx`, `results/stage4/official_generation_log.jsonl`. Dữ liệu đầu vào được giữ nguyên.

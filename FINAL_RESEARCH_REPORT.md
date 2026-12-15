# Phát hiện smishing và giải thích dự đoán bằng mô hình ngôn ngữ lớn: nghiên cứu thực nghiệm trên dự án SmishX

**Báo cáo nghiên cứu tổng hợp bốn giai đoạn**  
**Ngôn ngữ:** Tiếng Việt  
**Ngày hoàn tất:** 13-12-2026  
**Phạm vi:** Literature Survey, baseline TF–IDF, experimentation & analysis, LLM-based explanation extension

> **Phạm vi.** Đây là nghiên cứu độc lập, lấy bài báo SmishX làm điểm tham chiếu chứ không tái triển khai nó. Dự án huấn luyện bộ phân loại nhị phân TF–IDF trên nội dung SMS, rồi dùng Gemini viết hai kiểu giải thích cho dự đoán của LinearSVC. Phần agent của hệ thống gốc (thu thập URL, lịch sử tên miền, nội dung website, ảnh chụp trang, đối chiếu thương hiệu) không có trong dự án.

## Tóm tắt

Tin nhắn lừa đảo (smishing) là bài toán phân loại văn bản ngắn, và khó ở chỗ một thông báo dịch vụ hợp lệ trông rất giống tin lừa đảo. Cả hai đều có thể chứa đường dẫn, lời nhắc hành động, thông tin tài khoản hay tên thương hiệu. Báo cáo tổng hợp bốn giai đoạn của dự án SmishX NLP: khảo sát tài liệu về phát hiện SMS phishing, xây dựng baseline TF–IDF với Multinomial Naive Bayes và LinearSVC, so sánh các biểu diễn từ/ký tự cùng việc tinh chỉnh SVM, và cuối cùng là mở rộng sang giải thích bằng mô hình ngôn ngữ lớn (LLM).

Dataset có 1.200 SMS đọc được. Sau khi bỏ 25 bản ghi trùng cả nội dung lẫn nhãn còn 1.175 bản duy nhất. Loại tiếp 312 mẫu spam và ánh xạ `smishing` thành `phishing`, ta có 863 mẫu: 610 hợp lệ và 253 phishing. Bản dữ liệu được audit không có dòng hỏng, nhãn thiếu hay nhóm trùng nội dung khác nhãn. Phân chia phân tầng 80/20 với seed 42 tạo 690 mẫu train và 173 test. Trên cùng tập kiểm tra, MultinomialNB đạt accuracy 0,9133, precision phishing 0,9500, recall phishing 0,7451 và F1 0,8352; LinearSVC đạt lần lượt 0,9711, 0,9423, 0,9608 và 0,9515. Số false negative giảm từ 13 xuống 2, trong khi false positive tăng từ 2 lên 3. LinearSVC bỏ sót 2 tin phishing, MultinomialNB bỏ sót 13, nên LinearSVC được chọn làm mô hình nguồn cho phần giải thích. Kết luận chỉ đúng với tập test 173 mẫu này.

Giai đoạn 3 thử TF–IDF theo unigram, unigram–bigram, character 3–5 gram và character-within-word (`char_wb`) 3–5 gram, mỗi loại với cả hai bộ phân loại. Song song, 12 cấu hình SVM được chấm bằng stratified five-fold cross-validation chỉ trên tập train. `char_wb` kết hợp LinearSVC có F1 phishing trung bình CV cao nhất (0,9521), nhưng trên test nó giống hệt baseline word-level đến chữ số thứ tư. Test chỉ có một split cố định và rất nhỏ.

Giai đoạn 4 chọn 20 tin từ 173 mẫu test, gồm cả 5 lỗi của LinearSVC, cả 12 mẫu NB và SVM bất đồng, và vài mẫu bổ sung theo quy tắc đã lưu. Mỗi tin được Gemini (`gemini-3.8-flash`) giải thích theo hai cách, tổng cộng 40 output JSON hợp lệ; nhãn thật không có trong prompt. Hai cách là LLM-only (chỉ có SMS và nhãn dự đoán) và có dẫn chứng (Evidence-guided, có thêm decision score và đóng góp của từng feature). Một lượt chấm bằng ChatGPT trên thang 1–5 cho kết quả: giải thích có dẫn chứng cao hơn về độ đầy đủ (+0,95) và độ hữu ích (+1,00), và cả hai còn ý nghĩa sau hiệu chỉnh Holm. Điểm đúng sự thật thấp hơn 0,35, nhưng chênh lệch này mất ý nghĩa sau hiệu chỉnh. Người chấm là AI chứ không phải người, nội dung giải thích có thể làm lộ phương pháp, và 20 mẫu được chọn thiên về ca khó. Vì vậy chưa thể nói giải thích có dẫn chứng tốt hơn với người dùng thật.

**Từ khóa:** smishing; SMS phishing; TF–IDF; Multinomial Naive Bayes; LinearSVC; giải thích mô hình; LLM; Gemini; đánh giá ghép cặp.

## Mục lục

1. [Giới thiệu](#chương-1-giới-thiệu)  
2. [Cơ sở lý thuyết và tổng quan nghiên cứu](#chương-2-cơ-sở-lý-thuyết-và-tổng-quan-nghiên-cứu)  
3. [Phương pháp nghiên cứu](#chương-3-phương-pháp-nghiên-cứu)  
4. [Triển khai hệ thống](#chương-4-triển-khai-hệ-thống)  
5. [Kết quả thực nghiệm](#chương-5-kết-quả-thực-nghiệm)  
6. [Thảo luận và phân tích lỗi](#chương-6-thảo-luận-và-phân-tích-lỗi)  
7. [Hạn chế và hướng phát triển](#chương-7-hạn-chế-và-hướng-phát-triển)  
8. [Kết luận](#chương-8-kết-luận)  
9. [Tài liệu tham khảo](#tài-liệu-tham-khảo)  
10. [Phụ lục](#phụ-lục)

## Danh mục hình

1. Quy trình kiểm soát dữ liệu và chia tập (`results/final_report/figures/preprocessing_flow.png`).
2. Phân bố lớp sau tiền xử lý (`results/final_report/figures/class_distribution.png`).
3. Pipeline baseline (`results/final_report/figures/baseline_pipeline.png`).
4. Ma trận nhầm lẫn (`results/final_report/figures/confusion_matrices.png`).
5. So sánh baseline (`results/final_report/figures/baseline_metrics.png`).
6. Thiết kế paired comparison của Giai đoạn 4 (`results/final_report/figures/explanation_design.png`).
7. So sánh điểm AI theo sáu tiêu chí (`results/stage4/figures/stage4_ai_score_comparison.png`).

## Danh mục bảng

1. Kiểm kê tài liệu và evidence map.
2. Các câu hỏi nghiên cứu.
3. Audit và từng bước xử lý dataset.
4. Cấu hình hai baseline.
5. Các biểu diễn TF–IDF trong Giai đoạn 3.
6. Kết quả baseline trên tập test.
7. Bất đồng giữa NB và SVM.
8. Cấu hình sinh giải thích Giai đoạn 4.
9. Rubric đánh giá giải thích.
10. Điểm AI và kiểm định ghép cặp.
11. Phân tích các mẫu định tính S01, S05, S11, S14, S19, S20.
12. Evidence map theo chương.

## Danh mục từ viết tắt

| Từ viết tắt | Ý nghĩa |
|---|---|
| API | Giao diện lập trình ứng dụng |
| CV | Cross-validation, kiểm định chéo |
| FN / FP | False Negative / False Positive |
| IDF | Inverse Document Frequency |
| LLM | Large Language Model, mô hình ngôn ngữ lớn |
| ML | Machine Learning, học máy |
| NLP | Natural Language Processing, xử lý ngôn ngữ tự nhiên |
| SMS | Short Message Service |
| SVM | Support Vector Machine |
| TF | Term Frequency |
| TF–IDF | Term Frequency–Inverse Document Frequency |
| XAI | Explainable Artificial Intelligence |

# Chương 1. Giới thiệu

## 1.1. Bối cảnh nghiên cứu

Smishing là hành vi lừa đảo sử dụng SMS để mạo danh một bên đáng tin cậy hoặc tạo tình huống nhằm khiến người nhận bấm liên kết, gọi điện, cung cấp thông tin hay thực hiện hành động có hại. Phân biệt tin lừa đảo với thông báo thật không đơn giản chỉ bằng cách tìm một từ khóa. Tin giao hàng hợp lệ cũng có thể chứa đường dẫn và lời nhắc trả phí; cảnh báo bảo mật có thể nhắc đến OTP, khóa SIM hay KYC để hướng dẫn người nhận tránh lừa đảo; một SMS phishing có thể cố ý bắt chước cách viết thông báo dịch vụ. Do đó, lỗi phân loại có thể đến từ nội dung ngắn, thiếu ngữ cảnh, URL không thể kiểm tra chỉ bằng chuỗi hiển thị, văn bản đa ngôn ngữ, lỗi mã hóa và các nhãn dữ liệu không đồng nhất.

NLP và học máy cung cấp cách biểu diễn văn bản thành vector số để phân lớp. TF–IDF là baseline gọn nhẹ, dễ tái lập và thường thích hợp để lập đường chuẩn trên văn bản. Naive Bayes và SVM đại diện cho hai cách học khác nhau: một bên ước lượng xác suất lớp dựa trên giả định độc lập có điều kiện; bên kia tìm siêu phẳng phân cách với biên lớn trong không gian đặc trưng. Nhưng nhãn dự đoán không cho biết vì sao một tin bị đánh dấu. Giải thích tốt giúp người dùng cân nhắc cảnh báo. Giải thích sai, hoặc nói quá chắc chắn, thì tạo ra niềm tin sai.

## 1.2. Động lực và khoảng cách với nghiên cứu gốc

Bài báo SmishX của Wang và cộng sự nghiên cứu phát hiện SMS phishing có giải thích bằng LLM-based agents [1]. Hệ thống không chỉ đọc văn bản SMS mà còn lấy thêm ngữ cảnh bên ngoài (URL redirect, thông tin tên miền, website, thương hiệu) làm căn cứ cho quyết định và lời giải thích. Paper phân biệt legitimate, spam và phishing, đồng thời đánh giá cả phân loại, chất lượng giải thích và tương tác người dùng. Tác giả báo cáo accuracy tổng thể 98,8% trên tập 1.200 tin và nghiên cứu người dùng tổng cộng N=175; các kết quả này thuộc thiết lập của paper, không phải kết quả của dự án hiện tại.

Chúng tôi chọn SmishX vì bài báo đặt hai việc cạnh nhau: phát hiện phishing và giải thích quyết định đó cho con người. Dự án này làm ít hơn nhiều. Baseline chỉ đọc nội dung SMS, phân loại nhị phân legitimate/phishing và không truy cập URL hay website. Phần giải thích dùng Gemini để diễn đạt dự đoán của một LinearSVC đã huấn luyện, trong hai trường hợp: có và không có bằng chứng về đóng góp của từng đặc trưng. Cái tên “SmishX” ở đây chỉ nói về nguồn cảm hứng, không có nghĩa kiến trúc hay năng lực tương đương hệ thống gốc.

## 1.3. Vấn đề nghiên cứu

Nghiên cứu xem xét hai bài toán liên quan nhưng không đồng nhất:

1. **Phân loại.** Với một SMS $x$, dự đoán nhãn $y\in\{0,1\}$, trong đó $0$ là hợp lệ và $1$ là phishing. Spam bị loại khỏi thí nghiệm nhị phân, nên hệ thống không phân biệt được spam với tin hợp lệ.
2. **Giải thích.** Từ SMS, nhãn LinearSVC dự đoán và (tùy điều kiện) tập bằng chứng lấy trực tiếp từ bộ phân loại, mô hình ngôn ngữ sinh một mô tả có cấu trúc. Mô tả này phải tách dấu hiệu ngôn ngữ nhìn thấy trong tin khỏi bằng chứng về phép tính của bộ phân loại.

Nghiên cứu không đánh giá độ an toàn vận hành, độ chính xác của URL, tác động lên hành vi người dùng hay khả năng triển khai ở nhà mạng. Những câu hỏi đó cần dữ liệu và nghiên cứu người dùng riêng.

## 1.4. Mục tiêu và câu hỏi nghiên cứu

Mục tiêu là kiểm toán dữ liệu; triển khai và so sánh hai baseline trên cùng split; đánh giá các biến thể biểu diễn TF–IDF; và khảo sát khả năng dùng LLM để trình bày giải thích LLM-only so với Evidence-guided cho cùng các SMS.

| Mã | Câu hỏi nghiên cứu | Phạm vi câu trả lời bằng dữ liệu hiện có |
|---|---|---|
| RQ1 | TF–IDF + MultinomialNB và TF–IDF + LinearSVC khác nhau thế nào trên split hiện tại? | Metrics, ma trận nhầm lẫn và tập bất đồng trên test 173 mẫu. |
| RQ2 | Biểu diễn từ/ký tự và tuning SVM ảnh hưởng ra sao trong Giai đoạn 3? | So sánh các cấu hình đã chạy; không suy rộng ngoài dataset/split. |
| RQ3 | Evidence-guided có thay đổi các khía cạnh chất lượng explanation so với LLM-only không? | Điểm của một người chấm AI trên 20 cặp, phân tích thăm dò. |
| RQ4 | Các lỗi phân loại và explanation cho thấy điều gì về giới hạn của hệ thống? | Phân tích các trường hợp đã lưu; không xác định nguyên nhân nhân quả phổ quát. |

## 1.5. Phạm vi, đóng góp và bố cục

Các đóng góp triển khai gồm: (i) audit và xử lý dataset ba nhãn thành bài toán nhị phân; (ii) hai pipeline baseline dùng cùng split và vectorizer; (iii) thí nghiệm biểu diễn/tuning trong Giai đoạn 3; (iv) phương pháp lấy đóng góp tuyến tính của feature cho SVM; (v) so sánh ghép cặp 40 lời giải thích sinh ra với cùng 20 SMS và không đưa nhãn thật vào prompt; và (vi) lưu dấu vết về cấu hình, prompt, kết quả, usage metadata, bảng đánh giá và notebook.

Kết quả chính: LinearSVC có recall và F1 phishing tốt hơn Naive Bayes trên tập test này, và giải thích có dẫn chứng được AI chấm cao hơn về độ đầy đủ và độ hữu ích. Dự án chưa có đánh giá bằng người, chưa tái lập agent của SmishX, chưa thử trên dataset hay ngôn ngữ khác, và chưa chứng minh giải thích giúp người dùng quyết định tốt hơn.

# Chương 2. Cơ sở lý thuyết và tổng quan nghiên cứu

## 2.1. Phishing, smishing và spam SMS

Phishing là hình thức lừa đảo dùng mạo danh hoặc thông điệp đánh lừa nhằm dẫn người nhận tới hành động gây hại. Smishing là phishing qua SMS. Spam SMS thường chỉ tin quảng bá không mong muốn, không mặc nhiên có yếu tố mạo danh hay đánh cắp thông tin. Sự phân biệt nhãn này có ý nghĩa thực nghiệm: gộp spam với phishing sẽ làm mô hình học một mục tiêu khác. Trong paper SmishX, ba nhãn được giữ riêng; dự án hiện tại bỏ spam và chỉ đánh giá hai lớp còn lại.

Dấu hiệu thường gặp gồm liên kết, yêu cầu xác minh, tạo áp lực thời gian, lời hứa lợi ích, mạo danh thương hiệu, yêu cầu mã/credential hoặc địa chỉ tên miền lạ. Nhưng mỗi dấu hiệu là tín hiệu có thể có, không phải quy tắc quyết định đầy đủ. URL hợp pháp cũng có thể được rút gọn; một thông điệp chống lừa đảo có thể chứa các từ “OTP” hay “SIM block”; và văn bản bất thường có thể bắt nguồn từ lỗi mã hóa. Bài toán cần cân bằng việc nhận ra tín hiệu với rủi ro diễn giải nhầm ngữ cảnh.

## 2.2. Phân loại văn bản và preprocessing

Trong phân loại văn bản có giám sát, tập huấn luyện gồm các cặp $(x_i,y_i)$. Bộ trích xuất đặc trưng biến chuỗi $x_i$ thành vector đặc trưng $\mathbf{x}_i$, rồi bộ phân loại học hàm $f(\mathbf{x}_i)$ để dự đoán nhãn. Với SMS, có thể dùng token từ, n-gram ký tự, dấu câu, URL, số điện thoại hoặc đặc trưng cấu trúc. Pipeline của dự án dùng TF–IDF theo từ với n-gram độ dài một và hai; Giai đoạn 3 mở rộng sang n-gram ký tự.

Hai khái niệm này dễ lẫn nên cần tách riêng. Audit dữ liệu/nhãn loại bản ghi không hợp lệ, trùng lặp hoặc nằm ngoài mục tiêu. Chuẩn hóa văn bản thì thay đổi chuỗi đầu vào trước khi đến vectorizer. Phần sau chỉ nêu những thao tác có trong notebook/script: đọc CSV theo cột SMS/label, chuẩn hóa nhãn `smishing` thành nhãn phishing nhị phân, khử trùng các cặp text–label giống nhau, loại spam, để TF–IDF học trên train. Dự án không lemmatize, stem, dịch, làm sạch URL hay chuẩn hóa Unicode thành một bước chung, nên báo cáo không mô tả những bước đó.

## 2.3. TF–IDF

Term Frequency (TF) cho biết term $t$ xuất hiện bao nhiêu lần trong tài liệu $d$. Inverse Document Frequency (IDF) giảm trọng số của term xuất hiện ở nhiều tài liệu. Với cấu hình `TfidfVectorizer` của scikit-learn dùng trong dự án, IDF làm trơn được tính như sau:

$$
\operatorname{IDF}(t)=\ln\left(\frac{1+n}{1+\operatorname{df}(t)}\right)+1.
$$

Trong đó, $n$ là số tài liệu train và $\operatorname{df}(t)$ là số tài liệu chứa term $t$. Khi `sublinear_tf=True`, tần suất thô được thay bằng tần suất dưới tuyến tính:

$$
\operatorname{TF}_{\mathrm{sub}}(t,d)=1+\ln\bigl(\operatorname{tf}(t,d)\bigr),\qquad \operatorname{tf}(t,d)>0.
$$

Trọng số TF–IDF trước chuẩn hóa là tích của hai thành phần này. Sau đó, vector của mỗi tài liệu được chuẩn hóa theo chuẩn $L_2$:

$$
\widetilde{v}_{t,d}=\operatorname{TF}_{\mathrm{sub}}(t,d)\,\operatorname{IDF}(t),\qquad
\mathbf{v}_d=\frac{\widetilde{\mathbf{v}}_d}{\lVert\widetilde{\mathbf{v}}_d\rVert_2}.
$$

Biểu diễn này hữu ích cho baseline vì nó vừa giảm ảnh hưởng của term phổ biến, vừa làm nổi term có tính phân biệt. Với SMS ngắn, unigram biểu diễn từng từ đơn, còn bigram giữ được một số cụm liền kề như “account verify”. N-gram ký tự giữ được một phần dấu hiệu chính tả, URL và biến thể chuỗi, nhưng làm tăng số chiều và có thể học các mẫu bề mặt không ổn định. Vectorizer chỉ được fit trên train rồi mới transform test, để từ vựng và tần suất của test không rò vào quá trình huấn luyện.

## 2.4. Multinomial Naive Bayes

Định lý Bayes viết:

$$
P(c\mid\mathbf{x})=\frac{P(\mathbf{x}\mid c)P(c)}{P(\mathbf{x})}.
$$

Multinomial Naive Bayes (MNB) giả định các feature từ xuất hiện độc lập có điều kiện theo lớp. Trong biểu diễn bag-of-words, quyết định lớp có thể viết dưới dạng:

$$
\hat{c}=\underset{c\in\mathcal{C}}{\arg\max}\left[\ln P(c)+\sum_{j=1}^{p}x_j\ln P(t_j\mid c)\right].
$$

Tham số làm trơn Laplace ($\alpha$) tránh xác suất bằng 0 cho feature chưa thấy trong lớp. MNB nhẹ, dễ huấn luyện và thường là baseline văn bản mạnh. Tuy nhiên, giả định độc lập là xấp xỉ; từ phủ định, trật tự và cấu trúc thông điệp không được mô hình hóa trực tiếp ngoài cách n-gram tạo feature. Cấu hình dự án dùng `MultinomialNB(alpha=1.0, fit_prior=True)` trên trọng số TF–IDF. TF–IDF không phải tần suất đếm thô, nhưng MNB có thể được áp dụng cho vector không âm như cấu hình triển khai này.

## 2.5. Linear Support Vector Machine

SVM tuyến tính tìm siêu phẳng tách hai lớp trong không gian đặc trưng. Hàm quyết định là:

$$
f(\mathbf{x})=\mathbf{w}^{\mathsf{T}}\mathbf{x}+b.
$$

Pipeline dự đoán phishing khi $f(\mathbf{x})>0$; giá trị âm nghiêng về legitimate. SVM tối đa hóa margin nhưng cho phép một số vi phạm, và tham số $C$ điều khiển mức đó: $C$ lớn phạt lỗi huấn luyện mạnh hơn, còn $C$ nhỏ chấp nhận nhiều vi phạm hơn để ưu tiên biên rộng. `LinearSVC` mặc định không trả xác suất đã hiệu chuẩn. Decision score chỉ cho biết mẫu nằm về phía nào và cách ranh giới bao xa, nên không thể đọc thành xác suất hay độ tin cậy.

Với văn bản thưa, LinearSVC là baseline phù hợp vì có thể xử lý vector chiều cao và học một biên tuyến tính. Mô hình có thể khai thác tổ hợp trọng số của từ và n-gram. Điểm yếu là phụ thuộc dữ liệu nhãn, chỉ học từ biểu diễn đã cho, không suy luận ngữ nghĩa sâu hay kiểm tra URL bên ngoài.

## 2.6. Chỉ số đánh giá

Với lớp phishing là lớp dương tính, confusion matrix gồm true positive (TP), false positive (FP), false negative (FN), true negative (TN). Trong ma trận dùng báo cáo, hàng là nhãn thật và cột là nhãn dự đoán. Các chỉ số:

$$
\operatorname{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN},\qquad
\operatorname{Precision}=\frac{TP}{TP+FP}.
$$

$$
\operatorname{Recall}=\frac{TP}{TP+FN},\qquad
F_1=2\,\frac{\operatorname{Precision}\cdot\operatorname{Recall}}{\operatorname{Precision}+\operatorname{Recall}}.
$$

Accuracy là tỷ lệ dự đoán đúng tổng thể nhưng có thể che lỗi của lớp thiểu số. Precision cho biết trong số cảnh báo phishing có bao nhiêu tin thật sự là phishing. Recall cho biết trong số phishing thật có bao nhiêu tin bị bắt. FN là phishing bị xếp vào legitimate, khi đó người dùng không nhận được cảnh báo. FP là tin hợp lệ bị cảnh báo, gây phiền và làm giảm niềm tin vào hệ thống. Với smishing, recall và FN cần được báo cáo cùng precision: giảm bỏ sót thường quan trọng hơn, nhưng cảnh báo sai vẫn phải đo. Một chỉ số đơn lẻ không đủ để quyết định có triển khai hay không.

## 2.7. XAI, faithfulness và chất lượng giải thích

XAI bao gồm cách trình bày yếu tố liên quan đến quyết định của mô hình. **Faithfulness** hỏi giải thích có phản ánh đúng hành vi/cơ chế mô hình hay không. **Factual correctness** hỏi các phát biểu trong giải thích có đúng so với SMS và nguồn bằng chứng hay không. Một lời giải thích có thể nêu đúng SMS nhưng không trung thành với classifier; hoặc mô tả đúng trọng số classifier nhưng chứa một diễn giải ngôn ngữ sai. **Relevance** đo mức tập trung vào quyết định; **consistency** đo độ ổn định/nhất quán giữa các giải thích; **completeness** đo độ bao quát những thành phần cần thiết; **usefulness** đo mức hỗ trợ người đọc cho mục đích của họ. Hữu ích không đồng nghĩa đúng sự thật; đúng sự thật cũng không tự động đồng nghĩa hữu ích.

Trong dự án, Evidence-guided đưa vào decision score, intercept và feature contribution; LLM-only chỉ nhận SMS và predicted label, rồi diễn đạt các dấu hiệu quan sát được cùng một suy luận ngôn ngữ. Prompt yêu cầu không gán dấu hiệu quan sát được thành nguyên nhân nội tại của LinearSVC khi không có evidence. Dù vậy, ràng buộc prompt không đảm bảo model luôn tuân thủ.

## 2.8. LLM trong sinh giải thích

LLM có thể tạo văn bản dễ đọc từ đầu vào có cấu trúc, nhưng có thể thêm diễn giải chưa được chứng minh, nhầm quan hệ nguyên nhân, hoặc suy diễn tính an toàn của URL. Evidence-guided grounding cung cấp căn cứ cụ thể hơn; đổi lại, nếu evidence không đầy đủ hoặc bản thân classifier sai, lời giải thích vẫn có thể trình bày một kết quả sai theo cách thuyết phục. Do đó, đánh giá cần tách tính đúng của nội dung, faithfulness với model, độ đầy đủ và usefulness. Trong giai đoạn này, ground-truth label chỉ được nối vào sau khi sinh để phân tích; prompt chính thức không chứa nhãn thật.

## 2.9. Nghiên cứu liên quan và khoảng trống

SmishX [1] kết hợp thông tin trích từ SMS với các công cụ lấy ngữ cảnh URL, domain, website và thương hiệu. Hệ thống dùng các prompt phân tích để phân biệt phishing, spam và legitimate, rồi viết một giải thích ngắn. Paper dùng 1.200 SMS: 622 legitimate, 259 phishing, 319 spam, trong đó 636 tin có URL. Accuracy toàn hệ thống là 98,8%. Trong nghiên cứu người dùng, độ chính xác nhận diện tăng từ 0,712 lên 0,928 sau khi người tham gia đọc giải thích, và SUS trung bình là 82,6. Với mẫu giải thích được đánh giá, completeness đạt 2,98/3 và factual consistency đạt 0,99. Paper cũng bàn đến rủi ro giải thích sai, cùng giới hạn về cách tuyển người dùng, giao diện và adversarial testing. Các số này thuộc môi trường và protocol của paper. Chúng tạo động lực cho hướng giải thích dựa trên bằng chứng, nhưng không so trực tiếp được với baseline nhị phân của dự án, hay với điểm AI ở Giai đoạn 4, vì pipeline, nhãn, ngữ cảnh và cách đánh giá đều khác.

Các nguồn trong Literature Survey gồm công trình về phát hiện smishing bằng ML [2], bộ dữ liệu SMS phishing [3], PhishE [4], ExplainableDetector cho SMS spam [5], KorSmishing Explainer tiếng Hàn [6], SpaLLM-Guard cho SMS spam [7], nghiên cứu khả năng người dùng phát hiện SMS phishing [8] và PhishAgent cho webpage phishing [9]. Chúng giải quyết các tác vụ và bộ dữ liệu khác nhau. Vì vậy, con số accuracy giữa các bài không được xếp hạng như benchmark chung. Một số nguồn khảo sát chỉ có metadata/tóm tắt hoặc không đủ toàn văn để xác minh chi tiết; báo cáo không đưa số liệu chưa kiểm tra vào phân tích định lượng.

Khe hở mà dự án nhắm tới không phải là thiếu thêm một mô hình đạt accuracy cao. Nó nằm ở chỗ giải thích ngôn ngữ nghe hợp lý khác với giải thích có căn cứ từ quyết định của classifier. Giai đoạn 4 so sánh hai cách trên cùng một mẫu, nhưng điểm số hiện có do AI chấm, nên đây mới chỉ là bước thanh lọc ban đầu.

# Chương 3. Phương pháp nghiên cứu

## 3.1. Thiết kế tổng quát

Nghiên cứu gồm bốn giai đoạn nối tiếp. Giai đoạn 1 tổng hợp tài liệu và xác định khác biệt giữa smishing, spam và legitimate. Giai đoạn 2 xử lý dataset nhị phân, huấn luyện baseline MNB và LinearSVC, lưu metrics và lỗi. Giai đoạn 3 so sánh các biến thể từ/ký tự và cấu hình SVM trên train bằng cross-validation, rồi đánh giá cấu hình trên test cố định. Giai đoạn 4 chọn 20 mẫu từ test và tạo 2 explanation/mẫu với điều kiện ghép cặp LLM-only/Evidence-guided; sau sinh, người chấm AI đánh giá mù theo 6 tiêu chí.

![Hình 1. Quy trình audit và chia tập dữ liệu](results/final_report/figures/preprocessing_flow.png)

![Hình 2. Phân bố lớp sau xử lý](results/final_report/figures/class_distribution.png)

## 3.2. Dataset và nguồn

Dataset CSV gốc nằm trong `data/dataset.csv`; cột sử dụng gồm `SMS`, `label` và các cột metadata `if_URL`, `if_phone`, `if_email`. Audit lưu trong `results/stage3/summary.json` ghi 1.200 bản ghi, không thiếu SMS/label, không có dòng malformed. Nhãn gốc phân bố 622 legitimate, 319 spam, 259 smishing. Các con số này mô tả tệp hiện tại đã kiểm tra; chúng không nhất thiết đồng nghĩa dataset ban đầu trong paper SmishX, dù cùng kích thước tổng 1.200.

Chỉ sử dụng trường SMS và label cho baseline theo pipeline đã lưu. Metadata URL/phone/email không được đưa như feature classifier trong báo cáo kết quả baseline. Nội dung SMS có thể đa ngôn ngữ, chứa URL, lỗi mã hóa hoặc xuống dòng. Dự án không xây dựng quy trình chuyển đổi ngôn ngữ hoặc kiểm chứng URL ngoài.

## 3.3. Audit và preprocessing

| Bước | Số lượng | Giải thích |
|---|---:|---|
| Dòng đọc được trong CSV | 1.200 | Số bản ghi đầu vào. |
| Dòng có cấu trúc hợp lệ | 1.200 | Không có dòng lỗi định dạng được phát hiện; 0 bị loại. |
| SMS/label thiếu | 0 | Không loại bản ghi do thiếu hai trường bắt buộc. |
| Trước khử trùng | 1.200 | Tất cả bản ghi hợp lệ. |
| Bản trùng cùng nội dung và nhãn bị loại | 25 | Giữ một bản cho mỗi nội dung–nhãn. |
| Bản ghi duy nhất sau dedup | 1.175 | Không có nhóm cùng nội dung khác nhãn. |
| Bản spam bị loại khỏi binary task | 312 | Số spam duy nhất sau dedup; nhãn spam gốc trước dedup là 319. |
| Tập nhị phân cuối | 863 | 610 legitimate + 253 smishing/phishing. |

Ánh xạ nhãn là `legitimate → 0`, `smishing → phishing → 1`; spam được bỏ khỏi thí nghiệm nhị phân. Không thay đổi bản ghi gốc trong dataset; đầu ra đã xử lý được lưu riêng. Giai đoạn 3 audit cung cấp SHA-256 cho dataset để định danh phiên bản đầu vào: `8d65e373b17477c34e8f1c619e6f59d249e8fca21276cabdd03a55d11a469285`.

Bản CSV được audit có 0 dòng lỗi, 25 bản trùng cùng nhãn và 0 nhóm xung đột. Báo cáo chỉ dùng các số này, và hash ở trên định danh đúng phiên bản dữ liệu đó.

## 3.4. Train/test split và kiểm soát leakage

Dữ liệu nhị phân được chia stratified với `test_size=0.2`, `random_state=42`. Train gồm 690 mẫu (488 legitimate, 202 phishing); test gồm 173 mẫu (122 legitimate, 51 phishing). Cả hai classifier được so sánh trên cùng các bản ghi test; TF–IDF được fit bên trong pipeline trên train rồi transform test. Điều này ngăn thông tin phân bố từ vựng của test tác động đến việc học vectorizer. Giai đoạn 3 dùng stratified five-fold CV trên train để chọn cấu hình, không dùng test để tuning. Test được xem là một lần đánh giá của cấu hình đã chọn.

## 3.5. Baseline và cấu hình TF–IDF

| Thành phần | MultinomialNB | LinearSVC |
|---|---|---|
| Vectorizer | TfidfVectorizer | TfidfVectorizer |
| Analyzer | word | word |
| N-gram range | (1, 2) | (1, 2) |
| `min_df` / `max_df` | 1 / 1.0 | 1 / 1.0 |
| `sublinear_tf` | True | True |
| Classifier | MultinomialNB | LinearSVC |
| Hyperparameter | `alpha=1.0`, `fit_prior=True` | `C=1.0`, `class_weight=None`, `max_iter=10000`, `random_state=42` |
| Train vocabulary | 10.863 feature | 10.863 feature |

Hai baseline giúp so sánh một classifier xác suất đơn giản với một bộ phân loại biên tuyến tính mạnh cho vector văn bản thưa. Dùng cùng vectorizer/split giúp giới hạn sự khác biệt vào classifier trong so sánh baseline. Lưu ý pipeline baseline NB và SVM được lưu ở các giai đoạn tương ứng; Giai đoạn 3 có cả thí nghiệm biến thể n-gram và tuning.

## 3.6. Experimentation and model selection

Giai đoạn 3 so sánh bốn biểu diễn: word unigram, word unigram–bigram, character 3–5 gram và `char_wb` 3–5 gram, mỗi loại với NB và LinearSVC. Ngoài ra, grid search dùng `SVC` trên TF–IDF word unigram–bigram để thử 12 cấu hình: $C\in\{0.1,1.0,10.0\}$, kernel `linear` hoặc `rbf`, và `class_weight=None` hoặc `balanced`. Cấu hình được chọn theo F1 phishing trung bình trong 5-fold CV trên tập train.

Hai cấu hình đứng hạng đầu đều có $C=10$ và kernel `linear`: một cấu hình dùng `class_weight=None`, cấu hình còn lại dùng `class_weight=balanced`. Cả hai đạt cùng F1 phishing ở từng fold và cùng điểm trung bình 0,9495. Bảng kết quả chỉ lưu điểm số nên không đủ căn cứ để giải thích vì sao hai cấu hình hòa nhau. Grid search trả về `class_weight=None` trong trường hợp này; đó không có nghĩa cấu hình này tốt hơn cấu hình `balanced`. Grid search dùng `SVC`, có thể thử cả kernel RBF; các thí nghiệm baseline/biểu diễn dùng `LinearSVC`, vốn chỉ có dạng tuyến tính. Tập test được giữ riêng: nó không tham gia CV hay quá trình chọn cấu hình, mà chỉ dùng để báo cáo kết quả holdout.

Riêng thí nghiệm biểu diễn, `char_wb` 3–5 kết hợp với `LinearSVC` đạt F1 phishing CV 0,9521. Đây là thí nghiệm khác với grid search nói trên, nên điểm số không mâu thuẫn với kết quả 0,9495. Trên test, `word_unigram`, `word_unigram_bigram` và `char_wb_3_5` đều đạt F1 0,9515. NB với word unigram đạt F1 0,8478 và recall 0,7647; với unigram–bigram, các chỉ số này lần lượt là 0,8352 và 0,7451. LinearSVC có recall cao hơn trên tập test và cung cấp score tuyến tính cùng hệ số feature để truy nguyên phép tính, nên được giữ làm mô hình nguồn cho phần giải thích.

## 3.7. Tính đóng góp đặc trưng của LinearSVC

Với một vector TF–IDF $\mathbf{x}$, LinearSVC có decision score:

$$
s(\mathbf{x})=\sum_{j=1}^{p}x_jw_j+b.
$$

Đóng góp của feature $j$ trong pipeline được định nghĩa là:

$$
\operatorname{contrib}_j=x_jw_j.
$$

Nếu lớp phishing được mã hóa là 1, đóng góp dương đẩy score về phía phishing, còn đóng góp âm đẩy score về phía legitimate. Intercept $b$ dịch toàn bộ quyết định, và nhãn dự đoán phụ thuộc vào dấu của tổng score. Vì $\mathbf{x}$ là vector thưa, chỉ những feature xuất hiện trong tin mới có đóng góp khác 0. Danh sách đóng góp dương/âm cho biết các thành phần của score tuyến tính, không cho biết từ hay URL đó độc hại ngoài đời. Audit Giai đoạn 4 ghi sai số tái dựng score lớn nhất bằng 0 và dự đoán khớp với Giai đoạn 3. Đó là kiểm tra số học, chưa xác nhận ý nghĩa ngôn ngữ.

## 3.8. Framework giải thích Giai đoạn 4

Hai điều kiện dùng đúng 20 SMS từ test 173:

- **LLM-only:** SMS + nhãn LinearSVC dự đoán; model sinh nội dung quan sát được, suy luận ngôn ngữ thận trọng và cảnh báo rằng suy luận này không chứng minh cơ chế classifier.
- **Evidence-guided:** SMS + nhãn dự đoán + decision score + các feature contribution thực tế theo chiều dương/âm + intercept, theo schema đã kiểm tra. Prompt yêu cầu nêu cả evidence ủng hộ và phản đối, không suy luận nhân quả vượt quá phép cộng tuyến tính.

Chọn mẫu gồm toàn bộ 5 lỗi LinearSVC và toàn bộ 12 bất đồng NB/SVM, sau đó bổ sung mẫu đúng theo quy tắc được lưu trong audit để đạt 20; số nhãn thật trong mẫu là 15 phishing, 5 legitimate. Đây là thiết kế có chủ đích nhằm xem xét ca khó/lỗi, không phải lấy mẫu ngẫu nhiên đại diện cho toàn test. Cùng SMS được chạy ở cả hai điều kiện để loại biến thiên nội dung mẫu khỏi so sánh. Ground truth không có trong prompt; log chính thức ghi 0 trường nhãn thật trong prompt.

![Hình 3. Thiết kế giải thích ghép cặp](results/final_report/figures/explanation_design.png)

## 3.9. Cấu hình LLM và đánh giá explanation

| Cấu hình | Giá trị ghi trong official summary |
|---|---|
| Model ID | `gemini-3.8-flash` |
| SDK | 3.9.0 |
| Temperature | 0 |
| Seed | 42 |
| Thinking level | LOW |
| Giới hạn output | 512 tokens |
| Output | JSON theo schema |
| Số request chính thức | 40; 20 điều kiện mỗi phương pháp |
| Pilot | 18 request không đưa vào kết quả chính |
| Input/output tokens | 29.699 / 7.829 (output gồm thinking metadata theo log) |
| Chi phí | Ước tính 0,051633 USD theo mức tham chiếu đã chỉ định; không phải hóa đơn; billing balance không được xác minh |

Rubric chấm từng explanation từ 1 đến 5 cho sáu tiêu chí:

| Tiêu chí | Câu hỏi đánh giá |
|---|---|
| Factual Correctness / Đúng sự thật | Các khẳng định về SMS và evidence có chính xác không? |
| Faithfulness / Trung thành | Giải thích có phản ánh nhãn và bằng chứng thực tế của classifier không? |
| Relevance / Liên quan | Nội dung có tập trung vào dấu hiệu cần giải thích không? |
| Consistency / Nhất quán | Các phần trong explanation có mâu thuẫn nhau không? |
| Completeness / Đầy đủ | Explanation có đủ thông tin cần thiết theo nhiệm vụ không? |
| Usefulness / Hữu ích | Người đọc có thể dùng explanation để hiểu cảnh báo một cách phù hợp không? |

Worksheet blind che tên phương pháp và xáo trộn thứ tự. Tuy nhiên, phần feature/score trong Evidence-guided có thể làm lộ điều kiện. Không có người đánh giá thứ hai; kết quả hiện có đến từ ChatGPT/người chấm AI, không phải rubric do chủ dự án chấm. Do đó, các điểm không được mô tả như human evaluation hay kết luận về usability với người dùng.

## 3.10. Phân tích thống kê

Với mỗi tiêu chí, tính trung bình và độ lệch chuẩn mẫu cho từng điều kiện, cùng chênh lệch ghép cặp $d_i=\mathrm{EG}_i-\mathrm{LLM}_i$. Kiểm định Wilcoxon signed-rank hai phía được dùng theo protocol đã lưu; các cặp có chênh lệch bằng 0 bị bỏ khỏi phép xếp hạng, còn các hạng bằng nhau được tính trung bình. P-value được hiệu chỉnh Holm trên sáu tiêu chí, với mức ý nghĩa danh nghĩa $0{,}05$.

Kiểm định phi tham số phù hợp hơn giả định chuẩn hóa điểm Likert, nhưng vẫn có giả định về phân bố chênh lệch đối xứng cho diễn giải signed-rank. Thang 1–5 là thứ bậc; cỡ mẫu 20 nhỏ; ceiling effects và ties đáng kể. Vì vậy, p-value là phân tích thăm dò và cần đọc cùng chênh lệch, phân bố cặp và giới hạn rater. Không suy diễn quan hệ nhân quả hoặc hiệu quả người dùng từ điểm AI này.

# Chương 4. Triển khai hệ thống

## 4.1. Môi trường và công nghệ

Notebook và metadata kết quả ghi Python 3.11.18; pandas 3.1.2; NumPy 2.4.6; scikit-learn 1.9.1; matplotlib 3.11.2; seaborn 0.13.2; joblib 1.6.0. Các phiên bản trên phản ánh môi trường ghi trong kết quả baseline; không khẳng định mọi phiên chạy notebook ở thời điểm khác dùng nguyên trạng thư viện. Giai đoạn 4 dùng Gemini SDK 3.9.0 theo log. API key không được ghi trong báo cáo hoặc log đã kiểm tra.

## 4.2. Cấu trúc pipeline baseline

![Hình 4. Pipeline baseline phân loại](results/final_report/figures/baseline_pipeline.png)

Notebook Giai đoạn 2 tạo pipeline gồm `TfidfVectorizer` và classifier tương ứng. `Pipeline.fit(X_train, y_train)` fit vectorizer và classifier tuần tự chỉ trên train. Khi dự đoán test, pipeline transform văn bản bằng vocabulary/IDF đã học rồi gọi classifier. Mô hình và vectorizer được lưu cùng trong pickle để tái sử dụng. Các artifact chính gồm `models/tfidf_naive_bayes.pkl`, `models/tfidf_svm.pkl`, metrics JSON, classification report, misclassified samples và các biểu đồ.

## 4.3. Triển khai lựa chọn/tuning

Script Giai đoạn 3 dùng manifest/split để giữ các bản ghi train/test nhất quán; các cấu hình vectorizer và classifier được đánh giá trong vòng lặp/CV. Kết quả tổng hợp nằm trong `results/stage3/experiment_details.json`, `representation_metrics.csv`, `svm_hyperparameter_cv.csv`, `summary.json` và notebook đã lưu output. Các chỉ số ở báo cáo này được đọc từ artifacts đó, không được dựng lại để khớp với một kết luận.

## 4.4. Tạo model evidence và tích hợp Gemini

Giai đoạn 4 nạp model `models/tfidf_svm.pkl`, lấy vector TF–IDF cho 20 SMS, nhân từng chiều vector với hệ số LinearSVC và cộng intercept. Audit xác nhận max reconstruction error 0.0 và predictions khớp với Stage3. Hai phương pháp gọi cùng model; chỉ payload evidence khác nhau. Kết quả được lưu ở CSV chính thức, JSONL log, bảng mù và workbook phân tích. Metadata gồm request count, model ID, token usage và ước tính chi phí. Pilot riêng gồm 18 request và bị loại khỏi phân tích chính như yêu cầu.

## 4.5. Tái lập và khả năng truy xuất

Người đọc có thể lần từ báo cáo đến notebook/scripts và output tương ứng qua các đường dẫn tương đối trong phụ lục. `Stage_3_Experimentation_Analysis.ipynb` chứa phân tích Giai đoạn 3; `Stage_4_LLM_Explanation.ipynb` chứa quy trình sinh; `Stage_4_Analysis.ipynb` chứa phân tích các điểm AI. Bản báo cáo này không ghi đè các report theo giai đoạn hay dữ liệu thực nghiệm gốc. Tệp dataset, prompt, official log, evidence nội bộ và workbook được giữ tại vị trí hiện có; một số nội bộ có thể chứa nội dung tin nhắn/nhãn và không nên công khai tùy tiện.

# Chương 5. Kết quả thực nghiệm

## 5.1. Kết quả xử lý dữ liệu và phân bố lớp

Sau tiền xử lý, 863 mẫu còn lại gồm 610 legitimate (70,68%) và 253 phishing (29,32%). Tập train có 488 legitimate và 202 phishing; test có 122 legitimate và 51 phishing. Tập nhị phân mất cân bằng vừa phải; accuracy vì thế cần được đọc cùng recall/F1 theo lớp phishing. Không có dữ liệu spam trong các số liệu phân loại binary ở các bảng sau.

## 5.2. Kết quả baseline trên cùng tập test

| Mô hình | Accuracy | Precision phishing | Recall phishing | F1 phishing | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MultinomialNB | 0,9133 | 0,9500 | 0,7451 | 0,8352 | 120 | 2 | 13 | 38 |
| LinearSVC | **0,9711** | 0,9423 | **0,9608** | **0,9515** | 119 | 3 | **2** | 49 |

![Hình 5. Ma trận nhầm lẫn hai baseline](results/final_report/figures/confusion_matrices.png)

![Hình 6. So sánh metrics baseline](results/final_report/figures/baseline_metrics.png)

LinearSVC có accuracy cao hơn 5,78 điểm phần trăm (97,11% so với 91,33%) và recall phishing cao hơn 21,57 điểm phần trăm (96,08% so với 74,51%). Precision phishing của NB cao hơn 0,77 điểm phần trăm (95,00% so với 94,23%); vì vậy SVM cải thiện recall/F1 trên split này với một false positive tăng thêm và precision giảm nhẹ. Sự đánh đổi là đáng chú ý trong vận hành: cảnh báo phishing bị bỏ sót giảm từ 13 xuống 2, nhưng số legitimate bị gắn nhầm phishing tăng từ 2 lên 3. Độ lớn và chi phí thực tế của hai loại lỗi cần được xác định theo ứng dụng, chưa có user/operational study trong dự án.

## 5.3. Thí nghiệm biểu diễn Giai đoạn 3

| Biểu diễn | Classifier | Precision phishing | Recall phishing | F1 phishing |
|---|---|---:|---:|---:|
| word unigram | Naive Bayes | 0,9512 | 0,7647 | 0,8478 |
| word unigram | LinearSVC | 0,9423 | 0,9608 | 0,9515 |
| word unigram + bigram | Naive Bayes | 0,9500 | 0,7451 | 0,8352 |
| word unigram + bigram | LinearSVC | 0,9423 | 0,9608 | 0,9515 |
| char 3–5 | Naive Bayes | 0,9444 | 0,6667 | 0,7816 |
| char 3–5 | LinearSVC | 0,9600 | 0,9412 | 0,9505 |
| char_wb 3–5 | Naive Bayes | 0,9487 | 0,7255 | 0,8222 |
| char_wb 3–5 | LinearSVC | 0,9423 | 0,9608 | 0,9515 |

Các điểm hiển thị không cho thấy unigram–bigram cải thiện SVM so với unigram; cả hai cho cùng metrics test. `char` SVM giảm recall nhẹ so với word và F1 thấp hơn 0,0010; `char_wb` khớp word-level ở các metrics được lưu. Với NB, các cấu hình ký tự kém hơn word unigram theo recall/F1 trên split này. Kết quả CV và test không được trộn: CV hỗ trợ chọn cấu hình trên train, test cung cấp một quan sát holdout duy nhất.

## 5.4. Phân tích bất đồng giữa baseline

Hai mô hình bất đồng trên 12 mẫu test (`baseline_disagreements.csv`). LinearSVC đúng ở 11 mẫu, NB đúng ở 1 mẫu. Ở 11 mẫu kia NB đều bỏ sót phishing: tin tuyển dụng giả có URL Wix, SMS đòi xác minh ví MetaMask qua URL rút gọn, và các tin giao hàng hay khuyến mãi lừa đảo. Mẫu duy nhất NB đúng là S01, một cảnh báo chống lừa đảo hợp lệ.

S01 nhắc đến fraud, SIM block, KYC, OTP và có cả trang báo cáo cybercrime, nên SVM gắn nhãn phishing còn NB dự đoán đúng legitimate. Từ nhạy cảm và URL tự chúng không mang lập trường gì. Mô hình bag-of-words có thể đánh đồng lời cảnh báo về lừa đảo với chính tin lừa đảo. Cả 12 mẫu này được dùng lại ở Giai đoạn 4, nên nhận xét về giải thích trên 20 SMS cũng chịu ảnh hưởng của việc mẫu thiên về ca khó.

## 5.5. Kết quả sinh explanation

Official summary ghi 20 SMS, 40 request, 40 JSON hợp lệ; 20 output LLM-only và 20 Evidence-guided. Cả hai điều kiện dùng cùng SMS. Không có ground truth trong prompt, pilot 18 request không được nhập vào kết quả chính thức. Log ghi model `gemini-3.8-flash`, temperature 0, seed 42, thinking LOW, output token limit 512, schema JSON. Mức chi phí tham chiếu được tính 0,051633 USD từ token usage 29.699 input và 7.829 output, nhưng chính log đánh dấu đây là ước tính chứ không phải invoice; billing balance không được xác minh.

## 5.6. Kết quả AI-based evaluation

| Tiêu chí | LLM-only mean ± SD | Evidence-guided mean ± SD | Δ EG−LLM | EG cao / hòa / thấp | p exact | p Holm |
|---|---:|---:|---:|---:|---:|---:|
| Đúng sự thật | 4,30 ± 0,57 | 3,95 ± 0,22 | −0,35 | 0 / 13 / 7 | 0,015625 | 0,0625 |
| Trung thành | 3,95 ± 0,22 | 4,00 ± 0,00 | +0,05 | 1 / 19 / 0 | 1,000000 | 1,000000 |
| Liên quan | 4,95 ± 0,22 | 4,95 ± 0,22 | 0,00 | 0 / 20 / 0 | 1,000000 | 1,000000 |
| Nhất quán | 4,90 ± 0,45 | 4,95 ± 0,22 | +0,05 | 1 / 19 / 0 | 1,000000 | 1,000000 |
| Đầy đủ | 3,95 ± 0,22 | 4,90 ± 0,31 | +0,95 | 19 / 1 / 0 | 0,0000038 | 0,0000191 |
| Hữu ích | 3,95 ± 0,22 | 4,95 ± 0,22 | +1,00 | 20 / 0 / 0 | 0,0000019 | 0,0000114 |

Chỉ đầy đủ và hữu ích có p Holm dưới 0,05. Đúng sự thật có p hai phía chưa hiệu chỉnh là 0,0156 nhưng sau Holm còn 0,0625, trong khi trung bình của Evidence-guided thấp hơn. Trung thành và nhất quán gần chạm trần ở cả hai phương pháp, còn liên quan bằng nhau trong cả 20 cặp. Nhiều cặp hòa nên các phép kiểm định ở những tiêu chí này gần như không mang thông tin. Bảng chưa đủ để kết luận phương pháp nào tốt hơn toàn diện, hay người dùng thật sẽ chấm giống vậy.

![Hình 7. So sánh điểm AI của hai phương pháp giải thích](results/stage4/figures/stage4_ai_score_comparison.png)

# Chương 6. Thảo luận và phân tích lỗi

## 6.1. Hiệu năng baseline

Trên test, LinearSVC giảm FN từ 13 xuống 2 và tăng TP từ 38 lên 49, đổi lại FP tăng từ 2 lên 3. Một cách hiểu hợp lý là biên tuyến tính học từ trọng số TF–IDF bắt được nhiều phishing hơn NB ở split này. SVM tối ưu margin trong không gian đặc trưng, còn MNB cộng log-likelihood với giả định độc lập, nên hai mô hình khác nhau ở cách vạch ranh giới. Nhưng dự án không có ablation hay nhiều split để quy chênh lệch cho riêng một yếu tố, nên đây chỉ là giải thích khả dĩ.

Precision của NB nhỉnh hơn vì khi nó đã báo phishing thì thường đúng, nhưng recall thấp rõ rệt: nó bỏ sót 13 trong 51 tin phishing. Vì vậy accuracy hay precision riêng lẻ không đủ để đánh giá bộ lọc phishing. Nếu ưu tiên giảm bỏ sót, SVM hợp lý hơn trên kết quả hiện tại. Nếu chi phí cảnh báo sai cao, cần một phân tích cost-sensitive riêng.

## 6.2. False negative của SVM

LinearSVC bỏ sót hai tin, S14 và S19. S14 hướng dẫn đăng ký để theo dõi giao dịch và gửi hai liên kết rút gọn để tải app iOS/Android; decision score −0,1332 nghiêng về legitimate vì các đặc trưng hướng phishing không vượt được intercept và các feature kéo ngược. S19 nói về mật khẩu số định kỳ, có domain `wap.mobsi.com` và hướng dẫn dùng điện thoại; score −0,2639. Ở S19, các token `password`, `not`, `phone` cùng intercept âm kéo về legitimate, còn `com` và `your` kéo ngược lại nhưng không đủ. Cả hai tin đều đọc như thông báo dịch vụ. Pipeline không kiểm tra domain bên ngoài, nên không thể nói classifier đã đánh giá độ an toàn của link.

## 6.3. False positive của SVM

SVM báo nhầm ba tin: S01, S11 và S20. S01 là cảnh báo chống lừa đảo nhắc SIM block, KYC, OTP, dặn không gọi lại và dẫn tới cybercrime.gov.in (score +0,1814). S11 là văn bản lỗi mã hóa có URL `smartjaluzi.com` (+2,6523). S20 là SMS tiếng Nga lỗi mã hóa về giao hàng/trả trước, URL `hm.ru/SrPgEJ` (+0,2336). Mô hình phản ứng với token, link và cấu trúc đã học, nhưng chưa phân biệt được vai trò cảnh báo, ký tự lỗi và ngữ cảnh thương hiệu. FP ở đây là lỗi so với nhãn trong dataset. Không thể suy ra mọi URL trong các tin này an toàn hay độc hại ngoài đời.

## 6.4. So sánh LLM-only và Evidence-guided

Điểm AI cho thấy Evidence-guided hơn ở hai tiêu chí: đầy đủ và hữu ích. Đổi lại, điểm đúng sự thật thấp hơn. Cách này thường nêu score, intercept và feature ở cả hai hướng, nên giải thích được vì sao tổng score vượt qua ranh giới. Nhưng rubric do chính một LLM chấm có thể thưởng cho độ chi tiết và con số, điều đó chưa nói lên giá trị với người dùng. Trung thành và liên quan gần chạm trần ở cả hai điều kiện, nên khó phân biệt.

Sau Holm, faithfulness không khác biệt, nên chưa thể nói bằng chứng làm giải thích trung thành hơn. Điểm đúng sự thật thấp hơn cũng không đạt ý nghĩa thống kê. Điểm hữu ích tăng chỉ là tín hiệu thăm dò: nó chưa cho thấy người dùng hiểu tốt hơn, quyết định tốt hơn hay ít bị lừa hơn. Muốn biết điều đó cần ít nhất hai người chấm, có quy trình giải quyết bất đồng và đo độ tin cậy giữa người chấm.

## 6.5. Các trường hợp định tính

| Mẫu | Loại | Nội dung chính và lỗi quan sát | Ý nghĩa phân tích |
|---|---|---|---|
| S01 | FP | Cảnh báo chống lừa đảo hợp lệ có SIM/KYC/OTP và URL báo cáo; SVM score +0,1814. LLM-only suy luận ngôn ngữ có thể khiến classifier dự đoán vậy, dù không có evidence model trong prompt. | Lập trường phủ định/cảnh báo không được mã hóa đầy đủ trong bag-of-words; cần tránh explanation nhận dấu hiệu quan sát thành nguyên nhân classifier. |
| S05 | TP | Tin tuyển dụng giả với mức lương 750 USD/tuần, link Wix; score +0,5328. LLM-only nói dấu hiệu có thể khớp feature LinearSVC đã học, vượt quá bằng chứng điều kiện LLM-only có. | Prompt guardrail không đảm bảo loại bỏ overclaim nội tại; phải đánh giá claim cụ thể. |
| S11 | FP | Văn bản lỗi mã hóa và URL `smartjaluzi.com`; score +2,6523. LLM-only gọi line break là ký tự điều khiển không chuẩn. | Dấu hiệu định dạng không tương đương bằng chứng phishing; chất lượng mã hóa làm tăng bất định. |
| S14 | FN | Tin hướng dẫn quản lý giao dịch, hai link rút gọn tải app; score −0,1332. | Các từ/cụm mang sắc thái dịch vụ và intercept âm có thể thắng tín hiệu URL trong mô hình tuyến tính. |
| S19 | FN | SMS mật khẩu hàng tháng, domain wap, hướng dẫn dùng điện thoại; score −0,2639. | Một model tuyến tính có thể xem từ ngữ “password/phone” theo trọng số học từ corpus và vẫn dự đoán legitimate. |
| S20 | FP | SMS tiếng Nga lỗi mã hóa, thông báo giao hàng/trả trước, link hm.ru; score +0,2336. LLM-only gọi URL là rút gọn nhưng không có kiểm tra redirect. | Cần phân biệt mô tả chuỗi link với kết luận về redirect/an toàn URL. |

Nội dung và điểm trong bảng lấy từ báo cáo Giai đoạn 4, log và model evidence nội bộ. Chúng tôi đã đối chiếu 20 output Evidence-guided với model evidence đã lưu: decision score và feature được nêu đều khớp, và phép cộng contribution + intercept khớp ở các trường hợp kiểm tra. Việc này chưa xác minh mọi diễn giải ngôn ngữ hay mọi nhận xét của AI chấm điểm.

## 6.6. Trả lời câu hỏi nghiên cứu

**RQ1:** LinearSVC tốt hơn về accuracy, recall/F1 phishing và FN trên test; NB có precision phishing nhỉnh hơn nhẹ và ít FP hơn một mẫu. Kết luận giới hạn ở một split 173 mẫu.

**RQ2:** Trong các biểu diễn đã chạy, SVM đạt các kết quả test gần tương đương ở word unigram, word unigram–bigram và char_wb 3–5; character 3–5 thấp hơn nhẹ. NB word unigram tốt nhất trong bốn cấu hình đã báo cáo. CV hỗ trợ lựa chọn, nhưng một tập test không đo độ biến thiên giữa split.

**RQ3:** Trong AI ratings ghép cặp, Evidence-guided có điểm đầy đủ/hữu ích trung bình cao hơn và khác biệt còn ý nghĩa sau Holm; faithfulness gần như hòa; relevance bằng nhau; factual correctness có trung bình thấp hơn nhưng không còn ý nghĩa sau Holm. Đây không phải đánh giá con người và blind không tuyệt đối.

**RQ4:** Lỗi model cho thấy SMS hợp lệ có thể chứa từ/URL nhạy cảm, còn SMS phishing có thể mang phong cách thông báo dịch vụ. Evidence-guided có thể tường minh hóa score nhưng không sửa phân loại sai; LLM-only vẫn có nguy cơ suy diễn cách model hoạt động hoặc tình trạng link.

# Chương 7. Hạn chế và hướng phát triển

## 7.1. Dataset và khái quát hóa

Dataset có 863 mẫu binary sau lọc, lấy từ một corpus có sẵn; dự án không xác minh tính đại diện theo thời gian, quốc gia, nhà mạng, ngôn ngữ hay nhóm người dùng. Chỉ một split train/test cố định được dùng làm kết quả holdout chính. Trùng lặp bị xử lý trước split, nhưng một corpus nhỏ vẫn có thể chứa các mẫu gần giống/nguồn chiến dịch chung. Do đó, kết quả không chứng minh mô hình tổng quát cho SMS mới hoặc ngoài corpus.

## 7.2. Giới hạn của biểu diễn và baseline

TF–IDF không đọc sâu ngữ nghĩa, phủ định, ngữ cảnh hội thoại, thương hiệu hoặc đích URL. MNB giả định độc lập feature; LinearSVC có biên tuyến tính và score không phải xác suất. Chưa hiệu chuẩn xác suất, chưa chọn ngưỡng theo chi phí, chưa thử transformer hay classifier ba lớp trong thực nghiệm. Binary task loại spam, nên không đánh giá khả năng phân biệt spam quảng bá với phishing.

## 7.3. Giới hạn evaluation

Test chỉ có 173 mẫu và một split, nên khoảng tin cậy của nhiều chỉ số khá rộng, trong khi báo cáo chỉ đưa điểm ước lượng. Chưa có bootstrap CI, repeated split, temporal holdout hay external test set. Các cấu hình Giai đoạn 3 cùng được xem trên một tập test, nên nếu chọn cấu hình theo kết quả holdout thì sẽ có selection bias. Quy trình chọn chính thức cần dựa vào CV trên train và khóa test trước khi phân tích.

## 7.4. Giới hạn explanation/LLM

Giai đoạn 4 dùng một model dịch vụ với một cấu hình và 20 SMS. LLM có thể biến dấu hiệu quan sát thành nguyên nhân dự đoán hoặc gọi URL là rút gọn/an toàn/nguy hiểm khi chưa có kiểm tra. Evidence-guided phụ thuộc vào feature evidence và nhãn của SVM; nó giải thích phép tính, không chứng minh label đúng. Một số claim có thể cần rà soát thủ công ở cấp từng câu. Request/chi phí được log, nhưng chi phí là ước tính theo giá tham chiếu, billing không xác minh; không có phép đo latency hay robustness khi API/tool lỗi.

Mẫu 20 được chọn có chủ đích từ lỗi và bất đồng, với phân bố nhãn lệch 15:5. Kết quả không đại diện cho toàn test. Chỉ một người chấm AI đã chấm; không có human evaluation, agreement hay inter-rater reliability. Dù mã phương pháp bị ẩn và thứ tự xáo trộn, feature score trong nội dung có thể làm lộ điều kiện. Likert ordinal, cỡ mẫu nhỏ, ceiling effects và ties làm giới hạn kiểm định. Không có cơ sở để khẳng định usefulness cho người thật hoặc Evidence-guided giảm hallucination tổng thể.

## 7.5. Hướng phát triển

1. Phiên bản hóa dataset và audit tự động; đối chiếu tệp gốc qua hash, giải thích chênh lệch số dòng/duplicate trước lần chạy tiếp.
2. Khóa test trước tuning; báo cáo repeated stratified CV, bootstrap confidence interval và kiểm tra temporal/cross-dataset; thêm subgroup có/không URL và theo ngôn ngữ.
3. Mở rộng sang ba lớp legitimate/spam/phishing nếu mục tiêu nghiên cứu cần phân biệt spam, với nhãn được adjudicate và metric macro/per-class.
4. So sánh cost-sensitive thresholds và calibration, công bố tradeoff FN/FP thay vì một lựa chọn threshold mặc định.
5. Với explanation, dùng hai hoặc nhiều người đánh giá độc lập, blind key kín, rubric có ví dụ neo, adjudication và inter-rater agreement; lấy mẫu ngẫu nhiên test song song với mẫu lỗi có chủ đích.
6. Đánh giá claim-level grounding: mỗi câu trỏ đến token/evidence/score; kiểm tra tự động phép cộng score và kiểm tra thủ công diễn giải. Đo consistency qua nhiều lần sinh và độ nhạy với prompt.
7. Nếu xây dựng agent theo SmishX, cần riêng threat model cho mở URL, SSRF, nội dung web không tin cậy, quyền riêng tư SMS, logging, độ trễ, chi phí và hành vi fallback. Đây là hướng đề xuất, chưa triển khai trong dự án.

# Chương 8. Kết luận

Dự án nối bốn giai đoạn thành một nghiên cứu thực nghiệm về phân loại smishing và giải thích dự đoán. Tập nhị phân cuối có 863 mẫu (610 legitimate, 253 phishing), lọc từ corpus ba nhãn 1.200 dòng sau khi bỏ 25 bản trùng cùng nhãn và 312 spam. Hai baseline dùng cùng split stratified seed 42 và cùng TF–IDF word unigram–bigram. LinearSVC đạt accuracy 0,9711, recall phishing 0,9608, F1 0,9515 và chỉ có 2 false negative. MNB đạt 0,9133, 0,7451, 0,8352 và 13 false negative. Precision của NB nhỉnh hơn một chút và FP ít hơn một mẫu. Vì ưu tiên là phát hiện phishing, LinearSVC được chọn làm nguồn cho phần giải thích.

Ở Giai đoạn 3, các biến thể từ/ký tự và việc tuning cho metrics test gần nhau. `char_wb` cùng SVM đứng đầu về CV, nhưng chưa đủ bằng chứng để nói khái quát hóa tốt hơn. Giai đoạn 4 sinh 40 giải thích theo thiết kế ghép cặp trên 20 tin giống nhau, không gửi nhãn thật, loại bỏ pilot và lưu usage. Điểm AI cho Evidence-guided cao hơn về đầy đủ và hữu ích sau Holm, không có lợi thế về đúng sự thật, và gần hòa về trung thành. Chưa có người chấm, nên kết quả này chưa nói được giá trị với người dùng.

Giá trị thực tế của dự án nằm ở pipeline baseline tái lập được, quy trình audit kiểm tra được, phân tích cụ thể các false negative/false positive và phép so sánh giải thích có căn cứ từ decision score. Dự án chưa tái triển khai SmishX, chưa đánh giá người dùng, chưa kiểm chứng URL/ngữ cảnh, chưa benchmark trên nhiều tập dữ liệu và chưa xác nhận an toàn vận hành. Kết luận chắc nhất là LinearSVC vượt MNB về recall/F1 phishing trên test hiện tại. Tín hiệu từ Evidence-guided còn cần dữ liệu và người đánh giá độc lập để xác nhận.

# Tài liệu tham khảo

[1] Y. Wang, H. Zhai, C. Wang, Q. Hao, N. A. Cohen, R. Foulger, J. A. Handler, and G. Wang, “Can You Walk Me Through It? Explainable SMS Phishing Detection using LLM-based Agents,” *21st Symposium on Usable Privacy and Security (SOUPS 2025)*, 2025, pp. 37–52. [PDF chính thức](https://www.usenix.org/system/files/soups2025-wang.pdf).

[2] C. Balim and E. Şora Günal, “Automatic Detection of Smishing Attacks by Machine Learning Methods,” *1st International Informatics and Software Engineering Conference (UBMYK/IISEC)*, 2019. DOI: [10.1109/UBMYK48245.2019.8965429](https://doi.org/10.1109/UBMYK48245.2019.8965429). Các chi tiết benchmark không được trích do chưa xác minh toàn văn trong literature survey.

[3] S. Mishra and D. Soni, “SMS Phishing Dataset for Machine Learning and Pattern Recognition,” *SoCPaR 2022*, Lecture Notes in Networks and Systems, pp. 597–604, 2022/2023. DOI: [10.1007/978-3-031-27524-1_57](https://doi.org/10.1007/978-3-031-27524-1_57).

[4] H. El Karhani, R. Al Jamal, Y. Bou Samra, I. H. Elhajj, and A. Kayssi, “Phishing and Smishing Detection Using Machine Learning,” *IEEE International Conference on Cyber Security and Resilience (CSR)*, 2023. [IEEE Xplore](https://ieeexplore.ieee.org/document/10224954).

[5] M. A. Uddin, M. N. Islam, L. Maglaras, H. Janicke, and I. H. Sarker, “ExplainableDetector: Exploring Transformer-based Language Modeling Approach for SMS Spam Detection with Explainability Analysis,” arXiv:2405.08026, 2024. [arXiv](https://arxiv.org/abs/2405.08026).

[6] Y. Lee and D. Han, “KorSmishing Explainer: A Korean-centric LLM-based Framework for Smishing Detection and Explanation Generation,” *EMNLP 2024 Industry Track*, pp. 642–656, 2024. DOI: [10.18653/v1/2024.emnlp-industry.47](https://doi.org/10.18653/v1/2024.emnlp-industry.47).

[7] M. Salman, M. Ikram, N. Basta, and M. A. Kaafar, “SpaLLM-Guard: Pairing SMS Spam Detection Using Open-source and Commercial LLMs,” arXiv:2501.04985, 2025. [arXiv](https://arxiv.org/abs/2501.04985).

[8] D. Timko, D. Hernandez Castillo, and M. L. Rahman, “A Quantitative Study of SMS Phishing Detection,” arXiv:2311.06911, 2023. [arXiv](https://arxiv.org/abs/2311.06911).

[9] T. Cao, C. Huang, Y. Li, H. Wang, A. He, N. Oo, and B. Hooi, “PhishAgent: A Robust Multimodal Agent for Phishing Webpage Detection,” *AAAI 2025*. [AAAI Proceedings](https://ojs.aaai.org/index.php/AAAI/article/view/35003). Công trình website phishing, chỉ được dùng làm nguồn lân cận về agent, không phải baseline SMS.

**Quy ước trích dẫn:** Các con số kết quả của dự án được dẫn đến artifact gốc trong bảng evidence map/phụ lục; các con số nghiên cứu khác chỉ được trình bày với attribution và phạm vi paper tương ứng. Literature Survey là tài liệu làm việc học thuật, không phải systematic review theo PRISMA.

# Phụ lục

## Phụ lục A. Evidence map và kiểm kê nguồn

| Phần báo cáo | Nguồn kiểm chứng chính | Vai trò/giới hạn |
|---|---|---|
| Literature Survey | `../Literature_Survey_Smishing.md`; paper USENIX [1] | Khung khái niệm, related work, số liệu paper gốc. Không đồng nhất kết quả paper với dự án. |
| Dataset audit/preprocessing | `data/dataset.csv`; `results/stage3/summary.json`; `results/nb/metrics.json`; `results/nb/cleaned_binary_dataset.csv`; malformed/duplicate audit CSV | Số lượng raw/unique/binary; bản ghi lỗi; dedup; nhãn; hash. Audit ghi 0 malformed, 25 duplicates, 0 conflict. |
| Giai đoạn 2 Naive Bayes | `notebooks/tfidf_naive_bayes.ipynb`; `REPORT_NB.md`; `results/nb/metrics.json`; `results/nb/model_info.json`; `models/tfidf_naive_bayes.pkl` | Biến thể, vectorizer, hyperparameters, split và metrics. Notebook outputs được lưu. |
| Giai đoạn 2 SVM | `notebooks/tfidf_svm.ipynb`; `REPORT_SVM.md`; `results/svm/metrics.json`; `results/svm/model_info.json`; `models/tfidf_svm.pkl` | Cấu hình và kết quả baseline; model info ghi vocabulary 10.863 và fit TF–IDF trên train. |
| Giai đoạn 3 | `notebooks/Stage_3_Experimentation_Analysis.ipynb`; `Stage_3_Experimental_Report.md`; `results/stage3/summary.json`; `experiment_details.json`; `representation_metrics.csv`; `svm_hyperparameter_cv.csv`; `baseline_disagreements.csv` | Các biểu diễn, CV, so sánh, disagreements và lỗi. |
| Giai đoạn 4 generation | `notebooks/Stage_4_LLM_Explanation.ipynb`; `Stage_4_Explanation_Results.csv`; `Stage_4_Explanation_Prompts.md`; `results/stage4/official_generation_log.jsonl`; `official_summary.json`; `preparation_audit.json` | 40 output, prompts/config, token counts, selection audit, no ground truth in prompt. |
| Giai đoạn 4 blind/scoring | `Stage_4_Blind_Evaluation.csv`; `data/Stage_4_Explanation_Comparison_AI_Scored.xlsx`; `data/Stage_4_Explanation_Decoded_Analysis.xlsx`; `results/stage4/quantitative_summary_ai_ratings.csv`; `Stage_4_Explanation_Report.md` | Blind worksheet, AI ratings, decoded mapping and analysis. Không có human scores. |
| Giai đoạn 4 analysis notebook | `notebooks/Stage_4_Analysis.ipynb`; `src/analyze_stage4.py`; `results/stage4/figures/stage4_ai_score_comparison.png` | Notebook phân tích metrics, kiểm định và biểu đồ; không sửa dữ liệu gốc. |
| Báo cáo trước | `FINAL_PROJECT_REPORT.md`; `README.md`; `README_Stage_4.md` | Tài liệu tổng kết/điều hướng. Không thay thế nguồn kết quả. |

## Phụ lục B. Confusion matrix và metric theo lớp

Quy ước thứ tự nhãn: hàng nhãn thực tế `[legitimate, phishing]`; cột dự đoán `[legitimate, phishing]`.

$$
\mathrm{CM}_{\mathrm{NB}}=\begin{bmatrix}120&2\\13&38\end{bmatrix},\qquad
\mathrm{CM}_{\mathrm{SVM}}=\begin{bmatrix}119&3\\2&49\end{bmatrix}.
$$

| Mô hình/lớp | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| NB, legitimate | 0,9023 | 0,9836 | 0,9412 | 122 |
| NB, phishing | 0,9500 | 0,7451 | 0,8352 | 51 |
| SVM, legitimate | 0,9835 | 0,9754 | 0,9794 | 122 |
| SVM, phishing | 0,9423 | 0,9608 | 0,9515 | 51 |

## Phụ lục C. Mẫu giải thích được phân tích

Các mã S01, S05, S11, S14, S19, S20 là mã mẫu trong phân tích Giai đoạn 4, không phải thứ tự đánh giá mù. Phân tích định tính được trình bày trong Chương 6 để tránh sao chép dài toàn bộ 40 output. Toàn bộ văn bản chính thức, prompt và kết quả giữ nguyên trong CSV/Excel nguồn. Không đưa nội dung SMS đầy đủ vào báo cáo này nhằm hạn chế lộ thông tin nhạy cảm và giữ báo cáo tập trung.

## Phụ lục D. Hướng dẫn tái lập

1. Mở dự án `smishing-baseline` và kiểm tra phiên bản Python/thư viện theo file `requirements.txt`, `requirements-stage3.txt` cùng metadata trong metrics.
2. Chạy notebook `notebooks/tfidf_naive_bayes.ipynb` và `notebooks/tfidf_svm.ipynb` để xem baseline và outputs đã lưu; chạy theo thứ tự cell nếu muốn tái tạo.
3. Dùng `notebooks/Stage_3_Experimentation_Analysis.ipynb` để đọc/tái tạo các biến thể biểu diễn và tuning; giữ nguyên split manifest và chỉ tuning trên train.
4. Giai đoạn 4 explanation generation cần quyền truy cập Gemini API và cấu hình bí mật cục bộ; không đưa key vào notebook/report. Không chạy lại 40 request chỉ để xem report vì đây là request có chi phí; các output chính thức đã lưu.
5. Mở `notebooks/Stage_4_Analysis.ipynb` để kiểm tra phân tích AI ratings. Worksheet chấm bởi người vẫn để trống.
6. Các hình trong `results/final_report/figures/` được sinh từ metrics đã kiểm toán và có thể tái tạo bằng script/đoạn tạo hình tương ứng; không chỉnh sửa ảnh kết quả gốc ở các thư mục giai đoạn.

## Phụ lục E. Ghi chú về độ tin cậy của kết luận

- **Quan sát trực tiếp:** counts dataset, split, metrics, model score/evidence, số request và AI scores trong artifacts đã lưu.
- **Diễn giải có căn cứ:** LinearSVC phát hiện nhiều phishing hơn trong test; S01/S11/S20 là FP và S14/S19 là FN; Evidence-guided có điểm AI completeness/usefulness cao hơn.
- **Chưa chứng minh:** khả năng tổng quát sang dữ liệu mới; nguyên nhân nhân quả tổng quát của sai số; mức độ người dùng thật hiểu/được bảo vệ hơn; Evidence-guided làm giảm hallucination; URL trong ví dụ có độc hại/an toàn ngoài đời; hiệu quả kinh tế/vận hành.

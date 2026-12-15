# Phát hiện smishing và giải thích dự đoán bằng mô hình ngôn ngữ lớn: nghiên cứu thực nghiệm trên dự án SmishX

**Báo cáo nghiên cứu tổng hợp bốn giai đoạn**  
**Ngôn ngữ:** Tiếng Việt  
**Ngày hoàn tất:** 13-12-2026  
**Thông tin môn học/đơn vị:** Không có trong tài liệu dự án được kiểm tra.  
**Phạm vi:** Literature Survey, baseline TF–IDF, experimentation & analysis, LLM-based explanation extension

> **Tuyên bố về phạm vi.** Đây là nghiên cứu thực nghiệm độc lập lấy bài báo SmishX làm động lực và điểm tham chiếu. Dự án này không tái triển khai đầy đủ SmishX. Hệ thống trong dự án huấn luyện bộ phân loại nhị phân TF–IDF trên nội dung SMS, sau đó dùng Gemini để tạo hai loại giải thích cho dự đoán của LinearSVC. Dự án không triển khai pipeline agent thu thập URL, lịch sử tên miền, nội dung website, ảnh chụp trang hay đối chiếu thương hiệu như hệ thống gốc.

## Tóm tắt

Tin nhắn lừa đảo (smishing) đặt ra bài toán phân loại văn bản ngắn trong đó một thông báo dịch vụ hợp lệ có thể giống tin lừa đảo ở bề mặt: cả hai có thể chứa đường dẫn, lời nhắc hành động, thông tin tài khoản hoặc tên thương hiệu. Nghiên cứu này tổng hợp bốn giai đoạn của dự án SmishX NLP: khảo sát tài liệu về phát hiện SMS phishing; xây dựng baseline TF–IDF với Multinomial Naive Bayes và LinearSVC; so sánh các biểu diễn từ/ký tự và tinh chỉnh SVM; và mở rộng bằng cách tạo giải thích dựa trên mô hình ngôn ngữ lớn (LLM).

Dataset thực nghiệm có 1.200 SMS đọc được và đủ cấu trúc. Sau khi bỏ 25 bản ghi trùng cả nội dung và nhãn, giữ lại 1.175 bản ghi duy nhất; loại 312 mẫu spam khỏi bài toán nhị phân; ánh xạ `smishing` thành `phishing`; còn 863 mẫu, gồm 610 hợp lệ và 253 phishing. Không có dòng hỏng, nhãn thiếu hay nhóm trùng nội dung khác nhãn trong bản dữ liệu được audit. Phân chia phân tầng 80/20 với seed 42 tạo 690 mẫu train và 173 test. Trên cùng tập kiểm tra, MultinomialNB đạt accuracy 0,9133, precision phishing 0,9500, recall phishing 0,7451 và F1 0,8352; LinearSVC đạt lần lượt 0,9711, 0,9423, 0,9608 và 0,9515. Số false negative giảm từ 13 xuống 2, trong khi false positive tăng từ 2 lên 3. Kết quả này làm LinearSVC phù hợp hơn cho phần giải thích theo tiêu chí giảm bỏ sót phishing trong bộ test này, nhưng không chứng minh ưu thế phổ quát ngoài tập dữ liệu.

Giai đoạn 3 đánh giá TF–IDF theo unigram, unigram–bigram, character 3–5 gram và character-within-word 3–5 gram cho cả hai classifier; đồng thời thử 12 cấu hình SVM bằng stratified five-fold cross-validation chỉ trên train. Biểu diễn `char_wb` cùng LinearSVC đứng đầu theo F1 phishing trung bình CV được lưu (0,9521), trong khi kết quả test hiển thị giống baseline word-level đến bốn chữ số. Đây là một tập test nhỏ và chỉ có một split cố định.

Giai đoạn 4 chọn 20 tin từ 173 mẫu test: gồm toàn bộ 5 lỗi LinearSVC, toàn bộ 12 bất đồng NB/SVM, và các mẫu bổ sung theo quy tắc đã lưu. Hai điều kiện dùng cùng 20 tin, sinh 40 output JSON hợp lệ với Gemini `gemini-3.8-flash`, không cung cấp nhãn thật vào prompt. Một lượt đánh giá bằng ChatGPT/AI trên thang 1–5 cho thấy Evidence-guided có trung bình cao hơn về đầy đủ (+0,95) và hữu ích (+1,00); hai khác biệt này còn có ý nghĩa sau Holm. Điểm đúng sự thật trung bình thấp hơn 0,35 ở Evidence-guided, nhưng không còn ý nghĩa sau điều chỉnh. Kết quả là đánh giá AI, không phải đánh giá con người; blind có thể bị lộ qua nội dung; cỡ mẫu 20 và chọn mẫu thiên về lỗi/bất đồng làm giới hạn khả năng suy rộng. Vì vậy chưa thể kết luận Evidence-guided tốt hơn cho người dùng.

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

NLP và học máy cung cấp cách biểu diễn văn bản thành vector số để phân lớp. TF–IDF là baseline gọn nhẹ, dễ tái lập và thường thích hợp để lập đường chuẩn trên văn bản. Naive Bayes và SVM đại diện cho hai cách học khác nhau: một bên ước lượng xác suất lớp dựa trên giả định độc lập có điều kiện; bên kia tìm siêu phẳng phân cách với biên lớn trong không gian đặc trưng. Tuy nhiên, nhãn dự đoán tự nó không giải thích được vì sao tin bị đánh dấu. Trong ứng dụng an toàn, giải thích có thể giúp người dùng xem xét cảnh báo, nhưng giải thích sai hoặc trình bày quá chắc chắn cũng có thể tạo niềm tin sai.

## 1.2. Động lực và khoảng cách với nghiên cứu gốc

Bài báo SmishX của Wang và cộng sự nghiên cứu phát hiện SMS phishing có giải thích bằng LLM-based agents [1]. Điểm đáng chú ý của thiết kế là hệ thống không chỉ xét văn bản SMS mà còn thu thập ngữ cảnh bên ngoài như URL redirect, thông tin tên miền, website và thương hiệu để làm căn cứ cho quyết định và lời giải thích. Paper phân biệt legitimate, spam và phishing, đồng thời đánh giá cả phân loại, chất lượng giải thích và tương tác người dùng. Tác giả báo cáo accuracy tổng thể 98,8% trên tập 1.200 tin và nghiên cứu người dùng tổng cộng N=175; các kết quả này thuộc thiết lập của paper, không phải kết quả của dự án hiện tại.

Dự án lựa chọn SmishX làm nền tảng học thuật vì đặt cạnh nhau hai vấn đề liên kết: quyết định phát hiện phishing và khả năng giải thích quyết định đó cho con người. Phạm vi triển khai của dự án hẹp hơn đáng kể. Baseline chỉ dùng nội dung SMS, thực hiện phân loại nhị phân legitimate/phishing, không truy cập URL hoặc website; phần giải thích dùng Gemini để diễn đạt dự đoán của một LinearSVC đã huấn luyện, với và không có bằng chứng đóng góp đặc trưng. Vì vậy, tên “SmishX” trong dự án chỉ chỉ nguồn cảm hứng và bối cảnh nghiên cứu, không hàm ý tương đương về kiến trúc hay năng lực hệ thống.

## 1.3. Vấn đề nghiên cứu

Nghiên cứu xem xét hai bài toán liên quan nhưng không đồng nhất:

1. **Phân loại:** với SMS (x), dự đoán (y ∈ {0, 1}), trong đó 0 là hợp lệ và 1 là phishing. Spam bị loại khỏi thí nghiệm nhị phân; do đó hệ thống không trả lời câu hỏi “spam hay legitimate” như một detector ba lớp.
2. **Giải thích:** với SMS, nhãn do LinearSVC dự đoán và tùy điều kiện một tập bằng chứng lấy trực tiếp từ classifier, sinh một mô tả có cấu trúc. Explanation cần phân biệt dấu hiệu ngôn ngữ quan sát được với bằng chứng về phép tính của classifier.

Nghiên cứu không tuyên bố đánh giá độ an toàn vận hành, độ chính xác của URL, tác động hành vi người dùng hay khả năng triển khai ở nhà mạng. Các câu hỏi đó cần dữ liệu, quy trình và nghiên cứu người dùng khác.

## 1.4. Mục tiêu và câu hỏi nghiên cứu

Mục tiêu là kiểm toán dữ liệu; triển khai và so sánh hai baseline trên cùng split; đánh giá các biến thể biểu diễn TF–IDF; và khảo sát khả năng dùng LLM để trình bày giải thích LLM-only so với Evidence-guided cho cùng các SMS.

| Mã | Câu hỏi nghiên cứu | Phạm vi câu trả lời bằng dữ liệu hiện có |
|---|---|---|
| RQ1 | TF–IDF + MultinomialNB và TF–IDF + LinearSVC khác nhau thế nào trên split hiện tại? | Metrics, ma trận nhầm lẫn và tập bất đồng trên test 173 mẫu. |
| RQ2 | Biểu diễn từ/ký tự và tuning SVM ảnh hưởng ra sao trong Stage 3? | So sánh các cấu hình đã chạy; không suy rộng ngoài dataset/split. |
| RQ3 | Evidence-guided có thay đổi các khía cạnh chất lượng explanation so với LLM-only không? | Điểm của một AI rater trên 20 cặp, phân tích thăm dò. |
| RQ4 | Các lỗi phân loại và explanation cho thấy điều gì về giới hạn của hệ thống? | Phân tích các trường hợp đã lưu; không xác định nguyên nhân nhân quả phổ quát. |

## 1.5. Phạm vi, đóng góp và bố cục

Các đóng góp triển khai gồm: (i) audit và xử lý dataset ba nhãn thành bài toán nhị phân; (ii) hai pipeline baseline dùng cùng split và vectorizer; (iii) thí nghiệm biểu diễn/tuning trong Stage 3; (iv) phương pháp lấy đóng góp tuyến tính của feature cho SVM; (v) so sánh ghép cặp 40 lời giải thích sinh ra với cùng 20 SMS và không đưa nhãn thật vào prompt; và (vi) lưu dấu vết về cấu hình, prompt, kết quả, usage metadata, bảng đánh giá và notebook.

Đóng góp nghiên cứu cần được diễn đạt đúng mức: kết quả cho thấy LinearSVC hoạt động tốt hơn Naive Bayes theo recall/F1 phishing trên test hiện tại; evidence-guided được AI rater đánh giá cao hơn về completeness/usefulness trong mẫu giải thích này. Dự án chưa có đánh giá con người, chưa tái lập hệ thống SmishX agent, chưa đánh giá cross-dataset/cross-language, và chưa chứng minh lời giải thích làm người dùng quyết định tốt hơn.

# Chương 2. Cơ sở lý thuyết và tổng quan nghiên cứu

## 2.1. Phishing, smishing và spam SMS

Phishing là hình thức lừa đảo dùng mạo danh hoặc thông điệp đánh lừa nhằm dẫn người nhận tới hành động gây hại. Smishing là phishing qua SMS. Spam SMS thường chỉ tin quảng bá không mong muốn, không mặc nhiên có yếu tố mạo danh hay đánh cắp thông tin. Sự phân biệt nhãn này có ý nghĩa thực nghiệm: gộp spam với phishing sẽ làm mô hình học một mục tiêu khác. Trong paper SmishX, ba nhãn được giữ riêng; project hiện tại bỏ spam và chỉ đánh giá hai lớp còn lại.

Dấu hiệu thường gặp gồm liên kết, yêu cầu xác minh, tạo áp lực thời gian, lời hứa lợi ích, mạo danh thương hiệu, yêu cầu mã/credential hoặc địa chỉ tên miền lạ. Nhưng mỗi dấu hiệu là tín hiệu có thể có, không phải quy tắc quyết định đầy đủ. URL hợp pháp cũng có thể được rút gọn; một thông điệp chống lừa đảo có thể chứa các từ “OTP” hay “SIM block”; và văn bản bất thường có thể bắt nguồn từ lỗi mã hóa. Bài toán cần cân bằng việc nhận ra tín hiệu với rủi ro diễn giải nhầm ngữ cảnh.

## 2.2. Phân loại văn bản và preprocessing

Trong phân loại văn bản có giám sát, tập huấn luyện gồm cặp ((x_i,y_i)). Bộ trích xuất đặc trưng ánh xạ chuỗi (x_i) thành vector (x⃗ᵢ; bộ phân loại học hàm (f(x⃗)) để dự đoán nhãn. Với SMS, các lựa chọn gồm token từ, n-gram ký tự, dấu câu, URL, số điện thoại và đặc trưng cấu trúc. Pipeline trong dự án dùng TF–IDF từ, với n-gram độ dài một và hai; Stage 3 mở rộng sang character n-gram.

Preprocessing có hai tầng cần tách biệt. **Audit dữ liệu/nhãn** loại bản ghi không hợp lệ, trùng lặp hoặc ngoài mục tiêu. **Chuẩn hóa văn bản** có thể làm thay đổi chuỗi đầu vào trước vectorizer. Báo cáo này chỉ nêu các thao tác được thể hiện trong notebook/script: đọc CSV theo cột SMS/label, chuẩn hóa nhãn `smishing` thành nhãn phishing nhị phân, deduplicate cùng text-label, loại spam và để TF–IDF học trên train. Không có bằng chứng rằng dự án thực hiện lemmatization, stemming, dịch ngôn ngữ, làm sạch URL, hoặc chuẩn hóa Unicode như một bước chung; do đó các thao tác đó không được mô tả như đã triển khai.

## 2.3. TF–IDF

Term Frequency biểu thị cường độ xuất hiện của term (t) trong tài liệu (d). Inverse Document Frequency giảm trọng số term xuất hiện rộng khắp. Với cấu hình `TfidfVectorizer` của scikit-learn dùng làm mốc trong dự án, IDF làm trơn có dạng:

idf(t) = ln((1 + n) / (1 + df(t))) + 1.

trong đó (n) là số tài liệu train và (df(t)) là số tài liệu chứa term. Khi `sublinear_tf=True`, tần suất được thay bằng (1 + ln(tf(t,d))) cho (tf > 0). Vector TF–IDF cuối được chuẩn hóa L2 theo cấu hình mặc định của vectorizer:

TF(tf, t, d) = 1 + ln(tfₜ,𝒹), khi tf > 0.  TF–IDF(t,d) = TF(tf,t,d) × idf(t), sau đó chuẩn hóa vector theo chuẩn L2.

Biểu diễn này hữu ích cho baseline vì vừa giảm ảnh hưởng term phổ biến, vừa làm nổi bật term có tính phân biệt trong tài liệu. Với SMS ngắn, unigram biểu diễn từ đơn; bigram giữ một số cụm liền kề như “account verify”. N-gram ký tự có thể giữ một phần dấu hiệu chính tả, URL và biến thể chuỗi, nhưng làm tăng số chiều và có thể học các mẫu bề mặt không ổn định. Vectorizer chỉ được fit trên train, sau đó transform test, để tránh rò rỉ từ vựng/tần suất của test vào quá trình huấn luyện.

## 2.4. Multinomial Naive Bayes

Định lý Bayes viết:

P(c | x) = P(x | c) × P(c) / P(x).

Multinomial Naive Bayes (MNB) giả định các feature từ xuất hiện độc lập có điều kiện theo lớp. Trong biểu diễn bag-of-words, quyết định lớp có thể viết dưới dạng:

ĉ = arg max_c [ln P(c) + Σⱼ xⱼ ln P(tⱼ | c)].

Tham số làm trơn Laplace (α) tránh xác suất bằng 0 cho feature chưa thấy trong lớp. MNB nhẹ, dễ huấn luyện và thường là baseline văn bản mạnh. Tuy nhiên, giả định độc lập là xấp xỉ; từ phủ định, trật tự và cấu trúc thông điệp không được mô hình hóa trực tiếp ngoài cách n-gram tạo feature. Cấu hình dự án dùng `MultinomialNB(alpha=1.0, fit_prior=True)` trên trọng số TF–IDF. TF–IDF không phải tần suất đếm thô, nhưng MNB có thể được áp dụng cho vector không âm như cấu hình triển khai này.

## 2.5. Linear Support Vector Machine

SVM tuyến tính tìm siêu phẳng phân tách hai lớp trong không gian đặc trưng. Hàm quyết định là:

f(x⃗) = w⃗ᵀ x⃗ + b.

Dự đoán phishing khi (f(x⃗)>0) theo quy ước lớp của pipeline; giá trị âm hướng về legitimate. SVM tối đa hóa margin có điều kiện cho phép một số vi phạm, kiểm soát bởi tham số (C): giá trị (C) lớn phạt lỗi huấn luyện mạnh hơn; (C) nhỏ chấp nhận nhiều vi phạm hơn để ưu tiên biên rộng. `LinearSVC` không trả xác suất đã hiệu chuẩn mặc định. Decision score chỉ cho biết phía và khoảng cách có hướng tới ranh giới tuyến tính; không được diễn giải thành xác suất hay độ tin cậy xác suất.

Với văn bản thưa, LinearSVC là baseline phù hợp vì có thể xử lý vector chiều cao và học một biên tuyến tính. Mô hình có thể khai thác tổ hợp trọng số của từ và n-gram. Điểm yếu là phụ thuộc dữ liệu nhãn, chỉ học từ biểu diễn đã cho, không suy luận ngữ nghĩa sâu hay kiểm tra URL bên ngoài.

## 2.6. Chỉ số đánh giá

Với lớp phishing là lớp dương tính, confusion matrix gồm true positive (TP), false positive (FP), false negative (FN), true negative (TN). Trong ma trận dùng báo cáo, hàng là nhãn thật và cột là nhãn dự đoán. Các chỉ số:

f(x⃗) = w⃗ᵀ x⃗ + b.
Accuracy = (TP + TN) / (TP + TN + FP + FN); Precision = TP / (TP + FP).

Accuracy là tỷ lệ dự đoán đúng tổng thể nhưng có thể che khuất lỗi của lớp thiểu số. Precision đo trong số cảnh báo phishing có bao nhiêu tin thật sự thuộc nhãn phishing. Recall đo trong số phishing thật có bao nhiêu tin được bắt. FN là phishing bị phân loại legitimate, có thể khiến người dùng không nhận cảnh báo; FP là tin legitimate bị cảnh báo, có thể gây phiền hoặc làm giảm niềm tin vào hệ thống. Trong bối cảnh phát hiện smishing, recall và FN cần được báo cáo cùng precision, vì giảm bỏ sót thường quan trọng nhưng đánh đổi bằng cảnh báo sai vẫn cần đo. Không nên diễn giải một metric đơn lẻ như tiêu chí triển khai hoàn chỉnh.

## 2.7. XAI, faithfulness và chất lượng giải thích

XAI bao gồm cách trình bày yếu tố liên quan đến quyết định của mô hình. **Faithfulness** hỏi giải thích có phản ánh đúng hành vi/cơ chế mô hình hay không. **Factual correctness** hỏi các phát biểu trong giải thích có đúng so với SMS và nguồn bằng chứng hay không. Một lời giải thích có thể nêu đúng SMS nhưng không trung thành với classifier; hoặc mô tả đúng trọng số classifier nhưng chứa một diễn giải ngôn ngữ sai. **Relevance** đo mức tập trung vào quyết định; **consistency** đo độ ổn định/nhất quán giữa các giải thích; **completeness** đo độ bao quát những thành phần cần thiết; **usefulness** đo mức hỗ trợ người đọc cho mục đích của họ. Hữu ích không đồng nghĩa đúng sự thật; đúng sự thật cũng không tự động đồng nghĩa hữu ích.

Trong dự án, Evidence-guided đưa vào decision score, intercept và feature contribution; LLM-only chỉ nhận SMS và predicted label, rồi diễn đạt các dấu hiệu quan sát được cùng một suy luận ngôn ngữ. Prompt yêu cầu không gán dấu hiệu quan sát được thành nguyên nhân nội tại của LinearSVC khi không có evidence. Dù vậy, ràng buộc prompt không đảm bảo model luôn tuân thủ.

## 2.8. LLM trong sinh giải thích

LLM có thể tạo văn bản dễ đọc từ đầu vào có cấu trúc, nhưng có thể thêm diễn giải chưa được chứng minh, nhầm quan hệ nguyên nhân, hoặc suy diễn tính an toàn của URL. Evidence-guided grounding cung cấp căn cứ cụ thể hơn; đổi lại, nếu evidence không đầy đủ hoặc bản thân classifier sai, lời giải thích vẫn có thể trình bày một kết quả sai theo cách thuyết phục. Do đó, đánh giá cần tách tính đúng của nội dung, faithfulness với model, độ đầy đủ và usefulness. Trong giai đoạn này, ground-truth label chỉ được nối vào sau khi sinh để phân tích; prompt chính thức không chứa nhãn thật.

## 2.9. Nghiên cứu liên quan và khoảng trống

SmishX [1] kết hợp trích xuất thông tin từ SMS với các công cụ lấy URL/domain/web/brand context, dùng các prompt phân tích để phân biệt phishing, spam và legitimate, rồi tạo giải thích ngắn. Paper báo cáo tập 1.200 SMS gồm 622 legitimate, 259 phishing, 319 spam; 636 tin có URL. Tác giả báo cáo accuracy toàn hệ thống 98,8%; trên nghiên cứu người dùng, độ chính xác nhận diện tăng từ 0,712 lên 0,928 sau khi người tham gia đọc giải thích, với SUS trung bình 82,6. Paper còn báo cáo completeness 2,98/3 và factual consistency 0,99 trên mẫu đánh giá explanation. Đây là kết quả trong môi trường và protocol của paper, không phải kết quả của project và không thể so trực tiếp với AI ratings ở Stage 4. Paper cũng thảo luận rủi ro giải thích sai và giới hạn trong phạm vi tuyển người dùng, giao diện và adversarial testing. Kết quả này tạo động lực nghiên cứu explanation dựa trên evidence, nhưng không thể so trực tiếp với baseline nhị phân của project do khác pipeline, nhãn, ngữ cảnh và protocol.

Các nguồn trong Literature Survey gồm công trình về phát hiện smishing bằng ML [2], bộ dữ liệu SMS phishing [3], PhishE [4], ExplainableDetector cho SMS spam [5], KorSmishing Explainer tiếng Hàn [6], SpaLLM-Guard cho SMS spam [7], nghiên cứu khả năng người dùng phát hiện SMS phishing [8] và PhishAgent cho webpage phishing [9]. Chúng giải quyết các tác vụ và bộ dữ liệu khác nhau. Vì vậy, con số accuracy giữa các bài không được xếp hạng như benchmark chung. Một số nguồn khảo sát chỉ có metadata/tóm tắt hoặc không đủ toàn văn để xác minh chi tiết; báo cáo không đưa số liệu chưa kiểm tra vào phân tích định lượng.

Khoảng trống phù hợp với project này không phải là thiếu một mô hình đạt accuracy cao khác, mà là cần kiểm tra sự khác nhau giữa “giải thích ngôn ngữ có vẻ hợp lý” và “giải thích có căn cứ quyết định của classifier”. Stage 4 tạo phép so sánh có kiểm soát trên cùng mẫu, song điểm đánh giá hiện có do AI chấm. Đây là bước thăm dò và tạo quy trình đánh giá, chưa phải chứng cứ về hiệu quả giải thích với con người.

# Chương 3. Phương pháp nghiên cứu

## 3.1. Thiết kế tổng quát

Nghiên cứu gồm bốn pha nối tiếp. Pha 1 tổng hợp tài liệu và xác định khác biệt giữa smishing, spam và legitimate. Pha 2 xử lý dataset nhị phân, huấn luyện baseline MNB và LinearSVC, lưu metrics và lỗi. Pha 3 so sánh các biến thể từ/ký tự và cấu hình SVM trên train bằng cross-validation, rồi đánh giá cấu hình trên test cố định. Pha 4 chọn 20 mẫu từ test và tạo 2 explanation/mẫu với điều kiện ghép cặp LLM-only/Evidence-guided; sau sinh, AI rater đánh giá mù theo 6 tiêu chí.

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

Ánh xạ nhãn là `legitimate → 0`, `smishing → phishing → 1`; spam được bỏ khỏi thí nghiệm nhị phân. Không thay đổi bản ghi gốc trong dataset; đầu ra đã xử lý được lưu riêng. Stage3 audit cung cấp SHA-256 cho dataset để định danh phiên bản đầu vào: `8d65e373b17477c34e8f1c619e6f59d249e8fca21276cabdd03a55d11a469285`.

Có một khác biệt giữa yêu cầu dataset ở các giai đoạn trước và audit thực tế: một hướng dẫn trước đó nêu 20 dòng lỗi và 27 SMS trùng, còn bản CSV/audit được dùng cho thực nghiệm hiện ghi 0 dòng lỗi, 25 bản trùng cùng nhãn, 0 nhóm xung đột. Báo cáo sử dụng kết quả audit tệp thực tế và nêu khác biệt này để người đọc truy vết; không suy diễn 20/27 vào kết quả hiện tại. Việc so sánh với phiên bản dataset cũ cần hash/tệp gốc tương ứng, hiện không có căn cứ để gộp hai trạng thái.

## 3.4. Train/test split và kiểm soát leakage

Dữ liệu nhị phân được chia stratified với `test_size=0.2`, `random_state=42`. Train gồm 690 mẫu (488 legitimate, 202 phishing); test gồm 173 mẫu (122 legitimate, 51 phishing). Cả hai classifier được so sánh trên cùng các bản ghi test; TF–IDF được fit bên trong pipeline trên train rồi transform test. Điều này ngăn thông tin phân bố từ vựng của test tác động đến việc học vectorizer. Stage 3 dùng stratified five-fold CV trên train để chọn cấu hình, không dùng test để tuning. Test được xem là một lần đánh giá của cấu hình đã chọn.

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

Hai baseline giúp so sánh một classifier xác suất đơn giản với một bộ phân loại biên tuyến tính mạnh cho vector văn bản thưa. Dùng cùng vectorizer/split giúp giới hạn sự khác biệt vào classifier trong so sánh baseline. Lưu ý pipeline baseline NB và SVM được lưu ở các giai đoạn tương ứng; Stage 3 có cả thí nghiệm biến thể n-gram và tuning.

## 3.6. Experimentation and model selection

Stage 3 chạy bốn biểu diễn: word unigram, word unigram+bigram, character 3–5 gram và `char_wb` 3–5 gram; mỗi biểu diễn được kết hợp với NB và LinearSVC. Sau đó, grid search SVM thử 12 cấu hình: (C ∈ {0.1,1,10}), kernel linear/RBF và class_weight None/balanced. Tiêu chí lựa chọn ghi nhận là F1 phishing trung bình trong 5-fold CV. Cấu hình tốt nhất lưu trong CSV là (C=10), linear, `class_weight=None`, mean CV F1 0,9495 (các dòng tie ở rank đầu theo CSV có cấu hình balanced nhưng metric bằng nhau do tập fold/biểu diễn cụ thể). Lưu ý báo cáo Stage 3 tổng hợp kết quả theo biểu diễn và baseline; không được coi việc đổi (C) hoặc kernel là so sánh độc lập trên test nếu chỉ có một tập test.

Trong các biểu diễn, `char_wb` 3–5 với LinearSVC có CV F1 phishing được báo cáo 0,9521; trên test, `word_unigram`, `word_unigram_bigram` và `char_wb_3_5` đều ghi F1 0,9515 ở độ chính xác hiển thị. Cấu hình NB word unigram cho F1 0,8478 và recall 0,7647; NB unigram–bigram cho F1 0,8352 và recall 0,7451. Kết quả này khiến LinearSVC được giữ làm mô hình nguồn cho explanation extension: nó có recall cao hơn trên test và cung cấp score tuyến tính cùng hệ số feature để truy nguyên phép cộng. Đây là lựa chọn phù hợp với mục tiêu nghiên cứu, không phải chứng minh mọi hệ thống nên chọn SVM.

## 3.7. Tính đóng góp đặc trưng của LinearSVC

Với một vector TF–IDF (x), LinearSVC có decision score:

Recall = TP / (TP + FN); F₁ = 2 × Precision × Recall / (Precision + Recall).

Đóng góp của feature (j) được định nghĩa trong pipeline là:

contribⱼ = xⱼ × wⱼ.
s(x) = Σⱼ₌₁ᵖ xⱼ wⱼ + b.

Nếu lớp phishing mã hóa là 1, đóng góp dương đẩy score theo hướng phishing; đóng góp âm đẩy theo hướng legitimate. Intercept (b) dịch toàn bộ quyết định, và dự đoán lớp phụ thuộc dấu của tổng score. Vì (x) thưa, chỉ các feature xuất hiện trong tin có đóng góp khác 0. Danh sách top đóng góp dương/âm không phải bằng chứng về tính độc hại đời thực của từ/URL; nó chỉ cho thấy các thành phần tuyến tính của score cho mô hình và vectorizer đang dùng. Audit Stage4 ghi sai số tái dựng score lớn nhất bằng 0, khớp dự đoán với Stage3; đây là kiểm tra số học, không phải xác nhận ngữ nghĩa.

## 3.8. Framework giải thích Stage 4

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

Worksheet blind che tên phương pháp và xáo trộn thứ tự. Tuy nhiên, phần feature/score trong Evidence-guided có thể làm lộ điều kiện. Không có người đánh giá thứ hai; kết quả hiện có đến từ ChatGPT/AI rater, không phải rubric do chủ dự án chấm. Do đó, các điểm không được mô tả như human evaluation hay kết luận về usability với người dùng.

## 3.10. Phân tích thống kê

Với mỗi tiêu chí, tính trung bình, độ lệch chuẩn mẫu cho từng điều kiện và chênh lệch ghép cặp (d_i=EG_i-LLM_i). Wilcoxon signed-rank hai phía được dùng để kiểm định giả thuyết phân bố chênh lệch ghép cặp quanh 0 theo protocol lưu; zero differences bị bỏ khỏi phép xếp hạng, các hạng ties được tính trung bình. P-value được hiệu chỉnh Holm trên sáu tiêu chí, mức ý nghĩa danh nghĩa 0,05.

Kiểm định phi tham số phù hợp hơn giả định chuẩn hóa điểm Likert, nhưng vẫn có giả định về phân bố chênh lệch đối xứng cho diễn giải signed-rank. Thang 1–5 là thứ bậc; cỡ mẫu 20 nhỏ; ceiling effects và ties đáng kể. Vì vậy, p-value là phân tích thăm dò và cần đọc cùng chênh lệch, phân bố cặp và giới hạn rater. Không suy diễn quan hệ nhân quả hoặc hiệu quả người dùng từ điểm AI này.

# Chương 4. Triển khai hệ thống

## 4.1. Môi trường và công nghệ

Notebook và metadata kết quả ghi Python 3.11.18; pandas 3.1.2; NumPy 2.4.6; scikit-learn 1.9.1; matplotlib 3.11.2; seaborn 0.13.2; joblib 1.6.0. Các phiên bản trên phản ánh môi trường ghi trong kết quả baseline; không khẳng định mọi phiên chạy notebook ở thời điểm khác dùng nguyên trạng thư viện. Giai đoạn 4 dùng Gemini SDK 3.9.0 theo log. API key không được ghi trong báo cáo hoặc log đã kiểm tra.

## 4.2. Cấu trúc pipeline baseline

![Hình 4. Pipeline baseline phân loại](results/final_report/figures/baseline_pipeline.png)

Notebook Stage 2 tạo pipeline gồm `TfidfVectorizer` và classifier tương ứng. `Pipeline.fit(X_train, y_train)` fit vectorizer và classifier tuần tự chỉ trên train. Khi dự đoán test, pipeline transform văn bản bằng vocabulary/IDF đã học rồi gọi classifier. Mô hình và vectorizer được lưu cùng trong pickle để tái sử dụng. Các artifact chính gồm `models/tfidf_naive_bayes.pkl`, `models/tfidf_svm.pkl`, metrics JSON, classification report, misclassified samples và các biểu đồ.

## 4.3. Triển khai lựa chọn/tuning

Script Stage3 dùng manifest/split để giữ các bản ghi train/test nhất quán; các cấu hình vectorizer và classifier được đánh giá trong vòng lặp/CV. Kết quả tổng hợp nằm trong `results/stage3/experiment_details.json`, `representation_metrics.csv`, `svm_hyperparameter_cv.csv`, `summary.json` và notebook đã lưu output. Các chỉ số ở báo cáo này được đọc từ artifacts đó, không được dựng lại để khớp với một kết luận.

## 4.4. Tạo model evidence và tích hợp Gemini

Stage4 nạp model `models/tfidf_svm.pkl`, lấy vector TF–IDF cho 20 SMS, nhân từng chiều vector với hệ số LinearSVC và cộng intercept. Audit xác nhận max reconstruction error 0.0 và predictions khớp với Stage3. Hai phương pháp gọi cùng model; chỉ payload evidence khác nhau. Kết quả được lưu ở CSV chính thức, JSONL log, bảng mù và workbook phân tích. Metadata gồm request count, model ID, token usage và ước tính chi phí. Pilot riêng gồm 18 request và bị loại khỏi phân tích chính như yêu cầu.

## 4.5. Tái lập và khả năng truy xuất

Người đọc có thể lần từ báo cáo đến notebook/scripts và output tương ứng qua các đường dẫn tương đối trong phụ lục. `Stage_3_Experimentation_Analysis.ipynb` chứa phân tích Stage3; `Stage_4_LLM_Explanation.ipynb` chứa quy trình sinh; `Stage_4_Analysis.ipynb` chứa phân tích các điểm AI. Bản báo cáo này không ghi đè các report theo giai đoạn hay dữ liệu thực nghiệm gốc. Tệp dataset, prompt, official log, evidence nội bộ và workbook được giữ tại vị trí hiện có; một số nội bộ có thể chứa nội dung tin nhắn/nhãn và không nên công khai tùy tiện.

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

LinearSVC có accuracy cao hơn 5,78 điểm phần trăm (97,11% so với 91,33%) và recall phishing cao hơn 21,57 điểm phần trăm (96,08% so với 74,51%). Precision phishing của NB cao hơn 0,77 điểm phần trăm (95,00% so với 94,23%); vì vậy SVM cải thiện recall/F1 trên split này với một false positive tăng thêm và precision giảm nhẹ. Sự đánh đổi là đáng chú ý trong vận hành: cảnh báo phishing bị bỏ sót giảm từ 13 xuống 2, nhưng số legitimate bị gắn nhầm phishing tăng từ 2 lên 3. Độ lớn và chi phí thực tế của hai loại lỗi cần được xác định theo ứng dụng, chưa có user/operational study trong project.

![Hình 7. So sánh điểm AI của hai phương pháp giải thích](results/stage4/figures/stage4_ai_score_comparison.png)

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

Tệp `baseline_disagreements.csv` cho biết hai model bất đồng trên 12 mẫu. Trong số đó, LinearSVC đúng và NB sai ở 11 mẫu; NB đúng và SVM sai ở 1 mẫu; không có trường hợp cả hai cùng sai nhưng đưa hai dự đoán khác nhau. Nhiều trường hợp SVM đúng là tin phishing chứa tín hiệu URL/brand/urgency mà NB dự đoán legitimate; trường hợp NB đúng là cảnh báo bảo mật hợp lệ nhưng chứa nhiều từ nhạy cảm và URL báo cáo. Đây là mô tả của các mẫu cụ thể, không đủ chứng minh nguyên nhân tổng quát về kiến trúc.

Ví dụ, SVM phát hiện đúng tin tuyển dụng giả có URL Wix, SMS yêu cầu xác minh ví MetaMask bằng URL rút gọn, và các tin giao hàng/khuyến mãi phishing; NB nghiêng về legitimate ở các trường hợp này. Ngược lại, với SMS cảnh báo người dùng về fraud, SIM block, KYC, OTP và trang báo cáo cybercrime, NB dự đoán đúng legitimate còn SVM dự đoán phishing. Dấu hiệu bề mặt như từ nhạy cảm và URL không mang lập trường ngữ nghĩa: mô hình bag-of-words có thể đánh đồng lời cảnh báo về lừa đảo với chính thông điệp lừa đảo.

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

Chỉ completeness và usefulness có p Holm dưới 0,05 trong dữ liệu AI ratings. Factual correctness có p hai phía chưa hiệu chỉnh 0,0156 nhưng sau Holm là 0,0625; trung bình thấp hơn ở Evidence-guided. Faithfulness và consistency gần như ceiling ở cả hai phương pháp; relevance bằng nhau trong cả 20 cặp. Các tỷ lệ hòa lớn làm nhiều phép kiểm định không có thông tin phân biệt. Bảng này không cho phép kết luận phương pháp tốt hơn toàn diện, càng không cho phép suy ra người dùng thật sẽ chấm tương tự.

# Chương 6. Thảo luận và phân tích lỗi

## 6.1. Hiệu năng baseline

Trong test, LinearSVC vừa giảm FN (13→2), vừa tăng TP (38→49), với đánh đổi FP tăng từ 2 lên 3. Một diễn giải phù hợp với kết quả là biên tuyến tính học từ trọng số TF–IDF tạo ra ranh giới giúp bắt được nhiều mẫu phishing trong split này hơn NB. Tính chất của SVM tối ưu margin trong không gian đặc trưng khác với MNB cộng log-likelihood dưới giả định độc lập. Tuy nhiên, không có thí nghiệm ablation hay phân tích thống kê trên nhiều split để quy sự khác biệt cho một thuộc tính đơn lẻ. Những nhận định về mô hình cần được xem là giải thích khả dĩ cho quan sát, không phải quan hệ nhân quả đã chứng minh.

NB có precision cao hơn một chút vì khi dự đoán phishing, tỷ lệ đúng trên mẫu dự đoán của nó cao hơn trong test; nhưng recall thấp rõ rệt. Đây là ví dụ tại sao accuracy/precision đơn lẻ không đủ cho bộ lọc phishing. Nếu mục tiêu ưu tiên giảm missed phishing, SVM là lựa chọn hợp lý hơn trên kết quả hiện tại; nếu chi phí false alarm cao, cần một phân tích cost-sensitive riêng thay vì chọn theo một con số.

## 6.2. False negative của SVM

Hai FN của LinearSVC trong test là S14 và S19 trong tập chọn Stage 4. S14 là tin nhắn hướng dẫn đăng ký để theo dõi/quản lý giao dịch và cung cấp hai liên kết rút gọn để tải ứng dụng iOS/Android. Decision score −0,1332 khiến mô hình nghiêng về legitimate; các đặc trưng hướng phishing không đủ vượt qua intercept và feature kéo ngược. S19 nêu mật khẩu định kỳ dạng số, domain `wap.mobsi.com`, và hướng dẫn dùng điện thoại; score −0,2639. Trong model evidence, các token như `password`, `not`, `phone` cùng intercept âm đẩy quyết định về legitimate, trong khi `com`/`your` có hướng dương. Các SMS này minh họa mẫu ngôn ngữ dịch vụ có thể làm classifier bỏ sót phishing. Không có kiểm chứng domain bên ngoài trong pipeline nên không thể nói classifier đã kiểm tra độ an toàn của link.

## 6.3. False positive của SVM

Ba FP của SVM trong test gồm S01, S11 và S20. S01 là cảnh báo chống lừa đảo có đề cập SIM block/KYC/OTP, hướng dẫn không gọi lại và liên kết cybercrime.gov.in; score dương 0,1814. S11 chứa văn bản lỗi mã hóa và URL `smartjaluzi.com`, score 2,6523. S20 là SMS tiếng Nga lỗi mã hóa về giao hàng/trả trước với URL `hm.ru/SrPgEJ`, score 0,2336. Các ví dụ cho thấy model phản ứng với token/link và cấu trúc mà nó đã học, nhưng không phân biệt đầy đủ vai trò cảnh báo, ngôn ngữ/ký tự bị lỗi và ngữ cảnh thương hiệu. FP là lỗi của phân loại trong dataset; từ đó không kết luận mọi URL trong các tin này an toàn hay độc hại ngoài đời.

## 6.4. Bất đồng NB/SVM

11/12 bất đồng mà SVM đúng đều đi theo hướng NB bỏ sót phishing, trong đó nhiều SMS có link rút gọn, yêu cầu xác minh hay lời mời việc làm/khuyến mãi. Một bất đồng còn lại là S01, nơi NB đúng nhãn legitimate còn SVM sai. Đây là tỷ lệ trong tập bất đồng 12 mẫu đã quan sát, không phải hiệu năng trên toàn bộ phân bố. Các mẫu được dùng lại trong Giai đoạn 4 nên nhận định về explanation trên 20 SMS cũng phụ thuộc mẫu khó/lỗi, không đại diện ngẫu nhiên.

## 6.5. So sánh LLM-only và Evidence-guided

Kết quả AI rater cho thấy hai lợi thế điểm số ở completeness/usefulness của Evidence-guided và điểm đúng sự thật thấp hơn ở điều kiện này. Evidence-guided thường trình bày score, intercept và feature ở cả hai hướng, từ đó giải thích được vì sao tổng score qua ranh giới. Điều này phù hợp cách xây dựng prompt và evidence; tuy nhiên, rubric do chính một LLM chấm có thể đánh giá cao độ chi tiết/định lượng, chưa chứng minh giá trị với người dùng. Các điểm faithfulness và relevance ở mức gần tuyệt đối có ceiling, làm giảm khả năng phân biệt.

Không có khác biệt có ý nghĩa sau Holm ở faithfulness; vì vậy chưa thể kết luận evidence làm explanation trung thành hơn. Tương tự, không thể kết luận factual correctness thấp hơn một cách thống kê sau hiệu chỉnh. Kết quả usefulness tăng trong AI ratings là một tín hiệu thăm dò, chứ không phải bằng chứng người dùng hiểu tốt hơn, thay đổi quyết định tốt hơn hay ít bị lừa hơn. Cần human evaluation, ít nhất hai người chấm, cùng quy trình adjudication và kiểm tra reliability.

## 6.6. Các trường hợp định tính

| Mẫu | Loại | Nội dung chính và lỗi quan sát | Ý nghĩa phân tích |
|---|---|---|---|
| S01 | FP | Cảnh báo chống lừa đảo hợp lệ có SIM/KYC/OTP và URL báo cáo; SVM score +0,1814. LLM-only suy luận ngôn ngữ có thể khiến classifier dự đoán vậy, dù không có evidence model trong prompt. | Lập trường phủ định/cảnh báo không được mã hóa đầy đủ trong bag-of-words; cần tránh explanation nhận dấu hiệu quan sát thành nguyên nhân classifier. |
| S05 | TP | Tin tuyển dụng giả với mức lương 750 USD/tuần, link Wix; score +0,5328. LLM-only nói dấu hiệu có thể khớp feature LinearSVC đã học, vượt quá bằng chứng điều kiện LLM-only có. | Prompt guardrail không đảm bảo loại bỏ overclaim nội tại; phải đánh giá claim cụ thể. |
| S11 | FP | Văn bản lỗi mã hóa và URL `smartjaluzi.com`; score +2,6523. LLM-only gọi line break là ký tự điều khiển không chuẩn. | Dấu hiệu định dạng không tương đương bằng chứng phishing; chất lượng mã hóa làm tăng bất định. |
| S14 | FN | Tin hướng dẫn quản lý giao dịch, hai link rút gọn tải app; score −0,1332. | Các từ/cụm mang sắc thái dịch vụ và intercept âm có thể thắng tín hiệu URL trong mô hình tuyến tính. |
| S19 | FN | SMS mật khẩu hàng tháng, domain wap, hướng dẫn dùng điện thoại; score −0,2639. | Một model tuyến tính có thể xem từ ngữ “password/phone” theo trọng số học từ corpus và vẫn dự đoán legitimate. |
| S20 | FP | SMS tiếng Nga lỗi mã hóa, thông báo giao hàng/trả trước, link hm.ru; score +0,2336. LLM-only gọi URL là rút gọn nhưng không có kiểm tra redirect. | Cần phân biệt mô tả chuỗi link với kết luận về redirect/an toàn URL. |

Các nội dung và điểm trong bảng lấy từ báo cáo Stage 4, log/model evidence nội bộ và kết quả đã sinh. Chúng minh họa trường hợp cụ thể; không phải phân tích nhân quả tổng quát. Dự án đã đối chiếu 20 output Evidence-guided với model evidence lưu: decision score và feature được nêu khớp dữ liệu, các phép cộng contribution + intercept khớp trong các trường hợp kiểm tra. Việc này không xác minh đầy đủ tính đúng của mọi diễn giải ngôn ngữ hoặc mọi nhận xét AI scorer.

## 6.7. Trả lời câu hỏi nghiên cứu

**RQ1:** LinearSVC tốt hơn về accuracy, recall/F1 phishing và FN trên test; NB có precision phishing nhỉnh hơn nhẹ và ít FP hơn một mẫu. Kết luận giới hạn ở một split 173 mẫu.

**RQ2:** Trong các biểu diễn đã chạy, SVM đạt các kết quả test gần tương đương ở word unigram, word unigram–bigram và char_wb 3–5; character 3–5 thấp hơn nhẹ. NB word unigram tốt nhất trong bốn cấu hình đã báo cáo. CV hỗ trợ lựa chọn, nhưng một tập test không đo độ biến thiên giữa split.

**RQ3:** Trong AI ratings ghép cặp, Evidence-guided có điểm đầy đủ/hữu ích trung bình cao hơn và khác biệt còn ý nghĩa sau Holm; faithfulness gần như hòa; relevance bằng nhau; factual correctness có trung bình thấp hơn nhưng không còn ý nghĩa sau Holm. Đây không phải đánh giá con người và blind không tuyệt đối.

**RQ4:** Lỗi model cho thấy SMS hợp lệ có thể chứa từ/URL nhạy cảm, còn SMS phishing có thể mang phong cách thông báo dịch vụ. Evidence-guided có thể tường minh hóa score nhưng không sửa phân loại sai; LLM-only vẫn có nguy cơ suy diễn cách model hoạt động hoặc tình trạng link.

# Chương 7. Hạn chế và hướng phát triển

## 7.1. Dataset và khái quát hóa

Dataset có 863 mẫu binary sau lọc, lấy từ một corpus có sẵn; dự án không xác minh tính đại diện theo thời gian, quốc gia, nhà mạng, ngôn ngữ hay nhóm người dùng. Chỉ một split train/test cố định được dùng làm kết quả holdout chính. Trùng lặp bị xử lý trước split, nhưng một corpus nhỏ vẫn có thể chứa các mẫu gần giống/nguồn chiến dịch chung. Do đó, kết quả không chứng minh mô hình tổng quát cho SMS mới hoặc ngoài corpus.

Audit hiện tại khác các con số 20 dòng malformed/27 duplicate từng được nêu ở trao đổi trước. Báo cáo công bố số audit của tệp hiện có; một bản dữ liệu cũ có thể giải thích chênh lệch nhưng chưa được định danh ở artifacts này. Cần bảo toàn hash và ghi phiên bản cho từng bản dataset trong các lần sau.

## 7.2. Giới hạn của biểu diễn và baseline

TF–IDF không đọc sâu ngữ nghĩa, phủ định, ngữ cảnh hội thoại, thương hiệu hoặc đích URL. MNB giả định độc lập feature; LinearSVC có biên tuyến tính và score không phải xác suất. Chưa hiệu chuẩn xác suất, chưa chọn ngưỡng theo chi phí, chưa thử transformer hay classifier ba lớp trong thực nghiệm. Binary task loại spam, nên không đánh giá khả năng phân biệt spam quảng bá với phishing.

## 7.3. Giới hạn evaluation

Test 173 mẫu và một split tạo khoảng tin cậy rộng cho nhiều chỉ số, nhưng báo cáo hiện chỉ có điểm ước lượng. Chưa có bootstrap CI, repeated split, temporal holdout hay external test set. Các thí nghiệm Stage3 nhiều cấu hình dùng cùng test, do đó so sánh test có thể phát sinh selection bias nếu các cấu hình được xem xét rồi chọn cấu hình theo kết quả holdout; quy trình chọn chính thức cần ưu tiên CV trên train và khóa test trước khi phân tích.

## 7.4. Giới hạn explanation/LLM

Stage 4 dùng một model dịch vụ với một cấu hình và 20 SMS. LLM có thể biến dấu hiệu quan sát thành nguyên nhân dự đoán hoặc gọi URL là rút gọn/an toàn/nguy hiểm khi chưa có kiểm tra. Evidence-guided phụ thuộc vào feature evidence và nhãn của SVM; nó giải thích phép tính, không chứng minh label đúng. Một số claim có thể cần rà soát thủ công ở cấp từng câu. Request/chi phí được log, nhưng chi phí là ước tính theo giá tham chiếu, billing không xác minh; không có phép đo latency hay robustness khi API/tool lỗi.

Mẫu 20 được chọn có chủ đích từ lỗi và bất đồng, với phân bố nhãn lệch 15:5. Kết quả không đại diện cho toàn test. Chỉ một AI rater đã chấm; không có human evaluation, agreement hay inter-rater reliability. Dù mã phương pháp bị ẩn và thứ tự xáo trộn, feature score trong nội dung có thể làm lộ điều kiện. Likert ordinal, cỡ mẫu nhỏ, ceiling effects và ties làm giới hạn kiểm định. Không có cơ sở để khẳng định usefulness cho người thật hoặc Evidence-guided giảm hallucination tổng thể.

## 7.5. Hướng phát triển

1. Phiên bản hóa dataset và audit tự động; đối chiếu tệp gốc qua hash, giải thích chênh lệch số dòng/duplicate trước lần chạy tiếp.
2. Khóa test trước tuning; báo cáo repeated stratified CV, bootstrap confidence interval và kiểm tra temporal/cross-dataset; thêm subgroup có/không URL và theo ngôn ngữ.
3. Mở rộng sang ba lớp legitimate/spam/phishing nếu mục tiêu nghiên cứu cần phân biệt spam, với nhãn được adjudicate và metric macro/per-class.
4. So sánh cost-sensitive thresholds và calibration, công bố tradeoff FN/FP thay vì một lựa chọn threshold mặc định.
5. Với explanation, dùng hai hoặc nhiều người đánh giá độc lập, blind key kín, rubric có ví dụ neo, adjudication và inter-rater agreement; lấy mẫu ngẫu nhiên test song song với mẫu lỗi có chủ đích.
6. Đánh giá claim-level grounding: mỗi câu trỏ đến token/evidence/score; kiểm tra tự động phép cộng score và kiểm tra thủ công diễn giải. Đo consistency qua nhiều lần sinh và độ nhạy với prompt.
7. Nếu xây dựng agent theo SmishX, cần riêng threat model cho mở URL, SSRF, nội dung web không tin cậy, quyền riêng tư SMS, logging, độ trễ, chi phí và hành vi fallback. Đây là hướng đề xuất, chưa triển khai trong project.

# Chương 8. Kết luận

Dự án đã nối bốn giai đoạn thành một nghiên cứu thực nghiệm về phân loại smishing và giải thích dự đoán. Audit xác nhận tập binary cuối có 863 mẫu, gồm 610 legitimate và 253 phishing; đây là từ corpus ba nhãn 1.200 dòng với 25 duplicate cùng nhãn bị loại và 312 spam bị loại. Không có malformed row hoặc conflict group trong tệp được kiểm tra. Hai baseline dùng cùng split stratified seed 42 và cùng TF–IDF word unigram–bigram. LinearSVC đạt accuracy 0,9711, recall phishing 0,9608, F1 0,9515 và hai false negative; MNB đạt accuracy 0,9133, recall 0,7451, F1 0,8352 và 13 false negative. Precision NB cao hơn nhẹ và FP thấp hơn một mẫu. Với ưu tiên phát hiện phishing trong bộ đánh giá này, LinearSVC là nguồn hợp lý cho phần explanation.

Stage 3 cho thấy một số biến thể từ/ký tự và tuning tạo metrics gần nhau trên test; `char_wb` cùng SVM đứng đầu CV theo báo cáo lưu, nhưng không có bằng chứng đủ để tuyên bố cải thiện khái quát hóa. Stage 4 sinh thành công 40 explanations theo thiết kế paired, dùng 20 tin giống nhau, không gửi ground truth, loại pilot và lưu usage. AI ratings cho Evidence-guided điểm cao hơn về completeness/usefulness sau hiệu chỉnh Holm, nhưng factual correctness không cho lợi thế; faithfulness gần hòa. Kết quả đánh giá này chưa có người chấm nên không chứng minh giá trị với người dùng.

Giá trị thực tế của project là pipeline baseline tái lập, quy trình audit có thể kiểm tra, phân tích cụ thể false negative/false positive và phép so sánh explanation có grounding theo decision score. Project chưa đạt tới việc tái triển khai SmishX, đánh giá người dùng, kiểm chứng URL/context, benchmark đa tập hay xác nhận an toàn vận hành. Kết luận phù hợp là: LinearSVC vượt MNB trên test hiện tại theo recall/F1 phishing; Evidence-guided cho thấy tín hiệu tăng completeness/usefulness trong AI rating; cả hai phát hiện đều cần xác nhận thêm trên dữ liệu và người đánh giá độc lập trước khi suy rộng.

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

**Quy ước trích dẫn:** Các con số kết quả của project được dẫn đến artifact gốc trong bảng evidence map/phụ lục; các con số nghiên cứu khác chỉ được trình bày với attribution và phạm vi paper tương ứng. Literature Survey là tài liệu làm việc học thuật, không phải systematic review theo PRISMA.

# Phụ lục

## Phụ lục A. Evidence map và kiểm kê nguồn

| Phần báo cáo | Nguồn kiểm chứng chính | Vai trò/giới hạn |
|---|---|---|
| Literature Survey | `/Users/johnnytran/Projects/NLP_SmishX/Literature_Survey_Smishing.md`; paper USENIX [1] | Khung khái niệm, related work, số liệu paper gốc. Không đồng nhất kết quả paper với project. |
| Dataset audit/preprocessing | `data/dataset.csv`; `results/stage3/summary.json`; `results/nb/metrics.json`; `results/nb/cleaned_binary_dataset.csv`; malformed/duplicate audit CSV | Số lượng raw/unique/binary; bản ghi lỗi; dedup; nhãn; hash. Audit ghi 0 malformed, 25 duplicates, 0 conflict. |
| Stage 2 Naive Bayes | `notebooks/tfidf_naive_bayes.ipynb`; `REPORT_NB.md`; `results/nb/metrics.json`; `results/nb/model_info.json`; `models/tfidf_naive_bayes.pkl` | Biến thể, vectorizer, hyperparameters, split và metrics. Notebook outputs được lưu. |
| Stage 2 SVM | `notebooks/tfidf_svm.ipynb`; `REPORT_SVM.md`; `results/svm/metrics.json`; `results/svm/model_info.json`; `models/tfidf_svm.pkl` | Cấu hình và kết quả baseline; model info ghi vocabulary 10.863 và fit TF–IDF trên train. |
| Stage 3 | `notebooks/Stage_3_Experimentation_Analysis.ipynb`; `Stage_3_Experimental_Report.md`; `results/stage3/summary.json`; `experiment_details.json`; `representation_metrics.csv`; `svm_hyperparameter_cv.csv`; `baseline_disagreements.csv` | Các biểu diễn, CV, so sánh, disagreements và lỗi. |
| Stage 4 generation | `notebooks/Stage_4_LLM_Explanation.ipynb`; `Stage_4_Explanation_Results.csv`; `Stage_4_Explanation_Prompts.md`; `results/stage4/official_generation_log.jsonl`; `official_summary.json`; `preparation_audit.json` | 40 output, prompts/config, token counts, selection audit, no ground truth in prompt. |
| Stage 4 blind/scoring | `Stage_4_Blind_Evaluation.csv`; `data/Stage_4_Explanation_Comparison_AI_Scored.xlsx`; `data/Stage_4_Explanation_Decoded_Analysis.xlsx`; `results/stage4/quantitative_summary_ai_ratings.csv`; `Stage_4_Explanation_Report.md` | Blind worksheet, AI ratings, decoded mapping and analysis. Không có human scores. |
| Stage 4 analysis notebook | `notebooks/Stage_4_Analysis.ipynb`; `src/analyze_stage4.py`; `results/stage4/figures/stage4_ai_score_comparison.png` | Notebook phân tích metrics, kiểm định và biểu đồ; không sửa dữ liệu gốc. |
| Báo cáo trước | `FINAL_PROJECT_REPORT.md`; `README.md`; `README_Stage_4.md` | Tài liệu tổng kết/điều hướng. Không thay thế nguồn kết quả. |

## Phụ lục B. Confusion matrix và metric theo lớp

Quy ước thứ tự nhãn: hàng nhãn thực tế `[legitimate, phishing]`; cột dự đoán `[legitimate, phishing]`.

CM_NB = [[120, 2], [13, 38]]; CM_SVM = [[119, 3], [2, 49]].

| Mô hình/lớp | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| NB, legitimate | 0,9023 | 0,9836 | 0,9412 | 122 |
| NB, phishing | 0,9500 | 0,7451 | 0,8352 | 51 |
| SVM, legitimate | 0,9835 | 0,9754 | 0,9794 | 122 |
| SVM, phishing | 0,9423 | 0,9608 | 0,9515 | 51 |

## Phụ lục C. Mẫu giải thích được phân tích

Các mã S01, S05, S11, S14, S19, S20 là mã mẫu trong phân tích Stage4, không phải thứ tự đánh giá mù. Phân tích định tính được trình bày trong Chương 6 để tránh sao chép dài toàn bộ 40 output. Toàn bộ văn bản chính thức, prompt và kết quả giữ nguyên trong CSV/Excel nguồn. Không đưa nội dung SMS đầy đủ vào báo cáo này nhằm hạn chế lộ thông tin nhạy cảm và giữ báo cáo tập trung.

## Phụ lục D. Hướng dẫn tái lập

1. Mở dự án `smishing-baseline` và kiểm tra phiên bản Python/thư viện theo file `requirements.txt`, `requirements-stage3.txt` cùng metadata trong metrics.
2. Chạy notebook `notebooks/tfidf_naive_bayes.ipynb` và `notebooks/tfidf_svm.ipynb` để xem baseline và outputs đã lưu; chạy theo thứ tự cell nếu muốn tái tạo.
3. Dùng `notebooks/Stage_3_Experimentation_Analysis.ipynb` để đọc/tái tạo các biến thể biểu diễn và tuning; giữ nguyên split manifest và chỉ tuning trên train.
4. Stage4 explanation generation cần quyền truy cập Gemini API và cấu hình bí mật cục bộ; không đưa key vào notebook/report. Không chạy lại 40 request chỉ để xem report vì đây là request có chi phí; các output chính thức đã lưu.
5. Mở `notebooks/Stage_4_Analysis.ipynb` để kiểm tra phân tích AI ratings. Human scoring worksheet vẫn để trống theo quy trình; báo cáo này không tạo điểm human giả.
6. Các hình trong `results/final_report/figures/` được sinh từ metrics đã kiểm toán và có thể tái tạo bằng script/đoạn tạo hình tương ứng; không chỉnh sửa ảnh kết quả gốc ở các thư mục giai đoạn.

## Phụ lục E. Ghi chú về độ tin cậy của kết luận

- **Quan sát trực tiếp:** counts dataset, split, metrics, model score/evidence, số request và AI scores trong artifacts đã lưu.
- **Diễn giải có căn cứ:** LinearSVC phát hiện nhiều phishing hơn trong test; S01/S11/S20 là FP và S14/S19 là FN; Evidence-guided có điểm AI completeness/usefulness cao hơn.
- **Chưa chứng minh:** khả năng tổng quát sang dữ liệu mới; nguyên nhân nhân quả tổng quát của sai số; mức độ người dùng thật hiểu/được bảo vệ hơn; Evidence-guided làm giảm hallucination; URL trong ví dụ có độc hại/an toàn ngoài đời; hiệu quả kinh tế/vận hành.

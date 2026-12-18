# Phát hiện smishing và giải thích dự đoán bằng mô hình ngôn ngữ lớn: nghiên cứu thực nghiệm trên dự án SmishX

**Báo cáo nghiên cứu tổng hợp bốn giai đoạn**  
**Ngôn ngữ:** Tiếng Việt  
**Ngày hoàn tất:** 13-12-2026  
**Thông tin môn học/đơn vị:** Không có trong tài liệu dự án được kiểm tra.  
**Phạm vi:** Literature Survey, baseline TF–IDF, experimentation & analysis, LLM-based explanation extension

> **Tuyên bố về phạm vi.** Đây là nghiên cứu thực nghiệm độc lập lấy bài báo SmishX làm động lực và điểm tham chiếu. Dự án này không tái triển khai đầy đủ SmishX. Hệ thống trong dự án huấn luyện bộ phân loại nhị phân TF–IDF trên nội dung SMS, sau đó dùng Gemini để tạo hai loại giải thích cho dự đoán của LinearSVC. Dự án không triển khai pipeline agent thu thập URL, lịch sử tên miền, nội dung website, ảnh chụp trang hay đối chiếu thương hiệu như hệ thống gốc.

## Tóm tắt

Tin nhắn lừa đảo (smishing) là một bài toán phân loại văn bản ngắn, trong đó tin nhắn dịch vụ hợp lệ có thể trông giống tin lừa đảo. Cả hai loại đều có thể chứa đường dẫn, lời nhắc thao tác, thông tin tài khoản hoặc tên thương hiệu. Nghiên cứu này tổng hợp bốn giai đoạn của dự án SmishX NLP: khảo sát tài liệu về phát hiện SMS phishing, xây dựng baseline TF--IDF với Multinomial Naive Bayes và LinearSVC, so sánh các biểu diễn từ và ký tự cùng việc tinh chỉnh SVM, và mở rộng bằng cách sinh giải thích với mô hình ngôn ngữ lớn (LLM).

Bộ dữ liệu thực nghiệm gồm 1.200 SMS đọc được và đủ cấu trúc. Sau khi loại 25 bản ghi trùng cả nội dung lẫn nhãn, còn lại 1.175 bản ghi duy nhất. Tiếp theo, 312 mẫu spam bị loại khỏi bài toán nhị phân, nhãn smishing được ánh xạ thành phishing, và còn 863 mẫu: 610 hợp lệ và 253 phishing. Kết quả audit không ghi nhận dòng lỗi, nhãn thiếu, hay nhóm trùng nội dung nhưng khác nhãn. Chia tập phân tầng 80/20 với seed 42 cho 690 mẫu huấn luyện và 173 mẫu kiểm tra.

Trên cùng tập kiểm tra, MultinomialNB đạt accuracy 0,9133, precision phishing 0,9500, recall phishing 0,7451 và F1 0,8352. LinearSVC đạt 0,9711, 0,9423, 0,9608 và 0,9515. Số false negative giảm từ 13 xuống 2, trong khi false positive tăng từ 2 lên 3. Với mục tiêu giảm bỏ sót phishing trên bộ kiểm tra này, LinearSVC phù hợp hơn để làm nguồn giải thích. Kết quả này dựa trên một tập kiểm tra và một lần chia cố định, nên chưa đủ để kết luận LinearSVC luôn vượt trội.

Giai đoạn 3 so sánh TF--IDF với unigram, unigram--bigram, character 3--5 gram và character-within-word 3--5 gram, cho cả hai bộ phân loại. Đồng thời, 12 cấu hình SVM được thử bằng stratified five-fold cross-validation, chỉ trên tập huấn luyện. Biểu diễn char_wb cùng LinearSVC dẫn đầu theo F1 phishing trung bình trong CV (0,9521). Trên tập kiểm tra, kết quả này bằng với baseline word-level đến bốn chữ số. Vì tập kiểm tra nhỏ và chỉ có một lần chia, kết quả này chỉ mang tính tham khảo.

Giai đoạn 4 chọn 20 tin từ 173 mẫu kiểm tra, gồm toàn bộ 5 lỗi của LinearSVC, toàn bộ 12 bất đồng giữa NB và SVM, và thêm các mẫu theo quy tắc đã lưu. Mỗi tin được sinh giải thích theo hai điều kiện, tạo ra 40 đầu ra JSON hợp lệ từ Gemini (gemini-3.8-flash). Prompt không chứa nhãn thật. Một lượt chấm bằng ChatGPT/AI theo thang 1–5 cho thấy điều kiện Evidence-guided có điểm trung bình cao hơn về đầy đủ (+0,95) và hữu ích (+1,00), và cả hai khác biệt còn ý nghĩa sau hiệu chỉnh Holm. Điểm đúng sự thật trung bình ở Evidence-guided thấp hơn 0,35, nhưng khác biệt này không còn ý nghĩa sau hiệu chỉnh. Đó là đánh giá bằng AI, không phải bằng con người. Ngoài ra, bài chấm có thể đoán được điều kiện qua nội dung, cỡ mẫu chỉ 20, và mẫu được chọn thiên về các trường hợp lỗi và bất đồng. Vì vậy, chưa thể kết luận Evidence-guided tốt hơn cho người dùng.

*Từ khóa:* smishing; SMS phishing; TF--IDF; Multinomial Naive Bayes; LinearSVC; giải thích mô hình; LLM; Gemini; đánh giá ghép cặp.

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

Smishing là lừa đảo qua SMS, trong đó kẻ xấu mạo danh một bên đáng tin hoặc tạo ra tình huống khiến người nhận bấm liên kết, gọi điện, cung cấp thông tin hay làm một việc có hại. Việc phân biệt tin lừa đảo với thông báo thật không đơn giản như tìm một từ khóa. Tin báo giao hàng hợp lệ cũng có thể chứa đường dẫn và lời nhắc thanh toán. Cảnh báo bảo mật có thể nhắc đến OTP, khóa SIM hay KYC để hướng dẫn người nhận tránh lừa đảo. Ngược lại, một SMS lừa đảo có thể cố tình bắt chước cách viết của thông báo dịch vụ. Do đó, lỗi phân loại có thể đến từ nhiều nguyên nhân: nội dung ngắn và thiếu ngữ cảnh, URL không thể kiểm tra chỉ qua chuỗi hiển thị, văn bản đa ngôn ngữ, lỗi mã hóa, và nhãn dữ liệu không đồng nhất.

NLP và học máy biến văn bản thành các vector số để phân lớp. TF--IDF là một baseline gọn nhẹ, dễ tái lập và thường phù hợp làm mốc so sánh cho văn bản. Naive Bayes và SVM đại diện cho hai cách học khác nhau. Naive Bayes ước lượng xác suất của từng lớp dựa trên giả định các đặc trưng độc lập có điều kiện. SVM tìm một siêu phẳng phân tách hai lớp với biên lớn nhất trong không gian đặc trưng. Tuy nhiên, nhãn dự đoán tự nó không cho biết vì sao một tin bị đánh dấu. Trong các ứng dụng liên quan đến an toàn, giải thích có thể giúp người dùng xem xét lại cảnh báo. Nhưng nếu giải thích sai, hoặc được trình bày quá chắc chắn, nó có thể tạo ra niềm tin sai.

## 1.2. Động lực và khoảng cách với nghiên cứu gốc

Wang và cộng sự (2025) nghiên cứu phát hiện SMS phishing có giải thích bằng các tác nhân dựa trên LLM \[1\]. Điểm nổi bật trong thiết kế của họ là hệ thống không chỉ xét nội dung SMS mà còn thu thập thêm ngữ cảnh bên ngoài như chuỗi chuyển hướng URL, thông tin tên miền, website và thương hiệu. Các thông tin này làm căn cứ cho cả quyết định lẫn lời giải thích. Bài báo phân biệt ba nhãn legitimate, spam và phishing, và đánh giá cả khả năng phân loại, chất lượng giải thích lẫn tương tác của người dùng. Tác giả báo cáo accuracy tổng thể 98,8% trên 1.200 tin và một nghiên cứu người dùng với tổng cộng N=175. Các kết quả này thuộc thiết lập của bài báo, không phải kết quả của dự án hiện tại.

Dự án chọn SmishX làm nền tảng học thuật vì nó kết nối hai vấn đề: quyết định phát hiện phishing và khả năng giải thích quyết định đó cho con người. Tuy vậy, phạm vi triển khai của dự án hẹp hơn đáng kể. Baseline chỉ dùng nội dung SMS, thực hiện phân loại nhị phân legitimate/phishing, và không truy cập URL hay website. Phần giải thích dùng Gemini để diễn đạt dự đoán của một LinearSVC đã huấn luyện, có và không kèm bằng chứng về đóng góp của đặc trưng. Vì thế, tên "SmishX" trong dự án chỉ là nguồn cảm hứng và bối cảnh nghiên cứu. Nó không hàm ý dự án tương đương về kiến trúc hay năng lực với hệ thống gốc.

## 1.3. Vấn đề nghiên cứu

Nghiên cứu xem xét hai bài toán liên quan nhưng không giống nhau:

1\. **Phân loại.** Với một SMS \(x\), dự đoán nhãn \(y ∈ {0, 1}\), trong đó 0 là hợp lệ và 1 là phishing. Spam bị loại khỏi thí nghiệm nhị phân, nên hệ thống không trả lời câu hỏi "spam hay legitimate" như một bộ phát hiện ba lớp.

2\. **Giải thích.** Với một SMS, nhãn do LinearSVC dự đoán. Tùy điều kiện, một tập bằng chứng lấy trực tiếp từ bộ phân loại được đưa vào để sinh ra một mô tả có cấu trúc. Lời giải thích cần phân biệt giữa dấu hiệu ngôn ngữ quan sát được và bằng chứng về phép tính của bộ phân loại.

Nghiên cứu không đánh giá độ an toàn khi vận hành, độ chính xác trong kiểm tra URL, tác động lên hành vi người dùng, hay khả năng triển khai tại nhà mạng. Những câu hỏi đó cần dữ liệu, quy trình và nghiên cứu người dùng riêng.

## 1.4. Mục tiêu và câu hỏi nghiên cứu

Mục tiêu của nghiên cứu gồm bốn phần: kiểm toán dữ liệu; triển khai và so sánh hai baseline trên cùng một cách chia dữ liệu; đánh giá các biến thể biểu diễn TF--IDF; và khảo sát khả năng dùng LLM để trình bày giải thích theo hai điều kiện, LLM-only và Evidence-guided, trên cùng các SMS.

| Mã | Câu hỏi nghiên cứu | Phạm vi trả lời bằng dữ liệu hiện có |
|---|---|---|
| RQ1 | TF--IDF + MultinomialNB và TF--IDF + LinearSVC khác nhau thế nào trên cách chia hiện tại? | Metrics, ma trận nhầm lẫn và tập bất đồng trên 173 mẫu kiểm tra. |
| RQ2 | Biểu diễn từ/ký tự và tinh chỉnh SVM ảnh hưởng ra sao trong Giai đoạn 3? | So sánh các cấu hình đã chạy; không suy rộng ra ngoài dataset và cách chia này. |
| RQ3 | Evidence-guided có thay đổi các khía cạnh chất lượng giải thích so với LLM-only không? | Điểm của một AI rater trên 20 cặp, phân tích thăm dò. |
| RQ4 | Các lỗi phân loại và giải thích cho thấy điều gì về giới hạn của hệ thống? | Phân tích các trường hợp đã lưu; không xác định nguyên nhân nhân quả phổ quát. |

## 1.5. Phạm vi, đóng góp và bố cục

Các đóng góp triển khai gồm: (i) kiểm toán và xử lý dataset ba nhãn thành bài toán nhị phân; (ii) hai pipeline baseline dùng cùng cách chia và cùng vectorizer; (iii) thí nghiệm biểu diễn và tinh chỉnh ở Giai đoạn 3; (iv) phương pháp lấy đóng góp tuyến tính của đặc trưng cho SVM; (v) so sánh ghép cặp 40 lời giải thích được sinh ra trên cùng 20 SMS, với nhãn thật không đưa vào prompt; và (vi) lưu lại dấu vết về cấu hình, prompt, kết quả, thông tin sử dụng token, bảng đánh giá và notebook.

Đóng góp nghiên cứu cần được trình bày đúng mức. Kết quả cho thấy LinearSVC tốt hơn Naive Bayes về recall và F1 cho lớp phishing trên tập kiểm tra hiện tại. Evidence-guided được AI rater đánh giá cao hơn về completeness và usefulness trong mẫu giải thích này. Dự án chưa có đánh giá từ con người, chưa tái lập được hệ thống SmishX gốc, chưa đánh giá trên dữ liệu hay ngôn ngữ khác, và chưa chứng minh rằng giải thích giúp người dùng ra quyết định tốt hơn.

# Chương 2. Cơ sở lý thuyết và tổng quan nghiên cứu

## 2.1. Phishing, smishing và spam SMS

Phishing là hình thức lừa đảo dùng sự mạo danh hoặc thông điệp gây hiểu lầm để dẫn người nhận đến một hành động gây hại. Smishing là phishing thực hiện qua SMS. Spam SMS thường chỉ là tin quảng cáo không mong muốn, và không nhất thiết có yếu tố mạo danh hay đánh cắp thông tin. Việc tách hai loại này có ý nghĩa thực nghiệm: nếu gộp spam với phishing, mô hình sẽ phải học một mục tiêu khác. Trong bài báo SmishX, ba nhãn được giữ riêng. Dự án hiện tại loại bỏ spam và chỉ đánh giá hai lớp còn lại.

Các dấu hiệu thường gặp gồm liên kết, yêu cầu xác minh, tạo áp lực thời gian, hứa hẹn lợi ích, mạo danh thương hiệu, yêu cầu mã hoặc thông tin đăng nhập, và tên miền lạ. Dẫu vậy, mỗi dấu hiệu chỉ là một tín hiệu có thể có, chứ không phải quy tắc quyết định đầy đủ. URL hợp pháp cũng có thể được rút gọn. Một thông điệp chống lừa đảo có thể chứa các từ như "OTP" hay "SIM block". Văn bản bất thường cũng có thể do lỗi mã hóa gây ra. Bởi thế, bài toán cần cân bằng giữa việc nhận ra tín hiệu và nguy cơ hiểu sai ngữ cảnh.

## 2.2. Phân loại văn bản và preprocessing

Trong phân loại văn bản có giám sát, tập huấn luyện gồm các cặp (x_i, y_i). Bộ trích xuất đặc trưng chuyển chuỗi x_i thành một vector x⃗_i, và bộ phân loại học một hàm f(x⃗) để dự đoán nhãn. Với SMS, các lựa chọn đặc trưng gồm token từ, n-gram ký tự, dấu câu, URL, số điện thoại và các đặc trưng cấu trúc khác. Pipeline của dự án dùng TF--IDF với token từ, n-gram độ dài một và hai. Giai đoạn 3 mở rộng sang n-gram ký tự.

Tiền xử lý gồm hai tầng cần tách bạch. Tầng thứ nhất là kiểm toán dữ liệu và nhãn, nhằm loại các bản ghi không hợp lệ, trùng lặp hoặc nằm ngoài mục tiêu. Tầng thứ hai là chuẩn hóa văn bản, có thể làm thay đổi chuỗi đầu vào trước khi vectorizer xử lý. Báo cáo này chỉ mô tả các thao tác có trong notebook và script: đọc CSV theo cột SMS và label, chuẩn hóa nhãn smishing thành nhãn phishing nhị phân, loại trùng lặp cùng nội dung và nhãn, loại spam, và để TF--IDF học trên tập huấn luyện. Không có bằng chứng cho thấy dự án có thực hiện lemmatization, stemming, dịch ngôn ngữ, làm sạch URL hay chuẩn hóa Unicode như một bước chung. Do đó, các thao tác này không được mô tả là đã triển khai.

## 2.3. TF–IDF

Term Frequency (TF) phản ánh mức độ xuất hiện của một term t trong tài liệu d. Inverse Document Frequency (IDF) làm giảm trọng số của các term xuất hiện phổ biến trong nhiều tài liệu. Với cấu hình TfidfVectorizer của scikit-learn được dùng làm mốc trong dự án, IDF được làm trơn theo công thức:

idf(t) = ln((1 + n) / (1 + df(t))) + 1

Trong đó n là số tài liệu huấn luyện và df(t) là số tài liệu chứa term t. Khi sublinear_tf = True, tần suất được thay bằng 1 + ln(tf(t, d)) với tf > 0. Vector TF--IDF cuối cùng được chuẩn hóa theo chuẩn L2, theo cấu hình mặc định của vectorizer:

TF(tf, t, d) = 1 + ln(tf_{t,d}), khi tf > 0. TF--IDF(t, d) = TF(tf, t, d) × idf(t), sau đó chuẩn hóa vector theo chuẩn L2.

Biểu diễn này phù hợp làm baseline vì vừa giảm ảnh hưởng của các term phổ biến, vừa làm nổi bật các term có khả năng phân biệt trong tài liệu. Với SMS ngắn, unigram chỉ giữ từ đơn. Bigram giữ được một số cụm liền kề như "account verify". N-gram ký tự có thể giữ lại một phần dấu hiệu chính tả, URL và các biến thể chuỗi, nhưng làm tăng số chiều và có thể học các mẫu bề mặt không ổn định. Vectorizer chỉ được fit trên tập huấn luyện, sau đó mới transform tập kiểm tra. Cách làm này tránh rò rỉ từ vựng và tần suất từ tập kiểm tra vào quá trình huấn luyện.

## 2.4. Multinomial Naive Bayes

Định lý Bayes được viết như sau:

P(c | x) = P(x | c) × P(c) / P(x)

Multinomial Naive Bayes (MNB) giả định các đặc trưng từ độc lập với nhau khi biết lớp. Trong biểu diễn bag-of-words, quyết định phân lớp có thể viết dưới dạng:

ĉ = arg max_c [ln P(c) + Σ_j x_j ln P(t_j | c)]

Tham số làm trơn Laplace (α) tránh việc gán xác suất bằng 0 cho những đặc trưng chưa xuất hiện trong một lớp. MNB đơn giản, nhanh khi huấn luyện, và thường là một baseline văn bản mạnh. Tuy nhiên, giả định độc lập chỉ là một xấp xỉ. Thứ tự từ, phủ định và cấu trúc thông điệp không được mô hình hóa trực tiếp, ngoại trừ phần nào qua các n-gram. Cấu hình của dự án dùng MultinomialNB(alpha=1.0, fit_prior=True) trên trọng số TF--IDF. TF--IDF không phải là tần suất đếm thô, nhưng MNB vẫn có thể áp dụng cho vector không âm như trong cấu hình này.

## 2.5. Support Vector Machine tuyến tính

SVM tuyến tính tìm một siêu phẳng phân tách hai lớp trong không gian đặc trưng. Hàm quyết định có dạng:

f(x⃗) = w⃗ᵀ x⃗ + b

Theo quy ước của pipeline, một tin được dự đoán là phishing khi f(x⃗) > 0. Giá trị âm hướng về legitimate. SVM cực đại hóa biên có điều kiện, cho phép một số vi phạm, và mức độ cho phép này được kiểm soát bởi tham số C. Khi C lớn, mô hình phạt mạnh các lỗi huấn luyện. Khi C nhỏ, mô hình chấp nhận nhiều vi phạm hơn để ưu tiên một biên rộng. LinearSVC không trả về xác suất đã hiệu chỉnh theo mặc định. Decision score chỉ cho biết phía và khoảng cách có hướng tới ranh giới tuyến tính, nên không được diễn giải thành xác suất hay độ tin cậy.

Với văn bản thưa, LinearSVC là baseline phù hợp vì xử lý được vector có số chiều rất cao và học được một biên tuyến tính. Mô hình có thể khai thác tổ hợp trọng số của từ và n-gram. Điểm yếu là nó phụ thuộc vào dữ liệu có nhãn, chỉ học từ biểu diễn đã cho, và không suy luận được ngữ nghĩa sâu hay kiểm tra URL bên ngoài.

## 2.6. Chỉ số đánh giá

Với lớp phishing là lớp dương, ma trận nhầm lẫn gồm true positive (TP), false positive (FP), false negative (FN) và true negative (TN). Trong các ma trận của báo cáo, hàng là nhãn thật và cột là nhãn dự đoán. Các chỉ số được tính như sau:

Accuracy = (TP + TN) / (TP + TN + FP + FN); Precision = TP / (TP + FP); Recall = TP / (TP + FN); F1 = 2 × Precision × Recall / (Precision + Recall).

Accuracy cho biết tỷ lệ dự đoán đúng tổng thể, nhưng có thể che khuất lỗi ở lớp thiểu số. Precision đo trong số tin bị cảnh báo là phishing, có bao nhiêu tin thật sự là phishing. Recall đo trong số tin phishing thật, có bao nhiêu tin được phát hiện. FN là tin phishing bị xếp vào legitimate, và có thể khiến người dùng không nhận được cảnh báo. FP là tin hợp lệ bị cảnh báo nhầm, có thể gây phiền toái và làm giảm niềm tin vào hệ thống. Trong bài toán phát hiện smishing, cần báo cáo recall và số FN cùng với precision, vì việc giảm bỏ sót thường quan trọng, nhưng nó đi kèm với cảnh báo sai và cần được đo lường. Không nên xem một chỉ số đơn lẻ là tiêu chí triển khai đầy đủ.

## 2.7. XAI, tính trung thực và chất lượng giải thích

Explainable AI (XAI) gồm các cách trình bày những yếu tố liên quan đến quyết định của mô hình. Faithfulness hỏi xem giải thích có phản ánh đúng cơ chế của mô hình hay không. Factual correctness hỏi các khẳng định trong giải thích có đúng với SMS và nguồn bằng chứng hay không. Một lời giải thích có thể mô tả đúng SMS nhưng không trung thực với bộ phân loại, hoặc mô tả đúng trọng số của bộ phân loại nhưng chứa một diễn giải ngôn ngữ sai. Relevance đo mức độ tập trung vào quyết định. Consistency đo độ ổn định và nhất quán giữa các giải thích. Completeness đo mức độ bao quát các thành phần cần thiết. Usefulness đo mức hỗ trợ người đọc đạt mục đích của họ. Một giải thích hữu ích không nhất thiết đúng sự thật, và một giải thích đúng sự thật cũng không tự động hữu ích.

Trong dự án, Evidence-guided đưa vào decision score, intercept và đóng góp của từng đặc trưng. Ngược lại, LLM-only chỉ nhận SMS và nhãn dự đoán, rồi diễn đạt các dấu hiệu quan sát được cùng một suy luận ngôn ngữ. Prompt yêu cầu không gán các dấu hiệu quan sát được thành nguyên nhân bên trong của LinearSVC khi không có bằng chứng. Tuy vậy, ràng buộc trong prompt không đảm bảo mô hình luôn tuân thủ.

## 2.8. LLM trong sinh giải thích

LLM có thể tạo văn bản dễ đọc từ đầu vào có cấu trúc. Tuy nhiên, nó cũng có thể thêm những diễn giải chưa được kiểm chứng, nhầm lẫn quan hệ nhân quả, hoặc suy diễn mức độ an toàn của một URL. Evidence-guided cung cấp căn cứ cụ thể hơn. Đổi lại, nếu bằng chứng không đầy đủ, hoặc bản thân bộ phân loại dự đoán sai, lời giải thích vẫn có thể trình bày một kết quả sai một cách thuyết phục. Vì thế, đánh giá cần tách riêng các tiêu chí: tính đúng của nội dung, tính trung thực với mô hình, độ đầy đủ và tính hữu ích. Trong giai đoạn này, nhãn thật chỉ được ghép vào sau khi sinh giải thích để phân tích. Prompt chính thức không chứa nhãn thật.

## 2.9. Nghiên cứu liên quan và khoảng trống

SmishX \[1\] kết hợp trích xuất thông tin từ SMS với các công cụ lấy ngữ cảnh về URL, tên miền, website và thương hiệu. Hệ thống dùng các prompt phân tích để phân biệt phishing, spam và legitimate, rồi sinh một giải thích ngắn. Bài báo sử dụng tập 1.200 SMS gồm 622 legitimate, 259 phishing và 319 spam, trong đó 636 tin có URL. Tác giả báo cáo accuracy toàn hệ thống là 98,8%. Trong nghiên cứu người dùng, độ chính xác nhận diện tăng từ 0,712 lên 0,928 sau khi người tham gia đọc giải thích, với điểm SUS trung bình là 82,6. Bài báo cũng báo cáo completeness 2,98/3 và factual consistency 0,99 trên mẫu giải thích được đánh giá. Đây là kết quả trong môi trường và quy trình của bài báo. Nó không phải kết quả của dự án, và không thể so sánh trực tiếp với các điểm AI ở Giai đoạn 4. Bài báo cũng thảo luận về rủi ro giải thích sai và các giới hạn về nhóm người tham gia, giao diện và kiểm thử đối kháng. Kết quả này tạo động lực cho nghiên cứu giải thích dựa trên bằng chứng, nhưng không thể so trực tiếp với baseline nhị phân của dự án, vì pipeline, nhãn, ngữ cảnh và quy trình đều khác nhau.

Các nguồn trong khảo sát tài liệu gồm: nghiên cứu phát hiện smishing bằng học máy \[2\], bộ dữ liệu SMS phishing \[3\], PhishE \[4\], ExplainableDetector cho phát hiện spam SMS \[5\], KorSmishing Explainer cho tiếng Hàn \[6\], SpaLLM-Guard cho spam SMS \[7\], nghiên cứu về khả năng người dùng phát hiện SMS phishing \[8\], và PhishAgent cho phát hiện webpage phishing \[9\]. Các công trình này giải quyết những tác vụ và bộ dữ liệu khác nhau, nên con số accuracy giữa các bài không thể xếp hạng như một benchmark chung. Một số nguồn chỉ có metadata hoặc tóm tắt, hoặc không có toàn văn đủ để kiểm chứng chi tiết. Báo cáo này không đưa các con số chưa kiểm tra vào phân tích định lượng.

Khoảng trống phù hợp với dự án này không nằm ở việc thiếu một mô hình có accuracy cao hơn. Vấn đề là cần kiểm tra sự khác biệt giữa "giải thích nghe có vẻ hợp lý về mặt ngôn ngữ" và "giải thích có căn cứ vào quyết định của bộ phân loại". Giai đoạn 4 tạo ra một phép so sánh có kiểm soát trên cùng các mẫu. Tuy nhiên, điểm đánh giá hiện tại do AI chấm. Có thể xem đây là bước thăm dò và xây dựng quy trình đánh giá, chưa phải bằng chứng về hiệu quả của giải thích đối với con người.

# Chương 3. Phương pháp nghiên cứu

## 3.1. Thiết kế tổng quát

Nghiên cứu gồm bốn pha nối tiếp. Pha 1 tổng hợp tài liệu và xác định khác biệt giữa smishing, spam và legitimate. Pha 2 xử lý dataset nhị phân, huấn luyện hai baseline MNB và LinearSVC, rồi lưu lại metrics và các trường hợp lỗi. Pha 3 so sánh các biến thể biểu diễn từ/ký tự và cấu hình SVM trên tập huấn luyện bằng cross-validation, sau đó đánh giá cấu hình đã chọn trên tập kiểm tra cố định. Pha 4 chọn 20 mẫu từ tập kiểm tra và sinh hai giải thích cho mỗi mẫu theo điều kiện ghép cặp LLM-only và Evidence-guided. Sau khi sinh, một AI rater chấm mù theo sáu tiêu chí.

![Hình 1. Quy trình audit và chia tập dữ liệu](results/final_report/figures/preprocessing_flow.png)

![Hình 2. Phân bố lớp sau xử lý](results/final_report/figures/class_distribution.png)

## 3.2. Dataset và nguồn

Dataset CSV gốc nằm trong `data/dataset.csv`, với các cột sử dụng gồm `SMS`, `label` và các cột metadata `if_URL`, `if_phone`, `if_email`. File audit `results/stage3/summary.json` ghi nhận 1.200 bản ghi, không thiếu SMS hay label, và không có dòng malformed. Phân bố nhãn gốc là 622 legitimate, 319 spam và 259 smishing. Các con số này mô tả đúng tệp đã kiểm tra. Chúng không nhất thiết giống hệt dataset ban đầu của paper SmishX, dù tổng số bản ghi đều là 1.200.

Baseline chỉ sử dụng trường SMS và label, đúng theo pipeline đã lưu. Metadata URL, phone và email không được đưa vào làm đặc trưng cho classifier trong kết quả baseline. Nội dung SMS có thể dùng nhiều ngôn ngữ, chứa URL, lỗi mã hóa hoặc xuống dòng. Dự án không xây dựng bước chuyển đổi ngôn ngữ và cũng không kiểm chứng URL bên ngoài.

## 3.3. Audit và preprocessing

| Bước | Số lượng | Giải thích |
|---|---:|---|
| Dòng đọc được trong CSV | 1.200 | Số bản ghi đầu vào. |
| Dòng có cấu trúc hợp lệ | 1.200 | Không phát hiện dòng lỗi định dạng; 0 bản ghi bị loại. |
| SMS/label thiếu | 0 | Không có bản ghi nào bị loại vì thiếu hai trường bắt buộc. |
| Trước khử trùng | 1.200 | Tất cả bản ghi đều hợp lệ. |
| Bản trùng cùng nội dung và nhãn bị loại | 25 | Giữ một bản cho mỗi cặp nội dung–nhãn. |
| Bản ghi duy nhất sau dedup | 1.175 | Không có nhóm cùng nội dung nhưng khác nhãn. |
| Bản spam bị loại khỏi binary task | 312 | Số spam duy nhất sau dedup; nhãn spam gốc trước dedup là 319. |
| Tập nhị phân cuối | 863 | 610 legitimate + 253 smishing/phishing. |

Ánh xạ nhãn là `legitimate → 0` và `smishing → phishing → 1`. Spam bị bỏ khỏi thí nghiệm nhị phân. Bản ghi gốc trong dataset không bị thay đổi, còn đầu ra đã xử lý được lưu riêng. Stage 3 audit cung cấp mã SHA-256 của dataset để xác định phiên bản đầu vào: `8d65e373b17477c34e8f1c619e6f59d249e8fca21276cabdd03a55d11a469285`.

Có một chỗ chưa khớp giữa các giai đoạn. Một hướng dẫn trước đó nêu 20 dòng lỗi và 27 SMS trùng. Trong khi đó, bản CSV và audit dùng cho thực nghiệm hiện tại ghi 0 dòng lỗi, 25 bản trùng cùng nhãn và 0 nhóm xung đột. Báo cáo này dùng kết quả audit của tệp thực tế và nêu rõ sự khác biệt để người đọc có thể truy vết. Không có cơ sở để gộp con số 20/27 vào kết quả hiện tại. Muốn so sánh với phiên bản dataset cũ thì cần đối chiếu hash và tệp gốc tương ứng.

## 3.4. Train/test split và kiểm soát leakage

Dữ liệu nhị phân được chia phân tầng với `test_size=0.2` và `random_state=42`. Tập huấn luyện gồm 690 mẫu (488 legitimate, 202 phishing), còn tập kiểm tra gồm 173 mẫu (122 legitimate, 51 phishing). Hai bộ phân loại được so sánh trên cùng các bản ghi kiểm tra. TF–IDF được fit bên trong pipeline chỉ trên tập huấn luyện, sau đó mới transform tập kiểm tra. Cách này ngăn phân bố từ vựng của tập kiểm tra ảnh hưởng đến việc học vectorizer. Giai đoạn 3 dùng stratified five-fold CV trên tập huấn luyện để chọn cấu hình, không dùng tập kiểm tra để tinh chỉnh. Tập kiểm tra chỉ được xem là một lần đánh giá cho cấu hình đã chọn.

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

Hai baseline cho phép so sánh một bộ phân loại xác suất đơn giản với một bộ phân loại biên tuyến tính mạnh trên vector văn bản thưa. Vì dùng cùng vectorizer và cùng cách chia dữ liệu, sự khác biệt về kết quả chủ yếu đến từ bộ phân loại. Pipeline NB và SVM được lưu ở các giai đoạn tương ứng. Giai đoạn 3 có thêm các thí nghiệm về biến thể n-gram và tinh chỉnh.

## 3.6. Experimentation and model selection

Giai đoạn 3 chạy bốn biểu diễn: word unigram, word unigram + bigram, character 3–5 gram và `char_wb` 3–5 gram. Mỗi biểu diễn được kết hợp với cả NB và LinearSVC. Sau đó, grid search SVM thử 12 cấu hình gồm C ∈ {0,1; 1; 10}, kernel linear hoặc RBF, và `class_weight` là None hoặc balanced. Tiêu chí chọn là F1 phishing trung bình trong 5-fold CV. Theo file CSV đã lưu, cấu hình tốt nhất là C=10, kernel linear, `class_weight=None`, với mean CV F1 là 0,9495. Một số dòng xếp hạng đầu có cấu hình balanced nhưng metric bằng nhau, do tập fold và biểu diễn cụ thể. Báo cáo Giai đoạn 3 tổng hợp kết quả theo biểu diễn và baseline. Nếu chỉ có một tập kiểm tra, không nên xem việc đổi C hoặc kernel là một phép so sánh độc lập trên tập kiểm tra.

Trong các biểu diễn, `char_wb` 3–5 kết hợp với LinearSVC có CV F1 phishing được báo cáo là 0,9521. Trên tập kiểm tra, `word_unigram`, `word_unigram_bigram` và `char_wb_3_5` đều có F1 0,9515 khi làm tròn. Cấu hình NB word unigram đạt F1 0,8478 và recall 0,7647. NB unigram–bigram đạt F1 0,8352 và recall 0,7451. Do đó, LinearSVC được chọn làm mô hình nguồn cho phần mở rộng giải thích. Lý do là nó có recall cao hơn trên tập kiểm tra và cho ra score tuyến tính cùng hệ số đặc trưng, nên có thể truy vết phép cộng. Đây là lựa chọn phù hợp với mục tiêu nghiên cứu, nhưng không có nghĩa là mọi hệ thống đều nên dùng SVM.

## 3.7. Tính đóng góp đặc trưng của LinearSVC

Với một vector TF–IDF x, LinearSVC tính decision score theo công thức s(x) = Σ_{j=1}^{p} x_j w_j + b. Đóng góp của đặc trưng j được định nghĩa trong pipeline là contrib_j = x_j × w_j. Nếu lớp phishing được mã hóa là 1, đóng góp dương sẽ đẩy score về phía phishing, còn đóng góp âm đẩy về phía legitimate. Intercept b dịch chuyển toàn bộ quyết định, và nhãn được dự đoán dựa trên dấu của tổng score. Vì x là vector thưa, chỉ những đặc trưng xuất hiện trong tin mới có đóng góp khác 0.

Danh sách các đặc trưng đóng góp dương và âm nhiều nhất không phải là bằng chứng về độ độc hại thực tế của một từ hay URL. Nó chỉ cho biết các thành phần tuyến tính của score đang hoạt động như thế nào với mô hình và vectorizer này. Kiểm tra Stage 4 ghi sai số tái dựng score lớn nhất là 0, khớp với dự đoán của Stage 3. Đó là kiểm tra về số học, không phải xác nhận về ngữ nghĩa.

## 3.8. Framework giải thích Stage 4

Hai điều kiện đều dùng đúng 20 SMS được chọn từ tập kiểm tra 173 mẫu:

- **LLM-only:** SMS và nhãn LinearSVC dự đoán. Mô hình chỉ mô tả các dấu hiệu quan sát được, suy luận ngôn ngữ một cách thận trọng, và cảnh báo rằng suy luận này không chứng minh cơ chế của bộ phân loại.
- **Evidence-guided:** SMS, nhãn dự đoán, decision score, đóng góp thực tế của từng đặc trưng theo chiều dương và âm, và intercept, theo schema đã kiểm tra. Prompt yêu cầu nêu cả bằng chứng ủng hộ lẫn phản đối, và không suy luận nhân quả vượt quá phép cộng tuyến tính.

Mẫu được chọn gồm toàn bộ 5 lỗi của LinearSVC và toàn bộ 12 bất đồng giữa NB và SVM. Sau đó, các mẫu đúng được bổ sung theo quy tắc đã lưu trong audit cho đủ 20. Trong số này có 15 phishing và 5 legitimate. Thiết kế này có chủ đích: nó xem xét các trường hợp khó và trường hợp lỗi, chứ không phải mẫu ngẫu nhiên đại diện cho toàn bộ tập kiểm tra. Cùng một SMS được chạy ở cả hai điều kiện để loại bớt sự khác biệt về nội dung khỏi phép so sánh. Nhãn thật không có trong prompt, và log chính thức ghi nhận 0 trường nhãn thật trong prompt.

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

Mỗi giải thích được chấm từ 1 đến 5 theo sáu tiêu chí:

| Tiêu chí | Câu hỏi đánh giá |
|---|---|
| Factual Correctness / Đúng sự thật | Các khẳng định về SMS và bằng chứng có chính xác không? |
| Faithfulness / Trung thành | Giải thích có phản ánh nhãn và bằng chứng thực tế của bộ phân loại không? |
| Relevance / Liên quan | Nội dung có tập trung vào dấu hiệu cần giải thích không? |
| Consistency / Nhất quán | Các phần của giải thích có mâu thuẫn với nhau không? |
| Completeness / Đầy đủ | Giải thích có đủ thông tin cần thiết cho nhiệm vụ không? |
| Usefulness / Hữu ích | Người đọc có dùng được giải thích để hiểu cảnh báo một cách phù hợp không? |

Worksheet chấm mù đã che tên phương pháp và xáo trộn thứ tự. Tuy vậy, phần feature và score trong Evidence-guided vẫn có thể làm lộ điều kiện. Không có người chấm thứ hai. Kết quả hiện có đến từ ChatGPT/AI rater, không phải từ rubric do chủ dự án chấm. Do đó, các điểm này không được mô tả như đánh giá của con người hay kết luận về khả năng sử dụng với người dùng thật.

## 3.10. Phân tích thống kê

Với mỗi tiêu chí, nghiên cứu tính trung bình và độ lệch chuẩn mẫu cho từng điều kiện, cùng chênh lệch ghép cặp d_i = EG_i − LLM_i. Kiểm định Wilcoxon signed-rank hai phía được dùng để kiểm tra giả thuyết rằng phân bố chênh lệch ghép cặp có trung vị bằng 0, theo protocol đã lưu. Các chênh lệch bằng 0 bị loại khỏi phép xếp hạng, và các hạng bị trùng được lấy trung bình. P-value được hiệu chỉnh Holm trên sáu tiêu chí, với mức ý nghĩa danh nghĩa là 0,05.

Kiểm định phi tham số phù hợp hơn với thang Likert so với giả định phân bố chuẩn. Dẫu vậy, cách diễn giải signed-rank vẫn cần giả định phân bố chênh lệch đối xứng. Thang 1–5 có tính thứ bậc, cỡ mẫu 20 còn nhỏ, và các điểm tối đa (ceiling effect) cùng các trường hợp hòa điểm khá nhiều. Bởi thế, p-value chỉ mang tính thăm dò và cần được đọc cùng với độ chênh lệch, phân bố cặp và giới hạn của người chấm. Không thể suy ra quan hệ nhân quả hay hiệu quả với người dùng từ điểm số AI này.

# Chương 4. Triển khai hệ thống

## 4.1. Môi trường và công nghệ

Notebook và metadata kết quả ghi lại Python 3.11.18, pandas 3.1.2, NumPy 2.4.6, scikit-learn 1.9.1, matplotlib 3.11.2, seaborn 0.13.2 và joblib 1.6.0. Các phiên bản này phản ánh môi trường được ghi trong kết quả baseline. Chúng không khẳng định rằng mọi lần chạy notebook vào thời điểm khác đều dùng đúng các thư viện này. Giai đoạn 4 dùng Gemini SDK 3.9.0 theo log. API key không được ghi trong báo cáo hay trong log đã kiểm tra.

## 4.2. Cấu trúc pipeline baseline

![Hình 4. Pipeline baseline phân loại](results/final_report/figures/baseline_pipeline.png)

Notebook Giai đoạn 2 tạo một pipeline gồm `TfidfVectorizer` và bộ phân loại tương ứng. Hàm `Pipeline.fit(X_train, y_train)` fit vectorizer và classifier theo thứ tự, và chỉ trên tập huấn luyện. Khi dự đoán trên tập kiểm tra, pipeline transform văn bản bằng vocabulary và IDF đã học, rồi gọi bộ phân loại. Mô hình và vectorizer được lưu cùng nhau trong file pickle để tái sử dụng. Các artifact chính gồm `models/tfidf_naive_bayes.pkl`, `models/tfidf_svm.pkl`, các file metrics dạng JSON, classification report, danh sách mẫu bị phân loại sai và các biểu đồ.

## 4.3. Triển khai lựa chọn và tinh chỉnh

Script Giai đoạn 3 dùng manifest và cách chia dữ liệu để giữ các bản ghi huấn luyện và kiểm tra nhất quán. Các cấu hình vectorizer và bộ phân loại được đánh giá trong vòng lặp CV. Kết quả tổng hợp nằm trong `results/stage3/experiment_details.json`, `representation_metrics.csv`, `svm_hyperparameter_cv.csv`, `summary.json` và notebook đã lưu output. Các chỉ số trong báo cáo này được đọc trực tiếp từ các artifact đó, không được dựng lại để khớp với một kết luận có sẵn.

## 4.4. Tạo model evidence và tích hợp Gemini

Stage 4 nạp mô hình `models/tfidf_svm.pkl`, lấy vector TF–IDF cho 20 SMS, nhân từng chiều của vector với hệ số LinearSVC và cộng intercept. Kiểm tra cho thấy sai số tái dựng lớn nhất là 0,0, và các dự đoán khớp với Giai đoạn 3. Hai phương pháp gọi cùng một mô hình, chỉ khác nhau ở payload bằng chứng. Kết quả được lưu trong CSV chính thức, file JSONL log, bảng chấm mù và workbook phân tích. Metadata gồm số request, model ID, số token đã dùng và ước tính chi phí. Pilot riêng gồm 18 request và đã bị loại khỏi phân tích chính, đúng như yêu cầu.

## 4.5. Tái lập và khả năng truy xuất

Người đọc có thể đi từ báo cáo đến notebook, script và output tương ứng qua các đường dẫn tương đối trong phụ lục. `Stage_3_Experimentation_Analysis.ipynb` chứa phân tích Giai đoạn 3, `Stage_4_LLM_Explanation.ipynb` chứa quy trình sinh giải thích, và `Stage_4_Analysis.ipynb` chứa phân tích các điểm AI. Báo cáo này không ghi đè các báo cáo theo từng giai đoạn hay dữ liệu thực nghiệm gốc. Các tệp dataset, prompt, log chính thức, bằng chứng nội bộ và workbook được giữ ở vị trí hiện có. Một số tệp nội bộ có thể chứa nội dung tin nhắn hoặc nhãn, nên không nên công khai tùy tiện.

# Chương 5. Kết quả thực nghiệm

## 5.1. Kết quả xử lý dữ liệu và phân bố lớp

Sau tiền xử lý, 863 mẫu còn lại gồm 610 legitimate (70,68%) và 253 phishing (29,32%). Tập huấn luyện có 488 legitimate và 202 phishing. Tập kiểm tra có 122 legitimate và 51 phishing. Phân bố lớp mất cân bằng ở mức vừa phải, nên accuracy cần được đọc cùng với recall và F1 của lớp phishing. Các bảng phân loại nhị phân dưới đây không chứa dữ liệu spam.

## 5.2. Kết quả baseline trên cùng tập kiểm tra

| Mô hình | Accuracy | Precision phishing | Recall phishing | F1 phishing | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MultinomialNB | 0,9133 | 0,9500 | 0,7451 | 0,8352 | 120 | 2 | 13 | 38 |
| LinearSVC | **0,9711** | 0,9423 | **0,9608** | **0,9515** | 119 | 3 | **2** | 49 |

![Hình 5. Ma trận nhầm lẫn hai baseline](results/final_report/figures/confusion_matrices.png)

![Hình 6. So sánh metrics baseline](results/final_report/figures/baseline_metrics.png)

LinearSVC có accuracy cao hơn 5,78 điểm phần trăm (97,11% so với 91,33%). Recall phishing của nó cao hơn 21,57 điểm phần trăm (96,08% so với 74,51%). Ngược lại, precision phishing của NB cao hơn 0,77 điểm phần trăm (95,00% so với 94,23%). Như vậy, trên tập kiểm tra này, SVM cải thiện recall và F1 với đổi lại là một false positive tăng thêm và precision giảm nhẹ. Đánh đổi này đáng chú ý khi vận hành: số phishing bị bỏ sót giảm từ 13 xuống 2, nhưng số tin hợp lệ bị cảnh báo nhầm tăng từ 2 lên 3. Mức độ và chi phí thực tế của hai loại lỗi này cần được xác định theo từng ứng dụng. Dự án hiện chưa có nghiên cứu người dùng hay vận hành nào để làm rõ điều đó.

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

Các số liệu hiển thị cho thấy unigram + bigram không cải thiện SVM so với unigram, vì cả hai cho cùng kết quả trên tập kiểm tra. Với SVM, biểu diễn `char` có recall thấp hơn word một chút và F1 thấp hơn 0,0010. Biểu diễn `char_wb` cho kết quả khớp với word ở các metrics đã lưu. Với NB, các biểu diễn ký tự đều kém hơn word unigram về recall và F1 trên cách chia này. Kết quả CV và kết quả kiểm tra không nên gộp lại. CV giúp chọn cấu hình trên tập huấn luyện, còn tập kiểm tra chỉ cho một quan sát holdout duy nhất.

## 5.4. Phân tích bất đồng giữa baseline

File `baseline_disagreements.csv` cho thấy hai mô hình bất đồng nhau trên 12 mẫu. LinearSVC đúng và NB sai ở 11 mẫu. NB đúng và SVM sai ở 1 mẫu. Không có trường hợp nào cả hai cùng sai nhưng đưa ra hai dự đoán khác nhau. Phần lớn các trường hợp SVM đúng là tin phishing có tín hiệu URL, thương hiệu hoặc tính khẩn cấp, mà NB lại xếp vào legitimate. Ngược lại, trường hợp NB đúng là một cảnh báo bảo mật hợp lệ nhưng có nhiều từ nhạy cảm và URL báo cáo. Đây chỉ là mô tả các mẫu cụ thể, chưa đủ để kết luận về nguyên nhân chung liên quan đến kiến trúc mô hình.

Cụ thể, SVM phát hiện đúng một tin tuyển dụng giả có URL Wix, một SMS yêu cầu xác minh ví MetaMask qua URL rút gọn, và một số tin giao hàng hay khuyến mãi giả mạo. NB lại nghiêng về legitimate ở các trường hợp này. Ngược lại, với các SMS cảnh báo người dùng về lừa đảo, có nhắc đến SIM block, KYC, OTP và trang báo cáo cybercrime, NB dự đoán đúng là legitimate còn SVM lại dự đoán là phishing. Các dấu hiệu bề mặt như từ nhạy cảm hay URL không mang sẵn ý nghĩa về lập trường. Một mô hình bag-of-words có thể nhầm lời cảnh báo về lừa đảo với chính thông điệp lừa đảo.

## 5.5. Kết quả sinh explanation

Official summary ghi nhận 20 SMS, 40 request và 40 JSON hợp lệ, gồm 20 output cho LLM-only và 20 output cho Evidence-guided. Hai điều kiện dùng chung các SMS. Prompt không chứa ground truth. Pilot gồm 18 request không được đưa vào kết quả chính thức. Log ghi model `gemini-3.8-flash`, temperature 0, seed 42, thinking LOW, giới hạn output 512 token và output theo schema JSON. Chi phí tham chiếu là 0,051633 USD, tính từ 29.699 token input và 7.829 token output. Tuy nhiên, chính log đánh dấu đây là ước tính chứ không phải hóa đơn, và số dư tài khoản không được xác minh.

## 5.6. Kết quả AI-based evaluation

| Tiêu chí | LLM-only mean ± SD | Evidence-guided mean ± SD | Δ EG−LLM | EG cao / hòa / thấp | p exact | p Holm |
|---|---:|---:|---:|---:|---:|---:|
| Đúng sự thật | 4,30 ± 0,57 | 3,95 ± 0,22 | −0,35 | 0 / 13 / 7 | 0,015625 | 0,0625 |
| Trung thành | 3,95 ± 0,22 | 4,00 ± 0,00 | +0,05 | 1 / 19 / 0 | 1,000000 | 1,000000 |
| Liên quan | 4,95 ± 0,22 | 4,95 ± 0,22 | 0,00 | 0 / 20 / 0 | 1,000000 | 1,000000 |
| Nhất quán | 4,90 ± 0,45 | 4,95 ± 0,22 | +0,05 | 1 / 19 / 0 | 1,000000 | 1,000000 |
| Đầy đủ | 3,95 ± 0,22 | 4,90 ± 0,31 | +0,95 | 19 / 1 / 0 | 0,0000038 | 0,0000191 |
| Hữu ích | 3,95 ± 0,22 | 4,95 ± 0,22 | +1,00 | 20 / 0 / 0 | 0,0000019 | 0,0000114 |

Trong dữ liệu chấm của AI, chỉ completeness và usefulness có p Holm dưới 0,05. Factual correctness có p hai phía chưa hiệu chỉnh là 0,0156, nhưng sau Holm còn 0,0625. Điểm trung bình của tiêu chí này thấp hơn ở Evidence-guided. Faithfulness và consistency gần như đạt mức trần ở cả hai phương pháp, còn relevance bằng nhau trong cả 20 cặp. Số cặp hòa điểm lớn khiến nhiều phép kiểm định không mang nhiều thông tin. Bảng này không đủ để kết luận phương pháp nào tốt hơn toàn diện. Càng không thể suy ra rằng người dùng thật sẽ chấm điểm tương tự.

# Chương 6. Thảo luận và phân tích lỗi

## 6.1. Hiệu năng baseline

Trên tập kiểm tra, LinearSVC vừa giảm FN (từ 13 xuống 2), vừa tăng TP (từ 38 lên 49), đổi lại là FP tăng từ 2 lên 3. Một cách diễn giải hợp lý là biên tuyến tính học từ trọng số TF–IDF đã tạo ra ranh giới giúp bắt được nhiều phishing hơn NB trong cách chia này. Cách SVM tối ưu biên trong không gian đặc trưng khác với cách MNB cộng log-likelihood dưới giả định độc lập. Tuy nhiên, chưa có thí nghiệm ablation hay phân tích thống kê trên nhiều cách chia để quy khác biệt này cho một thuộc tính cụ thể. Do đó, những nhận định về mô hình chỉ nên được xem là giải thích khả dĩ cho quan sát, chưa phải quan hệ nhân quả đã được chứng minh.

NB có precision cao hơn một chút, vì khi nó dự đoán phishing thì tỷ lệ đúng trong các dự đoán đó cao hơn. Tuy nhiên, recall của NB thấp rõ rệt. Có thể xem đây là ví dụ cho thấy accuracy hay precision đứng riêng không đủ để đánh giá một bộ lọc phishing. Nếu mục tiêu ưu tiên giảm phishing bị bỏ sót, SVM là lựa chọn hợp lý hơn dựa trên kết quả hiện tại. Nếu chi phí của cảnh báo sai cao, cần một phân tích có tính đến chi phí riêng, thay vì chọn theo một con số duy nhất.

## 6.2. False negative của SVM

Hai FN của LinearSVC trên tập kiểm tra là S14 và S19, cả hai nằm trong tập mẫu của Giai đoạn 4. S14 là tin hướng dẫn đăng ký để theo dõi và quản lý giao dịch, đồng thời có hai liên kết rút gọn để tải ứng dụng iOS và Android. Decision score của nó là −0,1332, khiến mô hình nghiêng về legitimate. Các đặc trưng hướng về phishing không đủ để vượt qua intercept và các đặc trưng kéo ngược. S19 nhắc đến mật khẩu định kỳ dạng số, có domain `wap.mobsi.com` và hướng dẫn dùng điện thoại, với score −0,2639. Trong model evidence, các token như `password`, `not` và `phone` cùng intercept âm đẩy quyết định về legitimate. Trong khi đó, `com` và `your` lại có hướng dương. Hai SMS này cho thấy một mẫu ngôn ngữ dịch vụ có thể khiến bộ phân loại bỏ sót phishing. Pipeline không kiểm chứng tên miền từ bên ngoài, nên không thể khẳng định rằng classifier đã kiểm tra độ an toàn của các liên kết.

## 6.3. False positive của SVM

Ba FP của SVM trên tập kiểm tra là S01, S11 và S20. S01 là một cảnh báo chống lừa đảo có nhắc đến SIM block, KYC và OTP, khuyên người nhận không gọi lại và có liên kết tới cybercrime.gov.in. Score của nó là +0,1814. S11 chứa văn bản bị lỗi mã hóa và URL `smartjaluzi.com`, với score +2,6523. S20 là SMS tiếng Nga bị lỗi mã hóa về giao hàng hoặc trả trước, có URL `hm.ru/SrPgEJ`, với score +0,2336. Các ví dụ này cho thấy mô hình phản ứng với token, liên kết và cấu trúc mà nó đã học. Tuy nhiên, mô hình chưa phân biệt được vai trò cảnh báo, lỗi ngôn ngữ hay ký tự, và ngữ cảnh thương hiệu. Đây là lỗi phân loại trên dataset, nên không thể kết luận rằng mọi URL trong các tin này an toàn hay nguy hiểm ngoài đời thực.

## 6.4. Bất đồng NB/SVM

Trong 12 bất đồng, có 11 trường hợp SVM đúng và NB sai theo hướng NB bỏ sót phishing. Nhiều SMS trong số đó có link rút gọn, yêu cầu xác minh hoặc lời mời việc làm và khuyến mãi. Trường hợp còn lại là S01, nơi NB đúng là legitimate còn SVM sai. Đây là tỷ lệ trên 12 mẫu bất đồng đã quan sát, không phải hiệu năng trên toàn bộ dữ liệu. Các mẫu này cũng được dùng lại trong Giai đoạn 4. Vì thế, nhận định về giải thích trên 20 SMS cũng phụ thuộc vào việc các mẫu này là mẫu khó hoặc mẫu lỗi, không đại diện ngẫu nhiên.

## 6.5. So sánh LLM-only và Evidence-guided

Kết quả chấm của AI cho thấy Evidence-guided có điểm completeness và usefulness cao hơn. Ngược lại, điểm factual correctness của điều kiện này thấp hơn một chút. Evidence-guided thường trình bày score, intercept và đóng góp của đặc trưng ở cả hai hướng, nhờ đó giải thích được vì sao tổng score vượt hoặc không vượt ngưỡng. Điều này phù hợp với cách xây dựng prompt và bằng chứng. Dẫu vậy, một rubric do chính LLM chấm có thể đánh giá cao sự chi tiết và định lượng, mà chưa chứng minh được giá trị với người dùng. Điểm faithfulness và relevance gần chạm mức trần, nên khả năng phân biệt giữa hai điều kiện bị hạn chế.

Không có khác biệt nào có ý nghĩa sau Holm ở faithfulness. Do đó, chưa thể kết luận rằng bằng chứng làm giải thích trung thành hơn. Tương tự, sau hiệu chỉnh, không thể kết luận factual correctness thấp hơn một cách có ý nghĩa thống kê. Việc usefulness tăng trong chấm điểm AI chỉ là tín hiệu thăm dò. Nó không phải bằng chứng rằng người dùng hiểu rõ hơn, ra quyết định tốt hơn hay ít bị lừa hơn. Muốn kết luận như vậy cần đánh giá của con người, với ít nhất hai người chấm, quy trình phân xử và kiểm tra độ tin cậy giữa người chấm.

## 6.6. Các trường hợp định tính

| Mẫu | Loại | Nội dung chính và lỗi quan sát | Ý nghĩa phân tích |
|---|---|---|---|
| S01 | FP | Cảnh báo chống lừa đảo hợp lệ có SIM/KYC/OTP và URL báo cáo; SVM score +0,1814. LLM-only suy luận ngôn ngữ có thể khiến classifier dự đoán như vậy, dù không có evidence của mô hình trong prompt. | Lập trường phủ định hay cảnh báo không được bag-of-words mã hóa đầy đủ; cần tránh việc giải thích biến dấu hiệu quan sát thành nguyên nhân của classifier. |
| S05 | TP | Tin tuyển dụng giả với mức lương 750 USD/tuần và link Wix; score +0,5328. LLM-only nói dấu hiệu có thể khớp với đặc trưng LinearSVC đã học, vượt quá bằng chứng mà điều kiện LLM-only có. | Prompt guardrail không đảm bảo loại bỏ được overclaim nội tại. Cần đánh giá từng claim cụ thể. |
| S11 | FP | Văn bản lỗi mã hóa và URL `smartjaluzi.com`; score +2,6523. LLM-only gọi ký tự xuống dòng là ký tự điều khiển không chuẩn. | Dấu hiệu định dạng không tương đương với bằng chứng phishing. Chất lượng mã hóa làm tăng độ bất định. |
| S14 | FN | Tin hướng dẫn quản lý giao dịch, hai link rút gọn để tải ứng dụng; score −0,1332. | Các từ và cụm mang sắc thái dịch vụ, cùng intercept âm, có thể thắng tín hiệu URL trong mô hình tuyến tính. |
| S19 | FN | SMS về mật khẩu định kỳ, domain wap, hướng dẫn dùng điện thoại; score −0,2639. | Mô hình tuyến tính có thể đọc các từ như “password” và “phone” theo trọng số học từ corpus, và vẫn dự đoán legitimate. |
| S20 | FP | SMS tiếng Nga bị lỗi mã hóa, thông báo giao hàng hoặc trả trước, link `hm.ru`; score +0,2336. LLM-only gọi URL là rút gọn nhưng không có kiểm tra chuyển hướng. | Cần phân biệt việc mô tả chuỗi liên kết với kết luận về chuyển hướng hay mức độ an toàn của URL. |

Nội dung và điểm số trong bảng này lấy từ báo cáo Giai đoạn 4, log và model evidence nội bộ, cùng kết quả đã sinh. Bảng minh họa cho các trường hợp cụ thể, không phải phân tích nhân quả tổng quát. Dự án đã đối chiếu 20 output Evidence-guided với model evidence đã lưu. Decision score và các đặc trưng được nêu đều khớp với dữ liệu, và các phép cộng contribution với intercept khớp trong những trường hợp đã kiểm tra. Tuy vậy, việc này chưa xác minh đầy đủ tính đúng của mọi diễn giải ngôn ngữ hay mọi nhận xét của AI scorer.

## 6.7. Trả lời câu hỏi nghiên cứu

**RQ1:** LinearSVC tốt hơn về accuracy, recall và F1 của lớp phishing, và có ít FN hơn trên tập kiểm tra. NB có precision phishing nhỉnh hơn một chút và ít FP hơn một mẫu. Kết luận này chỉ áp dụng cho một cách chia gồm 173 mẫu kiểm tra.

**RQ2:** Trong các biểu diễn đã chạy, SVM đạt kết quả kiểm tra gần như tương đương ở word unigram, word unigram–bigram và char_wb 3–5. Biểu diễn character 3–5 thấp hơn một chút. Với NB, word unigram là cấu hình tốt nhất trong bốn cấu hình đã báo cáo. CV hỗ trợ việc chọn cấu hình, nhưng một tập kiểm tra không đo được độ biến thiên giữa các cách chia.

**RQ3:** Trong chấm điểm AI theo cặp, Evidence-guided có điểm completeness và usefulness trung bình cao hơn, và khác biệt này vẫn có ý nghĩa sau Holm. Faithfulness gần như hòa, relevance bằng nhau, còn factual correctness thấp hơn về trung bình nhưng không còn ý nghĩa sau Holm. Đây không phải đánh giá của con người, và việc làm mù cũng không tuyệt đối.

**RQ4:** Các lỗi của mô hình cho thấy SMS hợp lệ có thể chứa từ hoặc URL nhạy cảm, còn SMS phishing có thể mang phong cách của thông báo dịch vụ. Evidence-guided giúp làm rõ điểm số nhưng không sửa được các phân loại sai. LLM-only vẫn có nguy cơ suy diễn về cách mô hình hoạt động hoặc tình trạng của liên kết.

# Chương 7. Hạn chế và hướng phát triển

## 7.1. Dataset và khái quát hóa

Bộ dữ liệu nhị phân sau khi lọc có 863 mẫu, lấy từ một corpus có sẵn. Dự án không kiểm chứng tính đại diện theo thời gian, quốc gia, nhà mạng, ngôn ngữ hay nhóm người dùng. Kết quả chính chỉ dựa trên một cách chia train/test cố định. Các bản trùng lặp đã được xử lý trước khi chia, nhưng một corpus nhỏ vẫn có thể chứa những mẫu gần giống nhau hoặc thuộc cùng một chiến dịch lừa đảo. Do vậy, kết quả không chứng minh rằng mô hình tổng quát được cho SMS mới hay SMS nằm ngoài corpus.

Số liệu audit hiện tại khác với con số 20 dòng malformed và 27 bản trùng đã nêu trong các trao đổi trước. Báo cáo này công bố số liệu của tệp đang có. Một bản dữ liệu cũ có thể giải thích sự chênh lệch, nhưng bản đó chưa được xác định trong các artifact hiện có. Trong những lần tiếp theo, cần lưu hash và ghi rõ phiên bản cho từng bản dataset.

## 7.2. Giới hạn của biểu diễn và baseline

TF–IDF không đọc sâu được ngữ nghĩa, phủ định, ngữ cảnh hội thoại, thương hiệu hay đích đến của URL. MNB giả định các đặc trưng độc lập với nhau. LinearSVC có biên tuyến tính, và score của nó không phải là xác suất. Dự án chưa hiệu chuẩn xác suất, chưa chọn ngưỡng theo chi phí, và chưa thử transformer hay bộ phân loại ba lớp. Vì bài toán nhị phân đã loại spam, nên không thể đánh giá khả năng phân biệt spam quảng cáo với phishing.

## 7.3. Giới hạn đánh giá

Tập kiểm tra gồm 173 mẫu và chỉ có một cách chia. Điều này tạo ra khoảng tin cậy khá rộng cho nhiều chỉ số, nhưng báo cáo hiện chỉ đưa ra điểm ước lượng. Dự án không có bootstrap CI, chưa lặp nhiều cách chia, chưa thử holdout theo thời gian, và chưa có tập kiểm tra bên ngoài. Nhiều cấu hình trong Giai đoạn 3 đều được đánh giá trên cùng một tập kiểm tra. Nếu cấu hình được chọn dựa trên kết quả holdout thì có thể phát sinh sai lệch lựa chọn. Quy trình chính thức nên ưu tiên CV trên tập huấn luyện và khóa tập kiểm tra trước khi phân tích.

## 7.4. Giới hạn của giải thích và LLM

Giai đoạn 4 chỉ dùng một mô hình dịch vụ, với một cấu hình duy nhất và 20 SMS. LLM có thể biến dấu hiệu quan sát được thành nguyên nhân của dự đoán, hoặc kết luận một URL là rút gọn, an toàn hay nguy hiểm khi thiếu kiểm tra. Evidence-guided phụ thuộc vào các đặc trưng và nhãn của SVM. Nó giải thích được phép tính của mô hình, nhưng không chứng minh nhãn là đúng. Một số khẳng định có thể cần rà soát thủ công từng câu. Số request và chi phí đã được ghi log, nhưng chi phí chỉ là ước tính theo giá tham chiếu và chưa được đối chiếu với hóa đơn. Dự án cũng chưa đo độ trễ hay khả năng chịu lỗi khi API hoặc công cụ gặp sự cố.

Mẫu 20 được chọn có chủ đích từ các trường hợp lỗi và bất đồng, và phân bố nhãn lệch 15:5. Bởi thế, kết quả không đại diện cho toàn bộ tập kiểm tra. Chỉ có một AI rater chấm điểm, không có đánh giá của con người, không có độ đồng thuận hay độ tin cậy giữa người chấm. Dù phương pháp đã được che và thứ tự đã được xáo trộn, các đặc trưng và score trong nội dung giải thích vẫn có thể làm lộ điều kiện. Thang Likert là thang thứ bậc, cỡ mẫu nhỏ, và các hiệu ứng trần cùng các trường hợp hòa điểm làm giới hạn khả năng kiểm định. Không có cơ sở để khẳng định giá trị hữu ích đối với người dùng thật, hay khẳng định rằng Evidence-guided giảm hallucination nói chung.

## 7.5. Hướng phát triển

1. Lập phiên bản cho dataset và tự động hóa audit. Đối chiếu với tệp gốc qua hash, và giải thích sự khác biệt về số dòng lỗi và bản trùng trước khi chạy tiếp.
2. Khóa tập kiểm tra trước khi tinh chỉnh. Báo cáo kết quả bằng repeated stratified CV, bootstrap confidence interval, và kiểm tra theo thời gian hoặc giữa các bộ dữ liệu. Bổ sung phân nhóm theo việc có hay không có URL, và theo ngôn ngữ.
3. Mở rộng sang ba lớp legitimate, spam và phishing nếu mục tiêu nghiên cứu cần phân biệt spam. Khi đó nhãn cần được phân xử, và báo cáo theo macro cũng như theo từng lớp.
4. So sánh các ngưỡng quyết định theo chi phí và hiệu chuẩn xác suất. Công bố đánh đổi giữa FN và FP, thay vì chỉ dùng một ngưỡng mặc định.
5. Với phần giải thích, dùng ít nhất hai người chấm độc lập, che kín khóa đáp án, có rubric với ví dụ neo, quy trình phân xử và đo độ đồng thuận giữa người chấm. Đồng thời lấy mẫu ngẫu nhiên từ tập kiểm tra song song với mẫu lỗi có chủ đích.
6. Đánh giá grounding ở cấp độ từng claim, trong đó mỗi câu được gắn với token, bằng chứng hoặc score tương ứng. Kiểm tra tự động phép cộng score, và kiểm tra thủ công cách diễn giải. Đo độ nhất quán qua nhiều lần sinh và độ nhạy với prompt.
7. Nếu xây dựng một agent theo hướng SmishX, cần có mô hình mối đe dọa riêng cho việc mở URL, SSRF, nội dung web không đáng tin, quyền riêng tư của SMS, logging, độ trễ, chi phí và hành vi dự phòng khi lỗi. Đây chỉ là hướng đề xuất, chưa được triển khai trong dự án.

# Chương 8. Kết luận

Dự án đã kết nối bốn giai đoạn thành một nghiên cứu thực nghiệm về phân loại smishing và giải thích dự đoán. Kết quả audit cho thấy tập nhị phân cuối có 863 mẫu, gồm 610 legitimate và 253 phishing. Tập này được lấy từ corpus ba nhãn gồm 1.200 dòng, sau khi loại 25 bản trùng cùng nhãn và 312 mẫu spam. Trong tệp được kiểm tra không có dòng malformed hay nhóm xung đột nhãn. Hai baseline dùng cùng một cách chia phân tầng với seed 42, và cùng biểu diễn TF–IDF word unigram–bigram. LinearSVC đạt accuracy 0,9711, recall phishing 0,9608, F1 0,9515 và có hai false negative. MultinomialNB đạt accuracy 0,9133, recall 0,7451, F1 0,8352 và có 13 false negative. Precision của NB cao hơn một chút, và số FP của nó thấp hơn một mẫu. Với mục tiêu phát hiện phishing trên bộ đánh giá này, LinearSVC là nguồn hợp lý cho phần giải thích.

Giai đoạn 3 cho thấy một số biến thể từ và ký tự, cùng việc tinh chỉnh, cho metrics gần nhau trên tập kiểm tra. Theo báo cáo đã lưu, `char_wb` kết hợp với SVM đứng đầu trong CV. Tuy vậy, không có đủ bằng chứng để nói rằng cấu hình này giúp mô hình khái quát hóa tốt hơn. Giai đoạn 4 sinh thành công 40 giải thích theo thiết kế ghép cặp, trên cùng 20 tin, không gửi nhãn thật vào prompt, loại bỏ pilot và có lưu thông tin sử dụng. Điểm chấm của AI cho thấy Evidence-guided có completeness và usefulness cao hơn sau hiệu chỉnh Holm. Tuy nhiên, điều kiện này không có lợi thế về factual correctness, và faithfulness gần như hòa. Vì chưa có người chấm, kết quả này không chứng minh được giá trị với người dùng.

Giá trị thực tế của dự án nằm ở pipeline baseline có thể tái lập, quy trình audit có thể kiểm tra lại, phân tích cụ thể các false negative và false positive, và phép so sánh giải thích có căn cứ theo decision score. Dự án chưa đạt đến việc tái triển khai SmishX, đánh giá với người dùng, kiểm chứng URL và ngữ cảnh, benchmark trên nhiều bộ dữ liệu, hay xác nhận độ an toàn khi vận hành. Do đó, kết luận phù hợp là: trên tập kiểm tra hiện tại, LinearSVC vượt MNB về recall và F1 của lớp phishing. Evidence-guided cho thấy tín hiệu tăng về completeness và usefulness trong đánh giá của AI. Cả hai phát hiện đều cần được xác nhận thêm trên dữ liệu khác và bởi người chấm độc lập trước khi có thể suy rộng.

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

**Quy ước trích dẫn:** Các con số kết quả của dự án được dẫn về artifact gốc trong bảng evidence map ở Phụ lục A. Các con số từ nghiên cứu khác chỉ được nêu kèm nguồn và phạm vi của bài báo tương ứng. Literature Survey là tài liệu làm việc mang tính học thuật, không phải systematic review theo PRISMA.

# Phụ lục

## Phụ lục A. Evidence map và kiểm kê nguồn

| Phần báo cáo | Nguồn kiểm chứng chính | Vai trò/giới hạn |
|---|---|---|
| Literature Survey | Tài liệu khảo sát nội bộ của dự án (Literature Survey); paper USENIX [1] | Khung khái niệm, related work, số liệu paper gốc. Không đồng nhất kết quả paper với project. |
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

Các mã S01, S05, S11, S14, S19 và S20 là mã mẫu dùng trong phân tích Giai đoạn 4, không phải thứ tự chấm mù. Phân tích định tính được trình bày ở Chương 6, để tránh chép lại toàn bộ 40 output. Văn bản chính thức, prompt và kết quả được giữ nguyên trong các tệp CSV và Excel nguồn. Báo cáo này không đưa nội dung đầy đủ của SMS, nhằm hạn chế lộ thông tin nhạy cảm và giữ trọng tâm.

## Phụ lục D. Hướng dẫn tái lập

1. Mở dự án `smishing-baseline`, rồi kiểm tra phiên bản Python và thư viện theo `requirements.txt`, `requirements-stage3.txt` và metadata trong file metrics.
2. Mở các notebook `notebooks/tfidf_naive_bayes.ipynb` và `notebooks/tfidf_svm.ipynb` để xem baseline và output đã lưu. Nếu muốn tái tạo kết quả, chạy các cell theo đúng thứ tự.
3. Dùng `notebooks/Stage_3_Experimentation_Analysis.ipynb` để đọc hoặc tái tạo các biến thể biểu diễn và phần tinh chỉnh. Giữ nguyên split manifest, và chỉ tinh chỉnh trên tập huấn luyện.
4. Sinh giải thích ở Giai đoạn 4 cần quyền truy cập Gemini API và cấu hình bí mật cục bộ. Không đưa khóa vào notebook hay báo cáo. Không nên chạy lại 40 request chỉ để xem báo cáo, vì các request này có chi phí. Output chính thức đã được lưu sẵn.
5. Mở `notebooks/Stage_4_Analysis.ipynb` để kiểm tra phân tích điểm AI. Phiếu chấm của con người vẫn để trống theo đúng quy trình. Báo cáo này không tạo ra điểm chấm người giả.
6. Các hình trong `results/final_report/figures/` được tạo từ metrics đã kiểm toán và có thể tái tạo bằng script vẽ hình tương ứng. Không chỉnh sửa ảnh kết quả gốc trong thư mục của từng giai đoạn.

## Phụ lục E. Ghi chú về độ tin cậy của kết luận

- **Quan sát trực tiếp:** số lượng dữ liệu, cách chia, metrics, score và evidence của mô hình, số request và điểm AI trong các artifact đã lưu.
- **Diễn giải có căn cứ:** LinearSVC phát hiện được nhiều phishing hơn trên tập kiểm tra. S01, S11 và S20 là FP, còn S14 và S19 là FN. Evidence-guided có điểm AI về completeness và usefulness cao hơn.
- **Chưa chứng minh:** khả năng tổng quát sang dữ liệu mới; nguyên nhân nhân quả chung của các sai số; việc người dùng thật có hiểu rõ hơn hoặc được bảo vệ tốt hơn hay không; việc Evidence-guided làm giảm hallucination; độ độc hại hay an toàn ngoài đời của các URL trong ví dụ; và hiệu quả kinh tế hay vận hành.

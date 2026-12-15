# Báo cáo baseline TF-IDF + LinearSVC

## 1. Mục tiêu
Đánh giá baseline SVM tuyến tính cho phân loại SMS hợp lệ và lừa đảo, so sánh công bằng với TF-IDF + Multinomial Naive Bayes.

## 2–3. Dataset và tiền xử lý
Sử dụng đúng tập nhị phân đã làm sạch của baseline trước: 863 SMS (610 hợp lệ, 253 lừa đảo qua SMS); spam đã bị loại. Tiền xử lý gốc có 1.200 dòng hợp lệ, loại 25 bản ghi trùng cùng nhãn; không có dòng lỗi định dạng hoặc nhóm trùng khác nhãn. Nhãn là Hợp lệ=0, Lừa đảo=1.

## 4–6. Phương pháp và cấu hình
`TfidfVectorizer(analyzer="word", ngram_range=(1,2), min_df=1, max_df=1.0, sublinear_tf=True)` nằm trong `Pipeline`, chỉ fit trên tập huấn luyện. LinearSVC với linear kernel tìm siêu phẳng phân tách có biên lớn. Linear kernel phù hợp biểu diễn TF-IDF thưa, nhiều chiều vì không cần tạo đặc trưng kernel phi tuyến tốn kém. `C=1.0` cân bằng biên rộng với mức phạt lỗi huấn luyện. Cấu hình: `C=1.0`, `random_state=42`, `class_weight=None`, `max_iter=10000`.

Chia phân tầng 80/20, seed 42, cùng thứ tự 863 bản ghi như baseline NB. Do NB trước đây không lưu manifest split, đã tái tạo split theo đúng quy tắc rồi dự đoán lại bằng pipeline NB đã lưu. Ma trận nhầm lẫn và bốn metrics khớp chính xác kết quả NB đã công bố; vì vậy xác nhận cùng tập kiểm tra. Danh sách bản ghi mỗi tập nằm trong `results/svm/split_manifest.csv`.

## 7. Kết quả thực nghiệm
Tập kiểm tra: 173 SMS (122 hợp lệ, 51 lừa đảo). Positive class là lừa đảo.

| Mô hình | Accuracy | Precision (lừa đảo) | Recall (lừa đảo) | F1 (lừa đảo) |
|---|---:|---:|---:|---:|
| TF-IDF + Naive Bayes | 0.9133 | 0.9500 | 0.7451 | 0.8352 |
| TF-IDF + SVM | 0.9711 | 0.9423 | 0.9608 | 0.9515 |

Ma trận nhầm lẫn SVM (hàng nhãn thực, cột nhãn dự đoán; [Hợp lệ, Lừa đảo]):
`[[119, 3], [2, 49]]`. Classification report đầy đủ tại `results/svm/classification_report.txt`.

So sánh các chỉ số: accuracy cao hơn: **TF-IDF + SVM**; precision cao hơn: **TF-IDF + Naive Bayes**; recall cao hơn: **TF-IDF + SVM**; F1 cao hơn: **TF-IDF + SVM**. Theo F1 lớp lừa đảo, mô hình có điểm cao hơn là baseline tốt hơn trên split này; đây chỉ là kết quả của một lần chia dữ liệu, không chứng minh ưu thế khái quát.

## 8. Phân tích lỗi
SVM có 5 lỗi: 3 dương tính giả (SMS hợp lệ bị gắn cờ) và 2 âm tính giả (SMS lừa đảo bị bỏ sót). CSV đầy đủ tại `results/svm/misclassified_samples.csv`. Một số mẫu quan sát được:
- Âm tính giả: Monthly password for wap. mobsi.com is 391784. Use your wap phone not PC.
- Dương tính giả: הכתובת של החבילה שלך שגויה, אנא אשר את הכתובת: https://smartjaluzi.com
- Dương tính giả: Тук-тук,  это  доставка!  Вот  ваш  чек  на  предоплату:  https://hm.ru/SrPgEJ
- Âm tính giả: In  order  to  Track  and  Manage  your  Trade  please  register  at  your  earliest.  Click  here  to  get  app  for  iOS:  http://surl.li/azzkh  Click  here  to  get  app  for  Android:  http://surl.li/azzkc
- Dương tính giả: Alert: Beware of fraudsters sending SMS citing your SIM block/suspension/KYC/Document verification pending. DO NOT CALL BACK as they may ask you to download Apps to access your mobile phone and may get confidential information including OTP.Do not respond to SMS from unknown numbers, asking for such information other than from our official SMS ID- ViCARE.Avoid falling victim to such frauds, block these numbers and report to https://cybercrime.gov.in

Đây là ví dụ thực tế từ tập kiểm tra, không đủ để kết luận nguyên nhân mô hình sai.

## 9–10. Nhận xét và hạn chế
TF-IDF biểu diễn từ/cụm từ, không hiểu ngữ cảnh sâu, ý định, danh tính người gửi hay đích liên kết; mẫu lừa đảo mới, biến thể chính tả và thay đổi ngôn ngữ có thể khó nhận diện. So sánh trên một split và một cấu hình mặc định; chưa tinh chỉnh tham số hay đánh giá theo thời gian. C khác 1 có thể thay đổi đánh đổi giữa biên phân tách và lỗi huấn luyện, nhưng chưa được thử trong thí nghiệm này. Lần chạy không phát sinh cảnh báo không hội tụ; giữ nguyên `max_iter=10000` theo cấu hình yêu cầu.

## Tệp đầu ra
- Notebook đã chạy: `notebooks/tfidf_svm.ipynb`.
- Metrics, report, biểu đồ, bảng so sánh, phân tích lỗi và manifest: `results/svm/`.
- Pipeline đã huấn luyện: `models/tfidf_svm.pkl`.
- Mã chạy: `src/train_svm.py`.

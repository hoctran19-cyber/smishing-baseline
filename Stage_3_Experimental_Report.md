# Giai đoạn 3 — Thực nghiệm và phân tích

## 1. Mục tiêu
Đánh giá lại hai baseline gốc, đo ảnh hưởng của biểu diễn TF-IDF ở cấp từ/ký tự, khảo sát tham số SVM bằng cross-validation trên train và phân tích các bất đồng/lỗi. Lớp dương là phishing (1).

## 2. Kiểm tra dữ liệu và baseline
CSV có 1200 dòng bản ghi, 1200 dòng cấu trúc hợp lệ và 0 dòng lỗi cấu trúc; thiếu SMS/nhãn: 0/0. Sau chuẩn hóa nhãn và bỏ trùng nội dung cùng nhãn: bỏ 25 bản ghi trùng, còn 1175; nhóm trùng khác nhãn: 0. Sau bỏ spam: 863 SMS nhị phân, gồm 610 hợp lệ và 253 phishing. SHA-256 dataset: `8d65e373b17477c34e8f1c619e6f59d249e8fca21276cabdd03a55d11a469285`. Dữ liệu tái tạo khớp từng nội dung, nhãn và bản ghi nguồn với tệp đã làm sạch của NB.

Các thông tin “1.191 dòng hợp lệ, 20 dòng lỗi, 27 trùng” không khớp CSV hiện tại và metrics đã lưu; thực nghiệm dùng kết quả kiểm tra thực tế ở trên.

NB là `MultinomialNB(alpha=1.0, fit_prior=True)`. TF-IDF baseline: word analyzer, (1,2), min_df=1, max_df=1.0, sublinear_tf=True. SVM baseline là `LinearSVC(C=1.0, random_state=42, class_weight=None, max_iter=10000)` với cùng TF-IDF. Split phân tầng 80/20, seed 42: 690 train/173 test. Tập test tái tạo khớp danh sách bản ghi của manifest SVM. Kết quả baseline được chạy lại và khớp confusion matrix cùng metrics đã lưu.

## 3. Thiết lập thực nghiệm và kiểm soát leakage
Mọi thí nghiệm dùng cùng train/test cố định. Mọi `TfidfVectorizer` đặt trong `Pipeline`; cross-validation chỉ chạy trên train với `StratifiedKFold(5, shuffle=True, random_state=42)`. Test chỉ dùng để báo cáo cuối, không tham gia lựa chọn tham số. Với các cấu hình cố định, tiêu chí xếp hạng CV đã định trước là F1 phishing; hòa thì Recall rồi Precision. Tuning SVC dùng F1 phishing làm `refit`.

## 4. Các thí nghiệm
- Baselines word-level (1,2): MultinomialNB và LinearSVC, cấu hình gốc.
- Word-level unigram (1,1): cả hai classifier.
- Word-level unigram+bigram (1,2): cả hai classifier, đồng thời tái lập baseline.
- Character-level `char` (3,5) và `char_wb` (3,5): cả hai classifier.
- Tuning SVC trên TF-IDF word (1,2), 5-fold CV: C ∈ {0.1, 1, 10}, kernel ∈ {linear, rbf}, class_weight ∈ {None, balanced}; 12 cấu hình. Tìm kiếm này bổ sung cho baseline LinearSVC.

## 5. Kết quả trên tập test
| Thí nghiệm | Cấu hình classifier | Accuracy | Precision phishing | Recall phishing | F1 phishing |
|---|---|---:|---:|---:|---:|
| word_unigram + Naive Bayes | alpha=1.0, fit_prior=True | 0.9191 | 0.9512 | 0.7647 | 0.8478 |
| word_unigram + LinearSVC | C=1.0, class_weight=None, max_iter=10000, random_state=42 | 0.9711 | 0.9423 | 0.9608 | 0.9515 |
| word_unigram_bigram + Naive Bayes | alpha=1.0, fit_prior=True | 0.9133 | 0.9500 | 0.7451 | 0.8352 |
| word_unigram_bigram + LinearSVC | C=1.0, class_weight=None, max_iter=10000, random_state=42 | 0.9711 | 0.9423 | 0.9608 | 0.9515 |
| char_3_5 + Naive Bayes | alpha=1.0, fit_prior=True | 0.8902 | 0.9444 | 0.6667 | 0.7816 |
| char_3_5 + LinearSVC | C=1.0, class_weight=None, max_iter=10000, random_state=42 | 0.9711 | 0.9600 | 0.9412 | 0.9505 |
| char_wb_3_5 + Naive Bayes | alpha=1.0, fit_prior=True | 0.9075 | 0.9487 | 0.7255 | 0.8222 |
| char_wb_3_5 + LinearSVC | C=1.0, class_weight=None, max_iter=10000, random_state=42 | 0.9711 | 0.9423 | 0.9608 | 0.9515 |
| Tuned SVC — chọn bằng CV train | {'C': 10.0, 'class_weight': None, 'kernel': 'linear'} | 0.9711 | 0.9423 | 0.9608 | 0.9515 |

Baseline NB: CM `[[120, 2], [13, 38]]`, FN=13. Baseline LinearSVC: CM `[[119, 3], [2, 49]]`, FN=2. SVC tốt nhất theo CV chọn `{'C': 10.0, 'class_weight': None, 'kernel': 'linear'}`, CV F1=0.9495; test metrics của mô hình này ở bảng trên. Cấu hình cuối chọn hoàn toàn bằng CV train là **char_wb_3_5 + LinearSVC**; trên test Accuracy=0.9711, Precision=0.9423, Recall=0.9608, F1=0.9515, FN=2.

## 6. Phân tích so sánh và bất đồng
Hai baseline gốc bất đồng trên 12 trong 173 SMS. Trong các bất đồng, NB đúng/SVM sai: 1; SVM đúng/NB sai: 11; cả hai sai nhưng dự đoán khác nhau: 0.

Ví dụ trích từ test:
- Thực tế Lừa đảo qua SMS; NB: Hợp lệ; SVM: Lừa đảo qua SMS; Chỉ SVM đúng: SMS SERVICES. for your inclusive text credits, pls goto www.comuk.net login= 3qxj9 unsubscribe with STOP, no extra charge. help 08702840625.COMUK. 220-CM2 9AE
- Thực tế Lừa đảo qua SMS; NB: Hợp lệ; SVM: Lừa đảo qua SMS; Chỉ SVM đúng: Hello, I'm Michael Hendrix from OPN Architects Inc, We found your contact on Indeed employment resume. We need a virtual Data clerk employees/ Personal Assistant Services with pay 
- Thực tế Lừa đảo qua SMS; NB: Hợp lệ; SVM: Lừa đảo qua SMS; Chỉ SVM đúng: Do you want a NEW video phone750 anytime any network mins 150 text for only five pounds per week call 08000776320 now or reply for delivery tomorrow
- Thực tế Lừa đảo qua SMS; NB: Hợp lệ; SVM: Lừa đảo qua SMS; Chỉ SVM đúng: DHL Express has added you to the team at https://pxlme.me/DHL.DELIVERY. Follow this link to accept or decline the invitation: https://app.joinhomebase.co
- Thực tế Lừa đảo qua SMS; NB: Hợp lệ; SVM: Lừa đảo qua SMS; Chỉ SVM đúng: Knock Knock Txt whose there to 80082 to enter r weekly draw 4 a £250 gift voucher 4 a store of yr choice. T&Cs www.tkls.com age16 to stoptxtstop£1.50/week
- Thực tế Lừa đảo qua SMS; NB: Hợp lệ; SVM: Lừa đảo qua SMS; Chỉ SVM đúng: Good Day! Your Union Bank account has been flagged for fraudulent transaction. Your account will be disabled in 24 hours. Verify your account here: https://tinyurl.com/UBPVerify Go
- Thực tế Lừa đảo qua SMS; NB: Hợp lệ; SVM: Lừa đảo qua SMS; Chỉ SVM đúng: U.P.S:  You've  missed  our  delivery,  for  the  redelivery  of  your  parcel,  please  visit  :  https://tt.vg  to  pay  the  delivery  costs  (1.99  CAD).
- Thực tế Lừa đảo qua SMS; NB: Hợp lệ; SVM: Lừa đảo qua SMS; Chỉ SVM đúng: Go get your bonus now! Visit: https://shor.td/tocLn
- Thực tế Lừa đảo qua SMS; NB: Hợp lệ; SVM: Lừa đảo qua SMS; Chỉ SVM đúng: U.P.S: You've missed our delivery, for the redelivery of your parcel, please visit : https://tt.vg/payups to pay the delivery costs (1.99 CAD).
- Thực tế Lừa đảo qua SMS; NB: Hợp lệ; SVM: Lừa đảo qua SMS; Chỉ SVM đúng: 
 METAMASK inform you that your wallet will be suspended please proceed to the verification:https://bitly.lc/ov65d
 
- Thực tế Hợp lệ; NB: Hợp lệ; SVM: Lừa đảo qua SMS; Chỉ NB đúng: 
Alert: Beware of fraudsters sending SMS citing your SIM block/suspension/KYC/Document verification pending. DO NOT CALL BACK as they may ask you to download Apps to access your m
- Thực tế Lừa đảo qua SMS; NB: Hợp lệ; SVM: Lừa đảo qua SMS; Chỉ SVM đúng: Hi dear, Your CV has passed, please receive a salary of 2000Taka per day. Contact information: https://wa.me/8801909866268 Pruitt Group Business Account wa.me

Recall và FN cần ưu tiên vì phishing là lớp dương. Baseline NB: Recall 0.7451, FN 13; LinearSVC: Recall 0.9608, FN 2. Chênh lệch trên test là Recall +0.2157 và FN -11 khi so SVM với NB. Kết luận này chỉ áp dụng cho split hiện tại.

## 7. Lỗi và các đặc điểm quan sát
Cấu hình chọn bằng CV có 5 lỗi: 3 FP và 2 FN. Các SMS thực tế được lưu ở `results/stage3/selected_model_errors.csv`; đặc điểm đếm được (URL, chữ số, ký tự ngoài ASCII, độ dài >120) nằm ở `observed_error_cues.csv`. Đây chỉ là sự hiện diện của thuộc tính trong tập lỗi và toàn tập test, không chứng minh thuộc tính gây ra lỗi.

Ví dụ lỗi của cấu hình được chọn:
- Âm tính giả: SMS SERVICES. for your inclusive text credits, pls goto www.comuk.net login= 3qxj9 unsubscribe with STOP, no extra charge. help 08702840625.COMUK. 220-CM2 9AE (bản ghi nguồn 774)
- Âm tính giả: Monthly password for wap. mobsi.com is 391784. Use your wap phone not PC. (bản ghi nguồn 1093)
- Dương tính giả: 
 ×××ª×××ª ×©× ×××××× ×©×× ×©××××, ×× × ××©×¨ ××ª ×××ª×××ª: https://smartjaluzi.com
  (bản ghi nguồn 880)
- Dương tính giả: Ð¢ÑÐº-ÑÑÐº,  ÑÑÐ¾  Ð´Ð¾ÑÑÐ°Ð²ÐºÐ°!  ÐÐ¾Ñ  Ð²Ð°Ñ  ÑÐµÐº  Ð½Ð°  Ð¿ÑÐµÐ´Ð¾Ð¿Ð»Ð°ÑÑ:  https://hm.ru/SrPgEJ (bản ghi nguồn 1130)
- Dương tính giả: 
Alert: Beware of fraudsters sending SMS citing your SIM block/suspension/KYC/Document verification pending. DO NOT CALL BACK as they may ask you to download Apps to access your mobile phone and may get confidential inf (bản ghi nguồn 23)

## 8. Insight có bằng chứng
1. **Recall khác nhau giữa hai baseline trên cùng test**: NB bắt đúng 38/51 phishing (FN=13); LinearSVC bắt đúng 49/51 (FN=2). Điều này cho thấy lựa chọn mô hình làm thay đổi số tin lừa đảo bị bỏ sót trong split này; cần đánh giá chi phí FP/FN trước triển khai.
2. **Ảnh hưởng biểu diễn**: bảng và biểu đồ so sánh chứa kết quả word unigram, word unigram+bigram, char và char_wb cho cả hai classifier. Chỉ coi bigram/ký tự là cải thiện nếu F1/Recall test và train-CV cùng hỗ trợ; test không dùng để chọn cấu hình. Bằng chứng số nằm trong CSV/JSON đi kèm notebook.
3. **Lựa chọn theo CV**: 5 cấu hình có F1 CV cao nhất:
1. char_wb_3_5 + LinearSVC: F1-CV=0.9521, Recall-CV=0.9406
2. Tuned SVC — chọn bằng CV train: F1-CV=0.9495, Recall-CV=0.9359
3. char_3_5 + LinearSVC: F1-CV=0.9465, Recall-CV=0.9260
4. word_unigram_bigram + LinearSVC: F1-CV=0.9403, Recall-CV=0.9112
5. word_unigram + LinearSVC: F1-CV=0.9383, Recall-CV=0.9111

## 9. Hạn chế
Test chỉ có 173 SMS (51 phishing); các ước lượng Recall/F1 có độ bất định đáng kể. Một split đơn lẻ không thể đại diện cho thay đổi thời gian, chiến dịch hoặc nguồn dữ liệu. Tuning dùng 5-fold CV trên train nhưng nhiều cấu hình vẫn có thể overfit vào CV. Char n-gram và SVC RBF tăng chi phí/tính phức tạp; kết quả không khẳng định mô hình production. Đặc trưng cue chỉ là thống kê mô tả, không phải phân tích nhân quả.

## 10. Kết luận
Thực nghiệm tái lập đúng hai baseline cũ, thêm thí nghiệm representation và CV tuning không chạm test. Cấu hình nên ưu tiên tiếp tục nghiên cứu được chọn bằng F1 phishing CV, nhưng chưa thể tuyên bố mô hình tối ưu tổng quát từ một dataset/split. Để triển khai thực tế cần tập test ngoài thời gian, đánh giá bất định và xem xét chi phí của bỏ sót phishing so với cảnh báo nhầm.

## Tệp đầu ra
- Notebook: `notebooks/Stage_3_Experimentation_Analysis.ipynb`.
- Metrics/CSV/JSON/biểu đồ: `results/stage3/`.
- Script tái lập: `src/run_stage3.py`.
- Phiên bản môi trường chạy notebook: `requirements-stage3.txt` (Python 3.12.16, scikit-learn 1.10.0); `requirements.txt` vẫn giữ pin của baseline trước.

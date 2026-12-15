# Baseline TF-IDF + Multinomial Naive Bayes cho phát hiện Smishing

## Mục tiêu

Thiết lập baseline nhị phân có thể tái lập để phân biệt tin nhắn hợp lệ với tin nhắn lừa đảo qua SMS. Nhãn nguồn `legitimate` ánh xạ thành 0; `smishing` ánh xạ thành `phishing` (1); `spam` được loại khỏi thí nghiệm và không gộp vào phishing.

## Mô tả và tiền xử lý dữ liệu

Tệp đầu vào: `dataset.csv`. CSV được đọc theo quy tắc dấu ngoặc kép chuẩn, hỗ trợ UTF-8 có BOM. Bộ dữ liệu có 1200 bản ghi và 5 cột: SMS, label, if_URL, if_phone, if_email. Có 1200 bản ghi đủ cấu trúc; loại do lỗi định dạng: 0. Thiếu nội dung SMS: 0; thiếu nhãn: 0. Phân bố nhãn ban đầu: {'legitimate': 622, 'spam': 319, 'smishing': 259}.

Kiểm tra trùng bằng cách bỏ khoảng trắng đầu/cuối rồi so sánh chính xác nội dung SMS. Không có trường hợp cùng nội dung nhưng khác nhãn. Đã loại 25 bản ghi trùng cùng nhãn; còn 1175 bản ghi duy nhất, gồm {'legitimate': 610, 'spam': 312, 'smishing': 253}. Loại 312 bản ghi spam. Tập nhị phân cuối có 863 SMS: 610 hợp lệ và 253 lừa đảo. Nhật ký chi tiết nằm trong `duplicate_removal_audit.csv`, `duplicate_label_conflicts.csv` và `malformed_rows.csv`.

## Cấu hình mô hình và thực nghiệm

Chia train/test theo tỷ lệ 80/20, phân tầng theo nhãn, `random_state=42`. Tập train có 690 SMS; tập kiểm tra có 173 SMS. Quy trình mô hình Scikit-learn gồm `TfidfVectorizer` với `analyzer='word'`, `ngram_range=(1, 2)`, `min_df=1`, `max_df=1.0`, `sublinear_tf=True`, sau đó là `MultinomialNB(alpha=1.0, fit_prior=True)`. Pipeline chỉ huấn luyện trên tập huấn luyện, vì vậy từ vựng và IDF không lấy thông tin từ tập kiểm tra. Không xóa URL, số điện thoại, OTP hay dấu câu khỏi nội dung SMS.

## Kết quả trên tập kiểm tra

| Chỉ số | Kết quả |
|---|---:|
| Độ chính xác chung (accuracy) | 0.9133 |
| Độ chính xác dự báo lớp lừa đảo (precision) | 0.9500 |
| Độ bao phủ lớp lừa đảo (recall) | 0.7451 |
| Điểm F1 lớp lừa đảo | 0.8352 |

Ma trận nhầm lẫn có thứ tự hàng là nhãn thực tế, cột là nhãn dự đoán `[Hợp lệ, Lừa đảo qua SMS]`:

```text
[[120, 2], [13, 38]]
```

Độ bao phủ lớp lừa đảo (recall) là 74.5%: mô hình phát hiện đúng 38/51 SMS lừa đảo và bỏ sót 13 tin (âm tính giả). Có 2 tin hợp lệ bị cảnh báo nhầm (dương tính giả). Vì vậy accuracy riêng lẻ chưa phản ánh đầy đủ mức bỏ sót smishing.

## Phân tích lỗi

Tập test có 15 dự đoán sai: 2 dương tính giả và 13 âm tính giả. Nội dung SMS, nhãn thực tế, nhãn dự đoán và loại lỗi được lưu trong `misclassified_samples.csv`.

Khi xem các mẫu sai, nhóm âm tính giả gồm tin quảng bá/dịch vụ, cảnh báo tài khoản hoặc giao hàng, tin dạng OTP và một tin mời làm việc; một số có liên kết rút gọn hoặc nhiều URL. Đây là mô tả các mẫu quan sát được, không chứng minh nguyên nhân mô hình sai. Hai dương tính giả là tin được gán nhãn hợp lệ, có văn bản không phải tiếng Anh hoặc lỗi mã hóa hiển thị, kèm URL. Với số mẫu ít, chưa thể kết luận ngôn ngữ hay mã hóa đã gây ra dự đoán sai.

## Hạn chế

- Tập dữ liệu mất cân bằng: 610 tin hợp lệ so với 253 tin lừa đảo sau khi loại trùng; recall lớp lừa đảo thấp hơn precision.
- Khử trùng chính xác không phát hiện các tin gần giống nhau hoặc cùng mẫu chiến dịch.
- Một lần chia ngẫu nhiên và một seed chưa đo khả năng tổng quát hóa theo thời gian hay sang dataset khác.
- TF-IDF theo từ và Naive Bayes không kiểm tra đích URL, danh tính thương hiệu/tên miền hay ngữ cảnh ngoài SMS; biểu diễn từ có thể yếu với tiếng khác hoặc lỗi mã hóa.
- Chưa tinh chỉnh ngưỡng, hiệu chỉnh xác suất, đánh giá đối kháng, độ trễ hay chi phí.
- Các chỉ số chỉ mô tả dataset và split này, không bảo đảm hiệu năng khi triển khai.

## Tái lập

Từ thư mục dự án, chạy `python src/train_nb.py`. Phiên bản thư viện và cấu hình được ghi trong `results/metrics.json`; các gói cần thiết được ghim trong `requirements.txt`.

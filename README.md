# Baseline phát hiện Smishing: TF-IDF + Multinomial Naive Bayes

Baseline phân loại SMS thành hai lớp: `legitimate` (hợp lệ, nhãn 0) và `smishing` (lừa đảo qua SMS, nhãn 1). Các tin `spam` bị loại khỏi thí nghiệm nhị phân, không gộp vào lớp lừa đảo.

## Cấu trúc dự án

```text
smishing-baseline/
├── data/dataset.csv
├── notebooks/tfidf_naive_bayes.ipynb
├── src/train_nb.py
├── results/
│   ├── metrics.json
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   ├── metrics_comparison.png
│   ├── dataset_distribution.png
│   ├── misclassified_samples.csv
│   ├── cleaned_binary_dataset.csv
│   ├── malformed_rows.csv
│   ├── duplicate_removal_audit.csv
│   └── duplicate_label_conflicts.csv
├── models/tfidf_naive_bayes.pkl
├── REPORT.md
├── requirements.txt
└── README.md
```

## Kết quả kiểm tra dữ liệu

Tệp CSV có các cột `SMS`, `label`, `if_URL`, `if_phone`, `if_email` và 1.200 bản ghi. Đọc theo quy tắc CSV chuẩn cho thấy cả 1.200 bản ghi đều đúng cấu trúc, không thiếu SMS hoặc nhãn. Có 25 bản ghi trùng nội dung cùng nhãn; giữ một bản cho mỗi SMS. Không phát hiện nội dung trùng có nhãn khác nhau.

Sau khi gộp trùng còn 1.175 SMS: 610 `legitimate`, 312 `spam`, 253 `smishing`. Loại spam, tập nhị phân còn 863 SMS: 610 hợp lệ và 253 lừa đảo. Tệp dataset gốc được giữ nguyên; `data/dataset.csv` là bản sao đầu vào cho thí nghiệm.

## Cài đặt thư viện

Đã xác nhận chạy với Python 3.11.18. Các phiên bản thư viện dùng trong lần chạy được ghim trong `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
python -m pip install -r requirements.txt
```

## Chạy lại thực nghiệm

Từ thư mục `smishing-baseline`:

```bash
python src/train_nb.py
```

Hoặc chỉ định đường dẫn:

```bash
python src/train_nb.py --data data/dataset.csv --out results --model models/tfidf_naive_bayes.pkl
```

Notebook duy nhất cần dùng là `notebooks/tfidf_naive_bayes.ipynb`. Notebook đã lưu kết quả của lần chạy Python 3.11; mở lại hoặc tải notebook từ đĩa để xem metrics và biểu đồ. Chạy lần lượt các cell để cài thư viện nếu cần, sau đó tái tạo kết quả. Cell đầu dùng requirements tương thích Python 3.11.

## Thiết lập mô hình

- `TfidfVectorizer(analyzer="word")`: biểu diễn SMS theo từ.
- `ngram_range=(1, 2)`: dùng từ đơn và cụm hai từ liên tiếp.
- `min_df=1`: giữ từ xuất hiện tối thiểu trong một SMS ở tập train.
- `max_df=1.0`: không loại từ theo ngưỡng xuất hiện tối đa.
- `sublinear_tf=True`: dùng tần suất từ theo thang logarit.
- `MultinomialNB(alpha=1.0, fit_prior=True)`: làm trơn Laplace và học xác suất tiên nghiệm từ tập train.

Chia dữ liệu train/test theo tỷ lệ 80/20, phân tầng theo nhãn và dùng `random_state=42`. `Pipeline` chỉ fit TF-IDF trên tập train; tập test chỉ được transform và đánh giá. Không xóa URL, số điện thoại, OTP, dấu câu hay ký tự đặc biệt. Các cột bổ sung được giữ trong bản dữ liệu đã làm sạch nhưng không đưa vào mô hình.

## Các tệp kết quả

- `results/metrics.json`: các chỉ số, phân bố tập huấn luyện/kiểm tra, nhật ký tiền xử lý, cấu hình và phiên bản thư viện.
- `results/classification_report.txt`: precision, recall, F1 và số mẫu theo lớp, với tên lớp tiếng Việt.
- `results/confusion_matrix.png`, `results/metrics_comparison.png`, `results/dataset_distribution.png`: các biểu đồ đánh giá bằng tiếng Việt.
- `results/misclassified_samples.csv`: toàn bộ SMS dự đoán sai, nhãn thực tế/dự đoán và loại lỗi bằng tiếng Việt.
- `results/duplicate_removal_audit.csv`: bản ghi trùng bị loại và bản ghi được giữ.
- `results/duplicate_label_conflicts.csv`: các trường hợp cùng SMS nhưng khác nhãn; nếu phát hiện, chương trình dừng thay vì tự xóa.
- `results/malformed_rows.csv`: nhật ký bản ghi sai cấu trúc; lần chạy hiện tại không có dòng lỗi.
- `results/cleaned_binary_dataset.csv`: dữ liệu cuối sau xử lý và ánh xạ nhãn.
- `models/tfidf_naive_bayes.pkl`: toàn bộ pipeline Scikit-learn đã huấn luyện. Chỉ nạp pickle từ nguồn tin cậy.
- `REPORT.md`: báo cáo thực nghiệm tiếng Việt, được tạo từ kết quả đo của lần chạy.

## Kết quả lần chạy hiện tại

Trên 173 SMS test, mô hình đạt accuracy 0,9133; precision lớp lừa đảo 0,9500; recall 0,7451; F1 0,8352. Có 13 âm tính giả và 2 dương tính giả. Xem `REPORT.md` để biết ma trận nhầm lẫn, phân tích lỗi và hạn chế.


## Baseline TF-IDF + SVM

Notebook SVM đã chạy và lưu output tại `notebooks/tfidf_svm.ipynb`. Mô hình dùng LinearSVC trên đúng split kiểm tra của baseline Naive Bayes; kết quả SVM, báo cáo và các biểu đồ nằm trong `results/svm/`, pipeline đã huấn luyện tại `models/tfidf_svm.pkl`, mã thực nghiệm tại `src/train_svm.py`. Báo cáo chi tiết và bảng so sánh nằm trong `REPORT_SVM.md`.

Chạy lại từ thư mục dự án bằng `python src/train_svm.py`. Việc xác nhận split được ghi trong `results/svm/metrics.json` và manifest bản ghi ở `results/svm/split_manifest.csv`.


## Giai đoạn 3 — Thực nghiệm và phân tích

Notebook đã chạy bằng Jupyter kernel và lưu output tại `notebooks/Stage_3_Experimentation_Analysis.ipynb`. Báo cáo tiếng Việt tại `Stage_3_Experimental_Report.md`; mã tái lập tại `src/run_stage3.py`; các metrics, bảng CV, split, phân tích lỗi và biểu đồ tại `results/stage3/`. Thí nghiệm giữ nguyên dataset, preprocessing và test split của hai baseline; cross-validation và lựa chọn cấu hình chỉ thực hiện trên tập huấn luyện.

## Giai đoạn 4 và báo cáo tổng kết

- Đánh giá Gemini: `Stage_4_Explanation_Report.md` và `notebooks/Stage_4_Analysis.ipynb`.
- 40 explanation chính thức: `Stage_4_Explanation_Results.csv`; phiếu AI chấm và bản đã giải mã nguồn ở `data/`.
- Tóm lược toàn bộ project: `FINAL_PROJECT_REPORT.md`.

#!/usr/bin/env python3
"""Reproducible TF-IDF + Multinomial Naive Bayes smishing baseline."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import joblib

# Đặt bộ nhớ đệm Matplotlib trong thư mục tạm có quyền ghi.
_mpl_cache = Path(tempfile.gettempdir()) / "smishx-matplotlib-cache"
_mpl_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_cache))
_xdg_cache = Path(tempfile.gettempdir()) / "smishx-xdg-cache"
_xdg_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(_xdg_cache))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


EXPECTED_COLUMNS = ["SMS", "label", "if_URL", "if_phone", "if_email"]
LABEL_MAP = {"legitimate": 0, "smishing": 1, "phishing": 1, "spam": None}
LABEL_NAMES = {0: "Hợp lệ", 1: "Lừa đảo qua SMS"}
FALSE_POSITIVE = "Dương tính giả"
FALSE_NEGATIVE = "Âm tính giả"
CORRECT = "Dự đoán đúng"
SEED = 42


def read_and_audit_csv(path: Path) -> tuple[pd.DataFrame, list[dict], list[str]]:
    """Read with standard CSV quoting and retain a transparent malformed-row audit."""
    records: list[list[str]] = []
    malformed: list[dict] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, dialect=csv.excel, strict=True)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"Tệp dữ liệu rỗng: {path}") from exc
        previous_end = reader.line_num
        for record_number, row in enumerate(reader, start=2):
            start_line = previous_end + 1
            end_line = reader.line_num
            previous_end = end_line
            if len(row) != len(header):
                malformed.append(
                    {
                        "record_number": record_number,
                        "physical_line_start": start_line,
                        "physical_line_end": end_line,
                        "observed_columns": len(row),
                        "expected_columns": len(header),
                        "reason": "column_count_mismatch",
                    }
                )
                continue
            records.append(row)
    if header != EXPECTED_COLUMNS:
        raise ValueError(
            f"Unexpected dataset columns {header!r}; expected {EXPECTED_COLUMNS!r}. "
            "No column names or positions will be guessed."
        )
    frame = pd.DataFrame(records, columns=header)
    return frame, malformed, header


def json_write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(data_path: Path, output_dir: Path, model_path: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    df, malformed, columns = read_and_audit_csv(data_path)
    malformed_df = pd.DataFrame(malformed).rename(columns={
        "record_number": "số_bản_ghi",
        "physical_line_start": "dòng_vật_lý_bắt_đầu",
        "physical_line_end": "dòng_vật_lý_kết_thúc",
        "observed_columns": "số_cột_đọc_được",
        "expected_columns": "số_cột_mong_đợi",
        "reason": "lý_do",
    })
    malformed_columns = [
        "số_bản_ghi", "dòng_vật_lý_bắt_đầu", "dòng_vật_lý_kết_thúc",
        "số_cột_đọc_được", "số_cột_mong_đợi", "lý_do",
    ]
    malformed_df.reindex(columns=malformed_columns).to_csv(output_dir / "malformed_rows.csv", index=False)

    n_raw = len(df) + len(malformed)
    well_formed_records = len(df)
    missing_sms = int(df["SMS"].isna().sum() + df["SMS"].astype(str).str.strip().eq("").sum())
    missing_label = int(df["label"].isna().sum() + df["label"].astype(str).str.strip().eq("").sum())
    before_missing = len(df)
    df = df.dropna(subset=["SMS", "label"]).copy()
    df["SMS"] = df["SMS"].astype(str)
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["SMS"].str.strip().ne("") & df["label"].ne("")].copy()
    after_missing = len(df)

    unexpected = sorted(set(df["label"]) - set(LABEL_MAP))
    if unexpected:
        raise ValueError(f"Phát hiện nhãn chưa được quy định: {unexpected}; dừng để tránh tự đoán cách ánh xạ.")

    raw_label_counts_before_dedup = Counter(df["label"])
    # Bỏ khoảng trắng đầu/cuối khi so trùng; giữ nguyên nội dung SMS của bản ghi đầu tiên.
    df["_sms_key"] = df["SMS"].str.strip()
    grouped = df.groupby("_sms_key", sort=False)["label"].agg(lambda values: sorted(set(values)))
    conflicts = grouped[grouped.map(len) > 1]
    conflict_rows: list[dict] = []
    if not conflicts.empty:
        conflict_keys = set(conflicts.index)
        for idx, row in df[df["_sms_key"].isin(conflict_keys)].iterrows():
            conflict_rows.append({"dòng_nguồn": int(idx) + 2, "SMS": row["SMS"], "nhãn": row["label"]})
    pd.DataFrame(conflict_rows, columns=["dòng_nguồn", "SMS", "nhãn"]).to_csv(
        output_dir / "duplicate_label_conflicts.csv", index=False
    )
    if conflict_rows:
        raise ValueError(
            "Cùng một nội dung SMS có nhiều nhãn khác nhau. Xem "
            "duplicate_label_conflicts.csv; chưa có bản ghi nào bị tự ý xóa."
        )

    duplicate_mask = df.duplicated(subset=["_sms_key"], keep="first")
    duplicate_rows_removed = int(duplicate_mask.sum())
    duplicate_audit = []
    first_seen = {}
    for index, row in df.iterrows():
        key = row["_sms_key"]
        if key not in first_seen:
            first_seen[key] = index
        elif duplicate_mask.loc[index]:
            duplicate_audit.append({
                "bản_ghi_bị_loại": int(index) + 2,
                "bản_ghi_được_giữ": int(first_seen[key]) + 2,
                "nhãn": row["label"],
                "SMS": row["SMS"],
            })
    pd.DataFrame(duplicate_audit, columns=["bản_ghi_bị_loại", "bản_ghi_được_giữ", "nhãn", "SMS"]).to_csv(
        output_dir / "duplicate_removal_audit.csv", index=False
    )
    df = df.loc[~duplicate_mask].copy()
    df = df.drop(columns=["_sms_key"])

    deduplicated_label_counts = Counter(df["label"])
    # Nhãn lạ đã bị từ chối ở trên; chỉ loại spam sau khi gộp bản ghi trùng cùng nhãn.
    binary = df[df["label"].isin(["legitimate", "smishing", "phishing"])].copy()
    spam_unique = int((df["label"] == "spam").sum())
    binary["label_original"] = binary["label"]
    binary["target"] = binary["label"].map(LABEL_MAP).astype(int)
    binary = binary.reset_index(names="source_index")
    binary["source_record"] = binary["source_index"].astype(int) + 2
    binary.rename(columns={
        "SMS": "nội_dung_SMS",
        "label": "nhãn_gốc_dữ_liệu",
        "if_URL": "có_URL",
        "if_phone": "có_số_điện_thoại",
        "if_email": "có_email",
        "source_index": "chỉ_số_nguồn",
        "label_original": "nhãn_gốc",
        "target": "nhãn_nhị_phân",
        "source_record": "bản_ghi_nguồn",
    }).to_csv(output_dir / "cleaned_binary_dataset.csv", index=False)

    class_counts = {LABEL_NAMES[k]: int((binary["target"] == k).sum()) for k in [0, 1]}
    if set(binary["target"].unique()) != {0, 1}:
        raise ValueError(f"Sau khi lọc không còn đủ hai lớp nhị phân; phân bố hiện tại: {class_counts}.")

    X_train, X_test, y_train, y_test, _, test_indices = train_test_split(
        binary["SMS"],
        binary["target"],
        binary.index,
        test_size=0.20,
        random_state=SEED,
        stratify=binary["target"],
    )
    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=1,
                    max_df=1.0,
                    sublinear_tf=True,
                ),
            ),
            ("classifier", MultinomialNB(alpha=1.0, fit_prior=True)),
        ]
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_phishing": float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "recall_phishing": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "f1_phishing": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels_order": ["Hợp lệ (0)", "Lừa đảo qua SMS (1)"],
        "classification_report": classification_report(
            y_test, y_pred, labels=[0, 1], target_names=["Hợp lệ", "Lừa đảo qua SMS"],
            output_dict=True, zero_division=0,
        ),
        "class_counts_final": class_counts,
        "split": {
            "random_state": SEED,
            "test_size": 0.20,
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "train_class_counts": {
                "Hợp lệ": int((y_train == 0).sum()), "Lừa đảo qua SMS": int((y_train == 1).sum())
            },
            "test_class_counts": {
                "Hợp lệ": int((y_test == 0).sum()), "Lừa đảo qua SMS": int((y_test == 1).sum())
            },
        },
        "data_processing": {
            "raw_records": int(n_raw),
            "well_formed_records": int(well_formed_records),
            "malformed_records_excluded": int(len(malformed)),
            "missing_sms_before_drop": int(missing_sms),
            "missing_label_before_drop": int(missing_label),
            "records_after_missing_drop": int(after_missing),
            "records_before_dedup": int(before_missing),
            "duplicate_rows_removed_same_text_same_label": int(duplicate_rows_removed),
            "duplicate_label_conflict_groups": 0,
            "unique_records_after_dedup": int(len(df)),
            "unique_spam_records_excluded": int(spam_unique),
            "binary_records_final": int(len(binary)),
            "raw_label_counts_before_dedup": {k: int(v) for k, v in raw_label_counts_before_dedup.items()},
            "unique_label_counts_after_dedup": {k: int(v) for k, v in deduplicated_label_counts.items()},
            "final_class_counts": class_counts,
            "column_names": columns,
        },
        "configuration": {
            "text_column": "SMS",
            "label_column": "label",
            "label_mapping": {"legitimate": 0, "smishing/phishing": 1, "spam": "excluded"},
            "tfidf": {
                "analyzer": "word", "ngram_range": [1, 2], "min_df": 1,
                "max_df": 1.0, "sublinear_tf": True,
            },
            "multinomial_nb": {"alpha": 1.0, "fit_prior": True},
            "positive_class": "lừa đảo qua SMS (1)",
        },
        "software_versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
            "seaborn": sns.__version__,
            "joblib": joblib.__version__,
        },
    }
    json_write(output_dir / "metrics.json", metrics)

    report_text = classification_report(
        y_test, y_pred, labels=[0, 1], target_names=["Hợp lệ", "Lừa đảo qua SMS"], zero_division=0
    )
    (output_dir / "classification_report.txt").write_text(report_text + "\n", encoding="utf-8")

    # Lưu nguyên nội dung SMS, số bản ghi nguồn và loại dự đoán sai dễ hiểu.
    test_frame = binary.loc[test_indices, ["source_record", "SMS", "label_original", "target"]].copy()
    test_frame["prediction"] = np.asarray(y_pred, dtype=int)
    test_frame["actual_label"] = test_frame["target"].map(LABEL_NAMES)
    test_frame["predicted_label"] = test_frame["prediction"].map(LABEL_NAMES)
    test_frame["error_type"] = np.select(
        [(test_frame["target"] == 0) & (test_frame["prediction"] == 1),
         (test_frame["target"] == 1) & (test_frame["prediction"] == 0)],
        [FALSE_POSITIVE, FALSE_NEGATIVE], default=CORRECT,
    )
    errors = test_frame[test_frame["error_type"] != CORRECT].copy()
    errors[["source_record", "SMS", "actual_label", "predicted_label", "target", "prediction", "error_type"]].rename(columns={
        "source_record": "bản_ghi_nguồn", "actual_label": "nhãn_thực_tế", "predicted_label": "nhãn_dự_đoán",
        "target": "nhãn_số_thực_tế", "prediction": "nhãn_số_dự_đoán", "error_type": "loại_lỗi",
    }).to_csv(
        output_dir / "misclassified_samples.csv", index=False
    )
    metrics["error_analysis"] = {
        "total_test_errors": int(len(errors)),
        "false_positives": int((errors["error_type"] == FALSE_POSITIVE).sum()),
        "false_negatives": int((errors["error_type"] == FALSE_NEGATIVE).sum()),
    }
    json_write(output_dir / "metrics.json", metrics)

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
        xticklabels=["Hợp lệ", "Lừa đảo SMS"], yticklabels=["Hợp lệ", "Lừa đảo SMS"],
    )
    ax.set(title="TF-IDF + Multinomial Naive Bayes — Ma trận nhầm lẫn", xlabel="Nhãn dự đoán", ylabel="Nhãn thực tế")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    score_names = ["Precision\n(độ đúng lớp dương)", "Recall\n(độ bao phủ)", "F1-score"]
    score_values = [metrics["precision_phishing"], metrics["recall_phishing"], metrics["f1_phishing"]]
    bars = ax.bar(score_names, score_values, color=["#4C78A8", "#F58518", "#54A24B"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Điểm số")
    ax.set_title("Các chỉ số của lớp lừa đảo qua SMS (1)")
    ax.bar_label(bars, fmt="%.3f", padding=3)
    fig.tight_layout()
    fig.savefig(output_dir / "metrics_comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    order = [name for name in ["legitimate", "smishing", "phishing", "spam"] if name in raw_label_counts_before_dedup]
    axes[0].bar(order, [raw_label_counts_before_dedup[k] for k in order], color="#72B7B2")
    axes[0].set_xticks(range(len(order)), [
        {"legitimate": "Hợp lệ", "smishing": "Smishing", "phishing": "Lừa đảo", "spam": "Spam"}[name]
        for name in order
    ])
    axes[0].set_title("Dữ liệu hợp lệ ban đầu (trước khi gộp trùng)")
    axes[0].set_ylabel("Số tin nhắn SMS")
    axes[0].tick_params(axis="x", rotation=18)
    axes[1].bar(["Hợp lệ (0)", "Lừa đảo SMS (1)"], [class_counts["Hợp lệ"], class_counts["Lừa đảo qua SMS"]], color=["#4C78A8", "#E45756"])
    axes[1].set_title("Tập nhị phân cuối cùng")
    axes[1].set_ylabel("Số tin nhắn SMS")
    fig.tight_layout()
    fig.savefig(output_dir / "dataset_distribution.png", dpi=180)
    plt.close(fig)

    joblib.dump(pipeline, model_path)
    model_info = {
        "model_file": str(model_path.name),
        "pipeline_steps": ["TfidfVectorizer", "MultinomialNB"],
        "training_samples": int(len(X_train)),
        "vocabulary_size": int(len(pipeline.named_steps["tfidf"].vocabulary_)),
        "note": "TF-IDF chỉ được fit trên tập train thông qua Pipeline.fit(X_train, y_train).",
    }
    json_write(output_dir / "model_info.json", model_info)

    report = f"""# Baseline TF-IDF + Multinomial Naive Bayes cho phát hiện Smishing

## Mục tiêu

Thiết lập baseline nhị phân có thể tái lập để phân biệt tin nhắn hợp lệ với tin nhắn lừa đảo qua SMS. Nhãn nguồn `legitimate` ánh xạ thành 0; `smishing` ánh xạ thành `phishing` (1); `spam` được loại khỏi thí nghiệm và không gộp vào phishing.

## Mô tả và tiền xử lý dữ liệu

Tệp đầu vào: `{data_path.name}`. CSV được đọc theo quy tắc dấu ngoặc kép chuẩn, hỗ trợ UTF-8 có BOM. Bộ dữ liệu có {n_raw} bản ghi và {len(columns)} cột: {', '.join(columns)}. Có {well_formed_records} bản ghi đủ cấu trúc; loại do lỗi định dạng: {len(malformed)}. Thiếu nội dung SMS: {missing_sms}; thiếu nhãn: {missing_label}. Phân bố nhãn ban đầu: {dict(raw_label_counts_before_dedup)}.

Kiểm tra trùng bằng cách bỏ khoảng trắng đầu/cuối rồi so sánh chính xác nội dung SMS. Không có trường hợp cùng nội dung nhưng khác nhãn. Đã loại {duplicate_rows_removed} bản ghi trùng cùng nhãn; còn {len(df)} bản ghi duy nhất, gồm {dict(deduplicated_label_counts)}. Loại {spam_unique} bản ghi spam. Tập nhị phân cuối có {len(binary)} SMS: {class_counts['Hợp lệ']} hợp lệ và {class_counts['Lừa đảo qua SMS']} lừa đảo. Nhật ký chi tiết nằm trong `duplicate_removal_audit.csv`, `duplicate_label_conflicts.csv` và `malformed_rows.csv`.

## Cấu hình mô hình và thực nghiệm

Chia train/test theo tỷ lệ 80/20, phân tầng theo nhãn, `random_state={SEED}`. Tập train có {len(X_train)} SMS; tập test có {len(X_test)} SMS. Pipeline Scikit-learn gồm `TfidfVectorizer` với `analyzer='word'`, `ngram_range=(1, 2)`, `min_df=1`, `max_df=1.0`, `sublinear_tf=True`, sau đó là `MultinomialNB(alpha=1.0, fit_prior=True)`. Pipeline chỉ fit trên tập train, vì vậy từ vựng và IDF không lấy thông tin từ tập test. Không xóa URL, số điện thoại, OTP hay dấu câu khỏi nội dung SMS.

## Kết quả trên tập test

| Chỉ số | Kết quả |
|---|---:|
| Accuracy (độ chính xác chung) | {metrics['accuracy']:.4f} |
| Precision của lớp lừa đảo | {metrics['precision_phishing']:.4f} |
| Recall của lớp lừa đảo | {metrics['recall_phishing']:.4f} |
| F1 của lớp lừa đảo | {metrics['f1_phishing']:.4f} |

Ma trận nhầm lẫn có thứ tự hàng là nhãn thực tế, cột là nhãn dự đoán `[Hợp lệ, Lừa đảo qua SMS]`:

```text
{cm.tolist()}
```

Recall của lớp lừa đảo là {metrics['recall_phishing']:.1%}: mô hình phát hiện đúng {int(cm[1, 1])}/{int(cm[1].sum())} SMS lừa đảo và bỏ sót {int(cm[1, 0])} tin (âm tính giả). Có {int(cm[0, 1])} tin hợp lệ bị cảnh báo nhầm (dương tính giả). Vì vậy accuracy riêng lẻ chưa phản ánh đầy đủ mức bỏ sót smishing.

## Phân tích lỗi

Tập test có {len(errors)} dự đoán sai: {int((errors['error_type'] == FALSE_POSITIVE).sum())} dương tính giả và {int((errors['error_type'] == FALSE_NEGATIVE).sum())} âm tính giả. Nội dung SMS, nhãn thực tế, nhãn dự đoán và loại lỗi được lưu trong `misclassified_samples.csv`.

Khi xem các mẫu sai, nhóm âm tính giả gồm tin quảng bá/dịch vụ, cảnh báo tài khoản hoặc giao hàng, tin dạng OTP và một tin mời làm việc; một số có liên kết rút gọn hoặc nhiều URL. Đây là mô tả các mẫu quan sát được, không chứng minh nguyên nhân mô hình sai. Hai dương tính giả là tin được gán nhãn hợp lệ, có văn bản không phải tiếng Anh hoặc lỗi mã hóa hiển thị, kèm URL. Với số mẫu ít, chưa thể kết luận ngôn ngữ hay mã hóa đã gây ra dự đoán sai.

## Hạn chế

- Tập dữ liệu mất cân bằng: {class_counts['Hợp lệ']} tin hợp lệ so với {class_counts['Lừa đảo qua SMS']} tin lừa đảo sau khi loại trùng; recall lớp lừa đảo thấp hơn precision.
- Khử trùng chính xác không phát hiện các tin gần giống nhau hoặc cùng mẫu chiến dịch.
- Một lần chia ngẫu nhiên và một seed chưa đo khả năng tổng quát hóa theo thời gian hay sang dataset khác.
- TF-IDF theo từ và Naive Bayes không kiểm tra đích URL, danh tính thương hiệu/tên miền hay ngữ cảnh ngoài SMS; biểu diễn từ có thể yếu với tiếng khác hoặc lỗi mã hóa.
- Chưa tinh chỉnh ngưỡng, hiệu chỉnh xác suất, đánh giá đối kháng, độ trễ hay chi phí.
- Các chỉ số chỉ mô tả dataset và split này, không bảo đảm hiệu năng khi triển khai.

## Tái lập

Từ thư mục dự án, chạy `python src/train_nb.py`. Phiên bản thư viện và cấu hình được ghi trong `results/metrics.json`; các gói cần thiết được ghim trong `requirements.txt`.
"""
    (output_dir.parent / "REPORT.md").write_text(report, encoding="utf-8")
    return metrics


def main() -> None:
    here = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=here / "data" / "dataset.csv")
    parser.add_argument("--out", type=Path, default=here / "results")
    parser.add_argument("--model", type=Path, default=here / "models" / "tfidf_naive_bayes.pkl")
    args = parser.parse_args()
    metrics = run(args.data, args.out, args.model)
    print("KẾT QUẢ THỰC NGHIỆM")
    print(f"Accuracy (độ chính xác chung): {metrics['accuracy']:.4f}")
    print(f"Precision lớp lừa đảo: {metrics['precision_phishing']:.4f}")
    print(f"Recall lớp lừa đảo: {metrics['recall_phishing']:.4f}")
    print(f"F1 lớp lừa đảo: {metrics['f1_phishing']:.4f}")
    print(f"Số mẫu test: {metrics['split']['test_samples']}")
    print(f"Dự đoán sai: {metrics['error_analysis']['total_test_errors']} "
          f"(dương tính giả: {metrics['error_analysis']['false_positives']}; "
          f"âm tính giả: {metrics['error_analysis']['false_negatives']})")


if __name__ == "__main__":
    main()

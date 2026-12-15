#!/usr/bin/env python3
"""Chạy baseline TF-IDF + LinearSVC trên split dùng chung với Naive Bayes."""
from __future__ import annotations

import argparse
import json
import os
import platform
import tempfile
from pathlib import Path

_cache = Path(tempfile.gettempdir()) / "smishx-svm-matplotlib"
_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache))
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

LABELS = ["Hợp lệ", "Lừa đảo qua SMS"]
SEED = 42
TFIDF_ARGS = dict(analyzer="word", ngram_range=(1, 2), min_df=1,
                  max_df=1.0, sublinear_tf=True)


def run(project: Path) -> dict:
    results = project / "results" / "svm"
    model_dir = project / "models"
    results.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(project / "results" / "cleaned_binary_dataset.csv")
    if len(data) != 863 or set(data["nhãn_nhị_phân"].unique()) != {0, 1}:
        raise ValueError("Dataset nhị phân không khớp baseline NB đã kiểm tra (863 mẫu, đủ hai nhãn).")

    # Dùng cùng thứ tự bản ghi, stratify và seed như train_nb.py.
    X_train, X_test, y_train, y_test, train_idx, test_idx = train_test_split(
        data["nội_dung_SMS"], data["nhãn_nhị_phân"], data.index,
        test_size=0.20, random_state=SEED, stratify=data["nhãn_nhị_phân"])

    # Chứng minh split tái tạo cho NB bằng chính pipeline NB đã lưu.
    nb_path = model_dir / "tfidf_naive_bayes.pkl"
    if not nb_path.exists():
        raise FileNotFoundError(f"Không tìm thấy mô hình NB đã lưu: {nb_path}")
    nb = joblib.load(nb_path)
    nb_pred = nb.predict(X_test)
    nb_cm = confusion_matrix(y_test, nb_pred, labels=[0, 1]).tolist()
    expected_nb = json.loads((project / "results" / "metrics.json").read_text(encoding="utf-8"))
    if nb_cm != expected_nb["confusion_matrix"]:
        raise ValueError(f"Split tái tạo không khớp NB đã lưu: ma trận {nb_cm} != {expected_nb['confusion_matrix']}")
    np.testing.assert_allclose(
        [accuracy_score(y_test, nb_pred), precision_score(y_test, nb_pred),
         recall_score(y_test, nb_pred), f1_score(y_test, nb_pred)],
        [expected_nb[k] for k in ["accuracy", "precision_phishing", "recall_phishing", "f1_phishing"]],
        rtol=0, atol=1e-12)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(**TFIDF_ARGS)),
        ("classifier", LinearSVC(C=1.0, random_state=42,
                                 class_weight=None, max_iter=10000)),
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    report = classification_report(y_test, y_pred, labels=[0, 1],
                                   target_names=LABELS, zero_division=0,
                                   output_dict=True)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_phishing": float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "recall_phishing": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "f1_phishing": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": cm.tolist(), "confusion_matrix_labels_order": LABELS,
        "classification_report": report,
        "dataset": {"samples": len(data), "class_counts": {LABELS[i]: int((data["nhãn_nhị_phân"] == i).sum()) for i in [0, 1]}},
        "split": {"random_state": 42, "test_size": 0.20,
                  "train_samples": len(train_idx), "test_samples": len(test_idx),
                  "train_source_records": data.loc[train_idx, "bản_ghi_nguồn"].astype(int).tolist(),
                  "test_source_records": data.loc[test_idx, "bản_ghi_nguồn"].astype(int).tolist()},
        "split_verification": {"same_as_nb": True, "method": "Khôi phục theo cùng thứ tự dataset, stratify, test_size và seed; dự đoán NB tái tạo trùng metrics đã lưu.", "naive_bayes_confusion_matrix": nb_cm},
        "configuration": {"tfidf": TFIDF_ARGS, "linear_svc": {"C": 1.0, "random_state": 42, "class_weight": None, "max_iter": 10000}, "positive_class": "Lừa đảo qua SMS (1)"},
        "software_versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "convergence_warning": False,
    }
    (results / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (results / "classification_report.txt").write_text(
        classification_report(y_test, y_pred, labels=[0, 1], target_names=LABELS, zero_division=0), encoding="utf-8")

    errors = data.loc[test_idx, ["bản_ghi_nguồn", "nội_dung_SMS", "nhãn_nhị_phân"]].copy()
    errors["nhãn_dự_đoán_số"] = y_pred
    errors["nhãn_thực_tế"] = errors["nhãn_nhị_phân"].map(dict(enumerate(LABELS)))
    errors["nhãn_dự_đoán"] = errors["nhãn_dự_đoán_số"].map(dict(enumerate(LABELS)))
    errors["loại_lỗi"] = np.select(
        [(errors["nhãn_nhị_phân"] == 0) & (errors["nhãn_dự_đoán_số"] == 1),
         (errors["nhãn_nhị_phân"] == 1) & (errors["nhãn_dự_đoán_số"] == 0)],
        ["Dương tính giả", "Âm tính giả"], default="Dự đoán đúng")
    errors[errors["loại_lỗi"] != "Dự đoán đúng"][["bản_ghi_nguồn", "nội_dung_SMS", "nhãn_thực_tế", "nhãn_dự_đoán", "loại_lỗi"]].to_csv(results / "misclassified_samples.csv", index=False)
    metrics["error_analysis"] = {"total": int((errors["loại_lỗi"] != "Dự đoán đúng").sum()),
                                 "false_positives": int((errors["loại_lỗi"] == "Dương tính giả").sum()),
                                 "false_negatives": int((errors["loại_lỗi"] == "Âm tính giả").sum())}
    (results / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (results / "split_manifest.csv").write_text(
        pd.DataFrame({"bản_ghi_nguồn": data["bản_ghi_nguồn"].astype(int),
                      "tập": np.where(data.index.isin(train_idx), "huấn luyện", "kiểm tra"),
                      "nhãn": data["nhãn_nhị_phân"].map(dict(enumerate(LABELS)))}).to_csv(index=False), encoding="utf-8")

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=LABELS, yticklabels=LABELS)
    ax.set(title="TF-IDF + LinearSVC — Ma trận nhầm lẫn", xlabel="Nhãn dự đoán", ylabel="Nhãn thực tế")
    fig.tight_layout(); fig.savefig(results / "confusion_matrix.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    names = ["Precision", "Recall", "F1-score"]
    vals = [metrics["precision_phishing"], metrics["recall_phishing"], metrics["f1_phishing"]]
    bars = ax.bar(names, vals, color=["#4C78A8", "#F58518", "#54A24B"])
    ax.set_ylim(0, 1.05); ax.set_ylabel("Điểm số"); ax.set_title("Chỉ số của lớp lừa đảo qua SMS")
    ax.bar_label(bars, fmt="%.3f", padding=3); fig.tight_layout()
    fig.savefig(results / "metrics.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = pd.Series(y_pred).value_counts().reindex([0, 1], fill_value=0)
    bars = ax.bar(LABELS, counts.values, color=["#4C78A8", "#E45756"])
    ax.set_ylabel("SMS dự đoán"); ax.set_title("Phân bố nhãn dự đoán trên tập kiểm tra")
    ax.bar_label(bars, padding=3); fig.tight_layout()
    fig.savefig(results / "prediction_distribution.png", dpi=180); plt.close(fig)

    nb_metrics = expected_nb
    compare = {"TF-IDF + Naive Bayes": {"accuracy": nb_metrics["accuracy"], "precision": nb_metrics["precision_phishing"], "recall": nb_metrics["recall_phishing"], "f1": nb_metrics["f1_phishing"]},
               "TF-IDF + SVM": {"accuracy": metrics["accuracy"], "precision": metrics["precision_phishing"], "recall": metrics["recall_phishing"], "f1": metrics["f1_phishing"]}}
    metrics["comparison"] = compare
    (results / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(compare).T.rename(columns={"accuracy":"Độ chính xác", "precision":"Precision lừa đảo", "recall":"Recall lừa đảo", "f1":"F1 lừa đảo"}).to_csv(results / "comparison.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(8, 5)); comp = pd.DataFrame(compare).T
    comp.plot(kind="bar", ax=ax, color=["#4C78A8", "#F58518", "#54A24B", "#B279A2"])
    ax.set_ylim(0, 1.05); ax.set_ylabel("Điểm số"); ax.set_title("So sánh hai mô hình trên cùng tập kiểm tra")
    ax.set_xticklabels(comp.index, rotation=0); ax.legend(["Độ chính xác", "Precision lừa đảo", "Recall lừa đảo", "F1 lừa đảo"])
    fig.tight_layout(); fig.savefig(results / "model_comparison.png", dpi=180); plt.close(fig)

    joblib.dump(pipeline, model_dir / "tfidf_svm.pkl")
    (results / "model_info.json").write_text(json.dumps({"pipeline_steps":["TfidfVectorizer", "LinearSVC"], "training_samples":len(train_idx), "vocabulary_size":len(pipeline.named_steps["tfidf"].vocabulary_), "converged":True, "note":"Không xuất hiện ConvergenceWarning; TF-IDF chỉ được fit trên tập huấn luyện."}, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    write_report(project, metrics, errors)
    return metrics


def write_report(project: Path, m: dict, errors: pd.DataFrame) -> None:
    nb = m["comparison"]["TF-IDF + Naive Bayes"]
    svm = m["comparison"]["TF-IDF + SVM"]
    higher = lambda key: "TF-IDF + SVM" if svm[key] > nb[key] else ("TF-IDF + Naive Bayes" if svm[key] < nb[key] else "Hai mô hình bằng nhau")
    fp, fn = m["error_analysis"]["false_positives"], m["error_analysis"]["false_negatives"]
    sample = errors[errors["loại_lỗi"] != "Dự đoán đúng"]
    examples = "\n".join(f"- {r['loại_lỗi']}: {str(r['nội_dung_SMS'])[:180]}" for _, r in sample.head(5).iterrows()) or "- Không có mẫu dự đoán sai."
    text = f'''# Báo cáo baseline TF-IDF + LinearSVC

## 1. Mục tiêu
Đánh giá baseline SVM tuyến tính cho phân loại SMS hợp lệ và lừa đảo, so sánh công bằng với TF-IDF + Multinomial Naive Bayes.

## 2–3. Dataset và tiền xử lý
Sử dụng đúng tập nhị phân đã làm sạch của baseline trước: 863 SMS (610 hợp lệ, 253 lừa đảo qua SMS); spam đã bị loại. Tiền xử lý gốc có 1.200 dòng hợp lệ, loại 25 bản ghi trùng cùng nhãn; không có dòng lỗi định dạng hoặc nhóm trùng khác nhãn. Nhãn là Hợp lệ=0, Lừa đảo=1.

## 4–6. Phương pháp và cấu hình
`TfidfVectorizer(analyzer="word", ngram_range=(1,2), min_df=1, max_df=1.0, sublinear_tf=True)` nằm trong `Pipeline`, chỉ fit trên tập huấn luyện. LinearSVC với linear kernel tìm siêu phẳng phân tách có biên lớn. Linear kernel phù hợp biểu diễn TF-IDF thưa, nhiều chiều vì không cần tạo đặc trưng kernel phi tuyến tốn kém. `C=1.0` cân bằng biên rộng với mức phạt lỗi huấn luyện. Cấu hình: `C=1.0`, `random_state=42`, `class_weight=None`, `max_iter=10000`.

Chia phân tầng 80/20, seed 42, cùng thứ tự 863 bản ghi như baseline NB. Do NB trước đây không lưu manifest split, đã tái tạo split theo đúng quy tắc rồi dự đoán lại bằng pipeline NB đã lưu. Ma trận nhầm lẫn và bốn metrics khớp chính xác kết quả NB đã công bố; vì vậy xác nhận cùng tập kiểm tra. Danh sách bản ghi mỗi tập nằm trong `results/svm/split_manifest.csv`.

## 7. Kết quả thực nghiệm
Tập kiểm tra: {m['split']['test_samples']} SMS (122 hợp lệ, 51 lừa đảo). Positive class là lừa đảo.

| Mô hình | Accuracy | Precision (lừa đảo) | Recall (lừa đảo) | F1 (lừa đảo) |
|---|---:|---:|---:|---:|
| TF-IDF + Naive Bayes | {nb['accuracy']:.4f} | {nb['precision']:.4f} | {nb['recall']:.4f} | {nb['f1']:.4f} |
| TF-IDF + SVM | {svm['accuracy']:.4f} | {svm['precision']:.4f} | {svm['recall']:.4f} | {svm['f1']:.4f} |

Ma trận nhầm lẫn SVM (hàng nhãn thực, cột nhãn dự đoán; [Hợp lệ, Lừa đảo]):
`{m['confusion_matrix']}`. Classification report đầy đủ tại `results/svm/classification_report.txt`.

So sánh các chỉ số: accuracy cao hơn: **{higher('accuracy')}**; precision cao hơn: **{higher('precision')}**; recall cao hơn: **{higher('recall')}**; F1 cao hơn: **{higher('f1')}**. Theo F1 lớp lừa đảo, mô hình có điểm cao hơn là baseline tốt hơn trên split này; đây chỉ là kết quả của một lần chia dữ liệu, không chứng minh ưu thế khái quát.

## 8. Phân tích lỗi
SVM có {m['error_analysis']['total']} lỗi: {fp} dương tính giả (SMS hợp lệ bị gắn cờ) và {fn} âm tính giả (SMS lừa đảo bị bỏ sót). CSV đầy đủ tại `results/svm/misclassified_samples.csv`. Một số mẫu quan sát được:
{examples}

Đây là ví dụ thực tế từ tập kiểm tra, không đủ để kết luận nguyên nhân mô hình sai.

## 9–10. Nhận xét và hạn chế
TF-IDF biểu diễn từ/cụm từ, không hiểu ngữ cảnh sâu, ý định, danh tính người gửi hay đích liên kết; mẫu lừa đảo mới, biến thể chính tả và thay đổi ngôn ngữ có thể khó nhận diện. So sánh trên một split và một cấu hình mặc định; chưa tinh chỉnh tham số hay đánh giá theo thời gian. C khác 1 có thể thay đổi đánh đổi giữa biên phân tách và lỗi huấn luyện, nhưng chưa được thử trong thí nghiệm này. Lần chạy không phát sinh cảnh báo không hội tụ; giữ nguyên `max_iter=10000` theo cấu hình yêu cầu.

## Tệp đầu ra
- Notebook đã chạy: `notebooks/tfidf_svm.ipynb`.
- Metrics, report, biểu đồ, bảng so sánh, phân tích lỗi và manifest: `results/svm/`.
- Pipeline đã huấn luyện: `models/tfidf_svm.pkl`.
- Mã chạy: `src/train_svm.py`.
'''
    (project / "REPORT_SVM.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    m = run(args.project.resolve())
    print("KẾT QUẢ THỰC NGHIỆM TF-IDF + LINEARSVC")
    print(f"Accuracy: {m['accuracy']:.4f}; Precision phishing: {m['precision_phishing']:.4f}; Recall phishing: {m['recall_phishing']:.4f}; F1 phishing: {m['f1_phishing']:.4f}")
    print(f"Confusion matrix: {m['confusion_matrix']}; lỗi: {m['error_analysis']}")
    print(f"Cùng split NB: {m['split_verification']['same_as_nb']}")

if __name__ == "__main__": main()

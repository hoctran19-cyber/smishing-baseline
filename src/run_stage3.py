#!/usr/bin/env python3
"""Controlled Phase 3 experiments for the Smishing SMS baselines."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import tempfile
import warnings
from pathlib import Path

_cache = Path(tempfile.gettempdir()) / "smishx-stage3-mpl"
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
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, make_scorer, precision_score, recall_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC, SVC

LABELS = {0: "Hợp lệ", 1: "Lừa đảo qua SMS"}
SEED = 42
CV_FOLDS = 5
SCORING = {
    "accuracy": "accuracy",
    "precision_phishing": make_scorer(precision_score, pos_label=1, zero_division=0),
    "recall_phishing": make_scorer(recall_score, pos_label=1, zero_division=0),
    "f1_phishing": make_scorer(f1_score, pos_label=1, zero_division=0),
}
WORD_PARAMS = {"analyzer": "word", "min_df": 1, "max_df": 1.0, "sublinear_tf": True}
REPRESENTATIONS = {
    "word_unigram": {**WORD_PARAMS, "ngram_range": (1, 1)},
    "word_unigram_bigram": {**WORD_PARAMS, "ngram_range": (1, 2)},
    "char_3_5": {"analyzer": "char", "ngram_range": (3, 5), "min_df": 1, "max_df": 1.0, "sublinear_tf": True},
    "char_wb_3_5": {"analyzer": "char_wb", "ngram_range": (3, 5), "min_df": 1, "max_df": 1.0, "sublinear_tf": True},
}


def make_pipeline(representation: str, classifier: str):
    params = REPRESENTATIONS[representation]
    if classifier == "Naive Bayes":
        estimator = MultinomialNB(alpha=1.0, fit_prior=True)
    elif classifier == "LinearSVC":
        estimator = LinearSVC(C=1.0, random_state=42, class_weight=None, max_iter=10000)
    elif classifier == "SVC":
        estimator = SVC(C=1.0, kernel="linear", class_weight=None, random_state=42)
    else:
        raise ValueError(classifier)
    return Pipeline([("tfidf", TfidfVectorizer(**params)), ("classifier", estimator)])


def reconstruct_dataset(project: Path):
    """Reapply and verify the documented Phase 2 cleaning without editing source data."""
    raw_path = project / "data" / "dataset.csv"
    malformed = []
    rows = []
    with raw_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, dialect=csv.excel, strict=True)
        header = next(reader)
        for record_no, row in enumerate(reader, start=2):
            if len(row) != len(header):
                malformed.append({"record": record_no, "observed": len(row), "expected": len(header)})
            else:
                rows.append(row)
    expected_header = ["SMS", "label", "if_URL", "if_phone", "if_email"]
    if header != expected_header:
        raise ValueError(f"Cấu trúc CSV không khớp baseline: {header!r}")
    df = pd.DataFrame(rows, columns=header)
    df["SMS"] = df["SMS"].astype(str)
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["SMS"].str.strip().ne("") & df["label"].ne("")].copy()
    known = {"legitimate", "spam", "smishing", "phishing"}
    extra = sorted(set(df["label"]) - known)
    if extra:
        raise ValueError(f"Nhãn ngoài quy tắc đã biết: {extra}")
    df["_key"] = df["SMS"].str.strip()
    grouped = df.groupby("_key", sort=False)["label"].agg(lambda x: sorted(set(x)))
    conflicts = grouped[grouped.map(len) > 1]
    if len(conflicts):
        raise ValueError(f"Phát hiện {len(conflicts)} nhóm SMS trùng nhưng khác nhãn; dừng để không tự quyết định.")
    duplicates_removed = int(df.duplicated("_key", keep="first").sum())
    unique = df.drop_duplicates("_key", keep="first").drop(columns="_key").copy()
    counts_raw = df["label"].value_counts().to_dict()
    counts_unique = unique["label"].value_counts().to_dict()
    binary = unique[unique["label"].isin(["legitimate", "smishing", "phishing"])].copy()
    binary["target"] = binary["label"].map({"legitimate": 0, "smishing": 1, "phishing": 1})
    binary["source_record"] = binary.index + 2
    binary = binary.reset_index(drop=True)

    nb_dir = project / "results" / "nb"
    cleaned_path = nb_dir / "cleaned_binary_dataset.csv"
    saved = pd.read_csv(cleaned_path)
    if len(binary) != len(saved):
        raise ValueError("Số dòng tái tạo không bằng tập nhị phân baseline NB.")
    if not np.array_equal(binary["SMS"].to_numpy(), saved["nội_dung_SMS"].astype(str).to_numpy()):
        raise ValueError("Thứ tự/nội dung SMS tái tạo khác tập đã làm sạch của baseline NB.")
    if not np.array_equal(binary["target"].astype(int).to_numpy(), saved["nhãn_nhị_phân"].astype(int).to_numpy()):
        raise ValueError("Nhãn tái tạo khác tập đã làm sạch của baseline NB.")
    if not np.array_equal(binary["source_record"].to_numpy(), saved["bản_ghi_nguồn"].astype(int).to_numpy()):
        raise ValueError("Bản ghi nguồn tái tạo khác tập đã làm sạch của baseline NB.")

    nbmeta = json.loads((nb_dir / "metrics.json").read_text(encoding="utf-8"))
    expected = nbmeta["data_processing"]
    observed = {"raw_records": len(rows) + len(malformed), "well_formed_records": len(rows),
                "malformed_records_excluded": len(malformed), "duplicate_rows_removed_same_text_same_label": duplicates_removed,
                "duplicate_label_conflict_groups": len(conflicts), "unique_records_after_dedup": len(unique),
                "unique_spam_records_excluded": int((unique["label"] == "spam").sum()), "binary_records_final": len(binary)}
    for key, value in observed.items():
        if expected.get(key) != value:
            raise ValueError(f"Kiểm tra dữ liệu lệch baseline ở {key}: thực tế={value}, đã lưu={expected.get(key)}")
    audit = {**observed, "missing_sms": 0, "missing_label": 0,
             "raw_label_counts": {k: int(v) for k, v in counts_raw.items()},
             "unique_label_counts": {k: int(v) for k, v in counts_unique.items()},
             "binary_class_counts": {LABELS[i]: int((binary.target == i).sum()) for i in [0, 1]},
             "conflicting_duplicate_groups": [],
             "dataset_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
             "malformed_records": malformed,
             "nb_tfidf": nbmeta["configuration"]["tfidf"],
             "nb_variant": "MultinomialNB",
             "nb_hyperparameters": nbmeta["configuration"]["multinomial_nb"]}
    return binary, audit, nbmeta


def metric_row(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_phishing": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_phishing": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_phishing": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "true_negative": int(cm[0, 0]), "false_positive": int(cm[0, 1]),
        "false_negative": int(cm[1, 0]), "true_positive": int(cm[1, 1]),
        "classification_report": classification_report(y_true, y_pred, labels=[0, 1],
            target_names=[LABELS[0], LABELS[1]], output_dict=True, zero_division=0),
    }


def run(project: Path) -> dict:
    project = project.resolve()
    out = project / "results" / "stage3"
    out.mkdir(parents=True, exist_ok=True)
    binary, audit, nbmeta = reconstruct_dataset(project)
    X = binary["SMS"]
    y = binary["target"].astype(int)
    X_train, X_test, y_train, y_test, train_idx, test_idx = train_test_split(
        X, y, binary.index, test_size=0.20, random_state=SEED, stratify=y)
    test_records = set(binary.loc[test_idx, "source_record"].astype(int))

    # Kiểm tra chéo split từ manifest SVM đã lưu (so tập ID, không phụ thuộc thứ tự hiển thị).
    svm_manifest = pd.read_csv(project / "results" / "svm" / "split_manifest.csv")
    saved_test_records = set(svm_manifest.loc[svm_manifest["tập"] == "kiểm tra", "bản_ghi_nguồn"].astype(int))
    if test_records != saved_test_records:
        raise ValueError("Tập kiểm tra tái tạo không khớp manifest SVM đã lưu.")
    split = {"seed": SEED, "test_size": 0.20, "train_samples": len(train_idx),
             "test_samples": len(test_idx), "train_records": binary.loc[train_idx, "source_record"].astype(int).tolist(),
             "test_records": binary.loc[test_idx, "source_record"].astype(int).tolist(),
             "test_manifest_matches_svm": True,
             "test_class_counts": {LABELS[i]: int((y_test == i).sum()) for i in [0, 1]}}

    nb_saved = json.loads((project / "results" / "nb" / "metrics.json").read_text(encoding="utf-8"))
    svm_saved = json.loads((project / "results" / "svm" / "metrics.json").read_text(encoding="utf-8"))
    fixed_rows = []
    predictions = {}
    estimators = {}
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    for representation, params in REPRESENTATIONS.items():
        for classifier in ["Naive Bayes", "LinearSVC"]:
            name = f"{representation} + {classifier}"
            pipe = make_pipeline(representation, classifier)
            # Mọi vectorizer đều nằm trong Pipeline nên được fit riêng trong từng fold.
            cv_result = cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING,
                                       return_train_score=False, n_jobs=1, error_score="raise")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                pipe.fit(X_train, y_train)
            pred = pipe.predict(X_test)
            measured = metric_row(y_test, pred)
            record = {"experiment": name, "representation": representation,
                      "classifier": classifier, "tfidf": params,
                      "configuration": ("alpha=1.0, fit_prior=True" if classifier == "Naive Bayes"
                         else "C=1.0, class_weight=None, max_iter=10000, random_state=42"),
                      **measured,
                      "cv_mean_accuracy": float(np.mean(cv_result["test_accuracy"])),
                      "cv_mean_precision_phishing": float(np.mean(cv_result["test_precision_phishing"])),
                      "cv_mean_recall_phishing": float(np.mean(cv_result["test_recall_phishing"])),
                      "cv_mean_f1_phishing": float(np.mean(cv_result["test_f1_phishing"])),
                      "cv_std_f1_phishing": float(np.std(cv_result["test_f1_phishing"], ddof=1)),
                      "convergence_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught)}
            fixed_rows.append(record); predictions[name] = np.asarray(pred); estimators[name] = pipe

    # Xác nhận kết quả baseline của Giai đoạn 2 có thể tái lập trên đúng split.
    for name, saved, expected_cm in [
        ("word_unigram_bigram + Naive Bayes", nb_saved, nb_saved["confusion_matrix"]),
        ("word_unigram_bigram + LinearSVC", svm_saved, svm_saved["confusion_matrix"]),
    ]:
        row = next(r for r in fixed_rows if r["experiment"] == name)
        if row["confusion_matrix"] != expected_cm:
            raise ValueError(f"Không tái lập được baseline {name}: {row['confusion_matrix']} != {expected_cm}")
        for key, metric_key in [("accuracy", "accuracy"), ("precision_phishing", "precision_phishing"),
                                ("recall_phishing", "recall_phishing"), ("f1_phishing", "f1_phishing")]:
            if not np.isclose(row[key], saved[metric_key], rtol=0, atol=1e-12):
                raise ValueError(f"Metric {key} của {name} không khớp kết quả Giai đoạn 2.")

    # Tuning chỉ trên train: 5-fold CV, chọn theo F1 phishing; test không tham gia chọn.
    tune_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(**REPRESENTATIONS["word_unigram_bigram"])),
        ("classifier", SVC(random_state=SEED)),
    ])
    grid = {"classifier__C": [0.1, 1.0, 10.0],
            "classifier__kernel": ["linear", "rbf"],
            "classifier__class_weight": [None, "balanced"]}
    search = GridSearchCV(tune_pipe, grid, scoring=SCORING, refit="f1_phishing", cv=cv,
                          n_jobs=1, return_train_score=False, error_score="raise")
    with warnings.catch_warnings(record=True) as caught_grid:
        warnings.simplefilter("always", ConvergenceWarning)
        search.fit(X_train, y_train)
    tuned_pred = search.best_estimator_.predict(X_test)
    tuned_metric = metric_row(y_test, tuned_pred)
    tuned_row = {"experiment": "Tuned SVC — chọn bằng CV train", "representation": "word_unigram_bigram",
                 "classifier": "SVC", "tfidf": REPRESENTATIONS["word_unigram_bigram"],
                 "configuration": {k.replace("classifier__", ""): v for k, v in search.best_params_.items()},
                 **tuned_metric, "cv_mean_f1_phishing": float(search.best_score_),
                 "cv_mean_accuracy": float(search.cv_results_["mean_test_accuracy"][search.best_index_]),
                 "cv_mean_precision_phishing": float(search.cv_results_["mean_test_precision_phishing"][search.best_index_]),
                 "cv_mean_recall_phishing": float(search.cv_results_["mean_test_recall_phishing"][search.best_index_]),
                 "cv_std_f1_phishing": float(search.cv_results_["std_test_f1_phishing"][search.best_index_]),
                 "cv_folds": CV_FOLDS, "selection_metric": "F1 lớp phishing",
                 "convergence_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught_grid)}
    predictions[tuned_row["experiment"]] = np.asarray(tuned_pred)
    estimators[tuned_row["experiment"]] = search.best_estimator_
    tuning_frame = pd.DataFrame(search.cv_results_).sort_values("rank_test_f1_phishing")
    tuning_frame.to_csv(out / "svm_hyperparameter_cv.csv", index=False, encoding="utf-8-sig")

    # Chọn cấu hình cuối theo CV trên train, khóa tiêu chí trước khi đọc test: F1, Recall, Precision.
    candidate_rows = fixed_rows + [tuned_row]
    selected = sorted(candidate_rows,
        key=lambda r:(r.get("cv_mean_f1_phishing", r.get("cv_mean_f1_phishing", 0)),
                      r.get("cv_mean_recall_phishing", -1),
                      r.get("cv_mean_precision_phishing", -1)), reverse=True)[0]
    # GridSearchCV winner carries its CV score as cv_mean_f1_phishing.
    selected_name = selected["experiment"]
    selected_pred = predictions[selected_name]

    results_frame = pd.DataFrame([{k:r[k] for k in ["experiment", "representation", "classifier", "configuration",
            "accuracy", "precision_phishing", "recall_phishing", "f1_phishing", "false_positive", "false_negative",
            "cv_mean_accuracy", "cv_mean_precision_phishing", "cv_mean_recall_phishing", "cv_mean_f1_phishing", "cv_std_f1_phishing"] if k in r}
            for r in fixed_rows + [tuned_row]])
    results_frame.to_csv(out / "comparison_all.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fixed_rows).to_json(out / "experiment_details.json", orient="records", force_ascii=False, indent=2)

    # Error analysis for baseline disagreement and CV-selected configuration.
    base_nb = "word_unigram_bigram + Naive Bayes"
    base_svm = "word_unigram_bigram + LinearSVC"
    actual = y_test.to_numpy()
    nb_pred, svm_pred = predictions[base_nb], predictions[base_svm]
    ids = binary.loc[test_idx, ["source_record", "SMS"]].copy()
    disagreements = ids.copy()
    disagreements["nhãn_thực_tế"] = [LABELS[i] for i in actual]
    disagreements["dự_đoán_Naive_Bayes"] = [LABELS[i] for i in nb_pred]
    disagreements["dự_đoán_SVM"] = [LABELS[i] for i in svm_pred]
    disagreements["NB_đúng"] = nb_pred == actual
    disagreements["SVM_đúng"] = svm_pred == actual
    disagreements["quan_hệ"] = np.select(
        [(nb_pred == svm_pred), ((nb_pred == actual) & (svm_pred != actual)), ((nb_pred != actual) & (svm_pred == actual))],
        ["Cùng dự đoán", "Chỉ NB đúng", "Chỉ SVM đúng"], default="Cả hai sai, dự đoán khác nhau")
    disagreements = disagreements[disagreements["dự_đoán_Naive_Bayes"] != disagreements["dự_đoán_SVM"]]
    disagreements.to_csv(out / "baseline_disagreements.csv", index=False, encoding="utf-8-sig")

    selected_errors = ids.copy()
    selected_errors["nhãn_thực_tế"] = [LABELS[i] for i in actual]
    selected_errors["nhãn_dự_đoán"] = [LABELS[i] for i in selected_pred]
    selected_errors["loại_lỗi"] = np.select([(actual == 0) & (selected_pred == 1),
                                            (actual == 1) & (selected_pred == 0)],
                                           ["Dương tính giả", "Âm tính giả"], default="Dự đoán đúng")
    err = selected_errors[selected_errors["loại_lỗi"] != "Dự đoán đúng"].copy()
    err.to_csv(out / "selected_model_errors.csv", index=False, encoding="utf-8-sig")
    # Các thuộc tính dưới đây được đếm trực tiếp trên văn bản, không xem chúng là nguyên nhân nhân quả.
    def cues(s):
        s = str(s)
        return {"có_URL": bool(__import__("re").search(r"https?://|www\.", s, __import__("re").I)),
                "có_chữ_số": any(ch.isdigit() for ch in s),
                "có_ký_tự_ngoài_ASCII": any(ord(ch) > 127 for ch in s),
                "độ_dài_trên_120": len(s) > 120}
    cue_rows = []
    for label, frame in [("Toàn tập kiểm tra", ids), ("Dự đoán sai", err)]:
        for _, r in frame.iterrows():
            cue_rows.append({"nhóm": label, **cues(r["SMS"]), "loại_lỗi": r.get("loại_lỗi", "Không áp dụng")})
    cue_df = pd.DataFrame(cue_rows)
    cue_summary = cue_df.groupby("nhóm").agg(n=("loại_lỗi", "size"), url=("có_URL", "sum"), digits=("có_chữ_số", "sum"),
        non_ascii=("có_ký_tự_ngoài_ASCII", "sum"), long=("độ_dài_trên_120", "sum")).reset_index()
    cue_summary.to_csv(out / "observed_error_cues.csv", index=False, encoding="utf-8-sig")

    # Lưu từng confusion matrix; một biểu đồ tổng hợp đọc được trong notebook/báo cáo.
    sns.set_theme(style="whitegrid")
    selected_names = [base_nb, base_svm, "word_unigram + Naive Bayes", "word_unigram + LinearSVC",
                      "char_3_5 + Naive Bayes", "char_3_5 + LinearSVC",
                      "char_wb_3_5 + Naive Bayes", "char_wb_3_5 + LinearSVC"]
    fig, axes = plt.subplots(2, 4, figsize=(17, 8))
    for ax, name in zip(axes.flat, selected_names):
        rr = next(r for r in fixed_rows if r["experiment"] == name)
        sns.heatmap(rr["confusion_matrix"], annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Hợp lệ", "Phishing"], yticklabels=["Hợp lệ", "Phishing"])
        ax.set_title(name.replace(" + ", "\n+ ")); ax.set_xlabel("Dự đoán"); ax.set_ylabel("Thực tế")
    fig.tight_layout(); fig.savefig(out / "confusion_matrices.png", dpi=170); plt.close(fig)

    plot_rows = fixed_rows
    chart = pd.DataFrame([{ "Biểu diễn": r["representation"], "Mô hình":r["classifier"],
                            "Precision":r["precision_phishing"], "Recall":r["recall_phishing"], "F1":r["f1_phishing"]}
                           for r in plot_rows])
    chart.to_csv(out / "representation_metrics.csv", index=False, encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, metric, title in zip(axes, ["Precision", "Recall", "F1"], ["Precision phishing", "Recall phishing", "F1 lớp phishing"]):
        pivot=chart.pivot(index="Biểu diễn",columns="Mô hình",values=metric)
        pivot.plot(kind="bar",ax=ax,color=["#4C78A8","#E45756"])
        ax.set_ylim(0,1.05);ax.set_title(title);ax.set_ylabel("Điểm số");ax.set_xlabel("");ax.tick_params(axis="x",rotation=25)
    fig.tight_layout();fig.savefig(out/"representation_comparison.png",dpi=170);plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    tuning_top = tuning_frame.head(12).copy()
    labels = [f"C={r['param_classifier__C']}, {r['param_classifier__kernel']}, {r['param_classifier__class_weight'] or 'None'}" for _,r in tuning_top.iterrows()]
    ax.barh(labels[::-1], tuning_top["mean_test_f1_phishing"].to_numpy()[::-1], color="#72B7B2")
    ax.set_xlim(0,1);ax.set_xlabel("F1 phishing trung bình CV");ax.set_title("Các cấu hình SVC tốt nhất trên train (5-fold CV)")
    fig.tight_layout();fig.savefig(out/"svm_cv_tuning.png",dpi=170);plt.close(fig)

    # Serialize test predictions for auditable, row-level comparisons.
    all_preds = ids.copy(); all_preds["nhãn_thực_tế"]=[LABELS[i] for i in actual]
    for name,pred in predictions.items(): all_preds[name]=[LABELS[i] for i in pred]
    all_preds.to_csv(out/"test_predictions_all.csv",index=False,encoding="utf-8-sig")
    # Persist the selected estimator as an experiment artifact.
    joblib.dump(estimators[selected_name], out/"selected_model.pkl")

    cv_rank = [{"experiment":r["experiment"],"mean_cv_f1_phishing":r.get("cv_mean_f1_phishing",0),
                "mean_cv_recall_phishing":r.get("cv_mean_recall_phishing",0),
                "mean_cv_precision_phishing":r.get("cv_mean_precision_phishing",0)} for r in candidate_rows]
    metadata = {"dataset_audit":audit,"split":split,"cv":{"kind":"StratifiedKFold","folds":CV_FOLDS,"shuffle":True,
        "random_state":SEED,"selection_criterion":"F1 lớp phishing; hòa thì Recall rồi Precision; chỉ CV trên train"},
        "baseline_configurations":{"Naive Bayes":{"variant":"MultinomialNB","tfidf":nbmeta["configuration"]["tfidf"],**nbmeta["configuration"]["multinomial_nb"]},
            "SVM":{"variant":"LinearSVC","tfidf":svm_saved["configuration"]["tfidf"],**svm_saved["configuration"]["linear_svc"]}},
        "svm_grid":{"C":[0.1,1.0,10.0],"kernel":["linear","rbf"],"class_weight":[None,"balanced"],"candidate_count":12,
            "best_params":tuned_row["configuration"],"best_cv_f1_phishing":float(search.best_score_)},
        "cv_ranking":sorted(cv_rank,key=lambda r:(r["mean_cv_f1_phishing"],r["mean_cv_recall_phishing"],r["mean_cv_precision_phishing"]),reverse=True),
        "selected_by_cv":selected_name,"selected_cv_f1_phishing":float(selected.get("cv_mean_f1_phishing",0)),
        "selected_test_metrics":metric_row(y_test,selected_pred),
        "baseline_disagreement_analysis":{"disagreement_count":int(len(disagreements)),
            "nb_only_correct":int((disagreements["quan_hệ"]=="Chỉ NB đúng").sum()),
            "svm_only_correct":int((disagreements["quan_hệ"]=="Chỉ SVM đúng").sum()),
            "both_wrong_different":int((disagreements["quan_hệ"]=="Cả hai sai, dự đoán khác nhau").sum())},
        "selected_error_counts":{"total":len(err),"false_positive":int((err["loại_lỗi"]=="Dương tính giả").sum()),
            "false_negative":int((err["loại_lỗi"]=="Âm tính giả").sum())},
        "software":{"python":platform.python_version(),"scikit_learn":sklearn.__version__,"numpy":np.__version__,"pandas":pd.__version__}}
    (out/"summary.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    write_report(project, fixed_rows, tuned_row, metadata, disagreements, err, cue_summary, audit)
    return {"project":str(project),"results_dir":str(out),"dataset_audit":audit,"split":split,
            "experiments":fixed_rows,"tuned_svc":tuned_row,"selected_by_cv":selected_name,
            "selected_test_metrics":metadata["selected_test_metrics"],"metadata":metadata}


def write_report(project, rows, tuned, meta, disagreements, errors, cues, audit):
    out=project/"results"/"stage3"
    nb=next(r for r in rows if r["experiment"]=="word_unigram_bigram + Naive Bayes")
    svm=next(r for r in rows if r["experiment"]=="word_unigram_bigram + LinearSVC")
    sel=meta["selected_test_metrics"]
    cmp_lines="\n".join(f"| {r['experiment']} | {r['configuration']} | {r['accuracy']:.4f} | {r['precision_phishing']:.4f} | {r['recall_phishing']:.4f} | {r['f1_phishing']:.4f} |" for r in rows+[tuned])
    errs="\n".join(f"- {r['loại_lỗi']}: {str(r['SMS'])[:220]} (bản ghi nguồn {r['source_record']})" for _,r in errors.head(10).iterrows()) or "- Cấu hình được chọn không có lỗi trên tập kiểm tra."
    dis="\n".join(f"- Thực tế {r['nhãn_thực_tế']}; NB: {r['dự_đoán_Naive_Bayes']}; SVM: {r['dự_đoán_SVM']}; {r['quan_hệ']}: {str(r['SMS'])[:180]}" for _,r in disagreements.head(12).iterrows()) or "- Hai baseline không có trường hợp bất đồng."
    top=meta["cv_ranking"][:5]
    ranking="\n".join(f"{i}. {r['experiment']}: F1-CV={r['mean_cv_f1_phishing']:.4f}, Recall-CV={r['mean_cv_recall_phishing']:.4f}" for i,r in enumerate(top,1))
    text=f'''# Giai đoạn 3 — Thực nghiệm và phân tích

## 1. Mục tiêu
Đánh giá lại hai baseline gốc, đo ảnh hưởng của biểu diễn TF-IDF ở cấp từ/ký tự, khảo sát tham số SVM bằng cross-validation trên train và phân tích các bất đồng/lỗi. Lớp dương là phishing (1).

## 2. Kiểm tra dữ liệu và baseline
CSV có {audit['raw_records']} dòng bản ghi, {audit['well_formed_records']} dòng cấu trúc hợp lệ và {audit['malformed_records_excluded']} dòng lỗi cấu trúc; thiếu SMS/nhãn: {audit['missing_sms']}/{audit['missing_label']}. Sau chuẩn hóa nhãn và bỏ trùng nội dung cùng nhãn: bỏ {audit['duplicate_rows_removed_same_text_same_label']} bản ghi trùng, còn {audit['unique_records_after_dedup']}; nhóm trùng khác nhãn: {audit['duplicate_label_conflict_groups']}. Sau bỏ spam: {audit['binary_records_final']} SMS nhị phân, gồm 610 hợp lệ và 253 phishing. SHA-256 dataset: `{audit['dataset_sha256']}`. Dữ liệu tái tạo khớp từng nội dung, nhãn và bản ghi nguồn với tệp đã làm sạch của NB.

Các thông tin “1.191 dòng hợp lệ, 20 dòng lỗi, 27 trùng” không khớp CSV hiện tại và metrics đã lưu; thực nghiệm dùng kết quả kiểm tra thực tế ở trên.

NB là `MultinomialNB(alpha=1.0, fit_prior=True)`. TF-IDF baseline: word analyzer, (1,2), min_df=1, max_df=1.0, sublinear_tf=True. SVM baseline là `LinearSVC(C=1.0, random_state=42, class_weight=None, max_iter=10000)` với cùng TF-IDF. Split phân tầng 80/20, seed 42: {meta['split']['train_samples']} train/{meta['split']['test_samples']} test. Tập test tái tạo khớp danh sách bản ghi của manifest SVM. Kết quả baseline được chạy lại và khớp confusion matrix cùng metrics đã lưu.

## 3. Thiết lập thực nghiệm và kiểm soát leakage
Mọi thí nghiệm dùng cùng train/test cố định. Mọi `TfidfVectorizer` đặt trong `Pipeline`; cross-validation chỉ chạy trên train với `StratifiedKFold(5, shuffle=True, random_state=42)`. Test chỉ dùng để báo cáo cuối, không tham gia lựa chọn tham số. Với các cấu hình cố định, tiêu chí xếp hạng CV đã định trước là F1 phishing; hòa thì Recall rồi Precision. Tuning SVC dùng F1 phishing làm `refit`.

## 4. Các thí nghiệm
- Baselines word-level (1,2): MultinomialNB và LinearSVC, cấu hình gốc.
- Word-level unigram (1,1): cả hai classifier.
- Word-level unigram+bigram (1,2): cả hai classifier, đồng thời tái lập baseline.
- Character-level `char` (3,5) và `char_wb` (3,5): cả hai classifier.
- Tuning SVC trên TF-IDF word (1,2), 5-fold CV: C ∈ {{0.1, 1, 10}}, kernel ∈ {{linear, rbf}}, class_weight ∈ {{None, balanced}}; 12 cấu hình. Tìm kiếm này bổ sung cho baseline LinearSVC.

## 5. Kết quả trên tập test
| Thí nghiệm | Cấu hình classifier | Accuracy | Precision phishing | Recall phishing | F1 phishing |
|---|---|---:|---:|---:|---:|
{cmp_lines}

Baseline NB: CM `{nb['confusion_matrix']}`, FN={nb['false_negative']}. Baseline LinearSVC: CM `{svm['confusion_matrix']}`, FN={svm['false_negative']}. SVC tốt nhất theo CV chọn `{tuned['configuration']}`, CV F1={tuned['cv_mean_f1_phishing']:.4f}; test metrics của mô hình này ở bảng trên. Cấu hình cuối chọn hoàn toàn bằng CV train là **{meta['selected_by_cv']}**; trên test Accuracy={sel['accuracy']:.4f}, Precision={sel['precision_phishing']:.4f}, Recall={sel['recall_phishing']:.4f}, F1={sel['f1_phishing']:.4f}, FN={meta['selected_error_counts']['false_negative']}.

## 6. Phân tích so sánh và bất đồng
Hai baseline gốc bất đồng trên {meta['baseline_disagreement_analysis']['disagreement_count']} trong {meta['split']['test_samples']} SMS. Trong các bất đồng, NB đúng/SVM sai: {meta['baseline_disagreement_analysis']['nb_only_correct']}; SVM đúng/NB sai: {meta['baseline_disagreement_analysis']['svm_only_correct']}; cả hai sai nhưng dự đoán khác nhau: {meta['baseline_disagreement_analysis']['both_wrong_different']}.

Ví dụ trích từ test:
{dis}

Recall và FN cần ưu tiên vì phishing là lớp dương. Baseline NB: Recall {nb['recall_phishing']:.4f}, FN {nb['false_negative']}; LinearSVC: Recall {svm['recall_phishing']:.4f}, FN {svm['false_negative']}. Chênh lệch trên test là Recall {svm['recall_phishing']-nb['recall_phishing']:+.4f} và FN {svm['false_negative']-nb['false_negative']:+d} khi so SVM với NB. Kết luận này chỉ áp dụng cho split hiện tại.

## 7. Lỗi và các đặc điểm quan sát
Cấu hình chọn bằng CV có {meta['selected_error_counts']['total']} lỗi: {meta['selected_error_counts']['false_positive']} FP và {meta['selected_error_counts']['false_negative']} FN. Các SMS thực tế được lưu ở `results/stage3/selected_model_errors.csv`; đặc điểm đếm được (URL, chữ số, ký tự ngoài ASCII, độ dài >120) nằm ở `observed_error_cues.csv`. Đây chỉ là sự hiện diện của thuộc tính trong tập lỗi và toàn tập test, không chứng minh thuộc tính gây ra lỗi.

Ví dụ lỗi của cấu hình được chọn:
{errs}

## 8. Insight có bằng chứng
1. **Recall khác nhau giữa hai baseline trên cùng test**: NB bắt đúng {nb['true_positive']}/{nb['true_positive']+nb['false_negative']} phishing (FN={nb['false_negative']}); LinearSVC bắt đúng {svm['true_positive']}/{svm['true_positive']+svm['false_negative']} (FN={svm['false_negative']}). Điều này cho thấy lựa chọn mô hình làm thay đổi số tin lừa đảo bị bỏ sót trong split này; cần đánh giá chi phí FP/FN trước triển khai.
2. **Ảnh hưởng biểu diễn**: bảng và biểu đồ so sánh chứa kết quả word unigram, word unigram+bigram, char và char_wb cho cả hai classifier. Chỉ coi bigram/ký tự là cải thiện nếu F1/Recall test và train-CV cùng hỗ trợ; test không dùng để chọn cấu hình. Bằng chứng số nằm trong CSV/JSON đi kèm notebook.
3. **Lựa chọn theo CV**: 5 cấu hình có F1 CV cao nhất:
{ranking}

## 9. Hạn chế
Test chỉ có 173 SMS (51 phishing); các ước lượng Recall/F1 có độ bất định đáng kể. Một split đơn lẻ không thể đại diện cho thay đổi thời gian, chiến dịch hoặc nguồn dữ liệu. Tuning dùng 5-fold CV trên train nhưng nhiều cấu hình vẫn có thể overfit vào CV. Char n-gram và SVC RBF tăng chi phí/tính phức tạp; kết quả không khẳng định mô hình production. Đặc trưng cue chỉ là thống kê mô tả, không phải phân tích nhân quả.

## 10. Kết luận
Thực nghiệm tái lập đúng hai baseline cũ, thêm thí nghiệm representation và CV tuning không chạm test. Cấu hình nên ưu tiên tiếp tục nghiên cứu được chọn bằng F1 phishing CV, nhưng chưa thể tuyên bố mô hình tối ưu tổng quát từ một dataset/split. Để triển khai thực tế cần tập test ngoài thời gian, đánh giá bất định và xem xét chi phí của bỏ sót phishing so với cảnh báo nhầm.

## Tệp đầu ra
- Notebook: `notebooks/Stage_3_Experimentation_Analysis.ipynb`.
- Metrics/CSV/JSON/biểu đồ: `results/stage3/`.
- Script tái lập: `src/run_stage3.py`.
'''
    (project/"Stage_3_Experimental_Report.md").write_text(text,encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,default=Path(__file__).resolve().parents[1])
    args=p.parse_args()
    result=run(args.project)
    sel=result["selected_test_metrics"]
    print("GIAI ĐOẠN 3 HOÀN TẤT")
    print("Audit:", {k:result['dataset_audit'][k] for k in ['raw_records','well_formed_records','malformed_records_excluded','duplicate_rows_removed_same_text_same_label','binary_records_final']})
    print("Split test:", result["split"]["test_samples"], "manifest matches:",result["split"]["test_manifest_matches_svm"])
    print("Baseline NB:",next((r['accuracy'],r['precision_phishing'],r['recall_phishing'],r['f1_phishing'],r['false_negative']) for r in result['experiments'] if r['experiment']=='word_unigram_bigram + Naive Bayes'))
    print("Baseline SVM:",next((r['accuracy'],r['precision_phishing'],r['recall_phishing'],r['f1_phishing'],r['false_negative']) for r in result['experiments'] if r['experiment']=='word_unigram_bigram + LinearSVC'))
    print("Selected by train CV:",result['selected_by_cv'],"test:",sel)
    print("Output:",result['results_dir'])

if __name__=="__main__": main()

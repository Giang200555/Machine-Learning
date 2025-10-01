"""
Huấn luyện mô hình phát hiện tin giả với TF-IDF + Logistic Regression.
Các bước:
1) Đọc & hợp nhất dữ liệu từ data/fake.csv và data/real.csv
2) EDA cơ bản: thống kê, biểu đồ phân phối nhãn, histogram độ dài văn bản, top subject
3) Tiền xử lý (gộp title+text -> content, làm sạch, tách từ, bỏ stopwords)
4) Vector hoá TF-IDF (ngram 1-2, max_features=20000, min_df=5, max_df=0.9)
5) Pipeline: TF-IDF + LogisticRegression(class_weight='balanced') với GridSearchCV
6) Đánh giá: Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC
7) Lưu model tốt nhất: models/logreg_tfidf_pipeline.joblib, lưu dữ liệu sạch
"""

from __future__ import annotations

import os
import warnings
from typing import Tuple, Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
    RocCurveDisplay,
    classification_report,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline

from preprocessing import preprocess_to_string, preprocess_text

warnings.filterwarnings("ignore", category=UserWarning)

# Đường dẫn
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR = MODELS_DIR

FAKE_PATH = os.path.join(DATA_DIR, "fake.csv")
REAL_PATH = os.path.join(DATA_DIR, "real.csv")
PROCESSED_CSV = os.path.join(PROCESSED_DIR, "news_clean.csv")
MODEL_PATH = os.path.join(MODELS_DIR, "logreg_tfidf_pipeline.joblib")


def ensure_dirs() -> None:
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)


def detect_encoding(path: str, n_bytes: int = 100_000) -> Optional[str]:
    """
    Cố gắng phát hiện encoding bằng chardet (nếu cài).
    Trả về encoding nếu phát hiện được (với confidence đủ cao), ngược lại None.
    """
    try:
        import chardet  # type: ignore
    except Exception:
        return None

    try:
        with open(path, "rb") as f:
            raw = f.read(n_bytes)
        result = chardet.detect(raw)
        enc = result.get("encoding")
        conf = result.get("confidence", 0)
        if enc and conf >= 0.5:
            return enc
        # nếu confidence thấp, vẫn trả về None để dùng fallback list
        return None
    except Exception:
        return None


def try_read_csv_with_fallback(path: str) -> pd.DataFrame:
    """
    Thử đọc file CSV với nhiều lựa chọn encoding/fallback.
    Trả về DataFrame nếu thành công, hoặc raise lỗi cuối cùng nếu không đọc được.
    """
    # Danh sách encoding thử — đặt utf-8 đầu tiên
    candidates = ["utf-8", "utf-8-sig", "cp1252", "ISO-8859-1"]
    detected = detect_encoding(path)
    if detected:
        # ưu tiên encoding phát hiện được
        candidates = [detected] + [e for e in candidates if e != detected]

    last_exc = None
    for enc in candidates:
        try:
            # low_memory=False giúp tránh lỗi tokenize trong 1 số file lớn
            df = pd.read_csv(path, encoding=enc, low_memory=False)
            print(f"[I] Đọc file '{os.path.basename(path)}' bằng encoding: {enc}")
            return df
        except UnicodeDecodeError as e:
            last_exc = e
            print(f"[W] UnicodeDecodeError với encoding={enc}: {e}. Thử encoding khác...")
        except Exception as e:
            # lưu lỗi và thử tiếp
            last_exc = e
            print(f"[W] Lỗi khi đọc với encoding={enc}: {type(e).__name__}: {e}. Thử encoding khác...")

    # Nếu chưa đọc được, thử đọc với errors='replace' (bỏ/replace byte lạ)
    try:
        print("[I] Thử đọc với encoding='utf-8' và errors='replace' (bỏ ký tự lạ)...")
        df = pd.read_csv(path, encoding="utf-8", low_memory=False, on_bad_lines="warn")
        return df
    except Exception:
        pass

    # Thử finally với engine python và errors replace
    try:
        with open(path, "rb") as f:
            raw = f.read()
        # decode replace -> str, rồi load bằng pandas.read_csv từ StringIO
        text = raw.decode("utf-8", errors="replace")
        from io import StringIO

        df = pd.read_csv(StringIO(text))
        print("[I] Đã đọc file bằng chế độ decode replace.")
        return df
    except Exception as e:
        print("[E] Không thể đọc file CSV sau mọi cố gắng.")
        raise last_exc if last_exc is not None else e


def read_and_merge() -> pd.DataFrame:
    """Đọc fake.csv (label=0) và real.csv (label=1), loại bỏ thiếu title/text, xáo trộn."""
    fake = try_read_csv_with_fallback(FAKE_PATH)
    real = try_read_csv_with_fallback(REAL_PATH)

    fake["label"] = 0
    real["label"] = 1

    df = pd.concat([fake, real], ignore_index=True)

    # Một số file CSV do lưu bằng Excel có thể chứa BOM hay khoảng trắng lạ trong header
    df.columns = [c.strip() for c in df.columns]

    # Nếu file dùng các tên cột khác, cố gắng map một số tên phổ biến
    # Ví dụ: 'headline' -> 'title', 'content' -> 'text'
    col_map = {}
    if "headline" in df.columns and "title" not in df.columns:
        col_map["headline"] = "title"
    if "content" in df.columns and "text" not in df.columns:
        col_map["content"] = "text"
    if col_map:
        df = df.rename(columns=col_map)

    # Loại bỏ các bản ghi thiếu 2 trường title hoặc text
    required_cols = ["title", "text"]
    existing_required = [c for c in required_cols if c in df.columns]
    if len(existing_required) < len(required_cols):
        missing = set(required_cols) - set(existing_required)
        raise ValueError(f"File CSV thiếu cột bắt buộc: {missing}")

    df = df.dropna(subset=["title", "text"]).copy()

    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return df


def eda(df: pd.DataFrame) -> None:
    """In thống kê và vẽ biểu đồ cơ bản."""
    print("Số lượng bản ghi:", len(df))
    print("Số lượng tin giả (label=0):", (df["label"] == 0).sum())
    print("Số lượng tin thật (label=1):", (df["label"] == 1).sum())

    plt.figure(figsize=(5, 4))
    sns.countplot(x="label", hue="label", data=df, palette="viridis", legend=False)
    plt.title("Phân phối nhãn (0=fake, 1=real)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "label_distribution.png"))
    plt.close()

    text_lengths = df["text"].astype(str).apply(lambda s: len(s.split()))
    print("Độ dài trung bình của text (số từ):", text_lengths.mean())

    plt.figure(figsize=(6, 4))
    sns.histplot(text_lengths, bins=50, kde=False)
    plt.title("Histogram độ dài văn bản (số từ)")
    plt.xlabel("Số từ")
    plt.ylabel("Số bài")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "text_length_hist.png"))
    plt.close()

    if "subject" in df.columns:
        top_subjects = df["subject"].astype(str).value_counts().head(10)
        print("Top 10 subject phổ biến:\n", top_subjects)


def custom_tokenizer(s):
    return preprocess_text(s)


def build_pipeline() -> Pipeline:
    tfidf = TfidfVectorizer(
        tokenizer=custom_tokenizer,
        token_pattern=None,
        ngram_range=(1, 2),
        max_features=20000,
        min_df=5,
        max_df=0.9,
        lowercase=False,
    )

    clf = LogisticRegression(
        class_weight="balanced",
        max_iter=5000,
    )

    pipe = Pipeline(
        [
            ("tfidf", tfidf),
            ("clf", clf),
        ]
    )
    return pipe


def train_and_evaluate(df: pd.DataFrame):
    df = df.copy()
    df["content"] = (df["title"].astype(str) + " \n " + df["text"].astype(str)).str.strip()

    df_processed = df.copy()
    df_processed["content_clean"] = df_processed["content"].astype(str).apply(preprocess_to_string)
    ensure_dirs()
    df_processed.to_csv(PROCESSED_CSV, index=False)

    X = df["content"].astype(str).values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    pipe = build_pipeline()

    param_grid = {
        "clf__C": [0.01, 0.1, 1, 10],
        "clf__solver": ["liblinear", "saga"],
    }

    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="f1",
        cv=5,
        n_jobs=-1,
        verbose=1,
    )

    grid.fit(X_train, y_train)

    best_model: Pipeline = grid.best_estimator_

    print("Best params:", grid.best_params_)

    y_pred = best_model.predict(X_test)
    # một số classifier không có predict_proba (không phải trường hợp này) nhưng vẫn an toàn
    try:
        y_proba = best_model.predict_proba(X_test)[:, 1]
    except Exception:
        # fallback: dùng decision_function và chuẩn hoá
        try:
            scores = best_model.decision_function(X_test)
            # chuẩn hoá vào [0,1]
            y_proba = (scores - scores.min()) / (scores.max() - scores.min())
        except Exception:
            y_proba = np.zeros_like(y_test, dtype=float)

    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="binary")
    roc_auc = roc_auc_score(y_test, y_proba) if y_proba.sum() > 0 else float("nan")

    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print("\nClassification report:\n", classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrix.png"))
    plt.close()

    try:
        RocCurveDisplay.from_predictions(y_test, y_proba)
        plt.title("ROC Curve")
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "roc_curve.png"))
        plt.close()
    except Exception:
        print("[W] Không thể vẽ ROC curve (có thể y_proba không hợp lệ).")

    tfidf: TfidfVectorizer = best_model.named_steps["tfidf"]
    clf: LogisticRegression = best_model.named_steps["clf"]

    feature_names = np.array(tfidf.get_feature_names_out())
    coef = clf.coef_[0]

    top_pos_idx = np.argsort(coef)[-20:][::-1]
    top_neg_idx = np.argsort(coef)[:20]

    top_real = list(zip(feature_names[top_pos_idx], coef[top_pos_idx]))
    top_fake = list(zip(feature_names[top_neg_idx], coef[top_neg_idx]))

    print("Top 20 từ quan trọng cho REAL (label=1):")
    for w, c in top_real:
        print(f"  {w}: {c:.4f}")
    print("Top 20 từ quan trọng cho FAKE (label=0):")
    for w, c in top_fake:
        print(f"  {w}: {c:.4f}")

    metrics = {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc) if not np.isnan(roc_auc) else None,
        "best_params": grid.best_params_,
    }

    return best_model, metrics


def save_model(model: Pipeline) -> None:
    ensure_dirs()
    joblib.dump(model, MODEL_PATH)
    print(f"Đã lưu mô hình vào: {MODEL_PATH}")


def main() -> None:
    ensure_dirs()
    df = read_and_merge()
    eda(df)
    model, _ = train_and_evaluate(df)
    save_model(model)


if __name__ == "__main__":
    main()

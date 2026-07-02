"""
model.py — Training, evaluasi, dan prediksi model ML
SVM · Random Forest · Naive Bayes  +  TF-IDF
"""

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
)
from sklearn.preprocessing import LabelEncoder

from preprocessing import preprocess_dataframe

# ─── Path model ──────────────────────────────────────────────────────────────
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

TFIDF_PATH = os.path.join(MODELS_DIR, "tfidf.pkl")
MODEL_PATHS = {
    "SVM":           os.path.join(MODELS_DIR, "model_svm.pkl"),
    "Random Forest": os.path.join(MODELS_DIR, "model_random_forest.pkl"),
    "Naive Bayes":   os.path.join(MODELS_DIR, "model_naive_bayes.pkl"),
}

# ─── Definisi model ───────────────────────────────────────────────────────────
def _build_models():
    return {
        "SVM": LinearSVC(
            C=1.0, max_iter=2000, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced",
            random_state=42, n_jobs=-1
        ),
        "Naive Bayes": MultinomialNB(alpha=1.0),
    }


# ─── Training ─────────────────────────────────────────────────────────────────
def train_models(df: pd.DataFrame,
                 text_col: str = "Text",
                 label_col: str = "label",
                 test_size: float = 0.2) -> dict:
    """
    Latih SVM, Random Forest, dan Naive Bayes.

    Returns dict berisi hasil evaluasi tiap model:
    {
      "SVM": {
         "accuracy", "precision", "recall", "f1",
         "report", "cm", "y_test", "y_pred", "labels"
      }, ...
    }
    """
    # Preprocessing
    df = preprocess_dataframe(df, text_col)
    df = df[df["text_clean"].str.strip() != ""]
    df = df[df[label_col].notna()]

    X = df["text_clean"].values
    y = df[label_col].values

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    # TF-IDF
    tfidf = TfidfVectorizer(max_features=10_000, ngram_range=(1, 2),
                            sublinear_tf=True)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf  = tfidf.transform(X_test)

    # Simpan TF-IDF
    joblib.dump(tfidf, TFIDF_PATH)

    labels = sorted(df[label_col].unique().tolist())
    results = {}
    models  = _build_models()

    for name, clf in models.items():
        if name == "Naive Bayes":
            # Naive Bayes butuh nilai non-negatif (TF-IDF sudah aman)
            clf.fit(X_train_tfidf, y_train)
            y_pred = clf.predict(X_test_tfidf)
        else:
            clf.fit(X_train_tfidf, y_train)
            y_pred = clf.predict(X_test_tfidf)

        # Simpan model
        joblib.dump(clf, MODEL_PATHS[name])

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        rep  = classification_report(y_test, y_pred, zero_division=0)
        cm   = confusion_matrix(y_test, y_pred, labels=labels)

        results[name] = {
            "accuracy":  round(acc,  4),
            "precision": round(prec, 4),
            "recall":    round(rec,  4),
            "f1":        round(f1,   4),
            "report":    rep,
            "cm":        cm,
            "y_test":    y_test,
            "y_pred":    y_pred,
            "labels":    labels,
        }

    return results


def best_model_name(results: dict) -> str:
    """Kembalikan nama model dengan f1-score tertinggi."""
    return max(results, key=lambda k: results[k]["f1"])


# ─── Prediksi ─────────────────────────────────────────────────────────────────
def load_tfidf():
    if os.path.exists(TFIDF_PATH):
        return joblib.load(TFIDF_PATH)
    return None


def load_model(name: str):
    path = MODEL_PATHS.get(name)
    if path and os.path.exists(path):
        return joblib.load(path)
    return None


def models_trained() -> bool:
    return (
        os.path.exists(TFIDF_PATH) and
        all(os.path.exists(p) for p in MODEL_PATHS.values())
    )


def predict_text(text: str, model_name: str = None) -> dict:
    """
    Prediksi sentimen untuk satu teks.
    Jika model_name None, pakai model pertama yang tersedia.
    """
    from preprocessing import preprocess, preprocess_with_steps

    tfidf = load_tfidf()
    if tfidf is None:
        return {"error": "Model belum dilatih. Latih model terlebih dahulu."}

    # Pilih model
    if model_name is None:
        for n in MODEL_PATHS:
            if os.path.exists(MODEL_PATHS[n]):
                model_name = n
                break

    clf = load_model(model_name)
    if clf is None:
        return {"error": f"Model {model_name} tidak ditemukan."}

    steps      = preprocess_with_steps(text)
    clean_text = steps["Hasil Akhir"]

    if not clean_text.strip():
        return {"error": "Teks tidak valid setelah preprocessing."}

    X_vec  = tfidf.transform([clean_text])
    pred   = clf.predict(X_vec)[0]

    # Probabilitas (tidak semua model support)
    proba = None
    if hasattr(clf, "predict_proba"):
        try:
            proba_arr = clf.predict_proba(X_vec)[0]
            proba = dict(zip(clf.classes_, [round(float(p), 4) for p in proba_arr]))
        except Exception:
            proba = None

    return {
        "teks_asli":      text,
        "teks_bersih":    clean_text,
        "langkah":        steps,
        "model":          model_name,
        "prediksi":       pred,
        "probabilitas":   proba,
    }

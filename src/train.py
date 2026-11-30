"""Training pipeline. Run:  python -m src.train
Trains 4 classifiers on the same TF-IDF features, saves Logistic Regression
as the production model (it is explainable) and stores all metrics as JSON.
"""
import json
import time
from datetime import datetime

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src import config
from src.data_loader import load_dataset
from src.preprocess import clean_text

PRIMARY = "Logistic Regression"


def _scores(y_true, y_pred):
    kw = dict(average="weighted", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, **kw)),
        "recall": float(recall_score(y_true, y_pred, **kw)),
        "f1": float(f1_score(y_true, y_pred, **kw)),
    }


def train() -> dict:
    df, info = load_dataset()
    df["clean"] = df["text"].map(clean_text)

    X_tr, X_te, y_tr, y_te = train_test_split(
        df["clean"], df["label"], test_size=config.TEST_SIZE,
        stratify=df["label"], random_state=config.RANDOM_STATE)

    vec = TfidfVectorizer(max_features=config.MAX_FEATURES, ngram_range=(1, 2),
                          stop_words="english", sublinear_tf=True, min_df=2)
    Xtr, Xte = vec.fit_transform(X_tr), vec.transform(X_te)

    models = {
        PRIMARY: LogisticRegression(max_iter=1000, C=2.0),
        "Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC(),
        "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=-1,
                                                random_state=config.RANDOM_STATE),
    }
    comparison, fitted = {}, {}
    for name, clf in models.items():
        t0 = time.time()
        clf.fit(Xtr, y_tr)
        comparison[name] = {**_scores(y_te, clf.predict(Xte)),
                            "train_seconds": round(time.time() - t0, 2)}
        fitted[name] = clf

    lr = fitted[PRIMARY]
    pred = lr.predict(Xte)
    proba = lr.predict_proba(Xte)[:, 1]
    fpr, tpr, _ = roc_curve(y_te, proba)
    step = max(1, len(fpr) // 200)

    names = np.array(vec.get_feature_names_out())
    order = np.argsort(lr.coef_[0])
    metrics = {
        "model_name": PRIMARY,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "dataset": info["name"], "is_demo": info["is_demo"],
        "n_total": int(len(df)), "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
        "class_counts": {"FAKE": int((df.label == 0).sum()), "REAL": int((df.label == 1).sum())},
        **_scores(y_te, pred),
        "auc": float(roc_auc_score(y_te, proba)),
        "confusion_matrix": confusion_matrix(y_te, pred, labels=[0, 1]).tolist(),
        "roc": {"fpr": fpr[::step].tolist(), "tpr": tpr[::step].tolist()},
        "comparison": comparison,
        "top_fake_words": [[str(names[i]), float(lr.coef_[0][i])] for i in order[:15]],
        "top_real_words": [[str(names[i]), float(lr.coef_[0][i])] for i in order[::-1][:15]],
    }

    config.MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"vectorizer": vec, "model": lr}, config.MODEL_PATH)
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return metrics


def load_metrics():
    if config.METRICS_PATH.exists():
        return json.loads(config.METRICS_PATH.read_text())
    return None


if __name__ == "__main__":
    m = train()
    print(f"Dataset : {m['dataset']} ({m['n_total']} articles)")
    for name, s in m["comparison"].items():
        print(f"{name:20s} acc={s['accuracy']:.4f}  f1={s['f1']:.4f}")
    print("Saved model to", config.MODEL_PATH)

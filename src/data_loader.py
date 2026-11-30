"""Loads the dataset. Priority:
1. data/True.csv + data/Fake.csv      (Kaggle 'Fake and Real News' / ISOT)
2. data/news.csv with columns text,label
3. data/sample_data.csv               (small demo set shipped with the project)
"""
import pandas as pd
from src import config

_FAKE = {"0", "fake", "false", "f"}
_REAL = {"1", "real", "true", "t"}


def _norm_label(v):
    s = str(v).strip().lower()
    if s in _FAKE:
        return 0
    if s in _REAL:
        return 1
    return None


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    df = df[["text", "label"]].dropna()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 20].drop_duplicates(subset="text")
    return df.reset_index(drop=True)


def load_dataset():
    """Returns (DataFrame[text,label], info dict)."""
    d = config.DATA_DIR
    if (d / "True.csv").exists() and (d / "Fake.csv").exists():
        real = pd.read_csv(d / "True.csv")
        fake = pd.read_csv(d / "Fake.csv")
        for part, lab in ((real, 1), (fake, 0)):
            if "title" in part:
                part["text"] = part["title"].fillna("") + ". " + part["text"].fillna("")
            part["label"] = lab
        df = _finish(pd.concat([real, fake], ignore_index=True))
        return df, {"name": "Fake and Real News (True.csv + Fake.csv)", "is_demo": False}

    if (d / "news.csv").exists():
        df = pd.read_csv(d / "news.csv")
        df["label"] = df["label"].map(_norm_label)
        df = df.dropna(subset=["label"])
        df["label"] = df["label"].astype(int)
        return _finish(df), {"name": "Custom dataset (news.csv)", "is_demo": False}

    df = pd.read_csv(config.SAMPLE_PATH)
    return _finish(df), {"name": "Built-in SAMPLE (demo only)", "is_demo": True}

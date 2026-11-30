"""Tiny CSV-based verification history."""
from datetime import datetime
import pandas as pd
from src import config

COLUMNS = ["time", "input_type", "source", "verdict", "evidence", "claims_checked", "tone", "words"]


def add(input_type: str, source: str, v: dict):
    row = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "input_type": input_type,
        "source": (source or "").replace("\n", " ")[:90],
        "verdict": v["verdict"],
        "evidence": v["level"],
        "claims_checked": len(v["claims"]),
        "tone": v["sentiment"],
        "words": v["words"],
    }
    df = pd.DataFrame([row], columns=COLUMNS)
    df.to_csv(config.HISTORY_PATH, mode="a", header=not config.HISTORY_PATH.exists(), index=False)


def load() -> pd.DataFrame:
    if config.HISTORY_PATH.exists():
        return pd.read_csv(config.HISTORY_PATH).iloc[::-1].reset_index(drop=True)
    return pd.DataFrame(columns=COLUMNS)


def clear():
    if config.HISTORY_PATH.exists():
        config.HISTORY_PATH.unlink()

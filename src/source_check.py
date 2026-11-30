"""Source credibility lookup. Edit data/source_credibility.csv to add your own domains."""
from urllib.parse import urlparse
import pandas as pd
from src import config


def rate(url: str) -> dict:
    host = urlparse(url).netloc.lower().split(":")[0]
    host = host[4:] if host.startswith("www.") else host
    if not host or not config.SOURCE_PATH.exists():
        return {"domain": host, "rating": "unknown", "note": ""}
    df = pd.read_csv(config.SOURCE_PATH)
    for _, r in df.iterrows():
        d = str(r["domain"]).lower()
        if host == d or host.endswith("." + d):
            return {"domain": host, "rating": r["rating"], "note": r["note"]}
    return {"domain": host, "rating": "unknown", "note": "Not in the credibility list. Judge it yourself."}

"""Optional: look the claim up in published fact-checks (Google Fact Check Tools API).
Free API key: https://developers.google.com/fact-check/tools/api  ->  set env var FACTCHECK_API_KEY
"""
import os
import re
import requests

URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"


def enabled() -> bool:
    return bool(os.environ.get("FACTCHECK_API_KEY"))


def search(text: str, max_results: int = 5):
    """Returns a list of {claim, publisher, rating, url}, or None if unavailable."""
    key = os.environ.get("FACTCHECK_API_KEY")
    if not key:
        return None
    first = re.split(r"(?<=[.!?])\s+", text.strip())[0][:200]
    try:
        r = requests.get(URL, params={"query": first, "key": key, "languageCode": "en",
                                      "pageSize": max_results}, timeout=10)
        r.raise_for_status()
    except Exception:
        return None
    out = []
    for c in r.json().get("claims", []):
        for rev in c.get("claimReview", [])[:1]:
            out.append({"claim": c.get("text", ""), "publisher": rev.get("publisher", {}).get("name", ""),
                        "rating": rev.get("textualRating", ""), "url": rev.get("url", "")})
    return out

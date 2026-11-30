"""Step 2: collect evidence for a claim from independent sources.

Providers (each fails safely on its own):
  factcheck  - Google Fact Check Tools API (needs FACTCHECK_API_KEY, free)
  kb         - local curated facts in data/knowledge_base.csv
  wikipedia  - Wikipedia search API (no key)
  news       - recent news via DuckDuckGo (no key), weighted by source credibility
"""
import re
import requests
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from src import config, factcheck, source_check
from src.extract import HEADERS

WIKI = "https://en.wikipedia.org/w/api.php"
_kb = {"df": None, "vec": None, "mat": None}


def keywords(claim: str, n: int = 10) -> str:
    toks = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", claim)
    return " ".join([t for t in toks if t.lower() not in ENGLISH_STOP_WORDS][:n])


def _item(kind, title, text, url, trust, publisher="", rating=""):
    return {"kind": kind, "title": title, "text": text, "url": url, "trust": trust,
            "publisher": publisher, "rating": rating}


# ---------------------------------------------------------------- providers
def from_factcheck(claim):
    found = factcheck.search(claim) if factcheck.enabled() else []
    if found is None:
        raise RuntimeError("Fact Check API unreachable")
    return [_item("factcheck", f["publisher"] or "Fact-check", f["claim"], f["url"],
                  config.TRUST["factcheck"], f["publisher"], f["rating"]) for f in found]


def from_kb(claim):
    if not config.USE_KB or not config.KB_PATH.exists():
        return []
    if _kb["df"] is None:
        df = pd.read_csv(config.KB_PATH)
        vec = TfidfVectorizer(stop_words="english")
        _kb.update(df=df, vec=vec, mat=vec.fit_transform(df["fact"]))
    sims = linear_kernel(_kb["vec"].transform([claim]), _kb["mat"]).ravel()
    out = []
    for i in sims.argsort()[::-1][:2]:
        if sims[i] >= config.KB_MIN_SIM:
            r = _kb["df"].iloc[i]
            out.append(_item("kb", "Curated fact base", r["fact"], r.get("source", ""), config.TRUST["kb"]))
    return out


def from_wikipedia(claim, k=3):
    r = requests.get(WIKI, params={"action": "query", "list": "search", "srsearch": keywords(claim, 8),
                                   "format": "json", "srlimit": k}, headers=HEADERS, timeout=10)
    r.raise_for_status()
    hits = r.json().get("query", {}).get("search", [])
    if not hits:
        return []
    ids = "|".join(str(h["pageid"]) for h in hits)
    r2 = requests.get(WIKI, params={"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1,
                                    "pageids": ids, "format": "json", "exlimit": k}, headers=HEADERS, timeout=10)
    r2.raise_for_status()
    pages = r2.json().get("query", {}).get("pages", {})
    return [_item("wikipedia", p.get("title", ""), (p.get("extract") or "")[:1800],
                  f"https://en.wikipedia.org/?curid={pid}", config.TRUST["wikipedia"], "Wikipedia")
            for pid, p in pages.items() if p.get("extract")]


def from_news(claim, k=8):
    try:
        from ddgs import DDGS
    except ImportError:
        from duckduckgo_search import DDGS
    res = DDGS().news(keywords(claim, 12), max_results=k) or []
    out = []
    for r in res:
        rating = source_check.rate(r.get("url", ""))["rating"]
        if rating in ("fake", "satire"):
            continue  # never use known fabricated/satire sites as evidence
        trust = config.TRUST["news_trusted"] if rating == "trusted" else config.TRUST["news_unknown"]
        out.append(_item("news", r.get("title", ""), f"{r.get('title', '')}. {r.get('body', '')}",
                         r.get("url", ""), trust, r.get("source", ""), rating))
    return out


def related_links(query: str, k: int = 6):
    """News links about the same topic, shown to the user as proof. Never raises."""
    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS
        res = DDGS().news(keywords(query, 12), max_results=k + 4) or []
    except Exception:
        return []
    out, seen = [], set()
    for r in res:
        url = r.get("url", "")
        info = source_check.rate(url)
        if not url or info["domain"] in seen or info["rating"] in ("fake", "satire"):
            continue
        seen.add(info["domain"])
        out.append({"title": r.get("title", "") or url, "url": url, "domain": info["domain"],
                    "source": r.get("source", "") or info["domain"], "trusted": info["rating"] == "trusted"})
    out.sort(key=lambda x: not x["trusted"])
    return out[:k]


def news_context(query: str, k: int = 8):
    """Free internet news search (no key). Returns [{title, body, url, source}] for the AI to read."""
    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS
        res = DDGS().news(keywords(query, 14), max_results=k) or []
    except Exception:
        return []
    out = []
    for r in res:
        if source_check.rate(r.get("url", ""))["rating"] in ("fake", "satire"):
            continue
        out.append({"title": r.get("title", ""), "body": r.get("body", ""), "url": r.get("url", ""),
                    "source": r.get("source", "")})
    return out


PROVIDERS = {"factcheck": from_factcheck, "kb": from_kb, "wikipedia": from_wikipedia, "news": from_news}


def gather(claim: str):
    """Returns (evidence items, list of provider errors)."""
    items, errors = [], []
    for name, fn in PROVIDERS.items():
        try:
            items += fn(claim)
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}")
    return items, errors

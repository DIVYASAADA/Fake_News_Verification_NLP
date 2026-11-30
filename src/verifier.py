"""Evidence-first fact verification. Sentiment and writing style never decide truth.

A claim is labelled supported/refuted only when evidence is relevant and sufficiently
strong. Multiple articles from the same publisher count as one independent source.
"""
import re
from urllib.parse import urlparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src import claims as claims_mod, config, evidence, llm_judge, predict

_clf = None
_nli_override = None


class NLIUnavailable(Exception):
    pass


def set_nli(fn):
    global _nli_override
    _nli_override = fn


def nli_status():
    if _nli_override:
        return "ready (test)"
    import importlib.util   # cheap check: do not import torch just to draw the sidebar
    ok = importlib.util.find_spec("transformers") and importlib.util.find_spec("torch")
    return "installed" if ok else "not installed"


def _load():
    global _clf
    if _clf is None:
        try:
            from transformers import pipeline
            _clf = pipeline("text-classification", model=config.NLI_MODEL, top_k=None, device=-1)
        except Exception as e:
            raise NLIUnavailable(
                f"Could not load verification model ({type(e).__name__}). Install transformers and torch; "
                f"the first run needs internet to download {config.NLI_MODEL}."
            )
    return _clf


def nli(pairs):
    if _nli_override:
        return _nli_override(pairs)
    clf = _load()
    inputs = [{"text": p[:700], "text_pair": h} for p, h in pairs]
    try:
        out = clf(inputs, top_k=None, truncation=True, max_length=256, batch_size=8)
    except TypeError:
        out = clf(inputs, top_k=None)
    result = []
    for scores in out:
        d = {s["label"].lower(): s["score"] for s in scores}
        result.append({
            "entail": next((v for k, v in d.items() if k.startswith("entail")), 0.0),
            "contra": next((v for k, v in d.items() if k.startswith("contra")), 0.0)
        })
    return result


_FALSE = ("false", "fake", "incorrect", "misleading", "pants on fire", "hoax", "untrue",
          "not true", "fabricated", "scam", "wrong", "inaccurate", "baseless", "debunked")
_MIXED = ("mixture", "half", "partly", "partially", "unproven", "needs context",
          "outdated", "unverified", "miscaptioned")
_TRUE = ("true", "correct", "accurate", "mostly true", "verified", "legit")


def rating_stance(rating):
    r = str(rating).lower()
    if any(k in r for k in _MIXED):
        return "neutral"
    if any(k in r for k in _FALSE):
        return "refute"
    if any(k in r for k in _TRUE):
        return "support"
    return "neutral"


def _tokens(s):
    return {t for t in re.findall(r"[a-z0-9]+", s.lower())
            if t not in ENGLISH_STOP_WORDS and len(t) > 2}


def coverage(sentence, claim):
    """Share of the claim's meaningful words that also appear in the sentence (0..1)."""
    ct = _tokens(claim)
    return len(ct & _tokens(sentence)) / len(ct) if ct else 0.0


def best_sentences(text, claim, n=3):
    """Evidence sentences that are actually about the claim (not merely sharing 2 words)."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) >= 4]
    ranked = sorted(((coverage(s, claim), s) for s in sents), key=lambda x: -x[0])
    return [s for cov, s in ranked[:n] if cov >= config.REL_MIN]


_NOT_ENTITY = {"monday","tuesday","wednesday","thursday","friday","saturday","sunday",
               "january","february","march","april","may","june","july","august",
               "september","october","november","december","officials","according"}


def grounded(sentence, claim, numbers=True):
    low = sentence.lower()
    nums = re.findall(r"\d[\d,\.]*", claim)
    if numbers and any(n.strip(",.") not in low for n in nums):
        return False
    words = claim.split()
    names = [re.sub(r"\W", "", w).lower() for w in words[1:] if w[:1].isupper()]
    names = [n for n in names if len(n) > 2 and n not in _NOT_ENTITY]
    return not names or sum(n in low for n in names) / len(names) >= config.GROUND_MIN


def _publisher_key(item):
    url = str(item.get("url", ""))
    host = urlparse(url).netloc.lower().split(":")[0]
    if host.startswith("www."):
        host = host[4:]
    return host or str(item.get("publisher") or item.get("title") or item.get("kind")).lower()


def verify_claim(claim):
    items, errors = evidence.gather(claim)
    pairs, owners = [], []
    for item in items:
        item.update(stance="neutral", prob=0.0, snippet=item["text"][:220])
        if item["kind"] == "factcheck":
            # A fact-check only counts if it is about THIS claim, not just a loosely related one.
            related = coverage(item["text"], claim) >= config.REL_MIN
            item["stance"] = rating_stance(item.get("rating", "")) if related else "neutral"
            item["prob"] = 1.0 if item["stance"] != "neutral" else 0.0
            item["snippet"] = f"Fact-check rating: {item.get('rating', 'not stated')} — {item['text'][:160]}"
        else:
            for sentence in best_sentences(item["text"], claim):
                pairs.append((sentence, claim))
                owners.append((item, sentence))
    if pairs:
        try:
            nli_results = nli(pairs)
        except NLIUnavailable:
            nli_results = None          # offline model not installed: skip it, never crash the page
        for (item, sentence), result in zip(owners, nli_results or []):
            ent, con = result["entail"], result["contra"]
            if ent >= config.NLI_MIN_PROB and ent > con and grounded(sentence, claim):
                if ent > item["prob"]:
                    item.update(stance="support", prob=ent, snippet=sentence)
            elif (con >= config.NLI_REFUTE_PROB and con > ent and item["stance"] != "support"
                  and grounded(sentence, claim, numbers=False)):   # a contradiction must be about the same subject
                if con > item["prob"]:
                    item.update(stance="refute", prob=con, snippet=sentence)

    # Collapse repeated reporting by the same publisher; do not count syndication as corroboration.
    unique = {}
    for item in items:
        if item["stance"] in ("support", "refute"):
            key = (item["stance"], _publisher_key(item))
            if key not in unique or item["trust"] * item["prob"] > unique[key]["trust"] * unique[key]["prob"]:
                unique[key] = item
    support_items = [x for (stance, _), x in unique.items() if stance == "support"]
    refute_items = [x for (stance, _), x in unique.items() if stance == "refute"]
    sup = sum(x["trust"] * x["prob"] for x in support_items)
    ref = sum(x["trust"] * x["prob"] for x in refute_items)

    # A single independent fact-check or curated reference may be enough; ordinary news
    # coverage requires corroboration by two distinct publishers.
    def enough(rows, weight):
        special = any(x["kind"] in ("factcheck", "kb") for x in rows)
        return weight >= config.DECIDE_MIN and (special or len({_publisher_key(x) for x in rows}) >= 2)

    has_sup, has_ref = enough(support_items, sup), enough(refute_items, ref)
    if has_sup and has_ref:
        verdict = "DISPUTED"
    elif has_ref:
        verdict = "REFUTED"
    elif has_sup:
        verdict = "SUPPORTED"
    else:
        verdict = "UNVERIFIED"

    items.sort(key=lambda x: (x["stance"] == "neutral", -x["trust"] * x["prob"]))
    return {"claim": claim, "verdict": verdict, "support": sup, "refute": ref,
            "evidence": items, "errors": errors,
            "support_sources": len({_publisher_key(x) for x in support_items}),
            "refute_sources": len({_publisher_key(x) for x in refute_items})}


def final_decision(evidence_verdict, counts, total, style, meta, why):
    """Always returns REAL or FAKE. Claim evidence dominates; when it is inconclusive the
    source/channel reputation and (weakly) the writing style break the tie."""
    if evidence_verdict == "LIKELY FAKE":
        return "FAKE", why, "evidence"
    if evidence_verdict == "LIKELY REAL":
        return "REAL", why, "evidence"
    score, reasons = 0.0, []
    score += 2.0 * (counts["SUPPORTED"] - counts["REFUTED"] - counts["DISPUTED"] * 0.5)
    if counts["SUPPORTED"] or counts["REFUTED"]:
        reasons.append(f"{counts['SUPPORTED']} claim(s) supported, {counts['REFUTED']} contradicted")
    rating = (meta.get("source_rating") or {}).get("rating")
    channel = (meta.get("channel") or "").lower()
    if rating == "trusted" or any(c in channel for c in config.TRUSTED_CHANNELS):
        score += 2.0
        reasons.append("published by an established news source")
    elif rating in ("fake", "satire"):
        score -= 3.0
        reasons.append("published by a known fabricated/satire source")
    if style:
        score += (style["prob_real"] - 0.5) * 1.0
        if abs(style["prob_real"] - 0.5) > 0.25:
            reasons.append("writing style looks " + ("like real news" if style["prob_real"] > 0.5 else "sensational"))
    verdict = "FAKE" if score < 0 else "REAL"
    if not reasons:
        reasons.append("no contradicting evidence was found")
    return verdict, ("Judged from: " + "; ".join(reasons) + "."), "indirect"


def proof_links(text, meta, ai=None):
    """AI sources first, then a news search on the video title / opening text."""
    links, seen = [], set()
    for src in (ai or {}).get("sources", []):
        links.append({"title": src["title"], "url": src["url"], "source": "AI search", "trusted": False})
        seen.add(src["url"])
    query = (meta or {}).get("title") or text[:250]
    for item in evidence.related_links(query):
        if item["url"] not in seen:
            links.append(item)
    return links


def verify_text(text, input_type="Text", meta=None, progress=lambda m: None):
    ai, ai_error = None, None
    if llm_judge.enabled():
        progress("Step 1/2 · The AI is searching the internet about this content…")
        ai = llm_judge.judge(text, meta)
        if ai and "error" in ai:
            ai_error, ai = ai["error"], None
    if ai:
        tone, tone_score = predict.sentiment(text)
        level = "High" if ai["confidence"] >= 80 else "Medium" if ai["confidence"] >= 55 else "Low"
        return {"verdict": ai["verdict"], "why": ai["reason"], "level": level, "counts": {},
                "claims": [], "notes": [], "style": None, "evidence_verdict": None, "basis": "ai", "ai": ai,
                "links": proof_links(text, meta, ai),
                "source": (meta or {}).get("source_rating") or {},
                "sentiment": tone, "sentiment_score": tone_score, "words": len(text.split())}

    progress("Step 1/3 · Extracting checkable factual claims…")
    found = claims_mod.extract_claims(text, config.MAX_CLAIMS)
    results, notes = [], []
    if not found:
        notes.append("No checkable factual claims were extracted. Try a longer transcript or article containing specific events, names, dates or figures.")
    for i, claim in enumerate(found, 1):
        progress(f"Step 2/3 · Searching independent evidence for claim {i}/{len(found)}…")
        results.append(verify_claim(claim["text"]))

    counts = {k: sum(r["verdict"] == k for r in results)
              for k in ("SUPPORTED", "REFUTED", "DISPUTED", "UNVERIFIED")}
    total = len(results)
    decided = counts["SUPPORTED"] + counts["REFUTED"] + counts["DISPUTED"]
    refuted = counts["REFUTED"]
    if refuted >= config.FAKE_MIN_CLAIMS and refuted > counts["SUPPORTED"] and refuted * 2 >= max(decided, 1):
        verdict = "LIKELY FAKE"
        why = f"{refuted} of {total} extracted claim(s) were contradicted by relevant evidence."
    elif refuted or counts["DISPUTED"]:
        verdict = "MIXED"
        why = (f"{refuted + counts['DISPUTED']} claim(s) were contradicted or disputed, but not enough to call the "
               "whole content fake. Open the red claims below and check the evidence yourself.")
    elif counts["SUPPORTED"] and counts["SUPPORTED"] >= max(1, (total + 1) // 2):
        verdict = "LIKELY REAL"
        why = f"{counts['SUPPORTED']} of {total} extracted claim(s) were supported by corroborating evidence."
    else:
        verdict = "UNVERIFIED"
        why = "There is not enough independent evidence to confirm or reject the claims. This is not the same as fake."
    if results and all(r["errors"] for r in results):
        notes.append("One or more evidence providers could not be reached. Check your internet connection and try again.")
    level = "High" if decided >= 2 else "Medium" if decided == 1 else "Low"

    style = predict.predict(text, input_type) if predict.model_ready() else None
    evidence_verdict = verdict
    verdict, why, basis = final_decision(verdict, counts, total, style, meta or {}, why)
    if ai_error:
        notes.append("The AI check was unavailable (" + ai_error[:160] + "), so a backup method was used.")
    elif not llm_judge.enabled():
        notes.append("AI web-search judge is OFF (no GEMINI_API_KEY). Using the offline evidence check only; "
                     "add a key to .env for internet-wide checking.")
    tone, tone_score = predict.sentiment(text)
    return {"verdict": verdict, "why": why, "level": level, "counts": counts,
            "claims": results, "notes": notes, "style": style,
            "evidence_verdict": evidence_verdict, "basis": basis, "ai": None,
            "links": proof_links(text, meta),
            "source": (meta or {}).get("source_rating") or {},
            "sentiment": tone, "sentiment_score": tone_score, "words": len(text.split())}

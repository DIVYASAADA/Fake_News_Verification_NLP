"""Prediction + explanation + sentiment, with evidence gating.

A verdict (FAKE / REAL) is only given when the model has real evidence.
Otherwise the result is UNCERTAIN and the reasons are listed.
"""
import re
import joblib
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from src import config
from src.preprocess import clean_text, clean_transcript, word_count

_bundle = None
_vader = None
SPOKEN_TYPES = {"YouTube link", "Video"}


def model_ready() -> bool:
    return config.MODEL_PATH.exists()


def reset_cache():
    global _bundle
    _bundle = None


def _load():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(config.MODEL_PATH)
    return _bundle


def sentiment(text: str):
    """Returns (label, compound score in [-1, 1])."""
    global _vader
    if _vader is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        _vader = SentimentIntensityAnalyzer()
    score = _vader.polarity_scores(text[:5000])["compound"]
    label = "Positive" if score >= 0.05 else "Negative" if score <= -0.05 else "Neutral"
    return label, float(score)


def _coverage(clean: str, vocab: dict) -> float:
    """Share of meaningful (non-stop-word) words that the model has seen in training."""
    toks = [t for t in clean.split() if len(t) > 2 and t not in ENGLISH_STOP_WORDS]
    return (sum(t in vocab for t in toks) / len(toks)) if toks else 0.0


def predict(text: str, input_type: str = "Text") -> dict:
    b = _load()
    vec, clf = b["vectorizer"], b["model"]
    spoken = input_type in SPOKEN_TYPES
    analysed = clean_transcript(text) if spoken else text
    clean = clean_text(analysed)

    X = vec.transform([clean])
    p_real = float(clf.predict_proba(X)[0, 1])
    p_fake = 1 - p_real
    side = "REAL" if p_real >= 0.5 else "FAKE"
    confidence = max(p_real, p_fake)

    # Per-term contribution = tf-idf value * model coefficient
    names = vec.get_feature_names_out()
    row = X.tocoo()
    contrib = {str(names[j]): float(v * clf.coef_[0][j]) for j, v in zip(row.col, row.data)}
    fake_terms = {t: w for t, w in contrib.items() if w < 0}
    real_terms = {t: w for t, w in contrib.items() if w > 0}
    ev_fake, ev_real = -sum(fake_terms.values()), sum(real_terms.values())

    coverage = _coverage(clean, vec.vocabulary_)
    strict = config.SPOKEN_STRICTNESS if spoken else 1.0
    n_side = len(fake_terms) if side == "FAKE" else len(real_terms)
    ev_side = ev_fake if side == "FAKE" else ev_real

    reasons = []
    if coverage < config.MIN_COVERAGE:
        reasons.append(f"Only {coverage:.0%} of the meaningful words are known to the model "
                       f"(needs at least {config.MIN_COVERAGE:.0%}). The text is written very differently "
                       "from the news articles it was trained on.")
    if n_side < config.MIN_TERMS or ev_side < config.MIN_EVIDENCE * strict:
        reasons.append(f"Too little evidence for {side}: {n_side} supporting word(s), "
                       f"strength {ev_side:.2f} (needs {config.MIN_TERMS}+ words and "
                       f"{config.MIN_EVIDENCE * strict:.2f}).")
    if confidence < config.UNCERTAIN_BELOW:
        reasons.append(f"Confidence {confidence:.0%} is below {config.UNCERTAIN_BELOW:.0%}.")

    sent_label, sent_score = sentiment(analysed)
    ranked = sorted(contrib.items(), key=lambda kv: kv[1])
    return {
        "label": "UNCERTAIN" if reasons else side,
        "raw_label": side,
        "reasons": reasons,
        "spoken": spoken,
        "coverage": coverage,
        "evidence_fake": ev_fake, "evidence_real": ev_real,
        "n_fake_terms": len(fake_terms), "n_real_terms": len(real_terms),
        "confidence": confidence,
        "prob_real": p_real, "prob_fake": p_fake,
        "sentiment": sent_label, "sentiment_score": sent_score,
        "words": word_count(text),
        "top_fake": [(t, w) for t, w in ranked if w < 0][:10],
        "top_real": [(t, w) for t, w in ranked[::-1] if w > 0][:10],
        "contrib": contrib,
    }


def highlight_html(text: str, contrib: dict) -> str:
    """Wrap words in coloured spans: red pushes to FAKE, green pushes to REAL."""
    def repl(m):
        w = m.group(0)
        c = contrib.get(w.lower())
        if c is None:
            return w
        strength = min(abs(c) / 0.25, 1.0) * 0.55 + 0.15
        colour = f"rgba(46,204,113,{strength:.2f})" if c > 0 else f"rgba(255,75,75,{strength:.2f})"
        return f'<span style="background:{colour};padding:1px 3px;border-radius:4px">{w}</span>'
    safe = text.replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"[A-Za-z0-9']+", repl, safe).replace("\n", "<br>")

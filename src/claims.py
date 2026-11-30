"""Step 1: find the checkable factual claims inside a text."""
import re

_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“‘])")
_VERBS = re.compile(r"\b(said|says|announced|confirmed|reported|declared|claimed|stated|revealed|signed|approved|"
                    r"banned|launched|arrested|killed|died|dies|won|lost|rose|fell|increased|decreased|"
                    r"according to|was|were|is|are|has|have|had|will|became|landed|cures?|causes?|contains?)\b", re.I)
_OPINION = re.compile(r"\b(i think|i believe|in my opinion|we should|you should|subscribe|click here|share this|"
                      r"like and|don't miss|follow us|watch till|comment below)\b", re.I)
_MONTH = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b", re.I)


def split_sentences(text: str):
    text = re.sub(r"\s+", " ", text).strip()
    sents = [s.strip() for s in _SPLIT.split(text) if s.strip()]
    # captions often have no punctuation: fall back to ~25-word windows
    if len(sents) <= 2 and len(text.split()) > 60:
        w = text.split()
        sents = [" ".join(w[i:i + 25]) for i in range(0, len(w), 25)]
    return sents


def score_claim(s: str) -> int:
    words = s.split()
    if not 6 <= len(words) <= 45 or s.endswith("?") or _OPINION.search(s):
        return 0
    score = 0
    # A concrete factual predicate is the main signal; do not require numbers
    # or capitalised words, since many real claims contain neither.
    if _VERBS.search(s):
        score += 2
    if re.search(r"\d", s):
        score += 2
    score += min(2, sum(1 for w in words[1:] if w[:1].isupper() and not w.isupper()))
    if _MONTH.search(s):
        score += 1
    return score


def extract_claims(text: str, max_claims: int = 4):
    """Returns the most check-worthy sentences, in their original order."""
    scored = [(score_claim(s), i, s) for i, s in enumerate(split_sentences(text))]
    scored = [x for x in scored if x[0] >= 2]
    top = sorted(scored, key=lambda x: (-x[0], x[1]))[:max_claims]
    return [{"text": s, "score": sc} for sc, _, s in sorted(top, key=lambda x: x[1])]

"""Text cleaning used for BOTH training and prediction (must stay identical)."""
import re

# Real-news datasets often start with "CITY (Reuters) - ". The model would just
# learn the word "reuters" (data leakage), so we strip that prefix.
_AGENCY_PREFIX = re.compile(r"^.{0,80}?\((reuters|ap|afp)\)\s*[-–—]\s*", re.I)
_URL = re.compile(r"http\S+|www\.\S+")
_HTML = re.compile(r"<.*?>")
_NON_WORD = re.compile(r"[^a-z0-9\s']")
_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = str(text)
    text = _AGENCY_PREFIX.sub("", text)
    text = _URL.sub(" ", text)
    text = _HTML.sub(" ", text)
    text = text.lower()
    text = _NON_WORD.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def word_count(text: str) -> int:
    return len(str(text).split())


_BRACKETS = re.compile(r"\[[^\]]*\]|\([^)]*\)|>>")
_FILLER = re.compile(r"\b(um+|uh+|erm|you know|i mean)\b", re.I)


def clean_transcript(text: str) -> str:
    """Remove caption noise like [Music] and filler words from spoken text."""
    text = _BRACKETS.sub(" ", str(text))
    text = _FILLER.sub(" ", text)
    return _SPACES.sub(" ", text).strip()

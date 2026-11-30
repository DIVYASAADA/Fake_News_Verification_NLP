"""Turn any input (link, YouTube, image, PDF, video) into plain text."""
import re
from urllib.parse import urlparse, parse_qs

import requests

HEADERS = {"User-Agent": "Mozilla/5.0 (FakeNewsDetector academic project)"}


class ExtractError(Exception):
    """Friendly error shown to the user."""


def is_url(s: str) -> bool:
    return bool(re.match(r"^\s*https?://\S+\s*$", s or ""))


def is_youtube(url: str) -> bool:
    host = urlparse(url).netloc.lower()
    return "youtube.com" in host or "youtu.be" in host


def from_url(url: str) -> str:
    from bs4 import BeautifulSoup
    try:
        r = requests.get(url.strip(), headers=HEADERS, timeout=15)
        r.raise_for_status()
    except Exception as e:
        raise ExtractError(f"Could not open the link: {e}")
    soup = BeautifulSoup(r.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()
    node = soup.find("article") or soup
    paras = [p.get_text(" ", strip=True) for p in node.find_all("p")]
    text = " ".join(p for p in paras if len(p.split()) > 4)
    title = soup.title.get_text(strip=True) if soup.title else ""
    text = f"{title}. {text}".strip()
    if len(text.split()) < 30:
        raise ExtractError("Not enough readable text on that page (it may be paywalled or JavaScript-only). Paste the text instead.")
    return text


def _youtube_id(url: str):
    u = urlparse(url)
    if "youtu.be" in u.netloc:
        return u.path.strip("/")
    if u.path.startswith(("/shorts/", "/embed/")):
        return u.path.split("/")[2]
    return parse_qs(u.query).get("v", [None])[0]


def _json3_to_text(data: dict) -> str:
    """Convert YouTube's json3 caption format to plain text."""
    out = []
    for ev in data.get("events", []):
        out.append("".join(seg.get("utf8", "") for seg in ev.get("segs", []) or []))
    return re.sub(r"\s+", " ", " ".join(out)).strip()


def _youtube_ytdlp(url: str) -> str:
    """Fallback: read (auto-generated) captions through yt-dlp."""
    import yt_dlp
    opts = {"skip_download": True, "quiet": True, "no_warnings": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
    pools = [info.get("subtitles") or {}, info.get("automatic_captions") or {}]
    for pool in pools:
        langs = sorted(pool, key=lambda k: (not k.startswith("en"), k))  # English first
        for lang in langs:
            fmt = next((f for f in pool[lang] if f.get("ext") == "json3"), None)
            if fmt:
                r = requests.get(fmt["url"], headers=HEADERS, timeout=15)
                r.raise_for_status()
                text = _json3_to_text(r.json())
                if text:
                    return text
    raise ValueError("no captions found")


def from_youtube(url: str) -> str:
    vid = _youtube_id(url)
    if not vid:
        raise ExtractError("That does not look like a valid YouTube link.")
    errors = []
    # Method 1: transcript API
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        try:  # newer versions of the library
            parts = YouTubeTranscriptApi().fetch(vid)
            return " ".join(getattr(p, "text", None) or p["text"] for p in parts)
        except AttributeError:  # older versions
            parts = YouTubeTranscriptApi.get_transcript(vid)
            return " ".join(p["text"] for p in parts)
    except Exception as e:
        errors.append(type(e).__name__)
    # Method 2: yt-dlp
    try:
        return _youtube_ytdlp(url)
    except Exception as e:
        errors.append(type(e).__name__)

    blocked = any(n in ("IpBlocked", "RequestBlocked") for n in errors)
    why = ("YouTube is blocking transcript requests from this internet connection "
           "(common with VPNs, college/shared Wi-Fi or hotspots)." if blocked
           else "Could not get captions for this video (it may have none, or the network failed).")
    raise ExtractError(why + " Go to the Video tab and use the 'Paste transcript' box instead "
                       "(YouTube: open the video, tap ... > Show transcript, copy the text), "
                       "or upload the video/audio file.")


def from_image(file) -> str:
    try:
        import pytesseract
        from PIL import Image
        text = pytesseract.image_to_string(Image.open(file))
    except ImportError:
        raise ExtractError("OCR libraries missing. Run: pip install pytesseract Pillow")
    except Exception as e:
        if "tesseract" in str(e).lower():
            raise ExtractError("Tesseract OCR is not installed on this computer. See README (Windows: install from UB-Mannheim; Linux: apt install tesseract-ocr).")
        raise ExtractError(f"Could not read the image: {e}")
    if len(text.split()) < 5:
        raise ExtractError("Could not find readable text in the image. Try a sharper, higher-resolution picture.")
    return text


def from_pdf(file) -> str:
    from pypdf import PdfReader
    try:
        reader = PdfReader(file)
        text = " ".join((page.extract_text() or "") for page in reader.pages)
    except Exception as e:
        raise ExtractError(f"Could not read the PDF: {e}")
    if len(text.split()) < 20:
        raise ExtractError("No selectable text in this PDF (it may be a scanned image). Convert pages to images and use the Image tab.")
    return text


def from_video_file(path: str) -> str:
    try:
        import whisper
    except ImportError:
        raise ExtractError("Uploaded-video transcription needs OpenAI Whisper: pip install openai-whisper (and ffmpeg). Or use a YouTube link / paste the transcript.")
    model = whisper.load_model("base")
    return model.transcribe(path)["text"]


def youtube_meta(url: str) -> dict:
    """Title and channel name via YouTube's public oEmbed endpoint."""
    try:
        r = requests.get("https://www.youtube.com/oembed", params={"url": url, "format": "json"},
                         headers=HEADERS, timeout=10)
        r.raise_for_status()
        j = r.json()
        return {"title": j.get("title", ""), "channel": j.get("author_name", "")}
    except Exception:
        return {"title": "", "channel": ""}

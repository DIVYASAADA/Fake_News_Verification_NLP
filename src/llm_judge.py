"""AI judge: an LLM with live web search reads the content, searches the internet and decides.

Free option: GEMINI_API_KEY (Google AI Studio, Google Search grounding).
Optional:    ANTHROPIC_API_KEY (Claude with web search; paid).
Put the key in .env. Returns None when no key so the app can fall back to the offline pipeline.
"""
import json
import os
import re

from src import config

PROMPT = """You are a careful fact-checking analyst. Today's date is {today}.

Below is content (a news article, or a transcript of a video) that a user wants verified.
{context}

Search the web (use several searches, prefer reputable and primary sources such as news agencies,
official statements and fact-checkers) and decide whether the MAIN factual claims of this content are
true as reported. Judge the actual events, not the writing style. Old or unrelated stories re-used with a
false caption count as FAKE. If reputable outlets report the same event, it is REAL.

CONTENT:
\"\"\"
{text}
\"\"\"

Answer with ONLY a JSON object, no other text:
{{"verdict": "REAL" or "FAKE", "confidence": integer 0-100,
  "reason": "2-3 sentences explaining what you found",
  "key_claims": [{{"claim": "...", "finding": "TRUE|FALSE|MISLEADING|UNCONFIRMED", "note": "one short line"}}]}}
You must choose REAL or FAKE: pick the more likely one and lower the confidence if unsure."""


def enabled() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
                or os.environ.get("ANTHROPIC_API_KEY"))


def provider() -> str:
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return "Gemini (free)"
    return "Claude" if os.environ.get("ANTHROPIC_API_KEY") else "off"


def _prompt(text, meta):
    from datetime import date
    ctx = ""
    if meta.get("title"):
        ctx += f"Video title: {meta['title']}. "
    if meta.get("channel"):
        ctx += f"Channel: {meta['channel']}. "
    return PROMPT.format(today=date.today().isoformat(), context=ctx, text=text[:12000])


def _parse(answer, sources):
    m = re.search(r"\{.*\}", answer, re.S)
    try:
        data = json.loads(m.group(0))
        verdict = str(data["verdict"]).upper()
        if verdict not in ("REAL", "FAKE"):
            raise ValueError
    except Exception:
        return {"error": "The AI answer could not be understood. Try again."}
    return {"verdict": verdict, "confidence": int(data.get("confidence", 50)),
            "reason": data.get("reason", ""), "key_claims": data.get("key_claims", []),
            "sources": [{"title": t, "url": u} for u, t in list(sources.items())[:8]]}


def _is_quota_or_missing(e):
    t = str(e)
    return any(k in t for k in ("429", "RESOURCE_EXHAUSTED", "quota", "404", "NOT_FOUND", "not found", "503", "UNAVAILABLE"))


def _search_context(text, meta):
    """Our own free web search, used when Google-Search grounding is not available on the free key."""
    from src import evidence
    query = (meta or {}).get("title") or text[:250]
    items = evidence.news_context(query)
    if not items:
        return "", {}
    lines = [f"[{i}] {x['source']}: {x['title']} - {x['body'][:300]}" for i, x in enumerate(items, 1)]
    ctx = ("\n\nWEB SEARCH RESULTS (a news search done just now; base your decision mainly on these and on "
           "reputable sources):\n" + "\n".join(lines))
    return ctx, {x["url"]: x["title"] or x["url"] for x in items if x["url"]}


_models_cache = []


def _candidate_models(client):
    """Ask Google which models THIS key can use (names change often), cheapest/most generous first."""
    if _models_cache:
        return _models_cache
    found = []
    try:
        for m in client.models.list():
            name = (getattr(m, "name", "") or "").replace("models/", "")
            acts = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
            low = name.lower()
            if "flash" in low and ("generateContent" in acts or not acts) and not any(
                    x in low for x in ("image", "tts", "live", "audio", "embedding", "robotics", "computer", "native")):
                found.append(name)
    except Exception:
        pass
    # stable before preview/experimental; "lite" models usually have the most generous free quota
    found.sort(key=lambda n: (("preview" in n or "exp" in n), "lite" not in n, n))
    env = os.environ.get("LLM_MODEL")
    models = ([env] if env else []) + [n for n in found if n != env]
    if not models:
        models = ["gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-3.6-flash"]
    _models_cache.extend(models[:6])
    return _models_cache


def _gemini(prompt, text="", meta=None):
    import time
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return {"error": "Install the AI package: pip install google-genai"}
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    try:
        client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=45000))
    except Exception:
        client = genai.Client(api_key=key)
    models = _candidate_models(client)
    ctx, ctx_sources = _search_context(text, meta)
    plain = types.GenerateContentConfig()
    grounded = types.GenerateContentConfig(tools=[types.Tool(google_search=types.GoogleSearch())])
    # 1) our own free news search + Gemini reads it (works on free keys)   2) Gemini's own Google Search
    attempts = ([("plain", ctx)] if ctx else []) + [("grounded", "")]
    errors, start = [], time.time()
    for mode, extra in attempts:
        for model in models:
            if time.time() - start > 100:
                break
            try:
                resp = client.models.generate_content(model=model, contents=prompt + extra,
                                                      config=grounded if mode == "grounded" else plain)
                sources = dict(ctx_sources) if mode == "plain" else {}
                if mode == "grounded":
                    try:
                        for ch in resp.candidates[0].grounding_metadata.grounding_chunks or []:
                            if ch.web and ch.web.uri:
                                sources[ch.web.uri] = ch.web.title or ch.web.uri
                    except Exception:
                        pass
                out = _parse(resp.text or "", sources)
                if "error" not in out:
                    return out
                errors.append(f"{model}: unreadable answer")
            except Exception as e:
                errors.append(f"{model} ({mode}): {str(e)[:90]}")
    return {"error": "Gemini could not answer. Models tried: " + " | ".join(errors[-4:])}


def _claude(prompt):
    try:
        import anthropic
    except ImportError:
        return {"error": "Install the AI package: pip install anthropic"}
    try:
        resp = anthropic.Anthropic().messages.create(
            model=os.environ.get("LLM_MODEL", "claude-sonnet-5-5"), max_tokens=2000,
            tools=[{"type": "web_search_20250305", "name": "web_search", "max_uses": config.LLM_MAX_SEARCHES}],
            messages=[{"role": "user", "content": prompt}])
    except Exception as e:
        return {"error": f"AI judge failed: {type(e).__name__}: {str(e)[:200]}"}
    answer, sources = "", {}
    for block in resp.content:
        if block.type == "text":
            answer += block.text
            for c in (getattr(block, "citations", None) or []):
                if getattr(c, "url", None):
                    sources[c.url] = getattr(c, "title", "") or c.url
        elif block.type == "web_search_tool_result" and isinstance(block.content, list):
            for r in block.content:
                if getattr(r, "url", None):
                    sources.setdefault(r.url, getattr(r, "title", "") or r.url)
    return _parse(answer, sources)


def judge(text: str, meta: dict = None):
    """Returns {verdict, confidence, reason, key_claims, sources} or {"error": msg}; None if no key."""
    if not enabled():
        return None
    prompt = _prompt(text, meta or {})
    return _gemini(prompt, text, meta) if provider().startswith("Gemini") else _claude(prompt)

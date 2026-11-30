"""Shared UI helpers: page setup, styling, sidebar, result card."""
import plotly.graph_objects as go
import streamlit as st

from src import config, factcheck, history, predict, verifier
from src.train import load_metrics, train

COLORS = {"REAL": "#2ecc71", "FAKE": "#ff4b4b", "UNCERTAIN": "#f1c40f",
          "LIKELY REAL": "#2ecc71", "LIKELY FAKE": "#ff4b4b", "MIXED": "#f39c12", "UNVERIFIED": "#95a5a6",
          "UNVERIFIED · SUSPICIOUS STYLE": "#e67e22", "SATIRE": "#9b59b6"}
ICONS = {"REAL": "✅", "FAKE": "🚫", "UNCERTAIN": "⚠️", "LIKELY REAL": "✅", "LIKELY FAKE": "🚫", "MIXED": "⚖️",
         "UNVERIFIED": "❔", "UNVERIFIED · SUSPICIOUS STYLE": "❔", "SATIRE": "🎭"}
CLAIM_STYLE = {"SUPPORTED": ("✅", "#2ecc71"), "REFUTED": ("🚫", "#ff4b4b"),
               "DISPUTED": ("⚖️", "#f39c12"), "UNVERIFIED": ("❔", "#95a5a6")}
STANCE_ICON = {"support": "🟢 supports", "refute": "🔴 contradicts", "neutral": "⚪ not conclusive"}
SENT_ICON = {"Positive": "😊", "Negative": "😠", "Neutral": "😐"}

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {padding: 2rem 2.2rem; border-radius: 18px; margin-bottom: 1.2rem;
  background: linear-gradient(135deg, #1b2a4a 0%, #243b6b 55%, #3a2a5c 100%);
  border: 1px solid rgba(255,255,255,.08);}
.hero h1 {margin: 0 0 .4rem 0; font-size: 2.3rem;}
.hero p {margin: 0; color: #c9d3ea; font-size: 1.05rem;}
.card {background: #171b26; border: 1px solid rgba(255,255,255,.07);
  border-radius: 14px; padding: 1rem 1.2rem; height: 100%;}
.card .k {color: #8b93a7; font-size: .8rem; text-transform: uppercase; letter-spacing: .05em;}
.card .v {font-size: 1.8rem; font-weight: 700; margin-top: .15rem;}
.card .s {color: #8b93a7; font-size: .8rem;}
.verdict {border-radius: 16px; padding: 1.3rem 1.5rem; border: 2px solid; margin: .5rem 0 1rem 0;}
.verdict .t {font-size: 2rem; font-weight: 800; margin: 0;}
.verdict .d {color: #cfd5e4; margin-top: .3rem;}
.badge {display: inline-block; padding: .25rem .7rem; border-radius: 999px; font-size: .85rem;
  background: rgba(255,255,255,.08); margin-right: .4rem;}
.step {background:#171b26;border:1px solid rgba(255,255,255,.07);border-radius:14px;padding:1rem 1.1rem;height:100%;}
.step b {color:#4f8cff;}
.hl {background:#171b26;border:1px solid rgba(255,255,255,.07);border-radius:12px;padding:1rem 1.2rem;line-height:1.9;}
.small {color:#8b93a7;font-size:.85rem;}
</style>
"""


def setup(title: str, icon: str):
    st.set_page_config(page_title=f"{title} · Fake News Detector", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    ensure_model()
    sidebar()


def ensure_model():
    """Train automatically the first time the app is opened."""
    if not predict.model_ready():
        with st.spinner("First run: training the model (about a minute with the full dataset)…"):
            train()
            predict.reset_cache()


def sidebar():
    m = load_metrics()
    with st.sidebar:
        st.markdown("### 📰 Fake News Detector")
        st.caption("AI501 · Natural Language Processing mini project")
        st.divider()
        st.markdown("**Verification engine**")
        from src import llm_judge
        st.markdown(f"🌐 AI web judge: **{llm_judge.provider()}**  \n"
                    f"🧠 NLI model: **{verifier.nli_status()}**  \n"
                    f"<span class='small'>Fact-check API: {'on' if factcheck.enabled() else 'off (optional)'}</span>",
                    unsafe_allow_html=True)
        st.divider()
        if m:
            st.markdown("**Writing-style model** (supporting signal only)")
            st.markdown(f"🟢 {m['model_name']}  \n"
                        f"<span class='small'>Trained {m['trained_at']} on {m['n_total']:,} articles</span>",
                        unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            c1.metric("Accuracy", f"{m['accuracy']*100:.1f}%")
            c2.metric("F1", f"{m['f1']*100:.1f}%")
            if m["is_demo"]:
                st.warning("Demo data only. Add the real dataset and retrain (Model Performance page).")


def card(label: str, value: str, sub: str = ""):
    st.markdown(f"<div class='card'><div class='k'>{label}</div><div class='v'>{value}</div>"
                f"<div class='s'>{sub}</div></div>", unsafe_allow_html=True)


def gauge(result: dict):
    colour = COLORS[result["label"]]
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=result["confidence"] * 100,
        number={"suffix": "%", "font": {"size": 34}},
        title={"text": "Confidence"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": colour},
               "steps": [{"range": [0, 60], "color": "rgba(255,255,255,.05)"},
                         {"range": [60, 100], "color": "rgba(255,255,255,.1)"}]}))
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


SOURCE_STYLE = {
    "trusted": ("🟢", "Trusted source"),
    "satire": ("🟡", "Satire site (stories are jokes)"),
    "fake": ("🔴", "Known fabricated-story site"),
    "unknown": ("⚪", "Unknown source"),
}


def show_verification(v: dict, meta: dict = None):
    meta = meta or {}
    label = v["verdict"]
    colour = COLORS.get(label, "#95a5a6")
    st.markdown(
        f"<div class='verdict' style='border-color:{colour};background:{colour}18'>"
        f"<p class='t' style='color:{colour}'>{ICONS.get(label, '❔')} {label}</p>"
        f"<div class='d'>{v['why']}</div></div>"
        f"<span class='badge'>Confidence: {v['level'] if v['basis'] == 'ai' else ('High' if v['basis'] == 'evidence' else 'Low')}</span>"
        f"<span class='badge'>{'Checked by AI with live web search' if v['basis'] == 'ai' else 'Checked with web evidence + source reputation'}</span>"
        f"<span class='badge'>{SENT_ICON[v['sentiment']]} Language tone (not a truth signal): {v['sentiment']}</span>"
        f"<span class='badge'>📝 {v['words']} words</span>", unsafe_allow_html=True)
    for n in v["notes"]:
        st.caption("ℹ️ " + n)

    ai = v.get("ai")
    if ai:
        st.markdown("#### 🌐 What the AI found on the internet")
        if ai["key_claims"]:
            for c in ai["key_claims"]:
                f = str(c.get("finding", "")).upper()
                ic = {"TRUE": "✅", "FALSE": "🚫", "MISLEADING": "⚠️"}.get(f, "❔")
                st.markdown(f"- {ic} **{f.title()}** · {c.get('claim', '')}  \n  <span class='small'>{c.get('note', '')}</span>",
                            unsafe_allow_html=True)

    st.markdown("#### 🔗 Proof / related links")
    links = v.get("links") or []
    if not links:
        st.caption("No related news links could be fetched right now (check the internet connection).")
    else:
        st.caption("Open these pages to verify the result yourself.")
        for l in links:
            badge = " 🟢 trusted source" if l.get("trusted") else ""
            st.markdown(f"- [{l['title'][:110]}]({l['url']}) · _{l.get('source', '')}_{badge}")

    if v["claims"]:
        with st.expander("🔧 Technical details (optional): claim-by-claim evidence", expanded=False):
            for r in v["claims"]:
                icon, col = CLAIM_STYLE[r["verdict"]]
                label = {"UNVERIFIED": "NO DIRECT MATCH"}.get(r["verdict"], r["verdict"])
                st.markdown(f"**{icon} {label}** · {r['claim']}")
                shown = [e for e in r["evidence"] if e["stance"] != "neutral"][:5]
                for e in shown:
                    name = e["publisher"] or e["title"] or e["kind"]
                    link = f"[{name}]({e['url']})" if str(e["url"]).startswith("http") else name
                    st.markdown(f"- {STANCE_ICON[e['stance']]} · {link} · "
                                f"<span class='small'>“{e['snippet'][:200]}”</span>", unsafe_allow_html=True)

    st.markdown("#### 🔎 Source check")
    if meta.get("channel") or meta.get("title"):
        st.write(f"**Video:** {meta.get('title', '')}  \n**Channel:** {meta.get('channel', '')}")
        st.caption("Decide whether this channel is a reliable publisher.")
    src = meta.get("source_rating")
    if src:
        icon, name = SOURCE_STYLE.get(src["rating"], SOURCE_STYLE["unknown"])
        st.write(f"{icon} **{src['domain']}** · {name}" + (f" · {src['note']}" if src["note"] else ""))
    if not (meta.get("channel") or meta.get("title") or src):
        st.caption("No link was given, so the source cannot be checked.")

    sty = v.get("style")
    if sty:
        with st.expander("✍️ Writing-style signal (weak; does not decide the verdict)"):
            st.write(f"Style model view: **{sty['label']}** (REAL {sty['prob_real']*100:.0f}% / FAKE {sty['prob_fake']*100:.0f}%). "
                     "Real news can be written badly and fake news can be written well, so this is only a warning flag.")
            st.caption("Open the **Style Analysis** page for the word-level breakdown.")

    st.info("No automatic system can prove truth with certainty. This tool checks claims against fact-checks, "
            "reference sources and credible news, and shows its evidence so you can judge it yourself.")


def analyse_and_show(text: str, input_type: str, source: str, meta: dict = None):
    """Common pipeline for every input type."""
    if len(text.split()) < config.MIN_WORDS:
        st.warning(f"Please give at least {config.MIN_WORDS} words. Very short text cannot be checked reliably.")
        return
    meta = dict(meta or {})
    try:
        with st.status("Verifying the content…", expanded=True) as status:
            v = verifier.verify_text(text, input_type, meta, progress=st.write)
            st.write("Step 3/3 · Combining the evidence…")
            status.update(label="Verification finished", state="complete", expanded=False)
    except verifier.NLIUnavailable as e:
        st.error(str(e))
        return
    st.session_state["last"] = {"verification": v, "style": v["style"], "text": text,
                                "type": input_type, "source": source}
    history.add(input_type, source or text, v)
    show_verification(v, meta)
    with st.expander("Show extracted text"):
        st.write(text[:4000] + ("…" if len(text) > 4000 else ""))

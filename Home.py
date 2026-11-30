import streamlit as st
from src import config, factcheck, ui, verifier
from src.train import load_metrics

ui.setup("Home", "📰")
m = load_metrics()

st.markdown("""
<div class='hero'>
  <h1>📰 Fake News Verification using NLP</h1>
  <p>Give the app a news text, link, image, PDF or video. It finds the factual claims, searches for evidence in
  fact-checks, reference sources and credible news, and tells you whether the content is
  <b>likely REAL</b>, <b>likely FAKE</b>, <b>mixed</b> or <b>unverified</b>, with the proof it used.</p>
</div>""", unsafe_allow_html=True)

st.markdown("### How the verdict is decided")
a, b, c, d = st.columns(4)
a.markdown("<div class='step'><b>1 · Extract</b><br>Text is pulled from links, images (OCR), PDFs and video "
           "transcripts. The checkable factual claims are picked out.</div>", unsafe_allow_html=True)
b.markdown("<div class='step'><b>2 · Search evidence</b><br>Published fact-checks, Wikipedia, a curated fact base "
           "and recent news. Satire and known fake sites are never used as proof.</div>", unsafe_allow_html=True)
c.markdown("<div class='step'><b>3 · Verify (NLI)</b><br>A model trained on MNLI, FEVER and ANLI decides if each "
           "evidence sentence <i>supports</i> or <i>contradicts</i> the claim.</div>", unsafe_allow_html=True)
d.markdown("<div class='step'><b>4 · Decide</b><br>Verdict from independent claim-level evidence; ordinary news needs two publishers. "
           "The final answer is always <b>REAL</b> or <b>FAKE</b>; when evidence is missing it is judged from the source and style.</div>", unsafe_allow_html=True)

st.markdown("&nbsp;")
c1, c2, c3, c4 = st.columns(4)
with c1: ui.card("Verification model", "NLI", config.NLI_MODEL.split("/")[-1])
with c2: ui.card("Model status", verifier.nli_status().title(), "pip install transformers torch")
with c3: ui.card("Fact-check API", "On" if factcheck.enabled() else "Off", "optional, free key")
with c4: ui.card("Writing-style model", f"{m['accuracy']*100:.1f}%", "supporting signal only")

if m["is_demo"]:
    st.warning("The writing-style helper is trained on a small demo sample. Add `True.csv` and `Fake.csv` to "
               "`data/` and retrain (Model Performance page). The writing-style model never decides whether a story is real or fake.")

st.markdown("&nbsp;")
st.page_link("pages/1_Detect.py", label="Start verifying  →", icon="🔍")

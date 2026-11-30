import plotly.graph_objects as go
import streamlit as st
from src import predict, ui

ui.setup("Style Analysis", "✍️")
st.title("✍️ Writing-style analysis")
st.caption("A supporting signal only. The verdict on the Detect page comes from evidence, not from this page.")

last = st.session_state.get("last")
if not last:
    st.info("Verify something on the **Detect** page first. Its writing-style breakdown will appear here.")
    st.stop()

res, text = last["style"], last["text"]
st.markdown(f"**Last input:** {last['type']} · style model leans **{res['label']}** "
            f"({res['confidence']*100:.0f}% confidence)")
if res["reasons"]:
    st.warning("The style model is not sure here:\n\n" + "\n".join(f"- {r}" for r in res["reasons"]))

st.markdown("#### Highlighted text")
st.caption("🟥 red = typical of misleading articles · 🟩 green = typical of factual reporting (darker = stronger)")
st.markdown(f"<div class='hl'>{predict.highlight_html(text[:3000], res['contrib'])}</div>", unsafe_allow_html=True)

st.markdown("#### Top contributing terms")
terms = sorted(res["contrib"].items(), key=lambda kv: kv[1])
shown = terms[:8] + terms[-8:] if len(terms) > 16 else terms
if shown:
    fig = go.Figure(go.Bar(x=[w for _, w in shown], y=[t for t, _ in shown], orientation="h",
                           marker_color=["#ff4b4b" if w < 0 else "#2ecc71" for _, w in shown]))
    fig.update_layout(height=max(300, 26 * len(shown)), margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="← misleading-style        factual-style →",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig)

st.markdown("#### Why this is only a weak signal")
st.write("This model learned which *words* appear more often in fake or real articles of its training set. "
         "It cannot know whether a statement is true: a lie written in a calm, professional tone looks 'real' to it, "
         "and a true story written emotionally can look 'fake'. That is why the final verdict uses claim verification instead.")

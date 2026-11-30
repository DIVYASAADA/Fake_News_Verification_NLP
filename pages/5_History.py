import streamlit as st
from src import history, ui

ui.setup("History", "🕘")
st.title("🕘 Prediction history")
df = history.load()

if df.empty:
    st.info("Nothing here yet. Every analysis you run on the Detect page is logged.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
with c1: ui.card("Total checks", f"{len(df)}")
with c2: ui.card("Likely real", f"{df.verdict.isin(['REAL','LIKELY REAL']).sum()}")
with c3: ui.card("Likely fake", f"{df.verdict.isin(['FAKE','LIKELY FAKE']).sum()}")
with c4: ui.card("Mixed / unverified", f"{df.verdict.isin(['MIXED','UNVERIFIED']).sum() + df.verdict.str.startswith('UNVERIFIED ·').sum()}")

st.markdown("&nbsp;")
opts = sorted(df.verdict.unique())
f = st.multiselect("Filter by verdict", opts, default=opts)
view = df[df.verdict.isin(f)]
st.dataframe(view, hide_index=True)

a, b = st.columns([1, 1])
a.download_button("⬇️ Download CSV", view.to_csv(index=False), "history.csv", "text/csv")
if b.button("🗑️ Clear history"):
    history.clear()
    st.rerun()

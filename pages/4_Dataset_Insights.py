import pandas as pd
import plotly.express as px
import streamlit as st
from src import config, ui
from src.data_loader import load_dataset

ui.setup("Dataset Insights", "🗂️")
st.title("🗂️ Dataset insights")


@st.cache_data(show_spinner="Loading dataset…")
def get_data():
    df, info = load_dataset()
    df["class"] = df["label"].map(config.LABELS)
    df["words"] = df["text"].str.split().str.len()
    df["caps_pct"] = df["text"].apply(lambda t: 100 * sum(c.isupper() for c in t) / max(len(t), 1))
    df["exclaim"] = df["text"].str.count("!")
    return df, info


df, info = get_data()
st.caption(f"Dataset: {info['name']} · {len(df):,} articles after removing duplicates")

c1, c2 = st.columns(2)
colors = {"FAKE": "#ff4b4b", "REAL": "#2ecc71"}
with c1:
    st.markdown("#### Class balance")
    counts = df["class"].value_counts().reset_index()
    counts.columns = ["class", "articles"]
    fig = px.pie(counts, names="class", values="articles", hole=.55, color="class", color_discrete_map=colors)
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig)
with c2:
    st.markdown("#### Article length (words)")
    fig = px.histogram(df[df.words < df.words.quantile(.98)], x="words", color="class", barmode="overlay",
                       nbins=40, opacity=.65, color_discrete_map=colors)
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig)

st.markdown("#### Writing-style signals")
style = df.groupby("class")[["words", "caps_pct", "exclaim"]].mean().round(2)
style.columns = ["Avg words", "Avg % capital letters", "Avg '!' per article"]
st.dataframe(style)
st.caption("Fake news is often written more emotionally (more capitals and exclamation marks). "
           "These are simple cues the model can pick up on.")

st.markdown("#### Sample rows")
st.dataframe(df[["class", "text"]].sample(min(10, len(df)), random_state=1), hide_index=True)

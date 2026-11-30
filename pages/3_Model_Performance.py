import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src import predict, ui
from src.train import load_metrics, train

import json
from src import config

ui.setup("Model Performance", "📊")
st.title("📊 Model performance")
m = load_metrics()
tab_v, tab_s = st.tabs(["🧠 Verification engine", "✍️ Writing-style model"])

with tab_v:
    st.markdown("The verification engine is **not retrained**: it uses an NLI model pre-trained on MNLI, FEVER-NLI "
                "and ANLI. What you measure is how often the whole pipeline (evidence search + NLI + decision rules) "
                "gets claims right on a labelled claims file such as LIAR.")
    if config.EVAL_PATH.exists():
        ev = json.loads(config.EVAL_PATH.read_text())
        a, b, c, d = st.columns(4)
        with a: ui.card("Claims tested", f"{ev['n']}", ev["csv"])
        with b: ui.card("Decided", f"{ev['coverage']*100:.0f}%", "not left UNVERIFIED")
        with c: ui.card("Accuracy (decided)", f"{ev['accuracy_decided']*100:.1f}%")
        with d: ui.card("Fake-claim recall", f"{ev['recall_false']*100:.1f}%", f"precision {ev['precision_false']*100:.1f}%")
        st.caption(f"Evaluated {ev['when']} · knowledge base {'ON' if ev['use_kb'] else 'OFF'} · "
                   f"accuracy counting UNVERIFIED as wrong: {ev['accuracy_overall']*100:.1f}%")
        st.dataframe(pd.DataFrame(ev["rows"]), hide_index=True)
    else:
        st.info("No evaluation yet. Run it from a terminal (needs internet):")
        st.code("python scripts/evaluate_verifier.py --csv data/eval_claims_sample.csv --no-kb\n"
                "# for a proper test, build a LIAR file first:\n"
                "python scripts/prepare_liar.py path/to/train.tsv\n"
                "python scripts/evaluate_verifier.py --csv data/eval_claims.csv --limit 200 --no-kb", language="bash")

with tab_s:
  st.caption("Supporting signal only. It does not decide the verdict.")

  if m["is_demo"]:
      st.warning("These numbers come from a tiny demo dataset and are not meaningful. "
                 "Train on the real dataset for results you can report.")

  c1, c2, c3, c4, c5 = st.columns(5)
  with c1: ui.card("Accuracy", f"{m['accuracy']*100:.2f}%")
  with c2: ui.card("Precision", f"{m['precision']*100:.2f}%")
  with c3: ui.card("Recall", f"{m['recall']*100:.2f}%")
  with c4: ui.card("F1-score", f"{m['f1']*100:.2f}%")
  with c5: ui.card("ROC-AUC", f"{m['auc']:.4f}")
  st.caption(f"Model: {m['model_name']} · dataset: {m['dataset']} · {m['n_train']:,} train / {m['n_test']:,} test "
             f"· trained {m['trained_at']}")

  left, right = st.columns(2)
  with left:
      st.markdown("#### Confusion matrix")
      cm = m["confusion_matrix"]
      fig = go.Figure(go.Heatmap(z=cm, x=["Pred FAKE", "Pred REAL"], y=["True FAKE", "True REAL"],
                                 text=cm, texttemplate="%{text}", colorscale="Blues", showscale=False))
      fig.update_yaxes(autorange="reversed")
      fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)")
      st.plotly_chart(fig)
  with right:
      st.markdown("#### ROC curve")
      fig = go.Figure()
      fig.add_scatter(x=m["roc"]["fpr"], y=m["roc"]["tpr"], name=f"AUC = {m['auc']:.3f}", line=dict(color="#4f8cff", width=3))
      fig.add_scatter(x=[0, 1], y=[0, 1], name="Random guess", line=dict(dash="dash", color="#8b93a7"))
      fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="False positive rate",
                        yaxis_title="True positive rate", paper_bgcolor="rgba(0,0,0,0)")
      st.plotly_chart(fig)

  st.markdown("#### Model comparison")
  comp = pd.DataFrame(m["comparison"]).T
  comp.index.name = "Model"
  st.dataframe((comp[["accuracy", "precision", "recall", "f1"]] * 100).round(2).join(comp[["train_seconds"]]))
  fig = go.Figure()
  for metric in ["accuracy", "f1"]:
      fig.add_bar(name=metric.upper(), x=comp.index, y=comp[metric] * 100)
  fig.update_layout(barmode="group", height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="%",
                    paper_bgcolor="rgba(0,0,0,0)")
  st.plotly_chart(fig)

  st.markdown("#### Most influential words")
  a, b = st.columns(2)
  with a:
      st.markdown("**Most FAKE-like**")
      st.dataframe(pd.DataFrame(m["top_fake_words"], columns=["word", "weight"]).round(3), hide_index=True)
  with b:
      st.markdown("**Most REAL-like**")
      st.dataframe(pd.DataFrame(m["top_real_words"], columns=["word", "weight"]).round(3), hide_index=True)

  st.divider()
  st.markdown("#### Retrain")
  st.write("Add `True.csv` and `Fake.csv` to the `data/` folder, then retrain. Takes about 1–3 minutes on the full dataset.")
  if st.button("🔄 Train / Retrain model", type="primary"):
      with st.spinner("Training 4 models…"):
          train()
          predict.reset_cache()
      st.success("Training finished.")
      st.rerun()

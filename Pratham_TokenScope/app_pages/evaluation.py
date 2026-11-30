import altair as alt
import json
from pathlib import Path
import streamlit as st
from app_pages.shared import evaluation

ROOT = Path(__file__).resolve().parents[1]
metrics = json.loads((ROOT / "artifacts" / "metrics.json").read_text())
df = evaluation()
st.title("Model evaluation", icon=":material/query_stats:")
cols = st.columns(4)
for col, (name, value) in zip(cols, metrics.items()):
    col.metric(name, f"{value:.3f}" if name != "Within 10%" else f"{value:.1f}%", border=True)
sample = df.sample(min(1800, len(df)), random_state=42)
chart = alt.Chart(sample).mark_circle(opacity=.35).encode(x=alt.X("token_count:Q", title="Actual tokens"),
    y=alt.Y("prediction:Q", title="Predicted tokens"), color="script:N", tooltip=["language", "tokenizer", "token_count", "prediction"])
st.altair_chart(chart, alt="Predicted versus actual token counts")
st.dataframe(df.groupby("language", as_index=False).absolute_error.mean().sort_values("absolute_error", ascending=False), hide_index=True)

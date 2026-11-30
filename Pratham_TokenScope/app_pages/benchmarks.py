import altair as alt
import streamlit as st
from app_pages.shared import data

df = data()
st.title("Language benchmarks", icon=":material/analytics:")
tokenizer = st.segmented_control("Tokenizer", sorted(df.tokenizer.unique()), default="o200k_base")
view = df[df.tokenizer == tokenizer]
summary = view.groupby(["language", "script"], as_index=False).token_count.mean().sort_values("token_count", ascending=False)
chart = alt.Chart(summary).mark_bar().encode(x=alt.X("token_count:Q", title="Mean tokens"),
    y=alt.Y("language:N", sort="-x", title=None), color=alt.Color("script:N"), tooltip=["language", "script", "token_count"])
st.altair_chart(chart, alt="Average token count by language and script")
st.dataframe(summary, hide_index=True)

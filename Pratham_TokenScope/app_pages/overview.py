import streamlit as st
from app_pages.shared import data

df = data()
st.title("TokenScope research lab", icon=":material/token:")
st.write("Cross-tokenizer evidence for multilingual API planning using aligned FLORES sentences.")
cols = st.columns(4)
cols[0].metric("Languages", df.language.nunique(), border=True)
cols[1].metric("Aligned sentences", df.sentence_id.nunique(), border=True)
cols[2].metric("Tokenizers", df.tokenizer.nunique(), border=True)
cols[3].metric("Measurements", f"{len(df):,}", border=True)
st.subheader("Research question")
st.markdown("How strongly do language, script and text structure change token consumption for equivalent sentences?")
st.subheader("Method")
st.markdown("Aligned text → exact token counts → descriptive analysis → grouped validation → cost projection")

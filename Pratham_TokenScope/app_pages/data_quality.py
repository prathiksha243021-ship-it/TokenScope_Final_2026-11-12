import altair as alt
import streamlit as st

from app_pages.shared import cleaned_corpus, cleaning_report, data_quality

st.title("Data cleaning and quality", icon=":material/cleaning_services:")
st.write(
    "Auditable preparation of Pratham's 8-language tokenizer-measurement dataset. "
    "Valid unusual values are flagged for analysis rather than automatically deleted."
)

report = cleaning_report()
with st.container(horizontal=True):
    st.metric("Raw rows", f"{report['raw_rows']:,}", border=True)
    st.metric("Cleaned rows", f"{report['cleaned_rows']:,}", border=True)
    st.metric("Complete aligned cases", f"{report['complete_aligned_cases']:,}", border=True)
    st.metric("Incomplete cases", f"{report['incomplete_cases']:,}", border=True)

st.subheader("Cleaning actions")
actions = {
    "Missing or blank rows removed": report["missing_rows_removed"] + report["blank_rows_removed"],
    "Invalid token counts removed": report["invalid_token_counts_removed"],
    "Duplicate rows or keys removed": report["exact_duplicates_removed"] + report["duplicate_measurement_keys_removed"],
    "Whitespace rows corrected": report["leading_trailing_whitespace_fixed"] + report["repeated_whitespace_fixed"],
    "Unicode rows normalized": report["unicode_nfc_normalized"],
    "Control-character rows corrected": report["control_character_rows_fixed"],
}
st.table(actions, border="horizontal", width="content")

st.subheader("Outliers retained and flagged")
with st.container(horizontal=True):
    st.metric("Text-length outliers", report["text_length_outliers_flagged"], border=True)
    st.metric("Token-count outliers", report["token_count_outliers_flagged"], border=True)
st.caption(
    "Text-length outliers use language-wise IQR limits. Token-count outliers use "
    "language-and-tokenizer-wise IQR limits. Flags support investigation; they are not treated as errors."
)

quality = data_quality()
chart = (
    alt.Chart(quality)
    .mark_bar()
    .encode(
        x=alt.X("token_outliers:Q", title="Flagged token-count outliers"),
        y=alt.Y("language:N", sort="-x", title=None),
        color=alt.Color("script:N", title="Script"),
        tooltip=list(quality.columns),
    )
)
st.altair_chart(chart, alt="Flagged token-count outliers by language")
st.dataframe(quality, hide_index=True, alt="Data-quality summary by language")

cleaned = cleaned_corpus()
with st.expander("Before-and-after text examples", icon=":material/compare:"):
    examples = cleaned.loc[
        cleaned.raw_text != cleaned.cleaned_text,
        ["language", "tokenizer", "raw_text", "cleaned_text"],
    ].drop_duplicates(["language", "raw_text", "cleaned_text"]).head(20)
    if examples.empty:
        st.success("No text values required normalization in the packaged dataset.")
    else:
        st.dataframe(examples, hide_index=True, alt="Text values before and after cleaning")

with st.expander("Inspect flagged measurements", icon=":material/search:"):
    flagged = cleaned.loc[
        cleaned.text_length_outlier | cleaned.token_count_outlier,
        ["sentence_id", "language", "tokenizer", "cleaned_text", "token_count", "text_length_outlier", "token_count_outlier"],
    ]
    st.dataframe(flagged, hide_index=True, alt="Measurements flagged as text-length or token-count outliers")

st.download_button(
    "Download cleaning report",
    data=__import__("json").dumps(report, indent=2),
    file_name="pratham_data_cleaning_report.json",
    mime="application/json",
    icon=":material/download:",
)

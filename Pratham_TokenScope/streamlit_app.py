
import streamlit as st

st.set_page_config(
    page_title="TokenScope research lab",
    page_icon=":material/token:",
    layout="wide"
)

pages = {
    "Research": [
        st.Page(
            "app_pages/overview.py",
            title="Overview",
            icon=":material/home:"
        ),
        st.Page(
            "app_pages/data_quality.py",
            title="Data cleaning",
            icon=":material/cleaning_services:"
        ),
        st.Page(
            "app_pages/benchmarks.py",
            title="Language benchmarks",
            icon=":material/analytics:"
        ),
        st.Page(
            "app_pages/predictor.py",
            title="Token predictor",
            icon=":material/model_training:"
        ),
        st.Page(
            "app_pages/evaluation.py",
            title="Model evaluation",
            icon=":material/query_stats:"
        ),
        st.Page(
            "app_pages/model_comparison.py",
            title="ML Model Comparison",
            icon=":material/compare_arrows:"
        ),
    ]
}

st.navigation(pages, position="sidebar").run()

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]


@st.cache_data
def data():
    return pd.read_csv(ROOT / "artifacts" / "tokenized.csv")


@st.cache_data
def evaluation():
    return pd.read_csv(ROOT / "artifacts" / "evaluation.csv")


@st.cache_data
def cleaned_corpus():
    return pd.read_csv(ROOT / "data" / "cleaned_flores_subset.csv")


@st.cache_data
def data_quality():
    return pd.read_csv(ROOT / "artifacts" / "data_quality_by_language.csv")


@st.cache_data
def cleaning_report():
    return json.loads((ROOT / "artifacts" / "data_cleaning_report.json").read_text(encoding="utf-8"))


@st.cache_resource
def model():
    return joblib.load(ROOT / "artifacts" / "token_model.joblib")

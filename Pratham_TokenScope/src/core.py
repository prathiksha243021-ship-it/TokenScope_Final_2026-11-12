from __future__ import annotations

import math
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
LANGUAGES = {
    "eng_Latn": ("English", "Latin"), "hin_Deva": ("Hindi", "Devanagari"),
    "kan_Knda": ("Kannada", "Kannada"), "tam_Taml": ("Tamil", "Tamil"),
    "arb_Arab": ("Arabic", "Arabic"), "zho_Hans": ("Chinese", "Han"),
    "rus_Cyrl": ("Russian", "Cyrillic"), "spa_Latn": ("Spanish", "Latin"),
}
NUMERIC = ["n_chars", "n_words", "n_bytes", "non_ascii_ratio", "entropy", "punct_ratio"]
CATEGORICAL = ["language", "script", "tokenizer"]


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text))
    text = "".join(char for char in text if not unicodedata.category(char).startswith("C") or char in "\n\t")
    return re.sub(r"\s+", " ", text).strip()


def entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    return -sum((n / len(text)) * math.log2(n / len(text)) for n in counts.values())


def text_features(text: str) -> dict[str, float]:
    text = clean_text(text)
    n = max(len(text), 1)
    return {
        "n_chars": len(text), "n_words": len(text.split()), "n_bytes": len(text.encode("utf-8")),
        "non_ascii_ratio": sum(ord(c) > 127 for c in text) / n,
        "entropy": entropy(text), "punct_ratio": sum(unicodedata.category(c).startswith("P") for c in text) / n,
    }


def load_corpus(path: Path | None = None) -> pd.DataFrame:
    path = path or ROOT / "data" / "flores_subset.csv"
    return pd.read_csv(path)


def clean_corpus(corpus: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int], pd.DataFrame]:
    """Validate, clean and audit Pratham's tokenizer-measurement dataset."""
    required = {"sentence_id", "lang_code", "text", "tokenizer", "token_count"}
    missing_columns = required.difference(corpus.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing columns: {sorted(missing_columns)}")

    df = corpus.copy()
    raw_rows = len(df)
    missing_rows = int(df[list(required)].isna().any(axis=1).sum())
    df = df.dropna(subset=list(required)).copy()
    df["raw_text"] = df["text"].astype(str)
    blank_rows = int(df.raw_text.str.strip().eq("").sum())
    df = df[~df.raw_text.str.strip().eq("")].copy()

    df["token_count"] = pd.to_numeric(df["token_count"], errors="coerce")
    invalid_token_counts = int((df.token_count.isna() | (df.token_count <= 0)).sum())
    df = df[df.token_count.notna() & (df.token_count > 0)].copy()

    exact_duplicates = int(df.duplicated().sum())
    duplicate_measurement_keys = int(
        df.duplicated(["sentence_id", "lang_code", "tokenizer"]).sum()
    )
    df = (
        df.drop_duplicates()
        .drop_duplicates(["sentence_id", "lang_code", "tokenizer"], keep="first")
        .copy()
    )

    unknown_languages = sorted(set(df.lang_code) - set(LANGUAGES))
    if unknown_languages:
        raise ValueError(f"Dataset contains unsupported language codes: {unknown_languages}")

    leading_trailing = int((df.raw_text != df.raw_text.str.strip()).sum())
    repeated_whitespace = int(df.raw_text.str.contains(r"\s{2,}", regex=True).sum())
    non_nfc = int(df.raw_text.map(lambda value: unicodedata.normalize("NFC", value) != value).sum())
    control_character_rows = int(
        df.raw_text.map(lambda value: any(unicodedata.category(char).startswith("C") for char in value)).sum()
    )
    df["cleaned_text"] = df.raw_text.map(clean_text)
    df["text"] = df.cleaned_text

    # Text-length outliers are computed once per sentence-language pair, because
    # each text intentionally appears for both tokenizers.
    unique_texts = df.drop_duplicates(["sentence_id", "lang_code"])[
        ["sentence_id", "lang_code", "cleaned_text"]
    ].copy()
    unique_texts["text_length"] = unique_texts.cleaned_text.str.len()
    bounds = unique_texts.groupby("lang_code").text_length.quantile([0.25, 0.75]).unstack()
    bounds["lower"] = (bounds[0.25] - 1.5 * (bounds[0.75] - bounds[0.25])).clip(lower=0)
    bounds["upper"] = bounds[0.75] + 1.5 * (bounds[0.75] - bounds[0.25])
    unique_texts = unique_texts.join(bounds[["lower", "upper"]], on="lang_code")
    unique_texts["text_length_outlier"] = (
        (unique_texts.text_length < unique_texts.lower) |
        (unique_texts.text_length > unique_texts.upper)
    )
    df = df.merge(
        unique_texts[["sentence_id", "lang_code", "text_length_outlier"]],
        on=["sentence_id", "lang_code"], how="left"
    )

    def token_outliers(group: pd.Series) -> pd.Series:
        q1, q3 = group.quantile([0.25, 0.75])
        spread = q3 - q1
        lower, upper = max(0, q1 - 1.5 * spread), q3 + 1.5 * spread
        return (group < lower) | (group > upper)

    df["token_count_outlier"] = (
        df.groupby(["lang_code", "tokenizer"], group_keys=False).token_count
        .apply(token_outliers)
        .sort_index()
    )
    df[["language", "script"]] = df.lang_code.apply(lambda code: pd.Series(LANGUAGES[code]))

    language_count = len(LANGUAGES)
    tokenizer_count = df.tokenizer.nunique()
    alignment = df.groupby("sentence_id").agg(
        languages=("lang_code", "nunique"),
        measurements=("tokenizer", "size"),
    )
    complete = (alignment.languages == language_count) & (
        alignment.measurements == language_count * tokenizer_count
    )

    report = {
        "raw_rows": raw_rows,
        "cleaned_rows": len(df),
        "missing_rows_removed": missing_rows,
        "blank_rows_removed": blank_rows,
        "invalid_token_counts_removed": invalid_token_counts,
        "exact_duplicates_removed": exact_duplicates,
        "duplicate_measurement_keys_removed": duplicate_measurement_keys,
        "leading_trailing_whitespace_fixed": leading_trailing,
        "repeated_whitespace_fixed": repeated_whitespace,
        "unicode_nfc_normalized": non_nfc,
        "control_character_rows_fixed": control_character_rows,
        "text_length_outliers_flagged": int(unique_texts.text_length_outlier.sum()),
        "token_count_outliers_flagged": int(df.token_count_outlier.sum()),
        "complete_aligned_cases": int(complete.sum()),
        "incomplete_cases": int((~complete).sum()),
        "languages": int(df.lang_code.nunique()),
        "tokenizers": int(tokenizer_count),
    }
    quality = df.groupby(["language", "script"], as_index=False).agg(
        measurement_rows=("sentence_id", "size"),
        aligned_sentences=("sentence_id", "nunique"),
        average_characters=("cleaned_text", lambda values: values.str.len().mean()),
        average_tokens=("token_count", "mean"),
        text_outliers=("text_length_outlier", lambda values: int(values.sum() / max(tokenizer_count, 1))),
        token_outliers=("token_count_outlier", "sum"),
    )
    return df, report, quality


def tokenize_corpus(corpus: pd.DataFrame) -> pd.DataFrame:
    required = {"sentence_id", "lang_code", "text", "tokenizer", "token_count"}
    missing = required.difference(corpus.columns)
    if missing:
        raise ValueError(f"The packaged measurement file is missing columns: {sorted(missing)}")
    rows = []
    for item in corpus.itertuples(index=False):
        language, script = LANGUAGES[item.lang_code]
        rows.append({**item._asdict(), "language": language, "script": script, **text_features(item.text)})
    return pd.DataFrame(rows)


def build_model(df: pd.DataFrame) -> tuple[Pipeline, dict[str, float], pd.DataFrame]:
    x = df[NUMERIC + CATEGORICAL]
    y = df["token_count"]
    prep = ColumnTransformer([("num", "passthrough", NUMERIC),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)])
    model = Pipeline([("prep", prep), ("regressor", HistGradientBoostingRegressor(max_iter=180, learning_rate=.08,
                                                                                   l2_regularization=.3, random_state=42))])
    splits = min(5, df["sentence_id"].nunique())
    pred = cross_val_predict(model, x, y, groups=df["sentence_id"], cv=GroupKFold(splits))
    metrics = {"MAE": mean_absolute_error(y, pred), "RMSE": mean_squared_error(y, pred) ** .5,
               "R2": r2_score(y, pred), "Within 10%": np.mean(np.abs(pred-y)/np.maximum(y, 1) <= .10) * 100}
    model.fit(x, y)
    evaluated = df[["sentence_id", "language", "script", "tokenizer", "token_count"]].copy()
    evaluated["prediction"] = pred
    evaluated["absolute_error"] = np.abs(pred-y)
    return model, metrics, evaluated


def predict_tokens(model: Pipeline, text: str, language: str, script: str, tokenizer: str) -> float:
    row = pd.DataFrame([{**text_features(text), "language": language, "script": script, "tokenizer": tokenizer}])
    return max(1.0, float(model.predict(row)[0]))


def estimate_cost(input_tokens: float, output_ratio: float, requests: int, input_price: float, output_price: float) -> float:
    output_tokens = input_tokens * output_ratio
    return requests * (input_tokens * input_price + output_tokens * output_price) / 1_000_000


def save_artifacts(df: pd.DataFrame, model: Pipeline, metrics: dict, evaluated: pd.DataFrame,
                   cleaning_report: dict, quality: pd.DataFrame) -> None:
    out = ROOT / "artifacts"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "tokenized.csv", index=False)
    evaluated.to_csv(out / "evaluation.csv", index=False)
    pd.Series(metrics).to_json(out / "metrics.json", indent=2)
    df.to_csv(ROOT / "data" / "cleaned_flores_subset.csv", index=False)
    (out / "data_cleaning_report.json").write_text(
        json.dumps(cleaning_report, indent=2), encoding="utf-8"
    )
    quality.to_csv(out / "data_quality_by_language.csv", index=False)
    joblib.dump(model, out / "token_model.joblib")

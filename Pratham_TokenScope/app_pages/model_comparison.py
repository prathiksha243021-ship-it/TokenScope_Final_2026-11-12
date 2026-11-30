
import streamlit as st
import pandas as pd
import altair as alt
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from app_pages.shared import data
from src.core import NUMERIC, CATEGORICAL


st.title("ML Model Comparison", icon=":material/compare_arrows:")


@st.cache_data
def compare_models(df):

    X = df[NUMERIC + CATEGORICAL]
    y = df["token_count"]
    groups = df["sentence_id"]

    models = {
        "Linear Regression": LinearRegression(),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.08,
            max_depth=3,
            random_state=42,
        ),

        "Histogram Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=180,
            learning_rate=0.08,
            l2_regularization=0.3,
            random_state=42,
        ),
    }

    results = []

    cv = GroupKFold(
        n_splits=min(5, groups.nunique())
    )

    for name, algorithm in models.items():

        preprocessing = ColumnTransformer([
            ("num", "passthrough", NUMERIC),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL,
            ),
        ])

        pipeline = Pipeline([
            ("prep", preprocessing),
            ("regressor", algorithm),
        ])

        predictions = cross_val_predict(
            pipeline,
            X,
            y,
            groups=groups,
            cv=cv,
            n_jobs=1,
        )

        mae = mean_absolute_error(y, predictions)
        rmse = np.sqrt(mean_squared_error(y, predictions))
        r2 = r2_score(y, predictions)

        within_10 = (
            np.mean(
                np.abs(predictions - y)
                / np.maximum(y, 1) <= 0.10
            ) * 100
        )

        results.append({
            "Algorithm": name,
            "MAE": mae,
            "RMSE": rmse,
            "R²": r2,
            "Within 10%": within_10,
        })

    result_df = pd.DataFrame(results)

    result_df["MAE Rank"] = result_df["MAE"].rank(
        ascending=True
    )

    result_df["RMSE Rank"] = result_df["RMSE"].rank(
        ascending=True
    )

    result_df["R² Rank"] = result_df["R²"].rank(
        ascending=False
    )

    result_df["Within 10% Rank"] = result_df[
        "Within 10%"
    ].rank(ascending=False)

    rank_columns = [
        "MAE Rank",
        "RMSE Rank",
        "R² Rank",
        "Within 10% Rank",
    ]

    result_df["Average Rank"] = result_df[
        rank_columns
    ].mean(axis=1)

    result_df = result_df.sort_values(
        "Average Rank"
    ).reset_index(drop=True)

    return result_df


df = data()
results = compare_models(df)

best_model = results.iloc[0]["Algorithm"]

st.success(f"Best Overall Algorithm: {best_model}")

st.subheader("Performance Comparison")

st.dataframe(
    results[
        [
            "Algorithm",
            "MAE",
            "RMSE",
            "R²",
            "Within 10%",
            "Average Rank",
        ]
    ].round(4),
    use_container_width=True,
    hide_index=True,
)

st.subheader("Metric Comparison")

chart_data = results.melt(
    id_vars="Algorithm",
    value_vars=["MAE", "RMSE", "R²", "Within 10%"],
    var_name="Metric",
    value_name="Score",
)

chart = alt.Chart(chart_data).mark_bar().encode(
    x=alt.X("Algorithm:N", title="Algorithm"),
    y=alt.Y("Score:Q", title="Metric Score"),
    color="Algorithm:N",
    column="Metric:N",
    tooltip=["Algorithm", "Metric", "Score"],
).properties(
    height=350
)

st.altair_chart(chart, use_container_width=True)

st.subheader("Why Was This Model Selected?")

st.write(
    f"**{best_model}** achieved the lowest overall average "
    "rank across all four evaluation metrics. "
    "A lower average rank indicates better overall performance."
)

st.write("""
- MAE measures average prediction error.
- RMSE gives more weight to larger prediction errors.
- R² measures how well the model explains variation.
- Within 10% measures predictions that are within 10% of actual token counts.
""")

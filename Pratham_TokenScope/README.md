# TokenScope Research Lab — Pratham solution

This implementation studies exact, precomputed tokenization on an aligned **FLORES-200 subset**. It compares `cl100k_base` and `o200k_base`, engineers byte and character features, trains a histogram gradient-boosting regressor, and evaluates it with sentence-grouped cross-validation. Packaging the verified measurements makes the project reproducible without downloading tokenizer vocabularies.

## Academic identity

- **IDA:** parallel-data validation, language/tokenizer summaries, script comparison and error analysis.
- **AI:** feature representation, supervised regression, grouped validation and prediction for unseen text.

## Run

```powershell
pip install -r requirements.txt
python run_pipeline.py
streamlit run streamlit_app.py
pytest -q
```

## Dataset

`data/flores_subset.csv` contains 8 languages and 240 aligned sentence IDs sampled from the FLORES-200 development split. FLORES is translated formal text, so conclusions should not be generalized to chat, code or social media without further testing.

## Data cleaning and quality evidence

The pipeline keeps both `raw_text` and `cleaned_text` and produces auditable evidence instead of silently changing data. It validates required columns, missing and blank text, positive numeric token counts, exact duplicates, duplicate sentence-language-tokenizer keys, Unicode NFC normalization, whitespace and control characters. It also flags language-wise text-length outliers, tokenizer-wise token-count outliers, and incomplete aligned sentence groups without deleting valid extreme examples.

Generated evidence:

- `data/cleaned_flores_subset.csv` — human-readable cleaned measurements with audit flags.
- `artifacts/data_cleaning_report.json` — before/after counts and every cleaning action.
- `artifacts/data_quality_by_language.csv` — language-wise row, alignment and outlier summary.
- Dashboard page **Data cleaning** — KPIs, quality table, before/after examples and downloadable evidence.

## Design

Research dashboard with a cool blue theme, sidebar navigation, exact tokenizer comparison, prediction and transparent model evaluation. Cost prices in the demonstration are illustrative.

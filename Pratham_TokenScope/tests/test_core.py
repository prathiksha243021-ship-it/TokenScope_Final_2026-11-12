import pandas as pd

from src.core import clean_corpus, clean_text, estimate_cost, load_corpus, text_features


def test_cleaning_and_features():
    assert clean_text(" A   test ") == "A test"
    assert text_features("नमस्ते")["n_bytes"] > text_features("hello")["n_bytes"]


def test_cost_formula():
    assert estimate_cost(1000, .5, 100, 2, 8) == .6


def test_clean_corpus_removes_bad_rows_and_keeps_audit_columns():
    rows = [
        {"sentence_id": 1, "lang_code": "eng_Latn", "text": "  A   test  ", "tokenizer": "tok", "token_count": 3},
        {"sentence_id": 1, "lang_code": "eng_Latn", "text": "duplicate", "tokenizer": "tok", "token_count": 4},
        {"sentence_id": 2, "lang_code": "eng_Latn", "text": " ", "tokenizer": "tok", "token_count": 2},
        {"sentence_id": 3, "lang_code": "eng_Latn", "text": "valid", "tokenizer": "tok", "token_count": 0},
    ]
    cleaned, report, quality = clean_corpus(pd.DataFrame(rows))
    assert len(cleaned) == 1
    assert cleaned.iloc[0].cleaned_text == "A test"
    assert report["duplicate_measurement_keys_removed"] == 1
    assert report["blank_rows_removed"] == 1
    assert report["invalid_token_counts_removed"] == 1
    assert {"raw_text", "cleaned_text", "text_length_outlier", "token_count_outlier"}.issubset(cleaned.columns)
    assert not quality.empty


def test_packaged_dataset_is_complete_after_cleaning():
    cleaned, report, quality = clean_corpus(load_corpus())
    assert len(cleaned) == 3840
    assert report["complete_aligned_cases"] == 240
    assert report["incomplete_cases"] == 0
    assert report["languages"] == 8
    assert report["tokenizers"] == 2
    assert len(quality) == 8

from src.core import build_model, clean_corpus, load_corpus, save_artifacts, tokenize_corpus


if __name__ == "__main__":
    cleaned, cleaning_report, quality = clean_corpus(load_corpus())
    data = tokenize_corpus(cleaned)
    model, metrics, evaluated = build_model(data)
    save_artifacts(data, model, metrics, evaluated, cleaning_report, quality)
    print("TokenScope pipeline complete")
    print("Cleaning report", cleaning_report)
    print(metrics)

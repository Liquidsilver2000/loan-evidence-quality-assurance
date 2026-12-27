# Technical documentation

Generate four fictional evidence categories and independently drop packet items at random. Train TF-IDF word/bi-gram features with logistic regression using a stratified 75/25 document holdout. Report accuracy and macro F1 alongside a majority-class baseline, then fit a separate final classifier on all synthetic snippets for confidence-routing examples. Missing-document summaries are computed from packet records, not inferred from classifier scores.

The demo does not OCR, validate document authenticity, use external language models, or store real documents. Tests cover deterministic generation, classifier output ranges, and low-confidence routing. Run `pytest -q` and `ruff check .`; launch with `streamlit run app.py`.

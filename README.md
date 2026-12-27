# Loan Evidence Extraction & Quality Assurance

A local synthetic workbench for classifying short loan-document text snippets and checking packet completeness. It routes uncertain snippets to human verification and does not perform OCR or automated lending review.

## Business problem and objectives

Loan reviewers need to identify evidence types and missing packet items without relying on a generic document-extraction claim. This demo uses synthetic text and explicit review routing.

- Generate reproducible packets with four fictional required document types.
- Train a TF-IDF/logistic-regression classifier and compare it with a majority baseline.
- Route low-confidence outputs to priority human verification.
- Report packet completeness separately from document classification.

## Technical methodology and evaluation

A stratified 75/25 document holdout reports accuracy and macro F1. A final classifier is fit on all generated snippets for scenario scoring; holdout metrics remain separate. Confidence is a routing signal, not a calibrated extraction guarantee. Metrics are computed from generated examples at runtime.

## Architecture and technology

See [architecture.mmd](assets/diagrams/architecture.mmd). The app uses Python, pandas, NumPy, scikit-learn TF-IDF, Streamlit, and Plotly.

## Application screenshot

![Application screenshot](assets/screenshots/application.png)

*Overview: synthetic evidence-extraction controls, completeness KPIs, and classification results.*

![Packet completeness](assets/screenshots/02_analytical_workflow.png)

*Packet completeness: reviews the required-document checklist for the synthetic loan packets.*

## Repository structure

`app.py` implements the user interface; `src/model.py` generates text, classifies evidence, and summarizes packets; `tests/` covers repeatability and review routing; `docs/` contains all supporting documentation.

## Installation and local execution

Use Python 3.11–3.13 in a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
streamlit run app.py
```

## Synthetic data, limitations, and responsible use

Text, packet IDs, document types, and missing evidence are fictional. The model does not perform OCR, authenticate documents, extract real PII, or verify loan eligibility. Human review is required for every real document and decision.

## Testing and quality checks

Run `pytest -q`, `ruff check .`, and `uv audit --locked`.

## Future enhancements

Add reviewed OCR interfaces, evidence provenance, document-level calibration, and a secure audited human-review workflow using approved data.

Author: Sital Nayee

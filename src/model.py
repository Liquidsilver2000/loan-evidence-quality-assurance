"""Synthetic loan-document classification, confidence routing, and packet checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

DOCUMENT_TEXT = {
    "income_proof": [
        "gross pay period deductions net earnings employer payroll",
        "salary year to date withholding pay frequency compensation",
        "employment wages direct deposit annual earnings statement",
    ],
    "bank_statement": [
        "opening balance deposits withdrawals closing balance account",
        "transaction ledger posted date merchant debit credit balance",
        "statement period deposits service charge available funds",
    ],
    "identity": [
        "government photo identification date of birth issuing authority",
        "identity document legal name expiration date document number",
        "verified name address identification card issue date",
    ],
    "loan_application": [
        "requested amount loan purpose term applicant declarations",
        "application household obligations requested payment consent",
        "borrower requested financing purpose signature date",
    ],
}
REQUIRED_DOCUMENTS = tuple(DOCUMENT_TEXT)


def generate_document_corpus(
    n_packets: int = 240, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create fictional document text and loan-packet completeness labels."""
    if n_packets < 80:
        raise ValueError("n_packets must be at least 80.")
    rng = np.random.default_rng(random_state)
    documents: list[dict[str, str]] = []
    packets: list[dict[str, object]] = []
    for packet_number in range(1, n_packets + 1):
        packet_id = f"PKT-{packet_number:05d}"
        missing: list[str] = []
        for doc_type, phrase_bank in DOCUMENT_TEXT.items():
            if rng.random() < 0.20:
                missing.append(doc_type)
                continue
            phrase = str(rng.choice(phrase_bank))
            context = rng.choice(
                ["reviewed copy", "monthly record", "supporting evidence"]
            )
            text = (
                f"{phrase} {context} period {rng.integers(1, 13)} "
                f"reference {rng.integers(100, 999)}"
            )
            documents.append(
                {
                    "document_id": f"DOC-{len(documents) + 1:06d}",
                    "packet_id": packet_id,
                    "document_type": doc_type,
                    "document_text": text,
                }
            )
        packets.append(
            {
                "packet_id": packet_id,
                "required_document_count": len(REQUIRED_DOCUMENTS),
                "present_document_count": len(REQUIRED_DOCUMENTS) - len(missing),
                "missing_document_types": ", ".join(missing) if missing else "None",
                "complete_packet": not missing,
            }
        )
    return pd.DataFrame(documents), pd.DataFrame(packets)


def train_document_classifier(
    documents: pd.DataFrame, random_state: int = 42
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Evaluate a TF-IDF classifier on held-out documents, then fit for scenario scoring."""
    train_text, test_text, train_y, test_y = train_test_split(
        documents["document_text"],
        documents["document_type"],
        test_size=0.25,
        random_state=random_state,
        stratify=documents["document_type"],
    )
    model = make_pipeline(
        TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=5_000,
            stop_words="english",
            strip_accents="unicode",
        ),
        LogisticRegression(max_iter=800, class_weight="balanced", random_state=random_state),
    )
    model.fit(train_text, train_y)
    holdout_prediction = model.predict(test_text)
    majority_label = train_y.value_counts().idxmax()
    metrics = {
        "holdout_accuracy": float(accuracy_score(test_y, holdout_prediction)),
        "holdout_macro_f1": float(
            f1_score(test_y, holdout_prediction, average="macro", zero_division=0)
        ),
        "baseline_accuracy": float((test_y == majority_label).mean()),
    }
    final_model = make_pipeline(
        TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=5_000,
            stop_words="english",
            strip_accents="unicode",
        ),
        LogisticRegression(max_iter=800, class_weight="balanced", random_state=random_state),
    )
    final_model.fit(documents["document_text"], documents["document_type"])
    scored = documents.copy()
    probabilities = final_model.predict_proba(documents["document_text"])
    scored["predicted_document_type"] = final_model.predict(documents["document_text"])
    scored["classification_confidence"] = probabilities.max(axis=1)
    return scored, metrics


def route_for_human_review(
    scored: pd.DataFrame, confidence_threshold: float = 0.60
) -> pd.DataFrame:
    """Route low-confidence classifications for a human rather than auto-processing."""
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold must be between 0 and 1.")
    result = scored.copy()
    result["review_route"] = np.where(
        result["classification_confidence"] >= confidence_threshold,
        "Reviewer confirmation",
        "Priority human verification",
    )
    return result

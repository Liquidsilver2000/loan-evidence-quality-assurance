from src.model import (
    generate_document_corpus,
    route_for_human_review,
    train_document_classifier,
)


def test_synthetic_document_and_packet_generation_is_reproducible():
    first = generate_document_corpus(100, random_state=7)
    second = generate_document_corpus(100, random_state=7)
    assert first[0].equals(second[0])
    assert first[1].equals(second[1])
    assert first[1]["complete_packet"].dtype == bool


def test_classifier_scores_documents_and_routes_low_confidence_to_review():
    documents, _ = generate_document_corpus(120, random_state=11)
    scored, metrics = train_document_classifier(documents, random_state=11)
    routed = route_for_human_review(scored, confidence_threshold=0.99)
    assert len(routed) == len(documents)
    assert routed["classification_confidence"].between(0, 1).all()
    assert routed["review_route"].eq("Priority human verification").any()
    assert 0 <= metrics["holdout_macro_f1"] <= 1

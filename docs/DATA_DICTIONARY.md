# Data dictionary

All data is generated synthetically at runtime.

| Field | Meaning |
|---|---|
| `document_id`, `packet_id` | Synthetic record identifiers |
| `document_type` | Synthetic category for model training/evaluation |
| `document_text` | Fictional short text snippet; contains no real PII |
| `predicted_document_type` | Final-model scenario prediction |
| `classification_confidence` | Maximum class score, not calibrated certainty |
| `review_route` | Human confirmation route based on confidence |
| `required_document_count` | Fictional required evidence count per packet |
| `present_document_count` | Number of synthetic types present |
| `missing_document_types` | Missing required categories or `None` |
| `complete_packet` | Whether all required fictional types are present |

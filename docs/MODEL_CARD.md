# Model card — synthetic document-type classifier

**Intended use:** Educational classification and human-review routing on fictional text.

**Inappropriate use:** Real OCR, identity verification, document authenticity, credit decisions, or automatic packet approval.

**Data:** Seeded synthetic snippets in four categories; no real documents or PII.

**Method and evaluation:** TF-IDF word/bi-gram vectorization plus class-weighted logistic regression. Stratified holdout accuracy and macro F1 are compared to majority-class accuracy. The final scenario model is fit on all generated records.

**Limitations and ethics:** Synthetic language is simple and not representative of real documents, languages, layouts, or populations. Confidence is not calibrated. Every real evidence item requires secure processing and qualified human review.

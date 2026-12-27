"""Interactive synthetic loan evidence classification and packet QA."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.model import (
    generate_document_corpus,
    route_for_human_review,
    train_document_classifier,
)

st.set_page_config(page_title="Loan Evidence Quality Assurance", page_icon="D", layout="wide")
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] { background: #07111f; color: #eef5ff; }
    [data-testid="stSidebar"] { background: #0d1b2a; }
    .lab-banner { border: 1px solid #20cddd; border-radius: 16px; padding: 1.1rem 1.4rem;
        background: linear-gradient(115deg, #102235, #0b1524); margin-bottom: 1.2rem; }
    .lab-kicker { color: #20cddd; letter-spacing: .16em; font-size: .72rem; font-weight: 700; }
    div[data-testid="stMetric"] { background: #102235; border: 1px solid #1a5663;
        border-radius: 12px; padding: .8rem; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    """
    <div class="lab-banner">
      <div class="lab-kicker">THE PREDICTIVE INTELLIGENCE LAB / PROJECT 07</div>
      <h1>Loan Evidence Extraction &amp; Quality Assurance</h1>
      <p>Classify fictional document text and surface missing or uncertain evidence for review.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.warning(
    "Synthetic text only. This demo does not perform OCR, extract real personal information, "
    "validate loan evidence, or make lending decisions."
)

with st.sidebar:
    st.header("Scenario controls")
    packet_count = st.slider("Synthetic loan packets", 100, 600, 250, step=50)
    seed = st.number_input("Random seed", min_value=0, max_value=99_999, value=42)
    threshold = st.slider(
        "Human-verification confidence threshold", 0.35, 0.98, 0.92, step=0.01
    )

documents, packets = generate_document_corpus(
    n_packets=packet_count, random_state=int(seed)
)
scored, metrics = train_document_classifier(documents, random_state=int(seed))
routed = route_for_human_review(scored, confidence_threshold=float(threshold))
priority_share = routed["review_route"].eq("Priority human verification").mean()
complete_share = packets["complete_packet"].mean()

kpis = st.columns(4)
kpis[0].metric("Holdout accuracy", f"{metrics['holdout_accuracy']:.1%}")
kpis[1].metric("Holdout macro F1", f"{metrics['holdout_macro_f1']:.3f}")
kpis[2].metric("Complete packets", f"{complete_share:.1%}")
kpis[3].metric("Priority verification", f"{priority_share:.1%}")

review_tab, packet_tab, workflow_tab = st.tabs(
    ["Evidence review", "Packet completeness", "Technical workflow"]
)
with review_tab:
    left, right = st.columns(2)
    with left:
        type_counts = routed["predicted_document_type"].value_counts().rename_axis(
            "document_type"
        ).reset_index(name="documents")
        fig = px.bar(
            type_counts,
            x="document_type",
            y="documents",
            color="document_type",
            title="Predicted evidence categories",
            color_discrete_sequence=["#20cddd", "#f5a742", "#61d9a5", "#ff8b72"],
        )
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.histogram(
            routed,
            x="classification_confidence",
            color="review_route",
            nbins=24,
            title="Classification confidence and review routing",
            color_discrete_sequence=["#20cddd", "#ff8b72"],
        )
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
    st.dataframe(
        routed.sort_values("classification_confidence").head(60),
        width="stretch",
        hide_index=True,
    )

with packet_tab:
    st.subheader("Required-document checklist")
    st.dataframe(
        packets.sort_values(["complete_packet", "present_document_count"]).head(100),
        width="stretch",
        hide_index=True,
    )
    st.caption("A packet is complete only when all four fictional evidence types are present.")

with workflow_tab:
    st.subheader("Evidence classification and QA sequence")
    st.markdown(
        """
        1. Generate fictional packets and text snippets for four evidence types.
        2. Hold out stratified examples; fit word/bi-gram TF-IDF and logistic regression.
        3. Report holdout accuracy and macro F1 against a majority-class baseline.
        4. Refit on the generated corpus and route low-confidence snippets to people.
        5. Inspect packet-level missing evidence separately from document classification.
        """
    )
    st.info(
        f"Majority-class holdout accuracy: {metrics['baseline_accuracy']:.1%}. "
        "No OCR, external language model, or real document source is used."
    )

left, right = st.columns(2)
left.download_button(
    "Download synthetic document examples",
    data=routed.to_csv(index=False).encode("utf-8"),
    file_name="synthetic_loan_document_review.csv",
    mime="text/csv",
)
right.download_button(
    "Download packet completeness",
    data=packets.to_csv(index=False).encode("utf-8"),
    file_name="synthetic_packet_completeness.csv",
    mime="text/csv",
)
st.caption(
    "All document text, packet contents, predictions, and completeness labels are synthetic."
)

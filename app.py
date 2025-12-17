import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from ml_utils import (
    DEFAULT_CATEGORIES,
    analyze_review,
    cluster_vectors,
)
from neo4j_utils import fetch_all_reviews, save_review, init_constraints


st.set_page_config(
    page_title="Sentiment Review & Clusters",
    page_icon="💬",
    layout="wide",
)


@st.cache_resource
def _init_db_once() -> bool:
    """Initialize Neo4j constraints once per app session."""
    try:
        init_constraints()
        return True
    except Exception:
        # We show errors later in the UI
        return False


def main() -> None:
    st.title("Sentiment Review & 3D Clustering")
    st.write(
        "Analyze user opinions into categories like **travel**, **food**, **kdrama**, "
        "**music**, **mood**, etc., store them in **Neo4j**, and explore them as "
        "3D vectors clustered in space."
    )

    db_ok = _init_db_once()

    with st.sidebar:
        st.header("Settings")
        st.markdown("**Neo4j status**")
        if db_ok:
            st.success("Neo4j constraints initialized.")
        else:
            st.warning("Could not initialize Neo4j constraints. Check connection/settings.")

        n_clusters = st.slider(
            "Number of clusters",
            min_value=2,
            max_value=8,
            value=3,
            help="How many groups to cluster reviews into for the 3D plot.",
        )

    st.subheader("1. Add your view")

    col1, col2 = st.columns(2)

    with col1:
        name = st.text_input("Your name", value="", placeholder="e.g., Muskan")
        categories = st.multiselect(
            "Pick one or more categories",
            DEFAULT_CATEGORIES,
            default=["life"],
            help="You can select multiple categories like travel, food, kdrama, music, etc.",
        )
    with col2:
        text = st.text_area(
            "Share your view / experience",
            height=150,
            placeholder="Write your thoughts here...",
        )

    if st.button("Analyze & Save"):
        if not text.strip():
            st.error("Please write something in the view text before analyzing.")
        else:
            with st.spinner("Analyzing sentiment, creating vector and saving to Neo4j..."):
                try:
                    analysis = analyze_review(name=name, text=text, categories=categories)
                    save_review(
                        name=analysis.name or "Anonymous",
                        text=analysis.text,
                        categories=analysis.categories,
                        sentiment_label=analysis.sentiment.label,
                        sentiment_score=analysis.sentiment.score,
                        vector3d=analysis.vector3d,
                    )
                except Exception as e:
                    st.error(f"Error while saving or analyzing: {e}")
                else:
                    st.success("Review analyzed and saved successfully!")
                    st.markdown("**Generated Review Summary**")
                    st.write(analysis.generated_review)

                    st.markdown("**Sentiment details**")
                    st.json(
                        {
                            "label": analysis.sentiment.label,
                            "score": round(analysis.sentiment.score, 4),
                            "raw": analysis.sentiment.details,
                        }
                    )

                    st.markdown("**3D vector (x, y, z)**")
                    x, y, z = analysis.vector3d.tolist()
                    st.code(f"[{x:.4f}, {y:.4f}, {z:.4f}]", language="text")

    st.subheader("2. Explore all users' reviews in 3D")

    try:
        records = list(fetch_all_reviews())
    except Exception as e:
        st.error(f"Could not connect to Neo4j or fetch data: {e}")
        return

    if not records:
        st.info("No reviews stored yet. Add your first review above to see the 3D clusters.")
        return

    vectors = np.stack([r.vector3d for r in records], axis=0)
    labels, _ = cluster_vectors(vectors, n_clusters=n_clusters)

    data = []
    for rec, label in zip(records, labels):
        data.append(
            {
                "review_id": rec.review_id,
                "name": rec.name,
                "text": rec.text,
                "categories": ", ".join(rec.categories),
                "sentiment": rec.sentiment_label,
                "sentiment_score": rec.sentiment_score,
                "cluster": int(label),
                "x": float(rec.vector3d[0]),
                "y": float(rec.vector3d[1]),
                "z": float(rec.vector3d[2]),
            }
        )

    df = pd.DataFrame(data)

    st.markdown("**Clustered reviews** (table)")
    st.dataframe(
        df[["name", "categories", "sentiment", "sentiment_score", "cluster"]],
        use_container_width=True,
    )

    st.markdown("**3D cluster visualization**")
    fig = px.scatter_3d(
        df,
        x="x",
        y="y",
        z="z",
        color="cluster",
        hover_data=["name", "categories", "sentiment"],
        symbol="sentiment",
        opacity=0.85,
        height=650,
    )
    fig.update_traces(marker=dict(size=6))
    fig.update_layout(margin=dict(l=0, r=0, t=30, b=0))

    st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()



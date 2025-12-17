import functools
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
from nltk.sentiment import SentimentIntensityAnalyzer
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


DEFAULT_CATEGORIES = [
    "travel",
    "food",
    "cafe",
    "kdrama",
    "movies",
    "music",
    "meme",
    "life",
    "mood",
    "routine",
    "restaurant",
    "car",
    "fashion",
    "outfit",
]


@functools.lru_cache(maxsize=1)
def get_sentiment_analyzer() -> SentimentIntensityAnalyzer:
    """Lazily create NLTK VADER sentiment analyzer."""
    return SentimentIntensityAnalyzer()


@functools.lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Lazily load sentence transformer model for embeddings."""
    return SentenceTransformer("all-MiniLM-L6-v2")


@dataclass
class SentimentResult:
    score: float
    label: str
    details: dict


@dataclass
class ReviewAnalysis:
    name: str
    text: str
    categories: List[str]
    sentiment: SentimentResult
    embedding: np.ndarray
    vector3d: np.ndarray
    generated_review: str


def analyze_sentiment(text: str) -> SentimentResult:
    """Return sentiment score and label using VADER."""
    analyzer = get_sentiment_analyzer()
    scores = analyzer.polarity_scores(text or "")
    compound = scores["compound"]
    if compound >= 0.2:
        label = "Positive"
    elif compound <= -0.2:
        label = "Negative"
    else:
        label = "Neutral"
    return SentimentResult(score=compound, label=label, details=scores)


def embed_text(text: str) -> np.ndarray:
    """Get high dimensional sentence embedding."""
    model = get_embedding_model()
    emb = model.encode(text or "", normalize_embeddings=True)
    return np.asarray(emb, dtype=np.float32)


def reduce_to_3d(vectors: np.ndarray) -> np.ndarray:
    """
    Reduce embeddings to 3D using PCA.

    If there are fewer than 3 dimensions already, pad with zeros.
    """
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    n_samples, n_features = vectors.shape
    if n_features <= 3:
        # Pad to exactly 3 dimensions
        padded = np.zeros((n_samples, 3), dtype=np.float32)
        padded[:, :n_features] = vectors
        return padded
    # If too few samples for 3D PCA, just take first 3 dimensions
    if n_samples < 3:
        return vectors[:, :3]
    pca = PCA(n_components=3, random_state=42)
    return pca.fit_transform(vectors)


def generate_review_text(
    name: str, text: str, categories: List[str], sentiment: SentimentResult
) -> str:
    """Create a friendly natural language review summary."""
    name_part = name.strip() or "This user"
    cats = [c.lower() for c in categories] or ["life"]
    cats_str = ", ".join(cats[:-1]) + f" and {cats[-1]}" if len(cats) > 1 else cats[0]

    base = f"{name_part} shared a {sentiment.label.lower()} experience about {cats_str}."
    if sentiment.label == "Positive":
        mood = "They seem really happy and satisfied"
    elif sentiment.label == "Negative":
        mood = "They seem disappointed or unsatisfied"
    else:
        mood = "Their feelings are mixed or neutral overall"

    snippet = text.strip()
    if len(snippet) > 220:
        snippet = snippet[:217].rsplit(" ", 1)[0] + "..."

    return f"{base} {mood}. Here is what they said: \"{snippet}\""


def analyze_review(
    name: str, text: str, categories: Optional[List[str]] = None
) -> ReviewAnalysis:
    """Full pipeline: sentiment, embedding, 3D vector and generated text."""
    categories = categories or []
    sentiment = analyze_sentiment(text)
    embedding = embed_text(text)
    vector3d = reduce_to_3d(embedding)[0]
    gen = generate_review_text(name, text, categories, sentiment)
    return ReviewAnalysis(
        name=name.strip(),
        text=text,
        categories=categories,
        sentiment=sentiment,
        embedding=embedding,
        vector3d=vector3d,
        generated_review=gen,
    )


def cluster_vectors(
    vectors3d: np.ndarray, n_clusters: int
) -> Tuple[np.ndarray, KMeans]:
    """Cluster 3D vectors using KMeans."""
    if vectors3d.ndim == 1:
        vectors3d = vectors3d.reshape(1, -1)
    n_samples = vectors3d.shape[0]
    if n_samples == 0:
        raise ValueError("No vectors provided for clustering.")
    # Clamp n_clusters to a reasonable range
    n_clusters = max(1, min(n_clusters, n_samples))
    if n_clusters == 1:
        labels = np.zeros(n_samples, dtype=int)
        dummy_model = KMeans(n_clusters=1, n_init=1)
        dummy_model.cluster_centers_ = np.mean(vectors3d, axis=0, keepdims=True)
        return labels, dummy_model
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(vectors3d)
    return labels, model



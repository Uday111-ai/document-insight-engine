from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load embedding model ONCE
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


def rank_sentences(
    sentences: List[str],
    top_k: int = 5
) -> List[str]:
    """
    Rank sentences based on semantic similarity to
    research/insight-oriented intent.
    """

    if not sentences:
        return []

    # Reference intent keywords (semantic anchor)
    intent_phrases = [
        "results",
        "conclusion",
        "we found",
        "our findings",
        "significant improvement",
        "performance",
        "accuracy",
        "experimental results",
        "key contribution",
    ]

    # Encode intent phrases and sentences
    intent_embedding = embedding_model.encode(
        intent_phrases,
        convert_to_numpy=True
    ).mean(axis=0)

    sentence_embeddings = embedding_model.encode(
        sentences,
        convert_to_numpy=True
    )

    # Compute cosine similarity
    similarity_scores = cosine_similarity(
        [intent_embedding],
        sentence_embeddings
    )[0]

    # ✅ FIXED LINE: rank sentences by similarity (highest first)
    ranked_indices = np.argsort(similarity_scores)[::-1]

    # Select top-k sentences
    top_sentences = [
        sentences[i] for i in ranked_indices[:top_k]
    ]

    return top_sentences

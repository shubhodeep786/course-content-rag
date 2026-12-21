"""Semantic retrieval with a floor: passages that are not close enough are not returned."""

from llama_index.core import VectorStoreIndex

# Cosine similarity. Set from config/eval/calibration.yml; recalibrate after changing model or chunker.
MIN_SCORE = 0.635


def search(index: VectorStoreIndex, question: str, top_k: int = 3, min_score: float = MIN_SCORE) -> list:
    hits = index.as_retriever(similarity_top_k=top_k).retrieve(question)
    return [h for h in hits if h.score is not None and h.score >= min_score]

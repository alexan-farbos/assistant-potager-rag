"""Reranking: take more candidates from semantic search, then reorder them with a cross-encoder that reads the question and each chunk together."""

from functools import lru_cache

from sentence_transformers import CrossEncoder

from config import RERANK_CANDIDATES, RERANK_MODEL
from search import search


@lru_cache(maxsize=None)
def load_reranker():
    """Load the cross-encoder once, then keep it in memory."""
    # 512 tokens : la longueur maximale que le modèle sait lire (question + chunk ensemble)
    return CrossEncoder(RERANK_MODEL, max_length=512)


def rerank_search(question, model, chunk_size, top_k):
    """Retrieve RERANK_CANDIDATES chunks with semantic search, score each (question, chunk) pair, and return the top_k."""
    candidates = search(question, model, chunk_size, max(RERANK_CANDIDATES, top_k))
    # Le cross-encodeur lit chaque paire (question, chunk) et renvoie une note : plus elle est haute, plus le chunk est pertinent
    scores = load_reranker().predict([(question, hit["content"]) for hit in candidates])
    ranked = sorted(zip(candidates, scores), key=lambda pair: pair[1], reverse=True)[:top_k]
    # Le champ "similarity" contient ici la note du cross-encodeur (elle n'est pas entre 0 et 1)
    return [{**hit, "similarity": float(score)} for hit, score in ranked]

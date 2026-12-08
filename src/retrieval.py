"""Single entry point to retrieve chunks with one of the tested methods."""

from hybrid import hybrid_search
from rerank import rerank_search
from search import search

# Méthodes de recherche disponibles
RETRIEVAL_MODES = ["semantic", "hybrid", "rerank"]


def retrieve(question, model, chunk_size, top_k, mode="semantic"):
    """Retrieve the top_k chunks with the chosen method: 'semantic', 'hybrid' (+ BM25) or 'rerank' (+ cross-encoder)."""
    if mode == "hybrid":
        return hybrid_search(question, model, chunk_size, top_k)
    if mode == "rerank":
        return rerank_search(question, model, chunk_size, top_k)
    if mode == "semantic":
        return search(question, model, chunk_size, top_k)
    raise ValueError(f"Méthode de recherche inconnue : {mode} (choix possibles : {', '.join(RETRIEVAL_MODES)})")

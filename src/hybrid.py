"""Hybrid retrieval: combine semantic search (embeddings) and keyword search (BM25) with Reciprocal Rank Fusion."""

import json
import re
import unicodedata
from functools import lru_cache

from rank_bm25 import BM25Okapi

from config import CHUNKS_DIR
from search import search

# Nombre de candidats pris dans chaque liste (sémantique et mots-clés) avant la fusion
CANDIDATES_PER_METHOD = 20

# Constante de la fusion RRF : 60 est la valeur proposée par les auteurs de la méthode, et la plus utilisée
RRF_K = 60

# Mots trop fréquents pour aider à trouver un passage (sans accents, comme après la tokenisation)
FRENCH_STOPWORDS = {
    "le", "la", "les", "un", "une", "des", "du", "de", "au", "aux", "et", "ou", "en", "dans", "pour", "par",
    "sur", "sous", "avec", "sans", "que", "qui", "quoi", "dont", "est", "sont", "etre", "avoir", "ai", "as",
    "il", "elle", "ils", "elles", "on", "je", "tu", "nous", "vous", "me", "te", "se", "mon", "ma", "mes",
    "ton", "ta", "tes", "son", "sa", "ses", "notre", "votre", "leur", "leurs", "ce", "cet", "cette", "ces",
    "ne", "pas", "plus", "tres", "bien", "faut", "fait", "faire", "peut", "peux", "quand", "comment",
    "quel", "quelle", "quels", "quelles", "pourquoi", "combien", "est-ce", "si", "mais", "donc", "car",
}


def tokenize(text):
    """Split a text into simplified words for BM25: lowercase, no accents, no stopwords, no simple plural."""
    # Retire les accents : "récolte" et "recolte" deviennent le même mot
    text = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode("ascii")
    tokens = []
    for word in re.findall(r"[a-z0-9]+", text):
        if len(word) < 2 or word in FRENCH_STOPWORDS:
            continue
        # Pluriel simple : "gourmands" devient "gourmand", "choux" devient "chou"
        if len(word) > 3 and word.endswith(("s", "x")):
            word = word[:-1]
        tokens.append(word)
    return tokens


@lru_cache(maxsize=None)
def load_keyword_index(chunk_size):
    """Read the chunks of one size and build their BM25 index (done once, then kept in memory)."""
    path = CHUNKS_DIR / f"chunks_{chunk_size}w.jsonl"
    chunks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    # On indexe le contenu complet, en-tête de contexte compris (titre du document, section, sous-titre)
    bm25 = BM25Okapi([tokenize(chunk["content"]) for chunk in chunks])
    return chunks, bm25


def to_hit(chunk, score):
    """Turn a chunk into the same format as the results of semantic search."""
    # Les mêmes métadonnées que dans ChromaDB : sans le texte, et sans les valeurs vides
    metadata = {key: value for key, value in chunk.items() if key not in ("text", "content") and value is not None}
    return {"chunk_id": chunk["chunk_id"], "similarity": score, "metadata": metadata, "content": chunk["content"]}


def keyword_search(question, chunk_size, top_k):
    """Return the top_k chunks with the best BM25 score for the question."""
    chunks, bm25 = load_keyword_index(chunk_size)
    scores = bm25.get_scores(tokenize(question))
    best = sorted(range(len(chunks)), key=lambda index: scores[index], reverse=True)[:top_k]
    return [to_hit(chunks[index], float(scores[index])) for index in best]


def hybrid_search(question, model, chunk_size, top_k):
    """Merge the semantic and keyword rankings with Reciprocal Rank Fusion and return the top_k chunks."""
    semantic_hits = search(question, model, chunk_size, CANDIDATES_PER_METHOD)
    keyword_hits = keyword_search(question, chunk_size, CANDIDATES_PER_METHOD)

    # RRF : chaque liste donne 1 / (60 + rang) à ses chunks ; un chunk bien classé dans les deux listes cumule
    fused_scores = {}
    hits_by_id = {}
    for hits in (semantic_hits, keyword_hits):
        for rank, hit in enumerate(hits, start=1):
            fused_scores[hit["chunk_id"]] = fused_scores.get(hit["chunk_id"], 0) + 1 / (RRF_K + rank)
            hits_by_id.setdefault(hit["chunk_id"], hit)

    best_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)[:top_k]
    # Le champ "similarity" contient ici le score de fusion (plus il est haut, mieux le chunk est classé)
    return [{**hits_by_id[chunk_id], "similarity": fused_scores[chunk_id]} for chunk_id in best_ids]


def retrieve(question, model, chunk_size, top_k, mode):
    """Retrieve the top_k chunks with the chosen method: 'semantic' (embeddings only) or 'hybrid' (embeddings + BM25)."""
    if mode == "hybrid":
        return hybrid_search(question, model, chunk_size, top_k)
    return search(question, model, chunk_size, top_k)

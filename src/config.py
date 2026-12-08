"""Shared settings of the RAG pipeline (paths, embedding model, default values)."""

from pathlib import Path

# Dossiers du projet
PROJECT_DIR = Path(__file__).resolve().parent.parent
CHUNKS_DIR = PROJECT_DIR / "data" / "chunks"
INDEX_DIR = PROJECT_DIR / "data" / "index"

# Modèle d'embedding : gratuit, local, multilingue, limité à 512 tokens
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"

# Les modèles E5 attendent un préfixe différent pour les questions et pour les passages
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

# Modèle de reranking (cross-encodeur) : lit la question et le chunk ensemble pour noter leur pertinence
# Gratuit, local, multilingue, environ 0,1 milliard de paramètres, licence Apache 2.0
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
# Nombre de candidats de la recherche sémantique que le cross-encodeur reclasse
RERANK_CANDIDATES = 20

# Méthode de recherche utilisée par l'assistant : "semantic", "hybrid" (+ BM25) ou "rerank" (+ cross-encodeur)
# L'hybride a été écarté (R@4 de 80 % à 74 %, mesuré à l'étape 6)
# Le reranking est retenu : R@8 de 89 % à 94 %, MRR de 0,68 à 0,74, aucune question cassée, +0,17 s par question (mesuré à l'étape 6)
RETRIEVAL_MODE = "rerank"

# Valeurs par défaut : 250 mots est la plus grande taille qui tient dans 512 tokens (mesuré à l'étape 4)
DEFAULT_CHUNK_SIZE = 250
# k = 8 : exactitude 83 % -> 90 %, sans perte sur les refus ni la fidélité, coût +50 % (mesuré à l'étape 6)
DEFAULT_TOP_K = 8

# LLM qui rédige les réponses : Claude Haiku 5.5 (payant, environ 0,00015 $ par réponse)
# Gemini gratuit a été abandonné pour l'assistant : 20 requêtes par jour sur les modèles Flash et indisponibilités fréquentes
LLM_MODEL = "claude-haiku-5-5"
# Température basse : réponses factuelles et stables plutôt que créatives
LLM_TEMPERATURE = 0.2
# Longueur maximale d'une réponse, en tokens (obligatoire pour Claude)
# 500 était trop juste : une réponse (q012) a été coupée avant d'écrire le moindre texte, car la réflexion interne compte dans ce total
LLM_MAX_OUTPUT_TOKENS = 1500
# Niveau de réflexion des modèles Gemini (MINIMAL, LOW, MEDIUM, HIGH) ; None = réglage par défaut du modèle
LLM_THINKING_LEVEL = "LOW"

# Prix en dollars par million de tokens (entrée, sortie), pour estimer le coût de chaque réponse
# Source : page de tarifs d'Anthropic, relevée le 7 décembre 2026 (prompts de moins de 100 000 tokens)
LLM_PRICES_PER_MILLION_TOKENS = {
    "claude-haiku-5-5": (0.10, 0.50),
    # Claude Sonnet 5.5 : modèle plus puissant, testé pour comparaison (20 fois plus cher que Haiku)
    "claude-sonnet-5-5": (2.0, 10.0),
    # Niveau gratuit de Gemini : aucun coût
    "gemini-3.5-flash-lite": (0.0, 0.0),
}

# LLM « juge » de l'évaluation : un modèle d'une autre famille que l'assistant, pour limiter le biais d'auto-évaluation
JUDGE_MODEL = "gemini-3.5-flash-lite"

def collection_name(chunk_size, model_name=EMBEDDING_MODEL):
    """Return the ChromaDB collection name for a chunk size and a model, e.g. 'chunks_250w_multilingual-e5-small'."""
    return f"chunks_{chunk_size}w_{model_name.split('/')[-1]}"

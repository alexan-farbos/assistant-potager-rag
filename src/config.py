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

# Valeurs par défaut : 250 mots est la plus grande taille qui tient dans 512 tokens (mesuré à l'étape 4)
DEFAULT_CHUNK_SIZE = 250
DEFAULT_TOP_K = 4

# LLM qui rédige les réponses : Gemini, niveau gratuit (gemini-3.8-flash était saturé lors du premier test)
LLM_MODEL = "gemini-3.6-flash"
# Température basse : réponses factuelles et stables plutôt que créatives
LLM_TEMPERATURE = 0.2
# Niveau de réflexion du modèle (MINIMAL, LOW, MEDIUM, HIGH) ; None = réglage par défaut du modèle
LLM_THINKING_LEVEL = "LOW"


def collection_name(chunk_size, model_name=EMBEDDING_MODEL):
    """Return the ChromaDB collection name for a chunk size and a model, e.g. 'chunks_250w_multilingual-e5-small'."""
    return f"chunks_{chunk_size}w_{model_name.split('/')[-1]}"

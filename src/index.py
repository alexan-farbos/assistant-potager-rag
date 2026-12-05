"""Compute the embeddings of the chunks and store them in a ChromaDB index."""

import json
import sys
import time

import chromadb
from chromadb.errors import NotFoundError
from sentence_transformers import SentenceTransformer

from config import (
    CHUNKS_DIR,
    DEFAULT_CHUNK_SIZE,
    EMBEDDING_MODEL,
    INDEX_DIR,
    PASSAGE_PREFIX,
    collection_name,
)

# Nombre de chunks ajoutés à ChromaDB en une seule fois
BATCH_SIZE = 256


def load_chunks(chunk_size):
    """Read the chunk file of the given size (made by src/chunk.py)."""
    path = CHUNKS_DIR / f"chunks_{chunk_size}w.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def to_metadata(chunk):
    """Keep the chunk metadata that ChromaDB can store (it refuses empty values, so they are left out)."""
    # Le texte est stocké à part, comme "document" ; les valeurs vides (page des articles Wikipédia, sous-titre absent) sont retirées
    return {
        key: value
        for key, value in chunk.items()
        if key not in ("text", "content") and value is not None
    }


def build_index(chunk_size):
    """Embed every chunk of the given size and store it, with its metadata, in a ChromaDB collection."""
    chunks = load_chunks(chunk_size)
    print(f"{len(chunks)} chunks de {chunk_size} mots maximum à indexer")

    # Le premier lancement télécharge le modèle (quelques centaines de Mo), ensuite il est gardé en cache
    model = SentenceTransformer(EMBEDDING_MODEL)

    start = time.time()
    # normalize_embeddings=True ramène chaque vecteur à une longueur de 1, ce qui convient à la similarité cosinus
    embeddings = model.encode(
        [PASSAGE_PREFIX + chunk["content"] for chunk in chunks],
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=True,
    )
    print(f"Embeddings calculés en {time.time() - start:.0f} s, dimension {embeddings.shape[1]}")

    # PersistentClient enregistre l'index sur le disque, dans data/index/
    client = chromadb.PersistentClient(path=str(INDEX_DIR))
    name = collection_name(chunk_size)
    # On repart d'une collection vide à chaque construction, pour ne jamais mélanger deux versions
    try:
        client.delete_collection(name)
    except NotFoundError:
        pass
    collection = client.create_collection(name, configuration={"hnsw": {"space": "cosine"}})

    for first in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[first:first + BATCH_SIZE]
        collection.add(
            ids=[chunk["chunk_id"] for chunk in batch],
            embeddings=embeddings[first:first + BATCH_SIZE].tolist(),
            documents=[chunk["content"] for chunk in batch],
            metadatas=[to_metadata(chunk) for chunk in batch],
        )
    print(f"Terminé : {collection.count()} chunks dans la collection '{name}' ({INDEX_DIR})")


def main():
    """Build the index for the chunk size given on the command line (250 by default)."""
    # Exemple : python src/index.py 150
    chunk_size = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CHUNK_SIZE
    build_index(chunk_size)


if __name__ == "__main__":
    main()

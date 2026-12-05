"""Find the chunks closest to a question in the ChromaDB index (manual test of the retrieval)."""

import sys

import chromadb
from sentence_transformers import SentenceTransformer

from config import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TOP_K,
    EMBEDDING_MODEL,
    INDEX_DIR,
    QUERY_PREFIX,
    collection_name,
)


def search(question, model, chunk_size=DEFAULT_CHUNK_SIZE, top_k=DEFAULT_TOP_K):
    """Return the top_k chunks closest to the question, with their similarity and metadata."""
    client = chromadb.PersistentClient(path=str(INDEX_DIR))
    collection = client.get_collection(collection_name(chunk_size))

    # La question passe par le même modèle que les chunks, avec le préfixe des questions
    query_embedding = model.encode(QUERY_PREFIX + question, normalize_embeddings=True)
    results = collection.query(query_embeddings=[query_embedding.tolist()], n_results=top_k)

    hits = []
    for chunk_id, distance, metadata, content in zip(
        results["ids"][0], results["distances"][0], results["metadatas"][0], results["documents"][0]
    ):
        # ChromaDB renvoie une distance cosinus : similarité = 1 - distance (1 = même sens)
        hits.append({"chunk_id": chunk_id, "similarity": 1 - distance, "metadata": metadata, "content": content})
    return hits


def main():
    """Print the closest chunks for the question given on the command line."""
    # Exemple : python src/search.py "Quand semer les radis ?"
    question = " ".join(sys.argv[1:]) or "Quand semer les radis ?"
    model = SentenceTransformer(EMBEDDING_MODEL)

    print(f"Question : {question}\n")
    for rank, hit in enumerate(search(question, model), start=1):
        metadata = hit["metadata"]
        page = f", page {metadata['page']}" if "page" in metadata else ""
        excerpt = hit["content"].replace("\n", " ")[:300]
        print(f"{rank}. similarité {hit['similarity']:.3f} | {metadata['source']} | {metadata['title']}{page}")
        print(f"   Section : {metadata['section']}")
        print(f"   {excerpt}...\n")


if __name__ == "__main__":
    main()

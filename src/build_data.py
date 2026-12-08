"""Build all the data of the project in one command: download, clean, chunk and index the documents."""

import time

import chunk
import clean
import index
import ingest


def main():
    """Run the four preparation steps in order, then index every chunk size used by the evaluation."""
    start = time.time()
    print("=== 1/4 Téléchargement des documents ===")
    ingest.main()
    print("\n=== 2/4 Nettoyage et découpage en sections ===")
    clean.main()
    print("\n=== 3/4 Découpage en chunks ===")
    chunk.main()
    # On indexe toutes les tailles, pour pouvoir relancer l'évaluation de la recherche (150, 250 et 500 mots)
    for size_number, chunk_size in enumerate(chunk.CHUNK_SIZES, start=1):
        print(f"\n=== 4/4 Index des chunks de {chunk_size} mots ({size_number}/{len(chunk.CHUNK_SIZES)}) ===")
        index.build_index(chunk_size)
    print(f"\nDonnées prêtes en {time.time() - start:.0f} s. Lancez l'assistant avec : streamlit run app.py")


if __name__ == "__main__":
    main()

"""Count the tokens of every chunk with the embedding model's tokenizer, to check its 512-token limit."""

import json
from pathlib import Path

from transformers import AutoTokenizer

# Modèle d'embedding choisi à l'étape 4 et sa longueur maximale
MODEL_NAME = "intfloat/multilingual-e5-small"
MAX_TOKENS = 512

# Fichiers de chunks produits par src/chunk.py
CHUNKS_DIR = Path(__file__).resolve().parent.parent / "data" / "chunks"


def main():
    """Print, for each chunk size, the number of tokens per chunk and how many chunks exceed the limit."""
    # Le tokenizer découpe le texte en tokens exactement comme le fera le modèle (seuls quelques Mo sont téléchargés)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print(f"{'Fichier':22} {'Chunks':>7} {'Tokens moy.':>12} {'Tokens max':>11} {'> 512':>6} {'Tokens/mot':>11}")
    for path in sorted(CHUNKS_DIR.glob("chunks_*w.jsonl")):
        chunks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

        # On compte le texte tel qu'il sera donné au modèle : préfixe "passage: " + en-tête + texte
        token_counts = [len(tokenizer("passage: " + chunk["content"])["input_ids"]) for chunk in chunks]
        word_counts = [len(chunk["content"].split()) for chunk in chunks]

        average = sum(token_counts) / len(token_counts)
        too_long = sum(count > MAX_TOKENS for count in token_counts)
        tokens_per_word = sum(token_counts) / sum(word_counts)
        print(f"{path.name:22} {len(chunks):>7} {average:>12.0f} {max(token_counts):>11} {too_long:>6} {tokens_per_word:>11.2f}")


if __name__ == "__main__":
    main()

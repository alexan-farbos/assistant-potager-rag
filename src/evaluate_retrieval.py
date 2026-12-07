"""Evaluate the retrieval step: for each question, find the rank of the first retrieved chunk that contains an expected key passage."""

import csv
import re

from sentence_transformers import SentenceTransformer

from config import DEFAULT_TOP_K, EMBEDDING_MODEL, PROJECT_DIR
from search import search

# Jeu d'évaluation (versionné dans le dépôt) et dossier des résultats
EVAL_SET_PATH = PROJECT_DIR / "eval" / "eval_set.csv"
RESULTS_DIR = PROJECT_DIR / "eval" / "results"

# Configurations comparées : une collection ChromaDB par taille de chunk (construite avec src/index.py)
CHUNK_SIZES = [150, 250, 500]

# On récupère 10 chunks par question, ce qui permet de calculer le Recall pour toutes les valeurs de k jusqu'à 10
MAX_K = 10
REPORTED_K = [1, 3, 4, 5, 8, 10]


def normalize(text):
    """Make texts comparable: same apostrophe, single spaces, lowercase."""
    # Les PDF utilisent l'apostrophe typographique, Wikipédia l'apostrophe droite
    text = text.replace("’", "'")
    return re.sub(r"\s+", " ", text).lower()


def load_answerable_questions():
    """Read the evaluation set and keep the questions that have at least one key passage."""
    with EVAL_SET_PATH.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    questions = []
    for row in rows:
        # Plusieurs phrases-clés possibles, séparées par " | " : une seule suffit
        key_passages = [normalize(passage) for passage in row["key_passage"].split("|") if passage.strip()]
        if key_passages:
            questions.append({**row, "key_passages": [passage.strip() for passage in key_passages]})
    return questions


def first_relevant_rank(hits, key_passages):
    """Return the rank (1 = first) of the first chunk containing a key passage, or None if none does."""
    for rank, hit in enumerate(hits, start=1):
        content = normalize(hit["content"])
        if any(passage in content for passage in key_passages):
            return rank
    return None


def evaluate_configuration(model, chunk_size, questions):
    """Run every question against one index and record the rank of the first relevant chunk."""
    results = []
    for question in questions:
        hits = search(question["question"], model, chunk_size, MAX_K)
        results.append({
            "id": question["id"],
            "species": question["species"],
            "category": question["category"],
            "question": question["question"],
            "rank": first_relevant_rank(hits, question["key_passages"]),
        })
    return results


def summarize(results):
    """Compute Recall@k for each reported k, and the MRR (mean reciprocal rank)."""
    count = len(results)
    summary = {}
    for k in REPORTED_K:
        # Recall@k : part des questions dont le bon passage est dans les k premiers chunks
        summary[f"recall@{k}"] = sum(r["rank"] is not None and r["rank"] <= k for r in results) / count
    # MRR : 1 si le bon passage est 1er, 1/2 s'il est 2e, 1/3 s'il est 3e..., 0 s'il est absent des 10 premiers
    summary["mrr"] = sum(1 / r["rank"] for r in results if r["rank"] is not None) / count
    return summary


def save_results(results, chunk_size):
    """Save the rank of every question, to analyse the failures later."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"retrieval_{chunk_size}w.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "species", "category", "question", "rank"])
        writer.writeheader()
        writer.writerows(results)


def main():
    """Evaluate every chunk size and print a comparison table, then the failures of the default configuration."""
    questions = load_answerable_questions()
    model = SentenceTransformer(EMBEDDING_MODEL)
    print(f"{len(questions)} questions avec réponse attendue\n")

    header = f"{'Chunks':>8} " + " ".join(f"{'R@' + str(k):>6}" for k in REPORTED_K) + f" {'MRR':>6}"
    print(header)
    all_results = {}
    for chunk_size in CHUNK_SIZES:
        results = evaluate_configuration(model, chunk_size, questions)
        save_results(results, chunk_size)
        all_results[chunk_size] = results
        summary = summarize(results)
        scores = " ".join(f"{summary[f'recall@{k}']:>6.0%}" for k in REPORTED_K)
        print(f"{str(chunk_size) + ' mots':>8} {scores} {summary['mrr']:>6.2f}")

    # Liste des échecs de la configuration par défaut (bon passage absent des k premiers chunks)
    print(f"\nQuestions dont le bon passage n'est pas dans les {DEFAULT_TOP_K} premiers (chunks de 250 mots) :")
    for result in all_results[250]:
        if result["rank"] is None or result["rank"] > DEFAULT_TOP_K:
            rank = "absent des 10" if result["rank"] is None else f"rang {result['rank']}"
            print(f"  {result['id']} ({rank}) : {result['question']}")


if __name__ == "__main__":
    main()

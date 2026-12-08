"""Evaluate the retrieval step: for each question, find the rank of the first retrieved chunk that contains an expected key passage."""

import csv
import re
import statistics
import time

from sentence_transformers import SentenceTransformer

from config import DEFAULT_TOP_K, EMBEDDING_MODEL, PROJECT_DIR
from retrieval import RETRIEVAL_MODES, retrieve

# Jeu d'évaluation (versionné dans le dépôt) et dossier des résultats
EVAL_SET_PATH = PROJECT_DIR / "eval" / "eval_set.csv"
RESULTS_DIR = PROJECT_DIR / "eval" / "results"

# Configurations comparées : une taille de chunk (collection ChromaDB construite avec src/index.py) et une méthode de recherche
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
        key_passages = [normalize(passage).strip() for passage in row["key_passage"].split("|") if passage.strip()]
        if key_passages:
            questions.append({**row, "key_passages": key_passages})
    return questions


def first_relevant_rank(hits, key_passages):
    """Return the rank (1 = first) of the first chunk containing a key passage, or None if none does."""
    for rank, hit in enumerate(hits, start=1):
        content = normalize(hit["content"])
        if any(passage in content for passage in key_passages):
            return rank
    return None


def evaluate_configuration(model, chunk_size, mode, questions):
    """Run every question against one configuration and record the rank of the first relevant chunk and the search time."""
    results = []
    for question in questions:
        start = time.perf_counter()
        hits = retrieve(question["question"], model, chunk_size, MAX_K, mode)
        seconds = time.perf_counter() - start
        results.append({
            "id": question["id"],
            "species": question["species"],
            "category": question["category"],
            "question": question["question"],
            "rank": first_relevant_rank(hits, question["key_passages"]),
            "seconds": round(seconds, 3),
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
    # Temps médian de la recherche, en millisecondes (la médiane est moins sensible qu'une moyenne à un cas isolé très lent)
    summary["median_ms"] = statistics.median(r["seconds"] for r in results) * 1000
    return summary


def save_results(results, chunk_size, mode):
    """Save the rank of every question, to analyse the failures later."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"retrieval_{chunk_size}w_{mode}.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["id", "species", "category", "question", "rank", "seconds"])
        writer.writeheader()
        writer.writerows(results)


def is_failure(result):
    """Return True if the good passage is not among the DEFAULT_TOP_K first chunks."""
    return result["rank"] is None or result["rank"] > DEFAULT_TOP_K


def main():
    """Evaluate every configuration, print a comparison table, then compare the failures of each method with semantic search."""
    questions = load_answerable_questions()
    model = SentenceTransformer(EMBEDDING_MODEL)
    print(f"{len(questions)} questions avec réponse attendue\n")

    header = f"{'Configuration':>18} " + " ".join(f"{'R@' + str(k):>6}" for k in REPORTED_K) + f" {'MRR':>6} {'Temps':>8}"
    print(header)
    all_results = {}
    # Une première recherche à vide charge les modèles en mémoire, pour ne pas compter ce temps dans la première configuration
    for mode in RETRIEVAL_MODES:
        retrieve("test", model, CHUNK_SIZES[0], MAX_K, mode)
    for mode in RETRIEVAL_MODES:
        for chunk_size in CHUNK_SIZES:
            results = evaluate_configuration(model, chunk_size, mode, questions)
            save_results(results, chunk_size, mode)
            all_results[(chunk_size, mode)] = results
            summary = summarize(results)
            scores = " ".join(f"{summary[f'recall@{k}']:>6.0%}" for k in REPORTED_K)
            print(f"{f'{chunk_size} mots {mode}':>18} {scores} {summary['mrr']:>6.2f} {summary['median_ms']:>6.0f} ms")

    # Comparaison des échecs pour la taille par défaut : ce que chaque méthode corrige, et ce qu'elle casse
    semantic = {r["id"]: r for r in all_results[(250, "semantic")]}
    for mode in RETRIEVAL_MODES[1:]:
        other = {r["id"]: r for r in all_results[(250, mode)]}
        print(f"\nChunks de 250 mots, {mode} comparé à semantic : bon passage absent des {DEFAULT_TOP_K} premiers")
        for question_id in semantic:
            before, after = semantic[question_id], other[question_id]
            if is_failure(before) or is_failure(after):
                change = "corrigé" if is_failure(before) and not is_failure(after) else (
                    "nouvel échec" if not is_failure(before) else "toujours en échec")
                print(f"  {question_id} : semantic rang {before['rank']}, {mode} rang {after['rank']} ({change}) - {before['question']}")


if __name__ == "__main__":
    main()

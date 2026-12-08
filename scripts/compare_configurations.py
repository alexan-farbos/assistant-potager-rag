"""Build the comparison tables of all evaluated configurations from the saved results, and write them to eval/results/comparison.md."""

import csv
import json
import re
import statistics
import sys
from pathlib import Path

# Permet d'importer les modules de src/ depuis le dossier scripts/
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from config import PROJECT_DIR  # noqa: E402

RESULTS_DIR = PROJECT_DIR / "eval" / "results"
OUTPUT_PATH = RESULTS_DIR / "comparison.md"

# Valeurs de k affichées dans le tableau de la recherche
REPORTED_K = [1, 4, 8]

# Noms lisibles des méthodes de recherche
MODE_LABELS = {"semantic": "Sémantique", "hybrid": "Hybride (BM25 + RRF)", "rerank": "Reranking"}


def decimal(value, digits):
    """Format a number with a French decimal comma, e.g. 1.37 -> '1,4' with one digit."""
    return f"{value:.{digits}f}".replace(".", ",")


def percent(value):
    """Format a ratio as a whole percentage, e.g. 0.857 -> '86 %'."""
    return f"{value * 100:.0f} %"


def retrieval_rows():
    """Read every retrieval result file and compute Recall@k, MRR and median search time."""
    rows = []
    for path in sorted(RESULTS_DIR.glob("retrieval_*w_*.csv")):
        # Exemple de nom : retrieval_250w_rerank.csv
        match = re.fullmatch(r"retrieval_(\d+)w_(\w+)\.csv", path.name)
        if not match:
            continue
        chunk_size, mode = int(match.group(1)), match.group(2)
        with path.open(encoding="utf-8") as file:
            results = list(csv.DictReader(file))
        # Rang vide = bon passage absent des 10 premiers chunks
        ranks = [int(r["rank"]) if r["rank"] else None for r in results]
        count = len(ranks)
        row = {"chunk_size": chunk_size, "mode": mode}
        for k in REPORTED_K:
            row[f"recall@{k}"] = sum(rank is not None and rank <= k for rank in ranks) / count
        row["mrr"] = sum(1 / rank for rank in ranks if rank is not None) / count
        row["median_ms"] = statistics.median(float(r["seconds"]) for r in results) * 1000
        rows.append(row)
    # Tri : par méthode (dans l'ordre de MODE_LABELS), puis par taille de chunk
    order = list(MODE_LABELS)
    return sorted(rows, key=lambda row: (order.index(row["mode"]) if row["mode"] in order else 99, row["chunk_size"]))


def parse_configuration(name):
    """Split a configuration name like '250w_k8_rerank_claude-haiku-5-5' into its settings."""
    match = re.fullmatch(r"(\d+)w_k(\d+)(?:_(semantic|hybrid|rerank))?_(.+)", name)
    chunk_size, top_k, mode, model = match.groups()
    # Les premiers résultats n'ont pas la méthode dans leur nom : c'était la recherche sémantique
    return {"chunk_size": int(chunk_size), "top_k": int(top_k), "mode": mode or "semantic", "model": model}


def generation_rows():
    """Read every generation summary, keeping only the configurations whose answers were all judged."""
    rows, skipped = [], []
    for path in sorted(RESULTS_DIR.glob("summary_*.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        # Une configuration jugée en partie ne serait pas comparable aux autres
        judged, total = (int(number) for number in re.findall(r"\d+", summary.get("reponses_jugees", "0 sur 1"))[:2])
        if judged < total or "cout_total_usd" not in summary:
            skipped.append(summary["configuration"])
            continue
        rows.append({**parse_configuration(summary["configuration"]), **summary})
    # Tri : par modèle, puis k, puis méthode (dans l'ordre de MODE_LABELS)
    order = list(MODE_LABELS)
    return sorted(rows, key=lambda row: (row["model"], row["top_k"], order.index(row["mode"]))), skipped


def retrieval_table(rows):
    """Return the retrieval comparison as a Markdown table."""
    header = "| Méthode | Taille des chunks | " + " | ".join(f"Recall@{k}" for k in REPORTED_K) + " | MRR | Temps médian |"
    lines = [header, "|" + "---|" * (len(REPORTED_K) + 4)]
    for row in rows:
        recalls = " | ".join(percent(row[f"recall@{k}"]) for k in REPORTED_K)
        lines.append(f"| {MODE_LABELS.get(row['mode'], row['mode'])} | {row['chunk_size']} mots | {recalls} "
                     f"| {decimal(row['mrr'], 2)} | {row['median_ms']:.0f} ms |")
    return "\n".join(lines)


def generation_table(rows):
    """Return the end-to-end comparison as a Markdown table."""
    lines = [
        "| LLM | k | Recherche | Bon passage dans les extraits | Réponses exactes / partielles | Exactitude moyenne "
        "| Fidélité | Refus corrects | Faux refus | Temps médian | Tokens en entrée | Coût pour 45 questions |",
        "|" + "---|" * 12,
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['top_k']} | {MODE_LABELS.get(row['mode'], row['mode'])} "
            f"| {percent(row['bon_passage_retrouve'])} "
            f"| {percent(row['reponses_exactes'])} / {percent(row['reponses_partielles'])} "
            f"| {percent(row['exactitude_moyenne'])} | {percent(row['fidelite'])} "
            f"| {percent(row['refus_corrects'])} | {percent(row['faux_refus'])} "
            f"| {decimal(row['temps_median_s'], 1)} s | {row['tokens_entree_moyens']:.0f} | {decimal(row['cout_total_usd'], 4)} $ |"
        )
    return "\n".join(lines)


def main():
    """Build both tables, print them and save them to eval/results/comparison.md."""
    generation, skipped = generation_rows()
    content = "\n\n".join([
        "# Comparaison des configurations",
        "Fichier généré par `python scripts/compare_configurations.py` à partir des fichiers de `eval/results/`.",
        "## Recherche seule (35 questions avec réponse attendue)",
        "Recall@k : part des questions dont le bon passage est dans les k premiers chunks. "
        "MRR : 1 si le bon passage est 1er, 1/2 s'il est 2e, etc.",
        retrieval_table(retrieval_rows()),
        "## Chaîne complète (45 questions, chunks de 250 mots)",
        "Exactitude et fidélité notées par un LLM juge (gemini-3.5-flash-lite), vérifié sur un échantillon de 15 réponses "
        "(accord de 93 % sur l'exactitude). Un écart d'une question vaut environ 3 points et reste dans le bruit de mesure.",
        generation_table(generation),
    ]) + "\n"
    OUTPUT_PATH.write_text(content, encoding="utf-8")
    print(content)
    if skipped:
        print(f"Configurations ignorées (jugement incomplet ou ancien format) : {', '.join(skipped)}")
    print(f"Tableaux enregistrés dans {OUTPUT_PATH.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()

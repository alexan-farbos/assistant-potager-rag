"""Measure how often the LLM judge agrees with the reference (manual) scores on a sample of answers."""

import csv
import sys
from pathlib import Path

# Fichier de vérification à la main, produit à partir des résultats de l'évaluation de la génération
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "eval" / "manual_check_claude-haiku-5-5.csv"


def main():
    """Print the agreement rate between the judge and the reference scores, and list the disagreements."""
    # Exemple : python scripts/judge_agreement.py eval/manual_check_claude-haiku-5-5.csv
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH
    rows = list(csv.DictReader(path.open(encoding="utf-8")))

    for label, judge_column, reference_column in [
        ("Exactitude", "judge_accuracy", "my_accuracy"),
        ("Fidélité", "judge_faithfulness", "my_faithfulness"),
    ]:
        disagreements = [row for row in rows if row[judge_column] != row[reference_column]]
        agreement = 1 - len(disagreements) / len(rows)
        print(f"{label} : accord sur {len(rows) - len(disagreements)} réponses sur {len(rows)} ({agreement:.0%})")
        for row in disagreements:
            print(f"  {row['id']} : juge {row[judge_column]}, référence {row[reference_column]}  {row['comment']}")

    # Sens des écarts : un juge qui note plus haut que la référence est trop indulgent
    judge_mean = sum(int(row["judge_accuracy"]) for row in rows) / len(rows)
    reference_mean = sum(int(row["my_accuracy"]) for row in rows) / len(rows)
    print(f"\nExactitude moyenne sur l'échantillon : juge {judge_mean / 2:.0%}, référence {reference_mean / 2:.0%}")


if __name__ == "__main__":
    main()

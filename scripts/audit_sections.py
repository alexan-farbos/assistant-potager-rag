"""Measure how much of each downloaded article is about growing the plant."""

import json
import re
from pathlib import Path

# Dossier des textes bruts téléchargés par src/ingest.py
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# Un titre de section ressemble à "== Culture ==" ou "=== Maladies ===" : on capture les "=" et le titre
HEADING_PATTERN = re.compile(r"^(=+)\s*(.+?)\s*=+\s*$", re.MULTILINE)

# Morceaux de mots qui signalent une section utile au jardinier ("cultur" couvre "culture" et "cultures")
GARDENING_KEYWORDS = [
    "cultur", "cultiv", "jardin", "potager", "semis", "plantation",
    "entretien", "récolte", "maladie", "ravageur", "parasite",
]


def is_gardening_heading(heading):
    """Return True if a section title contains a gardening keyword."""
    lowered = heading.lower()
    return any(keyword in lowered for keyword in GARDENING_KEYWORDS)


def measure_gardening_text(text):
    """Return the number of gardening characters and the list of gardening section titles."""
    headings = list(HEADING_PATTERN.finditer(text))
    gardening_chars = 0
    gardening_titles = []
    parent_is_gardening = False

    for index, heading in enumerate(headings):
        level = len(heading.group(1))
        title = heading.group(2)

        # Une section "==" (niveau 2) décide pour toutes ses sous-sections "===" qui suivent
        if level == 2:
            parent_is_gardening = is_gardening_heading(title)

        if parent_is_gardening or is_gardening_heading(title):
            # Le contenu d'une section va de la fin de son titre au début du titre suivant
            start = heading.end()
            end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
            gardening_chars += len(text[start:end].strip())
            gardening_titles.append(title)

    return gardening_chars, gardening_titles


def main():
    """Print, for each article, its size and the share of text about gardening."""
    rows = []
    for path in sorted(RAW_DIR.glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        text = document["text"]
        gardening_chars, gardening_titles = measure_gardening_text(text)
        rows.append((document["title"], len(text), gardening_chars, gardening_titles))

    # Trie du moins bien fourni au mieux fourni, pour voir d'abord les articles à problème
    rows.sort(key=lambda row: row[2])

    print(f"{'Article':18} {'Total':>8} {'Jardin':>8} {'Part':>6}  Sections jardin")
    for title, total, gardening, titles in rows:
        share = 100 * gardening / total if total else 0
        print(f"{title:18} {total:>8} {gardening:>8} {share:>5.0f} %  {', '.join(titles)}")


if __name__ == "__main__":
    main()
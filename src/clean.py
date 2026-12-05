"""Clean the raw documents and split them into sections with their metadata."""

import json
import re
from pathlib import Path

# Dossiers du projet
PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_PATH = PROCESSED_DIR / "sections.jsonl"

# Un titre de section Wikipédia ressemble à "== Culture ==" : on capture les "=" et le titre
WIKI_HEADING = re.compile(r"^(=+)\s*(.+?)\s*=+\s*$")

# Sections de fin d'article qui ne contiennent que des liens ou des références (liste établie en relevant les titres des 20 articles)
EXCLUDED_WIKI_SECTIONS = {
    "notes", "références", "notes et références", "voir aussi", "annexes",
    "bibliographie", "bibliographie et ressources", "articles connexes",
    "liens externes", "galerie", "références taxinomiques", "autres documents",
}

# En-tête répété en haut de chaque page des fiches de Bruxelles Environnement
PDF_PAGE_HEADER = re.compile(r"^PAGE \d+ SUR \d+ – INFO FICHES")

# Titre numéroté d'une fiche PDF, par exemple "2.2. MARS - AVRIL" : on capture le numéro et le titre
PDF_HEADING = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+(.+)$")


def normalize_text(text):
    """Clean spaces and blank lines in a block of text."""
    # Les espaces insécables et les tabulations deviennent des espaces simples
    text = text.replace("\u00a0", " ").replace("\t", " ")
    # Retire les espaces multiples et les espaces en début et fin de ligne
    lines = [re.sub(r" {2,}", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    # Garde au plus une ligne vide entre deux paragraphes
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_wikipedia(document):
    """Split a Wikipedia article into sections, skipping link and reference sections."""
    # 1. Découpe le texte en blocs : un titre et les lignes qui le suivent (le début de l'article devient "Introduction")
    blocks = [{"level": 2, "title": "Introduction", "lines": []}]
    for line in document["text"].split("\n"):
        match = WIKI_HEADING.match(line)
        if match:
            blocks.append({"level": len(match.group(1)), "title": match.group(2), "lines": []})
        else:
            blocks[-1]["lines"].append(line)

    # 2. Construit le chemin des titres et écarte les sections de liens et de références
    sections = []
    path = {}
    excluded_level = None
    for block in blocks:
        level = block["level"]

        # Une section exclue entraîne ses sous-sections, jusqu'au prochain titre de même niveau ou plus haut
        if excluded_level is not None and level > excluded_level:
            continue
        excluded_level = None
        if block["title"].lower() in EXCLUDED_WIKI_SECTIONS:
            excluded_level = level
            continue

        # Garde les titres parents et remplace ceux de même niveau ou plus profonds
        path = {key: value for key, value in path.items() if key < level}
        path[level] = block["title"]

        text = normalize_text("\n".join(block["lines"]))
        # Les sections vides (souvent un simple titre) sont ignorées
        if text:
            sections.append({
                "section": " > ".join(path[key] for key in sorted(path)),
                "page": None,
                "text": text,
            })
    return sections


def remove_page_header(lines):
    """Remove the repeated page header and the running title that follows it."""
    for index, line in enumerate(lines):
        if PDF_PAGE_HEADER.match(line):
            # Supprime l'en-tête et la ligne suivante (le titre de la fiche, répété sur chaque page)
            return lines[:index] + lines[index + 2:]
    return lines


def join_wrapped_lines(lines):
    """Join lines cut by the PDF layout: a line starting with a lowercase letter continues the previous one."""
    joined = []
    for line in lines:
        if joined and joined[-1] and line and line[0].islower():
            joined[-1] += " " + line
        else:
            joined.append(line)
    return joined


def detect_pdf_heading(line):
    """Return (level, title) if the line is a heading of a PDF sheet, otherwise None."""
    # Un titre est écrit en majuscules et contient au moins deux lettres (cela écarte les listes comme "1. Supprimez...")
    letters = [char for char in line if char.isalpha()]
    if len(letters) < 2 or line != line.upper():
        return None
    # Titre numéroté, comme "2.2. MARS - AVRIL" : le niveau est le nombre de numéros
    match = PDF_HEADING.match(line)
    if match:
        return len(match.group(1).split(".")), match.group(2)
    # Titre sans numéro, comme "TYPE DE SOL" dans la fiche de l'Ontario : niveau 1
    return 1, line


def build_pdf_section(path, page_number, lines):
    """Return a list with one section built from the given lines, or an empty list if there is no text."""
    text = normalize_text("\n".join(join_wrapped_lines(lines)))
    if not text:
        return []
    section_title = " > ".join(path[key] for key in sorted(path)) or "Introduction"
    return [{"section": section_title, "page": page_number, "text": text}]


def split_pdf(document):
    """Split a PDF sheet into sections, by numbered heading and by page."""
    sections = []
    path = {}
    for page in document["pages"]:
        lines = [line.strip() for line in page["text"].split("\n")]
        lines = remove_page_header(lines)
        current_lines = []

        for line in lines:
            # Ignore les numéros de page, seuls sur leur ligne
            if line.isdigit():
                continue
            heading = detect_pdf_heading(line)
            if heading:
                # Enregistre la section précédente avant de changer de titre
                sections.extend(build_pdf_section(path, page["page"], current_lines))
                current_lines = []
                level, title = heading
                path = {key: value for key, value in path.items() if key < level}
                path[level] = title
            else:
                current_lines.append(line)

        # Fin de page : la section en cours est enregistrée avec le numéro de cette page
        sections.extend(build_pdf_section(path, page["page"], current_lines))
    return sections


def make_records(doc_id, document, sections):
    """Attach the document metadata to each section."""
    return [
        {
            "doc_id": doc_id,
            "title": document["title"],
            "source": document["source"],
            "section": section["section"],
            "page": section["page"],
            "url": document["url"],
            "license": document["license"],
            # Date de dernière modification (Wikipédia) ou de publication (PDF)
            "date": document.get("last_modified") or document.get("published"),
            "text": section["text"],
        }
        for section in sections
    ]


def main():
    """Clean every raw document and write all sections to data/processed/sections.jsonl."""
    records = []
    for path in sorted(RAW_DIR.glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        if "text" in document:
            sections = split_wikipedia(document)
        else:
            sections = split_pdf(document)
        records.extend(make_records(path.stem, document, sections))
        print(f"{path.stem:25} {len(sections):>3} sections")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Terminé : {len(records)} sections enregistrées dans {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
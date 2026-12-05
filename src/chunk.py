"""Split the cleaned sections into chunks of limited size, with overlap and a context header."""

import json
from pathlib import Path

# Dossiers du projet
PROJECT_DIR = Path(__file__).resolve().parent.parent
SECTIONS_PATH = PROJECT_DIR / "data" / "processed" / "sections.jsonl"
CHUNKS_DIR = PROJECT_DIR / "data" / "chunks"

# Tailles maximales comparées à l'étape 7, en mots
# 250 est la plus grande taille qui tient dans les 512 tokens de multilingual-e5-small (mesuré : 1,72 token par mot)
# 500 servira seulement à tester un modèle qui accepte des textes plus longs
CHUNK_SIZES = [150, 250, 500]

# Chevauchement : part de la taille répétée au début du chunk suivant (15 %)
OVERLAP_RATIO = 0.15

# Un sous-titre de fiche PDF est une ligne courte qui ne finit pas comme une phrase (ex. "Les radis")
MAX_SUBHEADING_WORDS = 6
SENTENCE_ENDINGS = (".", "!", "?", ":", ";", ",", "»", ")")


def is_subheading(line):
    """Return True if a line of a PDF sheet looks like a sub-heading, such as 'Chou rouge et chou blanc'."""
    words = line.split()
    return (
        0 < len(words) <= MAX_SUBHEADING_WORDS
        and line[0].isupper()
        and not line.endswith(SENTENCE_ENDINGS)
    )


def split_into_blocks(section):
    """Split a section into blocks, each with an optional sub-heading and its paragraphs."""
    paragraphs = [line for line in section["text"].split("\n") if line.strip()]

    # Les sous-titres ne sont repérés que dans les fiches PDF (page renseignée), pas dans Wikipédia
    if section["page"] is None:
        return [{"subheading": None, "paragraphs": paragraphs}]

    blocks = [{"subheading": None, "paragraphs": []}]
    for paragraph in paragraphs:
        if is_subheading(paragraph):
            blocks.append({"subheading": paragraph, "paragraphs": []})
        else:
            blocks[-1]["paragraphs"].append(paragraph)
    # Retire les blocs vides (par exemple un sous-titre suivi directement d'un autre)
    return [block for block in blocks if block["paragraphs"]]


def split_long_paragraphs(paragraphs, max_words):
    """Cut every paragraph longer than max_words into pieces of max_words words."""
    pieces = []
    for paragraph in paragraphs:
        words = paragraph.split()
        for start in range(0, len(words), max_words):
            pieces.append(" ".join(words[start:start + max_words]))
    return pieces


def pack_paragraphs(paragraphs, max_words, overlap_words):
    """Group paragraphs into chunks of at most max_words words, cutting between paragraphs when possible."""
    # Les morceaux laissent la place du chevauchement : chevauchement + morceau ne dépasse jamais max_words
    pieces = split_long_paragraphs(paragraphs, max_words - overlap_words)

    chunks = []
    current = []
    current_words = 0
    for piece in pieces:
        piece_words = len(piece.split())
        # Le morceau ne tient plus : on ferme le chunk en cours et on en commence un nouveau
        if current and current_words + piece_words > max_words:
            chunks.append("\n".join(current))
            # Chevauchement : le nouveau chunk commence par les derniers mots du précédent
            tail = " ".join(" ".join(current).split()[-overlap_words:]) if overlap_words else ""
            current = [tail] if tail else []
            current_words = len(tail.split())
        current.append(piece)
        current_words += piece_words

    if current:
        chunks.append("\n".join(current))
    return chunks


def make_header(section, subheading):
    """Build the context header of a chunk, e.g. 'Courgette — Culture > Maladies et ravageurs'."""
    header = f"{section['title']} — {section['section']}"
    if subheading:
        header += f" > {subheading}"
    return header


def chunk_sections(sections, max_words):
    """Turn every section into chunks with their metadata."""
    overlap_words = int(max_words * OVERLAP_RATIO)
    chunks = []
    # Compteur par document, pour donner à chaque chunk un identifiant lisible et unique
    counters = {}

    for section in sections:
        for block in split_into_blocks(section):
            header = make_header(section, block["subheading"])
            for text in pack_paragraphs(block["paragraphs"], max_words, overlap_words):
                number = counters.get(section["doc_id"], 0)
                counters[section["doc_id"]] = number + 1
                chunks.append({
                    "chunk_id": f"{section['doc_id']}_{number:03d}",
                    "doc_id": section["doc_id"],
                    "title": section["title"],
                    "source": section["source"],
                    "section": section["section"],
                    "subheading": block["subheading"],
                    "page": section["page"],
                    "url": section["url"],
                    "license": section["license"],
                    "date": section["date"],
                    "word_count": len(text.split()),
                    # Texte seul, pour l'affichage des sources
                    "text": text,
                    # En-tête + texte : c'est ce qui sera transformé en embedding et envoyé au LLM
                    "content": f"{header}\n{text}",
                })
    return chunks


def main():
    """Build one chunk file per size and print a short summary of each."""
    sections = [json.loads(line) for line in SECTIONS_PATH.read_text(encoding="utf-8").splitlines()]
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"{len(sections)} sections lues dans {SECTIONS_PATH.name}")
    print(f"{'Taille max':>10} {'Chunks':>7} {'Mots moy.':>10} {'Mots max':>9}")
    for max_words in CHUNK_SIZES:
        chunks = chunk_sections(sections, max_words)
        output_path = CHUNKS_DIR / f"chunks_{max_words}w.jsonl"
        with output_path.open("w", encoding="utf-8") as file:
            for chunk in chunks:
                file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

        word_counts = [chunk["word_count"] for chunk in chunks]
        average = sum(word_counts) / len(word_counts)
        print(f"{max_words:>10} {len(chunks):>7} {average:>10.0f} {max(word_counts):>9}")
    print(f"Terminé : fichiers enregistrés dans {CHUNKS_DIR}")


if __name__ == "__main__":
    main()

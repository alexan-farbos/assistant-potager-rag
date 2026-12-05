"""Download the corpus documents (Wikipedia articles and PDF sheets) and save them as JSON files."""

import json
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import requests
from pypdf import PdfReader

# Adresse de l'API de Wikipédia en français
API_URL = "https://fr.wikipedia.org/w/api.php"

# Chaque script s'identifie avec un moyen de contact, comme le demande Wikipédia
HEADERS = {
    "User-Agent": "PotagerRAG/0.1 (projet d'apprentissage; https://github.com/alexan-farbos)"
}

# Dossier des textes bruts : data/raw/ à la racine du projet, quel que soit le dossier d'où on lance le script
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# Copie des PDF originaux, pour pouvoir refaire l'extraction sans retélécharger
PDF_DIR = RAW_DIR / "pdf"

# Pause entre deux requêtes, pour ne pas surcharger les serveurs
PAUSE_SECONDS = 1

# --- Source 1 : Wikipédia ---

# Un article par espèce (titres vérifiés avec scripts/check_wikipedia_titles.py)
WIKIPEDIA_TITLES = [
    "Tomate", "Courgette", "Concombre", "Poivron", "Potiron",
    "Carotte", "Radis", "Betterave", "Pomme de terre",
    "Laitue cultivée", "Chou commun",
    "Oignon", "Ail cultivé", "Poireau",
    "Haricot vert", "Petit pois",
    "Fraisier", "Framboisier",
    "Basilic (plante)", "Persil",
]

WIKIPEDIA_LICENSE = "CC BY-SA 4.0"
WIKIPEDIA_LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/deed.fr"

# --- Source 2 : fiches PDF (chaque fiche indique sa source et sa licence) ---

BRUSSELS = {
    "source": "Bruxelles Environnement",
    "license": "Réutilisation autorisée avec mention de la source (Bruxelles Environnement)",
    "license_url": "https://environnement.brussels/citoyen/mentions-legales",
}

ONTARIO = {
    "source": "Ministère de l'Agriculture de l'Ontario (MAAARO)",
    "license": "Reproduction non commerciale autorisée avec mention de la source (© Imprimeur du Roi pour l'Ontario)",
    "license_url": "https://www.ontario.ca/fr/page/droits-dauteur-imprimeur-de-la-reine-pour-lontarioc",
}

PDF_SOURCES = [
    {
        **BRUSSELS,
        "title": "Info-fiche potager 6 : Les légumes faciles à cultiver",
        "url": "https://document.environnement.brussels/opac_css/elecfile/IF_Potager_06_Legumes_faciles_FR.pdf",
        "published": "2012-05-23",
    },
    {
        **BRUSSELS,
        "title": "Info-fiche potager 7 : Arbustes à petits fruits",
        "url": "https://document.environnement.brussels/opac_css/elecfile/IF_Potager_07_Arbustes_petits_fruits_FR.PDF",
        "published": "2012-05-23",
    },
    {
        **ONTARIO,
        "title": "Fiche technique 22-036 : Culture des fraises dans le jardin",
        "url": "https://files.ontario.ca/omafra-growing-strawberries-for-home-gardens-22-036-fr-2023-03-15.pdf",
        "published": "2022-09",
    },
]


def make_slug(title):
    """Turn a title into a safe file name, e.g. 'Laitue cultivée' -> 'laitue_cultivee'."""
    # Retire les accents : "é" devient "e"
    text = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode("ascii")
    # Remplace tout ce qui n'est ni une lettre ni un chiffre par "_"
    text = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_")
    return text.lower()


def now_utc():
    """Return the current date and time in UTC, as text (ISO 8601 format)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def fetch_article(title):
    """Download the plain text and the metadata of one Wikipedia article."""
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "titles": title,
        "prop": "extracts|revisions|info",
        # Texte brut, sans mise en page
        "explaintext": "1",
        # Garde les titres de section sous la forme "== Titre =="
        "exsectionformat": "wiki",
        # Numéro et date de la version actuelle de l'article
        "rvprop": "ids|timestamp",
        # Adresse de la page
        "inprop": "url",
    }
    response = requests.get(API_URL, params=params, headers=HEADERS, timeout=30)
    # Arrête le script avec une erreur claire si la requête a échoué
    response.raise_for_status()
    page = response.json()["query"]["pages"][0]
    revision = page["revisions"][0]

    return {
        "title": page["title"],
        "url": page["fullurl"],
        "source": "Wikipédia (fr)",
        "license": WIKIPEDIA_LICENSE,
        "license_url": WIKIPEDIA_LICENSE_URL,
        "revision_id": revision["revid"],
        "last_modified": revision["timestamp"],
        "retrieved_at": now_utc(),
        "text": page["extract"],
    }


def fetch_pdf(source):
    """Download one PDF sheet, keep a copy, and extract its text page by page."""
    response = requests.get(source["url"], headers=HEADERS, timeout=60)
    response.raise_for_status()

    # Garde une copie du PDF original
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = PDF_DIR / f"{make_slug(source['title'])}.pdf"
    pdf_path.write_bytes(response.content)

    # Extrait le texte de chaque page ; "or ''" évite une erreur si une page ne contient aucun texte
    reader = PdfReader(pdf_path)
    pages = [
        {"page": number, "text": page.extract_text() or ""}
        for number, page in enumerate(reader.pages, start=1)
    ]

    return {
        "title": source["title"],
        "url": source["url"],
        "source": source["source"],
        "license": source["license"],
        "license_url": source["license_url"],
        "published": source["published"],
        "retrieved_at": now_utc(),
        "pages": pages,
    }


def save_document(document, folder):
    """Save one document as a JSON file and return its path."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{make_slug(document['title'])}.json"
    # ensure_ascii=False garde les accents lisibles dans le fichier
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def download_wikipedia():
    """Download every Wikipedia article of the list."""
    for title in WIKIPEDIA_TITLES:
        document = fetch_article(title)
        path = save_document(document, RAW_DIR)
        print(f"{title:20} -> {path.name:28} {len(document['text']):>7} caractères")
        time.sleep(PAUSE_SECONDS)


def download_pdfs():
    """Download every PDF sheet of the list."""
    for source in PDF_SOURCES:
        document = fetch_pdf(source)
        path = save_document(document, RAW_DIR)
        total_chars = sum(len(page["text"]) for page in document["pages"])
        print(f"{path.name:55} {len(document['pages']):>3} pages {total_chars:>7} caractères")
        time.sleep(PAUSE_SECONDS)


def main():
    """Download the whole corpus into data/raw/."""
    print("--- Wikipédia ---")
    download_wikipedia()
    print("--- Fiches PDF ---")
    download_pdfs()
    print(f"Terminé : documents enregistrés dans {RAW_DIR}")


if __name__ == "__main__":
    main()
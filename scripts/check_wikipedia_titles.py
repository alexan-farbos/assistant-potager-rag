"""Check that the Wikipedia titles of the 21 species lead to the right articles."""

import requests

# Adresse de l'API de Wikipédia en français
API_URL = "https://fr.wikipedia.org/w/api.php"

# Wikipédia demande que chaque script s'identifie avec un moyen de contact
HEADERS = {
    "User-Agent": "PotagerRAG/0.1 (projet d'apprentissage; https://github.com/alexan-farbos)"
}

# Titres candidats, un par espèce : on vérifie qu'ils mènent au bon article
CANDIDATE_TITLES = [
    "Tomate", "Courgette", "Concombre", "Poivron", "Potiron",
    "Carotte", "Radis", "Betterave", "Pomme de terre",
    "Laitue cultivée", "Chou commun",
    "Oignon", "Ail cultivé", "Poireau",
    "Haricot vert", "Petit pois",
    "Fraisier", "Framboisier",
    "Basilic (plante)", "Persil",
]


def fetch_page_info(titles):
    """Ask the Wikipedia API for information about the given titles."""
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "titles": "|".join(titles),
        "redirects": "1",
        "prop": "info|pageprops",
        "ppprop": "disambiguation",
    }
    response = requests.get(API_URL, params=params, headers=HEADERS, timeout=30)
    # Arrête le script avec une erreur claire si la requête a échoué
    response.raise_for_status()
    return response.json()["query"]


def main():
    """Print, for each candidate title, the article it leads to and its status."""
    result = fetch_page_info(CANDIDATE_TITLES)

    # Wikipédia peut corriger l'écriture du titre (normalized), puis suivre une redirection (redirects)
    normalized = {item["from"]: item["to"] for item in result.get("normalized", [])}
    redirects = {item["from"]: item["to"] for item in result.get("redirects", [])}
    pages = {page["title"]: page for page in result["pages"]}

    for title in CANDIDATE_TITLES:
        final_title = normalized.get(title, title)
        final_title = redirects.get(final_title, final_title)
        page = pages.get(final_title, {})

        if page.get("missing"):
            status = "INTROUVABLE"
        elif "disambiguation" in page.get("pageprops", {}):
            status = "PAGE D'HOMONYMIE"
        else:
            status = f"ok ({page.get('length', 0)} octets)"

        print(f"{title:20} -> {final_title:30} {status}")


if __name__ == "__main__":
    main()
# Assistant de jardinage : un RAG sur la culture du potager

Assistant qui répond aux questions des jardiniers amateurs sur la culture de 20 légumes, petits fruits et aromatiques du potager. Il cherche la réponse dans un corpus de documents publics, la rédige avec un LLM et cite ses sources. Sa qualité est mesurée sur un jeu de 45 questions de test, et chaque choix technique (taille des chunks, nombre d'extraits, méthode de recherche, modèle) est justifié par une mesure.

![Capture de l'application : une question, la réponse sourcée et ses sources](docs/capture_application.png)

> **État du projet :** terminé. L'application fonctionne en local (`streamlit run app.py`) ; elle n'est pas déployée en ligne.

**En bref :**
- Pipeline RAG écrit sans framework (ni LangChain ni LlamaIndex) : collecte, nettoyage, découpage, embeddings, index ChromaDB, recherche avec reranking, prompt, LLM.
- **89 % de réponses exactes** et **100 % de refus corrects** (questions sans réponse ou hors sujet), **100 % de fidélité** aux documents, pour environ **0,0005 $** et **1,5 s** par question.
- Améliorations mesurées : de 80 % à 89 % de réponses exactes avec k = 8 ; recherche hybride testée puis écartée (elle dégradait les résultats) ; Claude Sonnet 5.5 testé puis écarté (une question de mieux pour un coût 20 fois plus élevé).

## 1. Cadrage

### Utilisateur visé
Un jardinier amateur en France, débutant à intermédiaire, qui cultive un potager.

### Besoin
Savoir **comment cultiver** une espèce du potager : quand et comment semer ou planter, l'entretenir, la protéger et la récolter.

### Types de questions
| Thème | Exemple |
|---|---|
| Semis et plantation | « Quand semer les carottes en pleine terre ? » |
| Espacement | « Quel espacement entre deux plants de courgette ? » |
| Arrosage | « Faut-il arroser les tomates tous les jours ? » |
| Entretien | « Faut-il supprimer les gourmands de la tomate ? » |
| Maladies et ravageurs courants | « Pourquoi les feuilles de mes tomates ont-elles des taches brunes ? » |
| Récolte | « Comment savoir si mes pommes de terre sont prêtes ? » |

### Périmètre : 20 espèces
| Famille | Espèces |
|---|---|
| Légumes-fruits | tomate, courgette, concombre, poivron, potiron |
| Légumes-racines | carotte, radis, betterave, pomme de terre |
| Légumes-feuilles | laitue, chou |
| Bulbes | oignon, ail, poireau |
| Légumineuses | haricot vert, petit pois |
| Petits fruits | fraisier, framboisier |
| Aromatiques | basilic, persil |

### Hors périmètre
- Arbres fruitiers (taille, greffe) et plantes d'ornement
- Identification d'une plante ou d'une maladie à partir d'une photo
- Météo en temps réel
- Santé, et dosage des produits de traitement : l'assistant renvoie vers l'étiquette du produit ou un professionnel

Pour une question hors périmètre, l'assistant le dit clairement au lieu d'inventer une réponse.

### Ce qu'est une bonne réponse
- **Exacte** : fondée uniquement sur les documents du corpus
- **Courte** : quelques phrases, directement utilisables au jardin
- **Sourcée** : chaque information renvoie à l'extrait utilisé, par exemple [2]
- **Située** : précise la région quand cela change la réponse (les fiches pratiques viennent de Bruxelles et de l'Ontario)

### Quand l'information est absente
L'assistant répond : « Je ne trouve pas cette information dans mes documents. » Il ne complète pas avec ses propres connaissances.

### Corpus
23 documents publics dont la licence autorise la réutilisation (détail dans [Sources et licences](#sources-et-licences)) :
- 20 articles Wikipédia en français, un par espèce ;
- 3 fiches pratiques en PDF : 2 de Bruxelles Environnement, 1 du ministère de l'Agriculture de l'Ontario.

Les articles Wikipédia décrivent bien les espèces mais donnent peu de conseils de culture concrets ; les fiches pratiques complètent les dates, espacements et gestes de culture. Le corpus compte 496 sections et 724 chunks de 250 mots.

### Critères de réussite : bilan
| Critère fixé au départ | Bilan |
|---|---|
| Jeu d'évaluation de 30 à 50 questions, dont des questions sans réponse | Atteint : 45 questions (35 avec réponse, 6 sans réponse dans le corpus, 4 hors domaine) |
| Mesure de la recherche et de la génération | Atteint : Recall@k et MRR pour la recherche ; exactitude, fidélité, refus, coût et temps pour la génération |
| Comparaison d'au moins 3 configurations, avec le coût et le temps de réponse | Atteint : 4 configurations de bout en bout, 9 pour la recherche seule. La configuration « LLM seul, sans documents » n'a pas été mesurée |
| Une application web | Interface de chat Streamlit, utilisable en local ; pas de déploiement en ligne |
| Quelques réponses relues par un jardinier expérimenté | Non réalisé |

## 2. Architecture

```mermaid
flowchart LR
    subgraph prep["Préparation, une seule fois : python src/build_data.py"]
        A["Wikipédia<br>+ fiches PDF"] --> B["ingest.py<br>téléchargement"]
        B --> C["clean.py<br>sections + métadonnées"]
        C --> D["chunk.py<br>chunks de 250 mots"]
        D --> E["index.py<br>embeddings e5-small"]
        E --> F[("ChromaDB")]
    end
    subgraph ask["À chaque question : app.py ou src/rag.py"]
        Q["Question"] --> S["Recherche sémantique<br>20 candidats"]
        S --> R["Reranking<br>cross-encodeur : 8 extraits"]
        R --> P["Prompt<br>consignes + extraits numérotés"]
        P --> L["Claude Haiku 5.5"]
        L --> AN["Réponse<br>+ sources citées"]
    end
    F --> S
```

| Brique | Choix | Pourquoi |
|---|---|---|
| Découpage | Chunks de 250 mots maximum, chevauchement de 15 %, découpage qui suit la structure des documents (sections, paragraphes, sous-titres des fiches), en-tête de contexte « Titre — Section > sous-titre » ajouté à chaque chunk | 250 mots est la plus grande taille qui tient dans la limite de 512 tokens du modèle d'embedding (1,72 token par mot en français, mesuré) ; c'est aussi la taille qui donne le meilleur Recall |
| Embeddings | [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small), en local | Gratuit, multilingue, léger ; préfixes « query: » et « passage: » comme le demande le modèle |
| Base vectorielle | ChromaDB, distance cosinus | Simple, locale, persistante sur disque |
| Recherche | 20 candidats par similarité, reclassés par le cross-encodeur [`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1), puis les 8 meilleurs sont envoyés au LLM | Le cross-encodeur lit la question et le chunk ensemble : il classe mieux que la seule similarité de vecteurs (mesuré : Recall@8 de 89 % à 94 %) |
| LLM | Claude Haiku 5.5 (`claude-haiku-5-5`), effort « low » | Rapide et peu coûteux ; Claude Sonnet 5.5 n'apporte qu'une question de mieux pour un coût 20 fois plus élevé (mesuré) |
| Prompt | Consignes en français : répondre uniquement à partir des extraits, citer chaque information avec son numéro [n], indiquer la région de la source, refuser avec une phrase fixe si l'information est absente ou hors sujet | Rend les réponses vérifiables et permet de mesurer les refus automatiquement |
| Interface | Streamlit (`app.py`) : chat, sources dans un encadré repliable, limite de 20 questions par session, message d'erreur clair si le LLM ne répond pas | Interface minimale ; le moteur est séparé de l'interface |

Le code n'utilise aucun framework RAG : chaque étape est une fonction courte, ce qui permet de mesurer et de remplacer chaque brique séparément. Les réglages (tailles, k, modèles, méthode de recherche) sont regroupés dans `src/config.py`.

**Sans mémoire de conversation :** chaque question est traitée indépendamment. Une question de suite comme « Et pour les carottes ? » n'est donc pas comprise. Ajouter une mémoire demanderait de réécrire la question complète avec un LLM avant la recherche.

## 3. Installation et utilisation

### Prérequis
- Python 3.12
- Une clé d'API Anthropic, pour l'assistant ([console Claude](https://console.anthropic.com))
- Une clé d'API Gemini, seulement pour relancer l'évaluation de la génération (le LLM juge) : le niveau gratuit suffit ([Google AI Studio](https://aistudio.google.com))

### Installation
```bash
git clone https://github.com/alexan-farbos/assistant-potager-rag.git
cd assistant-potager-rag
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Créez ensuite à la racine du projet un fichier `.env` qui contient vos clés :
```
ANTHROPIC_API_KEY=votre_clé_anthropic
GEMINI_API_KEY=votre_clé_gemini
```
Ce fichier est ignoré par Git (`.gitignore`) : vos clés ne quittent pas votre ordinateur.

> **Coûts :** l'API Anthropic est payante. Une question coûte environ 0,0005 $ avec Claude Haiku 5.5, et une évaluation complète des 45 questions environ 0,02 $ (0,41 $ avec Claude Sonnet 5.5). **Fixez un plafond de dépense mensuel dans la console de votre fournisseur avant de commencer.**

### Préparer les données (une seule commande, environ 1 minute)
```bash
python src/build_data.py
```
Le script télécharge les documents depuis leur source d'origine, les nettoie, les découpe et construit les index des 3 tailles de chunks dans `data/` (dossier ignoré par Git).

### Utiliser l'assistant
```bash
streamlit run app.py                                  # interface de chat dans le navigateur
python src/rag.py "Quand semer les radis ?"           # une question dans le terminal
```

### Relancer l'évaluation
```bash
python src/evaluate_retrieval.py                      # recherche seule : gratuit, environ 1 minute
python src/evaluate_generation.py                     # chaîne complète avec la configuration par défaut : environ 0,02 $
python src/evaluate_generation.py --top-k 4 --mode semantic   # une autre configuration
python scripts/compare_configurations.py              # tableaux comparatifs dans eval/results/comparison.md
```
L'évaluation de la génération enregistre chaque réponse au fur et à mesure : si elle s'arrête (serveur indisponible), relancer la même commande reprend là où elle s'était arrêtée.

### Organisation du dépôt
| Chemin | Contenu |
|---|---|
| `src/ingest.py`, `clean.py`, `chunk.py`, `index.py` | Les 4 étapes de préparation des données ; `build_data.py` les enchaîne |
| `src/search.py`, `hybrid.py`, `rerank.py`, `retrieval.py` | Recherche sémantique, hybride (BM25), reranking, et la fonction qui choisit entre les trois |
| `src/rag.py` | Prompt, appel au LLM (nouvelles tentatives, délai maximal), réponse avec sources, temps et coût |
| `src/config.py` | Tous les réglages |
| `src/evaluate_retrieval.py`, `evaluate_generation.py` | Évaluation de la recherche et de la chaîne complète |
| `app.py` | Interface Streamlit |
| `eval/eval_set.csv` | Jeu d'évaluation (45 questions) |
| `eval/results/` | Résultats bruts de chaque configuration et tableaux comparatifs |
| `scripts/` | Outils d'analyse : comparaison des configurations, accord du juge, mesure des tokens, audit des sections |

## 4. Évaluation et résultats

### Méthode
- **Jeu d'évaluation** (`eval/eval_set.csv`) : 45 questions formulées comme un jardinier les poserait, avec la réponse attendue et la source. 35 ont une réponse dans le corpus, 6 portent sur le potager mais n'ont pas de réponse dans le corpus, 4 sont hors domaine (dont un piège : une question de santé sur une piqûre de guêpe au jardin).
- **Recherche :** pour chaque question, une ou plusieurs **phrases-clés** du document source. Un chunk est pertinent s'il contient une phrase-clé. Cette méthode reste valable quelle que soit la taille des chunks, contrairement à une liste d'identifiants de chunks. Mesures : **Recall@k** (part des questions dont un chunk pertinent est dans les k premiers) et **MRR** (1 si le premier chunk pertinent est classé 1er, 1/2 s'il est 2e, etc.).
- **Génération :** vérifications automatiques (refus corrects, faux refus, bon passage cité), puis un **LLM juge** note chaque réponse : exactitude (0, 1 ou 2 par rapport à la réponse attendue) et fidélité (0 ou 1 : tout vient-il des extraits ?). Le juge, Gemini 3.5 Flash Lite, est d'une autre famille que l'assistant pour limiter le biais d'auto-évaluation, et c'est le même juge pour toutes les configurations.
- **Vérification du juge :** sur un échantillon de 15 réponses, des notes de référence relues et validées à la main concordent avec le juge dans 93 % des cas pour l'exactitude et 100 % pour la fidélité (`eval/manual_check_claude-haiku-5-5.csv`, `scripts/judge_agreement.py`). Le juge est un peu indulgent avec les réponses fausses mais bien présentées.

### Recherche seule (35 questions avec réponse attendue)
| Méthode | Taille des chunks | Recall@1 | Recall@4 | Recall@8 | MRR | Temps médian |
|---|---|---|---|---|---|---|
| Sémantique | 150 mots | 57 % | 74 % | 86 % | 0,66 | 8 ms |
| Sémantique | 250 mots | 57 % | 80 % | 89 % | 0,68 | 9 ms |
| Sémantique | 500 mots | 54 % | 77 % | 86 % | 0,66 | 9 ms |
| Hybride (BM25 + RRF) | 150 mots | 40 % | 69 % | 83 % | 0,54 | 9 ms |
| Hybride (BM25 + RRF) | 250 mots | 51 % | 74 % | 89 % | 0,63 | 9 ms |
| Hybride (BM25 + RRF) | 500 mots | 46 % | 74 % | 83 % | 0,60 | 9 ms |
| Reranking | 150 mots | 54 % | 83 % | 86 % | 0,69 | 114 ms |
| **Reranking** | **250 mots** | **63 %** | **86 %** | **94 %** | **0,74** | **174 ms** |
| Reranking | 500 mots | 60 % | 80 % | 89 % | 0,71 | 210 ms |

### Chaîne complète (45 questions, chunks de 250 mots)
| LLM | k | Recherche | Bon passage dans les extraits | Réponses exactes / partielles | Exactitude moyenne | Fidélité | Refus corrects | Faux refus | Temps médian | Tokens en entrée | Coût pour 45 questions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Claude Haiku 5.5 | 4 | Sémantique | 80 % | 80 % / 6 % | 83 % | 100 % | 100 % | 11 % | 1,3 s | 1846 | 0,0120 $ |
| Claude Haiku 5.5 | 8 | Sémantique | 89 % | 89 % / 3 % | 90 % | 100 % | 100 % | 9 % | 1,4 s | 3129 | 0,0180 $ |
| **Claude Haiku 5.5** | **8** | **Reranking** | **94 %** | **89 % / 3 %** | **90 %** | **100 %** | **100 %** | **9 %** | **1,5 s** | **3638** | **0,0205 $** |
| Claude Sonnet 5.5 | 8 | Reranking | 94 % | 91 % / 3 % | 93 % | 100 % | 100 % | 3 % | 2,3 s | 3638 | 0,4118 $ |

En gras : la configuration retenue. Les tableaux sont générés par `scripts/compare_configurations.py` à partir des fichiers de `eval/results/`.

### Ce que montrent les mesures
1. **Les erreurs venaient de la recherche, pas du LLM.** Avec la configuration de départ, presque toutes les réponses fausses ou manquantes correspondaient à des questions dont le bon passage n'était pas parmi les extraits envoyés au LLM.
2. **k = 8 au lieu de 4 : +9 points de réponses exactes** (80 % → 89 %), sans perte sur les refus ni la fidélité, pour un coût en hausse de 50 % (toujours moins d'un millième de dollar par question). Le Recall@8 montrait que 9 % des bons passages étaient classés entre la 5e et la 8e place.
3. **Recherche hybride (BM25 + fusion RRF) : écartée.** Elle fait baisser le Recall@4 de 80 % à 74 %. Les questions sont posées en langage courant : seul le nom de l'espèce est un mot vraiment discriminant, et BM25 remonte les chunks qui le répètent le plus (sections « Cuisine » ou « Histoire » de Wikipédia). Elle corrige 2 questions mais en casse 4.
4. **Reranking : retenu.** Recall@8 de 89 % à 94 % et MRR de 0,68 à 0,74, avec une amélioration pour les 3 tailles de chunks et aucune question cassée, pour 0,17 s de plus par question. Le score final ne bouge pas : l'écart réel est d'une question, ce qui est dans le bruit de mesure.
5. **Claude Sonnet 5.5 : écarté.** Une seule question réellement mieux traitée, pour un coût 20 fois plus élevé et une latence en hausse de 50 %. La qualité est limitée par la recherche, pas par le modèle.
6. **Le bruit de mesure :** avec 35 questions, une question vaut environ 3 points, et le LLM comme le juge ne répondent pas exactement pareil d'un lancement à l'autre. Seuls les écarts nets, ou confirmés à plusieurs niveaux (recherche et génération, plusieurs tailles de chunks), ont été retenus. Pour la même raison, aucun réglage n'a été ajusté pour corriger une question précise du jeu d'évaluation, afin d'éviter le surapprentissage.

### Choix abandonné : Gemini gratuit comme assistant
Le projet a commencé avec le niveau gratuit de Gemini. Il a été abandonné pour l'assistant : quotas journaliers très bas sur les modèles Flash, erreurs « serveur surchargé » fréquentes, et 10 à 15 s par réponse avec Gemini 3.5 Flash Lite (contre 1,5 s avec Claude Haiku). Gemini reste utilisé comme juge, où la latence importe peu.

## 5. Limites
- **Corpus restreint :** 23 documents. Certaines espèces sont peu couvertes par les fiches pratiques (poivron, concombre, basilic). Les fiches pratiques viennent de Bruxelles et de l'Ontario, dont le climat diffère de celui de la France : l'assistant le signale, mais les dates peuvent ne pas convenir à toutes les régions.
- **Échecs de recherche restants :** pour 2 questions sur la tomate, dont l'article Wikipédia est très long, le bon passage n'est pas parmi les 20 candidats ; le reranking ne peut alors pas le rattraper, et l'assistant répond qu'il ne trouve pas l'information.
- **Pas de mémoire de conversation** (voir l'architecture).
- **Évaluation :**
  - 35 questions avec réponse, écrites par l'auteur du projet à partir du corpus : petit échantillon, et risque que les questions ressemblent aux documents plus que de vraies questions de jardiniers.
  - Juge LLM imparfait : parfois indulgent avec une réponse fausse bien présentée, parfois sévère à tort.
  - Refus détectés par la phrase exacte : un refus reformulé n'est pas compté comme refus, et une réponse partielle qui commence par la phrase de refus est comptée comme refus.
  - Les phrases-clés peuvent sous-estimer la recherche : une réponse correcte tirée d'un autre passage que la phrase-clé est comptée comme « bon passage non retrouvé ».
  - Aucune relecture par un jardinier expérimenté.
- **Extraction des PDF :** l'ordre du texte de la première page de la fiche de l'Ontario est mélangé, et quelques lignes sont prises à tort pour des sous-titres.
- **Reproductibilité :** `build_data.py` télécharge la version actuelle des articles Wikipédia, qui peuvent évoluer. Un test sur une copie propre du dépôt (8 décembre 2026) a redonné exactement les mêmes nombres de sections et de chunks.
- **Modèle de reranking :** entraîné sur mMARCO, une traduction de MS MARCO, jeu de données de Microsoft réservé à un usage non commercial. Sans conséquence pour ce projet de démonstration, mais à revoir pour un usage commercial.
- **Pas de déploiement en ligne :** l'application se lance en local.

## 6. Perspectives
- **Recherche :** c'est elle qui limite la qualité. Pistes à mesurer : reformuler la question avant la recherche (ou HyDE), un modèle d'embedding plus grand (e5-base), un reranker plus précis (bge-reranker-v2-m3), et un corpus plus riche en fiches pratiques françaises.
- **Mémoire de conversation**, avec réécriture de la question de suite avant la recherche.
- **Évaluation** plus large, avec de vraies questions de jardiniers et une relecture par un jardinier expérimenté.
- **Intégration :** le moteur (recherche et rédaction de la réponse) est séparé de l'interface : l'interface ne fait qu'appeler une fonction qui reçoit une question et renvoie une réponse avec ses sources. Ce moteur pourrait donc être intégré à une application de gestion de potager, pour répondre aux questions de culture directement depuis la fiche d'une plante.

## Sources et licences
Les documents ne sont pas publiés dans ce dépôt : le script `src/build_data.py` les télécharge depuis leur source d'origine.

| Source | Documents | Licence et conditions |
|---|---|---|
| [Wikipédia en français](https://fr.wikipedia.org) | 20 articles, un par espèce | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.fr) : réutilisation libre, avec citation de la source et partage dans les mêmes conditions en cas de redistribution |
| [Bruxelles Environnement](https://environnement.brussels) | Info-fiches potager n° 6 « Les légumes faciles à cultiver » et n° 7 « Arbustes à petits fruits » (2012) | Réutilisation autorisée et encouragée avec mention de la source ([mentions légales](https://environnement.brussels/citoyen/mentions-legales)). Ce n'est pas une licence ouverte : Bruxelles Environnement conserve ses droits, notamment sur les photos. Le projet n'utilise que le texte, ne redistribue pas les fiches et cite systématiquement la source. |
| [Ministère de l'Agriculture de l'Ontario](https://www.ontario.ca/fr/page/culture-des-fraises-dans-le-jardin) | Fiche technique 22-036 « Culture des fraises dans le jardin » (2022) | Reproduction non commerciale autorisée avec mention de la source ([droits d'auteur](https://www.ontario.ca/fr/page/droits-dauteur-imprimeur-de-la-reine-pour-lontarioc)). Le projet n'utilise que le texte, ne redistribue pas la fiche et cite systématiquement la source. |

Pour chaque document, le corpus conserve le titre, l'adresse, la licence, la date de version ou de publication et la date de téléchargement, ainsi que le numéro de page pour les PDF.

Modèles utilisés : [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small) (licence MIT) et [`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) (licence Apache 2.0), téléchargés automatiquement au premier lancement ; Claude Haiku 5.5 (Anthropic) et Gemini 3.5 Flash Lite (Google) par leurs API.

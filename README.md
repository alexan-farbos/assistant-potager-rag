# Assistant de jardinage : un RAG sur la culture du potager

Assistant qui répond aux questions des jardiniers amateurs sur la culture des légumes, des petits fruits et des aromatiques du potager. Il cherche la réponse dans un corpus de documents publics, la rédige avec un LLM et cite ses sources. Sa qualité est mesurée sur un jeu de questions de test.

> **État du projet :** étape 1 (cadrage) terminée, étape 2 (collecte des documents) en cours. Les sections marquées « à venir » seront complétées au fil des étapes.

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

### Périmètre : 21 espèces
| Famille | Espèces |
|---|---|
| Légumes-fruits | tomate, courgette, concombre, poivron, potiron |
| Légumes-racines | carotte, radis, betterave, pomme de terre |
| Légumes-feuilles | laitue, chou |
| Bulbes | oignon, ail, poireau |
| Légumineuses | haricot vert, petit pois |
| Petits fruits | fraisier, framboisier |
| Aromatiques | basilic, ciboulette, persil |

### Hors périmètre
- Arbres fruitiers (taille, greffe) et plantes d'ornement
- Identification d'une plante ou d'une maladie à partir d'une photo
- Météo en temps réel
- Dosage des produits de traitement : l'assistant renvoie vers l'étiquette du produit ou un professionnel

Pour une question hors périmètre, l'assistant le dit clairement au lieu d'inventer une réponse.

### Ce qu'est une bonne réponse
- **Exacte** : fondée uniquement sur les documents du corpus
- **Courte** : quelques phrases, directement utilisables au jardin
- **Sourcée** : chaque réponse cite le ou les documents utilisés
- **Située** : précise la région ou le climat quand cela change la réponse (par exemple les dates de semis)

### Quand l'information est absente
L'assistant répond : « Je ne trouve pas cette information dans mes documents. » Il ne complète pas avec ses propres connaissances.

### Corpus prévu
- 60 à 150 documents publics, dont la licence autorise la réutilisation
- Articles Wikipédia en français (licence CC BY-SA 4.0), un par espèce, complétés par des fiches pratiques dont les droits auront été vérifiés
- Pour chaque document : source, licence, date et, si possible, région

### Critères de réussite
- Un jeu d'évaluation de 30 à 50 questions, dont des questions sans réponse dans le corpus
- Mesure de la recherche (le bon passage est-il retrouvé ?) et de la génération (la réponse est-elle fidèle, pertinente et exacte ?)
- Comparaison d'au moins 3 configurations : LLM seul, RAG simple, RAG amélioré, avec le coût et le temps de réponse
- Une application web en ligne
- Quelques réponses relues par un jardinier expérimenté

## 2. Architecture
*À venir : schéma du pipeline (collecte → découpage → embeddings → index → recherche → réponse).*

## 3. Installation et utilisation
*À venir.*

## 4. Évaluation et résultats
*À venir : tableau comparatif des configurations.*

## 5. Limites
*À venir.*

## 6. Perspectives
Le moteur (recherche et rédaction de la réponse) est séparé de l'interface : l'interface ne fait qu'appeler une fonction qui reçoit une question et renvoie une réponse avec ses sources. Ce moteur pourrait donc être intégré à une application de gestion de potager, pour répondre aux questions de culture directement depuis la fiche d'une plante.

## Sources et licences
Les documents ne sont pas publiés dans ce dépôt : le script `src/ingest.py` les télécharge depuis leur source d'origine.

| Source | Documents | Licence et conditions |
|---|---|---|
| [Wikipédia en français](https://fr.wikipedia.org) | 20 articles, un par espèce | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.fr) : réutilisation libre, avec citation de la source et partage dans les mêmes conditions en cas de redistribution |
| [Bruxelles Environnement](https://environnement.brussels) | Info-fiches potager n° 6 « Les légumes faciles à cultiver » et n° 7 « Arbustes à petits fruits » (2012) | Réutilisation autorisée et encouragée avec mention de la source ([mentions légales](https://environnement.brussels/citoyen/mentions-legales)). Ce n'est pas une licence ouverte : Bruxelles Environnement conserve ses droits, notamment sur les photos. Le projet n'utilise que le texte, ne redistribue pas les fiches et cite systématiquement la source. |
| [Ministère de l'Agriculture de l'Ontario](https://www.ontario.ca/fr/page/culture-des-fraises-dans-le-jardin) | Fiche technique 22-036 « Culture des fraises dans le jardin » (2022) | Reproduction non commerciale autorisée avec mention de la source ([droits d'auteur](https://www.ontario.ca/fr/page/droits-dauteur-imprimeur-de-la-reine-pour-lontarioc)). Le projet n'utilise que le texte, ne redistribue pas la fiche et cite systématiquement la source. |

Pour chaque document, le corpus conserve le titre, l'adresse, la licence, la date de version ou de publication et la date de téléchargement, ainsi que le numéro de page pour les PDF.

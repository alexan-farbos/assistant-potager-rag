# Comparaison des configurations

Fichier généré par `python scripts/compare_configurations.py` à partir des fichiers de `eval/results/`.

## Recherche seule (35 questions avec réponse attendue)

Recall@k : part des questions dont le bon passage est dans les k premiers chunks. MRR : 1 si le bon passage est 1er, 1/2 s'il est 2e, etc.

| Méthode | Taille des chunks | Recall@1 | Recall@4 | Recall@8 | MRR | Temps médian |
|---|---|---|---|---|---|---|
| Sémantique | 150 mots | 57 % | 74 % | 86 % | 0,66 | 8 ms |
| Sémantique | 250 mots | 57 % | 80 % | 89 % | 0,68 | 9 ms |
| Sémantique | 500 mots | 54 % | 77 % | 86 % | 0,66 | 9 ms |
| Hybride (BM25 + RRF) | 150 mots | 40 % | 69 % | 83 % | 0,54 | 9 ms |
| Hybride (BM25 + RRF) | 250 mots | 51 % | 74 % | 89 % | 0,63 | 9 ms |
| Hybride (BM25 + RRF) | 500 mots | 46 % | 74 % | 83 % | 0,60 | 9 ms |
| Reranking | 150 mots | 54 % | 83 % | 86 % | 0,69 | 114 ms |
| Reranking | 250 mots | 63 % | 86 % | 94 % | 0,74 | 174 ms |
| Reranking | 500 mots | 60 % | 80 % | 89 % | 0,71 | 210 ms |

## Chaîne complète (45 questions, chunks de 250 mots)

Exactitude et fidélité notées par un LLM juge (gemini-3.5-flash-lite), vérifié sur un échantillon de 15 réponses (accord de 93 % sur l'exactitude). Un écart d'une question vaut environ 3 points et reste dans le bruit de mesure.

| LLM | k | Recherche | Bon passage dans les extraits | Réponses exactes / partielles | Exactitude moyenne | Fidélité | Refus corrects | Faux refus | Temps médian | Tokens en entrée | Coût pour 45 questions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| claude-haiku-5-5 | 4 | Sémantique | 80 % | 80 % / 6 % | 83 % | 100 % | 100 % | 11 % | 1,3 s | 1846 | 0,0120 $ |
| claude-haiku-5-5 | 8 | Sémantique | 89 % | 89 % / 3 % | 90 % | 100 % | 100 % | 9 % | 1,4 s | 3129 | 0,0180 $ |
| claude-haiku-5-5 | 8 | Reranking | 94 % | 89 % / 3 % | 90 % | 100 % | 100 % | 9 % | 1,5 s | 3638 | 0,0205 $ |
| claude-sonnet-5-5 | 8 | Reranking | 94 % | 91 % / 3 % | 93 % | 100 % | 100 % | 3 % | 2,3 s | 3638 | 0,4118 $ |

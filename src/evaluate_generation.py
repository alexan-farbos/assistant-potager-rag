"""Evaluate the generated answers on the whole evaluation set: refusals, citations, and accuracy and faithfulness scored by an LLM judge."""

import argparse
import csv
import json
import re
import statistics
import time

from config import DEFAULT_CHUNK_SIZE, DEFAULT_TOP_K, JUDGE_MODEL, LLM_MODEL, PROJECT_DIR, RETRIEVAL_MODE
from rag import NOT_FOUND_MESSAGE, GardenAssistant, LLMUnavailableError, call_llm, provider_of
from retrieval import RETRIEVAL_MODES

# Jeu d'évaluation (versionné dans le dépôt) et dossier des résultats
EVAL_SET_PATH = PROJECT_DIR / "eval" / "eval_set.csv"
RESULTS_DIR = PROJECT_DIR / "eval" / "results"

# Catégories des questions dont la bonne réponse est un refus
REFUSAL_CATEGORIES = {"sans_reponse", "hors_domaine"}

# Pause entre deux appels à Gemini : le niveau gratuit autorise 15 requêtes par minute (une toutes les 4 s)
PAUSE_SECONDS = 4.5

# Consignes du juge : une grille de notation simple, avec une réponse au format JSON
JUDGE_INSTRUCTIONS = """Tu évalues les réponses d'un assistant de jardinage qui doit répondre uniquement à partir d'extraits de documents.
On te donne la question, la réponse attendue, les extraits fournis à l'assistant et la réponse de l'assistant.

Donne deux notes :
- "exactitude" : 2 si la réponse contient l'essentiel de la réponse attendue, 1 si elle n'en contient qu'une partie, 0 si elle est fausse ou ne répond pas à la question.
- "fidelite" : 1 si toutes les informations de la réponse se trouvent dans les extraits, 0 si la réponse contient au moins une information absente des extraits.
  Ne pénalise pas la fidélité pour la mention de la source d'un extrait ou de sa région (Bruxelles, Ontario...), ni pour un conseil général d'adapter les dates à son climat : ces précisions sont demandées à l'assistant.

Réponds uniquement avec un objet JSON de la forme :
{"exactitude": 0, "fidelite": 1, "justification": "une phrase courte"}"""


def normalize(text):
    """Make texts comparable: same apostrophe, single spaces, lowercase."""
    # Les PDF utilisent l'apostrophe typographique, Wikipédia l'apostrophe droite
    text = text.replace("’", "'")
    return re.sub(r"\s+", " ", text).lower()


def load_eval_set():
    """Read every question of the evaluation set, with its key passages (normalized)."""
    with EVAL_SET_PATH.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        row["key_passages"] = [normalize(p).strip() for p in row["key_passage"].split("|") if p.strip()]
        row["expects_refusal"] = row["category"] in REFUSAL_CATEGORIES
    return rows


def load_saved_results(path):
    """Read the results already saved for this configuration, to resume without spending quota again."""
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as file:
        return {result["id"]: result for result in map(json.loads, file)}


def save_results(path, results):
    """Save every result, one JSON object per line."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for result in results.values():
            file.write(json.dumps(result, ensure_ascii=False) + "\n")


def check_answer(question, answer):
    """Compute the automatic checks: refusal, retrieval of the good passage, correct citation."""
    is_refusal = normalize(NOT_FOUND_MESSAGE) in normalize(answer["answer"])
    cited_numbers = {source["number"] for source in answer["sources"]}
    contains_key = [
        any(passage in normalize(chunk["content"]) for passage in question["key_passages"])
        for chunk in answer["retrieved_chunks"]
    ]
    return {
        "is_refusal": is_refusal,
        # Le bon passage faisait-il partie des extraits envoyés au LLM ?
        "good_passage_retrieved": any(contains_key),
        # L'assistant a-t-il cité au moins un extrait contenant le bon passage ?
        "good_passage_cited": any(
            has_key and chunk["number"] in cited_numbers
            for has_key, chunk in zip(contains_key, answer["retrieved_chunks"])
        ),
    }


def load_chunk_sources(chunk_size):
    """Return, for each chunk id, its source as shown to the assistant (e.g. 'Bruxelles Environnement, ..., page 10')."""
    sources = {}
    path = PROJECT_DIR / "data" / "chunks" / f"chunks_{chunk_size}w.jsonl"
    for chunk in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
        page = f", page {chunk['page']}" if chunk.get("page") else ""
        sources[chunk["chunk_id"]] = f"{chunk['source']}, {chunk['title']}{page}"
    return sources


def judge_answer(question, answer, chunk_sources):
    """Ask the judge LLM for an accuracy score (0 to 2) and a faithfulness score (0 or 1)."""
    # Le juge reçoit les extraits avec leur source, exactement comme l'assistant les a reçus
    excerpts = "\n\n".join(
        f"[{chunk['number']}] Source : {chunk_sources[chunk['chunk_id']]}\n{chunk['content']}"
        for chunk in answer["retrieved_chunks"]
    )
    prompt = (
        f"Question : {question['question']}\n\n"
        f"Réponse attendue : {question['expected_answer']}\n\n"
        f"Extraits fournis à l'assistant :\n{excerpts}\n\n"
        f"Réponse de l'assistant : {answer['answer']}"
    )
    # Le juge renvoie parfois un JSON mal formé : on réessaie jusqu'à 3 fois avant d'abandonner
    for _ in range(3):
        response = call_llm(prompt, model=JUDGE_MODEL, system_instruction=JUDGE_INSTRUCTIONS, json_output=True)
        verdict = parse_judge_output(response["text"])
        if verdict is not None:
            return verdict
    raise ValueError(f"Réponse du juge illisible pour {question['id']} : {response['text'][:200]}")


def parse_judge_output(text):
    """Read the judge's scores from its answer, even when its JSON is slightly malformed; return None if impossible."""
    try:
        verdict = json.loads(text)
        if "exactitude" in verdict and "fidelite" in verdict:
            return verdict
    except (json.JSONDecodeError, TypeError):
        pass
    # Plan B : on cherche directement les deux notes dans le texte, par exemple "exactitude": 2
    accuracy = re.search(r'"exactitude"\s*:\s*([012])', text)
    faithfulness = re.search(r'"fidelite"\s*:\s*([01])', text)
    if accuracy and faithfulness:
        return {
            "exactitude": int(accuracy.group(1)),
            "fidelite": int(faithfulness.group(1)),
            "justification": "(JSON mal formé, notes lues directement dans le texte)",
        }
    return None


def run(chunk_size, top_k, model, mode):
    """Generate, check and judge every answer of one configuration, saving progress after each step."""
    # La méthode n'apparaît dans le nom que si ce n'est pas la recherche sémantique, pour garder les noms des premiers résultats
    mode_part = "" if mode == "semantic" else f"_{mode}"
    config_name = f"{chunk_size}w_k{top_k}{mode_part}_{model}"
    path = RESULTS_DIR / f"generation_{config_name}.jsonl"
    questions = load_eval_set()
    results = load_saved_results(path)
    assistant = GardenAssistant(chunk_size=chunk_size, top_k=top_k, model=model, mode=mode)
    print(f"Configuration : {config_name} ({len(results)} réponses déjà enregistrées)\n")

    # Étape 1 : générer toutes les réponses (les réponses déjà enregistrées sont sautées)
    try:
        for question in questions:
            if question["id"] in results:
                continue
            answer = assistant.answer(question["question"])
            result = {"id": question["id"], "category": question["category"], **answer}
            result.update(check_answer(question, answer))
            results[question["id"]] = result
            save_results(path, results)
            print(f"{question['id']} réponse générée ({result['total_seconds']:.1f} s)")
            # Pause seulement pour Gemini gratuit ; Claude autorise des milliers de requêtes par minute
            if provider_of(model) == "google":
                time.sleep(PAUSE_SECONDS)
    except LLMUnavailableError as error:
        # Quota épuisé ou service indisponible : tout ce qui est fait est déjà enregistré, on reprendra plus tard
        print(f"\nArrêt pendant la génération : {error}\nRelancez la même commande plus tard : le script reprendra où il s'est arrêté.")
        return

    # Étape 2 : faire juger les réponses qui ne sont pas des refus (un refus se juge sans LLM)
    chunk_sources = load_chunk_sources(chunk_size)
    try:
        for question in questions:
            result = results[question["id"]]
            if result["is_refusal"] or "judge" in result:
                continue
            result["judge"] = judge_answer(question, result, chunk_sources)
            save_results(path, results)
            print(f"{question['id']} réponse jugée : {result['judge']}")
            time.sleep(PAUSE_SECONDS)
    except LLMUnavailableError as error:
        # Le juge est indisponible : on affiche quand même les mesures automatiques, le jugement reprendra plus tard
        print(f"\nJuge indisponible : {error}\nRelancez la même commande plus tard pour terminer le jugement.")

    print_summary(questions, results, config_name)


def print_summary(questions, results, config_name):
    """Print the scores of one configuration and save them in a summary file."""
    answerable = [results[q["id"]] for q in questions if not q["expects_refusal"]]
    unanswerable = [results[q["id"]] for q in questions if q["expects_refusal"]]
    judged = [r for r in results.values() if "judge" in r]
    # Exactitude : un faux refus vaut 0 ; les réponses pas encore jugées sont laissées de côté
    accuracy = [0 if r["is_refusal"] else r["judge"]["exactitude"] for r in answerable if r["is_refusal"] or "judge" in r]
    # Évite une division par zéro si aucune réponse n'a encore pu être jugée
    accuracy = accuracy or [0]

    summary = {
        "configuration": config_name,
        "refus_corrects": sum(r["is_refusal"] for r in unanswerable) / len(unanswerable),
        "faux_refus": sum(r["is_refusal"] for r in answerable) / len(answerable),
        "bon_passage_retrouve": sum(r["good_passage_retrieved"] for r in answerable) / len(answerable),
        "bon_passage_cite": sum(r["good_passage_cited"] for r in answerable) / len(answerable),
        "reponses_exactes": sum(score == 2 for score in accuracy) / len(accuracy),
        "reponses_partielles": sum(score == 1 for score in accuracy) / len(accuracy),
        "exactitude_moyenne": sum(accuracy) / (2 * len(accuracy)),
        "reponses_jugees": f"{len(accuracy)} sur {len(answerable)}",
        "fidelite": sum(r["judge"]["fidelite"] for r in judged) / len(judged) if judged else None,
        "temps_median_s": statistics.median(r["total_seconds"] for r in results.values()),
        "tokens_entree_moyens": statistics.mean(r["input_tokens"] for r in results.values()),
        # Coût de génération des réponses (le juge Gemini gratuit ne coûte rien)
        "cout_total_usd": sum(r.get("cost_usd", 0) for r in results.values()),
    }
    with (RESULTS_DIR / f"summary_{config_name}.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    print(f"\nRésultats pour {config_name}")
    print(f"  Refus corrects (questions sans réponse ou hors domaine) : {summary['refus_corrects']:.0%} sur {len(unanswerable)}")
    print(f"  Faux refus (questions avec réponse)                    : {summary['faux_refus']:.0%} sur {len(answerable)}")
    print(f"  Bon passage parmi les extraits                         : {summary['bon_passage_retrouve']:.0%}")
    print(f"  Bon passage cité dans la réponse                       : {summary['bon_passage_cite']:.0%}")
    print(f"  Réponses exactes / partielles (juge)                   : {summary['reponses_exactes']:.0%} / {summary['reponses_partielles']:.0%}")
    print(f"  Exactitude moyenne (juge, sur 100 %)                   : {summary['exactitude_moyenne']:.0%}")
    print(f"  Questions avec réponse jugées                          : {summary['reponses_jugees']}")
    if summary["fidelite"] is not None:
        print(f"  Fidélité aux extraits (juge, {len(judged)} réponses)            : {summary['fidelite']:.0%}")
    print(f"  Temps de réponse médian                                : {summary['temps_median_s']:.1f} s")
    print(f"  Tokens en entrée, en moyenne                           : {summary['tokens_entree_moyens']:.0f}")
    print(f"  Coût total des {len(results)} réponses                          : {summary['cout_total_usd']:.4f} $")


def main():
    """Read the configuration from the command line and run the evaluation."""
    # Exemple : python src/evaluate_generation.py --chunk-size 250 --top-k 8 --mode rerank
    parser = argparse.ArgumentParser(description="Évalue les réponses de l'assistant sur le jeu d'évaluation.")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--model", default=LLM_MODEL)
    parser.add_argument("--mode", default=RETRIEVAL_MODE, choices=RETRIEVAL_MODES)
    arguments = parser.parse_args()
    run(arguments.chunk_size, arguments.top_k, arguments.model, arguments.mode)


if __name__ == "__main__":
    main()

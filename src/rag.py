"""Answer a gardening question from the corpus: retrieve the closest chunks, then ask the LLM to write a sourced answer."""

import re
import sys
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from sentence_transformers import SentenceTransformer

from config import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TOP_K,
    EMBEDDING_MODEL,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_THINKING_LEVEL,
)
from search import search

# Lit le fichier .env (clé GEMINI_API_KEY) pour que la librairie Gemini la trouve
load_dotenv()

# Phrase exacte attendue quand les extraits ne contiennent pas la réponse (elle servira aussi à l'évaluation)
NOT_FOUND_MESSAGE = "Je ne trouve pas cette information dans mes documents."

# Instructions données au LLM avant les extraits et la question
SYSTEM_INSTRUCTIONS = f"""Tu es un assistant pour jardiniers amateurs en France.
Tu réponds à la question en t'appuyant UNIQUEMENT sur les extraits numérotés fournis.

Règles :
- Tu ne réponds qu'aux questions sur la culture des plantes du potager. Pour toute autre question (santé, autres sujets), réponds exactement : « {NOT_FOUND_MESSAGE} », même si un extrait semble en parler.
- Si les extraits ne contiennent pas la réponse, réponds exactement : « {NOT_FOUND_MESSAGE} » N'utilise jamais tes propres connaissances pour compléter.
- Réponds en français, en quelques phrases courtes et directement utilisables au jardin.
- Après chaque information, cite l'extrait utilisé avec son numéro entre crochets, par exemple [1] ou [2][3].
- Si un extrait concerne une région ou un climat particulier (par exemple Bruxelles ou l'Ontario au Canada) et que cela change la réponse (des dates, par exemple), précise-le.
- Ne donne jamais de dosage de produit de traitement : renvoie vers l'étiquette du produit ou vers un professionnel."""

# Nouvelles tentatives quand le service est saturé (503) ou que le quota est momentanément dépassé (429)
RETRY_DELAYS_SECONDS = [2, 5, 10]
RETRYABLE_STATUS_CODES = {429, 503}


class LLMUnavailableError(Exception):
    """Raised when the LLM still does not answer after every retry."""


def build_prompt(question, hits):
    """Build the user part of the prompt: the numbered excerpts with their source, then the question."""
    excerpts = []
    for number, hit in enumerate(hits, start=1):
        metadata = hit["metadata"]
        page = f", page {metadata['page']}" if "page" in metadata else ""
        excerpts.append(f"Extrait [{number}] — Source : {metadata['source']}, {metadata['title']}{page}\n{hit['content']}")
    return "Extraits :\n\n" + "\n\n".join(excerpts) + f"\n\nQuestion : {question}"


def call_llm(client, prompt):
    """Send the prompt to the LLM and return its response, retrying when the service is busy."""
    # Un niveau de réflexion bas raccourcit le temps de réponse (le modèle « réfléchit » moins avant d'écrire)
    thinking = types.ThinkingConfig(thinking_level=LLM_THINKING_LEVEL) if LLM_THINKING_LEVEL else None
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTIONS,
        temperature=LLM_TEMPERATURE,
        thinking_config=thinking,
    )
    for delay in RETRY_DELAYS_SECONDS + [None]:
        try:
            return client.models.generate_content(model=LLM_MODEL, contents=prompt, config=config)
        except (errors.ServerError, errors.ClientError) as error:
            # Les autres erreurs (clé invalide, requête mal formée...) ne se règlent pas en réessayant
            if error.code not in RETRYABLE_STATUS_CODES:
                raise
            if delay is None:
                raise LLMUnavailableError(
                    "Le service de génération est momentanément indisponible. Réessayez dans quelques minutes."
                ) from error
            # Affiche chaque nouvelle tentative, pour savoir si le temps de réponse vient des attentes
            print(f"  (Gemini indisponible, erreur {error.code} : nouvelle tentative dans {delay} s)")
            time.sleep(delay)


class GardenAssistant:
    """Gardening assistant: loads the models once, then answers questions with their sources."""

    def __init__(self, chunk_size=DEFAULT_CHUNK_SIZE, top_k=DEFAULT_TOP_K):
        self.chunk_size = chunk_size
        self.top_k = top_k
        # Les deux modèles sont chargés une seule fois, puis réutilisés pour toutes les questions
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        self.llm_client = genai.Client()

    def answer(self, question):
        """Return the answer to a question, the sources it cites, and its latency and token counts."""
        start = time.perf_counter()
        hits = search(question, self.embedding_model, self.chunk_size, self.top_k)
        retrieval_seconds = time.perf_counter() - start

        response = call_llm(self.llm_client, build_prompt(question, hits))
        total_seconds = time.perf_counter() - start
        answer_text = response.text.strip()

        # On ne garde comme sources que les extraits réellement cités dans la réponse, par exemple [2]
        cited_numbers = {int(number) for number in re.findall(r"\[(\d+)\]", answer_text)}
        sources = [
            {"number": number, **hit["metadata"], "similarity": hit["similarity"]}
            for number, hit in enumerate(hits, start=1)
            if number in cited_numbers
        ]

        usage = response.usage_metadata
        return {
            "question": question,
            "answer": answer_text,
            "sources": sources,
            "retrieved_chunk_ids": [hit["chunk_id"] for hit in hits],
            "retrieval_seconds": retrieval_seconds,
            "total_seconds": total_seconds,
            "input_tokens": usage.prompt_token_count,
            "output_tokens": usage.candidates_token_count,
            # Tokens de « réflexion » du modèle : ils ajoutent du temps de réponse (et du coût en niveau payant)
            "thinking_tokens": usage.thoughts_token_count or 0,
        }


def print_result(result):
    """Print an answer with its sources, latency and token counts."""
    print(f"Question : {result['question']}")
    print(f"Réponse : {result['answer']}")
    if result["sources"]:
        print("Sources :")
        for source in result["sources"]:
            page = f", page {source['page']}" if "page" in source else ""
            print(f"  [{source['number']}] {source['source']} — {source['title']}{page} — {source['section']}")
    print(
        f"Temps : {result['total_seconds']:.1f} s (dont recherche {result['retrieval_seconds']:.1f} s) | "
        f"Tokens : {result['input_tokens']} en entrée, {result['output_tokens']} en sortie, "
        f"{result['thinking_tokens']} de réflexion\n"
    )


def main():
    """Answer the question given on the command line, or the four test questions of step 4."""
    # Exemple : python src/rag.py "Quand semer les radis ?"
    questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else [
        "Quel espacement entre deux plants de courgette ?",
        "Quand semer les radis ?",
        "Faut-il supprimer les gourmands de la tomate ?",
        "Quand planter les poivrons ?",
    ]
    assistant = GardenAssistant()
    for question in questions:
        try:
            print_result(assistant.answer(question))
        except LLMUnavailableError as error:
            print(f"Question : {question}\nErreur : {error}\n")


if __name__ == "__main__":
    main()

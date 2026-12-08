"""Answer a gardening question from the corpus: retrieve the closest chunks, then ask the LLM to write a sourced answer."""

import re
import sys
import time

import anthropic
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from sentence_transformers import SentenceTransformer

from config import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TOP_K,
    EMBEDDING_MODEL,
    LLM_MAX_OUTPUT_TOKENS,
    LLM_MODEL,
    LLM_PRICES_PER_MILLION_TOKENS,
    LLM_TEMPERATURE,
    LLM_THINKING_LEVEL,
    RETRIEVAL_MODE,
)
from retrieval import retrieve

# Lit le fichier .env (clés ANTHROPIC_API_KEY et GEMINI_API_KEY) pour que les librairies les trouvent
load_dotenv()

# Phrase exacte attendue quand les extraits ne contiennent pas la réponse (elle servira aussi à l'évaluation)
NOT_FOUND_MESSAGE = "Je ne trouve pas cette information dans mes documents."

# Message affiché si le modèle ne produit aucun texte (réponse vide)
EMPTY_ANSWER_MESSAGE = "Désolé, je n'ai pas pu formuler de réponse. Reformulez votre question."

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

# Nouvelles tentatives quand le service est saturé ou en panne passagère (500, 502, 503, 504, 529)
# ou que le quota est momentanément dépassé (429)
RETRY_DELAYS_SECONDS = [2, 5, 10]
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504, 529}

# Délai maximal d'attente d'une réponse : sans lui, une requête bloquée peut attendre indéfiniment
LLM_TIMEOUT_SECONDS = 30

# Clients des deux fournisseurs, créés une seule fois, au premier appel (Claude répond, Gemini sert de juge)
_clients = {}


class LLMUnavailableError(Exception):
    """Raised when the LLM still does not answer after every retry."""


def provider_of(model):
    """Return the provider of a model from its name: 'anthropic' for Claude models, 'google' for Gemini models."""
    return "anthropic" if model.startswith("claude") else "google"


def get_client(provider):
    """Return the API client of a provider, creating it on first use."""
    if provider not in _clients:
        if provider == "anthropic":
            # max_retries=0 : les nouvelles tentatives sont gérées par call_llm, de la même façon pour les deux fournisseurs
            _clients[provider] = anthropic.Anthropic(timeout=LLM_TIMEOUT_SECONDS, max_retries=0)
        else:
            _clients[provider] = genai.Client(http_options=types.HttpOptions(timeout=LLM_TIMEOUT_SECONDS * 1000))
    return _clients[provider]


def _call_anthropic(prompt, model, system_instruction):
    """Call a Claude model and return its text and token counts."""
    response = get_client("anthropic").messages.create(
        model=model,
        max_tokens=LLM_MAX_OUTPUT_TOKENS,
        system=system_instruction,
        messages=[{"role": "user", "content": prompt}],
        # L'API Claude actuelle ne propose plus de « température » : on règle l'effort du modèle,
        # « low » pour des réponses rapides (même logique que le niveau de réflexion LOW de Gemini)
        output_config={"effort": "low"},
    )
    return {
        # La réponse est une liste de blocs : on garde le texte
        "text": "".join(block.text for block in response.content if block.type == "text"),
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "thinking_tokens": 0,
        # "max_tokens" signifie que la réponse a été coupée faute de place
        "stop_reason": response.stop_reason,
    }


def _call_google(prompt, model, system_instruction, json_output):
    """Call a Gemini model and return its text and token counts."""
    # Un niveau de réflexion bas raccourcit le temps de réponse (le modèle « réfléchit » moins avant d'écrire)
    thinking = types.ThinkingConfig(thinking_level=LLM_THINKING_LEVEL) if LLM_THINKING_LEVEL else None
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=LLM_TEMPERATURE,
        thinking_config=thinking,
        # Pour le juge de l'évaluation : on impose une réponse au format JSON, facile à lire par le programme
        response_mime_type="application/json" if json_output else None,
    )
    response = get_client("google").models.generate_content(model=model, contents=prompt, config=config)
    usage = response.usage_metadata
    return {
        "text": response.text,
        "input_tokens": usage.prompt_token_count,
        "output_tokens": usage.candidates_token_count,
        "thinking_tokens": usage.thoughts_token_count or 0,
    }


def error_status_code(error):
    """Return the HTTP status code of an API error (Gemini calls it 'code', Anthropic 'status_code')."""
    if isinstance(error, errors.APIError):
        return error.code
    if isinstance(error, anthropic.APIStatusError):
        return error.status_code
    return None


def call_llm(prompt, model=LLM_MODEL, system_instruction=SYSTEM_INSTRUCTIONS, json_output=False):
    """Send the prompt to the LLM and return its text and token counts, retrying when the service is busy."""
    for delay in RETRY_DELAYS_SECONDS + [None]:
        try:
            if provider_of(model) == "anthropic":
                return _call_anthropic(prompt, model, system_instruction)
            return _call_google(prompt, model, system_instruction, json_output)
        except Exception as error:
            # On réessaie seulement en cas de saturation, de quota momentanément dépassé ou de délai dépassé ;
            # les autres erreurs (clé invalide, requête mal formée...) ne se règlent pas en réessayant
            status_code = error_status_code(error)
            is_busy = status_code in RETRYABLE_STATUS_CODES
            is_timeout = "Timeout" in type(error).__name__
            if not (is_busy or is_timeout):
                raise
            if delay is None:
                raise LLMUnavailableError(
                    "Le service de génération est momentanément indisponible. Réessayez dans quelques minutes."
                ) from error
            # Affiche chaque nouvelle tentative, pour savoir si le temps de réponse vient des attentes
            reason = f"erreur {status_code}" if is_busy else f"pas de réponse après {LLM_TIMEOUT_SECONDS} s"
            print(f"  ({model} indisponible, {reason} : nouvelle tentative dans {delay} s)")
            time.sleep(delay)


def estimate_cost(model, input_tokens, output_tokens):
    """Return the cost of a call in US dollars, from the price per million tokens of the model."""
    input_price, output_price = LLM_PRICES_PER_MILLION_TOKENS.get(model, (0.0, 0.0))
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


def build_prompt(question, hits):
    """Build the user part of the prompt: the numbered excerpts with their source, then the question."""
    excerpts = []
    for number, hit in enumerate(hits, start=1):
        metadata = hit["metadata"]
        page = f", page {metadata['page']}" if "page" in metadata else ""
        excerpts.append(f"Extrait [{number}] — Source : {metadata['source']}, {metadata['title']}{page}\n{hit['content']}")
    return "Extraits :\n\n" + "\n\n".join(excerpts) + f"\n\nQuestion : {question}"


class GardenAssistant:
    """Gardening assistant: loads the embedding model once, then answers questions with their sources."""

    def __init__(self, chunk_size=DEFAULT_CHUNK_SIZE, top_k=DEFAULT_TOP_K, model=LLM_MODEL, mode=RETRIEVAL_MODE):
        self.chunk_size = chunk_size
        self.top_k = top_k
        self.mode = mode
        self.model = model
        # Le modèle d'embedding est chargé une seule fois, puis réutilisé pour toutes les questions
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    def answer(self, question):
        """Return the answer to a question, the sources it cites, and its latency, token counts and cost."""
        start = time.perf_counter()
        hits = retrieve(question, self.embedding_model, self.chunk_size, self.top_k, self.mode)
        retrieval_seconds = time.perf_counter() - start

        response = call_llm(build_prompt(question, hits), model=self.model)
        total_seconds = time.perf_counter() - start
        answer_text = response["text"].strip()
        # Cas rare : le modèle a utilisé toute la longueur autorisée sans écrire de texte
        if not answer_text:
            answer_text = EMPTY_ANSWER_MESSAGE

        # On ne garde comme sources que les extraits réellement cités dans la réponse, par exemple [2]
        cited_numbers = {int(number) for number in re.findall(r"\[(\d+)\]", answer_text)}
        sources = [
            {"number": number, **hit["metadata"], "similarity": hit["similarity"]}
            for number, hit in enumerate(hits, start=1)
            if number in cited_numbers
        ]

        # Les tokens de réflexion sont facturés comme des tokens de sortie
        billed_output_tokens = response["output_tokens"] + response["thinking_tokens"]
        return {
            "question": question,
            "answer": answer_text,
            "sources": sources,
            "model": self.model,
            "retrieved_chunk_ids": [hit["chunk_id"] for hit in hits],
            # Extraits numérotés tels qu'envoyés au LLM : servent à vérifier les citations et à juger la fidélité
            "retrieved_chunks": [
                {"number": number, "chunk_id": hit["chunk_id"], "content": hit["content"]}
                for number, hit in enumerate(hits, start=1)
            ],
            "retrieval_seconds": retrieval_seconds,
            "total_seconds": total_seconds,
            "input_tokens": response["input_tokens"],
            "output_tokens": response["output_tokens"],
            "thinking_tokens": response["thinking_tokens"],
            "cost_usd": estimate_cost(self.model, response["input_tokens"], billed_output_tokens),
        }


def print_result(result):
    """Print an answer with its sources, latency, token counts and cost."""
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
        f"{result['thinking_tokens']} de réflexion | Coût : {result['cost_usd']:.5f} $\n"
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

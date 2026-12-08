"""Streamlit chat interface of the gardening assistant."""

import sys
from pathlib import Path

import streamlit as st

# Permet d'importer les modules de src/ (l'application est lancée depuis la racine du projet)
sys.path.append(str(Path(__file__).resolve().parent / "src"))

from rag import GardenAssistant, LLMUnavailableError  # noqa: E402

# Nombre maximal de questions par visiteur et par session, pour limiter les coûts de l'application publique
MAX_QUESTIONS_PER_SESSION = 20

st.set_page_config(page_title="Assistant potager", page_icon="🥕")
st.title("🥕 Assistant potager")
st.caption(
    "Posez une question sur la culture de 20 légumes et fruits du potager. "
    "Les réponses viennent uniquement de documents publics (Wikipédia, Bruxelles Environnement, ministère de "
    "l'Agriculture de l'Ontario), avec leurs sources. Chaque question est traitée indépendamment des précédentes."
)


@st.cache_resource(show_spinner="Chargement des modèles…")
def load_assistant():
    """Create the assistant once for all visitors (the models stay in memory)."""
    return GardenAssistant()


def show_sources(sources):
    """Show the cited sources under an answer, in a section the visitor can open."""
    if not sources:
        return
    with st.expander("Sources"):
        for source in sources:
            page = f", page {source['page']}" if "page" in source else ""
            st.markdown(f"[{source['number']}] [{source['title']}]({source['url']}){page} — {source['section']}")


# L'historique ne sert qu'à l'affichage : il n'est pas envoyé au modèle
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources"))

question = st.chat_input("Par exemple : quand semer les radis ?")
if question:
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        questions_asked = sum(message["role"] == "user" for message in st.session_state.messages)
        sources = []
        if questions_asked > MAX_QUESTIONS_PER_SESSION:
            answer = f"Vous avez atteint la limite de {MAX_QUESTIONS_PER_SESSION} questions pour cette session. Merci de votre visite !"
        else:
            try:
                with st.spinner("Je cherche dans les documents…"):
                    result = load_assistant().answer(question)
                answer, sources = result["answer"], result["sources"]
            except LLMUnavailableError:
                answer = "Le service de réponse est momentanément indisponible. Réessayez dans quelques minutes."
        st.markdown(answer)
        show_sources(sources)
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})

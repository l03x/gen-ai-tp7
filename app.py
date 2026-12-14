"""Partie 5.A – Interface Streamlit du chatbot RAG.   Lancer :  streamlit run app.py"""
import time
import streamlit as st
from config import MODELE, client
from partie4_rag import RAG

st.set_page_config(page_title="Assistant IA générative", page_icon="🎓")
st.title("🎓 Assistant du module IA générative")


@st.cache_resource                      # chargé une seule fois (le script est ré-exécuté à chaque interaction)
def charger_rag():
    return RAG()


rag = charger_rag()
with st.sidebar:
    st.header("Paramètres")
    T = st.slider("Temperature", 0.0, 1.5, 0.1, 0.1)
    k = st.slider("Nombre de passages (k)", 1, 6, 3)
    utiliser_rag = st.toggle("Utiliser le RAG", value=True)
    if st.button("Effacer la conversation"):
        st.session_state.msgs = []

if "msgs" not in st.session_state:
    # historique conservé entre les ré-exécutions du script
    st.session_state.msgs = []
# Streamlit ré-exécute tout le script à chaque interaction : on réaffiche la conversation
for m in st.session_state.msgs:
    st.chat_message(m["role"]).write(m["content"])

if question := st.chat_input("Posez une question sur le cours…"):
    # mémoriser et afficher la question
    st.session_state.msgs.append({"role": "user", "content": question})
    st.chat_message("user").write(question)
    # prompt augmenté avec les k passages, ou question seule sans RAG
    if utiliser_rag:
        prompt, res = rag.prompt(question, k)
    else:
        prompt, res = question, []
    # réponse du LLM en streaming, affichée au fur et à mesure
    t0 = time.time()
    flux = client.chat.completions.create(model=MODELE, messages=[{"role": "user", "content": prompt}],
                                          temperature=T, reasoning_effort="low", stream=True)
    with st.chat_message("assistant"):
        reponse = st.write_stream(c.choices[0].delta.content or "" for c in flux)
        # sources consultables sous la réponse, puis réponse ajoutée à l'historique
        if res:
            with st.expander(f"Sources ({time.time() - t0:.1f} s)"):
                for j, (s, i) in enumerate(res):
                    st.markdown(f"**[{j + 1}] {rag.meta[i]['source']}** — score {s:.3f}\n\n> {rag.chunks[i]}")
    st.session_state.msgs.append({"role": "assistant", "content": reponse})

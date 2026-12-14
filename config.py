"""Configuration commune du TP 2 (modèles et appel au LLM via une API compatible OpenAI)."""
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()                     # BASE_URL, API_KEY et MODELE sont lus dans le fichier .env
MODELE = os.getenv("MODELE")
MODELE_EMB = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"   # d = 384, multilingue, CPU
client = OpenAI(base_url=os.getenv("BASE_URL"), api_key=os.getenv("API_KEY"))


def llm(messages, temperature=0.2, format=None, tools=None, modele=MODELE):
    """Appelle le LLM et renvoie l'objet message (contenu + éventuels tool_calls) sous forme de dict."""
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    options = {}
    if format == "json":
        options["response_format"] = {"type": "json_object"}
    elif isinstance(format, dict):
        options["response_format"] = {"type": "json_schema", "json_schema": {"name": "sortie", "schema": format}}
    if tools:
        options["tools"] = tools
    r = client.chat.completions.create(model=modele, messages=messages, temperature=temperature,
                                       reasoning_effort="low", **options)
    # exclude_none : le message est renvoyé tel quel dans l'historique (agent), sans champs vides
    return r.choices[0].message.model_dump(exclude_none=True)

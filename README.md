# TP 7 : Applications LLM, RAG et diffusion

Le LLM est appelé via une API compatible OpenAI (voir `config.py`) ; le modèle d'embedding
(`paraphrase-multilingual-MiniLM-L12-v2`) tourne en local.

## Installation

Prérequis : [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # crée .venv et installe les dépendances (Python 3.12)
cp .env.example .env         # puis renseigner BASE_URL, API_KEY et MODELE
```

Options :

```bash
uv sync --extra diffusion    # partie 6 : génération d'images (GENERER = True), ~2,5 Go de modèle
uv sync --extra bm25         # pour aller plus loin : recherche hybride BM25
```

## Exécution

Lancer les scripts depuis la racine du projet, dans cet ordre :

```bash
uv run python partie2_structure.py   # sorties structurées (Pydantic)
uv run python partie3_outils.py      # function calling natif
uv run python partie3_react.py       # ReAct (calculatrice sûre + glossaire)
uv run python partie4_index.py       # construit index/ (à lancer avant le RAG)
uv run python partie4_rag.py         # recherche, prompt augmenté, métriques P@k, R@k, MRR
uv run python partie5_mlflow.py      # runs MLflow (expérience « tp2-rag »)
uv run python partie6_diffusion.py   # équations de diffusion -> captures/planning_diffusion.png
```

Interfaces :

```bash
uv run streamlit run app.py          # chatbot RAG : http://localhost:8501
uv run mlflow ui                     # comparaison des runs : http://localhost:5000
```

## Remarques

- torch est installé en version CPU (index PyTorch CPU dans `pyproject.toml`), sans CUDA.
- `partie4_index.py` télécharge le modèle d'embedding (~470 Mo) au premier lancement.
- `app.py`, `partie4_rag.py` et `partie5_mlflow.py` ont besoin de l'index : lancer `partie4_index.py` d'abord.
- Le mode `schema` de la partie 2 suppose que l'API et le modèle acceptent `response_format` de type `json_schema`.
- `.env` contient la clé API : il est ignoré par git, ne jamais le commiter.

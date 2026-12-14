# TP 7 : Applications LLM, RAG et diffusion — Compte rendu

## Partie 1 : Mise en place

**1.1.** Au lieu d'Ollama, nous utilisons l'alternative de l'énoncé : une API compatible OpenAI (client `openai`,
`base_url` personnalisée), configurée dans `.env`. L'environnement est géré avec uv (`uv sync`), avec `torch` en
version CPU.

**1.2.** Le modèle est servi par une API : rien n'est téléchargé, donc pas de taille à relever. Le seul
modèle local est le modèle d'embedding de la partie 4.

**1.3.** `llm()` envoie les messages au LLM et renvoie le message de réponse (texte et éventuels appels d'outils).
`format` contraint la sortie : texte libre, JSON quelconque, ou JSON qui respecte un schéma imposé. `tools` décrit les
outils que le modèle peut demander d'appeler ; c'est l'application qui les exécute.

## Partie 2 : Sorties structurées

![Sortie de partie2_structure.py](captures/partie2_structure.png)

**2.1.** Dans le JSON Schema, le `Literal` devient une contrainte `enum` sur `sentiment`, et `ge`/`le` deviennent
`minimum`/`maximum` sur `note`.

**2.2.** Les trois JSON incorrects (sentiment « super », note 7, texte avant le JSON) sont rejetés par Pydantic, avec
un message qui indique la règle violée (début de la capture).

**2.3.**

| Mode | Essais | JSON valides | Sentiment exact /20 | Note exacte /20 | Durée (s) |
|---|---|---|---|---|---|
| prompt | 1 | 0 % | 0 | 0 | 38,0 |
| json | 1 | 95 % | 19 | 19 | 36,9 |
| schema | 1 | 100 % | 20 | 20 | 49,1 |
| prompt | 3 | 100 % | 20 | 20 | 73,8 |

Avec la consigne seule, le modèle entoure son JSON d'un bloc Markdown (` ```json `) : le contenu est juste mais la
réponse n'est pas analysable. La boucle de correction règle le problème au prix d'un appel supplémentaire par avis.
Le mode json impose un JSON mais pas sa structure : une réponse sur 20 est encore rejetée par Pydantic. Seul le
mode schema, qui impose la structure, est valide à chaque fois dès le premier essai.

**2.4.** Non : la validation vérifie la forme, pas la justesse. Un avis négatif classé « positif » reste un JSON
valide ; il faut comparer aux valeurs attendues de `avis.csv`. Ici les deux coïncident, mais ce sont deux mesures
différentes.

**2.5.** Le décodage contraint met à zéro la probabilité de tout token hors de l'ensemble autorisé A_t, puis
renormalise : p'(i | x<t) = p(i | x<t) · 𝟙[i ∈ A_t] / Σ_{j ∈ A_t} p(j | x<t). Après `"note":`, le schéma impose un
entier : le guillemet qui ouvrirait `"quatre"` n'est pas autorisé, il ne peut donc jamais être choisi.

## Partie 3 : Function calling et ReAct

![Sortie de partie3_outils.py](captures/partie3_outils.png)

**3.1.** Le LLM ne voit pas le code des outils, seulement leur nom, leur description et le schéma de leurs
paramètres. C'est avec ce texte qu'il décide quel outil appeler et avec quels arguments.

**3.2.** (Début de la capture.) Les notes de Salma sont renvoyées ; l'outil inconnu `rm_rf` est refusé par la liste blanche ; l'argument
inventé `city` provoque une erreur renvoyée au LLM au lieu de faire planter le programme.

**3.3.** Aucun outil n'a été appelé (capture ci-dessus) : le modèle répond sans météo, calcule la moyenne lui-même et
demande les notes de Salma. En interrogeant l'API directement, la réponse ne contient jamais d'appel d'outil : le
serveur utilisé ne transmet pas les outils au modèle. Avec une API qui les gère, on attendrait `get_meteo` pour la
question 1, `moyenne_ponderee` pour la 2, `notes_etudiant` puis `moyenne_ponderee` pour la 3, et aucun outil pour la 4.

**3.4.** (12 × 2 + 15 × 1 + 17,5 × 3) / (2 + 1 + 3) = 91,5 / 6 = **15,25**, ce que trouve aussi le modèle.

![Sortie de partie3_react.py](captures/partie3_react.png)

**4.1.** `calculatrice()` parcourt l'arbre syntaxique et n'accepte que des nombres et des opérations arithmétiques.
`eval` est interdit car l'expression est écrite par le LLM : c'est une entrée non fiable, et `eval` exécuterait
n'importe quel code Python.

**4.2.** L'expression est un appel de fonction, refusé avant toute exécution (« Bloqué » sur la capture).

**4.3.** Sans cette coupure, le LLM écrit lui-même une Observation inventée et raisonne dessus. On coupe sa sortie,
et c'est l'application qui ajoute la vraie observation.

**4.4.**

| | Natif | ReAct |
|---|---|---|
| Fiabilité | arguments structurés, validés par un schéma | dépend du respect du format texte |
| Modèles | seulement ceux (et les API) qui gèrent les outils | tout modèle qui suit des consignes |
| Sécurité | liste blanche, validation des arguments | idem, plus un interpréteur sûr (pas d'`eval`) |

Notre serveur illustre la compatibilité : le natif n'a jamais fonctionné, alors que ReAct a réussi les deux questions.

## Partie 4 : Embeddings, FAISS et RAG

![Sortie de partie4_index.py](captures/partie4_index.png)

**5.1.** La formule ⌈(L − o) / (c − o)⌉ prévoit **3 chunks** pour le premier document, ce que confirme le script.

**5.2.** Les embeddings sont de dimension **384** et de norme 1 : le produit scalaire de l'index est donc un cosinus.

**5.3.** Les phrases sans rapport (chat / bourse) sont presque orthogonales. En revanche, chat et félin, de sens
proche, sont moins similaires que félin et bourse : ce petit modèle capte mal le sens de phrases aussi courtes. Il
fonctionne bien mieux sur les passages du cours.

![Sortie de partie4_rag.py](captures/partie4_rag.png)

**6.1.** Sur l'exemple, P@5 = 2/5, R@5 = 2/3 et le rang réciproque de [x, y, a] vaut 1/3 : les fonctions donnent ces
valeurs (capture).

**6.2.**

| k | P@k | R@k | MRR |
|---|---|---|---|
| 1 | 0,900 | 0,850 | 0,950 |
| 3 | 0,367 | 1,000 | 0,950 |
| 5 | 0,220 | 1,000 | 0,950 |

Chaque question n'a qu'un ou deux documents pertinents : en augmentant k, on ajoute surtout des documents non
pertinents, donc la précision baisse alors que le rappel monte.

**6.3.** Pour top-k/top-p, le modèle répond à partir du contexte et cite ses sources [1][2]. Pour la Coupe du monde,
il répond « Je ne sais pas », comme le demande le prompt, même si FAISS renvoie toujours des passages.

**6.4.** (Fin de la capture, index construits par `partie4_index.py`.) Des chunks plus petits sont plus nombreux et donnent un meilleur classement, car chaque embedding parle d'un
seul sujet ; des chunks plus grands sont moins nombreux et dégradent le classement, mais apportent plus de contexte au
LLM. La taille de 60 mots est un bon compromis.

## Partie 5 : Streamlit et MLflow

![Application Streamlit](captures/app_streamlit.png)

**8.1.** Streamlit ré-exécute tout le script à chaque interaction : `st.session_state` conserve l'historique de la
conversation, et `@st.cache_resource` évite de recharger le modèle d'embedding et l'index à chaque fois.

![Application sans RAG](captures/app_sans_rag.png)

**8.2.** Avec RAG, la réponse est courte, tirée du cours et cite ses sources ; sur une question hors sujet, elle
refuse (capture). Sans RAG, la réponse est plus longue et détaillée, mais sans source, et rien ne garantit qu'elle
corresponde au cours.

![Interface MLflow](captures/mlflow_ui.png)

**8.3.** Les métriques de recherche ne dépendent pas de la température, la latence augmente avec k, et le refus hors
sujet fonctionne dans toutes les configurations. **Configuration retenue : k = 3, T = 0** : c'est le plus petit k qui
récupère tous les documents pertinents, il est plus rapide et moins cher que k = 5, et T = 0 rend les réponses
reproductibles.

**8.4.** 200 × 10 × 30 = 60 000 questions par mois, soit 54 M tokens en entrée et 12 M en sortie :
54 × 0,20 + 12 × 0,60 = **18 $ par mois**.

## Partie 6 : Modèles de diffusion

![Sortie de partie6_diffusion.py](captures/partie6_diffusion.png)

Les formules et résultats sont aussi mis en forme dans `docs/diffusion.pdf`, généré par le script.

**9.1.** Le signal décroît et le bruit croît avec t ; le SNR vaut 1 vers **t ≈ 259**, et à t = 1000 il ne reste
pratiquement que du bruit.

![Planning de bruit](captures/planning_diffusion.png)

**9.2.** Les deux méthodes donnent la même variance (environ 1) : le processus conserve la variance, et la forme
fermée permet de sauter directement à n'importe quel t. La corrélation entre x_t et x₀ vaut √ᾱ_t, la part du signal
qui reste.

**9.3.** x̂₀ = (x_t − √(1 − ᾱ_t) ε̂) / √ᾱ_t ; le CFG ε̂ = ε(∅) + w (ε(y) − ε(∅)) ignore le texte pour w = 0, le suit
pour w = 1 et l'accentue au-delà ; le slerp interpole le long d'un arc de cercle d'angle Ω entre z₁ et z₂. Le script
retrouve les exemples du cours.

**9.4.** L'interpolation linéaire réduit fortement la norme du latent, alors que le slerp la conserve. Un latent
obtenu par interpolation linéaire n'a plus l'allure d'un bruit gaussien et donne une image terne : il faut utiliser
le slerp.

**9.5.** Non réalisée. La graine fixe le bruit de départ : même graine et même prompt donnent la même image.

## Partie 7 : Synthèse

**10.1.** Architecture de l'application :

```mermaid
flowchart LR
    U["Utilisateur"] --> APP["Interface Streamlit<br/>app.py (cours 3.4)"]
    APP --> RAG["Recherche : embeddings + FAISS<br/>partie 4 (cours 3.5)"]
    RAG --> P["Prompt augmenté<br/>passages + consigne"]
    P --> LLM["LLM via API compatible OpenAI<br/>config.llm()"]
    LLM <--> OUT["Outils : function calling / ReAct<br/>partie 3"]
    LLM --> V["Sortie structurée validée<br/>Pydantic, partie 2"]
    LLM --> APP
    ML["MLflow : suivi des configurations<br/>partie 5 (cours 3.4)"] -.-> RAG
    ML -.-> LLM
```

La question passe par l'interface, la recherche récupère les passages du cours, le prompt augmenté est envoyé au
LLM, qui peut appeler des outils (exécutés par l'application) ou produire une sortie validée. MLflow compare les
configurations (k, T) hors ligne.

**10.2.** Deux améliorations :

- **Recherche hybride BM25 + RRF** : combiner la recherche par mots-clés et la recherche sémantique rattraperait les
  questions mal classées (comme « mode collapse »). Métrique : MRR et R@k sur le jeu d'évaluation.
- **Seuil de score** : si le meilleur passage est trop peu similaire, répondre « Je ne sais pas » sans appeler le
  LLM, ce qui rend le refus plus fiable et économise un appel. Métrique : taux de refus sur des questions hors sujet,
  et taux de faux refus sur des questions du cours.

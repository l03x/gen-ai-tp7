# TP 7 : Applications LLM, RAG et diffusion — Compte rendu

## Partie 1 : Mise en place du projet

### 1.1. Environnement et dépendances

Au lieu d'Ollama, nous avons utilisé l'alternative prévue par l'énoncé : une **API compatible OpenAI**, appelée avec
le client officiel `openai` et une `base_url` personnalisée. Aucun LLM n'est téléchargé en local.

L'environnement est géré avec **uv** (`pyproject.toml` + `uv.lock`, Python 3.12) au lieu de conda/pip :

```bash
uv sync                      # crée .venv et installe les dépendances
cp .env.example .env         # BASE_URL, API_KEY et MODELE
```

`torch` (requis par `sentence-transformers`) est installé en version **CPU** depuis l'index PyTorch CPU, ce qui
évite plusieurs Go de bibliothèques CUDA inutiles pour ce TP. La clé API est lue dans `.env`, qui est ignoré par git.

### 1.2. Vérification du modèle

Le modèle utilisé est `sonnet`, servi par une API compatible OpenAI (`http://localhost:8000`). Comme il n'est pas
téléchargé, il n'y a pas de taille à relever avec `ollama list`. Le seul modèle exécuté en local est le modèle
d'embedding `paraphrase-multilingual-MiniLM-L12-v2` (partie 4).

La vérification a été faite directement par les scripts : `partie2_structure.py` obtient des réponses du modèle
(voir partie 2).

### 1.3. La fonction `llm()`

`llm(messages, temperature, format, tools, modele)` envoie une conversation au LLM et renvoie le **message** de
réponse sous forme de dictionnaire (`content` et éventuellement `tool_calls`). Une chaîne seule est transformée en
message `user`.

- **`format`** contraint la forme de la sortie :
  - `None` : texte libre ;
  - `"json"` : `response_format = {"type": "json_object"}`, le modèle doit produire un JSON valide (structure libre) ;
  - un dictionnaire (JSON Schema) : `response_format = {"type": "json_schema", ...}`, la sortie doit respecter le schéma
    (décodage contraint).
- **`tools`** est la liste des outils (nom, description, paramètres en JSON Schema) que le modèle peut demander
  d'appeler ; il répond alors avec des `tool_calls` au lieu d'un texte, et c'est l'application qui exécute l'outil
  (partie 3).

Adaptation à l'API OpenAI : `llm()` renvoie `message.model_dump(exclude_none=True)`, ce qui garde le même accès
`msg["content"]` / `msg["tool_calls"]` qu'avec Ollama.

## Partie 2 : Sorties structurées

### 2.1. Classe `Avis` et JSON Schema

```python
class Avis(BaseModel):
    titre: str = Field(description="Titre du film")
    sentiment: Literal["positif", "négatif", "neutre"] = Field(description="Polarité globale de l'avis")
    note: int = Field(ge=0, le=5, description="Note sur 5 donnée par l'auteur")
    points_forts: list[str] = Field(default_factory=list, description="Qualités citées (0 à 3)")
```

Extrait de `Avis.model_json_schema()` :

```json
"sentiment": {"enum": ["positif", "négatif", "neutre"], "type": "string", ...},
"note":      {"type": "integer", "minimum": 0, "maximum": 5, ...},
"required":  ["titre", "sentiment", "note"]
```

- Le `Literal` devient une contrainte **`enum`** sur `sentiment`.
- `ge=0` et `le=5` deviennent **`minimum: 0`** et **`maximum: 5`** sur `note`, de type `integer`.
- `points_forts` a une valeur par défaut, il n'est donc pas dans `required`.

### 2.2. Rejet des JSON incorrects (sans LLM)

```python
for brut in ['{"titre":"X","sentiment":"super","note":3}',
             '{"titre":"X","sentiment":"positif","note":7}',
             'Voici : {"titre":"X","sentiment":"positif","note":3}']:
    try:
        Avis.model_validate_json(brut)
    except ValidationError as e:
        print("rejeté :", e.errors()[0]["msg"])
```

| JSON testé | Résultat |
|---|---|
| sentiment `"super"` | rejeté : `Input should be 'positif', 'négatif' or 'neutre'` |
| note `7` | rejeté : `Input should be less than or equal to 5` |
| texte avant le JSON | rejeté : `Invalid JSON: expected value at line 1 column 1` |

Les trois sorties sont bien rejetées : Pydantic vérifie à la fois la syntaxe JSON, les valeurs autorisées et les bornes.

### 2.3. Comparaison des stratégies

Modèle `sonnet`, température 0, 20 avis :

| Mode | Essais | JSON valides | Sentiment exact /20 | Note exacte /20 | Durée (s) |
|---|---|---|---|---|---|
| prompt | 1 | 0 % | 0 | 0 | 40,2 |
| json | 1 | 100 % | 20 | 20 | 39,0 |
| schema | 1 | 100 % | 20 | 20 | 51,8 |
| prompt | 3 | 100 % | 20 | 20 | 81,1 |

Exemple (mode schema) : `{'titre': 'Dune 2', 'sentiment': 'positif', 'note': 4, 'points_forts': ['Visuellement sublime', 'Musique incroyable']}`

**Analyse :**

- **prompt, 1 essai (0 %)** : la consigne seule ne suffit pas. En affichant la réponse brute, on voit que le modèle
  entoure son JSON d'un bloc Markdown :

  ````
  ```json
  {"titre": "Dune 2", "sentiment": "positif", "note": 4, ...}
  ```
  ````

  Le contenu est correct, mais la chaîne ne commence pas par `{`, donc `model_validate_json` échoue. Sans
  validation, les 20 extractions sont perdues.
- **json et schema (100 %)** : `response_format` impose une sortie JSON pure, toutes les réponses sont valides dès le
  premier essai.
- **prompt, 3 essais (100 %)** : la boucle de correction renvoie l'erreur au modèle, qui corrige sa réponse. La durée
  (81,1 s, environ 2 × 40,2 s) est cohérente avec deux appels par avis : le premier échoue, le second est valide.
  La correction fonctionne mais coûte un appel de plus par avis.
- Le mode **schema** est un peu plus lent (51,8 s contre 39,0 s) mais c'est le seul qui garantit aussi la structure
  (clés, types, valeurs) et pas seulement un JSON quelconque.

### 2.4. Un JSON valide garantit-il une extraction correcte ?

**Non.** La validation Pydantic vérifie la **forme** (JSON bien formé, clés présentes, `sentiment` parmi trois
valeurs, `note` entière entre 0 et 5), pas la **justesse** : un modèle peut renvoyer `"sentiment": "positif"` pour un
avis négatif, ou `"note": 3` pour un film noté 4/5, et le JSON reste valide.

C'est pourquoi on compare aussi aux colonnes `sentiment_attendu` et `note_attendue` de `avis.csv`. Dans notre
expérience, tous les JSON valides sont aussi corrects (20/20 sur le sentiment et la note dans les trois modes
valides), mais ce sont deux mesures distinctes. Inversement, en mode prompt avec 1 essai, le contenu était correct
mais le JSON invalide : 0/20, parce qu'une réponse non analysable est inutilisable par l'application.

### 2.5. Pourquoi le mode schema ne peut pas produire `"note": "quatre"`

Avec le décodage contraint, à chaque étape t on ne garde que les tokens autorisés par le schéma (ensemble A_t) et on
renormalise :

p'(i | x<t) = p(i | x<t) · 𝟙[i ∈ A_t] / Σ_{j ∈ A_t} p(j | x<t)

Après `"note":`, le schéma impose `"type": "integer"`. A_t ne contient donc que des tokens qui commencent un entier
(chiffres) ; le guillemet `"` qui ouvrirait la chaîne `"quatre"` n'est pas dans A_t. Pour ce token,
𝟙[i ∈ A_t] = 0, donc p'(i | x<t) = 0 : quelle que soit la probabilité initiale que le modèle lui donne, il ne peut
jamais être choisi. Le modèle est obligé d'écrire un nombre.

Les bornes `minimum`/`maximum` ne sont pas toujours appliquées par le décodeur selon le fournisseur ; la validation
Pydantic reste donc utile en complément pour rejeter, par exemple, une note de 7.

## Partie 3 : Function calling et simulation d'outils

### 3.1. Rôle de la description des outils

Le LLM ne voit jamais le code Python des outils : il ne connaît que leur **nom**, leur **description** et le
**JSON Schema** de leurs paramètres (liste `OUTILS`). C'est uniquement à partir de ce texte qu'il décide :

- **s'il** doit appeler un outil et **lequel** (ex. « Renvoie les notes de TP et d'examen d'un étudiant… » permet
  de relier la question sur Salma à `notes_etudiant`) ;
- **avec quels arguments** : noms (`prenom`, `ville`), types (`number`, `array`, `string`) et paramètres obligatoires
  (`required`).

Une description vague ou ambiguë conduit à ne pas appeler l'outil, à appeler le mauvais outil ou à inventer des
arguments. La description joue le rôle de documentation pour le modèle.

### 3.2. Vérification de `executer_appel()` sans LLM

| Appel | Résultat |
|---|---|
| `notes_etudiant("Salma")` | `{'TP': 17.0, 'Examen': 14.5}` |
| outil inconnu `rm_rf` | `{'erreur': 'outil rm_rf non autorisé'}` |
| `get_meteo(city="Settat")` | `{'erreur': "get_meteo() got an unexpected keyword argument 'city'"}` |

- La **liste blanche** (`if nom not in FONCTIONS`) empêche d'exécuter un outil que l'application ne propose pas,
  même si le modèle le demande.
- Un argument inventé (`city` au lieu de `ville`) provoque une `TypeError`, transformée en message `{"erreur": ...}`.
  Le programme ne plante pas et l'erreur peut être renvoyée au LLM pour qu'il corrige son appel.

### 3.3. Boucle `agent()` : outils appelés

Résultat de `partie3_outils.py` :

| Question | Outil appelé | Réponse du modèle |
|---|---|---|
| Quel temps fait-il à Settat ? | aucun | « Je n'ai pas accès à un outil météo en temps réel… » |
| Moyenne de 12 (coef 2), 15 (coef 1), 17,5 (coef 3) | aucun | calcule lui-même : 91,5 / 6 = **15,25** |
| Moyenne de Salma (TP 40 %, examen 60 %) | aucun | « Il me manque les notes de Salma… » |
| Qu'est-ce qu'un token ? | aucun (normal) | « Un token est une unité de texte (mot, partie de mot ou caractère)… » |

**Aucun outil n'a été appelé**, y compris quand c'était indispensable (météo, notes de Salma). Pour comprendre
pourquoi, nous avons envoyé un appel direct à l'API avec la liste `OUTILS` et la question météo :

```
finish_reason: stop
tool_calls: None
content: Je n'ai pas accès en temps réel à internet, donc je ne peux pas consulter la météo actuelle à Settat…
```

La requête contient bien les outils, mais la réponse n'a jamais de `tool_calls` : le serveur compatible OpenAI
utilisé (`localhost:8000`) **ne transmet pas les outils au modèle**. Le modèle répond donc comme s'il n'en avait
aucun. Notre boucle `agent()` fonctionne (elle renvoie directement `msg["content"]` quand il n'y a pas de
`tool_calls`), mais la démonstration du function calling natif n'est pas possible avec ce serveur.

Comportement attendu avec une API qui gère les outils :

| Question | Appel attendu |
|---|---|
| 1 | `get_meteo(ville="Settat")` |
| 2 | `moyenne_ponderee(notes=[12, 15, 17.5], coefficients=[2, 1, 3])` |
| 3 | `notes_etudiant(prenom="Salma")`, puis `moyenne_ponderee(notes=[17.0, 14.5], coefficients=[0.4, 0.6])` |
| 4 | aucun outil, réponse directe |

On remarque aussi que pour la question 3, sans l'outil, le modèle ne peut que demander les notes : les données
de l'application ne lui sont accessibles que par les outils.

### 3.4. Vérification à la main (question 2)

$$\bar{x} = \frac{12 \times 2 + 15 \times 1 + 17{,}5 \times 3}{2 + 1 + 3} = \frac{24 + 15 + 52{,}5}{6} = \frac{91{,}5}{6} = 15{,}25$$

L'outil `moyenne_ponderee([12, 15, 17.5], [2, 1, 3])` renvoie aussi `{'moyenne': 15.25}`, et le modèle trouve la
même valeur en calculant lui-même. Pour Salma, l'outil donnerait 0,4 × 17 + 0,6 × 14,5 = 6,8 + 8,7 = **15,5**
(`moyenne_ponderee([17.0, 14.5], [0.4, 0.6])` = `{'moyenne': 15.5}`).

### 4.1. `calculatrice()`, `analyser()` et interdiction de `eval`

Tests sans LLM (`partie3_react.py`) :

```
14.8333 1024
Bloqué : expression non autorisée
('action', 'calculatrice', '(12 + 15 + 17.5) / 3')
('reponse', 'La moyenne vaut 14,83.')
```

`calculatrice()` analyse l'expression avec `ast.parse` puis parcourt l'arbre : seuls les nombres, les opérations
binaires de `OPS` (`+ - * / **`) et le moins unaire sont évalués ; tout autre nœud lève `ValueError`.
`analyser()` cherche d'abord une ligne `Action : outil[argument]` (regex `Action\s*:\s*(\w+)\s*\[(.*?)\]`),
sinon une ligne `Réponse : …`.

**Pourquoi interdire `eval` ?** L'argument de l'action est écrit par le LLM, donc c'est une entrée non fiable (il
peut être influencé par l'utilisateur ou par un document : injection de prompt). `eval` exécute n'importe quel code
Python avec les droits du programme : lecture/suppression de fichiers, commandes système, accès réseau. Une
calculatrice n'a besoin que d'arithmétique, on n'autorise donc que ça.

### 4.2. Test de `__import__('os').system('ls')`

Résultat : `Bloqué : expression non autorisée`. L'expression est analysée comme un appel de fonction (nœud
`ast.Call`), qui n'est ni un nombre, ni une opération autorisée : `ev()` lève `ValueError` **avant toute
exécution**. Avec `eval`, cette expression aurait lancé la commande `ls` sur la machine.

### 4.3. Pourquoi couper la sortie au mot « Observation »

Le LLM génère du texte en continuant le motif du prompt : après une ligne `Action`, il a tendance à écrire
lui-même une ligne `Observation : …` avec un résultat **inventé** (hallucination), puis à continuer son raisonnement
sur cette fausse valeur. En coupant sa sortie à `Observation`, on ne garde que sa Pensée et son Action ; c'est
l'application qui exécute l'outil et ajoute la **vraie** observation à la trace avant de rappeler le LLM.

Exécution avec le LLM :

```
Q : Quelle est la moyenne de 12, 15 et 17,5 ?
   Action calculatrice[(12 + 15 + 17.5) / 3] → 14.8333
R : La moyenne de 12, 15 et 17,5 est environ 14,83.

Q : Que signifie top-p ? Donne la définition du glossaire.
   Action glossaire[top-p] → garde le plus petit ensemble de tokens de probabilité cumulée >= p
R : Top-p (ou nucleus sampling) désigne la méthode qui garde le plus petit ensemble de tokens dont la probabilité
    cumulée est supérieure ou égale à p.
```

Les deux questions utilisent le bon outil avec un argument correct, et la réponse finale reprend l'observation.

### 4.4. Function calling natif (3.A) vs simulation ReAct (3.B)

| Critère | Function calling natif | ReAct (prompt + regex) |
|---|---|---|
| **Fiabilité** | arguments structurés en JSON, validés par un schéma ; pas d'analyse de texte | dépend du respect du format par le modèle ; la regex peut échouer si le modèle dévie (Observation inventée, format modifié) |
| **Modèles compatibles** | seulement les modèles (et les API/serveurs) qui gèrent `tools` | n'importe quel modèle capable de suivre des consignes, via une simple API texte |
| **Sécurité** | liste blanche et validation des arguments par l'application | même exigence, et en plus l'argument est du texte libre : il faut un interpréteur sûr (AST, pas `eval`) |

Notre expérience illustre la question de **compatibilité** : avec le même modèle et le même serveur, la version
native n'a jamais appelé d'outil (le serveur ignore `tools`), alors que ReAct a fonctionné sur les deux questions,
car il ne demande rien de plus que du texte. En revanche, le natif reste préférable quand il est disponible : il est
plus robuste et ne dépend pas d'un format de texte. Dans les deux cas, c'est **l'application** qui exécute l'outil
et qui doit valider ce que propose le modèle.

## Partie 4 : Embeddings, FAISS et RAG

### 5.1. Découpage en chunks

Avec un pas de c − o mots, le nombre de chunks est :

$$n = \max\left(1, \left\lceil \frac{L - o}{c - o} \right\rceil\right)$$

Pour le premier document (L = 131, c = 60, o = 10) : n = ⌈121 / 50⌉ = ⌈2,42⌉ = **3 chunks**
(mots 0–59, 50–109 et 100–130 ; chaque chunk partage 10 mots avec le précédent).

Le script confirme : `1er document : L = 131 mots -> 3 chunks attendus, 3 obtenus`, et **26 chunks** au total pour
les 12 documents.

### 5.2. Embeddings et index

```
Embeddings : (26, 384) | normes : [1. 1. 1.]
Index enregistré : index/cours.faiss ( 26 vecteurs )
```

- Dimension des embeddings : **d = 384** (un vecteur par chunk).
- Norme : **1** : les vecteurs sont normalisés (`normalize_embeddings=True`). Le produit scalaire calculé par
  `IndexFlatIP` est donc exactement le **cosinus** : cos(u, v) = u · v / (‖u‖ ‖v‖) = u · v.
- `IndexFlatIP` est un index **exact** : la question est comparée aux 26 vecteurs (pas d'approximation, suffisant
  pour un petit corpus).

### 5.3. Matrice des cosinus

Phrases : (1) « Le chat dort sur le canapé », (2) « Un félin se repose », (3) « La bourse a chuté ».

|  | (1) | (2) | (3) |
|---|---|---|---|
| (1) chat | 1 | 0,16 | −0,05 |
| (2) félin | 0,16 | 1 | 0,33 |
| (3) bourse | −0,05 | 0,33 | 1 |

- La diagonale vaut 1 (chaque phrase avec elle-même).
- (1) et (3), de sens sans rapport, sont presque orthogonales (−0,05).
- (1) et (2) ont un sens proche sans aucun mot commun, mais leur cosinus reste **faible (0,16)**, et même inférieur
  à celui de (2) et (3) (0,33), qui n'ont pas de rapport. On attendait l'inverse.

Le modèle (`MiniLM`, petit et multilingue) capte mal la proximité sur des phrases aussi courtes : « félin » et
« se repose » ne sont pas assez rapprochés de « chat » et « dort ». Cela montre que la similarité sémantique n'est
pas parfaite et que les valeurs absolues du cosinus dépendent du modèle. Sur le corpus du cours (passages plus longs),
la recherche fonctionne quand même bien (voir 6.2).

### 6.1. Métriques de recherche

Avec n_k = nombre de documents pertinents parmi les k premiers documents distincts :

$$P@k = \frac{n_k}{k} \qquad R@k = \frac{n_k}{|\text{pertinents}|} \qquad RR = \frac{1}{\text{rang du premier pertinent}}$$

Vérification sur l'exemple :

- trouvés = [a, b, c, d, e], pertinents = {a, c, z}, k = 5 : a et c sont trouvés, donc
  P@5 = 2/5 = **0,4** et R@5 = 2/3 ≈ **0,667** (z n'est jamais trouvé).
- rang réciproque de [x, y, a] avec a pertinent : a est au rang 3, donc RR = **1/3 ≈ 0,333**.

Les fonctions donnent bien `(0.4, 0.6666666666666666)` et `0.3333333333333333`.

### 6.2. Évaluation sur les 10 questions

| k | P@k | R@k | MRR |
|---|---|---|---|
| 1 | 0,900 | 0,850 | 0,950 |
| 3 | 0,367 | 1,000 | 0,950 |
| 5 | 0,220 | 1,000 | 0,950 |

Détail (k = 3) : 9 questions sur 10 ont le bon document en premier (RR = 1). La seule erreur est
« Qu'est-ce que le mode collapse ? », pour laquelle `06_diffusion.txt` sort avant `05_gan.txt` (RR = 0,5).

**Pourquoi P@k baisse quand k augmente ?** Chaque question n'a qu'**un** document pertinent (deux pour la dernière).
Le numérateur de P@k ne peut donc pas dépasser 1 (ou 2), alors que le dénominateur k augmente : P@k est au maximum
1/k. Les documents ajoutés quand k grandit sont forcément non pertinents. Par exemple, à k = 3 : 8 questions donnent
1/3, la question « mode collapse » 1/3 et la dernière 2/3, soit (8 × 1/3 + 1/3 + 2/3) / 10 ≈ 0,367.

À l'inverse, **R@k augmente** (0,85 → 1) : plus on récupère de passages, plus on a de chances d'inclure tous les
documents pertinents. À k = 1, la question sur la diffusion n'atteint que R = 1/2 (un seul de ses deux documents) et
la question « mode collapse » R = 0. Le **MRR ne dépend pas de k** (0,95) : il est calculé sur le classement
complet et ne regarde que le rang du premier document pertinent.

Pour un RAG, le rappel est le plus important : il faut que le bon passage soit dans le contexte. k = 3 atteint
R@3 = 1 avec un prompt court.

### 6.3. Génération : citation des sources et refus hors sujet

**Question du cours** : « Quelle est la différence entre top-k et top-p ? »

```
R : Le top-k conserve uniquement les k tokens les plus probables, puis renormalise leurs probabilités pour que
    leur somme vaille 1 (valeur typique k = 40 ou 50). Le top-p (nucleus sampling) conserve le plus petit ensemble
    de tokens dont la probabilité cumulée atteint au moins p (par exemple p = 0,9). La différence clé est que le
    nombre de tokens retenus par le top-k est fixe, alors que celui retenu par le top-p s'adapte à la confiance du
    modèle [...] [1][2].
Sources : ['03_topk_topp.txt', '03_topk_topp.txt', '09_faiss.txt']
```

Le modèle **cite ses sources** ([1][2], les deux passages de `03_topk_topp.txt`) et sa réponse reprend le contenu
du contexte (k = 40 ou 50, p = 0,9). Il n'utilise pas le passage [3] (`09_faiss.txt`), qui n'est pas pertinent.

**Question hors sujet** : « Qui a gagné la Coupe du monde 2022 ? »

```
R : Je ne sais pas
Sources : ['03_topk_topp.txt', '09_faiss.txt', '03_topk_topp.txt']
```

Le modèle **refuse** de répondre, comme le demande le prompt. La recherche renvoie quand même k passages (FAISS
renvoie toujours les k plus proches, même s'ils sont sans rapport, faute de seuil de score) ; c'est la consigne
« Réponds UNIQUEMENT à partir du CONTEXTE… » qui empêche le modèle d'utiliser ses connaissances générales, alors qu'il
connaît probablement la réponse. Même comportement dans l'application Streamlit : « c'est quoi une liste chaînée »
donne « Je ne sais pas. ».

### 6.4. Influence de la taille des chunks (o = 10)

| c | Chunks | k | P@k | R@k | MRR |
|---|---|---|---|---|---|
| 30 | 63 | 1 | 1,000 | 0,950 | 1,000 |
|  |  | 3 | 0,333 | 0,950 | 1,000 |
|  |  | 5 | 0,220 | 1,000 | 1,000 |
| 60 | 26 | 1 | 0,900 | 0,850 | 0,950 |
|  |  | 3 | 0,367 | 1,000 | 0,950 |
|  |  | 5 | 0,220 | 1,000 | 0,950 |
| 120 | 13 | 1 | 0,800 | 0,750 | 0,883 |
|  |  | 3 | 0,367 | 1,000 | 0,883 |
|  |  | 5 | 0,220 | 1,000 | 0,883 |

(Mesures obtenues en reconstruisant l'index en mémoire pour chaque c, avec les mêmes 10 questions.)

- **Nombre de chunks** : il varie à peu près comme 1/(c − o) : 63 pour c = 30, 26 pour c = 60, 13 pour c = 120
  (à peu près un chunk par document, les fiches faisant environ 100 à 130 mots).
- **Métriques** : les petits chunks donnent le meilleur classement (MRR = 1, P@1 = 1) ; les grands chunks le
  dégradent (MRR = 0,883). Un petit chunk parle d'un seul sujet, son embedding est précis et proche de la question ;
  un grand chunk mélange plusieurs idées et son embedding (moyenne de tout le passage) est plus « dilué ».
- **Compromis** : un chunk trop petit coupe les explications et donne peu de contexte au LLM pour rédiger sa réponse
  (il faut alors un k plus grand) ; un chunk trop grand allonge le prompt (coût, latence) et rend la recherche moins
  précise. c = 60 est un compromis raisonnable ici ; c = 30 est meilleur pour la recherche seule sur ce corpus.

## Partie 5 : Déploiement avec Streamlit et suivi avec MLflow

### 8.1. Application Streamlit

![Application Streamlit](captures/app_streamlit.png)

L'application (`uv run streamlit run app.py`) permet de régler la température et k, d'activer ou non le RAG, affiche
la réponse en streaming et les sources dans un `st.expander`. Sur la capture, la question du cours (« c'est quoi
top-p ») reçoit une réponse citée [1][2], et la question hors sujet (« c'est quoi une liste chaînée ») reçoit
« Je ne sais pas. ».

**Pourquoi `st.session_state` ?** Streamlit **ré-exécute tout le script** à chaque interaction (message envoyé,
curseur déplacé…). Une variable Python normale serait remise à zéro à chaque fois et la conversation serait perdue.
`st.session_state` est conservé entre les ré-exécutions (pour une session navigateur) : on y garde l'historique
`msgs`, qui est réaffiché à chaque exécution.

**Pourquoi `@st.cache_resource` ?** Sans cache, chaque interaction rechargerait le modèle d'embedding, l'index FAISS
et les chunks (plusieurs secondes). `@st.cache_resource` exécute `charger_rag()` **une seule fois** et réutilise le
même objet `RAG` pour toutes les exécutions et toutes les sessions. C'est adapté aux ressources lourdes, partagées et
non modifiées (modèles, index, connexions).

Adaptation : l'appel `ollama.chat(..., stream=True)` est remplacé par le client OpenAI
(`client.chat.completions.create(..., stream=True)`), en lisant `chunk.choices[0].delta.content` dans
`st.write_stream`.

### 8.2. Réponses avec et sans RAG

Question du cours : « Pourquoi divise-t-on par la racine de d_k dans l'attention ? » (k = 3, T = 0,1, même prompt
que l'application).

**Avec RAG** :

```
La division par la racine carrée de d_k évite la saturation du softmax lorsque la dimension augmente [1][2].
Sources : ['04_attention.txt', '04_attention.txt', '08_embeddings.txt']
```

**Sans RAG** : une longue réponse (titres Markdown, formules, tableau), qui explique que la variance de Q·Kᵀ
croît comme d_k, que le softmax devient trop « piqué », que les gradients s'effondrent, et cite le papier
*Attention Is All You Need* (Vaswani et al., 2017). Aucune source du cours.

| | Avec RAG | Sans RAG |
|---|---|---|
| Contenu | court, uniquement ce que disent les passages du cours | détaillé, connaissances générales du modèle |
| Sources | citées ([1][2]), vérifiables dans l'expander | aucune, impossible de vérifier |
| Hors sujet | « Je ne sais pas » | répond à tout |

Avec RAG, la réponse est **ancrée** dans le cours : plus courte, mais vérifiable et cohérente avec ce qui est
enseigné. Sans RAG, ce modèle connaît bien le sujet et donne une réponse plus complète, mais rien ne garantit
qu'elle soit exacte ou conforme au cours, et sur un sujet absent de ses connaissances il pourrait halluciner. La
réponse avec RAG est limitée par le contexte récupéré (3 passages de 60 mots) : un k ou des chunks plus grands
donneraient plus de détails.

### 8.3. Comparaison des configurations avec MLflow

![Interface MLflow](captures/mlflow_ui.png)

Résultats de `partie5_mlflow.py` (expérience `tp2-rag`, 6 runs) :

| Run | P@k | R@k | MRR | Latence moyenne (s) | Refus hors sujet |
|---|---|---|---|---|---|
| k=1, T=0.0 | 0,900 | 0,85 | 0,95 | 1,84 | 1 |
| k=1, T=0.8 | 0,900 | 0,85 | 0,95 | 1,81 | 1 |
| k=3, T=0.0 | 0,367 | 1,00 | 0,95 | 2,16 | 1 |
| k=3, T=0.8 | 0,367 | 1,00 | 0,95 | 2,34 | 1 |
| k=5, T=0.0 | 0,220 | 1,00 | 0,95 | 2,43 | 1 |
| k=5, T=0.8 | 0,220 | 1,00 | 0,95 | 2,54 | 1 |

Remarques :

- MLflow refuse le caractère `@` dans les noms de métriques : elles sont enregistrées sous `P_at_k` et `R_at_k`.
- P@k, R@k et MRR ne dépendent pas de T : ils mesurent seulement la recherche (embedding + FAISS), qui a lieu avant
  la génération. Le MRR ne dépend pas non plus de k (il est calculé sur le classement complet).
- La latence augmente avec k (prompt plus long : 1,8 s → 2,2 s → 2,5 s) ; l'effet de T est négligeable (écarts de
  l'ordre du bruit, moyenne sur 4 questions seulement).
- Le refus hors sujet vaut 1 partout : le modèle répond « Je ne sais pas » même à T = 0,8.

**Configuration retenue : k = 3, T = 0.**

- **k = 3** : c'est le plus petit k qui atteint **R@k = 1** (tous les documents pertinents sont dans le contexte). À
  k = 1, R@1 = 0,85 : pour 15 % des cas, le LLM n'aurait pas le bon passage. k = 5 n'améliore pas le rappel mais
  allonge le prompt (latence 2,43 s contre 2,16 s, et plus de tokens payés) et ajoute des passages non pertinents
  (P@5 = 0,22).
- **T = 0** : la qualité de la recherche et le refus sont identiques, la latence est un peu plus faible, et les
  réponses sont reproductibles, ce qui convient à un assistant factuel qui doit s'en tenir au cours.

### 8.4. Coût mensuel avec une API payante

Hypothèses : 200 étudiants × 10 questions/jour, n_in = 900 tokens (prompt augmenté), n_out = 200 tokens,
0,20 $ par million de tokens en entrée et 0,60 $ par million en sortie, mois de 30 jours.

- Coût par question : 900 × 0,20/10⁶ + 200 × 0,60/10⁶ = 0,00018 + 0,00012 = **0,0003 $**
- Questions par mois : 200 × 10 × 30 = **60 000**
- Tokens par mois : 60 000 × 900 = 54 M en entrée, 60 000 × 200 = 12 M en sortie

$$\text{Coût} = 54 \times 0{,}20 + 12 \times 0{,}60 = 10{,}80 + 7{,}20 = \mathbf{18\ \$ / mois}$$

Le prompt augmenté représente 60 % du coût (10,80 $) : augmenter k ou la taille des chunks augmente directement
n_in, donc le coût. C'est un argument supplémentaire pour k = 3 plutôt que k = 5.

## Partie 6 : Modèles de diffusion

### 9.1. Planning de bruit

Planning linéaire : β_t de 10⁻⁴ à 0,02 sur T = 1000 pas, α_t = 1 − β_t, ᾱ_t = ∏ α_s, SNR(t) = ᾱ_t / (1 − ᾱ_t).

| t | ᾱ_t | √ᾱ_t (signal) | √(1 − ᾱ_t) (bruit) | SNR |
|---|---|---|---|---|
| 1 | 0,99990 | 1,000 | 0,010 | 9999 |
| 100 | 0,89702 | 0,947 | 0,321 | 8,71 |
| 250 | 0,52409 | 0,724 | 0,690 | 1,10 |
| 500 | 0,07859 | 0,280 | 0,960 | 0,085 |
| 1000 | 0,00004 | 0,006 | 1,000 | ≈ 0 |

![Planning de bruit](planning_diffusion.png)

Le **SNR vaut 1 vers t ≈ 259** : c'est le pas où le signal et le bruit ont la même puissance (ᾱ_t = 0,5, donc
√ᾱ_t = √(1 − ᾱ_t) ≈ 0,707). Le signal disparaît vite : à t = 500, il ne reste que 28 % d'amplitude, et à t = 1000,
x_T est pratiquement du bruit pur N(0, I), ce qui permet de démarrer la génération à partir d'un bruit aléatoire.

### 9.2. Itération pas à pas vs forme fermée

```
t=250 : var itérée = 1.004 | var directe = 1.002 | corr(x_t, x0) itérée = 0.723 vs √ᾱ = 0.724
```

- **Variance** : itérer 250 pas x_t = √α_t x_{t−1} + √β_t ε donne une variance de 1,004 ; appliquer directement
  la forme fermée x_t = √ᾱ_t x₀ + √(1 − ᾱ_t) ε donne 1,002. Les deux sont égales à 1 aux fluctuations
  d'échantillonnage près (200 000 valeurs). C'est attendu : avec Var(x₀) = 1,
  Var(x_t) = ᾱ_t · 1 + (1 − ᾱ_t) · 1 = 1. Le processus **préserve la variance**, et la forme fermée permet de
  sauter directement à n'importe quel t sans simuler les pas intermédiaires (utile pour l'entraînement).
- **Corrélation** : corr(x_t, x₀) = 0,723, contre √ᾱ_250 = 0,724. En effet Cov(x_t, x₀) = √ᾱ_t Var(x₀) = √ᾱ_t, et
  les deux variances valent 1, donc corr(x_t, x₀) = **√ᾱ_t** : c'est exactement la part du signal d'origine qui reste
  dans x_t.

### 9.3. Estimation de x₀, classifier-free guidance et slerp

**Estimation de x₀** (on inverse la forme fermée avec le bruit prédit ε̂) :

$$\hat{x}_0 = \frac{x_t - \sqrt{1 - \bar\alpha_t}\,\hat\varepsilon}{\sqrt{\bar\alpha_t}}$$

Pour t = 250, x_t = 0,90, ε̂ = 0,50 : x̂₀ = (0,90 − 0,690 × 0,50) / 0,724 = 0,555 / 0,724 ≈ **0,767**
(le script donne `0.767`).

**Classifier-free guidance** :

$$\hat\varepsilon = \varepsilon(\varnothing) + w\,(\varepsilon(y) - \varepsilon(\varnothing))$$

Avec ε(∅) = 0,2 et ε(y) = 0,5 : `{0: 0.2, 1: 0.5, 7.5: 2.45}`.

- w = 0 : prédiction **non conditionnelle** (le texte est ignoré) ;
- w = 1 : prédiction **conditionnelle** simple ;
- w = 7,5 : 0,2 + 7,5 × 0,3 = 2,45 : on **extrapole** au-delà de la prédiction conditionnelle, dans la direction
  « texte − sans texte ». L'image suit davantage le prompt, au prix de la diversité (et d'artefacts si w est trop
  grand).

**Slerp** (interpolation sphérique), avec Ω l'angle entre z₁ et z₂ :

$$\Omega = \arccos\frac{z_1 \cdot z_2}{\|z_1\|\,\|z_2\|}, \qquad
\text{slerp}(z_1, z_2, \lambda) = \frac{\sin((1-\lambda)\Omega)}{\sin\Omega} z_1 + \frac{\sin(\lambda\Omega)}{\sin\Omega} z_2$$

### 9.4. Norme des latents interpolés (64 × 64 × 4, λ = 0,5)

```
‖z1‖ = 127.7 | ‖lerp(0,5)‖ = 90.2 | ‖slerp(0,5)‖ = 127.4
```

- Un latent gaussien de dimension d = 64 × 64 × 4 = 16 384 a une norme proche de √d = **128** (127,7 mesuré) : en
  grande dimension, presque tous les échantillons de N(0, I) sont sur une « coquille » de rayon √d.
- Deux latents indépendants sont presque **orthogonaux** (Ω ≈ 90°). L'interpolation linéaire au milieu donne donc
  ‖(z₁ + z₂)/2‖ ≈ √(128² + 128²) / 2 = 128 / √2 ≈ **90,5** (90,2 mesuré) : la norme chute de 30 %.
- Le slerp reste sur la sphère : **127,4**, comme un vrai échantillon.

**Conclusion** : un latent obtenu par lerp n'a pas la norme d'un bruit gaussien « typique ». Le modèle n'a jamais vu
de bruit de ce type pendant l'entraînement, et l'image décodée est souvent terne ou floue au milieu de
l'interpolation. Le slerp conserve la norme et donne des images intermédiaires de bonne qualité : c'est la méthode
à utiliser pour interpoler dans l'espace latent.

### 9.5. Génération d'images (optionnel)

Non réalisée : `GENERER = False` et le modèle `stabilityai/sd-turbo` (≈ 2,5 Go) n'a pas été téléchargé.

Sur le principe, la **graine** fixe le générateur aléatoire, donc le **bruit initial** z_T (et le bruit ajouté
pendant l'échantillonnage). Avec la même graine, le même prompt et les mêmes paramètres, on obtient la même image ;
changer la graine donne une autre composition pour le même prompt. Le nombre de pas (1 ou 4 pour sd-turbo, modèle
distillé pour très peu de pas) influe sur la finesse des détails.

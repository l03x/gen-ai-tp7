"""Partie 3.A – Function calling natif avec Ollama : le LLM choisit l'outil, l'application l'exécute."""
import json
from config import llm

# ------------------------------------------------------------------ 1) Les outils (fonctions Python réelles)
NOTES = {"ali": {"TP": 15.5, "Examen": 12.0}, "salma": {"TP": 17.0, "Examen": 14.5}, "youssef": {"TP": 11.0, "Examen": 9.5}}


def moyenne_ponderee(notes: list, coefficients: list) -> dict:
    """Moyenne pondérée : somme(note_i * coef_i) / somme(coef_i)."""
    if len(notes) != len(coefficients) or not notes:
        return {"erreur": "listes vides ou de tailles différentes"}
    m = sum(n * c for n, c in zip(notes, coefficients)) / sum(coefficients)
    return {"moyenne": round(m, 2)}


def notes_etudiant(prenom: str) -> dict:
    """Renvoie les notes d'un étudiant (base de données simulée)."""
    return NOTES.get(prenom.lower(), {"erreur": f"étudiant « {prenom} » inconnu"})


def get_meteo(ville: str) -> dict:
    """Météo simulée (une vraie application appellerait une API web)."""
    return {"ville": ville, "temperature_c": 24, "ciel": "dégagé"}


FONCTIONS = {"moyenne_ponderee": moyenne_ponderee, "notes_etudiant": notes_etudiant, "get_meteo": get_meteo}

# ------------------------------------------------------------------ 2) Description des outils (JSON Schema)
OUTILS = [
    {"type": "function", "function": {
        "name": "moyenne_ponderee",
        "description": "Calcule la moyenne pondérée d'une liste de notes avec leurs coefficients.",
        "parameters": {"type": "object", "properties": {
            "notes": {"type": "array", "items": {"type": "number"}, "description": "Notes sur 20"},
            "coefficients": {"type": "array", "items": {"type": "number"}, "description": "Coefficients associés"}},
            "required": ["notes", "coefficients"]}}},
    {"type": "function", "function": {
        "name": "notes_etudiant",
        "description": "Renvoie les notes de TP et d'examen d'un étudiant du module à partir de son prénom.",
        "parameters": {"type": "object", "properties": {"prenom": {"type": "string"}}, "required": ["prenom"]}}},
    {"type": "function", "function": {
        "name": "get_meteo",
        "description": "Donne la météo actuelle d'une ville.",
        "parameters": {"type": "object", "properties": {"ville": {"type": "string"}}, "required": ["ville"]}}},
]


# ------------------------------------------------------------------ 3) Boucle de function calling
def executer_appel(appel):
    nom, args = appel["function"]["name"], appel["function"]["arguments"]
    if isinstance(args, str):
        args = json.loads(args)
    # on refuse tout outil absent de FONCTIONS
    if nom not in FONCTIONS:                         # liste blanche : on n'exécute que nos outils
        return {"erreur": f"outil {nom} non autorisé"}
    # exécution de l'outil ; une erreur d'arguments est renvoyée au LLM au lieu de planter
    try:
        return FONCTIONS[nom](**args)
    except TypeError as e:                           # arguments inventés ou manquants
        return {"erreur": str(e)}


def agent(question, max_tours=4, verbose=True):
    messages = [{"role": "system", "content": "Tu es l'assistant du module d'IA générative. Utilise les outils "
                                              "quand c'est utile. Réponds en français, brièvement."},
                {"role": "user", "content": question}]
    for _ in range(max_tours):
        msg = llm(messages, temperature=0.0, tools=OUTILS)
        messages.append(msg)
        # pas d'appel d'outil : le LLM a donné sa réponse finale
        if not msg.get("tool_calls"):
            return msg["content"]
        # sinon on exécute chaque outil demandé et on renvoie son résultat (rôle tool)
        for appel in msg["tool_calls"]:
            res = executer_appel(appel)
            if verbose:
                print(f"   → {appel['function']['name']}({appel['function']['arguments']}) = {res}")
            messages.append({"role": "tool", "content": json.dumps(res, ensure_ascii=False),
                             "tool_call_id": appel["id"]})     # API OpenAI : tool_call_id au lieu de tool_name
    return "(nombre maximal de tours atteint)"


if __name__ == "__main__":
    # 3.2 : vérification de executer_appel() sans LLM
    for appel in [{"function": {"name": "notes_etudiant", "arguments": {"prenom": "Salma"}}},
                  {"function": {"name": "rm_rf", "arguments": {}}},
                  {"function": {"name": "get_meteo", "arguments": {"city": "Settat"}}}]:
        print(f"{appel['function']['name']}({appel['function']['arguments']}) -> {executer_appel(appel)}")
    for q in ["Quel temps fait-il à Settat ?",
              "Calcule la moyenne de 12 (coef 2), 15 (coef 1) et 17,5 (coef 3).",
              "Quelle est la moyenne de Salma si le TP compte 40 % et l'examen 60 % ?",
              "Explique en une phrase ce qu'est un token."]:
        print(f"\n{'=' * 80}\nQ : {q}\n{'-' * 80}")   # les appels d'outils s'affichent entre Q et R
        print(f"R : {agent(q)}")
    print("=" * 80)

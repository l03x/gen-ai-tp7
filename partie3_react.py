"""Partie 3.B – Simulation d'utilisation d'outils (schéma ReAct) sans function calling natif."""
import ast
import operator as op
import re
from config import llm

# ------------------------------------------------------------------ Outils simulés
OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.Pow: op.pow, ast.USub: op.neg}


def calculatrice(expr: str) -> float:
    """Évalue une expression arithmétique de façon SÛRE (pas d'eval : seuls nombres et + - * / ** sont permis)."""
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        # opération autorisée (+ - * / **) : on évalue les deux opérandes récursivement
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        # moins unaire (ex. -3)
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.operand))
        raise ValueError("expression non autorisée")
    return round(ev(ast.parse(expr.replace(",", "."), mode="eval").body), 4)


GLOSSAIRE = {"top-p": "garde le plus petit ensemble de tokens de probabilité cumulée >= p",
             "rag": "génération augmentée par récupération de documents",
             "faiss": "bibliothèque de recherche de plus proches voisins (Meta)"}


def glossaire(terme: str) -> str:
    return GLOSSAIRE.get(terme.strip().lower(), "terme absent du glossaire")


OUTILS = {"calculatrice": calculatrice, "glossaire": glossaire}

PROMPT_REACT = """Tu résous des questions en alternant les lignes suivantes :
Pensée : ton raisonnement
Action : outil[argument]      (outils disponibles : calculatrice[expression], glossaire[terme])
Observation : (fournie par le système, ne l'écris JAMAIS toi-même)
... (répéter si nécessaire)
Réponse : la réponse finale

Exemple :
Question : Combien font 3 fois 7,5 ?
Pensée : je dois multiplier.
Action : calculatrice[3 * 7.5]
Observation : 22.5
Réponse : 3 fois 7,5 font 22,5.

Question : """

# capture l'outil et l'argument dans « Action : outil[argument] »
MOTIF_ACTION = re.compile(r"Action\s*:\s*(\w+)\s*\[(.*?)\]")


def analyser(texte):
    """Renvoie ('action', outil, argument), ('reponse', texte) ou ('rien', None)."""
    # une action est prioritaire, sinon on cherche la réponse finale
    m = MOTIF_ACTION.search(texte)
    if m:
        return "action", m.group(1), m.group(2)
    r = re.search(r"Réponse\s*:\s*(.*)", texte, re.S)
    return ("reponse", r.group(1).strip()) if r else ("rien", None)


def react(question, max_etapes=5, generer=None, verbose=True):
    generer = generer or (lambda p: llm(p, temperature=0.0)["content"])
    trace = PROMPT_REACT + question + "\n"
    for _ in range(max_etapes):
        sortie = generer(trace)
        sortie = sortie.split("Observation")[0]          # on coupe toute observation inventée par le LLM
        trace += sortie
        res = analyser(sortie)
        if res[0] == "action":
            _, outil, arg = res
            try:
                obs = OUTILS[outil](arg) if outil in OUTILS else f"outil inconnu : {outil}"
            except Exception as e:
                obs = f"erreur : {e}"
            trace += f"\nObservation : {obs}\n"
            if verbose:
                print(f"   Action {outil}[{arg}] → {obs}")
        elif res[0] == "reponse":
            return res[1]
    return "(pas de réponse finale)"


if __name__ == "__main__":
    # Tests hors-ligne du parseur et des outils (sans LLM)
    print(f"{'=' * 80}\nTests sans LLM\n{'-' * 80}")
    print(calculatrice("(12 + 15 + 17,5) / 3"), calculatrice("2 ** 10"))
    try:
        calculatrice("__import__('os').system('ls')")
    except ValueError as e:
        print("Bloqué :", e)
    print(analyser("Pensée : je calcule.\nAction : calculatrice[(12 + 15 + 17.5) / 3]"))
    print(analyser("Pensée : j'ai fini.\nRéponse : La moyenne vaut 14,83."))
    # Avec le LLM
    for q in ["Quelle est la moyenne de 12, 15 et 17,5 ?", "Que signifie top-p ? Donne la définition du glossaire."]:
        print(f"\n{'=' * 80}\nQ : {q}\n{'-' * 80}")   # les actions s'affichent entre Q et R
        print(f"R : {react(q)}")
    print("=" * 80)

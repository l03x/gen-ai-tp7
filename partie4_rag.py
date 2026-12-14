"""Partie 4.B – Recherche, prompt augmenté, génération et évaluation d'un système RAG."""
import json
import faiss
from partie4_index import encodeur

PROMPT = """Tu es l'assistant du module « IA générative et modèles de langues ».
Réponds UNIQUEMENT à partir du CONTEXTE. Si la réponse n'y figure pas, réponds exactement : « Je ne sais pas ».
Cite les sources utilisées entre crochets, par exemple [1].

CONTEXTE :
{contexte}

QUESTION : {question}
RÉPONSE :"""

# Jeu d'évaluation : question -> document(s) pertinent(s)
EVAL = [("Comment le top-p choisit-il les tokens ?", ["03_topk_topp.txt"]),
        ("Quelle température utiliser pour une extraction d'informations ?", ["02_temperature.txt"]),
        ("Pourquoi divise-t-on par la racine de d_k dans l'attention ?", ["04_attention.txt"]),
        ("Qu'est-ce que le mode collapse ?", ["05_gan.txt"]),
        ("De combien Stable Diffusion compresse-t-il l'image ?", ["07_stable_diffusion.txt"]),
        ("Quel index FAISS calcule un cosinus exact ?", ["09_faiss.txt"]),
        ("Où conserver l'historique d'une conversation dans Streamlit ?", ["12_deploiement.txt"]),
        ("Qui exécute la fonction lors d'un function calling ?", ["11_function_calling.txt"]),
        ("Comment fonctionne l'algorithme BPE ?", ["01_tokenisation.txt"]),
        ("Que fait un modèle de diffusion pendant l'entraînement ?", ["06_diffusion.txt", "07_stable_diffusion.txt"])]


class RAG:
    def __init__(self, encode=None, index_path="index/cours.faiss", chunks_path="index/chunks.json"):
        self.encode = encode or encodeur()
        self.index = faiss.read_index(index_path)
        d = json.load(open(chunks_path, encoding="utf-8"))
        self.chunks, self.meta = d["chunks"], d["meta"]

    def rechercher(self, question, k=3):
        # embedding de la question puis ses k plus proches voisins dans l'index
        q = self.encode([question])
        scores, ids = self.index.search(q, k)
        return [(float(s), int(i)) for s, i in zip(scores[0], ids[0]) if i >= 0]

    def prompt(self, question, k=3):
        res = self.rechercher(question, k)
        # un passage numéroté par ligne, avec sa source, pour que le LLM cite [j]
        contexte = "\n".join(f"[{j + 1}] ({self.meta[i]['source']}) {self.chunks[i]}" for j, (_, i) in enumerate(res))
        return PROMPT.format(contexte=contexte, question=question), res

    def repondre(self, question, k=3, temperature=0.1):
        from config import llm
        p, res = self.prompt(question, k)
        return llm(p, temperature=temperature)["content"], [self.meta[i]["source"] for _, i in res]


# ------------------------------------------------------------------ métriques de recherche
def precision_rappel(sources_trouvees, pertinents, k):
    top = list(dict.fromkeys(sources_trouvees))[:k]           # documents distincts, dans l'ordre
    # P@k = pertinents trouvés / k ; R@k = pertinents trouvés / nombre de pertinents
    inter = len(set(top) & set(pertinents))
    return inter / k, inter / len(pertinents)


def rang_reciproque(sources_trouvees, pertinents):
    # 1 / rang du premier document pertinent, 0 s'il n'apparaît pas
    for r, s in enumerate(dict.fromkeys(sources_trouvees), start=1):
        if s in pertinents:
            return 1 / r
    return 0.0


def evaluer(rag, k=3, verbose=False):
    P, R, RR = [], [], []
    for q, pert in EVAL:
        src = [rag.meta[i]["source"] for _, i in rag.rechercher(q, k=10)]
        p, r = precision_rappel(src, pert, k)
        P.append(p); R.append(r); RR.append(rang_reciproque(src, pert))
        if verbose:
            print(f"  RR = {RR[-1]:.2f} | {q[:55]:55s} -> {list(dict.fromkeys(src))[:3]}")
    n = len(EVAL)
    return {"P@k": sum(P) / n, "R@k": sum(R) / n, "MRR": sum(RR) / n}


if __name__ == "__main__":
    rag = RAG()
    q = "Quelle est la différence entre top-k et top-p ?"
    for s, i in rag.rechercher(q):
        print(f"{s:.3f}  {rag.meta[i]['source']}  {rag.chunks[i][:70]}...")
    print("\n--- Prompt augmenté ---\n", rag.prompt(q)[0][:700], "...")
    # 6.1 : vérification des métriques sur l'exemple de l'énoncé
    print("\nP@5, R@5 :", precision_rappel(list("abcde"), {"a", "c", "z"}, 5),
          "| RR([x, y, a]) :", rang_reciproque(list("xya"), {"a"}))
    for k in (1, 3, 5):
        print(f"k = {k} :", {m: round(v, 3) for m, v in evaluer(rag, k).items()})
    evaluer(rag, 3, verbose=True)
    # 6.4 : influence de la taille des chunks (index construits par partie4_index.py)
    print()
    for c in (30, 60, 120):
        r = rag if c == 60 else RAG(rag.encode, f"index/cours_c{c}.faiss", f"index/chunks_c{c}.json")
        print(f"c = {c:3d} ({len(r.chunks):2d} chunks) :", {k: {m: round(v, 3) for m, v in evaluer(r, k).items()} for k in (1, 3)})
    for question in [q, "Qui a gagné la Coupe du monde 2022 ?"]:
        rep, sources = rag.repondre(question)
        print(f"\nQ : {question}\nR : {rep}\nSources : {sources}")

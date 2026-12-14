"""Partie 4.A – Indexation RAG : découpage en chunks, embeddings, index FAISS."""
import glob
import json
import math
import os
import numpy as np
import faiss


def charger_corpus(dossier="data/corpus"):
    docs = []
    for chemin in sorted(glob.glob(f"{dossier}/*.txt")):
        texte = open(chemin, encoding="utf-8").read()
        docs.append({"source": os.path.basename(chemin), "titre": texte.split("\n")[0], "texte": texte})
    return docs


def decouper(texte, c=60, o=10):
    """Découpe un texte en chunks de c mots avec un recouvrement de o mots (pas = c - o)."""
    assert 0 <= o < c
    mots = texte.split()
    L = len(mots)
    # nombre de chunks (au moins 1 pour un texte court)
    n = max(1, math.ceil((L - o) / (c - o)))          # n_chunks = ceil((L - o) / (c - o))
    # chunk i : c mots à partir de i * (c - o), donc o mots en commun avec le précédent
    return [" ".join(mots[i * (c - o): i * (c - o) + c]) for i in range(n)]


def construire_chunks(docs, c=60, o=10):
    chunks, meta = [], []
    for d in docs:
        for j, ch in enumerate(decouper(d["texte"], c, o)):
            chunks.append(ch); meta.append({"source": d["source"], "titre": d["titre"], "num": j})
    return chunks, meta


def encodeur(nom=None):
    """Renvoie une fonction texte(s) -> embeddings normalisés (float32)."""
    from sentence_transformers import SentenceTransformer
    from config import MODELE_EMB
    m = SentenceTransformer(nom or MODELE_EMB)
    return lambda textes: m.encode(textes, normalize_embeddings=True, convert_to_numpy=True).astype("float32")


def construire_index(E):
    # index exact : la recherche compare la question à tous les vecteurs
    index = faiss.IndexFlatIP(E.shape[1])              # produit scalaire = cosinus (vecteurs normalisés)
    index.add(E)
    return index


if __name__ == "__main__":
    docs = charger_corpus()
    L = len(docs[0]["texte"].split())
    print(f"{len(docs)} documents ; 1er document : L = {L} mots -> "
          f"{math.ceil((L - 10) / (60 - 10))} chunks attendus, {len(decouper(docs[0]['texte']))} obtenus")
    chunks, meta = construire_chunks(docs)
    print(f"{len(chunks)} chunks au total")
    encode = encodeur()
    E = encode(chunks)
    print("Embeddings :", E.shape, "| normes :", np.linalg.norm(E, axis=1)[:3].round(3))
    index = construire_index(E)
    os.makedirs("index", exist_ok=True)
    faiss.write_index(index, "index/cours.faiss")
    json.dump({"chunks": chunks, "meta": meta}, open("index/chunks.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("Index enregistré : index/cours.faiss (", index.ntotal, "vecteurs )")

    # 6.4 : mêmes étapes pour d'autres tailles de chunks (évaluées dans partie4_rag.py)
    for c in (30, 120):
        ch, me = construire_chunks(docs, c)
        faiss.write_index(construire_index(encode(ch)), f"index/cours_c{c}.faiss")
        json.dump({"chunks": ch, "meta": me}, open(f"index/chunks_c{c}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(f"c = {c} : {len(ch)} chunks -> index/cours_c{c}.faiss")

    # Similarité sémantique : sans mot commun
    p = encode(["Le chat dort sur le canapé", "Un félin se repose", "La bourse a chuté"])
    print("Matrice des cosinus :\n", (p @ p.T).round(2))

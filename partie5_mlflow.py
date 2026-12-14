"""Partie 5.B – Suivre et comparer des configurations RAG avec MLflow.   Interface :  mlflow ui"""
import time
import mlflow
from partie4_rag import RAG, evaluer, EVAL

mlflow.set_experiment("tp2-rag")
rag = RAG()

for k in (1, 3, 5):
    for T in (0.0, 0.8):
        with mlflow.start_run(run_name=f"k={k}_T={T}"):
            # TODO : enregistrer les paramètres (modèle d'embedding, index, taille de chunk, k, T)
            mlflow.log_params({"modele_emb": "paraphrase-multilingual-MiniLM-L12-v2", "index": "IndexFlatIP",
                               "chunk_mots": 60, "recouvrement": 10, "k": k, "temperature": T})
            # TODO : enregistrer les métriques de recherche renvoyées par evaluer(rag, k)
            mlflow.log_metrics(evaluer(rag, k))                  # P@k, R@k, MRR (ne dépendent pas de T)
            # TODO : mesurer la latence moyenne sur 4 questions et le refus d'une question hors sujet
            latences, refus = [], 0
            for q, _ in EVAL[:4]:
                t0 = time.time(); rep, _ = rag.repondre(q, k, T); latences.append(time.time() - t0)
            rep_hors, _ = rag.repondre("Qui a gagné la Coupe du monde 2022 ?", k, T)
            refus = int("ne sais pas" in rep_hors.lower())         # le modèle refuse-t-il hors contexte ?
            # TODO : enregistrer ces métriques et la dernière réponse (log_text)
            mlflow.log_metrics({"latence_moy_s": sum(latences) / len(latences), "refus_hors_sujet": refus})
            mlflow.log_text(rep, "derniere_reponse.txt")
            print(f"k={k} T={T} : latence = {sum(latences) / len(latences):.2f} s, refus hors sujet = {refus}")
print("Lancer « mlflow ui » puis ouvrir http://localhost:5000")

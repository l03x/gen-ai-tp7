"""Partie 2 – Sorties structurées : extraire des informations d'avis de films en JSON validé par Pydantic."""
import csv
import json
import time
from typing import Literal
from pydantic import BaseModel, Field, ValidationError
from config import llm


class Avis(BaseModel):
    """Contrat de sortie attendu pour chaque avis."""
    titre: str = Field(description="Titre du film")
    # Literal : seules ces trois valeurs sont acceptées
    sentiment: Literal["positif", "négatif", "neutre"] = Field(description="Polarité globale de l'avis")
    # ge/le : note entière bornée entre 0 et 5
    note: int = Field(ge=0, le=5, description="Note sur 5 donnée par l'auteur")
    # liste vide par défaut (default_factory)
    points_forts: list[str] = Field(default_factory=list, description="Qualités citées (0 à 3)")


CONSIGNE = ("Analyse l'avis de film suivant et réponds UNIQUEMENT avec un objet JSON contenant les clés "
            "titre, sentiment (positif, négatif ou neutre), note (entier de 0 à 5) et points_forts (liste).\n\nAvis : ")


def extraire(texte, mode="schema", essais_max=1):
    """mode = 'prompt' (consigne seule), 'json' (format JSON libre) ou 'schema' (JSON Schema imposé)."""
    # format demandé au LLM : aucun, JSON libre ou JSON Schema imposé
    fmt = {"prompt": None, "json": "json", "schema": Avis.model_json_schema()}[mode]
    messages = [{"role": "user", "content": CONSIGNE + texte}]
    for essai in range(essais_max):
        brut = llm(messages, temperature=0.0, format=fmt)["content"]
        try:
            return Avis.model_validate_json(brut), essai + 1
        except ValidationError as e:
            # Boucle de correction : on renvoie l'erreur au modèle
            messages += [{"role": "assistant", "content": brut},
                         {"role": "user", "content": f"Ta réponse est invalide : {e.errors()[0]['msg']}. "
                                                     "Renvoie uniquement le JSON corrigé."}]
    return None, essais_max


def taux_validite(resultats):
    """Taux_JSON = (1/N) * somme des indicatrices de validité."""
    # proportion de réponses validées (différentes de None)
    return sum(r is not None for r in resultats) / len(resultats)


if __name__ == "__main__":
    with open("data/avis.csv", encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    print(json.dumps(Avis.model_json_schema(), ensure_ascii=False, indent=1)[:400], "...")

    # 2.2 : trois JSON incorrects, rejetés sans appeler le LLM
    for brut in ['{"titre": "X", "sentiment": "super", "note": 3}',
                 '{"titre": "X", "sentiment": "positif", "note": 7}',
                 'Voici le JSON : {"titre": "X", "sentiment": "positif", "note": 3}']:
        try:
            Avis.model_validate_json(brut)
            print("accepté :", brut)
        except ValidationError as e:
            print(f"rejeté : {brut}\n   -> {e.errors()[0]['msg']}")
    print()

    for mode, essais in [("prompt", 1), ("json", 1), ("schema", 1), ("prompt", 3)]:
        t0 = time.time()
        res = [extraire(l["avis"], mode, essais)[0] for l in lignes]
        ok_sent = sum(r is not None and r.sentiment == l["sentiment_attendu"] for r, l in zip(res, lignes))
        ok_note = sum(r is not None and r.note == int(l["note_attendue"]) for r, l in zip(res, lignes))
        print(f"mode={mode:6s} essais={essais} | JSON valides = {taux_validite(res):.0%} | "
              f"sentiment exact = {ok_sent}/{len(lignes)} | note exacte = {ok_note}/{len(lignes)} | "
              f"{time.time() - t0:.1f} s")

    exemple, _ = extraire(lignes[0]["avis"])
    print("\nExemple :", exemple.model_dump())

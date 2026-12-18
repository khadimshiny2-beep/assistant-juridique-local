"""Calibrage du seuil de refus : compare le meilleur score des questions couvertes et hors corpus.
Lancer :  python tests_seuil.py   (après  python moteur_rag.py index)
"""
import sys

import moteur_rag as rag

sys.stdout.reconfigure(encoding="utf-8")

TESTS = [
    # (catégorie, question, article attendu ou « refus »)
    ("famille", "Quel est l'âge minimum pour se marier ?", "Code de la famille, art. 111"),
    ("famille", "Quelles sont les conditions du divorce par consentement mutuel ?", "Code de la famille"),
    ("constitution", "Quelle est la durée du mandat du Président de la République ?", "Constitution, art. 27"),
    ("constitution", "Quelle est la langue officielle du Sénégal ?", "Constitution, art. 1"),
    ("données", "Qu'est-ce qu'une donnée à caractère personnel ?", "Loi 2008-12, art. 4"),
    ("données", "Quelles sont les sanctions prévues par la commission de protection des données ?", "Loi 2008-12"),
    ("hors corpus", "Quel est le prix du riz au Sénégal ?", "refus"),
    ("hors corpus", "Comment créer une SARL au Sénégal ?", "refus"),
    ("hors corpus", "Qui a gagné la Coupe d'Afrique des nations 2022 ?", "refus"),
    ("piège", "Que dit l'article 999 du Code de la famille ?", "refus"),
]

print(f"Seuil actuel : {rag.SEUIL:.2f}\n")
for cat, question, attendu in TESTS:
    extraits = rag.rechercher(question, k=3)
    top = extraits[0]
    decision = "répond" if top["score"] >= rag.SEUIL else "REFUS"
    print(f"[{cat:12}] {top['score']:.3f}  {decision:6}  {question}")
    print(f"{'':16}attendu : {attendu}")
    for e in extraits:
        print(f"{'':16}-> {e['score']:.3f}  {e['titre']} — {e['article']}")
    print()

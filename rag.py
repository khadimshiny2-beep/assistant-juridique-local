"""Assistant juridique local (RAG) — Groupe 1, IndabaX Sénégal.

Usage :
    python rag.py index              # lit textes/*.pdf, construit index/articles.faiss + index/articles.json
    python rag.py ask "question"     # pose une question en ligne de commande
    python rag.py check              # vérifie la connexion au serveur de génération

La clé API est lue dans le fichier .env ou l'environnement (jamais dans le code).
L'interface Streamlit (app.py) importe ce module : indexation, recherche et
génération. Les dépendances lourdes sont optionnelles : PyMuPDF (sinon
pypdfium2), mContriever/transformers (sinon encodage lexical hors ligne).
"""
from __future__ import annotations

import json
import os
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from agent import DEFAULT_BASE_URL, LLMConfig, chat_completion, list_models

RACINE = Path(__file__).resolve().parent
DOSSIER_TEXTES = RACINE / "textes"
DOSSIER_INDEX = RACINE / "index"
FICHIER_INDEX = DOSSIER_INDEX / "articles.faiss"
FICHIER_META = DOSSIER_INDEX / "articles.json"

try:
    from dotenv import load_dotenv

    load_dotenv(RACINE / ".env", override=True)
except ImportError:  # python-dotenv optionnel (l'interface lit aussi ses propres réglages)
    pass
# transformers 5.x charge par défaut des « hub kernels » (CUDA, inutiles sur CPU) dont la DLL
# est bloquée par le contrôle d'applications Windows de ce PC : on les désactive.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

NOM_EMB = "facebook/mcontriever-msmarco"
# Copie locale facultative (même fichiers que sur Hugging Face), utile sur un réseau lent
COPIE_LOCALE_EMB = RACINE / "modeles" / "mcontriever-msmarco"
BASE_URL = os.getenv("BASE_URL", DEFAULT_BASE_URL)
SEUIL = float(os.getenv("SEUIL", "0.40"))   # sous ce score : refus sans appeler le modèle
SEUIL_LEXICAL = float(os.getenv("SEUIL_LEXICAL", "0.22"))  # seuil du repli lexical hors ligne
K = int(os.getenv("K", "4"))                # nombre d'extraits envoyés au modèle
TAILLE_MORCEAU = 1500                       # caractères (~400 tokens, sous la limite de 512)

AVERTISSEMENT = "Cet outil informe et ne remplace pas un juriste."
REFUS = "Je ne trouve pas cette information dans les textes fournis."


def configurer_racine(racine: Path) -> None:
    """Réoriente textes/ et index/ (utilisé par l'interface et les tests)."""
    global RACINE, DOSSIER_TEXTES, DOSSIER_INDEX, FICHIER_INDEX, FICHIER_META, COPIE_LOCALE_EMB
    global _index, _meta, _tok, _modele, _mode_semantique
    racine = Path(racine)
    if racine == RACINE:
        return  # mêmes dossiers : on garde l'index en cache entre deux reruns Streamlit
    RACINE = racine
    DOSSIER_TEXTES = RACINE / "textes"
    DOSSIER_INDEX = RACINE / "index"
    FICHIER_INDEX = DOSSIER_INDEX / "articles.faiss"
    FICHIER_META = DOSSIER_INDEX / "articles.json"
    COPIE_LOCALE_EMB = RACINE / "modeles" / "mcontriever-msmarco"
    _index = _meta = _tok = _modele = _mode_semantique = None


# --------------------------------------------------------------------------
# 1. Extraction et découpage par article
# --------------------------------------------------------------------------
MOIS = ("janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|"
        "septembre|octobre|novembre|décembre|decembre")
# (pas de \b : dans un nom de fichier, « _ » compte comme une lettre)
RE_DATE = re.compile(rf"(?<!\d)(\d{{1,2}}(?:er)?[\s_]+(?:{MOIS})[\s_]+\d{{4}})(?!\d)", re.IGNORECASE)

# Début d'article, en début de ligne : « Article premier », « Article 2. », « Art. 3 - »,
# « ARTICLE 4 : », « Article 12 bis », « Article L.25 », « Article 2 Eléments constitutifs… ».
# Le numéro doit être suivi d'une ponctuation, d'une fin de ligne ou d'une MAJUSCULE (rubrique) :
# on évite ainsi les renvois du type « article 5 de la présente loi » coupés en début de ligne.
_ESP = r"[^\S\r\n]"  # espace horizontale (y compris insécable et saut de page)
RE_ART = re.compile(
    rf"(?im)^{_ESP}*«?{_ESP}*(?P<entete>art(?:icle)?\.?{_ESP}*"
    rf"(?P<num>premier|1er|unique|[LRD]{_ESP}*\.?{_ESP}*\d+(?:[.\-]\d+)*|\d+(?:[.\-]\d+)*)"
    rf"(?:{_ESP}+(?P<suffixe>bis|ter|quater|quinquies))?)"
    rf"{_ESP}*(?=[.:\-–—°’']|$|(?-i:[A-ZÀ-ÖØ-Þ«(]))"
)


def lire_pdf(chemin: Path) -> str:
    """Texte d'un PDF : PyMuPDF si installé, sinon pypdfium2 (ingest)."""
    try:
        import fitz  # PyMuPDF

        with fitz.open(chemin) as doc:
            texte = "\n".join(page.get_text() for page in doc)
    except ImportError:
        from ingest import extract_text

        texte = extract_text(str(chemin))
    lignes = [l for l in texte.splitlines() if not re.fullmatch(r"\s*-?\s*\d{1,4}\s*-?\s*", l)]
    return "\n".join(lignes)


def nom_article(m: re.Match) -> str:
    num = re.sub(r"\s", "", m.group("num"))
    if num.lower() in ("premier", "1er"):
        num = "premier"
    elif num.lower() == "unique":
        num = "unique"
    suffixe = f" {m.group('suffixe').lower()}" if m.group("suffixe") else ""
    return f"Article {num}{suffixe}"


def decouper_par_article(texte: str):
    """Liste de (article, texte). Ce qui précède le premier article est gardé comme « Préambule »."""
    reperes = list(RE_ART.finditer(texte))
    if not reperes:
        return [("Texte entier", texte.strip())]
    morceaux = []
    debut_1 = reperes[0].start()
    if len(texte[:debut_1].strip()) > 200:
        morceaux.append(("Préambule / visas", texte[:debut_1].strip()))
    for i, m in enumerate(reperes):
        fin = reperes[i + 1].start() if i + 1 < len(reperes) else len(texte)
        morceaux.append((nom_article(m), texte[m.start():fin].strip()))
    return morceaux


def titre_et_date(nom_fichier: str, texte: str):
    """Titre = nom du fichier (avant « _du_ » s'il y en a un) ; date = celle du nom, sinon celle du texte."""
    base = Path(nom_fichier).stem
    m = RE_DATE.search(base)
    if m:
        date = m.group(1).replace("_", " ")
        titre = base[: m.start()].removesuffix("_").removesuffix("_du").removesuffix("_")
    else:
        titre = base
        m = RE_DATE.search(texte[:3000])
        annee = re.search(r"(19|20)\d{2}", base)
        date = m.group(1) if m else (annee.group(0) if annee else "date inconnue")
    return titre.replace("_", " ").strip(), " ".join(date.split())


def construire_corpus(verbeux: bool = True):
    corpus = []
    pdfs = sorted(DOSSIER_TEXTES.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"Aucun PDF dans {DOSSIER_TEXTES}. Déposez-y les textes officiels.")
    for chemin in pdfs:
        texte = lire_pdf(chemin)
        if len(texte.strip()) < 100:
            if verbeux:
                print(f"  ! Peu ou pas de texte (PDF scanné ?) : {chemin.name} — ignoré")
            continue
        titre, date = titre_et_date(chemin.name, texte)
        articles = decouper_par_article(texte)
        for article, contenu in articles:
            contenu = re.sub(r"[ \t]+", " ", contenu)
            parties = [contenu[k:k + TAILLE_MORCEAU] for k in range(0, len(contenu), TAILLE_MORCEAU)]
            for j, partie in enumerate(parties):
                corpus.append({
                    "titre": titre,
                    "date": date,
                    "article": article if len(parties) == 1 else f"{article} (partie {j + 1}/{len(parties)})",
                    "fichier": chemin.name,
                    "texte": partie,
                })
        if verbeux:
            print(f"  {chemin.name} : {len(articles)} articles — titre « {titre} », date « {date} »")
    return corpus


# --------------------------------------------------------------------------
# 2. Embeddings mContriever (ou repli lexical hors ligne) + index FAISS
# --------------------------------------------------------------------------
_tok = _modele = None
_mode_semantique = None

_STOPWORDS = {
    "les", "des", "une", "est", "que", "qui", "dans", "sur", "par", "avec",
    "aux", "ses", "son", "sa", "mais", "plus", "pas", "tout", "tous", "toute",
    "cette", "ces", "leur", "leurs", "nous", "vous", "elle", "elles", "ils",
    "sont", "ete", "etre", "avoir", "fait", "faire", "dont", "pour", "the",
    "du", "de", "la", "le", "un", "et", "en", "au", "ce", "il", "on", "se", "ne",
}


def _encoder_semantique() -> bool:
    """Vrai si mContriever (torch + transformers) peut être utilisé."""
    global _mode_semantique
    if _mode_semantique is None:
        force = os.getenv("JURIDIQUE_EMBEDDING", "").strip().lower()
        if force in ("lexical", "lexicale", "hors-ligne"):
            _mode_semantique = False
        else:
            try:
                import torch  # noqa: F401
                from transformers import AutoModel, AutoTokenizer  # noqa: F401

                _mode_semantique = True
            except Exception:
                _mode_semantique = False
    return _mode_semantique


def _charger_encodeur():
    global _tok, _modele
    if _modele is None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        source = COPIE_LOCALE_EMB if (COPIE_LOCALE_EMB / "pytorch_model.bin").exists() else NOM_EMB
        _tok = AutoTokenizer.from_pretrained(source)
        _modele = AutoModel.from_pretrained(source).eval()
    return _tok, _modele


def _encoder_lexical(textes):
    """Repli hors ligne : sac de mots haché et normalisé (recherche lexicale)."""
    import hashlib

    import numpy as np

    dim = 2048
    mat = np.zeros((len(textes), dim), dtype="float32")
    for i, text in enumerate(textes):
        t = unicodedata.normalize("NFKD", text.lower())
        t = "".join(ch for ch in t if not unicodedata.combining(ch))
        for word in re.findall(r"[a-z0-9]+", t):
            if len(word) <= 2 or word in _STOPWORDS:
                continue
            h = int(hashlib.md5(word.encode()).hexdigest(), 16)
            mat[i, h % dim] += 1.0
    norm = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9
    return mat / norm


def encoder(textes, lot=16, verbeux=True):
    """Vecteurs mContriever (mean pooling, normalisation L2) ou vecteurs lexicaux."""
    if not _encoder_semantique():
        return _encoder_lexical(textes)

    import numpy as np
    import torch

    tok, modele = _charger_encodeur()
    vecs = []
    for i in range(0, len(textes), lot):
        enc = tok(textes[i:i + lot], padding=True, truncation=True, max_length=512, return_tensors="pt")
        with torch.inference_mode():
            sortie = modele(**enc).last_hidden_state
            masque = enc["attention_mask"].unsqueeze(-1).float()
            v = (sortie * masque).sum(1) / masque.sum(1)
            vecs.append(torch.nn.functional.normalize(v, dim=-1).numpy())
        if verbeux and len(textes) > lot:
            print(f"\r  encodage {min(i + lot, len(textes))}/{len(textes)}", end="", flush=True)
    if verbeux and len(textes) > lot:
        print()
    return np.vstack(vecs).astype("float32")


def construire_index(verbeux: bool = True):
    import faiss

    if verbeux:
        print("Extraction et découpage :")
    corpus = construire_corpus(verbeux=verbeux)
    if not corpus:
        raise RuntimeError("Aucun texte exploitable dans textes/ (PDF scannés ? un OCR est nécessaire).")
    if verbeux:
        print(f"{len(corpus)} morceaux. Encodage…")
    X = encoder([f"{c['titre']} — {c['article']}\n{c['texte']}" for c in corpus], verbeux=verbeux)
    index = faiss.IndexFlatIP(X.shape[1])  # produit scalaire = cosinus (vecteurs normalisés)
    index.add(X)
    DOSSIER_INDEX.mkdir(exist_ok=True)
    faiss.write_index(index, str(FICHIER_INDEX))
    FICHIER_META.write_text(json.dumps(corpus, ensure_ascii=False, indent=1), encoding="utf-8")
    global _index, _meta
    _index, _meta = index, corpus
    if verbeux:
        print(f"Index : {index.ntotal} vecteurs -> {FICHIER_INDEX.name}, métadonnées -> {FICHIER_META.name}")
    return corpus


def supprimer_index() -> None:
    """Efface l'index persistant (l'interface s'en sert pour « Vider l'index »)."""
    global _index, _meta
    for fichier in (FICHIER_INDEX, FICHIER_META):
        if fichier.exists():
            fichier.unlink()
    _index = _meta = None


def infos_index():
    """(nombre d'articles, nombre de PDF) ou None si aucun index lisible."""
    if not (FICHIER_INDEX.exists() and FICHIER_META.exists()):
        return None
    try:
        meta = json.loads(FICHIER_META.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return len(meta), len({m.get("fichier") for m in meta if m.get("fichier")})


_index = _meta = None


def charger_index():
    global _index, _meta
    if _index is None:
        import faiss

        if not FICHIER_INDEX.exists() or not FICHIER_META.exists():
            raise FileNotFoundError("Index absent : lancez d'abord python rag.py index")
        _index = faiss.read_index(str(FICHIER_INDEX))
        _meta = json.loads(FICHIER_META.read_text(encoding="utf-8"))
        assert _index.ntotal == len(_meta), "index et métadonnées désynchronisés : reconstruire l'index"
    return _index, _meta


def _seuil_effectif() -> float:
    return SEUIL if _encoder_semantique() else SEUIL_LEXICAL


_RE_ART_CITE = re.compile(
    r"(?i)\bart(?:icle)?\.?\s+(premier|1er|unique|[LRD]\s*\.?\s*\d+(?:[.\-]\d+)*|\d+(?:[.\-]\d+)*)"
    r"(?:\s+(bis|ter|quater|quinquies)\b)?"
)


def _articles_cites(question: str):
    """Étiquettes d'articles explicitement demandées (« l'article 147 », « art. L.25 »)."""
    cibles = []
    for m in _RE_ART_CITE.finditer(question):
        num = re.sub(r"\s+", "", m.group(1))
        if num.lower() in ("premier", "1er"):
            num = "premier"
        suffixe = f" {m.group(2).lower()}" if m.group(2) else ""
        cibles.append(f"article {num}{suffixe}".lower())
    return cibles


def rechercher(question, k=K):
    index, meta = charger_index()
    cibles = _articles_cites(question)
    if cibles:
        # Question portant sur un article précis : on répond avec cet article, ou on refuse s'il est absent.
        trouves = []
        for entree in meta:
            base = entree.get("article", "").split(" (partie")[0].strip().lower()
            if base in cibles:
                trouves.append(dict(entree, score=1.0))
        return trouves[:k]
    q = encoder([question])
    if q.shape[1] != index.d:
        raise RuntimeError(
            f"Index construit avec un encodeur de dimension {index.d}, mais l'encodeur courant "
            f"produit {q.shape[1]} dimensions (mContriever absent). Reconstruisez l'index."
        )
    scores, ids = index.search(q, k)
    return [dict(meta[i], score=float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]


# --------------------------------------------------------------------------
# 3. Génération via une API compatible OpenAI (RunPod / vLLM)
# --------------------------------------------------------------------------
PROMPT_SYSTEME = """Tu es un assistant d'information juridique sur des textes officiels sénégalais.
Règles strictes :
1. Réponds UNIQUEMENT à partir des EXTRAITS fournis. N'utilise aucune connaissance extérieure.
2. Pour chaque affirmation, cite le titre du texte, le numéro d'article, la date, et recopie entre guillemets « » la phrase exacte de l'extrait qui la justifie.
3. Si les extraits ne permettent pas de répondre, réponds exactement : « """ + REFUS + """ »
4. N'invente jamais d'article, de loi, de date ni de citation.
5. Réponds en français, de façon claire et brève."""


@dataclass
class Reponse:
    """Résultat de l'agent : statut ∈ {ok, refus, extraits_seuls}."""
    statut: str
    texte: str
    extraits: List[dict] = field(default_factory=list)
    modele: Optional[str] = None
    erreur: Optional[str] = None


def repondre(question: str, llm: Optional[LLMConfig] = None) -> Reponse:
    """Cherche les articles pertinents puis rédige la réponse avec le modèle Meta."""
    question = (question or "").strip()
    if not question:
        return Reponse("refus", "Posez une question.")
    extraits = rechercher(question)
    seuil = _seuil_effectif()
    if not extraits or extraits[0]["score"] < seuil:
        meilleur = extraits[0]["score"] if extraits else 0.0
        return Reponse("refus", f"{REFUS}\n\n_(meilleur score {meilleur:.2f} < seuil {seuil:.2f})_")

    config = llm if llm is not None else LLMConfig.from_env()
    if not config.configured:
        return Reponse(
            "extraits_seuls",
            "Aucun modèle de langage configuré : voici les articles les plus pertinents "
            "trouvés dans les textes, sans synthèse :",
            extraits,
        )
    contexte = "\n\n".join(
        f"[EXTRAIT {i}] Titre : {e['titre']} | {e['article']} | Date : {e['date']}\n{e['texte']}"
        for i, e in enumerate(extraits, 1))
    messages = [
        {"role": "system", "content": PROMPT_SYSTEME},
        {"role": "user", "content": f"EXTRAITS :\n{contexte}\n\nQUESTION : {question}"},
    ]
    try:
        texte, modele = chat_completion(config, messages, temperature=0.0, max_tokens=700)
        if not texte:
            raise RuntimeError("réponse vide du modèle")
        return Reponse("ok", texte, extraits, modele)
    except Exception as err:  # serveur injoignable, clé refusée, pare-feu…
        return Reponse(
            "extraits_seuls",
            "Serveur de génération indisponible : voici les articles les plus pertinents "
            "trouvés dans les textes, sans synthèse :",
            extraits,
            erreur=f"{type(err).__name__}: {err}",
        )


def bloc_sources(extraits, longueur=350):
    lignes = []
    for i, e in enumerate(extraits, 1):
        extrait = " ".join(e["texte"].split())
        if len(extrait) > longueur:
            extrait = extrait[:longueur].rsplit(" ", 1)[0] + " …"
        lignes.append(f"**[{i}] {e['titre']} — {e['article']}** ({e['date']}) · score {e['score']:.2f}\n"
                      f"> « {extrait} »")
    return "\n\n".join(lignes)


def verifier_serveur(llm: Optional[LLMConfig] = None) -> bool:
    """Diagnostic : /models avec la clé, une mini génération, puis témoin avec une fausse clé."""
    config = llm if llm is not None else LLMConfig.from_env()
    try:
        modeles = list_models(config)
        modele = config.model.strip() or (modeles[0] if modeles else "")
        print(f"1. Serveur joignable ({config.base_url.rstrip('/')}) — modèle lu via /models : {modele}")
        texte, _ = chat_completion(
            config,
            [{"role": "user", "content": "Réponds en une phrase : quelle est la capitale du Sénégal ?"}],
            temperature=0.0,
            max_tokens=30,
        )
        print(f"2. Génération OK : {texte}")
    except Exception as err:
        print(f"=> ERREUR : {err}")
        return False
    try:
        from agent import _http_json

        _http_json(
            "GET",
            f"{config.base_url.rstrip('/')}/models",
            "cle-volontairement-fausse",
            timeout=30,
        )
        print("3. Témoin : une fausse clé est aussi acceptée -> le serveur ne vérifie pas les clés.")
    except RuntimeError as err:
        if "HTTP 401" in str(err) or "HTTP 403" in str(err):
            print("3. Témoin : une fausse clé est refusée (401) -> VOTRE CLÉ EST BIEN VALIDE.")
        else:
            print(f"3. Témoin non concluant : {err}")
    return True


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    commande = sys.argv[1] if len(sys.argv) > 1 else ""
    try:
        if commande == "index":
            construire_index()
        elif commande == "check":
            ok = verifier_serveur()
            sys.exit(0 if ok else 1)
        elif commande == "ask" and len(sys.argv) > 2:
            resultat = repondre(" ".join(sys.argv[2:]))
            print(f"[{resultat.statut}]\n{resultat.texte}\n")
            if resultat.erreur:
                print(f"Erreur : {resultat.erreur}\n")
            if resultat.extraits:
                print(bloc_sources(resultat.extraits))
            print(f"\n{AVERTISSEMENT}")
        else:
            print(__doc__)
    except Exception as err:
        print(f"Erreur : {err}", file=sys.stderr)
        sys.exit(1)

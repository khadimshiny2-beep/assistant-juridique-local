"""Assistant juridique local (RAG) — Groupe 1, IndabaX Sénégal.

Usage :
    python moteur_rag.py index              # lit textes/*.pdf, construit index/articles.faiss + index/articles.json
    python moteur_rag.py ask "question"     # pose une question en ligne de commande
    python moteur_rag.py check              # vérifie la connexion au serveur de génération

La clé API est lue dans le fichier .env (jamais dans le code).
"""
import json
import os
import re
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent
DOSSIER_TEXTES = RACINE / "textes"
DOSSIER_INDEX = RACINE / "index"
FICHIER_INDEX = DOSSIER_INDEX / "articles.faiss"
FICHIER_META = DOSSIER_INDEX / "articles.json"

from dotenv import load_dotenv  # noqa: E402

load_dotenv(RACINE / ".env", override=True)
# transformers 5.x charge par défaut des « hub kernels » (CUDA, inutiles sur CPU) dont la DLL
# est bloquée par le contrôle d'applications Windows de ce PC : on les désactive.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

NOM_EMB = "facebook/mcontriever-msmarco"
# Copie locale facultative (même fichiers que sur Hugging Face), utile sur un réseau lent
COPIE_LOCALE_EMB = RACINE / "modeles" / "mcontriever-msmarco"
BASE_URL = os.getenv("BASE_URL", "https://3rnworg2ulu8jq-8000.proxy.runpod.net/v1")
SEUIL = float(os.getenv("SEUIL", "0.60"))   # sous ce score : refus (calibré : couvertes 0.64-0.71, hors corpus 0.43-0.55)
K = int(os.getenv("K", "4"))                # nombre d'extraits envoyés au modèle
TAILLE_MORCEAU = 1500                       # caractères (~400 tokens, sous la limite de 512)

AVERTISSEMENT = "Cet outil informe et ne remplace pas un juriste."
REFUS = "Je ne trouve pas cette information dans les textes fournis."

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
    """Texte d'un PDF texte (PyMuPDF), sans les lignes qui ne contiennent qu'un numéro de page."""
    import fitz  # PyMuPDF

    with fitz.open(chemin) as doc:
        texte = "\n".join(page.get_text() for page in doc)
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


def construire_corpus():
    corpus = []
    pdfs = sorted(DOSSIER_TEXTES.glob("*.pdf"))
    if not pdfs:
        sys.exit(f"Aucun PDF dans {DOSSIER_TEXTES}. Déposez-y les textes officiels.")
    for chemin in pdfs:
        texte = lire_pdf(chemin)
        if len(texte.strip()) < 100:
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
        print(f"  {chemin.name} : {len(articles)} articles — titre « {titre} », date « {date} »")
    return corpus


# --------------------------------------------------------------------------
# 2. Embeddings mContriever + index FAISS
# --------------------------------------------------------------------------
_tok = _modele = None


def _charger_encodeur():
    global _tok, _modele
    if _modele is None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        source = COPIE_LOCALE_EMB if (COPIE_LOCALE_EMB / "pytorch_model.bin").exists() else NOM_EMB
        _tok = AutoTokenizer.from_pretrained(source)
        _modele = AutoModel.from_pretrained(source).eval()
    return _tok, _modele


def encoder(textes, lot=16):
    """Vecteurs mContriever : mean pooling sur les tokens réels, puis normalisation L2."""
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
        if len(textes) > lot:
            print(f"\r  encodage {min(i + lot, len(textes))}/{len(textes)}", end="", flush=True)
    if len(textes) > lot:
        print()
    return np.vstack(vecs).astype("float32")


def construire_index():
    import faiss

    print("Extraction et découpage :")
    corpus = construire_corpus()
    print(f"{len(corpus)} morceaux. Encodage avec {NOM_EMB} (CPU, quelques minutes)…")
    X = encoder([f"{c['titre']} — {c['article']}\n{c['texte']}" for c in corpus])
    index = faiss.IndexFlatIP(X.shape[1])  # produit scalaire = cosinus (vecteurs normalisés)
    index.add(X)
    DOSSIER_INDEX.mkdir(exist_ok=True)
    faiss.write_index(index, str(FICHIER_INDEX))
    FICHIER_META.write_text(json.dumps(corpus, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Index : {index.ntotal} vecteurs -> {FICHIER_INDEX.name}, métadonnées -> {FICHIER_META.name}")


_index = _meta = None


def charger_index():
    global _index, _meta
    if _index is None:
        import faiss

        if not FICHIER_INDEX.exists():
            sys.exit("Index absent : lancez d'abord  python moteur_rag.py index")
        _index = faiss.read_index(str(FICHIER_INDEX))
        _meta = json.loads(FICHIER_META.read_text(encoding="utf-8"))
        assert _index.ntotal == len(_meta), "index et métadonnées désynchronisés : reconstruire l'index"
    return _index, _meta


def rechercher(question, k=K):
    index, meta = charger_index()
    scores, ids = index.search(encoder([question]), k)
    return [dict(meta[i], score=float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]


# --------------------------------------------------------------------------
# 3. Génération via le serveur des organisateurs (compatible OpenAI)
# --------------------------------------------------------------------------
PROMPT_SYSTEME = """Tu es un assistant d'information juridique sur des textes officiels sénégalais.
Règles strictes :
1. Réponds UNIQUEMENT à partir des EXTRAITS fournis. N'utilise aucune connaissance extérieure.
2. Pour chaque affirmation, cite le titre du texte, le numéro d'article, la date, et recopie entre guillemets « » la phrase exacte de l'extrait qui la justifie.
3. Si les extraits ne permettent pas de répondre, réponds exactement : « """ + REFUS + """ »
4. N'invente jamais d'article, de loi, de date ni de citation.
5. Réponds en français, de façon claire et brève."""

_client = None
_nom_modele = None


def client_llm():
    """Client OpenAI vers le serveur des organisateurs ; le nom du modèle est lu via /models."""
    global _client, _nom_modele
    if _nom_modele is None:
        from openai import OpenAI

        cle = os.getenv("API_KEY")
        if not cle:
            raise RuntimeError("API_KEY absente du fichier .env")
        _client = OpenAI(base_url=BASE_URL, api_key=cle, timeout=90, max_retries=1)
        _nom_modele = os.getenv("MODEL") or _client.models.list().data[0].id
    return _client, _nom_modele


def bloc_sources(extraits, longueur=350):
    lignes = []
    for i, e in enumerate(extraits, 1):
        extrait = " ".join(e["texte"].split())
        if len(extrait) > longueur:
            extrait = extrait[:longueur].rsplit(" ", 1)[0] + " …"
        lignes.append(f"**[{i}] {e['titre']} — {e['article']}** ({e['date']}) · score {e['score']:.2f}\n"
                      f"> « {extrait} »")
    return "\n\n".join(lignes)


def repondre(question: str):
    """Renvoie (statut, réponse, extraits). statut ∈ {ok, refus, extraits_seuls}."""
    question = (question or "").strip()
    if not question:
        return "refus", "Posez une question.", []
    extraits = rechercher(question)
    if not extraits or extraits[0]["score"] < SEUIL:
        meilleur = extraits[0]["score"] if extraits else 0.0
        return "refus", f"{REFUS}\n\n_(meilleur score {meilleur:.2f} < seuil {SEUIL:.2f})_", []
    contexte = "\n\n".join(
        f"[EXTRAIT {i}] Titre : {e['titre']} | {e['article']} | Date : {e['date']}\n{e['texte']}"
        for i, e in enumerate(extraits, 1))
    try:
        client, modele = client_llm()
        # Le modèle « réfléchit » avant de répondre : il lui faut une marge de tokens confortable
        rep = client.chat.completions.create(
            model=modele, temperature=0, max_tokens=2500,
            messages=[{"role": "system", "content": PROMPT_SYSTEME},
                      {"role": "user", "content": f"EXTRAITS :\n{contexte}\n\nQUESTION : {question}"}])
        texte = rep.choices[0].message.content
        if not texte:
            raise RuntimeError(f"réponse vide du modèle (fin : {rep.choices[0].finish_reason})")
        return "ok", texte.strip(), extraits
    except Exception as err:  # serveur injoignable, clé refusée, pare-feu…
        message = (f"⚠️ Serveur de génération indisponible ({type(err).__name__}). "
                   "Voici les articles les plus pertinents trouvés dans les textes, sans synthèse :")
        return "extraits_seuls", message, extraits


def verifier_serveur():
    """Diagnostic en 3 étapes : /models avec la clé, une mini génération, puis témoin avec une fausse clé."""
    import openai

    try:
        client, modele = client_llm()
        print(f"1. Serveur joignable ({BASE_URL}) — modèle lu via /models : {modele}")
        r = client.chat.completions.create(
            model=modele, temperature=0, max_tokens=600,
            messages=[{"role": "user", "content": "Réponds en une phrase : quelle est la capitale du Sénégal ?"}])
        print(f"2. Génération OK : {(r.choices[0].message.content or '(vide : ' + r.choices[0].finish_reason + ')').strip()}")
    except openai.AuthenticationError:
        print("=> CLÉ REFUSÉE (401) : vérifier API_KEY dans .env")
        return False
    except openai.APIConnectionError as err:
        cause = err.__cause__ or err
        print(f"=> SERVEUR INJOIGNABLE : {cause}")
        if "CERTIFICATE_VERIFY_FAILED" in str(cause):
            print("   Le certificat est remplacé par un pare-feu (Fortinet sur le Wi-Fi META) : "
                  "changer de réseau (partage 4G) ou lancer depuis Colab.")
        return False
    except Exception as err:
        print(f"=> ERREUR : {type(err).__name__}: {err}")
        return False
    try:
        from openai import OpenAI

        OpenAI(base_url=BASE_URL, api_key="cle-volontairement-fausse", timeout=30, max_retries=0).models.list()
        print("3. Témoin : une fausse clé est aussi acceptée -> le serveur ne vérifie pas les clés.")
    except openai.AuthenticationError:
        print("3. Témoin : une fausse clé est refusée (401) -> VOTRE CLÉ EST BIEN VALIDE.")
    except Exception as err:
        print(f"3. Témoin non concluant : {type(err).__name__}")
    return True


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    commande = sys.argv[1] if len(sys.argv) > 1 else ""
    if commande == "index":
        construire_index()
    elif commande == "check":
        verifier_serveur()
    elif commande == "ask" and len(sys.argv) > 2:
        statut, reponse, extraits = repondre(" ".join(sys.argv[2:]))
        print(f"[{statut}]\n{reponse}\n")
        if extraits:
            print(bloc_sources(extraits))
        print(f"\n{AVERTISSEMENT}")
    else:
        print(__doc__)

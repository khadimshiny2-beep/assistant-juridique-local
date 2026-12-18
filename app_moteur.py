"""Interface Streamlit de l'équipe, branchée sur le moteur RAG de moteur_rag.py.

Lancer :  streamlit run app_moteur.py   (après  python moteur_rag.py index)
- Recherche : mContriever + FAISS, découpage par article (index/articles.faiss + articles.json).
- Génération : serveur des organisateurs (compatible OpenAI), clé lue dans .env, modèle lu via /models.
- Refus automatique si le meilleur extrait est sous le seuil.
"""
from __future__ import annotations

import base64
import collections
import html
from pathlib import Path

import streamlit as st

import moteur_rag as rag

APP_TITLE = "Assistant juridique local"
APP_ICON = "⚖️"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
MENTION = "Cet outil informe et ne remplace pas un juriste."


# -- assets / style (repris de l'interface de l'équipe) -----------------------
def _asset_uri(name: str) -> str:
    try:
        data = (ASSETS_DIR / name).read_bytes()
    except OSError:
        return ""
    return "data:image/svg+xml;base64," + base64.b64encode(data).decode("ascii")


def _inject_css() -> None:
    try:
        css = (ASSETS_DIR / "style.css").read_text(encoding="utf-8")
    except OSError:
        return
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _step_title(num: str, label: str) -> str:
    return f'<div class="step-title"><span class="step-num">{num}</span><span>{label}</span></div>'


# -- moteur ---------------------------------------------------------------------
@st.cache_resource(show_spinner="Chargement de l'index et du modèle mContriever…")
def _charger_moteur():
    """Charge l'index FAISS + métadonnées et l'encodeur une seule fois pour toute la session."""
    index, meta = rag.charger_index()
    rag.encoder(["préchauffage"])
    textes = collections.OrderedDict()
    for m in meta:
        cle = (m["titre"], m["date"])
        textes.setdefault(cle, set()).add(m["article"].split(" (partie")[0])
    return len(meta), [(t, d, len(a)) for (t, d), a in textes.items()]


def _modele_actuel() -> str:
    try:
        return rag.client_llm()[1]
    except Exception:
        return ""


# -- affichage ----------------------------------------------------------------
def _display_answer(item: dict) -> None:
    statut, reponse, extraits = item["statut"], item["reponse"], item["extraits"]
    if statut == "ok":
        pill = f'<span class="pill pill-ok">✦ Généré par {html.escape(item.get("modele") or "le modèle")}</span>'
    elif statut == "extraits_seuls":
        pill = '<span class="pill pill-warn">⚠ Extraits seuls (serveur de génération indisponible)</span>'
    else:
        pill = '<span class="pill">⛔ Hors des textes indexés</span>'
    st.markdown(f'<div class="answer-meta">{pill}</div>', unsafe_allow_html=True)
    st.markdown(reponse)

    if extraits:
        st.caption("Sources : " + " · ".join(
            f"📄 {e['titre']} — {e['article']} ({e['date']})" for e in extraits))
        with st.expander("Voir les extraits cités", expanded=(statut == "extraits_seuls")):
            st.markdown(rag.bloc_sources(extraits))
    st.caption(f"⚖️ {MENTION}")


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon=APP_ICON, layout="wide")
    _inject_css()
    st.session_state.setdefault("history", [])

    try:
        nb_morceaux, textes = _charger_moteur()
    except SystemExit as exc:  # index absent
        st.error(f"{exc}")
        st.stop()

    icon_uri = _asset_uri("meta_icon.svg")
    icon_html = f'<img src="{icon_uri}" alt="Meta"/>' if icon_uri else ""

    with st.sidebar:
        st.markdown(
            f'<div class="side-brand">{icon_html}<div>'
            '<div class="brand-name">Assistant juridique</div>'
            '<div class="brand-sub">mContriever · FAISS · Llama</div>'
            "</div></div>",
            unsafe_allow_html=True,
        )

        st.markdown(_step_title("1", "Textes indexés"), unsafe_allow_html=True)
        st.success(f"Index prêt : {nb_morceaux} articles / morceaux, {len(textes)} textes.")
        for titre, date, nb in textes:
            st.caption(f"📄 **{titre}** — {date} · {nb} articles")
        st.caption("Ajouter un PDF : le déposer dans `textes/` puis lancer `python moteur_rag.py index`.")

        st.markdown(_step_title("2", "Modèle de génération"), unsafe_allow_html=True)
        cle_ok = bool(rag.os.getenv("API_KEY"))
        st.caption(f"Serveur : `{rag.BASE_URL}`")
        st.caption("Clé API : " + ("lue dans `.env` ✔" if cle_ok else "absente de `.env` ✘"))
        if st.button("Tester la connexion"):
            try:
                with st.spinner("Connexion au serveur…"):
                    modele = rag.client_llm()[1]
                st.success(f"Connexion OK — modèle : {modele}")
            except Exception as exc:
                cause = str(exc.__cause__ or exc)
                if "CERTIFICATE_VERIFY_FAILED" in cause:
                    st.error("Bloqué par le pare-feu du réseau (certificat Fortinet). "
                             "Changer de réseau ou utiliser le partage 4G.")
                else:
                    st.error(f"Échec : {type(exc).__name__} — {cause[:200]}")
        st.caption(f"Seuil de refus : score < {rag.SEUIL:.2f}")

    logo_uri = _asset_uri("meta_logo.svg")
    logo_html = f'<img class="hero-meta-logo" src="{logo_uri}" alt="Meta"/>' if logo_uri else ""
    st.markdown(
        f"""
        <div class="hero">
          <div class="hero-copy">
            <div class="hero-eyebrow">Cas d'usage #1 · Droit sénégalais · RAG local</div>
            <h1>Assistant juridique <span class="grad">local</span></h1>
            <p class="hero-sub">Interrogez les textes officiels sénégalais : chaque réponse cite le titre du texte,
            l'article, la date et l'extrait exact. Si les textes ne contiennent pas la réponse, l'assistant le dit.</p>
            <div class="chips">
              <span class="chip">⚖️ Textes officiels</span>
              <span class="chip">🔎 mContriever + FAISS</span>
              <span class="chip">📑 Découpage par article</span>
              <span class="chip chip-meta">Génération : serveur IndabaX</span>
            </div>
          </div>
          <div class="hero-brand">{logo_html}<span>Recherche par<br><strong>mContriever · FAISS</strong></span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info(f"⚖️ {MENTION}")

    with st.container(border=True):
        st.markdown(_step_title("3", "Poser une question"), unsafe_allow_html=True)
        with st.form("question_form", border=False):
            question = st.text_area(
                "Votre question sur les textes officiels :",
                placeholder="Ex : Quel est l'âge minimum pour se marier ?",
                height=100,
            )
            ask = st.form_submit_button("Répondre", type="primary")

        if ask:
            if not question.strip():
                st.warning("Veuillez écrire une question.")
            else:
                with st.spinner("Recherche des articles et rédaction de la réponse…"):
                    statut, reponse, extraits = rag.repondre(question)
                st.session_state.history.append({
                    "question": question.strip(), "statut": statut, "reponse": reponse,
                    "extraits": extraits, "modele": _modele_actuel() if statut == "ok" else "",
                })

    if not st.session_state.history:
        st.markdown(
            '<div class="empty-state">💬 Posez votre première question : la réponse, '
            "les articles cités et leurs extraits apparaîtront ici.</div>",
            unsafe_allow_html=True,
        )
    for item in reversed(st.session_state.history):
        with st.chat_message("user", avatar="👤"):
            st.write(item["question"])
        with st.chat_message("assistant", avatar=APP_ICON):
            _display_answer(item)

    footer_icon = _asset_uri("meta_icon.svg")
    footer_icon_html = f'<img class="footer-icon" src="{footer_icon}" alt="Meta"/>' if footer_icon else ""
    st.markdown(
        f"""
        <div class="app-footer">
          <div class="footer-left">{footer_icon_html}<span>PyMuPDF · mContriever · FAISS ·
          <strong>serveur compatible OpenAI</strong> — {MENTION}</span></div>
          <span class="footer-arch">Question → articles (FAISS) → réponse citée</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


main()

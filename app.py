"""Interface Streamlit - Cas d'usage #1 : Assistant juridique local (Sunu Droit, Groupe 1).

Branche le pipeline du Groupe 1 (rag.py : découpage par article, embeddings,
index FAISS persistant, refus hors corpus, génération via API compatible
OpenAI) sur une interface sombre aux couleurs de Meta. Le notebook
assistant_juridique_groupe1.ipynb et la présentation SunuDroit_presentation.pptx
sont consultables et téléchargeables depuis l'interface.
"""
from __future__ import annotations

import base64
import html
import json
import os
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import streamlit as st

import rag
from agent import DEFAULT_BASE_URL, LLMConfig, list_models

APP_TITLE = "Assistant juridique local"
APP_ICON = "⚖️"
ROOT_DIR = Path(__file__).resolve().parent
TEXTES_DIR = ROOT_DIR / "textes"
ASSETS_DIR = ROOT_DIR / "assets"
NOTEBOOK_PATH = ROOT_DIR / "assistant_juridique_groupe1.ipynb"
PRESENTATION_PATH = ROOT_DIR / "SunuDroit_presentation.pptx"
SLIDE_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"


# -- assets / style ---------------------------------------------------------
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


# -- configuration ------------------------------------------------------------
def _setting(name: str, default: str = "") -> str:
    """Lit une variable d'environnement puis .streamlit/secrets.toml."""
    value = os.environ.get(name)
    if not value:
        try:
            value = st.secrets.get(name, "")
        except Exception:
            value = ""
    return str(value or default).strip()


def _init_state(defaults: dict) -> None:
    if "history" not in st.session_state:
        st.session_state.history = []
    st.session_state.setdefault("llm_base_url", defaults["base_url"])
    st.session_state.setdefault("llm_api_key", defaults["api_key"])
    st.session_state.setdefault("llm_model", defaults["model"])


def _current_llm(defaults: dict) -> LLMConfig:
    return LLMConfig(
        base_url=st.session_state.get("llm_base_url", defaults["base_url"]),
        api_key=st.session_state.get("llm_api_key", defaults["api_key"]),
        model=st.session_state.get("llm_model", defaults["model"]),
    )


# -- indexation (rag.py) ------------------------------------------------------
def _sauvegarder_pdfs(fichiers) -> tuple[int, int]:
    TEXTES_DIR.mkdir(exist_ok=True)
    ajoutes = identiques = 0
    for f in fichiers:
        nom = Path(f.name).name
        if not nom.lower().endswith(".pdf"):
            continue
        cible = TEXTES_DIR / nom
        data = f.getvalue()
        if cible.exists() and cible.read_bytes() == data:
            identiques += 1
            continue
        cible.write_bytes(data)
        ajoutes += 1
    return ajoutes, identiques


def _construire_index() -> None:
    try:
        with st.spinner("Indexation Groupe 1 (rag.py) : découpage par article, embeddings, FAISS..."):
            corpus = rag.construire_index(verbeux=False)
        nb_pdf = len({c["fichier"] for c in corpus})
        st.toast(f"{len(corpus)} articles indexés depuis {nb_pdf} PDF.")
    except Exception as exc:
        st.error(f"Indexation impossible : {exc}")


def _render_sidebar(defaults: dict):
    icon_uri = _asset_uri("meta_icon.svg")
    icon_html = f'<img src="{icon_uri}" alt="Meta"/>' if icon_uri else ""

    with st.sidebar:
        st.markdown(
            f'<div class="side-brand">{icon_html}<div>'
            '<div class="brand-name">Assistant juridique</div>'
            '<div class="brand-sub">Sunu Droit · rag.py · FAISS</div>'
            "</div></div>",
            unsafe_allow_html=True,
        )

        st.markdown(_step_title("1", "Préparer les documents"), unsafe_allow_html=True)
        st.caption("Moteur `rag.py` : découpage par article, embeddings, index FAISS persistant.")
        uploaded = st.file_uploader(
            "Importez des PDF (textes officiels sénégalais)",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if uploaded and st.button("Indexer les PDF importés", type="primary"):
            ajoutes, identiques = _sauvegarder_pdfs(uploaded)
            if ajoutes:
                _construire_index()
            elif identiques:
                st.info("Ces PDF sont déjà dans `textes/`.")

        local_pdfs = sorted(TEXTES_DIR.glob("*.pdf")) if TEXTES_DIR.is_dir() else []
        if local_pdfs:
            st.caption(f"Dossier `textes/` : {len(local_pdfs)} PDF disponible(s).")
            if st.button("Indexer le dossier textes/"):
                _construire_index()

        infos = rag.infos_index()
        if infos:
            st.success(f"Index prêt : {infos[0]} articles depuis {infos[1]} PDF.")
            if st.button("Vider l'index"):
                rag.supprimer_index()
                st.session_state.history = []
                st.rerun()
        else:
            st.warning("Aucun document indexé pour le moment.")

        st.markdown(_step_title("2", "Modèle Meta (Llama)"), unsafe_allow_html=True)
        st.text_input(
            "API_KEY",
            type="password",
            key="llm_api_key",
            placeholder="Colle la clé affichée sur RunPod",
            help="Clé de l'API RunPod. Elle reste dans ta session et n'est jamais affichée en clair.",
        )
        with st.expander("Réglages de connexion", expanded=False):
            st.text_input(
                "BASE_URL",
                key="llm_base_url",
                help="Endpoint compatible OpenAI, terminé par /v1.",
            )
            st.text_input(
                "Modèle",
                key="llm_model",
                placeholder="auto (détecté via /models)",
            )
            if st.button("Tester la connexion", key="test_llm"):
                config = _current_llm(defaults)
                if not config.api_key:
                    st.warning("Renseignez d'abord l'API_KEY.")
                else:
                    try:
                        with st.spinner("Connexion au modèle Meta..."):
                            models = list_models(config)
                        st.success(
                            "Connexion OK — " + (", ".join(models[:3]) or "aucun modèle listé")
                        )
                    except Exception as exc:
                        st.error(f"Échec : {exc}")

        ready = bool(str(st.session_state.get("llm_api_key", "")).strip())
        status_cls = "llm-status ready" if ready else "llm-status"
        status_txt = (
            "Meta Llama activé — rédaction générative"
            if ready
            else "Mode extractif — ajoutez l'API_KEY pour activer Meta"
        )
        st.markdown(
            f'<div class="{status_cls}"><span class="dot"></span>{status_txt}</div>',
            unsafe_allow_html=True,
        )
    return infos


# -- affichage de la réponse ---------------------------------------------------
def _display_answer(reponse: rag.Reponse) -> None:
    if reponse.statut == "ok":
        modele = html.escape(reponse.modele or "modèle Meta")
        pill = f'<span class="pill pill-ok">✦ Généré par {modele}</span>'
        st.markdown(f'<div class="answer-meta">{pill}</div>', unsafe_allow_html=True)
        st.write(reponse.texte)
    elif reponse.statut == "refus":
        pill = '<span class="pill pill-warn">🚫 Hors corpus — refus</span>'
        st.markdown(f'<div class="answer-meta">{pill}</div>', unsafe_allow_html=True)
        st.info(reponse.texte)
        return
    else:  # extraits_seuls
        if reponse.erreur:
            pill = '<span class="pill pill-warn">⚠ Mode extractif (secours)</span>'
            st.markdown(f'<div class="answer-meta">{pill}</div>', unsafe_allow_html=True)
            st.warning(f"Le modèle Meta n'a pas répondu : {reponse.erreur}")
        else:
            pill = '<span class="pill">📚 Mode extractif</span>'
            st.markdown(f'<div class="answer-meta">{pill}</div>', unsafe_allow_html=True)
        st.write(reponse.texte)

    if not reponse.extraits:
        return

    uniques = []
    vus = set()
    for e in reponse.extraits:
        cle = (e.get("titre"), e.get("article"), e.get("date"))
        if cle not in vus:
            vus.add(cle)
            uniques.append(e)
    st.caption(
        "Sources : "
        + " · ".join(
            f"📄 **{e.get('titre', '?')}** — {e.get('article', '?')} ({e.get('date', 'date inconnue')})"
            for e in uniques
        )
    )
    with st.expander("Voir les extraits utilisés"):
        for e in reponse.extraits:
            st.caption(
                f"📄 **{e.get('titre', '?')}** — {e.get('article', '?')} "
                f"({e.get('date', 'date inconnue')}) · `{e.get('fichier', '?')}` · "
                f"score {e.get('score', 0.0):.2f}"
            )
            st.write(e.get("texte", ""))


def _render_assistant(defaults: dict, infos) -> None:
    with st.container(border=True):
        st.markdown(_step_title("3", "Poser une question"), unsafe_allow_html=True)
        with st.form("question_form", border=False):
            question = st.text_area(
                "Votre question sur les textes officiels :",
                placeholder="Ex : Quel est l'âge minimum pour le mariage au Sénégal ?",
                height=100,
            )
            ask = st.form_submit_button(
                "Répondre", type="primary", disabled=not infos
            )

        if ask:
            if not question.strip():
                st.warning("Veuillez écrire une question.")
            elif not infos:
                st.error("Indexez d'abord des documents dans la barre latérale.")
            else:
                config = _current_llm(defaults)
                with st.spinner("Recherche dans les textes et rédaction de la réponse..."):
                    try:
                        reponse = rag.repondre(question.strip(), llm=config)
                    except Exception as exc:
                        st.error(f"Recherche impossible : {exc}")
                        reponse = None
                if reponse is not None:
                    st.session_state.history.append(
                        {"question": question.strip(), "reponse": reponse}
                    )

    if not st.session_state.history:
        st.markdown(
            '<div class="empty-state">💬 Posez votre première question : la réponse, '
            "le modèle utilisé, les articles sources et les extraits apparaîtront ici.</div>",
            unsafe_allow_html=True,
        )
    for item in st.session_state.history:
        with st.chat_message("user", avatar="👤"):
            st.write(item["question"])
        with st.chat_message("assistant", avatar=APP_ICON):
            _display_answer(item["reponse"])
    st.caption(f"ℹ️ {rag.AVERTISSEMENT}")


# -- notebook Groupe 1 ---------------------------------------------------------
def _lire_notebook():
    try:
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    sections = []
    for cell in nb.get("cells", []):
        src = "".join(cell.get("source", []))
        if cell.get("cell_type") == "markdown":
            titre = next(
                (l.lstrip("#").strip() for l in src.splitlines() if l.lstrip().startswith("#")),
                "Introduction",
            )
            sections.append({"titre": titre, "notes": src, "codes": []})
        elif cell.get("cell_type") == "code":
            if not sections:
                sections.append({"titre": "Code", "notes": "", "codes": []})
            sections[-1]["codes"].append(src)
    return sections


def _render_notebook() -> None:
    sections = _lire_notebook()
    nb_cells = sum(1 + len(s["codes"]) for s in sections)
    st.markdown(
        '<div class="doc-head"><div>'
        "<h2>📓 Notebook Groupe 1 — pipeline complet</h2>"
        "<p>Version de bout en bout exécutable sur Colab (GPU T4) : corpus, recherche "
        "mContriever + FAISS, modèle et prompt, interface Gradio, tests. "
        "Chaque module indique son responsable.</p>"
        f'<div class="doc-badges"><span class="chip">🧩 {len(sections)} sections</span>'
        f'<span class="chip">💻 {nb_cells} cellules</span>'
        '<span class="chip chip-meta">Sunu Droit · IndabaX Sénégal 2026</span></div>'
        "</div></div>",
        unsafe_allow_html=True,
    )
    if not NOTEBOOK_PATH.exists():
        st.info("Notebook `assistant_juridique_groupe1.ipynb` introuvable dans le dépôt.")
        return
    st.download_button(
        "⬇️ Télécharger le notebook",
        data=NOTEBOOK_PATH.read_bytes(),
        file_name=NOTEBOOK_PATH.name,
        mime="application/x-ipynb+json",
        key="dl_notebook",
    )
    for section in sections:
        with st.expander(section["titre"], expanded=False):
            if section["notes"].strip():
                st.markdown(section["notes"])
            for code in section["codes"]:
                st.code(code, language="python")


# -- présentation SunuDroit ----------------------------------------------------
def _lire_slides():
    try:
        with zipfile.ZipFile(PRESENTATION_PATH) as z:
            noms = [
                n for n in z.namelist()
                if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)
            ]
            noms.sort(key=lambda n: int(re.search(r"(\d+)\.xml$", n).group(1)))
            slides = []
            for nom in noms:
                root = ET.fromstring(z.read(nom))
                lignes = []
                for para in root.iter(SLIDE_NS + "p"):
                    brut = "".join(t.text or "" for t in para.iter(SLIDE_NS + "t"))
                    for ligne in brut.splitlines():
                        texte = re.sub(r"\s+", " ", ligne).strip()
                        if not texte:
                            continue
                        if "à insérer" in texte or texte.startswith("Logo "):
                            continue
                        if texte == "Sunu Droit · IndabaX Sénégal 2026":
                            continue
                        lignes.append(texte)
                if lignes:
                    slides.append(lignes)
            return slides
    except (OSError, zipfile.BadZipFile, ET.ParseError):
        return []


def _render_presentation() -> None:
    slides = _lire_slides()
    nb_slides = len(slides)
    st.markdown(
        '<div class="doc-head"><div>'
        "<h2>🎤 Présentation SunuDroit</h2>"
        "<p>Diaporama de l'atelier IndabaX Sénégal 2026 : le problème, la solution, "
        "le pipeline, les modèles Meta utilisés, le corpus, la démonstration, la "
        "sécurité et les limites, les pistes d'amélioration.</p>"
        f'<div class="doc-badges"><span class="chip">🖼️ {nb_slides} diapositives</span>'
        '<span class="chip chip-meta">Sunu Droit · IndabaX Sénégal 2026</span></div>'
        "</div></div>",
        unsafe_allow_html=True,
    )
    if not PRESENTATION_PATH.exists():
        st.info("Présentation `SunuDroit_presentation.pptx` introuvable dans le dépôt.")
        return
    st.download_button(
        "⬇️ Télécharger la présentation (.pptx)",
        data=PRESENTATION_PATH.read_bytes(),
        file_name=PRESENTATION_PATH.name,
        mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        key="dl_pptx",
    )
    if not slides:
        st.warning("Impossible de lire les diapositives de la présentation.")
        return
    for i, lignes in enumerate(slides, 1):
        titre, corps = lignes[0], lignes[1:]
        corps_html = ""
        if corps:
            items = "".join(f"<li>{html.escape(l)}</li>" for l in corps)
            corps_html = f'<ul class="slide-body">{items}</ul>'
        st.markdown(
            f'<div class="slide-card"><div class="slide-num">Diapositive {i} / {nb_slides}</div>'
            f'<div class="slide-title">{html.escape(titre)}</div>{corps_html}</div>',
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon=APP_ICON, layout="wide")
    rag.configurer_racine(ROOT_DIR)
    _inject_css()
    defaults = {
        "base_url": _setting("BASE_URL", DEFAULT_BASE_URL),
        "api_key": _setting("API_KEY") or _setting("OPENAI_API_KEY"),
        "model": _setting("MODEL") or _setting("JURIDIQUE_LLM_MODEL"),
    }
    _init_state(defaults)
    infos = _render_sidebar(defaults)

    # -- en-tête ------------------------------------------------------------
    logo_uri = _asset_uri("meta_logo.svg")
    logo_html = (
        f'<img class="hero-meta-logo" src="{logo_uri}" alt="Meta"/>' if logo_uri else ""
    )
    st.markdown(
        f"""
        <div class="hero">
          <div class="hero-copy">
            <div class="hero-eyebrow">Cas d'usage #1 · Sunu Droit · IndabaX Sénégal 2026</div>
            <h1>Assistant juridique <span class="grad">local</span></h1>
            <p class="hero-sub">Posez vos questions sur les textes officiels sénégalais : réponses
            sourcées (titre, article, date) grâce au pipeline <strong>Groupe 1</strong> branché
            via <strong>rag.py</strong> (découpage par article, mContriever + FAISS) et à un
            modèle <strong>Meta Llama</strong>.</p>
            <div class="chips">
              <span class="chip">⚖️ Textes officiels</span>
              <span class="chip">🔎 rag.py · FAISS</span>
              <span class="chip">📓 Notebook Groupe 1</span>
              <span class="chip">🎤 Présentation SunuDroit</span>
              <span class="chip chip-meta">Meta Llama · vLLM</span>
            </div>
          </div>
          <div class="hero-brand">{logo_html}<span>Propulsé par<br><strong>Meta Llama</strong></span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_assistant, tab_notebook, tab_presentation = st.tabs(
        ["💬 Assistant", "📓 Notebook Groupe 1", "🎤 Présentation SunuDroit"]
    )
    with tab_assistant:
        _render_assistant(defaults, infos)
    with tab_notebook:
        _render_notebook()
    with tab_presentation:
        _render_presentation()

    footer_icon = _asset_uri("meta_icon.svg")
    footer_icon_html = (
        f'<img class="footer-icon" src="{footer_icon}" alt="Meta"/>' if footer_icon else ""
    )
    st.markdown(
        f"""
        <div class="app-footer">
          <div class="footer-left">{footer_icon_html}<span>Sunu Droit · Groupe 1 :
          <strong>rag.py</strong> (mContriever · FAISS) · Notebook & présentation intégrés ·
          <strong>Meta Llama (vLLM)</strong></span></div>
          <span class="footer-arch">Utilisateur → Streamlit → rag.py → Meta Llama → Réponse sourcée</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

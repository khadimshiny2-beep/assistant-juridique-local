"""Interface Streamlit - Cas d'usage #1 : Assistant juridique local.

Un agent conversationnel qui repond aux questions sur des textes officiels
senegalais et indique ses sources. Indexation locale depuis une selection
fournie par l'utilisateur (PDF importes ou dossier textes/), et redaction
par un modele Meta (Llama servi par vLLM, API compatible OpenAI).
"""
from __future__ import annotations

import base64
import hashlib
import html
import os
import tempfile
from pathlib import Path
from typing import Iterable, List

import streamlit as st

from agent import DEFAULT_BASE_URL, Answer, LLMConfig, generate_answer, list_models
from ingest import DocumentChunk, extract_chunks
from rag import RagIndex

APP_TITLE = "Assistant juridique local"
APP_ICON = "⚖️"
ROOT_DIR = Path(__file__).resolve().parent
TEXTES_DIR = ROOT_DIR / "textes"
ASSETS_DIR = ROOT_DIR / "assets"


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
    if "index" not in st.session_state:
        st.session_state.index = RagIndex()
    if "chunk_count" not in st.session_state:
        st.session_state.chunk_count = 0
    if "indexed_hashes" not in st.session_state:
        st.session_state.indexed_hashes = set()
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


# -- indexation ---------------------------------------------------------------
def _index_pdf(data: bytes, name: str) -> int:
    """Indexe un PDF (contenu + nom affiche). Retourne le nombre de passages ajoutes."""
    digest = hashlib.sha1(data).hexdigest()
    if digest in st.session_state.indexed_hashes:
        return 0
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        chunks: List[DocumentChunk] = extract_chunks(tmp_path, source=name)
    finally:
        os.unlink(tmp_path)
    if not chunks:
        raise ValueError("aucun texte extractible (PDF scanné ? un OCR est nécessaire)")
    st.session_state.index.add(chunks)
    st.session_state.chunk_count += len(chunks)
    st.session_state.indexed_hashes.add(digest)
    return len(chunks)


def _index_many(pdfs: Iterable[tuple[str, bytes]]) -> tuple[int, List[str]]:
    """Indexe plusieurs PDF, en isolant les erreurs fichier par fichier."""
    added: int = 0
    errors: List[str] = []
    with st.spinner("Indexation des documents en cours..."):
        for name, data in pdfs:
            try:
                added += _index_pdf(data, name)
            except Exception as exc:
                errors.append(f"{name} : {exc}")
    return added, errors


def _report_indexing(added: int, errors: List[str]) -> None:
    for err in errors:
        st.warning(err)
    if added:
        st.toast(f"{added} passages ajoutés à l'index.")
    elif not errors:
        st.info("Ces documents sont déjà présents dans l'index.")


# -- affichage ----------------------------------------------------------------
def _display_answer(answer: Answer) -> None:
    if answer.model:
        pill = f'<span class="pill pill-ok">✦ Généré par {html.escape(answer.model)}</span>'
    elif answer.error:
        pill = '<span class="pill pill-warn">⚠ Mode extractif (secours)</span>'
    else:
        pill = '<span class="pill">📚 Mode extractif</span>'
    st.markdown(f'<div class="answer-meta">{pill}</div>', unsafe_allow_html=True)

    if answer.error:
        st.warning(
            f"Le modèle Meta n'a pas répondu ({answer.error}). "
            "La réponse affichée provient de l'extrait le plus pertinent."
        )
    st.write(answer.text)
    if not answer.sources:
        return

    unique = []
    seen = set()
    for h in answer.sources:
        c = h.chunk
        if (c.source, c.page) not in seen:
            seen.add((c.source, c.page))
            unique.append(c)
    st.caption(
        "Sources : " + " · ".join(f"📄 `{c.source}` — page {c.page}" for c in unique)
    )

    with st.expander("Voir les extraits utilisés"):
        for h in answer.sources:
            c = h.chunk
            st.caption(f"📄 `{c.source}` — page {c.page} (pertinence {h.score:.2f})")
            st.write(c.text)


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon=APP_ICON, layout="wide")
    _inject_css()
    defaults = {
        "base_url": _setting("BASE_URL", DEFAULT_BASE_URL),
        "api_key": _setting("API_KEY") or _setting("OPENAI_API_KEY"),
        "model": _setting("MODEL") or _setting("JURIDIQUE_LLM_MODEL"),
    }
    _init_state(defaults)

    icon_uri = _asset_uri("meta_icon.svg")
    icon_html = f'<img src="{icon_uri}" alt="Meta"/>' if icon_uri else ""

    with st.sidebar:
        st.markdown(
            f'<div class="side-brand">{icon_html}<div>'
            '<div class="brand-name">Assistant juridique</div>'
            '<div class="brand-sub">Meta Llama · FAISS · MCP</div>'
            "</div></div>",
            unsafe_allow_html=True,
        )

        st.markdown(_step_title("1", "Préparer les documents"), unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Importez des PDF (textes officiels sénégalais)",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if uploaded and st.button("Indexer les fichiers importés", type="primary"):
            added, errors = _index_many((f.name, f.getvalue()) for f in uploaded)
            _report_indexing(added, errors)

        local_pdfs = sorted(TEXTES_DIR.rglob("*.pdf")) if TEXTES_DIR.is_dir() else []
        if local_pdfs:
            st.caption(f"Dossier `textes/` : {len(local_pdfs)} PDF disponible(s).")
            if st.button("Indexer le dossier textes/"):
                added, errors = _index_many(
                    (str(p.relative_to(TEXTES_DIR)), p.read_bytes()) for p in local_pdfs
                )
                _report_indexing(added, errors)

        if st.session_state.chunk_count:
            st.success(
                f"Index prêt : {st.session_state.chunk_count} passages "
                f"issus de {len(st.session_state.indexed_hashes)} PDF."
            )
            if st.button("Vider l'index"):
                st.session_state.index = RagIndex()
                st.session_state.chunk_count = 0
                st.session_state.indexed_hashes = set()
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

    # -- en-tête ------------------------------------------------------------
    logo_uri = _asset_uri("meta_logo.svg")
    logo_html = f'<img class="hero-meta-logo" src="{logo_uri}" alt="Meta"/>' if logo_uri else ""
    st.markdown(
        f"""
        <div class="hero">
          <div class="hero-copy">
            <div class="hero-eyebrow">Cas d'usage #1 · Droit sénégalais · RAG local</div>
            <h1>Assistant juridique <span class="grad">local</span></h1>
            <p class="hero-sub">Interrogez les textes officiels sénégalais et obtenez des réponses claires,
            sourcées au fichier et à la page près. Recherche vectorielle FAISS, outil MCP et
            rédaction générative avec Meta Llama.</p>
            <div class="chips">
              <span class="chip">⚖️ Textes officiels</span>
              <span class="chip">🔎 FAISS + MCP</span>
              <span class="chip">🔒 Indexation locale</span>
              <span class="chip chip-meta">Meta Llama · vLLM</span>
            </div>
          </div>
          <div class="hero-brand">{logo_html}<span>Propulsé par<br><strong>Meta Llama</strong></span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # -- question -------------------------------------------------------------
    with st.container(border=True):
        st.markdown(_step_title("3", "Poser une question"), unsafe_allow_html=True)
        with st.form("question_form", border=False):
            question = st.text_area(
                "Votre question sur les textes officiels :",
                placeholder="Ex : Que dit le Code du travail sénégalais sur le congé de maternité ?",
                height=100,
            )
            ask = st.form_submit_button(
                "Répondre", type="primary", disabled=not st.session_state.chunk_count
            )

        if ask:
            if not question.strip():
                st.warning("Veuillez écrire une question.")
            elif not st.session_state.chunk_count:
                st.error("Indexez d'abord des documents dans la barre latérale.")
            else:
                config = _current_llm(defaults)
                with st.spinner("Recherche et rédaction de la réponse..."):
                    hits = st.session_state.index.search(question, k=5)
                    answer = generate_answer(question, hits, llm=config)
                st.session_state.history.append({"question": question.strip(), "answer": answer})

    if not st.session_state.history:
        st.markdown(
            '<div class="empty-state">💬 Posez votre première question : la réponse, '
            "le modèle utilisé et les sources apparaîtront ici.</div>",
            unsafe_allow_html=True,
        )
    for item in st.session_state.history:
        with st.chat_message("user", avatar="👤"):
            st.write(item["question"])
        with st.chat_message("assistant", avatar=APP_ICON):
            _display_answer(item["answer"])

    footer_icon = _asset_uri("meta_icon.svg")
    footer_icon_html = (
        f'<img class="footer-icon" src="{footer_icon}" alt="Meta"/>' if footer_icon else ""
    )
    st.markdown(
        f"""
        <div class="app-footer">
          <div class="footer-left">{footer_icon_html}<span>Briques : pypdfium2 · Embeddings ·
          FAISS · MCP · <strong>Meta Llama (vLLM)</strong></span></div>
          <span class="footer-arch">Utilisateur → Agent → MCP + FAISS → Réponse sourcée</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

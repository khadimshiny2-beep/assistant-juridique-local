"""Interface Streamlit - Cas d'usage #1 : Assistant juridique local.

Un agent conversationnel qui repond aux questions sur des textes officiels
senegalais et indique ses sources. Indexation locale depuis une selection
fournie par l'utilisateur (PDF importes ou dossier textes/).
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Iterable, List

import streamlit as st

from ingest import DocumentChunk, extract_chunks
from rag import RagIndex
from agent import Answer, generate_answer

APP_TITLE = "Assistant juridique local"
APP_ICON = "⚖️"
TEXTES_DIR = Path(__file__).resolve().parent / "textes"


def _init_state() -> None:
    if "index" not in st.session_state:
        st.session_state.index = RagIndex()
    if "chunk_count" not in st.session_state:
        st.session_state.chunk_count = 0
    if "indexed_hashes" not in st.session_state:
        st.session_state.indexed_hashes = set()
    if "history" not in st.session_state:
        st.session_state.history = []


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
        st.success(f"{added} passages ajoutés à l'index.")
    elif not errors:
        st.info("Ces documents sont déjà présents dans l'index.")


def _display_answer(answer: Answer) -> None:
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
    st.caption("Sources : " + " · ".join(f"📄 {c.source} — page {c.page}" for c in unique))

    with st.expander("Voir les extraits utilisés"):
        for h in answer.sources:
            c = h.chunk
            st.caption(f"📄 {c.source} — page {c.page} (pertinence {h.score:.2f})")
            st.write(c.text)


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon=APP_ICON, layout="wide")
    _init_state()

    st.title(f"{APP_ICON} {APP_TITLE}")
    st.caption(
        "Cas d'usage #1 — Assistant juridique local : répondez à des questions sur des "
        "textes officiels sénégalais, avec citations de sources. "
        "Indexation locale depuis une sélection fournie."
    )

    with st.sidebar:
        st.header("1. Préparer les documents")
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

    st.divider()

    st.header("2. Poser une question")
    question = st.text_area(
        "Votre question sur les textes officiels :",
        placeholder="Ex : Que dit le Code du travail sénégalais sur le congé de maternité ?",
        height=100,
    )
    ask = st.button("Répondre", type="primary", disabled=not st.session_state.chunk_count)

    if ask:
        if not question.strip():
            st.warning("Veuillez écrire une question.")
        elif not st.session_state.chunk_count:
            st.error("Indexez d'abord des documents dans la barre latérale.")
        else:
            with st.spinner("Recherche et rédaction de la réponse..."):
                hits = st.session_state.index.search(question, k=5)
                answer = generate_answer(question, hits)
            st.session_state.history.append({"question": question.strip(), "answer": answer})

    if not st.session_state.history:
        st.caption("Les échanges apparaîtront ici après votre première question.")
    for item in st.session_state.history:
        with st.chat_message("user"):
            st.write(item["question"])
        with st.chat_message("assistant", avatar=APP_ICON):
            _display_answer(item["answer"])

    st.divider()
    st.caption(
        "Architecture : Utilisateur → Agent → (MCP + FAISS) → réponse avec sources. "
        "Modules : ingest.py (extraction PDF), rag.py (embeddings + FAISS), "
        "mcp_server.py (outil de recherche MCP), agent.py (rédaction)."
    )


if __name__ == "__main__":
    main()

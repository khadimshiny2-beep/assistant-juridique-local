"""Extraction et decoupage de texte depuis des PDF (cas d'usage #1)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class DocumentChunk:
    """Un morceau de texte traque avec sa source et sa page."""
    source: str   # nom du fichier PDF
    page: int     # numero de page (1-indexe)
    text: str     # extrait de texte


def _read_pages(pdf_path: str) -> List[str]:
    """Texte page par page. Tente pypdfium2, puis pypdf, puis pdfplumber."""
    pages_text: List[str] = []
    last_error: Exception | None = None

    for loader_name in ("pypdfium2", "pypdf", "pdfplumber"):
        try:
            if loader_name == "pypdfium2":
                import pypdfium2 as pdfium

                doc = pdfium.PdfDocument(pdf_path)
                for i in range(len(doc)):
                    page = doc[i]
                    textpage = page.get_textpage()
                    pages_text.append(textpage.get_text_range() or "")
                doc.close()
            elif loader_name == "pypdf":
                from pypdf import PdfReader

                reader = PdfReader(pdf_path)
                for page in reader.pages:
                    pages_text.append(page.extract_text() or "")
            else:
                import pdfplumber

                with pdfplumber.open(pdf_path) as pdf:
                    for page in pdf.pages:
                        pages_text.append(page.extract_text() or "")
            break
        except Exception as exc:  # pragma: no cover - tente le chargeur suivant
            last_error = exc
            pages_text = []

    if not any(t.strip() for t in pages_text):
        raise RuntimeError(
            f"Impossible de lire le PDF '{pdf_path}'. "
            f"Installez une dependance (pypdfium2/pypdf/pdfplumber). Derniere erreur: {last_error}"
        )
    return pages_text


def extract_text(pdf_path: str) -> str:
    """Texte complet d'un PDF (pages jointes par un saut de ligne)."""
    return "\n".join(_read_pages(pdf_path))


def extract_chunks(
    pdf_path: str,
    chunk_size: int = 800,
    overlap: int = 100,
    source: str | None = None,
) -> List[DocumentChunk]:
    """Lit un PDF et retourne des morceaux de texte avec leur source/page.

    Tente pypdfium2 (preconise par le projet), puis pypdf, puis pdfplumber.
    `source` permet de forcer le nom affiche (ex. nom du fichier uploade).
    """
    import os

    name = source or os.path.basename(pdf_path)
    pages_text = _read_pages(pdf_path)

    chunks: List[DocumentChunk] = []
    for page_no, text in enumerate(pages_text, start=1):
        text = (text or "").strip()
        if not text:
            continue
        start = 0
        while start < len(text):
            piece = text[start : start + chunk_size]
            chunks.append(DocumentChunk(source=name, page=page_no, text=piece))
            if start + chunk_size >= len(text):
                break
            start += chunk_size - overlap
    return chunks

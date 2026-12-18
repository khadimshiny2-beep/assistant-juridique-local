"""Indexation vectorielle et recherche (FAISS) - cas d'usage #1."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from ingest import DocumentChunk


@dataclass
class Hit:
    """Resultat de recherche avec son score de similarite."""
    chunk: DocumentChunk
    score: float


class RagIndex:
    """Index vectoriel : embedde les chunks, les stocke dans FAISS et recherche."""

    def __init__(self, embedding_model_name: str = "all-MiniLM-L6-v2") -> None:
        self.embedding_model_name = embedding_model_name
        self._chunks: List[DocumentChunk] = []
        self._vectors: Optional[np.ndarray] = None
        self._index = None
        self._embed = self._build_embedder()

    # -- embeddings -----------------------------------------------------
    def _build_embedder(self):
        """Construit la fonction d'encodage.

        Utilise sentence-transformers si le modele est deja present dans le cache
        local (aucun telechargement pendant l'execution), sinon un encodage
        lexical deterministe (sac de mots hache) qui fonctionne hors ligne.
        """
        try:
            from huggingface_hub import snapshot_download  # type: ignore
            from sentence_transformers import SentenceTransformer  # type: ignore

            model_path = snapshot_download(self.embedding_model_name, local_files_only=True)
            model = SentenceTransformer(model_path)

            def embed(texts: List[str]) -> np.ndarray:
                vecs = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
                return np.asarray(vecs, dtype="float32")

            return embed
        except Exception:
            pass

        # Fallback hors ligne : sac de mots hache (recherche lexicale).
        # shortcut: pas de semantique, mettre le modele sentence-transformers en cache pour la qualite.
        import hashlib
        import re
        import unicodedata

        stopwords = {
            "les", "des", "une", "est", "que", "qui", "dans", "sur", "par", "avec",
            "aux", "ses", "son", "sa", "mais", "plus", "pas", "tout", "tous", "toute",
            "cette", "ces", "leur", "leurs", "nous", "vous", "elle", "elles", "ils",
            "sont", "ete", "etre", "avoir", "fait", "faire", "dont", "pour", "the",
            "du", "de", "la", "le", "un", "et", "en", "au", "ce", "il", "on", "se", "ne",
        }
        dim = 512

        def embed(texts: List[str]) -> np.ndarray:
            mat = np.zeros((len(texts), dim), dtype="float32")
            for i, text in enumerate(texts):
                t = unicodedata.normalize("NFKD", text.lower())
                t = "".join(ch for ch in t if not unicodedata.combining(ch))
                for word in re.findall(r"[a-z0-9]+", t):
                    if len(word) <= 2 or word in stopwords:
                        continue
                    h = int(hashlib.md5(word.encode()).hexdigest(), 16)
                    mat[i, h % dim] += 1.0
            norm = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9
            return mat / norm

        return embed

    # -- index ----------------------------------------------------------
    def add(self, chunks: List[DocumentChunk]) -> None:
        if not chunks:
            return
        self._chunks.extend(chunks)
        vectors = self._embed([c.text for c in chunks])
        vectors = np.asarray(vectors, dtype="float32")
        if self._vectors is None:
            self._vectors = vectors
        else:
            self._vectors = np.vstack([self._vectors, vectors])
        self._build_faiss()

    def _build_faiss(self) -> None:
        try:
            import faiss  # type: ignore

            if self._vectors is None:
                return
            dim = self._vectors.shape[1]
            index = faiss.IndexFlatIP(dim)  # produit interne sur vecteurs normalises = cosinus
            index.add(self._vectors)
            self._index = index
        except Exception:  # pragma: no cover - recherche par cosinus en pur numpy
            self._index = None

    # -- recherche ------------------------------------------------------
    def search(self, query: str, k: int = 5) -> List[Hit]:
        if not self._chunks:
            return []
        q = self._embed([query])
        q = np.asarray(q, dtype="float32")
        k = min(k, len(self._chunks))

        if self._index is not None:
            import faiss  # type: ignore

            scores, idxs = self._index.search(q, k)
            idxs = idxs[0]
            scores = scores[0]
        else:
            # cosinus en pur numpy
            sims = (self._vectors @ q[0]) if self._vectors is not None else np.zeros(len(self._chunks))
            idxs = np.argsort(-sims)[:k]
            scores = sims[idxs]

        hits: List[Hit] = []
        for idx, score in zip(idxs, scores):
            idx = int(idx)
            if idx < 0 or idx >= len(self._chunks):
                continue
            hits.append(Hit(chunk=self._chunks[idx], score=float(score)))
        return hits

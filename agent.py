"""Agent : raisonne et redige la reponse a partir des extraits recuperes (cas d'usage #1)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

from rag import Hit


@dataclass
class Answer:
    text: str
    sources: List[Hit]


SYSTEM_PROMPT = """Tu es un assistant juridique local specialise dans les textes officiels senegalais.
Tu reponds en francais, de maniere precise et concise, en te basant UNIQUEMENT sur les extraits
fournis ci-dessous. Tu dois citer tes sources (fichier et page) a chaque affirmation importante.
Si les extraits ne permettent pas de repondre, dis-le clairement sans inventer.
"""

_LLM = None


def build_prompt(question: str, hits: List[Hit]) -> str:
    if not hits:
        contexte = "Aucun extrait pertinent n'a ete trouve dans les textes indexés."
    else:
        parties = []
        for h in hits:
            c = h.chunk
            parties.append(
                f"[Source: {c.source} - page {c.page}]\n{c.text}"
            )
        contexte = "\n\n---\n\n".join(parties)

    return (
        f"{SYSTEM_PROMPT}\n"
        f"EXTRAITS DE TEXTES OFFICIELS SENEGALAIS :\n{contexte}\n\n"
        f"QUESTION : {question}\n\n"
        f"REPONSE (avec citations de sources) :"
    )


def _generate_with_vllm(prompt: str) -> Optional[str]:
    """Genere avec un LLM local (vLLM / Glimmer) si JURIDIQUE_LLM_MODEL est defini.

    Exemple : JURIDIQUE_LLM_MODEL=nom-du-modele-glimmer streamlit run app.py
    Sans cette variable, aucun modele n'est telecharge : reponse extractive.
    """
    global _LLM
    model_name = os.environ.get("JURIDIQUE_LLM_MODEL", "").strip()
    if not model_name:
        return None
    try:
        from vllm import LLM, SamplingParams  # type: ignore

        if _LLM is None:
            _LLM = LLM(model=model_name)
        out = _LLM.generate([prompt], SamplingParams(temperature=0.2, max_tokens=512))
        return out[0].outputs[0].text.strip() or None
    except Exception:
        return None


def generate_answer(question: str, hits: List[Hit]) -> Answer:
    """Redige la reponse.

    Utilise un LLM local via vLLM/Glimmer si JURIDIQUE_LLM_MODEL est configure et
    disponible ; sinon restitue le meilleur extrait avec sa source.
    """
    text = _generate_with_vllm(build_prompt(question, hits))
    if text:
        return Answer(text=text, sources=hits)

    # shortcut: pas de redaction generative sans LLM configure, restitue le meilleur extrait.
    if hits:
        best = hits[0]
        c = best.chunk
        text = (
            "(Aucun modèle de langage configuré : réponse extractive.)\n\n"
            f"Extrait le plus pertinent [{c.source} — page {c.page}] :\n{c.text}"
        )
    else:
        text = "Aucun extrait pertinent n'a été trouvé dans les textes indexés."
    return Answer(text=text, sources=hits)

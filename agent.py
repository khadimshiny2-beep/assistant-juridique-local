"""Agent : raisonne et redige la reponse a partir des extraits recuperes (cas d'usage #1).

Si un modele Meta (Llama servi par vLLM) est configure via une API compatible
OpenAI (BASE_URL + API_KEY), l'agent l'utilise pour rediger la reponse.
Sinon, il restitue le meilleur extrait avec sa source (mode extractif).
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import List, Optional

from rag import Hit

DEFAULT_BASE_URL = "https://3rnworg2ulu8jq-8000.proxy.runpod.net/v1"


@dataclass
class LLMConfig:
    base_url: str = DEFAULT_BASE_URL
    api_key: str = ""
    model: str = ""
    timeout: float = 120.0

    @classmethod
    def from_env(cls) -> "LLMConfig":
        return cls(
            base_url=(os.environ.get("BASE_URL") or DEFAULT_BASE_URL).strip(),
            api_key=(os.environ.get("API_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip(),
            model=(os.environ.get("MODEL") or os.environ.get("JURIDIQUE_LLM_MODEL") or "").strip(),
        )

    @property
    def configured(self) -> bool:
        return bool(self.base_url.strip() and self.api_key.strip())


@dataclass
class Answer:
    text: str
    sources: List[Hit]
    model: Optional[str] = None
    error: Optional[str] = None


SYSTEM_PROMPT = """Tu es un assistant juridique local specialise dans les textes officiels senegalais.
Tu reponds en francais, de maniere precise et concise, en te basant UNIQUEMENT sur les extraits
fournis ci-dessous. Tu dois citer tes sources (fichier et page) a chaque affirmation importante.
Si les extraits ne permettent pas de repondre, dis-le clairement sans inventer.
"""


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
        f"EXTRAITS DE TEXTES OFFICIELS SENEGALAIS :\n{contexte}\n\n"
        f"QUESTION : {question}\n\n"
        f"REPONSE (avec citations de sources) :"
    )


def _http_json(method: str, url: str, api_key: str, payload: Optional[dict] = None,
               timeout: float = 120.0):
    """Appel HTTP JSON vers une API compatible OpenAI, avec erreurs lisibles."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300].strip()
        hint = ""
        if exc.code == 404:
            hint = " — vérifiez que le pod RunPod est démarré et que BASE_URL se termine par /v1"
        raise RuntimeError(f"HTTP {exc.code} sur {url}{hint}" + (f" : {detail}" if detail else "")) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Connexion impossible à {url} : {exc.reason}") from exc
    except TimeoutError as exc:
        raise RuntimeError(f"Délai dépassé ({timeout:.0f} s) pour {url}") from exc
    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Réponse non JSON de {url} : {body[:200]}") from exc


def list_models(config: LLMConfig) -> List[str]:
    """Liste les modeles servis par l'API (GET /models)."""
    base = config.base_url.rstrip("/")
    data = _http_json("GET", f"{base}/models", config.api_key, timeout=min(config.timeout, 30.0))
    return [str(item.get("id")) for item in data.get("data", []) if item.get("id")]


def _chat_completion(config: LLMConfig, messages: List[dict]) -> tuple[str, str]:
    """Envoie la conversation au modele (POST /chat/completions). Retourne (texte, modele)."""
    base = config.base_url.rstrip("/")
    model = config.model.strip() or next(iter(list_models(config)), "")
    if not model:
        raise RuntimeError("Aucun modèle disponible sur l'API (GET /models est vide).")
    data = _http_json(
        "POST",
        f"{base}/chat/completions",
        config.api_key,
        payload={
            "model": model,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 2500,  # le modèle « réfléchit » avant de répondre : 700 peut donner une réponse vide
        },
        timeout=config.timeout,
    )
    try:
        text = data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise RuntimeError(f"Réponse inattendue du modèle : {str(data)[:200]}") from exc
    return text, model


def generate_answer(question: str, hits: List[Hit], llm: Optional[LLMConfig] = None) -> Answer:
    """Redige la reponse.

    Utilise le modele Meta configure (API compatible OpenAI / vLLM) s'il y a une
    API_KEY ; sinon, ou en cas d'echec, restitue le meilleur extrait avec sa source.
    """
    config = llm if llm is not None else LLMConfig.from_env()
    error: Optional[str] = None

    if config.configured:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question, hits)},
        ]
        try:
            text, model = _chat_completion(config, messages)
            if text:
                return Answer(text=text, sources=hits, model=model)
            error = "réponse vide du modèle"
        except Exception as exc:
            error = str(exc)

    # shortcut: pas de redaction generative si le LLM echoue ou n'est pas configure.
    if hits:
        best = hits[0]
        c = best.chunk
        prefix = (
            "(Le modèle Meta n'a pas répondu : réponse extractive de secours.)"
            if error
            else "(Aucun modèle de langage configuré : réponse extractive.)"
        )
        text = (
            f"{prefix}\n\n"
            f"Extrait le plus pertinent [{c.source} — page {c.page}] :\n{c.text}"
        )
    else:
        text = "Aucun extrait pertinent n'a été trouvé dans les textes indexés."
    return Answer(text=text, sources=hits, error=error)

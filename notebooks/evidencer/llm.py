"""The two model calls the agent makes: strict-JSON chat, and embeddings.

By default they go straight to OpenAI through its SDK. When a backend is active (see
`backends.use_backend`), both are routed through that backend's LangChain chat model
and embeddings instead, and every call is logged on the backend so a run can show which
graph node triggered it, how long it took and how many tokens it used.

The client is created on first use, so importing any module of this package costs
nothing and needs no API key.
"""
from __future__ import annotations

import json
import re
import time
from functools import lru_cache
from typing import Any, Dict, List, Sequence

from openai import OpenAI

from .config import load_settings

_FENCE_RE = re.compile(r"^```(?:json|JSON)?")
_JSON_SUFFIX = " Always respond with STRICT JSON only."

#: The backend that chat_json/embed route through; None means the plain OpenAI SDK.
_ACTIVE_BACKEND: Any = None


def active_backend() -> Any:
    """The backend currently in use, or None for the default OpenAI SDK path."""
    return _ACTIVE_BACKEND


def set_active_backend(backend: Any) -> Any:
    """Route model calls through `backend` (None restores the default). Returns the old one."""
    global _ACTIVE_BACKEND
    previous, _ACTIVE_BACKEND = _ACTIVE_BACKEND, backend
    return previous


@lru_cache(maxsize=1)
def _client() -> OpenAI:
    load_settings()        # pulls OPENAI_API_KEY out of the project's .env
    return OpenAI()


def _strip_code_fences(text: str) -> str:
    t = text.strip()
    if not t.startswith("```"):
        return t
    t = _FENCE_RE.sub("", t).strip()
    return t[:-3].strip() if t.endswith("```") else t


def _parse(content: str) -> Dict[str, Any]:
    last_error: Exception | None = None
    for candidate in (content, _strip_code_fences(content)):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc
    raise last_error or ValueError("no JSON returned")


def _message_text(content: Any) -> str:
    """LangChain message content as plain text (it may be a list of content blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b.get("text", "") if isinstance(b, dict) else str(b) for b in content
        )
    return str(content or "")


def _chat_via_backend(backend: Any, system: str, user: str, temperature: float) -> Dict[str, Any]:
    from langchain_core.messages import HumanMessage, SystemMessage

    start = time.perf_counter()
    try:
        msg = backend.chat(temperature).invoke(
            [SystemMessage(system + _JSON_SUFFIX), HumanMessage(user)]
        )
    except Exception as exc:
        backend.record(kind="chat", ok=False, ms=_ms(start), error=f"{type(exc).__name__}: {exc}")
        raise

    usage = getattr(msg, "usage_metadata", None) or {}
    event = dict(
        kind="chat", ms=_ms(start),
        tokens_in=int(usage.get("input_tokens") or 0),
        tokens_out=int(usage.get("output_tokens") or 0),
    )
    try:
        parsed = _parse(_message_text(msg.content))
    except Exception as exc:
        backend.record(ok=False, error=f"invalid JSON: {exc}", **event)
        raise
    backend.record(ok=True, **event)
    return parsed


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def chat_json(
    system: str,
    user: str,
    temperature: float = 0.2,
    max_retries: int = 1,
) -> Dict[str, Any]:
    """Chat completion that must return JSON, with a light fence-stripping retry."""
    backend = active_backend()
    last_error: Exception | None = None

    for _ in range(max_retries + 1):
        if backend is not None:
            try:
                return _chat_via_backend(backend, system, user, temperature)
            except Exception as exc:          # logged on the backend; retry once
                last_error = exc
                continue

        settings = load_settings()
        resp = _client().chat.completions.create(
            model=settings.model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system + _JSON_SUFFIX},
                {"role": "user", "content": user},
            ],
        )
        try:
            return _parse(resp.choices[0].message.content or "{}")
        except Exception as exc:
            last_error = exc

    raise last_error if last_error else ValueError("no JSON returned")


def embed(texts: Sequence[str], batch_size: int = 128) -> List[List[float]]:
    """Embed `texts` in batches, preserving order."""
    backend = active_backend()
    out: List[List[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = list(texts[i:i + batch_size])
        if backend is not None:
            start = time.perf_counter()
            out.extend(backend.embeddings.embed_documents(batch))
            backend.record(kind="embed", ok=True, ms=_ms(start), n_texts=len(batch))
            continue
        resp = _client().embeddings.create(model=load_settings().embed_model, input=batch)
        out.extend(d.embedding for d in resp.data)
    return out

"""Swappable model backends: which chat model and embeddings the agent talks to.

A backend bundles a LangChain chat model, LangChain embeddings and the Chroma
collection they belong to. Inside `use_backend(...)`, every `llm.chat_json` and
`llm.embed` call goes through it and is logged on `backend.calls`, tagged with the
graph node that made it.

For a fair model comparison, both backends below share the same embeddings
(OpenAI `text-embedding-3-small`), the same `pubmed_seed` store and the same tau, so
retrieval and the confidence gate behave identically and only the chat model differs.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterator, List

from . import llm
from .config import Settings, load_settings


@dataclass
class Backend:
    name: str                                   # short label, used in file names
    chat_model: str
    embed_model: str
    collection: str
    tau: float
    chat_factory: Callable[[float], Any]        # temperature -> LangChain chat model
    embeddings: Any                             # LangChain Embeddings
    notes: str = ""
    calls: List[Dict[str, Any]] = field(default_factory=list)
    current_node: str = "-"
    _chats: Dict[float, Any] = field(default_factory=dict, repr=False)

    def chat(self, temperature: float) -> Any:
        """The chat model at `temperature` (one instance per temperature)."""
        key = round(float(temperature), 3)
        if key not in self._chats:
            self._chats[key] = self.chat_factory(key)
        return self._chats[key]

    def record(self, **event: Any) -> None:
        self.calls.append({"node": self.current_node, **event})

    @property
    def settings(self) -> Settings:
        """The project settings with this backend's models, collection and tau."""
        return replace(
            load_settings(), model=self.chat_model, embed_model=self.embed_model,
            collection=self.collection, tau=self.tau,
        )

    def describe(self) -> str:
        return (f"{self.name}: chat={self.chat_model} | embeddings={self.embed_model} | "
                f"collection={self.collection} | tau={self.tau}"
                + (f" | {self.notes}" if self.notes else ""))


@contextmanager
def use_backend(backend: Backend) -> Iterator[Backend]:
    """Route every model call through `backend` for the duration of the block."""
    previous = llm.set_active_backend(backend)
    try:
        yield backend
    finally:
        llm.set_active_backend(previous)


def _openai_embeddings(settings: Settings) -> Any:
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(model=settings.embed_model)


def openai_backend(model: str | None = None) -> Backend:
    """ChatOpenAI (default: the model in config.yaml) + OpenAI embeddings."""
    from langchain_openai import ChatOpenAI

    settings = load_settings()                 # also loads OPENAI_API_KEY from .env
    model = model or settings.model

    def factory(temperature: float) -> Any:
        # JSON mode, the OpenAI counterpart of Ollama's format="json".
        return ChatOpenAI(model=model, temperature=temperature).bind(
            response_format={"type": "json_object"}
        )

    return Backend(
        name="openai", chat_model=model, embed_model=settings.embed_model,
        collection=settings.collection, tau=settings.tau,
        chat_factory=factory, embeddings=_openai_embeddings(settings),
        notes="json_object mode",
    )


def ollama_backend(
    model: str = "nemotron-3.5-lightning:30b-a3b-nvfp4",
    reasoning: bool = False,
    num_ctx: int = 16384,
    base_url: str | None = None,
) -> Backend:
    """A local Ollama chat model + the same OpenAI embeddings and store as `openai_backend`.

    `reasoning=True` lets a thinking-capable model reason before answering; Ollama
    returns the reasoning separately, so the JSON answer stays clean, but its tokens are
    counted in the output and add latency.
    """
    from langchain_ollama import ChatOllama

    settings = load_settings()

    def factory(temperature: float) -> Any:
        kwargs: Dict[str, Any] = dict(
            model=model, temperature=temperature, format="json",
            reasoning=reasoning, num_ctx=num_ctx, keep_alive="30m",
        )
        if base_url:
            kwargs["base_url"] = base_url
        return ChatOllama(**kwargs)

    return Backend(
        name="ollama-reasoning" if reasoning else "ollama", chat_model=model,
        embed_model=settings.embed_model, collection=settings.collection, tau=settings.tau,
        chat_factory=factory, embeddings=_openai_embeddings(settings),
        notes=f"format=json, reasoning={'on' if reasoning else 'off'}, num_ctx={num_ctx}",
    )

"""Settings for Evidencer.

Everything is read once from `config.yaml` and anchored to the folder that holds this
package, so the agent works the same whatever the current working directory is.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Mapping

import yaml
from dotenv import load_dotenv

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent          # the notebook/ folder: a self-contained project
CONFIG_PATH = PROJECT_DIR / "config.yaml"
ENV_PATH = PROJECT_DIR / ".env"


def _path(value: str | os.PathLike[str]) -> Path:
    """Resolve a configured path against the project folder, not the cwd."""
    p = Path(value).expanduser()
    return p if p.is_absolute() else (PROJECT_DIR / p)


@dataclass(frozen=True)
class RetrievalCfg:
    """How `evaluate_retrieval` turns similarities into a confidence in [0, 1]."""

    top_n_for_mean: int
    recency_window_years: int
    weights: Dict[str, float]      # max / mean / margin / recency

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "RetrievalCfg":
        return cls(
            top_n_for_mean=int(d["top_n_for_mean"]),
            recency_window_years=int(d["recency_window_years"]),
            weights={k: float(v) for k, v in dict(d["weights"]).items()},
        )


@dataclass(frozen=True)
class ScoringCfg:
    """Tunable weights for the deterministic candidate scorer."""

    evidence_weights: Dict[str, float]     # evidence tier       -> strength
    model_weights: Dict[str, float]        # human/animal/in_vitro -> preference
    outcome_weights: Dict[str, float]      # benefit/mixed/...   -> utility
    weights: Dict[str, float]              # blend coefficients
    bonus: Dict[str, float]

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ScoringCfg":
        floats = lambda key: {k: float(v) for k, v in dict(d[key]).items()}  # noqa: E731
        return cls(
            evidence_weights=floats("evidence_weights"),
            model_weights=floats("model_weights"),
            outcome_weights=floats("outcome_weights"),
            weights=floats("weights"),
            bonus=floats("bonus"),
        )

    @property
    def human_benefit_bonus(self) -> float:
        """Extra credit for human benefit at phase-2 or better."""
        return float(self.bonus.get("human_benefit_phase2plus", 0.2))


@dataclass
class Settings:
    """Top-level agent settings.

    Mutable on purpose: a single run may override `tau` (see `cli.py`).
    """

    email: str                  # NCBI Entrez identifier, required by PubMed queries
    collection: str             # Chroma collection name
    model: str                  # OpenAI chat model
    embed_model: str            # OpenAI embedding model
    k: int                      # top-k chunks retrieved per query
    tau: float                  # confidence below which the live fallback fires
    max_attempts: int           # live-retrieval retries
    live_fetch_n: int           # PubMed records pulled per live fetch
    retrieval: RetrievalCfg
    scoring: ScoringCfg
    chroma_path: Path           # absolute, under the project folder
    top_candidates: int = 5     # how many ranked candidates reach the brief
    outputs_dir: Path = field(default_factory=lambda: PROJECT_DIR / "outputs")
    runs_dir: Path = field(default_factory=lambda: PROJECT_DIR / "runs")

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Settings":
        return cls(
            email=str(d["email"]),
            collection=str(d["collection"]),
            model=str(d["model"]),
            embed_model=str(d["embed_model"]),
            k=int(d["k"]),
            tau=float(d["tau"]),
            max_attempts=int(d["max_attempts"]),
            live_fetch_n=int(d["live_fetch_n"]),
            retrieval=RetrievalCfg.from_dict(d["retrieval"]),
            scoring=ScoringCfg.from_dict(d["scoring"]),
            chroma_path=_path(d["chroma_path"]),
            top_candidates=int(d.get("top_candidates", 5)),
        )


@lru_cache(maxsize=None)
def load_settings(path: str | os.PathLike[str] | None = None) -> Settings:
    """Load (and cache) the settings, and make the API key and Entrez email available."""
    cfg_path = Path(path) if path else CONFIG_PATH
    with open(cfg_path) as fh:
        raw = yaml.safe_load(fh)

    settings = Settings.from_dict(raw["evidencer"])
    load_dotenv(ENV_PATH)                       # OPENAI_API_KEY, never logged
    os.environ["ENTREZ_EMAIL"] = settings.email
    return settings

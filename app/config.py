"""Application configuration loaded from environment variables with sensible defaults."""

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = Path(__file__).resolve().parent / "static"


@dataclass(frozen=True)
class Settings:
    """Central configuration for the chatbot service."""

    app_name: str = os.getenv("APP_NAME", "NovaCart AI Support Chatbot")
    app_version: str = "1.0.0"
    faq_data_path: Path = Path(os.getenv("FAQ_DATA_PATH", str(DATA_DIR / "faqs.json")))
    database_path: Path = Path(os.getenv("DATABASE_PATH", str(DATA_DIR / "chatbot.db")))
    transformer_model_name: str = os.getenv(
        "TRANSFORMER_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
    )
    use_transformers: bool = os.getenv("USE_TRANSFORMERS", "true").lower() in {
        "1",
        "true",
        "yes",
    }
    min_confidence_threshold: float = float(
        os.getenv("MIN_CONFIDENCE_THRESHOLD", "0.35")
    )
    context_boost: float = float(os.getenv("CONTEXT_BOOST", "0.18"))
    semantic_weight: float = 0.65
    tfidf_weight: float = 0.35


settings = Settings()

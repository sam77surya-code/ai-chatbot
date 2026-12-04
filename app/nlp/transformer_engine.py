"""Hugging Face Transformers semantic embedding engine for FAQ similarity matching."""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)


class TransformerSemanticEngine:
    """Computes dense sentence embeddings via Hugging Face Transformers + PyTorch."""

    def __init__(self, model_name: str, enabled: bool = True) -> None:
        self.model_name = model_name
        self.enabled = enabled
        self.available = False
        self.load_error: str | None = None
        self._tokenizer = None
        self._model = None
        self._torch = None
        self._pattern_embeddings: np.ndarray | None = None
        self._pattern_faq_indices: list[int] = []
        self._num_faqs: int = 0

    def load(self, faq_items: Sequence[dict]) -> bool:
        """Load tokenizer/model and pre-encode all FAQ patterns."""
        self._num_faqs = len(faq_items)
        if not self.enabled:
            self.load_error = "Disabled via configuration"
            return False

        try:
            import socket
            import torch
            import torch.nn.functional as F
            from transformers import AutoModel, AutoTokenizer

            self._torch = torch
            self._F = F

            # Try local cache first for instant offline/cached startup
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name, local_files_only=True
                )
                self._model = AutoModel.from_pretrained(
                    self.model_name, local_files_only=True
                )
            except Exception:
                # Only attempt Hub download if huggingface.co is reachable
                with socket.create_connection(("huggingface.co", 443), timeout=2.0):
                    pass
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self._model = AutoModel.from_pretrained(self.model_name)

            self._model.eval()
        except Exception as exc:
            self.load_error = str(exc)
            self.available = False
            logger.warning(
                "Transformer model '%s' unavailable (%s). Using NLTK TF-IDF fallback.",
                self.model_name,
                exc,
            )
            return False

        all_patterns: list[str] = []
        faq_indices: list[int] = []
        for idx, item in enumerate(faq_items):
            for pattern in item.get("patterns", []):
                all_patterns.append(pattern)
                faq_indices.append(idx)

        if not all_patterns:
            self.available = False
            return False

        self._pattern_faq_indices = faq_indices
        self._pattern_embeddings = self._encode(all_patterns)
        self.available = True
        logger.info(
            "Loaded Transformer model '%s' with %d FAQ pattern embeddings.",
            self.model_name,
            len(all_patterns),
        )
        return True

    def _encode(self, texts: list[str]) -> np.ndarray:
        """Encode sentences into L2-normalized mean-pooled embeddings."""
        torch = self._torch
        F = self._F
        encoded = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        with torch.no_grad():
            output = self._model(**encoded)
            token_embeddings = output.last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
            summed = torch.sum(token_embeddings * mask, dim=1)
            counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            mean_pooled = summed / counts
            normalized = F.normalize(mean_pooled, p=2, dim=1)
            return normalized.cpu().numpy()

    def score_faqs(self, query: str) -> np.ndarray:
        """Return per-FAQ max cosine similarity scores in [0, 1]."""
        scores = np.zeros(self._num_faqs, dtype=np.float32)
        if not self.available or self._pattern_embeddings is None:
            return scores

        query_vec = self._encode([query])[0]
        similarities = np.dot(self._pattern_embeddings, query_vec)
        for pat_idx, faq_idx in enumerate(self._pattern_faq_indices):
            sim = float(max(0.0, similarities[pat_idx]))
            if sim > scores[faq_idx]:
                scores[faq_idx] = sim
        return scores

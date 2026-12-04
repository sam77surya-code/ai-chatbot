"""Hybrid NLP & contextual conversation engine combining NLTK TF-IDF and Transformers."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.nlp.preprocessor import TextPreprocessor
from app.nlp.transformer_engine import TransformerSemanticEngine

logger = logging.getLogger(__name__)

_CONTEXT_REFERENTIAL_WORDS = {
    "it",
    "that",
    "this",
    "they",
    "them",
    "those",
    "international",
    "abroad",
    "cost",
    "fee",
    "price",
    "long",
    "time",
    "refund",
    "cancel",
    "modify",
    "more",
    "details",
    "express",
    "warranty",
}


@dataclass
class EngineReply:
    """Result returned by the NLP chatbot engine for one turn."""

    reply: str
    intent: str
    category: str
    confidence: float
    nlp_engine: str
    context_applied: bool
    extracted_entities: dict[str, Any]
    preprocessed_tokens: str
    quick_replies: list[str]
    needs_escalation: bool
    updated_active_intent: Optional[str]
    updated_active_category: Optional[str]
    updated_context: dict[str, Any]


class HybridChatbotEngine:
    """Contextual customer support chatbot backed by NLTK and Hugging Face Transformers."""

    def __init__(
        self,
        faq_path: Path | str,
        *,
        transformer_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        use_transformers: bool = True,
        min_confidence_threshold: float = 0.35,
        context_boost: float = 0.18,
        semantic_weight: float = 0.65,
        tfidf_weight: float = 0.35,
        auto_download_nltk: bool = True,
    ) -> None:
        self.faq_path = Path(faq_path)
        self.min_confidence_threshold = min_confidence_threshold
        self.context_boost = context_boost
        self.semantic_weight = semantic_weight
        self.tfidf_weight = tfidf_weight

        self.faqs: list[dict[str, Any]] = self._load_faqs(self.faq_path)
        self.faq_by_intent: dict[str, dict[str, Any]] = {
            item["intent"]: item for item in self.faqs
        }

        self.preprocessor = TextPreprocessor(auto_download=auto_download_nltk)
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self._tfidf_matrix = None
        self._tfidf_faq_indices: list[int] = []
        self._faq_keyword_sets: list[set[str]] = []
        self._build_tfidf_index()

        self.transformer_engine = TransformerSemanticEngine(
            model_name=transformer_model_name,
            enabled=use_transformers,
        )
        self.transformer_engine.load(self.faqs)

    @staticmethod
    def _load_faqs(path: Path) -> list[dict[str, Any]]:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, list) or not data:
            raise ValueError(f"FAQ dataset at {path} must be a non-empty JSON list.")
        return data

    def _build_tfidf_index(self) -> None:
        corpus: list[str] = []
        faq_indices: list[int] = []
        keyword_sets: list[set[str]] = []

        for idx, item in enumerate(self.faqs):
            kw_tokens = set(
                self.preprocessor.preprocess(" ".join(item.get("keywords", [])))
            )
            keyword_sets.append(kw_tokens)

            for pattern in item.get("patterns", []):
                processed = self.preprocessor.preprocess_text(pattern) or pattern.lower()
                corpus.append(processed)
                faq_indices.append(idx)

            # Include a combined keyword document so domain terms remain searchable
            if kw_tokens:
                corpus.append(" ".join(sorted(kw_tokens)))
                faq_indices.append(idx)

        self._faq_keyword_sets = keyword_sets
        self._tfidf_faq_indices = faq_indices
        self._tfidf_matrix = self._vectorizer.fit_transform(corpus)

    @property
    def active_engine_name(self) -> str:
        return "hybrid_transformer_nltk" if self.transformer_engine.available else "nltk_tfidf"

    def _score_tfidf(self, preprocessed_query: str, query_tokens: set[str]) -> np.ndarray:
        scores = np.zeros(len(self.faqs), dtype=np.float32)
        if not preprocessed_query.strip():
            return scores

        q_vec = self._vectorizer.transform([preprocessed_query])
        sims = cosine_similarity(q_vec, self._tfidf_matrix)[0]
        for doc_idx, faq_idx in enumerate(self._tfidf_faq_indices):
            sim = float(max(0.0, sims[doc_idx]))
            if sim > scores[faq_idx]:
                scores[faq_idx] = sim

        # Subtle keyword overlap signal helps short queries match domain terminology
        if query_tokens:
            for idx, kw_set in enumerate(self._faq_keyword_sets):
                if kw_set:
                    overlap = len(query_tokens & kw_set) / len(kw_set)
                    scores[idx] = min(1.0, float(scores[idx]) + 0.15 * overlap)
        return scores

    def _simulate_order_lookup(self, order_id: str, active_intent: Optional[str]) -> str:
        """Produce a contextual order-aware response when an order ID is supplied."""
        digits = "".join(ch for ch in order_id if ch.isdigit())
        bucket = int(digits[-1]) if digits else 0

        if active_intent == "order_cancel":
            if bucket % 2 == 0:
                return (
                    f"Order **{order_id}** is currently in **Processing** status, so it is still eligible "
                    "for instant cancellation via **My Orders → Cancel Order**. Once cancelled, your refund "
                    "will settle in 3–5 business days."
                )
            return (
                f"Order **{order_id}** has already entered **In Transit** with the courier, so instant "
                "cancellation is closed. You can refuse delivery or use our free 30-day return label once it arrives."
            )

        if active_intent == "shipping_delay":
            return (
                f"I checked the status template for **{order_id}**: it shows **In Transit — Carrier Hub Delay**. "
                "If it has been more than 48 hours since the last scan, click **Create Support Ticket** below "
                "and include this order ID so our team can start a priority carrier trace."
            )

        statuses = [
            "In Transit — Expected delivery in 1–2 business days",
            "Packed & Ready for Courier Pickup",
            "Out for Delivery today by 8:00 PM",
            "Delivered — Left at front porch / mailroom",
        ]
        status_text = statuses[bucket % len(statuses)]
        return (
            f"Here is the latest tracking summary for **{order_id}**:\n"
            f"• **Status**: {status_text}\n"
            f"• **Carrier**: NovaExpress Tracking\n\n"
            "Would you like to modify delivery instructions, check our return policy, or report a delay?"
        )

    def generate_response(
        self,
        user_message: str,
        *,
        active_intent: Optional[str] = None,
        active_category: Optional[str] = None,
        session_context: Optional[dict[str, Any]] = None,
    ) -> EngineReply:
        """Process a customer message with NLP scoring and multi-turn conversation memory."""
        context = dict(session_context or {})
        entities = self.preprocessor.extract_entities_and_signals(user_message)
        merged_entities = dict(context.get("entities", {}))
        for key in ("order_id", "email"):
            if key in entities:
                merged_entities[key] = entities[key]

        tokens = self.preprocessor.preprocess(user_message)
        preprocessed_text = " ".join(tokens)
        token_set = set(tokens)
        raw_lower_words = set(self.preprocessor.expand_contractions(user_message).split())

        context_applied = False
        low_conf_streak = int(context.get("low_confidence_streak", 0))
        active_faq = self.faq_by_intent.get(active_intent) if active_intent else None

        # 1. Handle pure affirmative/negative follow-ups when an active context exists
        reply_type = entities.get("reply_type")
        if reply_type == "negative" and active_faq:
            context["low_confidence_streak"] = 0
            context["entities"] = merged_entities
            return EngineReply(
                reply="Got it! Let me know anytime if you have another question about your orders or account.",
                intent="context_acknowledgment",
                category="General",
                confidence=0.95,
                nlp_engine=self.active_engine_name,
                context_applied=True,
                extracted_entities=entities,
                preprocessed_tokens=preprocessed_text,
                quick_replies=["Track my order", "Shipping & delivery times", "Return policy"],
                needs_escalation=False,
                updated_active_intent=None,
                updated_active_category=None,
                updated_context=context,
            )

        if reply_type == "affirmative" and active_faq:
            follow_ups = active_faq.get("follow_ups", {})
            target_intent = follow_ups.get("yes") or follow_ups.get("ticket")
            if target_intent and target_intent in self.faq_by_intent:
                target_faq = self.faq_by_intent[target_intent]
                context["low_confidence_streak"] = 0
                context["entities"] = merged_entities
                needs_esc = target_intent == "human_escalation"
                return EngineReply(
                    reply=target_faq["response"],
                    intent=target_faq["intent"],
                    category=target_faq["category"],
                    confidence=0.92,
                    nlp_engine=self.active_engine_name,
                    context_applied=True,
                    extracted_entities=entities,
                    preprocessed_tokens=preprocessed_text,
                    quick_replies=target_faq.get("quick_replies", []),
                    needs_escalation=needs_esc,
                    updated_active_intent=target_faq["intent"],
                    updated_active_category=target_faq["category"],
                    updated_context=context,
                )

        # 2. Handle direct order ID submission (e.g. user replied "#ORD-1042" or "track #ORD-1042")
        if "order_id" in entities and len(tokens) <= 4:
            order_id = entities["order_id"]
            resolved_intent = active_intent if active_intent in {
                "order_tracking", "order_cancel", "shipping_delay"
            } else "order_tracking"
            context["low_confidence_streak"] = 0
            context["entities"] = merged_entities
            return EngineReply(
                reply=self._simulate_order_lookup(order_id, resolved_intent),
                intent=resolved_intent,
                category="Orders & Tracking",
                confidence=0.96,
                nlp_engine=self.active_engine_name,
                context_applied=bool(active_intent),
                extracted_entities=entities,
                preprocessed_tokens=preprocessed_text,
                quick_replies=["My package is delayed", "Cancel my order", "Return policy"],
                needs_escalation=resolved_intent == "shipping_delay",
                updated_active_intent=resolved_intent,
                updated_active_category="Orders & Tracking",
                updated_context=context,
            )

        # 3. Enrich elliptical short follow-ups with active topic context
        enriched_query = user_message
        enriched_tokens_text = preprocessed_text
        if active_faq and len(tokens) <= 5 and (raw_lower_words & _CONTEXT_REFERENTIAL_WORDS):
            topic_hint = " ".join(active_faq.get("keywords", [])[:3])
            enriched_query = f"{user_message} ({active_faq['category']} {topic_hint})"
            enriched_tokens_text = f"{preprocessed_text} {self.preprocessor.preprocess_text(topic_hint)}".strip()
            context_applied = True

        # 4. Score all FAQs with NLTK TF-IDF + Transformer semantic embeddings
        tfidf_scores = self._score_tfidf(enriched_tokens_text, token_set)
        if self.transformer_engine.available:
            semantic_scores = self.transformer_engine.score_faqs(enriched_query)
            combined_scores = (
                self.semantic_weight * semantic_scores + self.tfidf_weight * tfidf_scores
            )
        else:
            combined_scores = tfidf_scores

        # 5. Apply contextual follow-up boosts if active FAQ defines related follow-ups
        if active_faq:
            follow_up_map = active_faq.get("follow_ups", {})
            matched_follow_up_intents: set[str] = set()
            for trigger_word, target_intent in follow_up_map.items():
                if trigger_word in raw_lower_words or trigger_word in token_set:
                    matched_follow_up_intents.add(target_intent)
            if matched_follow_up_intents:
                for idx, item in enumerate(self.faqs):
                    if item["intent"] in matched_follow_up_intents:
                        combined_scores[idx] = min(
                            1.0, float(combined_scores[idx]) + self.context_boost
                        )
                        context_applied = True
            elif context_applied:
                # Preserve current topic on short elliptical follow-ups like "How long does that take?"
                for idx, item in enumerate(self.faqs):
                    if item["intent"] == active_faq["intent"]:
                        combined_scores[idx] = min(1.0, float(combined_scores[idx]) + 0.14)

        best_idx = int(np.argmax(combined_scores))
        best_score = float(combined_scores[best_idx])
        best_faq = self.faqs[best_idx]

        # 6. Handle frustrated sentiment or repeated low-confidence fallbacks
        is_frustrated = entities.get("sentiment") == "frustrated"
        if best_score < self.min_confidence_threshold:
            low_conf_streak += 1
            context["low_confidence_streak"] = low_conf_streak
            context["entities"] = merged_entities
            needs_esc = is_frustrated or low_conf_streak >= 2

            if needs_esc:
                reply = (
                    "I want to make sure you get an accurate answer right away. Since I couldn't "
                    "match your exact question to our FAQ, I recommend opening a **Support Ticket** "
                    "so a human specialist can assist you directly."
                )
            else:
                reply = (
                    "I'm not completely sure I understood that. Could you rephrase your question or "
                    "specify whether it's about **order tracking, shipping, returns/refunds, billing, "
                    "or account access**?"
                )

            return EngineReply(
                reply=reply,
                intent="fallback_clarification",
                category="General",
                confidence=round(best_score, 4),
                nlp_engine=self.active_engine_name,
                context_applied=context_applied,
                extracted_entities=entities,
                preprocessed_tokens=preprocessed_text,
                quick_replies=[
                    "Track my order",
                    "Return and refund policy",
                    "Create support ticket",
                ],
                needs_escalation=needs_esc,
                updated_active_intent=active_intent,
                updated_active_category=active_category,
                updated_context=context,
            )

        # 7. High-confidence match: assemble contextualized reply
        context["low_confidence_streak"] = 0
        context["entities"] = merged_entities

        response_text = best_faq["response"]
        if "order_id" in merged_entities and best_faq["intent"] in {
            "order_tracking",
            "order_cancel",
            "order_modify",
            "shipping_delay",
            "damaged_item",
        }:
            response_text = (
                f"Regarding your order **{merged_entities['order_id']}**:\n\n{response_text}"
            )
            context_applied = True

        if is_frustrated and best_faq["intent"] != "human_escalation":
            response_text = (
                f"{response_text}\n\n"
                "I understand this is frustrating—if you'd prefer, you can also click "
                "**Create Support Ticket** for priority human assistance."
            )

        if best_faq.get("follow_up_prompt"):
            response_text = f"{response_text}\n\n{best_faq['follow_up_prompt']}"

        needs_esc = best_faq["intent"] == "human_escalation" or is_frustrated
        return EngineReply(
            reply=response_text,
            intent=best_faq["intent"],
            category=best_faq["category"],
            confidence=round(min(1.0, best_score), 4),
            nlp_engine=self.active_engine_name,
            context_applied=context_applied,
            extracted_entities=entities,
            preprocessed_tokens=preprocessed_text,
            quick_replies=best_faq.get("quick_replies", []),
            needs_escalation=needs_esc,
            updated_active_intent=best_faq["intent"],
            updated_active_category=best_faq["category"],
            updated_context=context,
        )

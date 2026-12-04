"""Unit tests for NLTK preprocessing, SQLite persistence, and contextual chatbot engine."""

from pathlib import Path

from app.db.database import DatabaseManager
from app.nlp.chatbot_engine import HybridChatbotEngine
from app.nlp.preprocessor import TextPreprocessor

FAQ_PATH = Path(__file__).resolve().parent.parent / "data" / "faqs.json"


def test_preprocessor_normalization_and_entities():
    prep = TextPreprocessor(auto_download=False)
    tokens = prep.preprocess("I didn't receive my package #ORD-4821!")
    assert "not" in tokens
    assert "receive" in tokens or "package" in tokens

    entities = prep.extract_entities_and_signals(
        "My order #ORD-4821 is broken and urgent, email me at alex@example.com"
    )
    assert entities["order_id"] == "#ORD-4821"
    assert entities["email"] == "alex@example.com"
    assert entities["sentiment"] == "frustrated"


def test_sqlite_logging_feedback_and_analytics(tmp_path):
    db = DatabaseManager(tmp_path / "test_chat.db")
    session = db.ensure_session("sess_test_1", user_name="Alex")
    assert session["session_id"] == "sess_test_1"

    log_id = db.log_interaction(
        session_id="sess_test_1",
        user_message="How long does shipping take?",
        preprocessed_tokens="how long ship take",
        detected_intent="shipping_times",
        category="Shipping & Delivery",
        confidence=0.89,
        nlp_engine="nltk_tfidf",
        context_applied=False,
        extracted_entities={},
        bot_response="Standard shipping takes 3-5 business days.",
        response_time_ms=12.4,
    )
    assert log_id > 0

    assert db.update_feedback(log_id, 1, "Very clear") is True
    logs, total = db.get_interaction_logs(session_id="sess_test_1")
    assert total == 1
    assert logs[0]["feedback"] == 1

    summary = db.get_analytics_summary()
    assert summary["total_interactions"] == 1
    assert summary["unique_sessions"] == 1
    assert summary["satisfaction_rate_pct"] == 100.0


def test_contextual_followup_and_order_slot_filling():
    engine = HybridChatbotEngine(
        FAQ_PATH,
        use_transformers=False,
        auto_download_nltk=False,
    )

    # Turn 1: Ask about domestic shipping
    turn1 = engine.generate_response("How long does shipping take?")
    assert turn1.intent == "shipping_times"

    # Turn 2: Elliptical contextual follow-up
    turn2 = engine.generate_response(
        "What about international?",
        active_intent=turn1.updated_active_intent,
        active_category=turn1.updated_active_category,
        session_context=turn1.updated_context,
    )
    assert turn2.intent == "shipping_international"
    assert turn2.context_applied is True

    # Turn 3: Order tracking + follow-up order ID
    track1 = engine.generate_response("Where is my order?")
    assert track1.intent == "order_tracking"

    track2 = engine.generate_response(
        "#ORD-1042",
        active_intent=track1.updated_active_intent,
        active_category=track1.updated_active_category,
        session_context=track1.updated_context,
    )
    assert track2.intent == "order_tracking"
    assert "#ORD-1042" in track2.reply
    assert track2.context_applied is True

"""Integration tests for FastAPI endpoints and SQLite interaction logs."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app

FAQ_PATH = Path(__file__).resolve().parent.parent / "data" / "faqs.json"


def _build_client(tmp_path) -> TestClient:
    app = create_app(
        db_path=tmp_path / "api_test.db",
        faq_path=FAQ_PATH,
        use_transformers=False,
        auto_download_nltk=False,
    )
    return TestClient(app)


def test_health_and_faqs_endpoints(tmp_path):
    with _build_client(tmp_path) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["faq_count"] >= 20

        faqs = client.get("/api/faqs?q=refund")
        assert faqs.status_code == 200
        assert faqs.json()["count"] >= 1


def test_chat_lifecycle_logs_feedback_and_tickets(tmp_path):
    with _build_client(tmp_path) as client:
        # 1. Start conversation
        res1 = client.post(
            "/api/chat",
            json={"message": "What is your return policy?", "user_name": "Sam"},
        )
        assert res1.status_code == 200
        data1 = res1.json()
        session_id = data1["session_id"]
        assert data1["intent"] == "return_policy"
        assert data1["log_id"] > 0

        # 2. Contextual follow-up
        res2 = client.post(
            "/api/chat",
            json={"message": "How long do refunds take?", "session_id": session_id},
        )
        assert res2.status_code == 200
        data2 = res2.json()
        assert data2["intent"] == "refund_timeline"
        assert data2["context_applied"] is True

        # 3. Record feedback
        fb = client.post(
            "/api/feedback",
            json={"log_id": data2["log_id"], "rating": 1, "comment": "Helpful"},
        )
        assert fb.status_code == 200

        # 4. Verify session history and logs
        hist = client.get(f"/api/sessions/{session_id}/history")
        assert hist.status_code == 200
        assert len(hist.json()["history"]) == 2

        logs = client.get(f"/api/logs?session_id={session_id}")
        assert logs.status_code == 200
        assert logs.json()["total"] == 2

        csv_export = client.get("/api/logs/export?format=csv")
        assert csv_export.status_code == 200
        assert "return_policy" in csv_export.text

        # 5. Create support ticket & verify analytics
        tkt = client.post(
            "/api/tickets",
            json={
                "session_id": session_id,
                "customer_email": "sam@example.com",
                "order_id": "#ORD-9921",
                "subject": "Delayed refund",
                "summary": "Refund still pending after 6 business days.",
            },
        )
        assert tkt.status_code == 200
        assert tkt.json()["ticket_id"].startswith("TKT-")

        analytics = client.get("/api/analytics")
        assert analytics.status_code == 200
        stats = analytics.json()
        assert stats["total_interactions"] == 2
        assert stats["total_tickets"] == 1
        assert stats["satisfaction_rate_pct"] == 100.0

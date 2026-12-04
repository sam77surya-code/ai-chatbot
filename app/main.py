"""FastAPI application entrypoint for the AI-Powered Customer Support Chatbot."""

from __future__ import annotations

import csv
import io
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from app.config import STATIC_DIR, settings
from app.db.database import DatabaseManager
from app.nlp.chatbot_engine import HybridChatbotEngine
from app.schemas import (
    ChatRequest,
    ChatResponse,
    FeedbackRequest,
    TicketRequest,
    TicketResponse,
)


def create_app(
    *,
    db_path: Optional[Path | str] = None,
    faq_path: Optional[Path | str] = None,
    use_transformers: Optional[bool] = None,
    auto_download_nltk: bool = True,
) -> FastAPI:
    """Application factory supporting dependency overrides for testing and deployment."""
    resolved_db_path = db_path or settings.database_path
    resolved_faq_path = faq_path or settings.faq_data_path
    resolved_use_transformers = (
        settings.use_transformers if use_transformers is None else use_transformers
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        db = DatabaseManager(resolved_db_path)
        engine = HybridChatbotEngine(
            resolved_faq_path,
            transformer_model_name=settings.transformer_model_name,
            use_transformers=resolved_use_transformers,
            min_confidence_threshold=settings.min_confidence_threshold,
            context_boost=settings.context_boost,
            semantic_weight=settings.semantic_weight,
            tfidf_weight=settings.tfidf_weight,
            auto_download_nltk=auto_download_nltk,
        )
        application.state.db = db
        application.state.engine = engine
        yield

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Contextual NLP Customer Support & FAQ Chatbot built with NLTK, "
            "Hugging Face Transformers, FastAPI, and SQLite."
        ),
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if STATIC_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/", include_in_schema=False)
    def serve_ui() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Web UI not found.")
        return FileResponse(str(index_path))

    @application.get("/health")
    def health_check() -> dict:
        engine: HybridChatbotEngine = application.state.engine
        return {
            "status": "ok",
            "app_name": settings.app_name,
            "version": settings.app_version,
            "faq_count": len(engine.faqs),
            "nlp_engine": engine.active_engine_name,
            "transformer_model": settings.transformer_model_name,
            "transformer_loaded": engine.transformer_engine.available,
            "transformer_error": engine.transformer_engine.load_error,
        }

    @application.post("/api/chat", response_model=ChatResponse)
    def chat(payload: ChatRequest) -> ChatResponse:
        message = payload.message.strip()
        if not message:
            raise HTTPException(status_code=400, detail="Message cannot be empty.")

        db: DatabaseManager = application.state.db
        engine: HybridChatbotEngine = application.state.engine

        started = time.perf_counter()
        session = db.ensure_session(payload.session_id, payload.user_name or "Guest")
        result = engine.generate_response(
            message,
            active_intent=session["active_intent"],
            active_category=session["active_category"],
            session_context=session["context"],
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        db.update_session_context(
            session["session_id"],
            result.updated_active_intent,
            result.updated_active_category,
            result.updated_context,
        )
        log_id = db.log_interaction(
            session_id=session["session_id"],
            user_message=message,
            preprocessed_tokens=result.preprocessed_tokens,
            detected_intent=result.intent,
            category=result.category,
            confidence=result.confidence,
            nlp_engine=result.nlp_engine,
            context_applied=result.context_applied,
            extracted_entities=result.extracted_entities,
            bot_response=result.reply,
            response_time_ms=elapsed_ms,
        )

        return ChatResponse(
            log_id=log_id,
            session_id=session["session_id"],
            reply=result.reply,
            intent=result.intent,
            category=result.category,
            confidence=result.confidence,
            nlp_engine=result.nlp_engine,
            context_applied=result.context_applied,
            extracted_entities=result.extracted_entities,
            quick_replies=result.quick_replies,
            needs_escalation=result.needs_escalation,
            response_time_ms=round(elapsed_ms, 2),
        )

    @application.get("/api/sessions/{session_id}/history")
    def get_session_history(
        session_id: str, limit: int = Query(default=50, ge=1, le=200)
    ) -> dict:
        db: DatabaseManager = application.state.db
        session = db.ensure_session(session_id)
        history = db.get_session_history(session_id, limit=limit)
        return {"session": session, "history": history}

    @application.post("/api/sessions/{session_id}/reset")
    def reset_session(session_id: str) -> dict:
        db: DatabaseManager = application.state.db
        db.ensure_session(session_id)
        db.reset_session_context(session_id)
        return {"status": "reset", "session_id": session_id}

    @application.get("/api/logs")
    def list_logs(
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        intent: Optional[str] = Query(default=None),
        session_id: Optional[str] = Query(default=None),
    ) -> dict:
        db: DatabaseManager = application.state.db
        logs, total = db.get_interaction_logs(
            limit=limit, offset=offset, intent=intent, session_id=session_id
        )
        return {"total": total, "limit": limit, "offset": offset, "logs": logs}

    @application.get("/api/logs/export")
    def export_logs(format: str = Query(default="csv", pattern="^(csv|json)$")) -> Response:
        db: DatabaseManager = application.state.db
        logs, _ = db.get_interaction_logs(limit=1000, offset=0)
        if format == "json":
            import json

            return Response(
                content=json.dumps(logs, indent=2),
                media_type="application/json",
                headers={"Content-Disposition": "attachment; filename=interaction_logs.json"},
            )

        output = io.StringIO()
        fieldnames = [
            "id",
            "created_at",
            "session_id",
            "user_message",
            "detected_intent",
            "category",
            "confidence",
            "nlp_engine",
            "context_applied",
            "response_time_ms",
            "feedback",
            "bot_response",
        ]
        writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(logs)
        return Response(
            content=output.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=interaction_logs.csv"},
        )

    @application.post("/api/feedback")
    def submit_feedback(payload: FeedbackRequest) -> dict:
        if payload.rating not in (1, -1):
            raise HTTPException(status_code=400, detail="rating must be 1 or -1.")
        db: DatabaseManager = application.state.db
        updated = db.update_feedback(payload.log_id, payload.rating, payload.comment)
        if not updated:
            raise HTTPException(status_code=404, detail="Interaction log not found.")
        return {"status": "recorded", "log_id": payload.log_id, "rating": payload.rating}

    @application.post("/api/tickets", response_model=TicketResponse)
    def create_ticket(payload: TicketRequest) -> TicketResponse:
        db: DatabaseManager = application.state.db
        ticket = db.create_ticket(
            session_id=payload.session_id,
            customer_email=payload.customer_email,
            order_id=payload.order_id,
            subject=payload.subject,
            summary=payload.summary,
        )
        return TicketResponse(**ticket)

    @application.get("/api/tickets")
    def list_tickets(limit: int = Query(default=50, ge=1, le=200)) -> dict:
        db: DatabaseManager = application.state.db
        return {"tickets": db.get_tickets(limit=limit)}

    @application.get("/api/analytics")
    def analytics() -> dict:
        db: DatabaseManager = application.state.db
        return db.get_analytics_summary()

    @application.get("/api/faqs")
    def list_faqs(q: Optional[str] = Query(default=None)) -> dict:
        engine: HybridChatbotEngine = application.state.engine
        items = engine.faqs
        if q:
            needle = q.lower().strip()
            items = [
                item
                for item in items
                if needle in item["intent"].lower()
                or needle in item["category"].lower()
                or needle in item["response"].lower()
                or any(needle in p.lower() for p in item.get("patterns", []))
            ]
        return {
            "count": len(items),
            "faqs": [
                {
                    "id": item["id"],
                    "category": item["category"],
                    "intent": item["intent"],
                    "sample_questions": item.get("patterns", [])[:3],
                    "response": item["response"],
                }
                for item in items
            ],
        }

    return application


app = create_app()

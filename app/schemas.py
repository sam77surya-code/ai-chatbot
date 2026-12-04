"""Pydantic schemas for API requests and responses."""

from typing import Any, Optional
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Incoming customer message payload."""

    message: str = Field(..., min_length=1, max_length=2000, description="User query text")
    session_id: Optional[str] = Field(
        default=None,
        max_length=100,
        description="Optional conversation session identifier; generated if omitted",
    )
    user_name: Optional[str] = Field(
        default="Guest",
        max_length=80,
        description="Display name for the session",
    )


class ChatResponse(BaseModel):
    """Structured chatbot reply with NLP metadata and SQLite log reference."""

    log_id: int
    session_id: str
    reply: str
    intent: str
    category: str
    confidence: float
    nlp_engine: str
    context_applied: bool
    extracted_entities: dict[str, Any] = Field(default_factory=dict)
    quick_replies: list[str] = Field(default_factory=list)
    needs_escalation: bool = False
    response_time_ms: float


class FeedbackRequest(BaseModel):
    """User rating for a logged bot response."""

    log_id: int = Field(..., gt=0)
    rating: int = Field(..., description="1 for helpful, -1 for not helpful")
    comment: Optional[str] = Field(default=None, max_length=500)


class TicketRequest(BaseModel):
    """Escalation request to create a human support ticket."""

    session_id: str = Field(..., min_length=1, max_length=100)
    customer_email: str = Field(..., min_length=3, max_length=150)
    order_id: Optional[str] = Field(default=None, max_length=50)
    subject: str = Field(..., min_length=3, max_length=150)
    summary: str = Field(..., min_length=5, max_length=2000)


class TicketResponse(BaseModel):
    """Created support ticket details."""

    ticket_id: str
    session_id: str
    customer_email: str
    order_id: Optional[str]
    subject: str
    summary: str
    status: str
    created_at: str

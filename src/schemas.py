"""
schemas.py — Shared contract between Person A and Person B.
Person A produces these. Person B consumes them.
DO NOT change field names without telling your partner.
"""
from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, Field


# ─── PERSONA (Person A → Person B interface) ────────────────────────────────

class UserPersona(BaseModel):
    user_id: str
    avg_rating: float = Field(..., ge=1.0, le=5.0)
    rating_style: Literal["generous", "critical", "neutral"]
    vocab_style: Literal["formal", "casual", "pidgin-aware"]
    top_categories: list[str]
    source_domains: list[Literal["yelp", "amazon", "goodreads"]]
    nigerian_context: bool
    cold_start: bool


# ─── UNIFIED DATASET ROW ───────────────────────────────────────────────────

class UnifiedReview(BaseModel):
    user_id: str
    item_id: str
    rating: float
    review_text: str
    domain: Literal["yelp", "amazon", "goodreads"]
    metadata: dict = Field(default_factory=dict)


# ─── TASK A — Review Simulation ────────────────────────────────────────────

class SimulateReviewRequest(BaseModel):
    persona: UserPersona
    item_id: str
    item_name: str
    item_description: str
    item_category: str
    item_metadata: dict = Field(default_factory=dict)


class SimulateReviewResponse(BaseModel):
    user_id: str
    item_id: str
    predicted_rating: float = Field(..., ge=1.0, le=5.0)
    review_text: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning: Optional[str] = None


# ─── TASK B — Recommendation (Person B owns this; kept here for reference) ──

class RecommendRequest(BaseModel):
    persona: UserPersona
    context: Optional[str] = None          # e.g. "looking for something to read tonight"
    num_recommendations: int = 10
    exclude_seen: bool = True


class RecommendationItem(BaseModel):
    item_id: str
    item_name: str
    score: float
    reason: str


class RecommendResponse(BaseModel):
    user_id: str
    recommendations: list[RecommendationItem]
    reasoning_trace: Optional[str] = None

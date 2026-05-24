"""
builder.py — Persona Builder Agent

Takes a user_id, fetches their review history from user_stats + raw reviews,
and calls Claude via LangChain to produce a structured UserPersona JSON.

For cold-start users (< 5 reviews), falls back to demographic profile
inferred from item metadata.

Usage:
    from src.persona.builder import PersonaBuilder
    builder = PersonaBuilder()
    persona = builder.build(user_id="yelp_abc123")
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import pandas as pd
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage

from src.schemas import UserPersona
from src.persona.nigerian_context import build_full_context_block

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"

# ─── PERSONA BUILDER ───────────────────────────────────────────────────────

class PersonaBuilder:
    """
    Builds a UserPersona for any user_id.
    Handles warm users (has history) and cold-start users.
    """

    def __init__(
        self,
        model: str = "llama-3.3-70b-versatile",
        user_stats_path: Path = PROCESSED_DIR / "user_stats.parquet",
        reviews_path: Path = PROCESSED_DIR / "unified.parquet",
        nigerian_boost: bool = True,   # apply Nigerian context layer
    ):
        self.llm = ChatGroq(
            model=model,
            temperature=0.3,
            max_tokens=1024,
            groq_api_key=os.environ["GROQ_API_KEY"],
        )
        self.nigerian_boost = nigerian_boost
        self._user_stats: Optional[pd.DataFrame] = None
        self._reviews: Optional[pd.DataFrame] = None
        self._user_stats_path = user_stats_path
        self._reviews_path = reviews_path

    # ── lazy load ──

    def _get_user_stats(self) -> pd.DataFrame:
        if self._user_stats is None:
            self._user_stats = pd.read_parquet(self._user_stats_path)
        return self._user_stats

    def _get_reviews(self) -> pd.DataFrame:
        if self._reviews is None:
            self._reviews = pd.read_parquet(self._reviews_path)
        return self._reviews

    # ── history fetch ──

    def _get_user_history(self, user_id: str, n: int = 10) -> list[dict]:
        """Return up to n recent reviews for this user."""
        df = self._get_reviews()
        user_df = df[df["user_id"] == user_id].head(n)
        return user_df[["item_id", "rating", "review_text", "domain", "metadata"]].to_dict("records")

    def _get_stats_row(self, user_id: str) -> Optional[dict]:
        df = self._get_user_stats()
        row = df[df["user_id"] == user_id]
        if row.empty:
            return None
        return row.iloc[0].to_dict()

    # ── cold-start fallback ──

    def _cold_start_persona(self, user_id: str, history: list[dict]) -> UserPersona:
        """
        Infer a persona from item metadata alone (no user history).
        Uses demographic proxy from item categories.
        """
        domains = list({r["domain"] for r in history}) if history else ["yelp"]
        categories = []
        for r in history:
            m = r.get("metadata", {})
            if isinstance(m, str):
                import json as _j; m = _j.loads(m)
            c = m.get("category") or m.get("shelves", [])
            if isinstance(c, str):
                categories.append(c.lower())
            elif isinstance(c, list):
                categories.extend([s.lower() for s in c])

        from collections import Counter
        top_cats = [k for k, _ in Counter(categories).most_common(5)] or ["general"]

        return UserPersona(
            user_id=user_id,
            avg_rating=3.5,
            rating_style="neutral",
            vocab_style="casual",
            top_categories=top_cats,
            source_domains=domains,
            nigerian_context=self.nigerian_boost,
            cold_start=True,
        )

    # ── LLM-based persona build ──

    def _build_with_llm(self, user_id: str, stats: dict, history: list[dict]) -> UserPersona:
        """Call Claude to synthesise a structured persona from user data."""

        history_text = "\n".join(
            f"- [{r['domain']}] Item {r['item_id']}: {r['rating']}★ | \"{r['review_text'][:200]}\""
            for r in history
        )

        system_prompt = """You are a behavioural analyst building user personas for an AI recommendation system.
Given a user's review history and computed stats, output ONLY a valid JSON object — no explanation, no markdown.

The JSON must match this exact schema:
{
  "user_id": "<string>",
  "avg_rating": <float 1-5>,
  "rating_style": "generous" | "critical" | "neutral",
  "vocab_style": "formal" | "casual" | "pidgin-aware",
  "top_categories": ["<string>", ...],
  "source_domains": ["yelp" | "amazon" | "goodreads"],
  "nigerian_context": <bool>,
  "cold_start": false
}

Rules:
- rating_style: generous if avg >= 4.2, critical if avg <= 3.0, else neutral
- vocab_style: pidgin-aware if review language contains Pidgin English markers; formal if vocabulary richness is high and reviews are long; else casual
- nigerian_context: true if any review text uses Nigerian expressions (omo, abeg, naija, jollof, NEPA, etc.) or mentions Nigerian places/culture
- top_categories: infer from review content and item metadata, max 5
- Output ONLY the JSON. No prose."""

        user_prompt = f"""USER ID: {user_id}

COMPUTED STATS:
- Review count: {stats.get('review_count', 0)}
- Average rating: {stats.get('avg_rating', 3.0):.2f}
- Rating std dev: {stats.get('rating_std', 0):.2f}
- Average review length (words): {stats.get('avg_review_len', 0):.0f}
- Vocab richness: {stats.get('vocab_richness', 0):.0f}
- Source domains: {stats.get('source_domains', [])}

RECENT REVIEWS (up to 10):
{history_text}

Build the persona JSON now."""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        response = self.llm.invoke(messages)
        raw = response.content.strip()

        # Strip markdown fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]

        data = json.loads(raw)
        # Always enforce nigerian_boost flag
        if self.nigerian_boost:
            data["nigerian_context"] = True
        data["user_id"] = user_id
        data["cold_start"] = False

        return UserPersona(**data)

    # ── PUBLIC API ──

    def build(self, user_id: str) -> UserPersona:
        """Build and return a UserPersona for the given user_id."""
        history = self._get_user_history(user_id)
        stats = self._get_stats_row(user_id)

        if not stats or stats.get("review_count", 0) < 5:
            print(f"[PERSONA] Cold-start for {user_id}")
            return self._cold_start_persona(user_id, history)

        print(f"[PERSONA] Building persona for {user_id} ({len(history)} reviews)")
        return self._build_with_llm(user_id, stats, history)

    def build_batch(self, user_ids: list[str]) -> list[UserPersona]:
        """Build personas for multiple users."""
        personas = []
        for uid in user_ids:
            try:
                personas.append(self.build(uid))
            except Exception as e:
                print(f"[PERSONA] Error for {uid}: {e}")
        return personas

    def export_jsonl(self, personas: list[UserPersona], path: Path) -> None:
        """Write a list of personas to JSONL — useful for Person B."""
        with open(path, "w") as f:
            for p in personas:
                f.write(p.model_dump_json() + "\n")
        print(f"[PERSONA] Exported {len(personas)} personas → {path}")
